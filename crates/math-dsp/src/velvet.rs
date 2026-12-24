#![forbid(unsafe_code)]
//! Spatialized Velvet Noise (SVN) and Non-Decaying Optimized Velvet Noise (NVN).
//!
//! Implements frequency-flat non-decaying velvet-noise decorrelation sequences
//! (`NVN`) and greedy equal-energy spatial distribution (`SVN`) for multichannel
//! late reverberation and supporting-source decorrelation.
//!
//! Reference: Kaiser, L., Frank, M., Gölles, L., & Zotter, F. (2026).
//! "Efficient Diffuse Field Decorrelation: Spatialized Velvet-Noise."
//! Forum Acusticum 2026 (000513); Schlecht, S. J., Alary, B., Välimäki, V., &
//! Habets, E. A. P. (2018). "Optimized Velvet-Noise Decorrelator." DAFx-18.

use std::collections::BTreeMap;

/// Default number of Kronecker delta impulses in an NVN/SVN sequence (`000513` §2.1.4).
pub const DEFAULT_VELVET_PULSES: usize = 32;

/// Default sequence duration in seconds (`30 ms`, `000513` §2.1.2 Eq. 4).
pub const DEFAULT_VELVET_DURATION_S: f64 = 0.030;

/// Maximum third-octave smoothed spectral smoothness deviation `L_max` in dB (`000513` §2.2).
pub const MAX_NVN_SPECTRAL_DEVIATION_DB: f64 = 0.45;

/// Maximum pairwise normalized cross-correlation `|rho_{a,b}(tau)|` (`000513` §2.2).
pub const MAX_PAIRWISE_CORRELATION: f64 = 0.22;

/// Amplitude bounds for SVN (`[0.75, 1.25]`, strictly within `[-6, +6] dB`,
/// keeps single-pair cross-correlation bounded below `0.22` for `N <= 4` SVN).
const SVN_AMP_BOUNDS: (f64, f64) = (0.75, 1.25);

/// Amplitude bounds for multi-channel NVN bank (`[-2.6, +2.1] dB`, strictly within `[-6, +6] dB`).
const NVN_AMP_BOUNDS: (f64, f64) = (0.74, 1.28);

/// A single non-zero impulse in a sparse velvet-noise sequence.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VelvetTap {
    /// Sample delay offset in `[0, sequence_len)`.
    pub delay: usize,
    /// Signed amplitude weight.
    pub gain: f64,
}

#[derive(Debug, Clone, Copy)]
struct VelvetTapF32 {
    delay: usize,
    gain: f32,
}

/// Pre-allocated circular delay-line scratch workspace for zero-allocation
/// real-time convolution with [`SpatializedVelvetNoise`].
#[derive(Debug, Clone)]
pub struct VelvetScratch {
    history: Vec<Vec<f32>>,
    write_pos: Vec<usize>,
}

impl VelvetScratch {
    /// Allocate a scratch buffer supporting `num_channels` channels and delays
    /// strictly less than `sequence_len` samples.
    #[must_use]
    pub fn new(num_channels: usize, sequence_len: usize) -> Self {
        let ch = num_channels.max(1);
        let len = sequence_len.max(1);
        Self {
            history: vec![vec![0.0_f32; len]; ch],
            write_pos: vec![0_usize; ch],
        }
    }

    /// Clear all delay-line histories without deallocating or reallocating.
    pub fn reset(&mut self) {
        for buf in &mut self.history {
            buf.fill(0.0);
        }
        self.write_pos.fill(0);
    }

    /// Number of channels provisioned in this scratch buffer.
    #[must_use]
    pub fn num_channels(&self) -> usize {
        self.history.len()
    }

    /// Delay-line capacity (in samples) per channel.
    #[must_use]
    pub fn capacity_samples(&self) -> usize {
        self.history.first().map_or(0, Vec::len)
    }
}

/// Spatialized Velvet-Noise (`SVN`) / Non-Decaying Optimized Velvet-Noise (`NVN`)
/// multichannel decorrelator.
#[derive(Debug, Clone)]
pub struct SpatializedVelvetNoise {
    num_channels: usize,
    pulses: usize,
    sequence_len: usize,
    sample_rate: f64,
    nvn_taps: Vec<VelvetTap>,
    channels: Vec<Vec<VelvetTap>>,
    channels_f32: Vec<Vec<VelvetTapF32>>,
}

impl SpatializedVelvetNoise {
    /// Design an `N`-channel Spatialized Velvet-Noise (`SVN`) decorrelator from
    /// an optimized `pulses`-impulse non-decaying velvet-noise (`NVN`) sequence.
    ///
    /// * `num_channels`: Number of spatial output channels (clamped to `>= 1`).
    /// * `pulses`: Total impulse count in the underlying `NVN` sequence (32 default).
    /// * `sample_rate`: Sample rate in Hz (falls back to `48_000.0` if non-finite/non-positive).
    /// * `seed`: Deterministic seed controlling candidate generation.
    #[must_use]
    pub fn design(num_channels: usize, pulses: usize, sample_rate: f64, seed: u64) -> Self {
        let num_channels = num_channels.max(1);
        let sample_rate = sanitize_sample_rate(sample_rate);
        let sequence_len = compute_sequence_len(sample_rate, pulses);

        if pulses == 0 {
            return Self {
                num_channels,
                pulses: 0,
                sequence_len,
                sample_rate,
                nvn_taps: Vec::new(),
                channels: vec![Vec::new(); num_channels],
                channels_f32: vec![Vec::new(); num_channels],
            };
        }

        let amp_bounds = if num_channels <= 4 {
            SVN_AMP_BOUNDS
        } else {
            NVN_AMP_BOUNDS
        };
        let nvn_taps = optimize_nvn_sequence(pulses, sequence_len, sample_rate, seed, amp_bounds);
        let channels = distribute_svn_channels(&nvn_taps, num_channels);
        let channels_f32 = to_f32_channels(&channels);

        Self {
            num_channels,
            pulses,
            sequence_len,
            sample_rate,
            nvn_taps,
            channels,
            channels_f32,
        }
    }

    /// Design an `N`-channel bank of independent `pulses_per_channel`-impulse
    /// `NVN` sequences (`000513` §2.2), each satisfying `L_max <= 0.45 dB` and
    /// pairwise normalized cross-correlation `|rho_{a,b}(tau)| <= 0.22` for all
    /// `a != b` and lags `tau`.
    #[must_use]
    pub fn design_nvn_bank(
        num_channels: usize,
        pulses_per_channel: usize,
        sample_rate: f64,
        seed: u64,
    ) -> Self {
        let num_channels = num_channels.max(1);
        let sample_rate = sanitize_sample_rate(sample_rate);
        let sequence_len = compute_sequence_len(sample_rate, pulses_per_channel);

        if pulses_per_channel == 0 {
            return Self {
                num_channels,
                pulses: 0,
                sequence_len,
                sample_rate,
                nvn_taps: Vec::new(),
                channels: vec![Vec::new(); num_channels],
                channels_f32: vec![Vec::new(); num_channels],
            };
        }

        let grid = SmoothnessGrid::new(sample_rate, 200);
        let mut selected: Vec<Vec<VelvetTap>> = Vec::with_capacity(num_channels);
        let mut pool: Vec<(f64, Vec<VelvetTap>)> = Vec::new();
        let max_trials = (num_channels * 48).max(384);

        for trial_idx in 0..max_trials {
            let trial_seed = splitmix64(
                seed ^ ((trial_idx as u64)
                    .wrapping_add(1)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ 0xA24B_AED4_963E_E407,
            );
            let (_, seq) = optimize_nvn_candidate(
                pulses_per_channel,
                sequence_len,
                &grid,
                sample_rate,
                trial_seed,
                NVN_AMP_BOUNDS,
            );
            let l_val = evaluate_third_octave_smoothness(&seq, sample_rate);
            if l_val > MAX_NVN_SPECTRAL_DEVIATION_DB {
                continue;
            }

            // Try direct greedy insertion first.
            let max_corr = selected
                .iter()
                .map(|prev| sparse_max_abs_cross_correlation(prev, &seq))
                .fold(0.0_f64, f64::max);
            if max_corr <= MAX_PAIRWISE_CORRELATION {
                selected.push(seq.clone());
                if selected.len() >= num_channels {
                    break;
                }
            } else if !selected.is_empty() {
                // Time-reversal preserves |H(w)| (identical L_max) while producing
                // a distinct cross-correlation profile against existing channels.
                let rev_seq = reverse_taps(&seq, sequence_len);
                let rev_corr = selected
                    .iter()
                    .map(|prev| sparse_max_abs_cross_correlation(prev, &rev_seq))
                    .fold(0.0_f64, f64::max);
                if rev_corr <= MAX_PAIRWISE_CORRELATION {
                    selected.push(rev_seq);
                    if selected.len() >= num_channels {
                        break;
                    }
                }
            }

            // Deduplicate against pool before inserting so clique search never repeats channels.
            let is_dup = pool
                .iter()
                .any(|(_, p)| sparse_max_abs_cross_correlation(p, &seq) > 0.99);
            if !is_dup {
                pool.push((l_val, seq));
            }

            // Periodically run a degree-ordered clique search over the valid NVN pool.
            if pool.len() >= num_channels
                && pool.len().is_multiple_of(4)
                && let Some(clique) = find_decorrelated_clique(&pool, num_channels)
            {
                selected = clique;
                break;
            }
        }

        if selected.len() < num_channels {
            if let Some(clique) = find_decorrelated_clique(&pool, num_channels) {
                selected = clique;
            } else {
                // Fill remaining slots from pool minimizing max correlation without duplicates.
                let mut used_pool = vec![false; pool.len()];
                for (idx, (_, p)) in pool.iter().enumerate() {
                    if selected
                        .iter()
                        .any(|s| sparse_max_abs_cross_correlation(s, p) > 0.99)
                    {
                        used_pool[idx] = true;
                    }
                }
                while selected.len() < num_channels {
                    let mut best_idx = None;
                    let mut best_corr = f64::INFINITY;
                    for (idx, (_, cand)) in pool.iter().enumerate() {
                        if used_pool[idx] {
                            continue;
                        }
                        let c = selected
                            .iter()
                            .map(|prev| sparse_max_abs_cross_correlation(prev, cand))
                            .fold(0.0_f64, f64::max);
                        if c < best_corr {
                            best_corr = c;
                            best_idx = Some(idx);
                        }
                    }
                    if let Some(idx) = best_idx {
                        used_pool[idx] = true;
                        selected.push(pool[idx].1.clone());
                    } else {
                        break;
                    }
                }

                // Last-resort disjoint-stream fallback if pool itself had < num_channels items.
                let mut fb_idx = 0_u64;
                while selected.len() < num_channels {
                    fb_idx = fb_idx.wrapping_add(1);
                    let fb_seed = splitmix64(
                        seed ^ (fb_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ 0xD1B5_4A32_D192_ED03,
                    );
                    let seq = optimize_nvn_sequence(
                        pulses_per_channel,
                        sequence_len,
                        sample_rate,
                        fb_seed,
                        NVN_AMP_BOUNDS,
                    );
                    let is_dup = selected
                        .iter()
                        .any(|s| sparse_max_abs_cross_correlation(s, &seq) > 0.99);
                    if !is_dup || fb_idx > 64 {
                        selected.push(seq);
                    }
                }
            }
        }

        let nvn_taps = selected[0].clone();
        let channels_f32 = to_f32_channels(&selected);
        Self {
            num_channels,
            pulses: pulses_per_channel,
            sequence_len,
            sample_rate,
            nvn_taps,
            channels: selected,
            channels_f32,
        }
    }

    /// Create a pre-allocated [`VelvetScratch`] matching this decorrelator.
    #[must_use]
    pub fn new_scratch(&self) -> VelvetScratch {
        VelvetScratch::new(self.num_channels, self.sequence_len)
    }

    /// Number of spatial output channels.
    #[must_use]
    pub const fn num_channels(&self) -> usize {
        self.num_channels
    }

    /// Number of impulses in the base `NVN` sequence.
    #[must_use]
    pub const fn pulses(&self) -> usize {
        self.pulses
    }

    /// Length of the velvet-noise impulse response in samples.
    #[must_use]
    pub const fn sequence_len(&self) -> usize {
        self.sequence_len
    }

    /// Design sample rate in Hz.
    #[must_use]
    pub const fn sample_rate(&self) -> f64 {
        self.sample_rate
    }

    /// Sparse taps of the underlying optimized `NVN` sequence before spatial splitting.
    #[must_use]
    pub fn nvn_taps(&self) -> &[VelvetTap] {
        &self.nvn_taps
    }

    /// Sparse taps for output channel `channel`.
    #[must_use]
    pub fn channel_taps(&self, channel: usize) -> &[VelvetTap] {
        self.channels.get(channel).map_or(&[], Vec::as_slice)
    }

    /// Dense `f64` impulse response of length `sequence_len()` for `channel`.
    #[must_use]
    pub fn channel_impulse_response(&self, channel: usize) -> Vec<f64> {
        let mut ir = vec![0.0_f64; self.sequence_len];
        if let Some(taps) = self.channels.get(channel) {
            for tap in taps {
                if tap.delay < ir.len() {
                    ir[tap.delay] += tap.gain;
                }
            }
        }
        ir
    }

    /// Dense `f32` impulse response of length `sequence_len()` for `channel`.
    #[must_use]
    pub fn channel_impulse_response_f32(&self, channel: usize) -> Vec<f32> {
        let mut ir = vec![0.0_f32; self.sequence_len];
        if let Some(taps) = self.channels_f32.get(channel) {
            for tap in taps {
                if tap.delay < ir.len() {
                    ir[tap.delay] += tap.gain;
                }
            }
        }
        ir
    }

    /// Total energy `sum(gain^2)` of `channel`'s taps.
    #[must_use]
    pub fn channel_energy(&self, channel: usize) -> f64 {
        self.channels
            .get(channel)
            .map_or(0.0, |taps| taps.iter().map(|t| t.gain * t.gain).sum())
    }

    /// Schlecht (2018) third-octave smoothed spectral deviation `L` (dB) of the
    /// underlying `NVN` sequence across `[20 Hz, min(20 kHz, 0.48 * fs)]`.
    #[must_use]
    pub fn spectral_deviation_db(&self) -> f64 {
        evaluate_third_octave_smoothness(&self.nvn_taps, self.sample_rate)
    }

    /// Third-octave smoothed spectral deviation `L` (dB) of the omnidirectional
    /// sum across all channels (normalized to unit sum energy).
    #[must_use]
    pub fn channel_sum_spectral_deviation_db(&self) -> f64 {
        let mut combined = BTreeMap::<usize, f64>::new();
        for ch in &self.channels {
            for tap in ch {
                *combined.entry(tap.delay).or_insert(0.0) += tap.gain;
            }
        }
        let mut taps: Vec<VelvetTap> = combined
            .into_iter()
            .map(|(delay, gain)| VelvetTap { delay, gain })
            .collect();
        let norm = taps.iter().map(|t| t.gain * t.gain).sum::<f64>().sqrt();
        if norm > 0.0 {
            for t in &mut taps {
                t.gain /= norm;
            }
        }
        evaluate_third_octave_smoothness(&taps, self.sample_rate)
    }

    /// Maximum pairwise normalized cross-correlation `|rho_{a,b}(tau)|` across
    /// all distinct channel pairs `a != b` and all integer time lags `tau`.
    #[must_use]
    pub fn max_pairwise_cross_correlation(&self) -> f64 {
        let mut max_corr = 0.0_f64;
        for a in 0..self.channels.len() {
            for b in (a + 1)..self.channels.len() {
                let c = sparse_max_abs_cross_correlation(&self.channels[a], &self.channels[b]);
                if c > max_corr {
                    max_corr = c;
                }
            }
        }
        max_corr
    }

    /// Zero-lag normalized cross-correlation `rho_{a,b}(0)` between channels `a` and `b`.
    #[must_use]
    pub fn zero_lag_cross_correlation(&self, a: usize, b: usize) -> f64 {
        let (Some(ta), Some(tb)) = (self.channels.get(a), self.channels.get(b)) else {
            return 0.0;
        };
        let ea: f64 = ta.iter().map(|t| t.gain * t.gain).sum();
        let eb: f64 = tb.iter().map(|t| t.gain * t.gain).sum();
        if ea <= 0.0 || eb <= 0.0 {
            return 0.0;
        }
        let mut dot = 0.0_f64;
        let mut ia = 0;
        let mut ib = 0;
        while ia < ta.len() && ib < tb.len() {
            match ta[ia].delay.cmp(&tb[ib].delay) {
                std::cmp::Ordering::Less => ia += 1,
                std::cmp::Ordering::Greater => ib += 1,
                std::cmp::Ordering::Equal => {
                    dot += ta[ia].gain * tb[ib].gain;
                    ia += 1;
                    ib += 1;
                }
            }
        }
        dot / (ea * eb).sqrt()
    }

    /// Convolve a block of `input` samples for `channel` into `output` using the
    /// pre-allocated `scratch` delay line. Performs zero heap allocations.
    pub fn process_frame(
        &self,
        channel: usize,
        input: &[f32],
        output: &mut [f32],
        scratch: &mut VelvetScratch,
    ) {
        let len = input.len().min(output.len());
        let Some(taps) = self.channels_f32.get(channel) else {
            output[..len].fill(0.0);
            return;
        };
        let Some(hist) = scratch.history.get_mut(channel) else {
            output[..len].fill(0.0);
            return;
        };
        let buf_len = hist.len();
        if buf_len < self.sequence_len.max(1) {
            output[..len].fill(0.0);
            return;
        }
        if taps.is_empty() {
            output[..len].fill(0.0);
            return;
        }

        let mut wpos = scratch.write_pos[channel] % buf_len;
        for i in 0..len {
            let x = input[i];
            hist[wpos] = if x.is_finite() { x } else { 0.0 };
            let mut acc = 0.0_f32;
            for tap in taps {
                let d = tap.delay;
                let rpos = if wpos >= d {
                    wpos - d
                } else {
                    wpos + buf_len - d
                };
                acc += hist[rpos] * tap.gain;
            }
            output[i] = acc;
            let next = wpos + 1;
            wpos = if next == buf_len { 0 } else { next };
        }
        scratch.write_pos[channel] = wpos;
    }

    /// Convolve one input sample for `channel` using the pre-allocated `scratch`
    /// delay line. Performs zero heap allocations.
    #[inline]
    pub fn process_sample(&self, channel: usize, input: f32, scratch: &mut VelvetScratch) -> f32 {
        let Some(taps) = self.channels_f32.get(channel) else {
            return 0.0;
        };
        let Some(hist) = scratch.history.get_mut(channel) else {
            return 0.0;
        };
        let buf_len = hist.len();
        if buf_len < self.sequence_len.max(1) || taps.is_empty() {
            return 0.0;
        }
        let wpos = scratch.write_pos[channel];
        let wpos = if wpos < buf_len { wpos } else { wpos % buf_len };
        hist[wpos] = if input.is_finite() { input } else { 0.0 };

        let mut acc = 0.0_f32;
        for tap in taps {
            let d = tap.delay;
            let rpos = if wpos >= d {
                wpos - d
            } else {
                wpos + buf_len - d
            };
            acc += hist[rpos] * tap.gain;
        }

        let next = wpos + 1;
        scratch.write_pos[channel] = if next == buf_len { 0 } else { next };
        acc
    }
}

fn sanitize_sample_rate(sample_rate: f64) -> f64 {
    if sample_rate.is_finite() && sample_rate > 0.0 {
        sample_rate.clamp(8_000.0, 384_000.0)
    } else {
        48_000.0
    }
}

fn compute_sequence_len(sample_rate: f64, pulses: usize) -> usize {
    let target = (sample_rate * DEFAULT_VELVET_DURATION_S).round() as usize;
    target.max(pulses.saturating_mul(2)).max(32)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn rand_unit(state: &mut u64) -> f64 {
    *state = splitmix64(*state);
    ((*state >> 11) as f64) / ((1_u64 << 53) as f64)
}

struct SmoothnessGrid {
    ws: Vec<f64>,
    bands: Vec<Vec<usize>>,
}

impl SmoothnessGrid {
    fn new(sample_rate: f64, n_freqs: usize) -> Self {
        let f_lo = 20.0_f64;
        let f_hi = 20_000.0_f64.min(0.48 * sample_rate).max(f_lo * 1.5);
        let ratio = f_hi / f_lo;
        let denom = (n_freqs - 1).max(1) as f64;
        let fs: Vec<f64> = (0..n_freqs)
            .map(|k| f_lo * ratio.powf(k as f64 / denom))
            .collect();
        let ws: Vec<f64> = fs
            .iter()
            .map(|&f| 2.0 * std::f64::consts::PI * f / sample_rate)
            .collect();
        let sixth_oct_lo = 2.0_f64.powf(-1.0 / 6.0);
        let sixth_oct_hi = 2.0_f64.powf(1.0 / 6.0);
        let bands: Vec<Vec<usize>> = fs
            .iter()
            .map(|&fc| {
                let lo = fc * sixth_oct_lo;
                let hi = fc * sixth_oct_hi;
                fs.iter()
                    .enumerate()
                    .filter_map(|(j, &fj)| (fj >= lo && fj <= hi).then_some(j))
                    .collect()
            })
            .collect();
        Self { ws, bands }
    }

    fn eval_rmse_from_mag2(
        &self,
        mag2: &[f64],
        p_avg: &mut [f64],
        hbars: &mut [f64],
    ) -> (f64, f64) {
        let mut mean = 0.0_f64;
        for (b_idx, idx) in self.bands.iter().enumerate() {
            let sum: f64 = idx.iter().map(|&j| mag2[j]).sum();
            let avg = (sum / idx.len() as f64).max(1e-12);
            p_avg[b_idx] = avg;
            let db = 10.0 * avg.log10();
            hbars[b_idx] = db;
            mean += db;
        }
        mean /= self.bands.len() as f64;
        let var: f64 = hbars.iter().map(|&h| (h - mean) * (h - mean)).sum();
        let rmse = (var / hbars.len() as f64).sqrt();
        (rmse, mean)
    }
}

/// Iterative in-place radix-2 Cooley-Tukey complex FFT (pure safe Rust).
fn radix2_fft_in_place(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);

    let mut j = 0_usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2_usize;
    while len <= n {
        let half = len >> 1;
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        let (wlen_im, wlen_re) = ang.sin_cos();
        let mut i = 0_usize;
        while i < n {
            let mut w_re = 1.0_f64;
            let mut w_im = 0.0_f64;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_w_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_w_re;
            }
            i += len;
        }
        len <<= 1;
    }
}

fn evaluate_third_octave_smoothness(taps: &[VelvetTap], sample_rate: f64) -> f64 {
    if taps.is_empty() {
        return 0.0;
    }
    let max_delay = taps.iter().map(|t| t.delay).max().unwrap_or(0);
    let min_bins = ((sample_rate / 22.0).ceil() as usize)
        .max(max_delay + 1)
        .max(2048);
    let n_fft = min_bins.next_power_of_two();
    let mut re = vec![0.0_f64; n_fft];
    let mut im = vec![0.0_f64; n_fft];
    for tap in taps {
        if tap.delay < n_fft {
            re[tap.delay] += tap.gain;
        }
    }
    radix2_fft_in_place(&mut re, &mut im);

    let df = sample_rate / n_fft as f64;
    let f_lo = 20.0_f64;
    let f_hi = 20_000.0_f64.min(0.48 * sample_rate).max(f_lo * 1.5);
    let half_oct = 2.0_f64.powf(1.0 / 6.0);
    let inv_half_oct = 2.0_f64.powf(-1.0 / 6.0);

    // Evaluate across 64 log-spaced third-octave center frequencies spanning [20 Hz, f_hi].
    let n_centers = 64_usize;
    let ratio = f_hi / f_lo;
    let mut hbars = Vec::with_capacity(n_centers);
    for c_idx in 0..n_centers {
        let fc = f_lo * ratio.powf(c_idx as f64 / (n_centers - 1) as f64);
        let k_lo = ((fc * inv_half_oct / df).ceil() as usize).max(1);
        let k_hi = ((fc * half_oct / df).floor() as usize).min(n_fft / 2);
        if k_lo > k_hi {
            // For very low fc where band width < df, sample the closest bin.
            let k_near = (fc / df).round().clamp(1.0, (n_fft / 2) as f64) as usize;
            let p = (re[k_near] * re[k_near] + im[k_near] * im[k_near]).max(1e-12);
            hbars.push(10.0 * p.log10());
        } else {
            let mut p_sum = 0.0_f64;
            for k in k_lo..=k_hi {
                p_sum += re[k] * re[k] + im[k] * im[k];
            }
            let p_avg = (p_sum / (k_hi - k_lo + 1) as f64).max(1e-12);
            hbars.push(10.0 * p_avg.log10());
        }
    }
    let mean = hbars.iter().sum::<f64>() / hbars.len() as f64;
    let var = hbars.iter().map(|&h| (h - mean) * (h - mean)).sum::<f64>() / hbars.len() as f64;
    var.sqrt()
}

fn eval_taps_continuous(
    taus: &[f64],
    weights: &[f64],
    grid: &SmoothnessGrid,
    mag2: &mut [f64],
    p_avg: &mut [f64],
    hbars: &mut [f64],
) -> f64 {
    for (k, &w) in grid.ws.iter().enumerate() {
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for m in 0..taus.len() {
            let ang = w * taus[m];
            let (s, c) = ang.sin_cos();
            re += weights[m] * c;
            im -= weights[m] * s;
        }
        mag2[k] = re * re + im * im;
    }
    grid.eval_rmse_from_mag2(mag2, p_avg, hbars).0
}

fn optimize_nvn_candidate(
    pulses: usize,
    sequence_len: usize,
    grid: &SmoothnessGrid,
    sample_rate: f64,
    seed: u64,
    amp_bounds: (f64, f64),
) -> (f64, Vec<VelvetTap>) {
    let sr_scale = (sample_rate / 48_000.0).max(0.5);
    let mut rng = splitmix64(seed);
    let cell = sequence_len as f64 / pulses as f64;
    let init_amp = 1.0 / (pulses as f64).sqrt();
    let min_amp = amp_bounds.0 * init_amp;
    let max_amp = amp_bounds.1 * init_amp;
    let max_tau = (sequence_len - 1) as f64;

    let mut taus: Vec<f64> = (0..pulses)
        .map(|m| (m as f64 * cell + (0.1 + 0.8 * rand_unit(&mut rng)) * cell).clamp(0.0, max_tau))
        .collect();
    let mut weights: Vec<f64> = (0..pulses)
        .map(|_| {
            if rand_unit(&mut rng) < 0.5 {
                init_amp
            } else {
                -init_amp
            }
        })
        .collect();

    let n_f = grid.ws.len();
    let mut mag2 = vec![0.0_f64; n_f];
    let mut p_avg = vec![0.0_f64; grid.bands.len()];
    let mut hbars = vec![0.0_f64; grid.bands.len()];

    // Coordinate sign-flip initialization to escape poor low-frequency phase basins.
    let mut cur_rmse =
        eval_taps_continuous(&taus, &weights, grid, &mut mag2, &mut p_avg, &mut hbars);
    for _ in 0..2 {
        for m in 0..pulses {
            weights[m] = -weights[m];
            let next_rmse =
                eval_taps_continuous(&taus, &weights, grid, &mut mag2, &mut p_avg, &mut hbars);
            if next_rmse < cur_rmse {
                cur_rmse = next_rmse;
            } else {
                weights[m] = -weights[m];
            }
        }
    }

    // Joint Adam optimization of continuous impulse delays and bounded gains.
    let mut m_t = vec![0.0_f64; pulses];
    let mut v_t = vec![0.0_f64; pulses];
    let mut m_w = vec![0.0_f64; pulses];
    let mut v_w = vec![0.0_f64; pulses];
    let mut grad_t = vec![0.0_f64; pulses];
    let mut grad_w = vec![0.0_f64; pulses];
    let mut re = vec![0.0_f64; n_f];
    let mut im = vec![0.0_f64; n_f];
    let mut d_mag2 = vec![0.0_f64; n_f];
    let mut cos_table = vec![0.0_f64; n_f * pulses];
    let mut sin_table = vec![0.0_f64; n_f * pulses];

    let b1 = 0.9_f64;
    let b2 = 0.999_f64;
    let eps = 1e-8_f64;
    let ln10 = std::f64::consts::LN_10;

    let n_iters = 175_usize;
    for it in 1..=n_iters {
        for k in 0..n_f {
            let w = grid.ws[k];
            let mut r = 0.0_f64;
            let mut ii = 0.0_f64;
            let row = k * pulses;
            for m in 0..pulses {
                let (s, c) = (w * taus[m]).sin_cos();
                cos_table[row + m] = c;
                sin_table[row + m] = s;
                r += weights[m] * c;
                ii -= weights[m] * s;
            }
            re[k] = r;
            im[k] = ii;
            mag2[k] = r * r + ii * ii;
        }

        let (_, hmean) = grid.eval_rmse_from_mag2(&mag2, &mut p_avg, &mut hbars);

        d_mag2.fill(0.0);
        for (b_idx, idx) in grid.bands.iter().enumerate() {
            let hb = hbars[b_idx];
            let d_hbar = 2.0 * (hb - hmean) + 0.3 * hb;
            let c_band = d_hbar * (10.0 / (ln10 * p_avg[b_idx])) / idx.len() as f64;
            for &j in idx {
                d_mag2[j] += c_band;
            }
        }

        grad_t.fill(0.0);
        grad_w.fill(0.0);
        for j in 0..n_f {
            let c_j = 2.0 * d_mag2[j];
            if c_j == 0.0 {
                continue;
            }
            let w = grid.ws[j];
            let rj = re[j];
            let ij = im[j];
            let row = j * pulses;
            for m in 0..pulses {
                let c = cos_table[row + m];
                let s = sin_table[row + m];
                grad_w[m] += c_j * (rj * c - ij * s);
                grad_t[m] += c_j * weights[m] * w * (-rj * s - ij * c);
            }
        }

        let q_pen = if it < 105 {
            0.0
        } else {
            let t = (it - 105) as f64 / 70.0;
            0.12 * t * t
        };
        let lr_t = (if it < 105 { 0.12 } else { 0.04 }) * sr_scale;
        let lr_w = if it < 105 { 0.01 } else { 0.004 };
        let bc1 = 1.0 - b1.powi(it as i32);
        let bc2 = 1.0 - b2.powi(it as i32);

        let mut norm_sq = 0.0_f64;
        for m in 0..pulses {
            let attr_grad =
                q_pen * std::f64::consts::PI * (2.0 * std::f64::consts::PI * taus[m]).sin();
            let gt_m = grad_t[m] + attr_grad;
            m_t[m] = b1 * m_t[m] + (1.0 - b1) * gt_m;
            v_t[m] = b2 * v_t[m] + (1.0 - b2) * gt_m * gt_m;
            let step_t = lr_t * (m_t[m] / bc1) / ((v_t[m] / bc2).sqrt() + eps);
            taus[m] = (taus[m] - step_t).clamp(0.0, max_tau);

            m_w[m] = b1 * m_w[m] + (1.0 - b1) * grad_w[m];
            v_w[m] = b2 * v_w[m] + (1.0 - b2) * grad_w[m] * grad_w[m];
            let step_w = lr_w * (m_w[m] / bc1) / ((v_w[m] / bc2).sqrt() + eps);
            let next_w = weights[m] - step_w;
            let sgn = if next_w >= 0.0 { 1.0 } else { -1.0 };
            weights[m] = sgn * next_w.abs().clamp(min_amp, max_amp);
            norm_sq += weights[m] * weights[m];
        }
        let norm = norm_sq.sqrt();
        if norm > 0.0 {
            for w in &mut weights {
                *w /= norm;
            }
        }
    }

    // Snap continuous delays to distinct integer sample positions.
    let mut indexed: Vec<(usize, usize)> = taus
        .iter()
        .enumerate()
        .map(|(m, &t)| ((t.round() as usize).min(sequence_len - 1), m))
        .collect();
    indexed.sort_by_key(|&(d, m)| (d, m));

    let mut used = vec![false; sequence_len];
    let mut int_delays = vec![0_usize; pulses];
    for (d, m) in indexed {
        let mut chosen = d;
        if used[chosen] {
            let mut offset = 1_usize;
            while offset < sequence_len {
                if d + offset < sequence_len && !used[d + offset] {
                    chosen = d + offset;
                    break;
                }
                if d >= offset && !used[d - offset] {
                    chosen = d - offset;
                    break;
                }
                offset += 1;
            }
        }
        used[chosen] = true;
        int_delays[m] = chosen;
    }

    // Discrete integer coordinate search (+/-4 samples) + weight polish.
    let mut best_int_rmse = eval_int_taps(
        &int_delays,
        &weights,
        grid,
        &mut re,
        &mut im,
        &mut mag2,
        &mut p_avg,
        &mut hbars,
    );
    let mut best_int_delays = int_delays.clone();
    let mut best_int_weights = weights.clone();
    let mut base_re = vec![0.0_f64; n_f];
    let mut base_im = vec![0.0_f64; n_f];
    let step_scale = sr_scale.round().max(1.0) as isize;
    let deltas = [
        -3 * step_scale,
        -2 * step_scale,
        -step_scale,
        step_scale,
        2 * step_scale,
        3 * step_scale,
    ];

    for _ in 0..2 {
        let mut cur_l = eval_int_taps(
            &int_delays,
            &weights,
            grid,
            &mut re,
            &mut im,
            &mut mag2,
            &mut p_avg,
            &mut hbars,
        );
        for m in 0..pulses {
            let old_t = int_delays[m];
            let wm = weights[m];
            for k in 0..n_f {
                let (s, c) = (grid.ws[k] * old_t as f64).sin_cos();
                base_re[k] = re[k] - wm * c;
                base_im[k] = im[k] + wm * s;
            }
            let mut chosen_t = old_t;
            let mut chosen_l = cur_l;
            for &d in &deltas {
                let ct_signed = old_t as isize + d;
                if ct_signed < 0 || ct_signed >= sequence_len as isize {
                    continue;
                }
                let ct = ct_signed as usize;
                if used[ct] {
                    continue;
                }
                for k in 0..n_f {
                    let (s, c) = (grid.ws[k] * ct as f64).sin_cos();
                    let r = base_re[k] + wm * c;
                    let ii = base_im[k] - wm * s;
                    mag2[k] = r * r + ii * ii;
                }
                let nl = grid.eval_rmse_from_mag2(&mag2, &mut p_avg, &mut hbars).0;
                if nl < chosen_l - 1e-6 {
                    chosen_l = nl;
                    chosen_t = ct;
                }
            }
            if chosen_t != old_t {
                used[old_t] = false;
                used[chosen_t] = true;
                int_delays[m] = chosen_t;
                cur_l = chosen_l;
                for k in 0..n_f {
                    let (s, c) = (grid.ws[k] * chosen_t as f64).sin_cos();
                    re[k] = base_re[k] + wm * c;
                    im[k] = base_im[k] - wm * s;
                }
            }
        }

        for (k, &w) in grid.ws.iter().enumerate().take(n_f) {
            let row = k * pulses;
            for m in 0..pulses {
                let (s, c) = (w * int_delays[m] as f64).sin_cos();
                cos_table[row + m] = c;
                sin_table[row + m] = s;
            }
        }

        m_w.fill(0.0);
        v_w.fill(0.0);
        for it in 1..=30_usize {
            for k in 0..n_f {
                let row = k * pulses;
                let mut r = 0.0_f64;
                let mut ii = 0.0_f64;
                for m in 0..pulses {
                    r += weights[m] * cos_table[row + m];
                    ii -= weights[m] * sin_table[row + m];
                }
                re[k] = r;
                im[k] = ii;
                mag2[k] = r * r + ii * ii;
            }
            let (rmse, hmean) = grid.eval_rmse_from_mag2(&mag2, &mut p_avg, &mut hbars);
            if rmse < best_int_rmse {
                best_int_rmse = rmse;
                best_int_delays.copy_from_slice(&int_delays);
                best_int_weights.copy_from_slice(&weights);
            }

            d_mag2.fill(0.0);
            for (b_idx, idx) in grid.bands.iter().enumerate() {
                let hb = hbars[b_idx];
                let d_hbar = 2.0 * (hb - hmean) + 0.3 * hb;
                let c_band = d_hbar * (10.0 / (ln10 * p_avg[b_idx])) / idx.len() as f64;
                for &j in idx {
                    d_mag2[j] += c_band;
                }
            }

            grad_w.fill(0.0);
            for j in 0..n_f {
                let c_j = 2.0 * d_mag2[j];
                if c_j == 0.0 {
                    continue;
                }
                let rj = re[j];
                let ij = im[j];
                let row = j * pulses;
                for m in 0..pulses {
                    grad_w[m] += c_j * (rj * cos_table[row + m] - ij * sin_table[row + m]);
                }
            }

            let bc1 = 1.0 - b1.powi(it as i32);
            let bc2 = 1.0 - b2.powi(it as i32);
            let mut norm_sq = 0.0_f64;
            for m in 0..pulses {
                m_w[m] = b1 * m_w[m] + (1.0 - b1) * grad_w[m];
                v_w[m] = b2 * v_w[m] + (1.0 - b2) * grad_w[m] * grad_w[m];
                let step_w = 0.005 * (m_w[m] / bc1) / ((v_w[m] / bc2).sqrt() + eps);
                let next_w = weights[m] - step_w;
                let sgn = if next_w >= 0.0 { 1.0 } else { -1.0 };
                weights[m] = sgn * next_w.abs().clamp(min_amp, max_amp);
                norm_sq += weights[m] * weights[m];
            }
            let norm = norm_sq.sqrt();
            if norm > 0.0 {
                for w in &mut weights {
                    *w /= norm;
                }
            }
        }
        let final_rmse = eval_int_taps(
            &int_delays,
            &weights,
            grid,
            &mut re,
            &mut im,
            &mut mag2,
            &mut p_avg,
            &mut hbars,
        );
        if final_rmse < best_int_rmse {
            best_int_rmse = final_rmse;
            best_int_delays.copy_from_slice(&int_delays);
            best_int_weights.copy_from_slice(&weights);
        }
    }

    let mut taps: Vec<VelvetTap> = (0..pulses)
        .map(|m| VelvetTap {
            delay: best_int_delays[m],
            gain: best_int_weights[m],
        })
        .collect();
    taps.sort_by_key(|t| t.delay);
    (best_int_rmse, taps)
}

#[allow(clippy::too_many_arguments)]
fn eval_int_taps(
    int_delays: &[usize],
    weights: &[f64],
    grid: &SmoothnessGrid,
    re: &mut [f64],
    im: &mut [f64],
    mag2: &mut [f64],
    p_avg: &mut [f64],
    hbars: &mut [f64],
) -> f64 {
    for (k, &w) in grid.ws.iter().enumerate() {
        let mut r = 0.0_f64;
        let mut ii = 0.0_f64;
        for m in 0..int_delays.len() {
            let (s, c) = (w * int_delays[m] as f64).sin_cos();
            r += weights[m] * c;
            ii -= weights[m] * s;
        }
        re[k] = r;
        im[k] = ii;
        mag2[k] = r * r + ii * ii;
    }
    grid.eval_rmse_from_mag2(mag2, p_avg, hbars).0
}

fn optimize_nvn_sequence(
    pulses: usize,
    sequence_len: usize,
    sample_rate: f64,
    seed: u64,
    amp_bounds: (f64, f64),
) -> Vec<VelvetTap> {
    let grid = SmoothnessGrid::new(sample_rate, 200);
    let mut best_l = f64::INFINITY;
    let mut best_taps = Vec::new();
    let mut state = splitmix64(seed);
    let max_candidates = 48_usize;

    for _ in 0..max_candidates {
        state = splitmix64(state);
        let (_, taps) =
            optimize_nvn_candidate(pulses, sequence_len, &grid, sample_rate, state, amp_bounds);
        let exact_l = evaluate_third_octave_smoothness(&taps, sample_rate);
        if exact_l < best_l {
            best_l = exact_l;
            best_taps = taps;
        }
        if best_l <= 0.42 {
            break;
        }
    }

    best_taps
}

fn distribute_svn_channels(nvn_taps: &[VelvetTap], num_channels: usize) -> Vec<Vec<VelvetTap>> {
    if num_channels <= 1 {
        return vec![nvn_taps.to_vec()];
    }

    let m_len = nvn_taps.len();
    let mut order: Vec<usize> = (0..m_len).collect();
    order.sort_by(|&a, &b| {
        let ea = nvn_taps[a].gain * nvn_taps[a].gain;
        let eb = nvn_taps[b].gain * nvn_taps[b].gain;
        eb.total_cmp(&ea)
    });

    // Greedy equal-energy / equal-count assignment.
    let mut assign = vec![0_usize; m_len];
    let mut counts = vec![0_usize; num_channels];
    let mut energies = vec![0.0_f64; num_channels];

    for &idx in &order {
        let mut best_ch = 0;
        for ch in 1..num_channels {
            let better_count = counts[ch] < counts[best_ch];
            let same_count_lower_e =
                counts[ch] == counts[best_ch] && energies[ch] < energies[best_ch];
            if better_count || same_count_lower_e {
                best_ch = ch;
            }
        }
        assign[idx] = best_ch;
        counts[best_ch] += 1;
        energies[best_ch] += nvn_taps[idx].gain * nvn_taps[idx].gain;
    }

    // Refine assignment via pairwise swaps to minimize cross-correlation peaks
    // and channel-energy imbalance simultaneously.
    if m_len >= num_channels && num_channels <= 16 {
        let mut lag_acc = BTreeMap::<isize, f64>::new();
        let mut best_obj = eval_partition_objective(nvn_taps, &assign, num_channels, &mut lag_acc);

        for _ in 0..24 {
            let mut improved = false;
            for i in 0..m_len {
                for j in (i + 1)..m_len {
                    if assign[i] == assign[j] {
                        continue;
                    }
                    assign.swap(i, j);
                    let obj =
                        eval_partition_objective(nvn_taps, &assign, num_channels, &mut lag_acc);
                    if obj < best_obj - 1e-9 {
                        best_obj = obj;
                        improved = true;
                    } else {
                        assign.swap(i, j);
                    }
                }
            }
            if !improved {
                break;
            }
        }
    }

    // Scale by sqrt(N) so total energy across all N channels equals N
    // (each channel has ~1.0 energy, matching 000513 Fig. 2).
    let scale = (num_channels as f64).sqrt();
    let mut channels = vec![Vec::new(); num_channels];
    for (idx, &tap) in nvn_taps.iter().enumerate() {
        channels[assign[idx]].push(VelvetTap {
            delay: tap.delay,
            gain: tap.gain * scale,
        });
    }
    for ch in &mut channels {
        ch.sort_by_key(|t| t.delay);
    }
    channels
}

fn eval_partition_objective(
    nvn_taps: &[VelvetTap],
    assign: &[usize],
    num_channels: usize,
    lag_acc: &mut BTreeMap<isize, f64>,
) -> f64 {
    let mut ch_taps: Vec<Vec<VelvetTap>> = vec![Vec::new(); num_channels];
    let mut ch_e = vec![0.0_f64; num_channels];
    for (idx, &tap) in nvn_taps.iter().enumerate() {
        let ch = assign[idx];
        ch_taps[ch].push(tap);
        ch_e[ch] += tap.gain * tap.gain;
    }

    let mut min_e = f64::INFINITY;
    let mut max_e = 0.0_f64;
    for &e in &ch_e {
        min_e = min_e.min(e);
        max_e = max_e.max(e);
    }
    let target_e = 1.0 / num_channels as f64;
    let rel_imb = (max_e - min_e) / target_e.max(1e-12);

    let mut corr_l4 = 0.0_f64;
    let mut max_rho = 0.0_f64;
    for a in 0..num_channels {
        for b in (a + 1)..num_channels {
            let denom = (ch_e[a] * ch_e[b]).sqrt();
            if denom <= 0.0 {
                corr_l4 += 1.0;
                max_rho = max_rho.max(1.0);
                continue;
            }
            lag_acc.clear();
            for ta in &ch_taps[a] {
                for tb in &ch_taps[b] {
                    let lag = ta.delay as isize - tb.delay as isize;
                    *lag_acc.entry(lag).or_insert(0.0) += ta.gain * tb.gain;
                }
            }
            for &val in lag_acc.values() {
                let rho = (val / denom).abs();
                if rho > max_rho {
                    max_rho = rho;
                }
                let r2 = rho * rho;
                corr_l4 += r2 * r2;
            }
        }
    }

    let excess = (max_rho - 0.17).max(0.0);
    let pulses_per_ch = nvn_taps.len() / num_channels.max(1);
    if pulses_per_ch >= 6 {
        // Keep energy balanced while driving max |rho| <= 0.17 (strictly < 0.22).
        200.0 * excess * excess + corr_l4 + 0.5 * rel_imb * rel_imb
    } else {
        // With < 6 impulses per channel, prioritize equal channel energy
        // while minimizing cross-correlation energy.
        10.0 * rel_imb * rel_imb + corr_l4
    }
}

fn reverse_taps(taps: &[VelvetTap], sequence_len: usize) -> Vec<VelvetTap> {
    let last = sequence_len.saturating_sub(1);
    let mut rev: Vec<VelvetTap> = taps
        .iter()
        .map(|t| VelvetTap {
            delay: last.saturating_sub(t.delay),
            gain: t.gain,
        })
        .collect();
    rev.sort_by_key(|t| t.delay);
    rev
}

fn find_decorrelated_clique(
    pool: &[(f64, Vec<VelvetTap>)],
    target_size: usize,
) -> Option<Vec<Vec<VelvetTap>>> {
    let n = pool.len();
    if n < target_size {
        return None;
    }
    let mut compat = vec![vec![false; n]; n];
    let mut degree = vec![0_usize; n];
    for i in 0..n {
        for j in (i + 1)..n {
            if sparse_max_abs_cross_correlation(&pool[i].1, &pool[j].1) <= MAX_PAIRWISE_CORRELATION
            {
                compat[i][j] = true;
                compat[j][i] = true;
                degree[i] += 1;
                degree[j] += 1;
            }
        }
    }

    let mut starts: Vec<usize> = (0..n).filter(|&i| degree[i] + 1 >= target_size).collect();
    starts.sort_by(|&a, &b| degree[b].cmp(&degree[a]));

    let mut candidates = Vec::with_capacity(n);
    let mut clique = Vec::with_capacity(target_size);

    for &start in starts.iter().take(24) {
        clique.clear();
        clique.push(start);
        candidates.clear();
        for (j, &is_compat) in compat[start].iter().enumerate().take(n) {
            if j != start && is_compat {
                candidates.push(j);
            }
        }

        while clique.len() < target_size && !candidates.is_empty() {
            // Pick candidate compatible with the most remaining candidates.
            let mut best_pos = 0_usize;
            let mut best_sub_deg = -1_isize;
            for (pos, &u) in candidates.iter().enumerate() {
                let sub_deg = candidates
                    .iter()
                    .filter(|&&v| v != u && compat[u][v])
                    .count() as isize;
                if sub_deg > best_sub_deg {
                    best_sub_deg = sub_deg;
                    best_pos = pos;
                }
            }
            let chosen = candidates.swap_remove(best_pos);
            clique.push(chosen);
            candidates.retain(|&v| compat[chosen][v]);
        }

        if clique.len() == target_size {
            return Some(clique.iter().map(|&idx| pool[idx].1.clone()).collect());
        }
    }
    None
}

fn sparse_max_abs_cross_correlation(a: &[VelvetTap], b: &[VelvetTap]) -> f64 {
    let ea: f64 = a.iter().map(|t| t.gain * t.gain).sum();
    let eb: f64 = b.iter().map(|t| t.gain * t.gain).sum();
    let denom = (ea * eb).sqrt();
    if denom <= 0.0 {
        return 0.0;
    }
    let mut lags = BTreeMap::<isize, f64>::new();
    for ta in a {
        for tb in b {
            let lag = ta.delay as isize - tb.delay as isize;
            *lags.entry(lag).or_insert(0.0) += ta.gain * tb.gain;
        }
    }
    lags.values()
        .map(|v| (v / denom).abs())
        .fold(0.0_f64, f64::max)
}

fn to_f32_channels(channels: &[Vec<VelvetTap>]) -> Vec<Vec<VelvetTapF32>> {
    channels
        .iter()
        .map(|taps| {
            taps.iter()
                .map(|t| VelvetTapF32 {
                    delay: t.delay,
                    gain: t.gain as f32,
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvn_32_pulse_meets_spectral_flatness_across_sample_rates() {
        for &sr in &[44_100.0, 48_000.0, 96_000.0, 192_000.0] {
            let svn = SpatializedVelvetNoise::design(2, DEFAULT_VELVET_PULSES, sr, 42);
            assert_eq!(svn.nvn_taps().len(), DEFAULT_VELVET_PULSES);
            let l_db = svn.spectral_deviation_db();
            assert!(
                l_db <= MAX_NVN_SPECTRAL_DEVIATION_DB,
                "NVN spectral deviation L={l_db:.4} dB > {MAX_NVN_SPECTRAL_DEVIATION_DB} dB at {sr} Hz"
            );
            let total_nvn_energy: f64 = svn.nvn_taps().iter().map(|t| t.gain * t.gain).sum();
            assert!(
                (total_nvn_energy - 1.0).abs() < 1e-9,
                "NVN energy {total_nvn_energy} != 1.0"
            );
        }
    }

    #[test]
    fn svn_greedy_distribution_equal_energy_and_sum_flatness() {
        for &n_ch in &[2_usize, 4, 8] {
            let svn = SpatializedVelvetNoise::design(n_ch, DEFAULT_VELVET_PULSES, 48_000.0, 7);
            assert_eq!(svn.num_channels(), n_ch);

            let total_pulses: usize = (0..n_ch).map(|c| svn.channel_taps(c).len()).sum();
            assert_eq!(total_pulses, DEFAULT_VELVET_PULSES);

            // Omnidirectional sum preserves NVN flatness <= 0.45 dB
            let sum_l = svn.channel_sum_spectral_deviation_db();
            assert!(
                sum_l <= MAX_NVN_SPECTRAL_DEVIATION_DB,
                "SVN sum L={sum_l:.4} dB > {MAX_NVN_SPECTRAL_DEVIATION_DB} for N={n_ch}"
            );

            // Equal-energy balance and zero-lag orthogonality
            let mut sum_energy = 0.0;
            for c in 0..n_ch {
                let e = svn.channel_energy(c);
                sum_energy += e;
                assert!(
                    (e - 1.0).abs() <= 0.15,
                    "channel {c} energy {e:.4} deviated > 15% from 1.0 (N={n_ch})"
                );
                assert_eq!(svn.channel_taps(c).len(), DEFAULT_VELVET_PULSES / n_ch);
            }
            assert!(
                (sum_energy - n_ch as f64).abs() < 1e-8,
                "total energy {sum_energy} != {n_ch}"
            );

            for a in 0..n_ch {
                for b in (a + 1)..n_ch {
                    assert!(
                        svn.zero_lag_cross_correlation(a, b).abs() < 1e-12,
                        "SVN channels {a},{b} must have zero-lag cross-correlation == 0"
                    );
                }
            }
        }
    }

    #[test]
    fn svn_stereo_and_quad_pairwise_correlation_below_0_22() {
        for &n_ch in &[2_usize, 4] {
            let svn = SpatializedVelvetNoise::design(n_ch, DEFAULT_VELVET_PULSES, 48_000.0, 99);
            let max_rho = svn.max_pairwise_cross_correlation();
            assert!(
                max_rho <= MAX_PAIRWISE_CORRELATION,
                "SVN N={n_ch} max |rho(tau)| = {max_rho:.4} > {MAX_PAIRWISE_CORRELATION}"
            );
        }
    }

    #[test]
    fn nvn_bank_eight_channel_meets_flatness_and_correlation_0_22() {
        let bank = SpatializedVelvetNoise::design_nvn_bank(8, DEFAULT_VELVET_PULSES, 48_000.0, 123);
        assert_eq!(bank.num_channels(), 8);
        for c in 0..8 {
            assert_eq!(bank.channel_taps(c).len(), DEFAULT_VELVET_PULSES);
            let e = bank.channel_energy(c);
            assert!((e - 1.0).abs() < 1e-9, "channel {c} energy {e} != 1.0");
            let l_c = evaluate_third_octave_smoothness(bank.channel_taps(c), 48_000.0);
            assert!(
                l_c <= MAX_NVN_SPECTRAL_DEVIATION_DB,
                "channel {c} NVN L={l_c:.4} dB > {MAX_NVN_SPECTRAL_DEVIATION_DB}"
            );
        }
        let max_rho = bank.max_pairwise_cross_correlation();
        assert!(
            max_rho <= MAX_PAIRWISE_CORRELATION,
            "8-channel NVN bank max |rho(tau)| = {max_rho:.4} > {MAX_PAIRWISE_CORRELATION}"
        );
    }

    #[test]
    fn process_frame_matches_dense_impulse_response_and_zero_realloc() {
        let svn = SpatializedVelvetNoise::design(2, DEFAULT_VELVET_PULSES, 48_000.0, 17);
        let mut scratch = svn.new_scratch();
        let seq_len = svn.sequence_len();

        // Capture internal buffer pointers/capacities to confirm zero reallocation
        let ptr_before = scratch.history[0].as_ptr();
        let cap_before = scratch.history[0].capacity();

        // Feed unit impulse followed by silence in blocks
        let n_total = seq_len + 128;
        let mut input = vec![0.0_f32; n_total];
        input[0] = 1.0;

        let mut out_block = vec![0.0_f32; n_total];
        for (in_chunk, out_chunk) in input.chunks(64).zip(out_block.chunks_mut(64)) {
            svn.process_frame(0, in_chunk, out_chunk, &mut scratch);
        }

        assert_eq!(scratch.history[0].as_ptr(), ptr_before);
        assert_eq!(scratch.history[0].capacity(), cap_before);

        let expected = svn.channel_impulse_response_f32(0);
        for (i, &exp) in expected.iter().enumerate() {
            assert!(
                (out_block[i] - exp).abs() < 1e-6,
                "sample {i}: got {}, expected {exp}",
                out_block[i]
            );
        }
        for (i, &v) in out_block.iter().enumerate().skip(seq_len) {
            assert!(v.abs() < 1e-7, "tail sample {i} non-zero: {v}");
        }

        // Verify process_sample matches channel 1 dense IR
        scratch.reset();
        let expected_r = svn.channel_impulse_response_f32(1);
        for (i, &exp) in expected_r.iter().enumerate().take(seq_len) {
            let x = if i == 0 { 1.0 } else { 0.0 };
            let y = svn.process_sample(1, x, &mut scratch);
            assert!(
                (y - exp).abs() < 1e-6,
                "process_sample ch1[{i}]: got {y}, expected {exp}",
            );
        }
    }

    #[test]
    fn design_is_deterministic() {
        let a = SpatializedVelvetNoise::design(4, DEFAULT_VELVET_PULSES, 48_000.0, 2026);
        let b = SpatializedVelvetNoise::design(4, DEFAULT_VELVET_PULSES, 48_000.0, 2026);
        assert_eq!(a.nvn_taps(), b.nvn_taps());
        for c in 0..4 {
            assert_eq!(a.channel_taps(c), b.channel_taps(c));
        }
    }
}
