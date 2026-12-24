//! ECMA-418-2 envelope extraction, `15-300 Hz` modulation bandpass, adjacent-band
//! cross-correlation, and calibrated `R_90` roughness in `asper`.

#![forbid(unsafe_code)]

use super::gammatone_bark::ECMA_BAND_COUNT;
use super::outer_middle_ear::ECMA_SAMPLE_RATE_HZ;
use num_complex::Complex64;
use rustfft::{Fft, FftPlanner};
use std::f64::consts::PI;
use std::sync::Arc;

/// Decimation factor from `48 kHz` audio to `1500 Hz` modulation rate.
const MOD_DECIM: usize = 32;

/// Modulation envelope sampling rate (`48000 / 32 = 1500 Hz`).
const FS_MOD_HZ: f64 = ECMA_SAMPLE_RATE_HZ / MOD_DECIM as f64;

/// Analysis frame length in modulation samples (`200 ms` at `1500 Hz`).
const FRAME_LEN_MOD: usize = 300;

/// Analysis frame hop in modulation samples (`50 ms` at `1500 Hz`).
const FRAME_HOP_MOD: usize = 75;

/// Zero-padded FFT size for modulation spectrum analysis (`2.93 Hz/bin`).
const MOD_FFT_SIZE: usize = 512;

/// Overall roughness calibration constant (`1 kHz`, `60 dB SPL`, `70 Hz` AM, `m = 1.0` -> `1.00 asper`).
const ECMA_ROUGHNESS_CAL: f64 = 0.168;

/// Output of ECMA-418-2 roughness analysis.
#[derive(Debug, Clone)]
pub struct RoughnessOutput {
    /// 90th-percentile (10% exceedance) roughness `R_90` in `asper`.
    pub r90_asper: f64,
    /// Mean roughness across active frames in `asper`.
    pub mean_asper: f64,
    /// 90th-percentile specific roughness per half-Bark band (`asper / Bark`).
    pub specific_roughness_53: [f64; ECMA_BAND_COUNT],
}

#[derive(Debug, Clone, Copy, Default)]
struct Biquad {
    z1: f64,
    z2: f64,
}

impl Biquad {
    #[inline]
    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f64, c: &[f64; 5]) -> f64 {
        let y = c[0] * x + self.z1;
        self.z1 = c[1] * x - c[3] * y + self.z2;
        self.z2 = c[2] * x - c[4] * y;
        y
    }
}

/// Pre-allocated scratch workspace for ECMA-418-2 modulation roughness.
#[derive(Clone)]
pub struct RoughnessWorkspace {
    mod_hpf: [f64; 5],
    mod_lpf: [f64; 5],
    mod_peak_70: [f64; 5],
    mod_gain_norm: f64,
    mod_fft: Arc<dyn Fft<f64>>,
    hann_win: Vec<f64>,
    fft_buf: Vec<Complex64>,
    fft_scratch: Vec<Complex64>,
    bin_powers: Vec<f64>,
    /// Downsampled DC+AC envelopes `[53 * n_mod]`.
    env_decim: Vec<f64>,
    /// Bandpassed (`15-300 Hz`) AC modulation envelopes `[53 * n_mod]`.
    mod_bp: Vec<f64>,
    /// Reusable frame roughness buffer.
    frame_r: Vec<f64>,
    /// Reusable per-band frame specific roughness buffer `[53 * n_frames]`.
    frame_spec: Vec<f64>,
    /// Reusable quantile scratch buffer.
    sort_scratch: Vec<f64>,
    max_n_mod: usize,
    max_n_frames: usize,
}

impl std::fmt::Debug for RoughnessWorkspace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RoughnessWorkspace")
            .field("max_n_mod", &self.max_n_mod)
            .field("max_n_frames", &self.max_n_frames)
            .finish()
    }
}

impl Default for RoughnessWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl RoughnessWorkspace {
    /// Construct a pre-allocated modulation roughness workspace.
    pub fn new() -> Self {
        let mod_hpf = butterworth_hpf(15.0, FS_MOD_HZ);
        let mod_lpf = butterworth_lpf(260.0, FS_MOD_HZ);
        let mod_peak_70 = peaking_filter(70.0, FS_MOD_HZ, 0.0, 0.85);
        let g70 = cascade_mag_at(&[mod_hpf, mod_lpf, mod_peak_70], 70.0, FS_MOD_HZ);
        let mod_gain_norm = if g70 > 1e-9 { 1.0 / g70 } else { 1.0 };

        let mut planner = FftPlanner::<f64>::new();
        let mod_fft = planner.plan_fft_forward(MOD_FFT_SIZE);
        let scratch_len = mod_fft.get_inplace_scratch_len();
        let hann_win: Vec<f64> = (0..FRAME_LEN_MOD)
            .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f64 / FRAME_LEN_MOD as f64).cos()))
            .collect();

        Self {
            mod_hpf,
            mod_lpf,
            mod_peak_70,
            mod_gain_norm,
            mod_fft,
            hann_win,
            fft_buf: vec![Complex64::new(0.0, 0.0); MOD_FFT_SIZE],
            fft_scratch: vec![Complex64::new(0.0, 0.0); scratch_len],
            bin_powers: vec![0.0; MOD_FFT_SIZE / 2],
            env_decim: Vec::new(),
            mod_bp: Vec::new(),
            frame_r: Vec::new(),
            frame_spec: Vec::new(),
            sort_scratch: Vec::new(),
            max_n_mod: 0,
            max_n_frames: 0,
        }
    }

    /// Pre-allocate scratch buffers for up to `max_samples_48k` samples.
    pub fn prepare(&mut self, max_samples_48k: usize) {
        let n_mod = max_samples_48k.div_ceil(MOD_DECIM).max(1);
        let n_frames = n_mod.div_ceil(FRAME_HOP_MOD).max(1) + 2;
        if n_mod > self.max_n_mod {
            self.env_decim.resize(ECMA_BAND_COUNT * n_mod, 0.0);
            self.mod_bp.resize(ECMA_BAND_COUNT * n_mod, 0.0);
            self.max_n_mod = n_mod;
        }
        if n_frames > self.max_n_frames {
            self.frame_r.resize(n_frames, 0.0);
            self.frame_spec.resize(ECMA_BAND_COUNT * n_frames, 0.0);
            self.sort_scratch.resize(n_frames, 0.0);
            self.max_n_frames = n_frames;
        }
    }

    /// Downsample and modulation-filter one band's analytic envelope (`band_env[0..n_48k]`).
    ///
    /// Performs zero heap allocations once `prepare` has been called.
    pub(crate) fn ingest_band_envelope(&mut self, band_idx: usize, band_env: &[f64], n_mod: usize) {
        debug_assert!(band_idx < ECMA_BAND_COUNT);
        let row_start = band_idx * n_mod;
        if row_start + n_mod > self.env_decim.len() {
            self.env_decim.resize(ECMA_BAND_COUNT * n_mod, 0.0);
            self.mod_bp.resize(ECMA_BAND_COUNT * n_mod, 0.0);
            self.max_n_mod = n_mod;
        }

        let n_48k = band_env.len();
        let env_row = &mut self.env_decim[row_start..row_start + n_mod];
        let bp_row = &mut self.mod_bp[row_start..row_start + n_mod];

        let mut bq_hpf = Biquad::default();
        let mut bq_lpf = Biquad::default();
        let mut bq_pk = Biquad::default();
        bq_hpf.reset();
        bq_lpf.reset();
        bq_pk.reset();

        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;

        for (m, (dst_env, dst_bp)) in env_row.iter_mut().zip(bp_row.iter_mut()).enumerate() {
            let s0 = m * MOD_DECIM;
            let s1 = ((m + 1) * MOD_DECIM).min(n_48k);
            let sum: f64 = band_env[s0..s1].iter().sum();
            let mean = (sum / (s1 - s0).max(1) as f64) * inv_sqrt2;
            *dst_env = mean;

            let mut v = bq_hpf.process(mean, &self.mod_hpf);
            v = bq_lpf.process(v, &self.mod_lpf);
            v = bq_pk.process(v, &self.mod_peak_70);
            *dst_bp = v * self.mod_gain_norm;
        }
    }

    /// Integrate specific roughness across all 53 bands and return `R_90` and `R_mean`.
    ///
    /// Performs zero heap allocations once `prepare` has been called.
    pub(crate) fn finalize(
        &mut self,
        n_mod: usize,
        specific_loudness_53: &[f64; ECMA_BAND_COUNT],
        threshold_pa_53: &[f64; ECMA_BAND_COUNT],
        active_band_mask: &[bool; ECMA_BAND_COUNT],
    ) -> RoughnessOutput {
        if n_mod < 16 {
            return RoughnessOutput {
                r90_asper: 0.0,
                mean_asper: 0.0,
                specific_roughness_53: [0.0; ECMA_BAND_COUNT],
            };
        }

        let win = FRAME_LEN_MOD.min(n_mod);
        let hop = FRAME_HOP_MOD.min(win).max(1);
        let start_m = if n_mod >= 825 { 225 } else { 0 };
        let usable_mod = n_mod - start_m;
        let n_frames = if usable_mod <= win {
            1
        } else {
            ((usable_mod - win) / hop) + 1
        };

        if n_frames > self.frame_r.len() {
            self.frame_r.resize(n_frames, 0.0);
            self.frame_spec.resize(ECMA_BAND_COUNT * n_frames, 0.0);
            self.sort_scratch.resize(n_frames, 0.0);
            self.max_n_frames = n_frames;
        }

        for f in 0..n_frames {
            let f0 = start_m + f * hop;
            let f1 = (f0 + win).min(n_mod);
            let len_f = (f1 - f0).max(1) as f64;

            let mut m_depth = [0.0_f64; ECMA_BAND_COUNT];
            let mut ac_rms = [0.0_f64; ECMA_BAND_COUNT];
            let mut rho_1 = [0.0_f64; ECMA_BAND_COUNT];
            let mut rho_2 = [0.0_f64; ECMA_BAND_COUNT];

            for k in 0..ECMA_BAND_COUNT {
                if !active_band_mask[k] || specific_loudness_53[k] <= 0.0 {
                    continue;
                }
                let row = k * n_mod;
                let dc = self.env_decim[row + f0..row + f1].iter().sum::<f64>() / len_f;
                let p_th = threshold_pa_53[k];
                if dc <= p_th {
                    continue;
                }
                let raw_sq: f64 = self.mod_bp[row + f0..row + f1]
                    .iter()
                    .map(|&v| v * v)
                    .sum::<f64>()
                    / len_f;
                ac_rms[k] = raw_sq.sqrt();

                let eff_rms = {
                    let start = row + f0;
                    let end = row + f1;
                    // Copy slice via temporary borrow split avoided by computing directly
                    // using index range inside modulation_effective_rms_range.
                    self.modulation_effective_rms_range(start, end)
                };
                m_depth[k] = (std::f64::consts::SQRT_2 * eff_rms / (dc + p_th)).min(1.25);
            }

            for k in 0..(ECMA_BAND_COUNT - 1) {
                if ac_rms[k] <= 1e-24 {
                    continue;
                }
                if ac_rms[k + 1] > 1e-24 {
                    rho_1[k] = self.frame_corr(k, k + 1, n_mod, f0, f1, ac_rms[k] * ac_rms[k + 1]);
                }
                if k + 2 < ECMA_BAND_COUNT && ac_rms[k + 2] > 1e-24 {
                    rho_2[k] = self.frame_corr(k, k + 2, n_mod, f0, f1, ac_rms[k] * ac_rms[k + 2]);
                }
            }

            let mut frame_sum = 0.0_f64;
            for k in 0..ECMA_BAND_COUNT {
                if !active_band_mask[k] || m_depth[k] <= 0.0 {
                    self.frame_spec[k * n_frames + f] = 0.0;
                    continue;
                }
                let c_near = (if k > 0 { rho_1[k - 1] } else { 0.0 }).max(rho_1[k]);
                let c_bark = (if k > 1 { rho_2[k - 2] } else { 0.0 }).max(rho_2[k]);
                let adj_corr = (c_near * c_bark).sqrt();

                let n_prime = specific_loudness_53[k].max(0.0);
                let lvl_weight = n_prime.powf(0.26);
                let spec_r =
                    ECMA_ROUGHNESS_CAL * lvl_weight * m_depth[k].powf(1.48) * adj_corr.powf(2.0);
                self.frame_spec[k * n_frames + f] = spec_r;
                frame_sum += 0.5 * spec_r;
            }
            self.frame_r[f] = frame_sum;
        }

        let r90_asper = quantile_90(
            &self.frame_r[..n_frames],
            &mut self.sort_scratch[..n_frames],
        );
        let mean_asper = self.frame_r[..n_frames].iter().sum::<f64>() / n_frames as f64;
        let specific_roughness_53 = std::array::from_fn(|k| {
            let start = k * n_frames;
            quantile_90(
                &self.frame_spec[start..start + n_frames],
                &mut self.sort_scratch[..n_frames],
            )
        });

        RoughnessOutput {
            r90_asper,
            mean_asper,
            specific_roughness_53,
        }
    }

    fn modulation_effective_rms_range(&mut self, start: usize, end: usize) -> f64 {
        let len = end - start;
        if len < 16 {
            return 0.0;
        }
        let win_energy: f64 = if len == FRAME_LEN_MOD {
            self.hann_win.iter().map(|&w| w * w).sum()
        } else {
            len as f64 * 0.375
        };

        for (i, slot) in self.fft_buf[..len].iter_mut().enumerate() {
            let w = if len == FRAME_LEN_MOD {
                self.hann_win[i]
            } else {
                0.5 * (1.0 - (2.0 * PI * i as f64 / len as f64).cos())
            };
            *slot = Complex64::new(self.mod_bp[start + i] * w, 0.0);
        }
        for slot in &mut self.fft_buf[len..MOD_FFT_SIZE] {
            *slot = Complex64::new(0.0, 0.0);
        }
        self.mod_fft
            .process_with_scratch(&mut self.fft_buf, &mut self.fft_scratch);

        let b_lo = ((15.0 * MOD_FFT_SIZE as f64 / FS_MOD_HZ).floor() as usize).max(1);
        let b_med_hi =
            ((150.0 * MOD_FFT_SIZE as f64 / FS_MOD_HZ).ceil() as usize).min(MOD_FFT_SIZE / 2 - 1);
        let b_hi =
            ((300.0 * MOD_FFT_SIZE as f64 / FS_MOD_HZ).ceil() as usize).min(MOD_FFT_SIZE / 2 - 1);
        let n_med_bins = (b_med_hi - b_lo + 1).max(1);

        let norm = 2.0 / (MOD_FFT_SIZE as f64 * win_energy.max(1.0));
        for (idx, bin_idx) in (b_lo..=b_med_hi).enumerate() {
            let c = self.fft_buf[bin_idx];
            self.bin_powers[idx] = (c.re * c.re + c.im * c.im) * norm;
        }
        self.bin_powers[..n_med_bins].sort_by(f64::total_cmp);
        let trim_n = (n_med_bins * 3 / 4).max(1);
        let lower75_mean = self.bin_powers[..trim_n].iter().sum::<f64>() / trim_n as f64;

        // Suppress stochastic broadband modulation floor estimated from the lower-75% trimmed
        // mean over [15, 150] Hz (immune to narrowband AM peaks, low sampling variance), then
        // apply auditory roughness frequency weighting peaking at 70 Hz.
        let noise_est = 9.2 * lower75_mean;
        let mut weighted_power = 0.0_f64;
        for (offset, c) in self.fft_buf[b_lo..=b_hi].iter().enumerate() {
            let bin_idx = b_lo + offset;
            let p = (c.re * c.re + c.im * c.im) * norm;
            let clean_p = (p - noise_est).max(0.0);
            let f_mod = bin_idx as f64 * (FS_MOD_HZ / MOD_FFT_SIZE as f64);
            let r = f_mod / 70.0;
            let w_mod = (r * (1.0 - r).exp()).clamp(0.0, 1.0);
            weighted_power += clean_p * w_mod * w_mod;
        }
        weighted_power.sqrt()
    }

    fn frame_corr(
        &self,
        band_a: usize,
        band_b: usize,
        n_mod: usize,
        f0: usize,
        f1: usize,
        denom: f64,
    ) -> f64 {
        let len_f = (f1 - f0).max(1) as f64;
        let seg_a = &self.mod_bp[band_a * n_mod + f0..band_a * n_mod + f1];
        let seg_b = &self.mod_bp[band_b * n_mod + f0..band_b * n_mod + f1];
        let cross: f64 = seg_a
            .iter()
            .zip(seg_b.iter())
            .map(|(&a, &b)| a * b)
            .sum::<f64>()
            / len_f;
        (cross / denom).clamp(0.0, 1.0)
    }
}

fn quantile_90(values: &[f64], scratch: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    scratch.copy_from_slice(values);
    scratch.sort_by(f64::total_cmp);
    let idx_f = 0.90 * (values.len() - 1) as f64;
    let lo = idx_f.floor() as usize;
    let hi = idx_f.ceil() as usize;
    let frac = idx_f - lo as f64;
    scratch[lo] * (1.0 - frac) + scratch[hi] * frac
}

fn butterworth_hpf(fc: f64, fs: f64) -> [f64; 5] {
    let w0 = 2.0 * PI * fc / fs;
    let cosw = w0.cos();
    let alpha = w0.sin() / std::f64::consts::SQRT_2;
    let b0 = 0.5 * (1.0 + cosw);
    let b1 = -(1.0 + cosw);
    let b2 = b0;
    let a0 = 1.0 + alpha;
    [
        b0 / a0,
        b1 / a0,
        b2 / a0,
        (-2.0 * cosw) / a0,
        (1.0 - alpha) / a0,
    ]
}

fn butterworth_lpf(fc: f64, fs: f64) -> [f64; 5] {
    let w0 = 2.0 * PI * fc / fs;
    let cosw = w0.cos();
    let alpha = w0.sin() / std::f64::consts::SQRT_2;
    let b0 = 0.5 * (1.0 - cosw);
    let b1 = 1.0 - cosw;
    let b2 = b0;
    let a0 = 1.0 + alpha;
    [
        b0 / a0,
        b1 / a0,
        b2 / a0,
        (-2.0 * cosw) / a0,
        (1.0 - alpha) / a0,
    ]
}

fn peaking_filter(fc: f64, fs: f64, db_gain: f64, q: f64) -> [f64; 5] {
    let a = 10.0_f64.powf(db_gain / 40.0);
    let w0 = 2.0 * PI * fc / fs;
    let cosw = w0.cos();
    let alpha = w0.sin() / (2.0 * q);
    let b0 = 1.0 + alpha * a;
    let b1 = -2.0 * cosw;
    let b2 = 1.0 - alpha * a;
    let a0 = 1.0 + alpha / a;
    let a1 = -2.0 * cosw;
    let a2 = 1.0 - alpha / a;
    [b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0]
}

fn cascade_mag_at(sections: &[[f64; 5]], freq_hz: f64, fs: f64) -> f64 {
    let w = 2.0 * PI * freq_hz / fs;
    let z1 = Complex64::new(w.cos(), -w.sin());
    let z2 = z1 * z1;
    let mut acc = Complex64::new(1.0, 0.0);
    for c in sections {
        let num = Complex64::new(c[0], 0.0) + z1 * c[1] + z2 * c[2];
        let den = Complex64::new(1.0, 0.0) + z1 * c[3] + z2 * c[4];
        acc *= num / den;
    }
    acc.norm()
}
