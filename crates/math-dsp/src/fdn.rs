//! Feedback Delay Network (FDN) for Late Reverb Synthesis
//!
//! Provides a parametric late reverb tail using N delay lines with a unitary
//! feedback matrix. Used by the binaural plugin to extend early reflections
//! into a full room impulse response.
//!
//! Design: Hadamard feedback matrix (energy-preserving), mutually-prime delay
//! lengths, per-line 1-pole absorption filters for frequency-dependent decay.
//!
//! Reference: Jot, J.M. & Chaigne, A. (1991). "Digital Delay Networks for
//! Designing Artificial Reverberators."

use crate::velvet::{DEFAULT_VELVET_PULSES, SpatializedVelvetNoise, VelvetScratch};

const DEFAULT_FDN_VELVET_SEED: u64 = 0x517C_C1B7_2722_0A95;

/// Unitary scattering matrix family used by [`Fdn`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FeedbackMatrixKind {
    /// Sylvester–Hadamard matrix applied via $O(N \log N)$ Fast Walsh–Hadamard Transform.
    #[default]
    Hadamard,
    /// Unitary Householder reflection `I - (2/N) * 1 * 1^T` applied in $O(N)$.
    Householder,
}

/// Maximum number of FDN delay lines (power of 2).
const MAX_FDN_LINES: usize = 256;

/// Feedback Delay Network for late reverb synthesis.
///
/// N delay lines (default 8) with a unitary Hadamard ($O(N \log N)$ FWHT) or
/// Householder ($O(N)$) mixing matrix for energy-preserving feedback, per-line
/// lowpass absorption for frequency-dependent decay, and stereo output tapping.
pub struct Fdn {
    num_lines: usize,
    /// Single contiguous delay buffer storing all `num_lines` lines back-to-back.
    delay_slab: Vec<f32>,
    /// Starting offset of each delay line within `delay_slab`.
    line_offsets: Vec<usize>,
    delay_lengths: Vec<usize>,
    write_positions: Vec<usize>,
    /// Active fast scattering transform
    matrix_kind: FeedbackMatrixKind,
    /// Pre-computed `1 / sqrt(N)` normalization factor for FWHT
    hadamard_scale: f32,
    /// Per-line feedback gains (< 1.0 for stability)
    feedback_gains: Vec<f32>,
    /// Per-line 1-pole lowpass absorption: state
    absorption_state: Vec<f32>,
    /// Per-line absorption coefficient (0..1, higher = more HF damping)
    absorption_coeff: Vec<f32>,
    /// Input gains per delay line
    input_gains: Vec<f32>,
    /// Output taps: [line][2] for stereo (left, right)
    output_gains: Vec<[f32; 2]>,
    /// Pre-allocated scratch for reading delay line outputs before feedback
    scratch: Vec<f32>,
    /// Pre-allocated scratch for fast mixed feedback vector
    mixed: Vec<f32>,
    /// Latch set when the ±4.0 output safety clamp engages. Sticky until
    /// cleared with [`reset`][Self::reset] or [`clear_saturation`][Self::clear_saturation];
    /// a set flag means the tail was clamped (possible instability), not clean.
    saturated: bool,
    /// Number of `process_stereo` calls in which the clamp engaged.
    saturated_count: u64,
    /// Configured sample rate in Hz (used to design/refresh optional velvet decorrelator).
    sample_rate: f64,
    /// Opt-in spatialized velvet-noise late-diffusion/output-decorrelation (`000513`).
    use_spatialized_velvet: bool,
    /// Seed for the opt-in stereo `SpatializedVelvetNoise` output decorrelator.
    velvet_seed: u64,
    /// Stereo 32-pulse `SpatializedVelvetNoise` decorrelator (lazily built when enabled).
    spatialized_velvet: Option<SpatializedVelvetNoise>,
    /// Pre-allocated circular scratch buffer for zero-allocation `process_stereo`.
    velvet_scratch: Option<VelvetScratch>,
}

/// Map a non-finite mono mix to 0.0 before it enters the feedback network.
#[inline]
fn sanitize_mono(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

impl Fdn {
    /// Create a new FDN with `num_lines` delay lines.
    ///
    /// `num_lines` must be a power of 2 (for Hadamard matrix). Typical: 8 or 16.
    pub fn new<S: Into<f64>>(num_lines: usize, sample_rate: S) -> Self {
        let sample_rate_f64 = sample_rate.into();
        let safe_sr = if sample_rate_f64.is_finite() && sample_rate_f64 > 0.0 {
            sample_rate_f64
        } else {
            48_000.0
        };
        let num_lines = num_lines
            .clamp(2, MAX_FDN_LINES)
            .next_power_of_two()
            .min(MAX_FDN_LINES);

        // Mutually-prime delay lengths based on room size ~medium room
        let base_delays = prime_delays(num_lines, sample_rate_f64);
        let (delay_slab, line_offsets) = build_delay_slab(&base_delays);

        let scale = 1.0 / (num_lines as f32).sqrt();

        // Distribute input and output across lines
        let input_gains = vec![scale; num_lines];
        let output_gains: Vec<[f32; 2]> = (0..num_lines)
            .map(|i| {
                let angle = std::f32::consts::PI * i as f32 / num_lines as f32;
                [angle.cos(), angle.sin()]
            })
            .collect();

        Self {
            num_lines,
            delay_slab,
            line_offsets,
            delay_lengths: base_delays,
            write_positions: vec![0; num_lines],
            matrix_kind: FeedbackMatrixKind::Hadamard,
            hadamard_scale: scale,
            feedback_gains: vec![0.7; num_lines],
            absorption_state: vec![0.0; num_lines],
            absorption_coeff: vec![0.3; num_lines],
            input_gains,
            output_gains,
            scratch: vec![0.0; num_lines],
            mixed: vec![0.0; num_lines],
            saturated: false,
            saturated_count: 0,
            sample_rate: safe_sr,
            use_spatialized_velvet: false,
            velvet_seed: DEFAULT_FDN_VELVET_SEED,
            spatialized_velvet: None,
            velvet_scratch: None,
        }
    }

    /// Enable or disable opt-in [`SpatializedVelvetNoise`] stereo output
    /// decorrelation (builder pattern, defaults to `false`).
    #[must_use]
    pub fn with_spatialized_velvet(mut self, enabled: bool) -> Self {
        self.set_spatialized_velvet(enabled);
        self
    }

    /// Enable or disable opt-in [`SpatializedVelvetNoise`] stereo output
    /// decorrelation with an explicit deterministic seed.
    #[must_use]
    pub fn with_spatialized_velvet_seeded(mut self, enabled: bool, seed: u64) -> Self {
        self.velvet_seed = seed;
        self.spatialized_velvet = None;
        self.velvet_scratch = None;
        self.set_spatialized_velvet(enabled);
        self
    }

    /// Enable or disable opt-in [`SpatializedVelvetNoise`] stereo output
    /// decorrelation at runtime.
    pub fn set_spatialized_velvet(&mut self, enabled: bool) {
        if enabled && !self.use_spatialized_velvet {
            if self.spatialized_velvet.is_none() {
                let svn = SpatializedVelvetNoise::design(
                    2,
                    DEFAULT_VELVET_PULSES,
                    self.sample_rate,
                    self.velvet_seed,
                );
                self.velvet_scratch = Some(svn.new_scratch());
                self.spatialized_velvet = Some(svn);
            } else if let Some(scratch) = &mut self.velvet_scratch {
                scratch.reset();
            }
        }
        self.use_spatialized_velvet = enabled;
    }

    /// Whether opt-in [`SpatializedVelvetNoise`] output decorrelation is enabled.
    #[must_use]
    pub const fn use_spatialized_velvet(&self) -> bool {
        self.use_spatialized_velvet
    }

    /// Select the unitary feedback scattering matrix (`Hadamard` FWHT or `Householder`).
    ///
    /// Performs zero heap allocations because scattering runs matrix-free via
    /// FWHT or Householder reflection.
    pub fn set_feedback_matrix_kind(&mut self, kind: FeedbackMatrixKind) {
        self.matrix_kind = kind;
    }

    /// Active feedback scattering matrix family.
    #[must_use]
    pub const fn feedback_matrix_kind(&self) -> FeedbackMatrixKind {
        self.matrix_kind
    }

    /// Configure room parameters.
    ///
    /// `rt60`: Reverb time in seconds (0.1 - 10.0)
    /// `damping`: HF damping (0.0 = bright, 1.0 = dark)
    /// `size`: Room size factor (0.5 = small, 2.0 = large)
    pub fn set_room_params<S: Into<f64>>(
        &mut self,
        rt60: f32,
        damping: f32,
        size: f32,
        sample_rate: S,
    ) {
        let sample_rate = sample_rate.into();
        let safe_size = if size.is_finite() {
            size.clamp(0.0, 10.0)
        } else {
            1.0
        };

        if sample_rate.is_finite() && sample_rate > 0.0 {
            if (sample_rate - self.sample_rate).abs() > 1e-6 {
                self.sample_rate = sample_rate;
                if self.use_spatialized_velvet {
                    let svn = SpatializedVelvetNoise::design(
                        2,
                        DEFAULT_VELVET_PULSES,
                        self.sample_rate,
                        self.velvet_seed,
                    );
                    self.velvet_scratch = Some(svn.new_scratch());
                    self.spatialized_velvet = Some(svn);
                } else {
                    self.spatialized_velvet = None;
                    self.velvet_scratch = None;
                }
            }
            // Scale delay lengths by room size, rebuilding the contiguous slab only if needed
            let base_delays = prime_delays(self.num_lines, sample_rate);
            let mut new_lengths = Vec::with_capacity(self.num_lines);
            let mut changed = false;
            for (i, &base) in base_delays.iter().enumerate() {
                let new_len = ((base as f64 * f64::from(safe_size)) as usize).max(1);
                if new_len != self.delay_lengths[i] {
                    changed = true;
                }
                new_lengths.push(new_len);
            }
            if changed {
                let (mut new_slab, new_offsets) = build_delay_slab(&new_lengths);
                for i in 0..self.num_lines {
                    let copy_len = self.delay_lengths[i].min(new_lengths[i]);
                    let old_start = self.line_offsets[i];
                    let new_start = new_offsets[i];
                    new_slab[new_start..new_start + copy_len]
                        .copy_from_slice(&self.delay_slab[old_start..old_start + copy_len]);
                    self.write_positions[i] %= new_lengths[i];
                }
                self.delay_slab = new_slab;
                self.line_offsets = new_offsets;
                self.delay_lengths = new_lengths;
            }

            // Per-line feedback gain from RT60 (Jot & Chaigne): each line must
            // decay by 60 dB over `rt60` seconds, and line `i` applies its gain
            // once per `m_i` samples, so g_i = 10^(-3 * m_i / (RT60 * SR)).
            // Non-finite or non-positive RT60 zeroes feedback gains cleanly.
            let rt60_samples = if rt60.is_finite() && rt60 > 0.0 {
                f64::from(rt60) * sample_rate
            } else {
                0.0
            };
            for (i, &len) in self.delay_lengths.iter().enumerate() {
                self.feedback_gains[i] = if rt60_samples > 0.0 {
                    10.0_f64
                        .powf(-3.0 * len as f64 / rt60_samples)
                        .clamp(0.0, 0.999) as f32
                } else {
                    0.0
                };
            }
        } else {
            self.feedback_gains.fill(0.0);
        }

        // Absorption from damping (guard non-finite so absorption_coeff cannot be poisoned)
        let damp = if damping.is_finite() {
            damping.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.absorption_coeff.fill(damp * 0.6 + 0.1); // 0.1 (bright) to 0.7 (dark)
    }

    /// Process one stereo sample pair through the FDN.
    ///
    /// Input is mixed into all delay lines. Output is tapped from all lines.
    ///
    /// A non-finite channel (`NaN` or `+/-infinity`) is treated as `0.0`
    /// before mixing, so one bad sample cannot be written into every delay
    /// line and poison the feedback tail indefinitely.
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let n = self.num_lines;
        let left = if left.is_finite() { left } else { 0.0 };
        let right = if right.is_finite() { right } else { 0.0 };
        // Halve before summing so two finite `f32::MAX` channels do not
        // overflow `left + right` to infinity and collapse to 0.0.
        let mono_in = sanitize_mono(left * 0.5 + right * 0.5);

        // Read current outputs from contiguous delay slab
        for i in 0..n {
            let idx = self.line_offsets[i] + self.write_positions[i];
            self.scratch[i] = self.delay_slab[idx];
        }

        // Apply unitary feedback scattering in O(N log N) (FWHT) or O(N) (Householder).
        self.mixed.copy_from_slice(&self.scratch);
        match self.matrix_kind {
            FeedbackMatrixKind::Hadamard => {
                fwht_in_place(&mut self.mixed, self.hadamard_scale);
            }
            FeedbackMatrixKind::Householder => {
                householder_in_place(&mut self.mixed);
            }
        }

        // Apply per-line feedback gain, 1-pole absorption, and write back to delay lines.
        for i in 0..n {
            let input = mono_in * self.input_gains[i];
            let fb = self.mixed[i] * self.feedback_gains[i];

            // 1-pole absorption: lowpass the feedback, keeping internal state
            // bounded below f32 overflow so FWHT/Householder sums stay finite.
            let alpha = self.absorption_coeff[i];
            let next_abs = alpha * self.absorption_state[i] + (1.0 - alpha) * fb;
            self.absorption_state[i] = if next_abs.is_finite() {
                next_abs.clamp(-1.0e30, 1.0e30)
            } else {
                0.0
            };

            // Write to contiguous delay slab (branchless wrap avoids integer division)
            let pos = self.write_positions[i];
            let idx = self.line_offsets[i] + pos;
            let next_dl = input + self.absorption_state[i];
            self.delay_slab[idx] = if next_dl.is_finite() {
                next_dl.clamp(-1.0e30, 1.0e30)
            } else {
                0.0
            };
            let next = pos + 1;
            self.write_positions[i] = if next == self.delay_lengths[i] {
                0
            } else {
                next
            };
        }

        // Tap outputs (stereo)
        let mut out_l = 0.0;
        let mut out_r = 0.0;
        for i in 0..n {
            out_l += self.scratch[i] * self.output_gains[i][0];
            out_r += self.scratch[i] * self.output_gains[i][1];
        }

        if self.use_spatialized_velvet
            && let (Some(svn), Some(v_scratch)) =
                (&self.spatialized_velvet, &mut self.velvet_scratch)
        {
            out_l = svn.process_sample(0, out_l, v_scratch);
            out_r = svn.process_sample(1, out_r, v_scratch);
        }

        // Safety clamp: ±4 gives ~24 dB of headroom above unity, which is
        // enough for dense late reverb while preventing runaway feedback from
        // producing non-finite output if the FDN matrix becomes unstable.
        // Latch the saturation flag (and count) when the clamp engages so
        // callers can detect instability instead of it being masked silently.
        let clamped_l = if out_l.is_nan() {
            0.0
        } else {
            out_l.clamp(-4.0, 4.0)
        };
        let clamped_r = if out_r.is_nan() {
            0.0
        } else {
            out_r.clamp(-4.0, 4.0)
        };
        if clamped_l != out_l || clamped_r != out_r {
            self.saturated = true;
            self.saturated_count = self.saturated_count.saturating_add(1);
        }
        (clamped_l, clamped_r)
    }

    /// Whether the output safety clamp has engaged since construction, the
    /// last [`reset`][Self::reset], or the last
    /// [`clear_saturation`][Self::clear_saturation]. A `true` value signals
    /// the tail was clamped (possible instability), not clean output.
    pub fn saturated(&self) -> bool {
        self.saturated
    }

    /// Number of `process_stereo` calls in which the safety clamp engaged.
    pub fn saturated_count(&self) -> u64 {
        self.saturated_count
    }

    /// Clear the saturation latch and counter without touching audio state.
    pub fn clear_saturation(&mut self) {
        self.saturated = false;
        self.saturated_count = 0;
    }

    /// Evaluate entry `(row, col)` of the active unitary feedback matrix on demand
    /// without materializing an $N^2$ heap allocation.
    #[inline]
    fn feedback_matrix_entry(&self, row: usize, col: usize) -> f32 {
        match self.matrix_kind {
            FeedbackMatrixKind::Hadamard => {
                if (row & col).count_ones() & 1 == 0 {
                    self.hadamard_scale
                } else {
                    -self.hadamard_scale
                }
            }
            FeedbackMatrixKind::Householder => {
                let off = -2.0 / self.num_lines as f32;
                if row == col { 1.0 + off } else { off }
            }
        }
    }

    /// Check that the feedback matrix is unitary (orthonormal rows, i.e.
    /// `M * M^T == I` within `tol`). Computes entries on demand with zero heap allocations.
    pub fn is_feedback_matrix_unitary(&self, tol: f32) -> bool {
        if !tol.is_finite() || tol < 0.0 {
            return false;
        }
        let n = self.num_lines;
        for i in 0..n {
            for j in 0..n {
                let mut dot = 0.0_f32;
                for k in 0..n {
                    dot += self.feedback_matrix_entry(i, k) * self.feedback_matrix_entry(j, k);
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                let diff = (dot - expected).abs();
                if diff.is_nan() || diff > tol {
                    return false;
                }
            }
        }
        true
    }

    /// Reset all delay line state.
    pub fn reset(&mut self) {
        self.delay_slab.fill(0.0);
        self.write_positions.fill(0);
        self.absorption_state.fill(0.0);
        self.saturated = false;
        self.saturated_count = 0;
        if let Some(scratch) = &mut self.velvet_scratch {
            scratch.reset();
        }
    }
}

/// Allocate a single contiguous delay buffer and per-line starting offsets.
fn build_delay_slab(lengths: &[usize]) -> (Vec<f32>, Vec<usize>) {
    let mut offsets = Vec::with_capacity(lengths.len());
    let mut total = 0usize;
    for &len in lengths {
        offsets.push(total);
        total = total.saturating_add(len);
    }
    (vec![0.0; total], offsets)
}

/// In-place normalized Fast Walsh–Hadamard Transform in O(N log N).
/// `buf.len()` must be a power of 2.
#[inline]
fn fwht_in_place(buf: &mut [f32], scale: f32) {
    let n = buf.len();
    let mut half = 1;
    while half < n {
        let step = half << 1;
        let mut base = 0;
        while base < n {
            for j in 0..half {
                let u = buf[base + j];
                let v = buf[base + j + half];
                buf[base + j] = u + v;
                buf[base + j + half] = u - v;
            }
            base += step;
        }
        half = step;
    }
    for v in buf.iter_mut() {
        *v *= scale;
    }
}

/// In-place unitary Householder reflection `y_i = x_i - (2/N) * sum(x)` in O(N).
#[inline]
fn householder_in_place(buf: &mut [f32]) {
    let n = buf.len();
    let sum: f32 = buf.iter().copied().sum();
    let shift = (2.0 / n as f32) * sum;
    for v in buf.iter_mut() {
        *v -= shift;
    }
}

/// Generate a unitary Householder matrix `I - (2/N) * 1 * 1^T` (flattened, row-major) for tests.
#[cfg(test)]
fn householder_flat(n: usize) -> Vec<f32> {
    let off = -2.0 / n as f32;
    let mut h = vec![off; n * n];
    for i in 0..n {
        h[i * n + i] += 1.0;
    }
    h
}

/// Generate a Hadamard matrix of size N (flattened, row-major) for reference tests.
/// N must be a power of 2. The matrix is normalized by 1/sqrt(N).
#[cfg(test)]
fn hadamard_flat(n: usize) -> Vec<f32> {
    let mut h = vec![0.0f32; n * n];
    h[0] = 1.0;

    let mut size = 1;
    while size < n {
        // Copy top-left quadrant to other three quadrants
        for i in 0..size {
            for j in 0..size {
                let val = h[i * n + j];
                h[i * n + (j + size)] = val; // top-right
                h[(i + size) * n + j] = val; // bottom-left
                h[(i + size) * n + (j + size)] = -val; // bottom-right (negated)
            }
        }
        size *= 2;
    }

    // Normalize
    let scale = 1.0 / (n as f32).sqrt();
    for v in &mut h {
        *v *= scale;
    }
    h
}

/// Generate mutually-prime delay lengths for N delay lines.
/// Uses small primes scaled to produce delays in the 20-80ms range.
fn prime_delays(n: usize, sample_rate: f64) -> Vec<usize> {
    let safe_sr = if sample_rate.is_finite() && sample_rate > 0.0 {
        sample_rate.min(2_000_000.0)
    } else {
        48_000.0
    };

    // Target delay range: 20-80ms
    let min_samples = (0.020 * safe_sr) as usize;
    let max_samples = (0.080 * safe_sr) as usize;

    // Primes in [min_samples, max_samples]
    let primes: Vec<usize> = (min_samples..=max_samples)
        .filter(|&n| is_prime(n))
        .collect();

    // Pick N evenly-spaced primes
    if primes.len() >= n {
        (0..n).map(|i| primes[(i * primes.len()) / n]).collect()
    } else {
        // Fallback: generate N strictly increasing primes starting near min_samples
        let mut delays = Vec::with_capacity(n);
        let mut cur = next_prime(min_samples.max(2));
        for _ in 0..n {
            delays.push(cur);
            cur = next_prime(cur.saturating_add(1));
        }
        delays
    }
}

fn is_prime(n: usize) -> bool {
    if n < 2 {
        return false;
    }
    if n < 4 {
        return true;
    }
    if n.is_multiple_of(2) || n.is_multiple_of(3) {
        return false;
    }
    let mut i = 5;
    while i * i <= n {
        if n.is_multiple_of(i) || n.is_multiple_of(i + 2) {
            return false;
        }
        i += 6;
    }
    true
}

fn next_prime(n: usize) -> usize {
    let mut p = n;
    while !is_prime(p) {
        p += 1;
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hadamard_orthogonal() {
        let n = 4;
        let h = hadamard_flat(n);
        // H * H^T should be identity (since H is normalized)
        for i in 0..n {
            for j in 0..n {
                let mut dot = 0.0;
                for k in 0..n {
                    dot += h[i * n + k] * h[j * n + k];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1e-5,
                    "H*H^T[{i}][{j}] = {dot}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn test_fdn_energy_decay() {
        let mut fdn = Fdn::new(8, 48000);
        fdn.set_room_params(1.0, 0.3, 1.0, 48000);

        // Feed impulse
        let (l, r) = fdn.process_stereo(1.0, 1.0);
        let _ = (l, r);

        // Process silence and measure energy decay
        let mut energy = 0.0f32;
        for _ in 0..48000 {
            let (l, r) = fdn.process_stereo(0.0, 0.0);
            energy += l * l + r * r;
        }

        // Should have produced some reverb energy
        assert!(energy > 0.01, "FDN produced no energy: {energy}");
        // But energy should be finite (stable)
        assert!(energy.is_finite(), "FDN energy is not finite");
    }

    /// Regression test: per-line feedback gains must give each delay line
    /// `g_i = 10^(-3*m_i/(RT60*fs))`, so the measured energy decay matches
    /// the requested RT60. A single global gain derived from the average
    /// delay makes short lines decay too fast and long lines too slowly,
    /// skewing the measured RT60 of the tail.
    #[test]
    fn test_fdn_rt60_matches_requested() {
        let sample_rate = 48000u32;
        let rt60 = 1.0f32;
        let mut fdn = Fdn::new(8, sample_rate);
        fdn.set_room_params(rt60, 0.0, 1.0, sample_rate);

        // Impulse excitation
        fdn.process_stereo(1.0, 1.0);

        // Measure output energy per 50ms block over 1.5s of decay
        let block = (0.05 * sample_rate as f32) as usize;
        let n_blocks = 30;
        let mut block_db = Vec::with_capacity(n_blocks);
        for _ in 0..n_blocks {
            let mut energy = 0.0f64;
            for _ in 0..block {
                let (l, r) = fdn.process_stereo(0.0, 0.0);
                energy += (l * l + r * r) as f64;
            }
            block_db.push(10.0 * energy.max(1e-15).log10());
        }

        // Least-squares slope (dB/s) over the decaying region
        let fit_start = 2; // skip impulse transient
        let fit_end = 20; // stay above the numerical noise floor
        let n = (fit_end - fit_start) as f64;
        let xs: Vec<f64> = (fit_start..fit_end)
            .map(|b| (b as f64 + 0.5) * block as f64 / sample_rate as f64)
            .collect();
        let ys = &block_db[fit_start..fit_end];
        let mean_x = xs.iter().sum::<f64>() / n;
        let mean_y = ys.iter().sum::<f64>() / n;
        let mut cov = 0.0;
        let mut var = 0.0;
        for (x, y) in xs.iter().zip(ys) {
            cov += (x - mean_x) * (y - mean_y);
            var += (x - mean_x) * (x - mean_x);
        }
        let slope_db_per_s = cov / var;
        let t60_est = -60.0 / slope_db_per_s;

        let rel_err = (t60_est - rt60 as f64).abs() / rt60 as f64;
        assert!(
            rel_err < 0.10,
            "Measured T60 {t60_est:.3}s deviates from requested {rt60}s by {:.1}%",
            rel_err * 100.0
        );
    }

    /// Per Jot & Chaigne, each delay line needs its own feedback gain
    /// g_i = 10^(-3*m_i/(RT60*fs)): line `i` applies its gain once per
    /// `m_i` samples, so a single global gain can only be correct for one
    /// delay length.
    #[test]
    fn test_fdn_per_line_gains_follow_rt60_formula() {
        let sample_rate = 48000u32;
        let rt60 = 1.5f32;
        let mut fdn = Fdn::new(8, sample_rate);
        fdn.set_room_params(rt60, 0.3, 1.0, sample_rate);

        let rt60_samples = rt60 * sample_rate as f32;
        let mut distinct = std::collections::HashSet::new();
        for (i, &len) in fdn.delay_lengths.iter().enumerate() {
            let expected = 10.0_f32.powf(-3.0 * len as f32 / rt60_samples);
            assert!(
                (fdn.feedback_gains[i] - expected).abs() < 1e-6,
                "line {i} (delay {len}): gain {}, expected {expected}",
                fdn.feedback_gains[i]
            );
            distinct.insert(fdn.feedback_gains[i].to_bits());
        }
        // With mutually-prime delay lengths spread over 20-80ms, the gains
        // must actually differ per line (a global gain fails this).
        assert!(
            distinct.len() == fdn.num_lines,
            "expected per-line gains, got {} distinct value(s) for {} lines",
            distinct.len(),
            fdn.num_lines
        );
    }

    #[test]
    fn test_fdn_stability() {
        let mut fdn = Fdn::new(8, 48000);
        fdn.set_room_params(3.0, 0.5, 1.5, 48000);

        // Process many frames with input
        for _ in 0..96000 {
            let (l, r) = fdn.process_stereo(0.01, 0.01);
            assert!(
                l.is_finite() && r.is_finite(),
                "Non-finite output: {l}, {r}"
            );
            assert!(l.abs() < 5.0 && r.abs() < 5.0, "Output too large: {l}, {r}");
        }
    }

    #[test]
    fn test_fdn_saturation_flag_and_unitary_helper() {
        let mut fdn = Fdn::new(8, 48000);
        // Fresh FDN: no saturation, and the default Hadamard matrix is unitary.
        assert!(!fdn.saturated());
        assert_eq!(fdn.saturated_count(), 0);
        assert!(fdn.is_feedback_matrix_unitary(1e-5));

        // Drive hard enough to engage the ±4.0 clamp.
        let mut hit = false;
        for _ in 0..4096 {
            fdn.process_stereo(10.0, 10.0);
            if fdn.saturated() {
                hit = true;
                break;
            }
        }
        assert!(hit, "saturation flag never engaged under hot input");
        assert!(fdn.saturated_count() > 0);

        // Clearing the latch preserves audio state handling; reset clears too.
        fdn.clear_saturation();
        assert!(!fdn.saturated());
        assert_eq!(fdn.saturated_count(), 0);

        // A scaled (non-unitary) matrix must fail validation.
        let mut scaled = Fdn::new(4, 48000);
        assert!(scaled.is_feedback_matrix_unitary(1e-5));
        scaled.hadamard_scale *= 2.0;
        assert!(!scaled.is_feedback_matrix_unitary(1e-5));
    }

    #[test]
    fn test_fdn_reset() {
        let mut fdn = Fdn::new(4, 48000);
        fdn.process_stereo(1.0, 1.0);
        fdn.reset();
        let (l, r) = fdn.process_stereo(0.0, 0.0);
        assert!(
            l.abs() < 1e-10 && r.abs() < 1e-10,
            "State not cleared: {l}, {r}"
        );
    }

    #[test]
    fn test_prime_delays() {
        let delays = prime_delays(8, 48000.0);
        assert_eq!(delays.len(), 8);
        // All should be prime
        for &d in &delays {
            assert!(is_prime(d), "{d} is not prime");
        }
        // All should be in 20-80ms range
        for &d in &delays {
            assert!((960..=3840).contains(&d), "Delay {d} out of range");
        }
    }

    #[test]
    fn test_prime_delays_fallback_distinct_primes() {
        let delays = prime_delays(128, 8000.0);
        assert_eq!(delays.len(), 128);
        let uniq: std::collections::HashSet<usize> = delays.iter().copied().collect();
        assert_eq!(uniq.len(), 128, "fallback prime delays must be distinct");
        for &d in &delays {
            assert!(is_prime(d), "{d} is not prime");
        }
    }

    #[test]
    fn test_fwht_and_householder_match_dense_matrices() {
        let x = [0.3_f32, -0.7, 0.5, 0.9, -0.2, 0.1, -0.4, 0.6];
        let n = x.len();

        let h_dense = hadamard_flat(n);
        let mut y_fwht = x;
        fwht_in_place(&mut y_fwht, 1.0 / (n as f32).sqrt());
        for i in 0..n {
            let mut dot = 0.0_f32;
            for j in 0..n {
                dot += h_dense[i * n + j] * x[j];
            }
            assert!((y_fwht[i] - dot).abs() < 1e-6);
        }

        let hh_dense = householder_flat(n);
        let mut y_hh = x;
        householder_in_place(&mut y_hh);
        for i in 0..n {
            let mut dot = 0.0_f32;
            for j in 0..n {
                dot += hh_dense[i * n + j] * x[j];
            }
            assert!((y_hh[i] - dot).abs() < 1e-6);
        }

        let mut fdn = Fdn::new(8, 48_000);
        fdn.set_feedback_matrix_kind(FeedbackMatrixKind::Householder);
        assert!(fdn.is_feedback_matrix_unitary(1e-5));
        let (l, r) = fdn.process_stereo(1.0, 1.0);
        assert!(l.is_finite() && r.is_finite());
    }

    /// Regression (H17): a non-finite input sample must act as 0.0 at the
    /// feedback entry. Without sanitization it is written into every delay
    /// line and the absorption states, poisoning the tail forever (NaN
    /// survives the +/-4.0 clamp). The twin comparison is exact: a
    /// sanitized sample runs identical arithmetic to an explicit 0.0.
    #[test]
    fn test_fdn_nonfinite_input_does_not_poison_feedback() {
        for (bad_l, bad_r, twin_l, twin_r) in [
            (f32::NAN, 0.25f32, 0.0f32, 0.25f32),
            (0.25f32, f32::INFINITY, 0.25f32, 0.0f32),
            (f32::NEG_INFINITY, f32::NAN, 0.0f32, 0.0f32),
        ] {
            let mut poisoned = Fdn::new(8, 48000);
            poisoned.set_room_params(1.0, 0.3, 1.0, 48000);
            let mut twin = Fdn::new(8, 48000);
            twin.set_room_params(1.0, 0.3, 1.0, 48000);

            // Identical warm-up so the delay lines hold the same state.
            for _ in 0..64 {
                assert_eq!(
                    poisoned.process_stereo(0.5, -0.25),
                    twin.process_stereo(0.5, -0.25)
                );
            }
            assert_eq!(
                poisoned.process_stereo(bad_l, bad_r),
                twin.process_stereo(twin_l, twin_r),
                "non-finite input ({bad_l}, {bad_r}) must behave as ({twin_l}, {twin_r})"
            );
            for _ in 0..4800 {
                let a = poisoned.process_stereo(0.0, 0.0);
                let b = twin.process_stereo(0.0, 0.0);
                assert_eq!(a, b, "FDN state poisoned after non-finite input");
                assert!(a.0.is_finite() && a.1.is_finite());
            }
        }
    }

    #[test]
    fn test_fdn_spatialized_velvet_default_disabled_and_opt_in_decorrelation() {
        let mut baseline = Fdn::new(8, 48_000);
        assert!(!baseline.use_spatialized_velvet());
        baseline.set_room_params(1.2, 0.25, 1.0, 48_000);

        let mut velvet_fdn = Fdn::new(8, 48_000).with_spatialized_velvet(true);
        assert!(velvet_fdn.use_spatialized_velvet());
        velvet_fdn.set_room_params(1.2, 0.25, 1.0, 48_000);

        let mut sum_ll = 0.0_f64;
        let mut sum_rr = 0.0_f64;
        let mut sum_lr = 0.0_f64;
        for i in 0..48_000 {
            let x = if i == 0 { 1.0 } else { 0.0 };
            let (bl, br) = baseline.process_stereo(x, x);
            let (vl, vr) = velvet_fdn.process_stereo(x, x);
            assert!(bl.is_finite() && br.is_finite());
            assert!(vl.is_finite() && vr.is_finite());
            sum_ll += (vl * vl) as f64;
            sum_rr += (vr * vr) as f64;
            sum_lr += (vl * vr) as f64;
        }
        assert!(sum_ll > 0.01 && sum_rr > 0.01);
        let lr_corr = sum_lr.abs() / (sum_ll * sum_rr).sqrt();
        assert!(
            lr_corr < 0.35,
            "FDN+SVN L/R zero-lag correlation {lr_corr:.4} unexpectedly high"
        );
        assert!(!velvet_fdn.saturated());

        // Reset clears velvet scratch state cleanly
        velvet_fdn.reset();
        let (zl, zr) = velvet_fdn.process_stereo(0.0, 0.0);
        assert!(zl.abs() < 1e-10 && zr.abs() < 1e-10);
    }
}
