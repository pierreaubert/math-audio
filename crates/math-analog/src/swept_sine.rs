//! Synchronized Swept-Sine Hammerstein system identification (Novak, Simon,
//! Lotton & Gilbert, *JAES* 2015) and zero-at-origin shifted Chebyshev basis.
//!
//! A single FFT deconvolution of a synchronized exponential sweep separates
//! higher-order harmonic impulse responses `h_m[n]` analytically in closed form
//! without non-convex global optimization, providing an exact initializer for
//! grey-box Wiener–Hammerstein models.

use std::f64::consts::PI;

use rustfft::FftPlanner;
use rustfft::num_complex::Complex64;

/// Shifted Chebyshev polynomial of the first kind: `T_k(x) - T_k(0)`.
///
/// Guarantees `shifted_chebyshev(k, 0.0) == 0.0` for all orders `k`,
/// eliminating startup DC step offsets on even harmonic branches.
#[must_use]
pub fn shifted_chebyshev(order: usize, x: f64) -> f64 {
    if order == 0 {
        return 0.0;
    }
    let mut t_prev2 = 1.0_f64;
    let mut t_prev1 = x;
    if order == 1 {
        return t_prev1;
    }
    for _ in 2..=order {
        let t_curr = 2.0 * x * t_prev1 - t_prev2;
        t_prev2 = t_prev1;
        t_prev1 = t_curr;
    }
    let t_zero = if order % 2 == 1 {
        0.0
    } else if (order / 2).is_multiple_of(2) {
        1.0
    } else {
        -1.0
    };
    t_prev1 - t_zero
}

/// Novak (2015) synchronized exponential swept-sine stimulus.
#[derive(Debug, Clone, Copy)]
pub struct SynchronizedSweep {
    /// Start frequency in Hz.
    pub f1_hz: f64,
    /// Stop frequency in Hz.
    pub f2_hz: f64,
    /// Sample rate in Hz.
    pub sample_rate: f64,
    /// Synchronized sweep rate constant `L = round(f1 * T_approx / ln(f2/f1)) / f1`.
    pub rate_l: f64,
    /// Exact synchronized duration in samples.
    pub n_samples: usize,
}

impl SynchronizedSweep {
    /// Maximum offline sweep length (`2^26` samples ≈ 23 min at 48 kHz) to
    /// prevent unbounded allocation on extreme durations or sample rates.
    const MAX_SAMPLES: usize = 1 << 26;

    /// Design a phase-synchronized exponential sweep from `f1_hz` to `f2_hz`
    /// with approximate duration `approx_duration_s` seconds.
    ///
    /// # Panics
    ///
    /// Panics if any parameter is non-finite, `f1_hz <= 0`, `f2_hz <= f1_hz`,
    /// `sample_rate <= 2 * f2_hz`, `approx_duration_s <= 0`, or the resulting
    /// sample count exceeds `2^26`.
    #[must_use]
    pub fn new(f1_hz: f64, f2_hz: f64, approx_duration_s: f64, sample_rate: f64) -> Self {
        assert!(
            f1_hz.is_finite()
                && f2_hz.is_finite()
                && approx_duration_s.is_finite()
                && sample_rate.is_finite(),
            "sweep parameters must be finite"
        );
        assert!(
            f1_hz > 0.0 && f2_hz > f1_hz,
            "invalid sweep frequency range"
        );
        assert!(
            sample_rate > 2.0 * f2_hz,
            "sample_rate must exceed 2 * f2_hz"
        );
        assert!(approx_duration_s > 0.0, "duration must be positive");

        let ln_ratio = (f2_hz / f1_hz).ln();
        let k = (f1_hz * approx_duration_s / ln_ratio).round().max(1.0);
        let rate_l = k / f1_hz;
        let duration_s = rate_l * ln_ratio;
        let raw_samples = (duration_s * sample_rate).round();
        assert!(
            raw_samples.is_finite() && raw_samples <= Self::MAX_SAMPLES as f64,
            "sweep sample count exceeds maximum supported length"
        );
        let n_samples = (raw_samples as usize).max(16);

        Self {
            f1_hz,
            f2_hz,
            sample_rate,
            rate_l,
            n_samples,
        }
    }

    /// Generate the time-domain synchronized sweep `s[n] = sin(2*pi*f1*L*(exp(t/L) - 1))`.
    #[must_use]
    pub fn generate(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.n_samples);
        let two_pi_f1_l = 2.0 * PI * self.f1_hz * self.rate_l;
        let inv_fs = 1.0 / self.sample_rate;
        for n in 0..self.n_samples {
            let t = n as f64 * inv_fs;
            let phase = two_pi_f1_l * ((t / self.rate_l).exp() - 1.0);
            out.push(phase.sin());
        }
        out
    }

    /// Deconvolve a recorded nonlinear system response `response` into
    /// `max_order` separated harmonic impulse responses `h_1[n] .. h_M[n]`,
    /// each of length `ir_len`, in a single FFT pass.
    ///
    /// Uses the Novak (2015) exact analytical frequency-domain inverse filter.
    #[must_use]
    pub fn deconvolve_harmonics(
        &self,
        response: &[f64],
        max_order: usize,
        ir_len: usize,
    ) -> Vec<Vec<f64>> {
        if max_order == 0 || ir_len == 0 || response.is_empty() {
            return Vec::new();
        }
        let n_fft = (response.len().max(self.n_samples) + ir_len).next_power_of_two();
        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(n_fft);
        let ifft = planner.plan_fft_inverse(n_fft);

        let mut buf: Vec<Complex64> = vec![Complex64::new(0.0, 0.0); n_fft];
        for (dst, &src) in buf.iter_mut().zip(response.iter()) {
            *dst = Complex64::new(src, 0.0);
        }
        fft.process(&mut buf);

        // Multiply by analytical Novak inverse filter X_tilde(f) for positive freqs,
        // keeping conjugate symmetry for real-valued IFFT output.
        let df = self.sample_rate / n_fft as f64;
        let half = n_fft / 2;
        buf[0] = Complex64::new(0.0, 0.0);
        for k in 1..half {
            let f = k as f64 * df;
            if f < self.f1_hz * 0.9 || f > self.f2_hz * 1.05 {
                buf[k] = Complex64::new(0.0, 0.0);
                buf[n_fft - k] = Complex64::new(0.0, 0.0);
                continue;
            }
            // Analytical inverse filter (Novak et al., JAES 2015, Eq. 43):
            // X_inv(f) = 2 * sqrt(f / L) * exp(-j * (2*pi*f*L*(1 - ln(f/f1)) - pi/4))
            // scaled by 1/fs for discrete-time normalization.
            let amp = 2.0 * (f / self.rate_l).sqrt() / self.sample_rate;
            let phase = -2.0 * PI * f * self.rate_l * (1.0 - (f / self.f1_hz).ln()) + 0.25 * PI;
            let inv = Complex64::from_polar(amp, phase);
            buf[k] *= inv;
            buf[n_fft - k] = buf[k].conj();
        }
        buf[half] = Complex64::new(0.0, 0.0);

        // Even harmonics in sin^k(phi) carry cos(m*phi) = sin(m*phi + pi/2),
        // which introduces a +j factor on positive frequencies relative to
        // sin(m*phi). Rotate positive frequencies by -j (negative by +j) for
        // even orders so their impulse responses are real and zero-phase
        // rather than Hilbert transforms.
        let mut buf_even = if max_order >= 2 {
            let mut even = vec![Complex64::new(0.0, 0.0); n_fft];
            let neg_j = Complex64::new(0.0, -1.0);
            for k in 1..half {
                even[k] = buf[k] * neg_j;
                even[n_fft - k] = even[k].conj();
            }
            ifft.process(&mut even);
            even
        } else {
            Vec::new()
        };

        ifft.process(&mut buf);
        let scale = 1.0 / n_fft as f64;

        // Extract each harmonic impulse response h_m at circular lag -round(L * ln(m) * fs).
        let mut harmonics = Vec::with_capacity(max_order);
        for m in 1..=max_order {
            let src = if m % 2 == 0 { &buf_even } else { &buf };
            let shift_samples = (self.rate_l * (m as f64).ln() * self.sample_rate).round() as usize;
            let start = (n_fft - (shift_samples % n_fft)) % n_fft;
            let mut h_m = Vec::with_capacity(ir_len);
            for i in 0..ir_len {
                let idx = (start + i) % n_fft;
                h_m.push(src[idx].re * scale);
            }
            harmonics.push(h_m);
        }
        let _ = &mut buf_even;
        harmonics
    }
}

/// Convert separated harmonic impulse responses `[h_1, ..., h_M]` (measured via
/// [`SynchronizedSweep::deconvolve_harmonics`]) into Hammerstein monomial
/// branch impulse responses `[g_1, ..., g_M]` for `y(t) = sum_{k=1}^M (g_k * x^k)(t)`.
///
/// Uses the exact Novak (2015) upper-triangular trigonometric inversion matrix
/// relating `sin^k(phi)` to `sin(m * phi)` / `cos(m * phi)`.
#[must_use]
pub fn harmonics_to_monomial_branches(harmonics: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let m_max = harmonics.len();
    if m_max == 0 {
        return Vec::new();
    }
    let ir_len = harmonics.iter().map(Vec::len).min().unwrap_or(0);

    // Forward relation for sin^k(phi) = sum_m A[m][k] * h_m_basis:
    // Specifically for Novak's synchronized sweep (sin phase convention):
    //   sin(phi)   =  1 * sin(phi)
    //   sin^2(phi) =  1/2 - 1/2 * cos(2*phi)          (2nd harmonic coeff: -1/2, phase-rotated)
    //   sin^3(phi) =  3/4 * sin(phi) - 1/4 * sin(3*phi)
    // Build exact upper-triangular matrix A where h_m = sum_{k >= m} A[m-1][k-1] * g_k
    // using the real Chebyshev / binomial coefficients for sin^k(t).
    let mut a = vec![vec![0.0_f64; m_max]; m_max];
    for k in 1..=m_max {
        let denom = 2.0_f64.powi((k - 1) as i32);
        for m in 1..=k {
            if (k - m) % 2 != 0 {
                continue;
            }
            let r = (k - m) / 2;
            let binom = binomial(k, r) as f64;
            // For odd k: sin^k(phi) = (1/2^(k-1)) sum_{r=0}^{(k-1)/2} (-1)^((k-1)/2 - r) C(k, r) sin((k-2r)phi)
            // For even k: sin^k(phi) = C(k,k/2)/2^k + (1/2^(k-1)) sum_{r=0}^{k/2-1} (-1)^(k/2 - r) C(k, r) cos((k-2r)phi)
            let exp_sign = if k % 2 == 1 {
                if ((k - 1) / 2 - r) % 2 == 0 {
                    1.0
                } else {
                    -1.0
                }
            } else if (k / 2 - r) % 2 == 0 {
                1.0
            } else {
                -1.0
            };
            a[m - 1][k - 1] = exp_sign * binom / denom;
        }
    }

    // Back-substitute upper-triangular system A * g = h for each IR sample.
    let mut branches = vec![vec![0.0_f64; ir_len]; m_max];
    for t in 0..ir_len {
        for m in (0..m_max).rev() {
            let mut sum = harmonics[m][t];
            for k in (m + 1)..m_max {
                sum -= a[m][k] * branches[k][t];
            }
            branches[m][t] = sum / a[m][m];
        }
    }
    branches
}

fn binomial(n: usize, k: usize) -> u64 {
    let k = k.min(n - k);
    let mut res = 1_u64;
    for i in 0..k {
        res = res * (n - i) as u64 / (i + 1) as u64;
    }
    res
}

#[cfg(test)]
mod tests {
    use super::{SynchronizedSweep, harmonics_to_monomial_branches, shifted_chebyshev};

    #[test]
    fn shifted_chebyshev_is_zero_at_origin_for_all_orders() {
        for k in 0..=8 {
            assert!(
                shifted_chebyshev(k, 0.0).abs() < 1e-15,
                "order {k} non-zero at origin"
            );
        }
        // T_2(x) - T_2(0) = (2x^2 - 1) - (-1) = 2x^2
        assert!((shifted_chebyshev(2, 0.5) - 0.5).abs() < 1e-14);
        // T_3(x) - T_3(0) = 4x^3 - 3x
        assert!((shifted_chebyshev(3, 0.5) - (4.0 * 0.125 - 1.5)).abs() < 1e-14);
    }

    #[test]
    fn synchronized_sweep_deconvolves_cubic_hammerstein_in_one_fft() {
        let fs = 48_000.0;
        let sweep = SynchronizedSweep::new(40.0, 12_000.0, 1.5, fs);
        let x = sweep.generate();

        // Memoryless odd polynomial: y = 0.8 * x - 0.16 * x^3
        // In harmonic domain: h_1 peak = 0.8 - 0.16 * 0.75 = 0.68, h_3 peak = +0.04
        let y: Vec<f64> = x.iter().map(|&v| 0.8 * v - 0.16 * v * v * v).collect();
        let harmonics = sweep.deconvolve_harmonics(&y, 3, 64);

        // A Kronecker delta bandlimited to [f1, f2] out of [0, fs/2] has
        // time-domain peak amplitude bw_frac = (f2 - f1) / (fs / 2).
        let bw_frac = (sweep.f2_hz - sweep.f1_hz) / (0.5 * fs);
        let h1_0 = harmonics[0][0] / bw_frac;
        let h3_0 = harmonics[2][0] / bw_frac;
        assert!(
            (h1_0 - 0.68).abs() < 0.01,
            "h1[0]/bw_frac = {h1_0}, expected 0.68"
        );
        assert!(
            (h3_0 - 0.04).abs() < 0.005,
            "h3[0]/bw_frac = {h3_0}, expected 0.04"
        );

        let branches = harmonics_to_monomial_branches(&harmonics);
        let g1_0 = branches[0][0] / bw_frac;
        let g3_0 = branches[2][0] / bw_frac;
        assert!(
            (g1_0 - 0.8).abs() < 0.015,
            "g1[0]/bw_frac = {g1_0}, expected 0.8"
        );
        assert!(
            (g3_0 - (-0.16)).abs() < 0.015,
            "g3[0]/bw_frac = {g3_0}, expected -0.16"
        );
    }
}
