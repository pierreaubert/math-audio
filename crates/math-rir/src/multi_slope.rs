//! Multi-slope room acoustic decay estimation (Götz, Schlecht & Välimäki 2022–2025).
//!
//! Coupled-volume and non-Sabine rooms exhibit multi-exponential Energy Decay
//! Curves (EDCs) where single-line ISO 3382 linear regression (`r^2 >= 0.95`)
//! fails or biases T30. This module models the normalized Schroeder EDC directly
//! as a non-negative sum of exponential decays plus a stationary noise-floor
//! ramp:
//!
//! ```text
//! EDC(t) ~= sum_{k=1..G} a_k * exp(-13.8155 * t / T60_k) + n_0 * (T_end - t)
//! ```
//!
//! solved via non-negative least squares (projected coordinate descent) over a
//! log-spaced dictionary of candidate `T60` values, then clustered into dominant
//! decay slopes.

/// One detected exponential decay slope in a multi-slope room decay fit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecaySlope {
    /// Reverberation time `T60` of this component in seconds.
    pub t60_s: f64,
    /// Relative initial energy weight (`sum(amplitudes) + noise_energy ~= 1.0`).
    pub amplitude: f64,
}

/// Configuration for [`estimate_multi_slope_decay`].
#[derive(Debug, Clone, Copy)]
pub struct MultiSlopeConfig {
    /// Minimum candidate `T60` in seconds (default `0.05`).
    pub min_t60_s: f64,
    /// Maximum candidate `T60` in seconds (default `6.0`).
    pub max_t60_s: f64,
    /// Number of log-spaced dictionary decay rates (default `48`).
    pub grid_size: usize,
    /// Number of uniformly subsampled EDC evaluation points (default `256`).
    pub num_time_points: usize,
    /// Maximum number of dominant slopes to report (default `3`).
    pub max_slopes: usize,
    /// Minimum relative energy amplitude to keep a slope (default `0.02`).
    pub min_amplitude: f64,
}

impl Default for MultiSlopeConfig {
    fn default() -> Self {
        Self {
            min_t60_s: 0.05,
            max_t60_s: 6.0,
            grid_size: 48,
            num_time_points: 256,
            max_slopes: 3,
            min_amplitude: 0.02,
        }
    }
}

/// Result of [`estimate_multi_slope_decay`].
#[derive(Debug, Clone)]
pub struct MultiSlopeResult {
    /// Dominant decay slopes sorted by ascending `t60_s`.
    pub slopes: Vec<DecaySlope>,
    /// Estimated stationary noise-floor energy density (`n_0`, in normalized EDC units / sec).
    pub noise_floor_rate: f64,
    /// Coefficient of determination `R^2` of the multi-slope fit on the normalized EDC.
    pub r_squared: f64,
}

/// Estimate multi-slope reverberation times and stationary noise floor jointly
/// from a Room Impulse Response `rir` sampled at `sample_rate_hz`.
#[must_use]
pub fn estimate_multi_slope_decay(
    rir: &[f32],
    sample_rate_hz: f64,
    config: &MultiSlopeConfig,
) -> MultiSlopeResult {
    if rir.len() < 8
        || !sample_rate_hz.is_finite()
        || sample_rate_hz <= 0.0
        || config.grid_size == 0
        || rir.iter().any(|s| !s.is_finite())
    {
        return MultiSlopeResult {
            slopes: Vec::new(),
            noise_floor_rate: 0.0,
            r_squared: 0.0,
        };
    }

    // Locate direct-sound peak so decay starts at t = 0.
    let mut peak_idx = 0usize;
    let mut peak_abs = 0.0_f32;
    for (i, &s) in rir.iter().enumerate() {
        let a = s.abs();
        if a > peak_abs {
            peak_abs = a;
            peak_idx = i;
        }
    }
    if peak_abs == 0.0 || peak_idx + 4 >= rir.len() {
        return MultiSlopeResult {
            slopes: Vec::new(),
            noise_floor_rate: 0.0,
            r_squared: 0.0,
        };
    }

    let tail = &rir[peak_idx..];
    let n = tail.len();
    let inv_peak = 1.0 / f64::from(peak_abs);

    // Exact Schroeder backward cumulative energy (normalized by peak so tiny scales don't underflow).
    let mut edc = vec![0.0_f64; n];
    let mut acc = 0.0_f64;
    for i in (0..n).rev() {
        let s = f64::from(tail[i]) * inv_peak;
        acc += s * s;
        edc[i] = acc;
    }
    let e0 = edc[0];
    if !e0.is_finite() || e0 <= 0.0 {
        return MultiSlopeResult {
            slopes: Vec::new(),
            noise_floor_rate: 0.0,
            r_squared: 0.0,
        };
    }
    for v in &mut edc {
        *v /= e0;
    }

    // Subsample EDC to M time points (guard when n < 16).
    let m = config.num_time_points.clamp(16.min(n), n);
    let mut times = Vec::with_capacity(m);
    let mut y = Vec::with_capacity(m);
    for i in 0..m {
        let idx = i * (n - 1) / (m - 1);
        times.push(idx as f64 / sample_rate_hz);
        y.push(edc[idx]);
    }
    let t_end = (n - 1) as f64 / sample_rate_hz;

    // Build log-spaced dictionary of G exponential decays + 1 linear noise ramp.
    let g = config.grid_size;
    let n_cols = g + 1;
    let min_t60 = if config.min_t60_s.is_finite() {
        config.min_t60_s.max(1e-3)
    } else {
        1e-3
    };
    let max_t60 = if config.max_t60_s.is_finite() {
        config.max_t60_s.max(min_t60 + 1e-3)
    } else {
        (min_t60 + 1e-3).max(6.0)
    };
    let ln_min = min_t60.ln();
    let ln_max = max_t60.ln();
    let mut t60_grid = Vec::with_capacity(g);
    for k in 0..g {
        let frac = if g > 1 {
            k as f64 / (g - 1) as f64
        } else {
            0.5
        };
        t60_grid.push((ln_min + frac * (ln_max - ln_min)).exp());
    }

    // Design matrix A (m x n_cols), stored column-major for fast NNLS coordinate descent.
    // 60 dB decay constant = 6 * ln(10) ~= 13.815510557964274.
    const LN_1E6: f64 = 13.815_510_557_964_274;
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(n_cols);
    let mut col_norm_sq = Vec::with_capacity(n_cols);
    for &t60 in &t60_grid {
        let rate = LN_1E6 / t60;
        let tail_end = (-rate * t_end).exp();
        let norm = (1.0 - tail_end).max(1e-12);
        let mut col = Vec::with_capacity(m);
        let mut nsq = 0.0;
        for &t in &times {
            let v = (((-rate * t).exp() - tail_end) / norm).max(0.0);
            nsq += v * v;
            col.push(v);
        }
        cols.push(col);
        col_norm_sq.push(nsq);
    }
    // Last column: stationary noise floor Schroeder integral (t_end - t) / t_end.
    let inv_t_end = 1.0 / t_end.max(1e-9);
    let mut noise_col = Vec::with_capacity(m);
    let mut noise_nsq = 0.0;
    for &t in &times {
        let v = ((t_end - t) * inv_t_end).max(0.0);
        noise_nsq += v * v;
        noise_col.push(v);
    }
    cols.push(noise_col);
    col_norm_sq.push(noise_nsq);

    // Precompute Gram matrix G = A^T A (n_cols x n_cols) and rhs = A^T y (n_cols)
    // so projected Gauss-Seidel NNLS converges to high precision in < 1 ms.
    let mut gram = vec![0.0_f64; n_cols * n_cols];
    let mut aty = vec![0.0_f64; n_cols];
    for j in 0..n_cols {
        let col_j = &cols[j];
        let mut dot_y = 0.0;
        for i in 0..m {
            dot_y += col_j[i] * y[i];
        }
        aty[j] = dot_y;
        for k in j..n_cols {
            let col_k = &cols[k];
            let mut dot_jk = 0.0;
            for i in 0..m {
                dot_jk += col_j[i] * col_k[i];
            }
            gram[j * n_cols + k] = dot_jk;
            gram[k * n_cols + j] = dot_jk;
        }
    }

    // Solve min_{w >= 0} || A w - y ||_2^2 via Gram-matrix projected Gauss-Seidel.
    let mut w = vec![0.0_f64; n_cols];
    let mut grad = aty; // grad[j] = (A^T (y - A w))[j]
    for _iter in 0..4_000 {
        let mut max_delta = 0.0_f64;
        for j in 0..n_cols {
            let denom = col_norm_sq[j];
            if denom <= 1e-18 {
                continue;
            }
            let w_old = w[j];
            let w_new = (w_old + grad[j] / denom).max(0.0);
            let delta = w_new - w_old;
            if delta.abs() > 0.0 {
                w[j] = w_new;
                let row = &gram[j * n_cols..(j + 1) * n_cols];
                for k in 0..n_cols {
                    grad[k] -= delta * row[k];
                }
                max_delta = max_delta.max(delta.abs());
            }
        }
        if max_delta < 1e-11 {
            break;
        }
    }

    // Recompute residual r = y - A w for R^2.
    let mut residual = y.clone();
    for j in 0..n_cols {
        let wj = w[j];
        if wj > 0.0 {
            let col = &cols[j];
            for i in 0..m {
                residual[i] -= wj * col[i];
            }
        }
    }

    // Compute R^2 on the subsampled EDC.
    let y_mean = y.iter().sum::<f64>() / m as f64;
    let ss_tot: f64 = y.iter().map(|&yi| (yi - y_mean).powi(2)).sum();
    let ss_res: f64 = residual.iter().map(|&ri| ri * ri).sum();
    let r_squared = if ss_tot > 1e-18 {
        (1.0 - ss_res / ss_tot).clamp(0.0, 1.0)
    } else {
        1.0
    };

    // Cluster contiguous non-zero exponential weights into distinct decay slopes
    // using energy-weighted geometric mean of T60.
    let mut clusters: Vec<DecaySlope> = Vec::new();
    let mut k = 0;
    while k < g {
        if w[k] > 1e-6 {
            let mut amp_sum = 0.0;
            let mut log_t60_sum = 0.0;
            while k < g && w[k] > 1e-6 {
                amp_sum += w[k];
                log_t60_sum += w[k] * t60_grid[k].ln();
                k += 1;
            }
            if amp_sum >= config.min_amplitude {
                clusters.push(DecaySlope {
                    t60_s: (log_t60_sum / amp_sum).exp(),
                    amplitude: amp_sum,
                });
            }
        } else {
            k += 1;
        }
    }

    // Keep top `max_slopes` by amplitude, then sort by ascending `t60_s`.
    clusters.sort_by(|a, b| b.amplitude.total_cmp(&a.amplitude));
    clusters.truncate(config.max_slopes);
    clusters.sort_by(|a, b| a.t60_s.total_cmp(&b.t60_s));

    let noise_floor_rate = w[g] * inv_t_end;
    MultiSlopeResult {
        slopes: clusters,
        noise_floor_rate,
        r_squared,
    }
}

#[cfg(test)]
mod tests {
    use super::{MultiSlopeConfig, estimate_multi_slope_decay};

    #[test]
    fn resolves_coupled_volume_double_slope_decay_with_noise_floor() {
        let fs = 16_000.0;
        let duration_s = 3.0;
        let n = (fs * duration_s) as usize;

        // Synthesize deterministic double-slope energy envelope:
        // Fast slope: T60 = 0.30 s (70% energy), Slow slope: T60 = 1.80 s (28% energy),
        // plus stationary white noise floor (~2% total energy).
        let ln_1e6 = 13.815_510_557_964_274_f64;
        let tau1 = 0.30;
        let tau2 = 1.80;
        let rate1 = ln_1e6 / tau1;
        let rate2 = ln_1e6 / tau2;

        // Scale amplitudes so their integrated energies match 0.70 and 0.28.
        let mut rir = Vec::with_capacity(n);
        let mut state: u64 = 0x1234_5678_9abc_def0;
        for i in 0..n {
            // Deterministic LCG bipolar sign for zero-mean carrier with exact envelope.
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let sign = if (state >> 63) == 0 {
                1.0_f64
            } else {
                -1.0_f64
            };
            let t = i as f64 / fs;
            let e_inst = 0.70 * rate1 * (-rate1 * t).exp()
                + 0.28 * rate2 * (-rate2 * t).exp()
                + 0.02 / duration_s;
            rir.push((sign * (e_inst / fs).sqrt()) as f32);
        }

        let res = estimate_multi_slope_decay(&rir, fs, &MultiSlopeConfig::default());
        assert!(res.r_squared > 0.999, "R^2 = {}", res.r_squared);
        assert!(
            res.slopes.len() >= 2,
            "expected at least 2 slopes, got {:?}",
            res.slopes
        );

        let fast = res.slopes[0];
        let slow = res.slopes[res.slopes.len() - 1];
        assert!(
            (fast.t60_s - 0.30).abs() / 0.30 < 0.12,
            "fast slope = {fast:?}"
        );
        assert!(
            (slow.t60_s - 1.80).abs() / 1.80 < 0.12,
            "slow slope = {slow:?}"
        );
        assert!(res.noise_floor_rate > 0.0);
    }
}
