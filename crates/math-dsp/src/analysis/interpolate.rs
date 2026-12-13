/// Logarithmic interpolation
pub(super) fn interpolate_log(x: &[f32], y: &[f32], x_new: &[f32]) -> Vec<f32> {
    if x.is_empty() || y.is_empty() || x.len() != y.len() {
        return vec![0.0; x_new.len()];
    }
    x_new
        .iter()
        .map(|&freq| {
            if !freq.is_finite() {
                return 0.0;
            }
            let idx = x.partition_point(|&f| f < freq);
            if idx == 0 {
                return y[0];
            }
            if idx >= x.len() {
                return y[x.len() - 1];
            }

            let x0 = x[idx - 1];
            let x1 = x[idx];
            let y0 = y[idx - 1];
            let y1 = y[idx];

            if x1 <= x0 {
                return y0;
            }

            let t = if x0.is_finite() && x1.is_finite() && x0 > 0.0 && x1 > 0.0 && freq > 0.0 {
                let log_span = x1.ln() - x0.ln();
                if log_span > 0.0 && log_span.is_finite() {
                    (freq.ln() - x0.ln()) / log_span
                } else {
                    (freq - x0) / (x1 - x0)
                }
            } else {
                (freq - x0) / (x1 - x0)
            };
            y0 + t * (y1 - y0)
        })
        .collect()
}

/// Logarithmic interpolation for phase data (degrees).
/// Uses circular interpolation to correctly handle ±180° wrap boundaries.
pub(super) fn interpolate_log_phase(x: &[f32], phase_deg: &[f32], x_new: &[f32]) -> Vec<f32> {
    if x.is_empty() || phase_deg.is_empty() || x.len() != phase_deg.len() {
        return vec![0.0; x_new.len()];
    }
    x_new
        .iter()
        .map(|&freq| {
            if !freq.is_finite() {
                return 0.0;
            }
            let idx = x.partition_point(|&f| f < freq);
            if idx == 0 {
                return phase_deg[0];
            }
            if idx >= x.len() {
                return phase_deg[x.len() - 1];
            }

            let x0 = x[idx - 1];
            let x1 = x[idx];

            if x1 <= x0 {
                return phase_deg[idx - 1];
            }

            let t = if x0.is_finite() && x1.is_finite() && x0 > 0.0 && x1 > 0.0 && freq > 0.0 {
                let log_span = x1.ln() - x0.ln();
                if log_span > 0.0 && log_span.is_finite() {
                    (freq.ln() - x0.ln()) / log_span
                } else {
                    (freq - x0) / (x1 - x0)
                }
            } else {
                (freq - x0) / (x1 - x0)
            };

            // Circular interpolation: find shortest arc between the two angles
            let p0 = phase_deg[idx - 1];
            let p1 = phase_deg[idx];
            let mut diff = p1 - p0;
            // Wrap diff to [-180, 180]
            diff -= 360.0 * (diff / 360.0).round();
            p0 + t * diff
        })
        .collect()
}

/// Linearly interpolate magnitude and phase at a target frequency.
/// Clamps to the nearest endpoint if `target_freq` is outside the data range.
///
/// Phase must be pre-unwrapped (continuous) for correct interpolation.
pub(super) fn interpolate_fr(
    frequencies: &[f32],
    magnitude_db: &[f32],
    unwrapped_phase_deg: &[f32],
    target_freq: f32,
) -> (f32, f32) {
    if frequencies.is_empty()
        || frequencies.len() != magnitude_db.len()
        || frequencies.len() != unwrapped_phase_deg.len()
    {
        return (0.0, 0.0);
    }
    if !target_freq.is_finite() {
        return (f32::NAN, f32::NAN);
    }
    if target_freq <= frequencies[0] {
        return (magnitude_db[0], unwrapped_phase_deg[0]);
    }
    let last = frequencies.len() - 1;
    if target_freq >= frequencies[last] {
        return (magnitude_db[last], unwrapped_phase_deg[last]);
    }

    // Binary search for the interval containing target_freq
    let idx = match frequencies.binary_search_by(|f| f.total_cmp(&target_freq)) {
        Ok(i) => return (magnitude_db[i], unwrapped_phase_deg[i]),
        Err(i) => i, // target_freq is between frequencies[i-1] and frequencies[i]
    };

    let f0 = frequencies[idx - 1];
    let f1 = frequencies[idx];
    let span = f1 - f0;
    if span <= 0.0 || !span.is_finite() {
        return (magnitude_db[idx - 1], unwrapped_phase_deg[idx - 1]);
    }
    let t = (target_freq - f0) / span;

    let mag = magnitude_db[idx - 1] + t * (magnitude_db[idx] - magnitude_db[idx - 1]);
    let phase = unwrapped_phase_deg[idx - 1]
        + t * (unwrapped_phase_deg[idx] - unwrapped_phase_deg[idx - 1]);
    (mag, phase)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolate_log_handles_clamping_zero_dc_and_near_equal_bins() {
        let x = [0.0_f32, 100.0, 1000.0];
        let y = [-10.0_f32, -6.0, 0.0];
        let x_new = [-5.0_f32, 50.0, 316.22775, 5000.0, f32::NAN];
        let out = interpolate_log(&x, &y, &x_new);
        assert_eq!(out[0], -10.0);
        assert!((out[1] - (-8.0)).abs() < 1e-4);
        assert!((out[2] - (-3.0)).abs() < 1e-4);
        assert_eq!(out[3], 0.0);
        assert_eq!(out[4], 0.0);

        // Near-equal large frequencies where ln(x1) == ln(x0) in f32 must stay finite
        let x_close = [1.0e7_f32, 1.0e7_f32 + 2.0];
        let y_close = [1.0_f32, 3.0];
        let out_close = interpolate_log(&x_close, &y_close, &[1.0e7_f32 + 1.0]);
        assert!(out_close[0].is_finite());
        assert!((out_close[0] - 2.0).abs() < 1e-3);
    }

    #[test]
    fn interpolate_log_phase_wraps_across_plus_minus_180() {
        let x = [100.0_f32, 1000.0];
        let p = [170.0_f32, -170.0];
        let mid = (100.0_f32 * 1000.0_f32).sqrt();
        let out = interpolate_log_phase(&x, &p, &[mid]);
        assert!((out[0] - 180.0).abs() < 1e-3, "got {}", out[0]);
    }

    #[test]
    fn interpolate_fr_handles_duplicates_and_bounds() {
        let freqs = [100.0_f32, 100.0, 200.0];
        let mags = [-6.0_f32, -4.0, 0.0];
        let phases = [0.0_f32, 10.0, 30.0];
        assert_eq!(interpolate_fr(&freqs, &mags, &phases, 50.0), (-6.0, 0.0));
        assert_eq!(interpolate_fr(&freqs, &mags, &phases, 500.0), (0.0, 30.0));
        let (m, p) = interpolate_fr(&freqs, &mags, &phases, 150.0);
        assert!((m - (-2.0)).abs() < 1e-5);
        assert!((p - 20.0).abs() < 1e-5);
    }
}
