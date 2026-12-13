#[cfg(test)]
use std::f32::consts::PI;

/// Apply Hann window to a signal
#[cfg(test)]
pub(super) fn apply_hann_window(signal: &[f32]) -> Vec<f32> {
    let len = signal.len();
    if len < 2 {
        return signal.to_vec();
    }
    signal
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let window = 0.5 * (1.0 - (2.0 * PI * i as f32 / (len - 1) as f32).cos());
            x * window
        })
        .collect()
}

/// Apply Tukey window to a signal
///
/// Tukey window is a "tapered cosine" window.
/// `alpha = 0.0` is rectangular, `alpha = 1.0` is Hann.
pub fn apply_tukey_window(signal: &[f32], alpha: f32) -> Vec<f32> {
    let len = signal.len();
    if len < 2 {
        return signal.to_vec();
    }

    let alpha = f64::from(alpha.clamp(0.0, 1.0));
    let half_taper = alpha * (len - 1) as f64 / 2.0;

    if half_taper <= 0.0 {
        return signal.to_vec();
    }

    signal
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let from_start = i as f64;
            let from_end = (len - 1 - i) as f64;
            let w = if from_start < half_taper {
                // Fade in (Half-Hann)
                0.5 * (1.0 - (std::f64::consts::PI * from_start / half_taper).cos())
            } else if from_end < half_taper {
                // Fade out (Half-Hann)
                0.5 * (1.0 - (std::f64::consts::PI * from_end / half_taper).cos())
            } else {
                // Flat top
                1.0
            };
            (f64::from(x) * w) as f32
        })
        .collect()
}
