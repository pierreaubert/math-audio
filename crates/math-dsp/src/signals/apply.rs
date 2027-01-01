/// Apply Hann window fade-in to the beginning of a signal
///
/// # Arguments
/// * `signal` - Signal to apply fade to (modified in-place)
/// * `fade_samples` - Number of samples for the fade
pub fn apply_fade_in(signal: &mut [f32], fade_samples: usize) {
    let fade_len = fade_samples.min(signal.len());
    if fade_len == 0 {
        return;
    }
    if fade_len == 1 {
        signal[0] = 0.0;
        return;
    }
    let denom = (fade_len - 1) as f32;
    for (i, val) in signal.iter_mut().enumerate().take(fade_len) {
        let t = i as f32 / denom;
        let fade = 0.5 * (1.0 - (std::f32::consts::PI * t).cos()); // Hann window
        *val *= fade;
    }
}

/// Apply Hann window fade-out to the end of a signal
///
/// # Arguments
/// * `signal` - Signal to apply fade to (modified in-place)
/// * `fade_samples` - Number of samples for the fade
pub fn apply_fade_out(signal: &mut [f32], fade_samples: usize) {
    let len = signal.len();
    let fade_len = fade_samples.min(len);
    if fade_len == 0 {
        return;
    }
    let start_idx = len.saturating_sub(fade_len);
    if fade_len == 1 {
        signal[start_idx] = 0.0;
        return;
    }
    let denom = (fade_len - 1) as f32;
    for i in 0..fade_len {
        let t = i as f32 / denom;
        let fade = 0.5 * (1.0 + (std::f32::consts::PI * t).cos()); // Hann window
        signal[start_idx + i] *= fade;
    }
}
