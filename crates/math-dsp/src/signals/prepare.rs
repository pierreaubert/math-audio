use super::apply::apply_fade_in;
use super::apply::apply_fade_out;
use super::misc::MAX_SIGNAL_FRAMES;
use super::misc::mono_to_stereo;

fn ms_to_capped_frames(duration_ms: f32, sample_rate: u32, max_frames: usize) -> usize {
    if !duration_ms.is_finite() || duration_ms <= 0.0 || sample_rate == 0 {
        return 0;
    }
    let frames = (f64::from(duration_ms) * 0.001 * f64::from(sample_rate)).trunc();
    if !frames.is_finite() || frames <= 0.0 {
        0
    } else {
        frames.min(max_frames as f64) as usize
    }
}

/// Generate a signal with fade-in, fade-out, and silence padding
///
/// # Arguments
/// * `signal` - Original signal
/// * `sample_rate` - Sample rate in Hz
/// * `fade_duration_ms` - Fade duration in milliseconds (default: 20ms)
/// * `padding_duration_ms` - Pre/post silence padding in milliseconds (default: 250ms)
///
/// # Returns
/// Signal with fades and padding applied
pub fn prepare_signal_for_playback(
    mut signal: Vec<f32>,
    sample_rate: u32,
    fade_duration_ms: f32,
    padding_duration_ms: f32,
) -> Vec<f32> {
    let fade_samples = ms_to_capped_frames(fade_duration_ms, sample_rate, signal.len());
    let max_pad = MAX_SIGNAL_FRAMES.saturating_sub(signal.len()) / 2;
    let padding_samples = ms_to_capped_frames(padding_duration_ms, sample_rate, max_pad);

    // Apply fades
    apply_fade_in(&mut signal, fade_samples);
    apply_fade_out(&mut signal, fade_samples);

    // Pad in-place: extend with zeros for both pads, then rotate pre-padding to the front
    if padding_samples > 0 {
        let signal_len = signal.len();
        signal.resize(signal_len + 2 * padding_samples, 0.0);
        signal.rotate_right(padding_samples);
    }
    signal
}

/// Prepare signal for playback with mono or stereo channels
pub fn prepare_signal_for_playback_channels(
    signal: Vec<f32>,
    sample_rate: u32,
    fade_duration_ms: f32,
    padding_duration_ms: f32,
    stereo: bool,
) -> Vec<f32> {
    // First prepare the mono signal with fades and padding
    let prepared_mono =
        prepare_signal_for_playback(signal, sample_rate, fade_duration_ms, padding_duration_ms);

    // Convert to stereo if requested
    if stereo {
        mono_to_stereo(prepared_mono)
    } else {
        prepared_mono
    }
}
