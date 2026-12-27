//! Integrated loudness of a tone and of noise, measured with the BS.1770 meter.
//!
//! The tone is 10x quieter in amplitude than the noise, and the meter
//! reports the difference in LUFS.
//!
//! Run with:
//! ```shell
//! cargo run --release -p math-dsp --example loudness
//! ```

use math_audio_dsp::ebur128::{EbuR128, Mode};
use math_audio_dsp::signals;

fn integrated_loudness(signal: &[f32], channels: u32) -> f64 {
    let mut meter = EbuR128::new(channels, 48_000, Mode::all()).expect("meter config");
    meter.add_frames_f32(signal).expect("feed signal");
    meter.loudness_global().expect("integrated loudness")
}

fn main() {
    let tone = signals::gen_tone(1_000.0, 0.5, 48_000, 3.0);
    let tone_lufs = integrated_loudness(&tone, 1);

    // Interleave the same mono noise into stereo so the channel-count
    // handling is exercised as well.
    let noise_mono = signals::gen_white_noise(0.1, 48_000, 3.0);
    let mut noise_stereo = Vec::with_capacity(noise_mono.len() * 2);
    for &s in &noise_mono {
        noise_stereo.push(s);
        noise_stereo.push(s);
    }
    let noise_lufs = integrated_loudness(&noise_stereo, 2);

    println!("1 kHz tone (amp 0.5, mono):  {tone_lufs:.2} LUFS");
    println!("white noise (amp 0.1, stereo): {noise_lufs:.2} LUFS");
    println!(
        "difference: {:.2} LUFS (20 * log10(0.5/0.1) = {:.2} dB)",
        tone_lufs - noise_lufs,
        20.0 * (0.5f64 / 0.1).log10()
    );
    assert!(tone_lufs > noise_lufs);
}
