//! RT60 estimate of a synthetic decaying impulse response.
//!
//! The IR is white noise under an exponential envelope chosen for a 1.2 s
//! decay, so `compute_rt60_broadband` should recover roughly 1.2 s.
//!
//! Run with:
//! ```shell
//! cargo run --release -p math-dsp --example rt60_synthetic
//! ```

use math_audio_dsp::compute_rt60_broadband;
use math_audio_dsp::signals;

fn main() {
    let sample_rate = 48_000.0_f32;
    let target_rt60 = 1.2_f32;

    // Envelope: -60 dB after target_rt60 seconds.
    let duration = 3.0_f32;
    let mut noise = signals::gen_white_noise(1.0, sample_rate as u32, duration);
    for (i, sample) in noise.iter_mut().enumerate() {
        let t = i as f32 / sample_rate;
        *sample *= 10.0f32.powf(-3.0 * t / target_rt60);
    }
    noise[0] = 1.0; // direct arrival

    let estimate = compute_rt60_broadband(&noise, sample_rate);
    println!("target RT60:  {target_rt60:.2} s");
    println!("estimated:    {estimate:.3} s");
    assert!(
        (estimate - target_rt60).abs() < 0.15,
        "estimate too far off"
    );
}
