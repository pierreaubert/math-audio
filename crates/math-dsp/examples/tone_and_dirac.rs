//! Generate a tone and a Dirac impulse with the signal generators.

use math_audio_dsp::{frames_for, gen_dirac, gen_tone};

fn main() {
    let tone = gen_tone(1000.0, 0.5, 48_000, 0.1);
    println!(
        "tone: {} samples, max abs {:.4}",
        tone.len(),
        tone.iter().map(|s| s.abs()).fold(0.0f32, f32::max)
    );
    assert_eq!(tone.len(), frames_for(0.1, 48_000));
    assert!(tone.iter().all(|s| s.is_finite() && s.abs() <= 0.5));
    assert!(tone.iter().map(|s| s.abs()).fold(0.0f32, f32::max) > 0.49);

    let impulse = gen_dirac(1.0, 48_000, 0.01);
    println!("dirac: {} samples, first {:.6}", impulse.len(), impulse[0]);
    assert_eq!(impulse.len(), frames_for(0.01, 48_000));
    assert!(impulse[0] > 0.999);
    assert!(impulse[1..].iter().all(|&s| s == 0.0));
}
