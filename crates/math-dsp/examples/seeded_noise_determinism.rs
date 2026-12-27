//! Seeded white noise repeats exactly for one seed and changes for another.

use math_audio_dsp::gen_white_noise_seeded;

fn main() {
    let first = gen_white_noise_seeded(0.8, 48_000, 0.1, 42);
    let second = gen_white_noise_seeded(0.8, 48_000, 0.1, 42);
    let other = gen_white_noise_seeded(0.8, 48_000, 0.1, 43);
    println!(
        "samples: {}, identical: {}, distinct: {}",
        first.len(),
        first == second,
        first != other
    );
    assert!(!first.is_empty());
    assert_eq!(first, second);
    assert_ne!(first, other);
    assert!(first.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
}
