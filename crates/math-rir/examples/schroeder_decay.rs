//! Schroeder backward integration of a synthetic exponential decay.

use math_rir::schroeder_curve;

fn main() {
    let sr = 48_000.0;
    let rir: Vec<f32> = (0..48_000)
        .map(|n| (-(n as f32) / (0.3 * sr as f32)).exp())
        .collect();
    let curve = schroeder_curve(&rir, sr);
    println!(
        "curve samples: {}, noise cutoff: {}",
        curve.samples.len(),
        curve.noise_cutoff_sample
    );
    assert!(!curve.samples.is_empty());
    assert!(curve.samples.iter().all(|v| v.is_finite()));
    assert!(curve.samples.windows(2).all(|w| w[1] <= w[0] + 1e-9));
    println!(
        "first: {:.3} dB, last: {:.3} dB",
        curve.samples[0],
        curve.samples[curve.samples.len() - 1]
    );
}
