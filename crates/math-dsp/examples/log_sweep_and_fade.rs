//! Generate a logarithmic sweep, apply a fade-in, and check the error case.

use math_audio_dsp::{apply_fade_in, gen_log_sweep, try_gen_log_sweep};

fn main() {
    let mut sweep = gen_log_sweep(20.0, 20_000.0, 0.5, 48_000, 1.0);
    println!("sweep: {} samples", sweep.len());
    assert_eq!(sweep.len(), 48_000);
    assert!(sweep.iter().all(|s| s.is_finite()));
    let mid_before = sweep[2400].abs();
    apply_fade_in(&mut sweep, 4800);
    println!(
        "mid-fade sample: {:.6} before, {:.6} after",
        mid_before,
        sweep[2400].abs()
    );
    assert!(sweep[2400].abs() < mid_before);

    let bad = try_gen_log_sweep(0.0, 20_000.0, 0.5, 48_000, 1.0);
    println!("zero start frequency: {bad:?}");
    assert!(bad.is_err());
}
