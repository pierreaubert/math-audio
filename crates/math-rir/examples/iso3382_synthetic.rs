//! ISO 3382 metrics of a synthetic decaying impulse response.
//!
//! White noise under an exponential envelope with a 1.0 s decay should
//! give T30 and EDT near 1.0 s, with a positive C80 for the fast start.
//!
//! Run with:
//! ```shell
//! cargo run --release -p math-rir --example iso3382_synthetic
//! ```

use math_rir::analyze_iso3382;

fn main() {
    let sample_rate = 48_000.0;
    let target_t60 = 1.0_f32;

    // -60 dB after 1.0 s, then the tail fades out over 3 s.
    let duration = 3.0_f32;
    let n = (duration * sample_rate as f32) as usize;
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut rir: Vec<f32> = Vec::with_capacity(n);
    for i in 0..n {
        // Deterministic xorshift noise in [-1, 1].
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let sample = (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
        let t = i as f32 / sample_rate as f32;
        rir.push((sample * 10.0f64.powf(-3.0 * t as f64 / target_t60 as f64)) as f32);
    }
    rir[0] = 1.0; // direct arrival

    let m = analyze_iso3382(&rir, sample_rate);
    println!("target T60: {target_t60:.2} s");
    println!("T30:  {:.3} s", m.t30_s);
    println!("EDT:  {:.3} s", m.edt_s);
    println!("C80:  {:.1} dB", m.c80_db);
    println!("C50:  {:.1} dB", m.c50_db);
    println!("Ts:   {:.0} ms", m.ts_s * 1000.0);
    assert!(
        (m.t30_s - target_t60 as f64).abs() < 0.15,
        "T30 too far from target"
    );
}
