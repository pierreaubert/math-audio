//! ISO 3382 broadband metrics for a synthetic exponential-decay response.

use math_rir::analyze_iso3382;

fn main() {
    let sr = 48_000.0;
    let rir: Vec<f32> = (0..96_000)
        .map(|n| (-(n as f32) / (0.3 * sr as f32)).exp())
        .collect();
    let m = analyze_iso3382(&rir, sr);
    println!(
        "T30 = {:.3} s, EDT = {:.3} s, C80 = {:.2} dB, Ts = {:.1} ms",
        m.t30_s,
        m.edt_s,
        m.c80_db,
        m.ts_s * 1000.0
    );
    assert!(m.t30_s.is_finite() && m.t30_s > 0.0);
    assert!(m.edt_s.is_finite() && m.edt_s > 0.0);
    assert!(m.c80_db.is_finite());
    assert!(m.ts_s.is_finite() && m.ts_s >= 0.0);
}
