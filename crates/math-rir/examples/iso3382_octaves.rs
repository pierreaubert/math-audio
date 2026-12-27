//! Per-octave ISO 3382 metrics for a synthetic exponential-decay response.

use math_rir::{ISO_OCTAVE_CENTERS_HZ, analyze_iso3382_octaves};

fn main() {
    let sr = 48_000.0;
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let rir: Vec<f32> = (0..192_000)
        .map(|n| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let noise = ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0;
            noise * (-(n as f32) / (0.3 * sr as f32)).exp()
        })
        .collect();
    let bands = analyze_iso3382_octaves(&rir, sr);
    for (fc, m) in &bands {
        println!(
            "{fc:>5.0} Hz: T30 = {:.3} s, C50 = {:.2} dB",
            m.t30_s, m.c50_db
        );
    }
    assert_eq!(bands.len(), ISO_OCTAVE_CENTERS_HZ.len());
    assert_eq!(
        bands.iter().map(|(fc, _)| *fc).collect::<Vec<_>>(),
        ISO_OCTAVE_CENTERS_HZ.to_vec()
    );
    assert!(bands.iter().all(|(_, m)| m.c50_db.is_finite()));
}
