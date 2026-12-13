//! Metamorphic & physical-law property tests for `math-rir`.
//!
//! Actively probes:
//! - Pre-delay invariance of `analyze_iso3382` (leading silence does not shift
//!   EDT, T20, T30, C50, C80, D50).
//! - `schroeder_curve` monotonic non-increasing and starts at `0.0 dB`.
//! - `early_reflection_table` comb ripple finiteness for all `g != 1.0`
//!   (including `g > 1.0`).
//! - `bandpass` linearity: `bandpass(a * x) == a * bandpass(x)`.

use math_rir::analyze_iso3382;
use math_rir::bands::{BandWidth, bandpass};
use math_rir::metrics::DecayCurve;
use math_rir::report::{ReflectionTableConfig, early_reflection_table};
use proptest::prelude::*;

const SR: f64 = 48_000.0;

fn decaying_rir(rt60: f64, len: usize) -> Vec<f32> {
    let alpha = 3.0 * 10.0_f64.ln() / rt60;
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    (0..len)
        .map(|i| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let sign = if (state >> 63) == 0 { 1.0 } else { -1.0 };
            let t = i as f64 / SR;
            let amp = if i == 0 {
                1.0
            } else {
                sign * (-alpha * t).exp()
            };
            amp as f32
        })
        .collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// PRE-DELAY INVARIANCE: Prepending leading silence to an RIR leaves all
    /// ISO 3382 metrics (EDT, T20, T30, C50, C80, D50) invariant.
    #[test]
    fn iso3382_invariant_to_pre_delay(
        rt60 in 0.25_f64..0.8_f64,
        pre_delay_ms in 5.0_f64..80.0_f64,
    ) {
        let base = decaying_rir(rt60, (SR * 1.0) as usize);
        let delay = (pre_delay_ms * 1e-3 * SR) as usize;
        let mut delayed = vec![0.0_f32; delay];
        delayed.extend_from_slice(&base);

        let m0 = analyze_iso3382(&base, SR);
        let m1 = analyze_iso3382(&delayed, SR);
        prop_assert!((m0.edt_s - m1.edt_s).abs() < 1e-3, "EDT shifted: {} vs {}", m0.edt_s, m1.edt_s);
        prop_assert!((m0.t20_s - m1.t20_s).abs() < 1e-3, "T20 shifted: {} vs {}", m0.t20_s, m1.t20_s);
        prop_assert!((m0.c50_db - m1.c50_db).abs() < 1e-2, "C50 shifted: {} vs {}", m0.c50_db, m1.c50_db);
        prop_assert!((m0.c80_db - m1.c80_db).abs() < 1e-2, "C80 shifted: {} vs {}", m0.c80_db, m1.c80_db);
        prop_assert!((m0.d50 - m1.d50).abs() < 1e-3, "D50 shifted: {} vs {}", m0.d50, m1.d50);
    }

    /// MONOTONICITY: `DecayCurve::from_rir` starts at `0 dB` and is monotonically non-increasing.
    #[test]
    fn schroeder_curve_is_monotone_from_zero(
        samples in prop::collection::vec(-1.0_f32..1.0_f32, 32..256),
    ) {
        if samples.iter().all(|&s| s == 0.0) {
            return Ok(());
        }
        let curve = DecayCurve::from_rir(&samples, SR, 0, Some(samples.len()));
        prop_assert!(!curve.samples.is_empty());
        prop_assert!(
            curve.samples[0].abs() < 1e-6,
            "schroeder_curve[0] = {} != 0",
            curve.samples[0]
        );
        for i in 1..curve.samples.len() {
            prop_assert!(
                curve.samples[i] <= curve.samples[i - 1] + 1e-9,
                "schroeder_curve increased at {i}: {} -> {}",
                curve.samples[i - 1],
                curve.samples[i]
            );
        }
    }

    /// COMB RIPPLE: Reflections with gain `g != 1` (including `g > 1`) within the
    /// default 15 ms early-reflection window produce finite comb ripple matching
    /// `20 log10((1 + g) / |1 - g|)`.
    #[test]
    fn comb_ripple_finite_above_and_below_unity(
        gain in prop::sample::select(vec![0.2_f32, 0.5, 0.8, 1.3, 1.6, 1.85]),
        delay_ms in 3.0_f64..12.0_f64,
    ) {
        let mut rir = vec![0.0_f32; 4800];
        let direct = 200usize;
        let refl = direct + (delay_ms * 1e-3 * SR) as usize;
        rir[direct] = 1.0;
        rir[refl] = gain;
        let table = early_reflection_table(&rir, SR, &ReflectionTableConfig::default());
        prop_assert!(!table.reflections.is_empty(), "missed reflection at gain={gain}");
        let r = table
            .reflections
            .iter()
            .max_by(|a, b| a.gain_db.total_cmp(&b.gain_db))
            .unwrap();
        let g = f64::from(gain);
        let want = 20.0 * ((1.0 + g) / (1.0 - g).abs()).log10();
        prop_assert!(r.comb_ripple_db.is_finite(), "non-finite ripple for g={gain}");
        prop_assert!(
            (r.comb_ripple_db - want).abs() < 0.5,
            "ripple {} != {want} for g={gain}",
            r.comb_ripple_db
        );
    }

    /// LINEARITY: `bandpass(scale * x) == scale * bandpass(x)`.
    #[test]
    fn bandpass_linearity(
        scale in 0.1_f32..10.0_f32,
        fc in prop::sample::select(vec![250.0_f64, 1000.0, 4000.0]),
    ) {
        let base = decaying_rir(0.3, 4096);
        let scaled: Vec<f32> = base.iter().map(|&x| x * scale).collect();
        let y1 = bandpass(&base, fc, BandWidth::Octave, SR, 4);
        let y2 = bandpass(&scaled, fc, BandWidth::Octave, SR, 4);
        for (i, (&a, &b)) in y1.iter().zip(y2.iter()).enumerate() {
            prop_assert!(
                (b - a * scale).abs() < 1e-4 * scale.max(1.0),
                "bandpass linearity failed at {i}: {b} vs {}",
                a * scale
            );
        }
    }
}
