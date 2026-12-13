//! Wolfram cross-check: comb-filter ripple for reflections stronger than direct sound.
//!
//! Oracle: `wolfram/comb_ripple.wls` (`20 Log10[(1 + g) / |1 - g|]`).
//! For g > 1 (e.g. focusing reflection), min |1 + g e^{-jw dt}| = g - 1 > 0,
//! so comb ripple is finite rather than +Infinity.

use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};
use math_rir::report::{ReflectionTableConfig, early_reflection_table};

const CASE: &str = "comb_ripple";
const CASE_ID: &str = "math-qa.comb-ripple.v1";
const TOL_DB: f64 = 1.0;

fn synthetic_rir(sr: f64, delay_samples: usize, gain: f32) -> Vec<f32> {
    let mut rir = vec![0.0_f32; (sr * 0.1) as usize];
    let direct = 480usize;
    rir[direct] = 1.0;
    rir[direct + delay_samples] = gain;
    rir
}

#[test]
fn wolfram_comb_ripple() {
    let Some(ref_json) = reference(CASE, "comb_ripple.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let values = ref_json["values"].clone();

    let sr = 48_000.0;
    let mut max_err = 0.0_f64;
    for (key, gain) in [("g_0p5", 0.5_f32), ("g_1p5", 1.5_f32), ("g_1p8", 1.8_f32)] {
        let want: f64 = serde_json::from_value(values[key].clone()).unwrap();
        let rir = synthetic_rir(sr, 240, gain);
        let table = early_reflection_table(&rir, sr, &ReflectionTableConfig::default());
        assert!(!table.reflections.is_empty(), "{key}: no reflection found");
        let got = table.reflections[0].comb_ripple_db;
        assert!(
            got.is_finite(),
            "{key}: expected finite ripple {want} dB, got {got}"
        );
        assert_close_abs(got, want, TOL_DB, key);
        max_err = max_err.max((got - want).abs());
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "dB".to_string(),
        error: max_err,
        tolerance: TOL_DB,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
