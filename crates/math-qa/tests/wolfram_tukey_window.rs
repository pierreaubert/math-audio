//! Wolfram cross-check: exact Tukey window `apply_tukey_window`.
//!
//! Oracle: `wolfram/tukey_window.wls` evaluates `TukeyWindow[i/(N-1) - 1/2, alpha]`
//! across even/odd lengths, fractional half-taper (`N=10, alpha=0.5`), small
//! non-zero `alpha` (`N=5, alpha=0.15`), Hann limit (`N=10, alpha=1.0`), and
//! rectangular limit (`alpha=0.0`).

use math_audio_dsp::analysis::apply_tukey_window;
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "tukey_window";
const CASE_ID: &str = "math-qa.tukey-window.v1";
const TOL: f64 = 1e-5;

#[test]
fn wolfram_tukey_window() {
    let Some(ref_json) = reference(CASE, "tukey_window.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let cases = ref_json["cases"].as_array().unwrap();
    let mut max_err = 0.0_f64;

    for entry in cases {
        let id = entry["id"].as_str().unwrap();
        let n = entry["n"].as_u64().unwrap() as usize;
        let alpha = entry["alpha"].as_f64().unwrap() as f32;
        let want: Vec<f64> = serde_json::from_value(entry["values"].clone()).unwrap();

        let ones = vec![1.0_f32; n];
        let got = apply_tukey_window(&ones, alpha);
        assert_eq!(got.len(), want.len(), "{id}: length mismatch");

        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            let err = (f64::from(g) - w).abs();
            assert_close_abs(f64::from(g), w, TOL, &format!("{id}[{i}]"));
            max_err = max_err.max(err);
        }
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "amplitude".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
