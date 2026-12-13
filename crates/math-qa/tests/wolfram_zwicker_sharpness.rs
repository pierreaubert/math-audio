//! Wolfram cross-check: Fastl & Zwicker sharpness weighting and `sharpness()`.
//!
//! Oracle: `wolfram/zwicker_sharpness.wls` implements Fastl & Zwicker
//! (*Psychoacoustics: Facts and Models*, 3rd ed., Ch. 9, Eq. 9.1):
//! `g(z) = 1` for `z <= 16`, `0.066 * exp(0.171 * z)` for `z > 16`, and
//! `S = 0.11 * sum(N'(z) * g(z) * z) / sum(N'(z))`.

use math_audio_dsp::psychoacoustics::{SHARPNESS_WEIGHT, sharpness};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "zwicker_sharpness";
const CASE_ID: &str = "math-qa.zwicker-sharpness.v1";
const TOL: f64 = 1e-6;

#[test]
fn wolfram_zwicker_sharpness() {
    let Some(ref_json) = reference(CASE, "zwicker_sharpness.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let want_weights: Vec<f64> = serde_json::from_value(ref_json["weights"].clone()).unwrap();
    assert_eq!(want_weights.len(), 24);
    let mut max_err = 0.0_f64;

    for (i, (&got, &want)) in SHARPNESS_WEIGHT.iter().zip(want_weights.iter()).enumerate() {
        assert_close_abs(got, want, TOL, &format!("SHARPNESS_WEIGHT[{i}]"));
        max_err = max_err.max((got - want).abs());
    }

    for entry in ref_json["cases"].as_array().unwrap() {
        let id = entry["id"].as_str().unwrap();
        let sl_vec: Vec<f64> = serde_json::from_value(entry["specific_loudness"].clone()).unwrap();
        let sl: [f64; 24] = sl_vec.try_into().unwrap();
        let want: f64 = serde_json::from_value(entry["sharpness_acum"].clone()).unwrap();
        let got = sharpness(&sl);
        assert_close_abs(got, want, TOL, id);
        max_err = max_err.max((got - want).abs());
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "acum".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
