//! Wolfram cross-check: `bark_to_hz` exact inverse of Zwicker `hz_to_bark`.
//!
//! Oracle: `wolfram/bark_inverse.wls`. Guards against the wrong initial guess
//! `600 * sinh(z) / 7` clamping to 25 kHz and leaving up to 940 Hz error.

use math_audio_dsp::psychoacoustics::{bark_to_hz, hz_to_bark};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "bark_inverse";
const CASE_ID: &str = "math-qa.bark-inverse.v1";
const TOL_HZ: f64 = 1e-4;

#[test]
fn wolfram_bark_inverse() {
    let Some(ref_json) = reference(CASE, "bark_inverse.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let freqs: Vec<f64> = serde_json::from_value(ref_json["freqs_hz"].clone()).unwrap();
    let barks: Vec<f64> = serde_json::from_value(ref_json["barks"].clone()).unwrap();
    assert_eq!(freqs.len(), barks.len());

    let mut max_err = 0.0f64;
    for (&f, &z_ref) in freqs.iter().zip(barks.iter()) {
        let z_rust = hz_to_bark(f);
        assert_close_abs(z_rust, z_ref, 1e-12, &format!("hz_to_bark({f})"));
        let f_back = bark_to_hz(z_ref);
        assert_close_abs(f_back, f, TOL_HZ, &format!("bark_to_hz(z({f}))"));
        max_err = max_err.max((f_back - f).abs());
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "Hz".to_string(),
        error: max_err,
        tolerance: TOL_HZ,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
