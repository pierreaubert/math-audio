//! Wolfram cross-check: warped-biquad lambda guard on retune.
//!
//! Oracle: `wolfram/warped_guard.wls` (effective lambda = clamp to
//! +-0.9999, PeakMatched centre gain = requested dB). A filter
//! retuned through `update_params` must be the same filter as one
//! constructed with `new`, including for lambda = 1 and NaN.

use math_audio_iir_fir::{BiquadFilterType, WarpedBiquad};
use math_qa::{QaResult, emit_result, provenance, reference};

const CASE: &str = "warped_guard";
const CASE_ID: &str = "math-qa.warped-guard.v1";
const TOL: f64 = 1e-9;

#[test]
fn wolfram_warped_guard() {
    let Some(ref_json) = reference(CASE, "warped_guard.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let inputs: Vec<f64> = serde_json::from_value(ref_json["lambda_inputs"].clone()).unwrap();
    let expected_fc_db: f64 =
        serde_json::from_value(ref_json["peak_matched_fc_gain_db"].clone()).unwrap();

    let mut max_err = 0.0f64;
    for lambda in inputs.iter().copied().chain([f64::NAN, f64::INFINITY]) {
        let fresh = WarpedBiquad::new(
            BiquadFilterType::PeakMatched,
            1000.0,
            48_000.0,
            2.0,
            6.0,
            lambda,
        );
        let mut retuned = WarpedBiquad::new(
            BiquadFilterType::PeakMatched,
            500.0,
            48_000.0,
            1.0,
            3.0,
            0.25,
        );
        retuned.update_params(
            BiquadFilterType::PeakMatched,
            1000.0,
            48_000.0,
            2.0,
            6.0,
            lambda,
        );
        for f in [100.0, 1000.0, 5000.0] {
            let want = fresh.complex_response(f);
            let got = retuned.complex_response(f);
            assert!(
                got.re.is_finite() && got.im.is_finite(),
                "lambda={lambda}: non-finite response at {f} Hz: {got:?}"
            );
            let err = math_qa::complex_rel_error(got, want);
            assert!(
                err <= TOL,
                "lambda={lambda} f={f}: retuned {got:?} vs fresh {want:?} rel {err:.3e}"
            );
            max_err = max_err.max(err);
        }
        let fc_db = 20.0 * retuned.complex_response(1000.0).norm().log10();
        assert!(
            (fc_db - expected_fc_db).abs() <= 1e-6,
            "lambda={lambda}: |H(fc)| = {fc_db} dB, want {expected_fc_db} dB"
        );
    }
    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "complex_response_relative_error".to_string(),
        unit: "ratio".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
