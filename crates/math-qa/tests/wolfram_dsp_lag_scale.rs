//! Wolfram cross-check: `estimate_lag_with_confidence` at tiny (1e-9 / 1e-8)
//! signal scales where `f64::EPSILON` energy thresholds falsely rejected valid
//! delayed signals.
//!
//! Oracle: `wolfram/dsp_lag_scale.wls`

use math_audio_dsp::analysis::estimate_lag_with_confidence;
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "dsp_lag_scale";
const CASE_ID: &str = "math-qa.dsp-lag-scale.v1";
const TOL: f64 = 1e-4;

#[test]
fn wolfram_dsp_lag_scale() {
    let Some(ref_json) = reference(CASE, "dsp_lag_scale.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let mut max_err = 0.0_f64;
    for label in ["both_tiny", "asymmetric_tiny", "short_tiny"] {
        let entry = &ref_json[label];
        let reference_sig: Vec<f32> = entry["reference"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let recorded_sig: Vec<f32> = entry["recorded"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let exp_lag = entry["lag_samples"].as_i64().unwrap() as isize;
        let exp_norm = entry["normalized_peak"].as_f64().unwrap();

        let got = estimate_lag_with_confidence(&reference_sig, &recorded_sig)
            .unwrap_or_else(|e| panic!("{label}: estimate_lag_with_confidence failed: {e}"));

        assert_eq!(got.lag_samples, exp_lag, "{label}: lag_samples mismatch");
        assert_close_abs(
            f64::from(got.normalized_peak),
            exp_norm,
            TOL,
            &format!("{label} normalized_peak"),
        );

        max_err = max_err.max((f64::from(got.normalized_peak) - exp_norm).abs());
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "ratio".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
