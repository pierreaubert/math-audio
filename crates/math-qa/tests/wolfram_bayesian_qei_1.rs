//! Wolfram cross-check: default `BayesOptConfig` (`batch_size = 1`, `QExpectedImprovement`)
//! must minimize the objective (not maximize the GP mean).
//!
//! Oracle: `wolfram/bayesian_qei_1.wls` (min of (x - 1)^2 on [-5, 5] is 0 at x = 1).

use math_audio_optimisation::{BayesOptConfig, bayesian_optimization};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};
use ndarray::Array1;

const CASE: &str = "bayesian_qei_1";
const CASE_ID: &str = "math-qa.bayesian-qei-1.v1";
const TOL: f64 = 0.05;

#[test]
fn wolfram_bayesian_qei_1() {
    let Some(ref_json) = reference(CASE, "bayesian_qei_1.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let want_x: f64 = serde_json::from_value(ref_json["min_x"].clone()).unwrap();
    let want_fun: f64 = serde_json::from_value(ref_json["min_fun"].clone()).unwrap();

    // Default config uses batch_size = 1 and BayesAcquisition::QExpectedImprovement.
    let cfg = BayesOptConfig {
        bounds: vec![(-5.0, 5.0)],
        maxeval: 25,
        seed: Some(42),
        ..Default::default()
    };
    let report = bayesian_optimization(&|x: &Array1<f64>| (x[0] - 1.0).powi(2), cfg)
        .expect("bayesian_optimization failed");

    assert_close_abs(report.fun, want_fun, TOL, "minimum fun");
    assert_close_abs(report.x[0], want_x, 0.25, "minimizer x");

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "objective".to_string(),
        error: (report.fun - want_fun).abs(),
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
