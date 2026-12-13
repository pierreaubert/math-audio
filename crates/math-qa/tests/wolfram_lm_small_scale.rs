//! Wolfram cross-check: Levenberg-Marquardt on a well-conditioned tiny-scale problem.
//!
//! Oracle: `wolfram/lm_small_scale.wls` (`J^T J = 1e-14 I_2`, exact minimizer `[3, -2]`).
//! Pinning `pivot_tol = 1e-12 * anorm.max(1.0)` falsely rejected `J^T J` as singular.

use math_audio_optimisation::{LMConfigBuilder, levenberg_marquardt};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};
use ndarray::{Array1, array};

const CASE: &str = "lm_small_scale";
const CASE_ID: &str = "math-qa.lm-small-scale.v1";
const TOL: f64 = 1e-6;

#[test]
fn wolfram_lm_small_scale() {
    let Some(ref_json) = reference(CASE, "lm_small_scale.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let want: Vec<f64> = serde_json::from_value(ref_json["x"].clone()).unwrap();

    let residual = |x: &Array1<f64>| array![1e-7 * (x[0] - 3.0), 1e-7 * (x[1] + 2.0)];
    let cfg = LMConfigBuilder::new()
        .x0(array![0.0, 0.0])
        .maxiter(50)
        .tol(1e-12)
        .atol(1e-30)
        .lambda_init(1e-3)
        .build();
    let report =
        levenberg_marquardt(&residual, &[(-10.0, 10.0), (-10.0, 10.0)], cfg).expect("LM failed");

    let mut max_err = 0.0_f64;
    for (i, &w) in want.iter().enumerate() {
        assert_close_abs(report.x[i], w, TOL, &format!("x[{i}]"));
        max_err = max_err.max((report.x[i] - w).abs());
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "parameter".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
