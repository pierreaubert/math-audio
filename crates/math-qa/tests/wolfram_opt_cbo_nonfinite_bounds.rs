//! Wolfram cross-check: `constrained_bayesian_optimization` sanitization of
//! `+Inf`/`NaN` objective and constraint evaluations, zero-width (`lo == hi`)
//! bounds, and disparate parameter scales (`1e-8` vs `1e6`).
//!
//! Oracle: `wolfram/opt_cbo_nonfinite_bounds.wls`.

use math_audio_optimisation::bayesian::{
    BayesOptConstraint, ConstrainedBayesOptConfig, constrained_bayesian_optimization,
};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};
use ndarray::Array1;
use std::sync::Arc;

const CASE: &str = "opt_cbo_nonfinite_bounds";
const CASE_ID: &str = "math-qa.opt-cbo-nonfinite-bounds.v1";
const TOL: f64 = 5e-2;

#[test]
fn wolfram_opt_cbo_nonfinite_bounds() {
    let Some(ref_json) = reference(CASE, "opt_cbo_nonfinite_bounds.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    // Case 1: +Inf refusal objective (x0 < 1.2) and NaN refusal constraint (x1 > 0.5),
    // with polish disabled so surrogate CEI acquisition must stay finite and converge.
    let want1_fun: f64 = serde_json::from_value(ref_json["case1_fun"].clone()).unwrap();
    let f1 = |x: &Array1<f64>| {
        if x[0] < 1.2 {
            f64::INFINITY
        } else {
            (x[0] - 2.0).powi(2) + (x[1] + 4.3).powi(2)
        }
    };
    let c1 = vec![BayesOptConstraint {
        fun: Arc::new(
            |x: &Array1<f64>| {
                if x[1] > 0.5 { f64::NAN } else { 3.5 - x[0] }
            },
        ),
    }];
    let rep1 = constrained_bayesian_optimization(
        &f1,
        &c1,
        ConstrainedBayesOptConfig {
            bounds: vec![(-10.0, 10.0), (-10.0, 10.0)],
            initial_samples: 6,
            maxeval: 60,
            polish_fraction: 0.0,
            seed: Some(11),
            ..Default::default()
        },
    )
    .expect("CBO case 1 should run");
    assert!(rep1.feasible, "case 1 should find a feasible point");
    assert_close_abs(rep1.fun, want1_fun, TOL, "case1 fun");

    // Case 2: Zero-width bound in dim 0 (x0 == 1.0), active constraint 2.7 - x1 <= 0.
    let want2_fun: f64 = serde_json::from_value(ref_json["case2_fun"].clone()).unwrap();
    let want2_x: Vec<f64> = serde_json::from_value(ref_json["case2_x"].clone()).unwrap();
    let f2 = |x: &Array1<f64>| (x[0] - 1.0).powi(2) + (x[1] - 2.345).powi(2);
    let c2 = vec![BayesOptConstraint {
        fun: Arc::new(|x: &Array1<f64>| 2.7 - x[1]),
    }];
    let rep2 = constrained_bayesian_optimization(
        &f2,
        &c2,
        ConstrainedBayesOptConfig {
            bounds: vec![(1.0, 1.0), (-50.0, 50.0)],
            maxeval: 25,
            seed: Some(11),
            ..Default::default()
        },
    )
    .expect("CBO case 2 should run");
    assert!(rep2.feasible, "case 2 should be feasible");
    assert_close_abs(rep2.fun, want2_fun, 1e-3, "case2 fun");
    assert_close_abs(rep2.x[0], want2_x[0], 1e-12, "case2 x[0]");

    // Case 3: Disparate parameter scales ([0, 1e-8] x [0, 1e6]).
    let want3_fun: f64 = serde_json::from_value(ref_json["case3_fun"].clone()).unwrap();
    let f3 = |x: &Array1<f64>| (1e8 * x[0] - 0.3).powi(2) + (1e-6 * x[1] - 0.7).powi(2);
    let c3 = vec![BayesOptConstraint {
        fun: Arc::new(|x: &Array1<f64>| 0.5 - 1e-6 * x[1]),
    }];
    let rep3 = constrained_bayesian_optimization(
        &f3,
        &c3,
        ConstrainedBayesOptConfig {
            bounds: vec![(0.0, 1e-8), (0.0, 1e6)],
            maxeval: 30,
            seed: Some(11),
            ..Default::default()
        },
    )
    .expect("CBO case 3 should run");
    assert!(rep3.feasible, "case 3 should be feasible");
    assert_close_abs(rep3.fun, want3_fun, 1e-3, "case3 fun");

    // Case 4: Wide-bound span overflow (hi - lo == +Inf) must be rejected before probing f(x).
    let overflow_half: f64 = serde_json::from_value(ref_json["overflow_half"].clone()).unwrap();
    let span_overflows: bool = serde_json::from_value(ref_json["span_overflows"].clone()).unwrap();
    assert!(span_overflows);
    let overflow_res = constrained_bayesian_optimization(
        &|x: &Array1<f64>| x[0] * x[0],
        &[],
        ConstrainedBayesOptConfig {
            bounds: vec![(-overflow_half, overflow_half)],
            maxeval: 20,
            seed: Some(11),
            ..Default::default()
        },
    );
    assert!(
        overflow_res.is_err(),
        "CBO must reject wide bounds whose span overflows f64"
    );

    let max_err = (rep1.fun - want1_fun)
        .abs()
        .max((rep2.fun - want2_fun).abs())
        .max((rep3.fun - want3_fun).abs());
    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "objective".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
