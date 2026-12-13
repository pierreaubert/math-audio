//! Wolfram cross-check: COBRA handling of zero-width (`lo == hi`) bounds
//! and disparate parameter scales (`1e-8` vs `1e6`).
//!
//! Oracle: `wolfram/opt_cobra_bounds_scale.wls`.

use math_audio_optimisation::cobra::{CobraConfig, CobraConstraint, cobra};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};
use ndarray::Array1;
use std::sync::Arc;

const CASE: &str = "opt_cobra_bounds_scale";
const CASE_ID: &str = "math-qa.opt-cobra-bounds-scale.v1";
const TOL: f64 = 1e-3;

#[test]
fn wolfram_opt_cobra_bounds_scale() {
    let Some(ref_json) = reference(CASE, "opt_cobra_bounds_scale.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    // Case 1: Zero-width bound in dim 0 (x0 == 1.0), active constraint 2.7 - x1 <= 0.
    let want1_fun: f64 = serde_json::from_value(ref_json["case1_fun"].clone()).unwrap();
    let want1_x: Vec<f64> = serde_json::from_value(ref_json["case1_x"].clone()).unwrap();
    let f1 = |x: &Array1<f64>| (x[0] - 1.0).powi(2) + (x[1] - 2.345).powi(2);
    let c1 = vec![CobraConstraint {
        fun: Arc::new(|x: &Array1<f64>| 2.7 - x[1]),
    }];
    let rep1 = cobra(
        &f1,
        &c1,
        CobraConfig {
            bounds: vec![(1.0, 1.0), (-5.0, 5.0)],
            maxeval: 30,
            seed: Some(42),
            ..Default::default()
        },
    )
    .expect("cobra case 1 should run");
    assert!(rep1.feasible, "case 1 should be feasible");
    assert_close_abs(rep1.fun, want1_fun, TOL, "case1 fun");
    assert_close_abs(rep1.x[0], want1_x[0], 1e-12, "case1 x[0]");
    assert_close_abs(rep1.x[1], want1_x[1], 1e-2, "case1 x[1]");

    // Case 2: Disparate parameter scales ([0, 1e-8] x [0, 1e6]).
    let want2_fun: f64 = serde_json::from_value(ref_json["case2_fun"].clone()).unwrap();
    let f2 = |x: &Array1<f64>| (1e8 * x[0] - 0.3).powi(2) + (1e-6 * x[1] - 0.7).powi(2);
    let c2 = vec![CobraConstraint {
        fun: Arc::new(|x: &Array1<f64>| 0.5 - 1e-6 * x[1]),
    }];
    let rep2 = cobra(
        &f2,
        &c2,
        CobraConfig {
            bounds: vec![(0.0, 1e-8), (0.0, 1e6)],
            maxeval: 40,
            seed: Some(7),
            ..Default::default()
        },
    )
    .expect("cobra case 2 should run");
    assert!(rep2.feasible, "case 2 should be feasible");
    assert_close_abs(rep2.fun, want2_fun, TOL, "case2 fun");

    // Case 3: Wide-bound span overflow (hi - lo == +Inf) must be rejected before probing f(x).
    let overflow_half: f64 = serde_json::from_value(ref_json["overflow_half"].clone()).unwrap();
    let span_overflows: bool = serde_json::from_value(ref_json["span_overflows"].clone()).unwrap();
    assert!(span_overflows);
    let overflow_res = cobra(
        &|x: &Array1<f64>| x[0] * x[0],
        &[],
        CobraConfig {
            bounds: vec![(-overflow_half, overflow_half)],
            maxeval: 20,
            seed: Some(1),
            ..Default::default()
        },
    );
    assert!(
        overflow_res.is_err(),
        "cobra must reject wide bounds whose span overflows f64"
    );

    let max_err = (rep1.fun - want1_fun)
        .abs()
        .max((rep2.fun - want2_fun).abs());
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
