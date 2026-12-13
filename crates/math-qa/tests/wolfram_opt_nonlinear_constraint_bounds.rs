//! Wolfram cross-check: NonlinearConstraintHelper interval classification
//! without overflow to equality on huge finite bounds.
//!
//! Oracle: `wolfram/opt_nonlinear_constraint_bounds.wls`.

use math_audio_optimisation::{DEConfig, DEConfigBuilder, NonlinearConstraintHelper};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};
use ndarray::Array1;
use std::sync::Arc;

const CASE: &str = "opt_nonlinear_constraint_bounds";
const CASE_ID: &str = "math-qa.opt-nonlinear-constraint-bounds.v1";
const TOL: f64 = 1e-9;

fn eval_nlc_penalty(lb: f64, ub: f64, x_val: f64, w_ineq: f64, w_eq: f64) -> (f64, usize, usize) {
    let helper = NonlinearConstraintHelper {
        fun: Arc::new(|x: &Array1<f64>| x.clone()),
        lb: Array1::from_vec(vec![lb]),
        ub: Array1::from_vec(vec![ub]),
    };
    let mut cfg: DEConfig = DEConfigBuilder::new().build().unwrap();
    helper.apply_to(&mut cfg, w_ineq, w_eq);
    let pt = Array1::from_vec(vec![x_val]);
    let mut total = 0.0;
    for (f, w) in &cfg.penalty_ineq {
        let viol = f(&pt).max(0.0);
        total += w * viol * viol;
    }
    for (h, w) in &cfg.penalty_eq {
        let v = h(&pt);
        total += w * v * v;
    }
    (total, cfg.penalty_ineq.len(), cfg.penalty_eq.len())
}

#[test]
fn wolfram_opt_nonlinear_constraint_bounds() {
    let Some(ref_json) = reference(CASE, "opt_nonlinear_constraint_bounds.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let huge = 9e307_f64;
    let cases: &[(&str, f64, f64, f64, usize, usize)] = &[
        ("huge_interval_at_zero", -huge, huge, 0.0, 2, 0),
        ("huge_interval_at_100", -huge, huge, 100.0, 2, 0),
        ("huge_equality_at_half", huge, huge, huge, 0, 1),
        ("near_equality_at_2", 1.0, 1.0 + 1e-13, 2.0, 0, 1),
        ("upper_only_at_2", f64::NEG_INFINITY, 10.0, 2.0, 1, 0),
        ("upper_only_at_12", f64::NEG_INFINITY, 10.0, 12.0, 1, 0),
        ("two_sided_at_0", 1.0, 3.0, 0.0, 2, 0),
        ("two_sided_at_2", 1.0, 3.0, 2.0, 2, 0),
        ("two_sided_at_4", 1.0, 3.0, 4.0, 2, 0),
    ];

    let mut max_err = 0.0_f64;
    for &(key, lb, ub, x_val, exp_ineq, exp_eq) in cases {
        let expected: f64 = serde_json::from_value(ref_json[key].clone()).unwrap();
        let (actual, n_ineq, n_eq) = eval_nlc_penalty(lb, ub, x_val, 7.0, 11.0);
        assert_eq!(
            (n_ineq, n_eq),
            (exp_ineq, exp_eq),
            "{key}: expected (ineq={exp_ineq}, eq={exp_eq}), got (ineq={n_ineq}, eq={n_eq})"
        );
        assert_close_abs(actual, expected, TOL, key);
        max_err = max_err.max((actual - expected).abs());
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "penalty".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
