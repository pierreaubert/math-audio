//! Wolfram cross-check: stacking empty (0x0) and multi-row LinearConstraintHelper
//! constraints into DEConfig and solving to the constrained optimum.
//!
//! Oracle: `wolfram/opt_linear_penalty_stack.wls`.

use math_audio_optimisation::{DEConfigBuilder, LinearConstraintHelper, differential_evolution};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};
use ndarray::{Array1, Array2, array};

const CASE: &str = "opt_linear_penalty_stack";
const CASE_ID: &str = "math-qa.opt-linear-penalty-stack.v1";
const TOL: f64 = 1e-2;

#[test]
fn wolfram_opt_linear_penalty_stack() {
    let Some(ref_json) = reference(CASE, "opt_linear_penalty_stack.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let min_f: f64 = serde_json::from_value(ref_json["min_f"].clone()).unwrap();
    let min_x: Vec<f64> = serde_json::from_value(ref_json["min_x"].clone()).unwrap();

    let mut cfg = DEConfigBuilder::new()
        .seed(42)
        .maxiter(300)
        .popsize(25)
        .tol(1e-6)
        .build()
        .unwrap();

    // Start with an empty 0x0 linear constraint matrix, then stack c1 and c2,
    // then stack another empty 0x0 matrix.
    let empty = LinearConstraintHelper {
        a: Array2::zeros((0, 0)),
        lb: Array1::zeros(0),
        ub: Array1::zeros(0),
    };
    let c1 = LinearConstraintHelper {
        a: array![[1.0, 1.0]],
        lb: array![2.0],
        ub: array![f64::INFINITY],
    };
    let c2 = LinearConstraintHelper {
        a: array![[1.0, -1.0]],
        lb: array![f64::NEG_INFINITY],
        ub: array![0.0],
    };

    empty.apply_to(&mut cfg, 1.0);
    c1.apply_to(&mut cfg, 1e5);
    c2.apply_to(&mut cfg, 1e4);
    empty.apply_to(&mut cfg, 1.0);

    let obj = |x: &Array1<f64>| (x[0] + 1.0).powi(2) + (x[1] + 1.0).powi(2);
    let rep = differential_evolution(&obj, &[(-3.0, 3.0), (-3.0, 3.0)], cfg).unwrap();

    let err_f = (rep.fun - min_f).abs();
    let err_x0 = (rep.x[0] - min_x[0]).abs();
    let err_x1 = (rep.x[1] - min_x[1]).abs();
    assert_close_abs(rep.fun, min_f, TOL, "min_f");
    assert_close_abs(rep.x[0], min_x[0], TOL, "min_x[0]");
    assert_close_abs(rep.x[1], min_x[1], TOL, "min_x[1]");

    let max_err = err_f.max(err_x0).max(err_x1);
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
