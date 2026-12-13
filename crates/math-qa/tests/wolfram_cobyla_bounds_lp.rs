//! Wolfram cross-check: COBYLA initial simplex bounds, active-set `trstlp` exchange,
//! and `ftol_abs` stopping when `ftol_rel == 0.0`.
//!
//! Oracle: `wolfram/cobyla_bounds_lp.wls`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use math_audio_optimisation::cobyla::{
    CobylaConfig, CobylaConstraint, CobylaRhoBegin, CobylaStopTols, CobylaTermination, cobyla,
    cobyla_with_termination,
};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};
use ndarray::Array1;

const CASE: &str = "cobyla_bounds_lp";
const CASE_ID: &str = "math-qa.cobyla-bounds-lp.v1";
const TOL: f64 = 1e-3;

#[test]
fn wolfram_cobyla_bounds_lp() {
    let Some(ref_json) = reference(CASE, "cobyla_bounds_lp.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    // 1. Initial simplex step with x0 = 0.8 in [0, 1] and rhobeg = 1.0 must stay in bounds.
    let violated = Arc::new(AtomicBool::new(false));
    let v_clone = Arc::clone(&violated);
    let f1 = move |x: &Array1<f64>| {
        if x[0] < 0.0 || x[0] > 1.0 {
            v_clone.store(true, Ordering::Relaxed);
        }
        (1.0 - x[0]).sqrt() + (x[0] - 0.3).powi(2)
    };
    let cfg1 = CobylaConfig {
        x0: Array1::from(vec![0.8]),
        bounds: vec![(0.0, 1.0)],
        maxeval: 200,
        rho_begin: CobylaRhoBegin::All(1.0),
        ..Default::default()
    };
    let rep1 = cobyla(&f1, &[], cfg1).expect("cobyla case1");
    assert!(
        !violated.load(Ordering::Relaxed),
        "COBYLA probed outside [0, 1] during initial simplex construction"
    );
    let want1_fun: f64 = serde_json::from_value(ref_json["case1_fun"].clone()).unwrap();
    assert!(rep1.fun.is_finite(), "case1 fun must be finite (not NaN)");
    assert_close_abs(rep1.fun, want1_fun, TOL, "case1 fun");

    // 2. 2D constrained optimum where nact == n at vertex (1, 1):
    //    min -(x + y) s.t. x >= 1, y >= 1, x^2 + y^2 <= 4.
    let f2 = |x: &Array1<f64>| -(x[0] + x[1]);
    let c2 = vec![
        CobylaConstraint {
            fun: Arc::new(|x: &Array1<f64>| 1.0 - x[0]),
        },
        CobylaConstraint {
            fun: Arc::new(|x: &Array1<f64>| 1.0 - x[1]),
        },
        CobylaConstraint {
            fun: Arc::new(|x: &Array1<f64>| x[0] * x[0] + x[1] * x[1] - 4.0),
        },
    ];
    let cfg2 = CobylaConfig {
        x0: Array1::from(vec![1.0, 1.0]),
        bounds: vec![(-5.0, 5.0), (-5.0, 5.0)],
        maxeval: 400,
        rho_begin: CobylaRhoBegin::All(0.5),
        ..Default::default()
    };
    let rep2 = cobyla(&f2, &c2, cfg2).expect("cobyla case2");
    let want2_fun: f64 = serde_json::from_value(ref_json["case2_fun"].clone()).unwrap();
    assert_close_abs(rep2.fun, want2_fun, TOL, "case2 fun");

    // 3. ftol_abs must trigger FunctionToleranceReached even when ftol_rel == 0.0.
    //    From x0 = 0.1 toward x* = 0.37, f drops by 0.0729 < ftol_abs = 0.1.
    let cfg3 = CobylaConfig {
        x0: Array1::from(vec![0.1]),
        bounds: vec![(-10.0, 10.0)],
        maxeval: 500,
        rho_begin: CobylaRhoBegin::All(0.5),
        stop_tol: CobylaStopTols {
            stopval: 0.0,
            ftol_rel: 0.0,
            ftol_abs: 0.1,
            xtol_rel: 1e-12,
            xtol_abs: 0.0,
        },
    };
    let (_, term3) = cobyla_with_termination(&|x: &Array1<f64>| (x[0] - 0.37).powi(2), &[], cfg3)
        .expect("cobyla case3");
    assert_eq!(
        term3,
        CobylaTermination::FunctionToleranceReached,
        "ftol_abs with ftol_rel=0 must trigger FunctionToleranceReached, got {term3:?}"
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
