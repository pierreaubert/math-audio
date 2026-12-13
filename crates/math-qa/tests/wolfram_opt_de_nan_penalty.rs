//! Wolfram cross-check: DE treats NaN constraint violations as infeasible (+Inf),
//! never as zero penalty (`f64::NAN.max(0.0) == 0.0`).
//!
//! Oracle: `wolfram/opt_de_nan_penalty.wls`.

use math_audio_optimisation::{
    DEConfigBuilder, DEError, LinearPenalty, Strategy, differential_evolution,
};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};
use ndarray::{Array1, Array2, array};
use std::sync::atomic::{AtomicUsize, Ordering};

const CASE: &str = "opt_de_nan_penalty";
const CASE_ID: &str = "math-qa.opt-de-nan-penalty.v1";
const TOL: f64 = 1e-2;

#[test]
fn wolfram_opt_de_nan_penalty() {
    let Some(ref_json) = reference(CASE, "opt_de_nan_penalty.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let nan_domain_min_f: f64 =
        serde_json::from_value(ref_json["nan_domain_min_f"].clone()).unwrap();
    let lin_min_f: f64 = serde_json::from_value(ref_json["linear_box_min_f"].clone()).unwrap();

    // 1) Inequality constraint g(x, y) = -sqrt(x) <= 0 returns NaN for x < 0.
    // Unconstrained min is (-2, 0) with f = 0; real-domain min is (0, 0) with f = 4.
    let obj1 = |x: &Array1<f64>| (x[0] + 2.0).powi(2) + x[1].powi(2);
    let cfg1 = DEConfigBuilder::new()
        .seed(42)
        .maxiter(200)
        .popsize(20)
        .strategy(Strategy::Best1Bin)
        .add_penalty_ineq(|x| -x[0].sqrt(), 100.0)
        .build()
        .unwrap();
    let rep1 = differential_evolution(&obj1, &[(-3.0, 3.0), (-2.0, 2.0)], cfg1).unwrap();
    assert!(
        rep1.x[0] >= -1e-6,
        "solution entered invalid NaN domain x < 0: x={:?}, fun={}",
        rep1.x,
        rep1.fun
    );
    let err1 = (rep1.fun - nan_domain_min_f).abs();
    assert_close_abs(rep1.fun, nan_domain_min_f, TOL, "nan_domain_min_f");

    // 2) Linear penalty constraint: 1 <= x + y <= 4 with f(x, y) = (x + 2)^2 + (y - 1)^2.
    let obj2 = |x: &Array1<f64>| (x[0] + 2.0).powi(2) + (x[1] - 1.0).powi(2);
    let lp = LinearPenalty {
        a: Array2::from_shape_vec((1, 2), vec![1.0, 1.0]).unwrap(),
        lb: array![1.0],
        ub: array![4.0],
        weight: 1e5,
    };
    let cfg2 = DEConfigBuilder::new()
        .seed(42)
        .maxiter(300)
        .popsize(25)
        .tol(1e-6)
        .linear_penalty(lp)
        .build()
        .unwrap();
    let rep2 = differential_evolution(&obj2, &[(-3.0, 3.0), (-3.0, 3.0)], cfg2).unwrap();
    let err2 = (rep2.fun - lin_min_f).abs();
    assert_close_abs(rep2.fun, lin_min_f, TOL, "linear_box_min_f");

    // 3) Non-finite x0 (NaN / Inf) and non-finite bounds must be rejected before
    //    evaluating the objective, and non-finite bounds must not emit `lower > upper`.
    let requires_finite: bool =
        serde_json::from_value(ref_json["requires_finite_inputs"].clone()).unwrap();
    assert!(requires_finite);
    for bad_x0 in [array![f64::NAN, 0.0], array![f64::INFINITY, 0.0]] {
        let calls = AtomicUsize::new(0);
        let guarded_obj = |x: &Array1<f64>| {
            calls.fetch_add(1, Ordering::Relaxed);
            assert!(
                x.iter().all(|v| v.is_finite()),
                "non-finite x passed to obj: {x:?}"
            );
            x[0] * x[0] + x[1] * x[1]
        };
        let cfg_bad_x0 = DEConfigBuilder::new()
            .seed(1)
            .maxiter(0)
            .popsize(4)
            .x0(bad_x0.clone())
            .build()
            .unwrap();
        let res = differential_evolution(&guarded_obj, &[(-1.0, 1.0), (-1.0, 1.0)], cfg_bad_x0);
        assert!(
            matches!(res, Err(DEError::InvalidConfig { .. })),
            "non-finite x0 {bad_x0:?} must fail with InvalidConfig, got {res:?}"
        );
        assert_eq!(calls.load(Ordering::Relaxed), 0);
    }

    let cfg_neg_inf = DEConfigBuilder::new().seed(1).maxiter(1).build().unwrap();
    let err_bounds = differential_evolution(&obj1, &[(f64::NEG_INFINITY, 1.0)], cfg_neg_inf)
        .expect_err("non-finite bounds must fail");
    let msg = err_bounds.to_string();
    assert!(
        !msg.contains("lower (-inf) > upper"),
        "misleading bounds diagnostic: {msg}"
    );

    let max_err = err1.max(err2);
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
