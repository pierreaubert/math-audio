//! Wolfram cross-check: ISRES Runarsson & Yao (2000) stochastic ranking.
//!
//! Oracle: `wolfram/isres_stochastic_ranking.wls` solves a constrained problem
//! with two disjoint feasible regions separated by an infeasible barrier:
//! a large local feasible half-space (`f >= 18`) and a small global feasible
//! pocket (`f = 0`). Proper Runarsson & Yao stochastic ranking lets lower-f
//! infeasible offspring beat feasible parents with probability `pf`, allowing
//! the search to cross the infeasible barrier to the global optimum.

use math_audio_optimisation::isres::{IsresConfig, IsresConstraint, isres};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};
use ndarray::Array1;
use std::sync::Arc;

const CASE: &str = "isres_stochastic_ranking";
const CASE_ID: &str = "math-qa.isres-stochastic-ranking.v1";
const TOL: f64 = 0.25;

#[test]
fn wolfram_isres_stochastic_ranking() {
    let Some(ref_json) = reference(CASE, "isres_stochastic_ranking.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let global_min_f: f64 = serde_json::from_value(ref_json["global_min_f"].clone()).unwrap();
    let pocket_r: f64 = serde_json::from_value(ref_json["pocket_radius"].clone()).unwrap();

    let f = |x: &Array1<f64>| (x[0] + 3.0).powi(2) + (x[1] + 3.0).powi(2);
    let constraints = vec![IsresConstraint {
        fun: Arc::new(move |x: &Array1<f64>| {
            let basin = -(x[0] + x[1]);
            let pocket = (x[0] + 3.0).powi(2) + (x[1] + 3.0).powi(2) - pocket_r * pocket_r;
            basin.min(pocket)
        }),
    }];

    let cfg = IsresConfig {
        bounds: vec![(-4.0, 4.0); 2],
        mu: 20,
        lambda: 100,
        pf: 0.75,
        f_tol: 0.0,
        maxeval: 15_000,
        seed: Some(42),
        ..Default::default()
    };
    let report = isres(&f, &constraints, cfg).expect("isres");
    assert!(
        report.feasible,
        "expected feasible solution, got max_violation={}",
        report.max_violation
    );
    let err = (report.fun - global_min_f).abs();
    assert_close_abs(report.fun, global_min_f, TOL, "isres global_min_f");

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "objective".to_string(),
        error: err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
