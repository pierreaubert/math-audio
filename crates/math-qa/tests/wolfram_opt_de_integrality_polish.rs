//! Wolfram cross-check: DE integrality consistency across init, polish, and fixed bounds.
//!
//! Oracle: `wolfram/opt_de_integrality_polish.wls`.

use math_audio_optimisation::{DEConfigBuilder, PolishConfig, differential_evolution};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};
use ndarray::Array1;

const CASE: &str = "opt_de_integrality_polish";
const CASE_ID: &str = "math-qa.opt-de-integrality-polish.v1";
const TOL: f64 = 1e-4;

#[test]
fn wolfram_opt_de_integrality_polish() {
    let Some(ref_json) = reference(CASE, "opt_de_integrality_polish.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let minlp_min_f: f64 = serde_json::from_value(ref_json["minlp_min_f"].clone()).unwrap();
    let minlp_min_x: Vec<f64> = serde_json::from_value(ref_json["minlp_min_x"].clone()).unwrap();
    let fixed_penalized_f: f64 =
        serde_json::from_value(ref_json["fixed_penalized_f"].clone()).unwrap();

    let obj = |x: &Array1<f64>| (x[0] - 2.4).powi(2) + (x[1] - 1.7).powi(2);

    // 1) Mixed-integer with polish enabled: polish must NOT violate integrality on x[0].
    let cfg_polish = DEConfigBuilder::new()
        .seed(42)
        .maxiter(120)
        .popsize(15)
        .integrality(vec![true, false])
        .polish(PolishConfig {
            enabled: true,
            maxeval: 100,
        })
        .build()
        .unwrap();
    let rep_polish = differential_evolution(&obj, &[(0.0, 4.0), (0.0, 4.0)], cfg_polish).unwrap();
    assert!(
        (rep_polish.x[0] - rep_polish.x[0].round()).abs() == 0.0,
        "x[0] violated integrality after polish: x={:?}",
        rep_polish.x
    );
    let err_minlp = (rep_polish.fun - minlp_min_f).abs();
    assert_close_abs(rep_polish.fun, minlp_min_f, TOL, "minlp_min_f");
    assert_close_abs(rep_polish.x[0], minlp_min_x[0], 1e-12, "minlp_min_x[0]");
    assert_close_abs(rep_polish.x[1], minlp_min_x[1], 1e-2, "minlp_min_x[1]");

    // 2) maxiter = 0 with integrality: initial best must be integral and self-consistent.
    let cfg_zero_iter = DEConfigBuilder::new()
        .seed(7)
        .maxiter(0)
        .popsize(10)
        .integrality(vec![true, true])
        .build()
        .unwrap();
    let rep_zero = differential_evolution(&obj, &[(0.0, 4.0), (0.0, 4.0)], cfg_zero_iter).unwrap();
    assert_eq!(rep_zero.x[0], rep_zero.x[0].round());
    assert_eq!(rep_zero.x[1], rep_zero.x[1].round());
    let err_self_consistency = (rep_zero.fun - obj(&rep_zero.x)).abs();
    assert_close_abs(
        rep_zero.fun,
        obj(&rep_zero.x),
        1e-12,
        "maxiter=0 integrality self-consistency",
    );

    // 3) All-fixed bounds with inequality penalty must include the penalty in report.fun
    //    and report the fixed point in report.population.
    let cfg_fixed = DEConfigBuilder::new()
        .seed(42)
        .maxiter(10)
        .add_penalty_ineq(|x| x[0] - 1.0, 10.0)
        .build()
        .unwrap();
    let rep_fixed = differential_evolution(&obj, &[(2.0, 2.0), (2.0, 2.0)], cfg_fixed).unwrap();
    assert_eq!(rep_fixed.population.row(0).to_vec(), vec![2.0, 2.0]);
    let err_fixed = (rep_fixed.fun - fixed_penalized_f).abs();
    assert_close_abs(rep_fixed.fun, fixed_penalized_f, TOL, "fixed_penalized_f");

    let max_err = err_minlp.max(err_self_consistency).max(err_fixed);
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
