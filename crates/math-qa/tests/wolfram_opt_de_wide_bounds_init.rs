//! Wolfram cross-check: DE population initialization on wide finite bounds [-1e308, 1e308].
//!
//! Oracle: `wolfram/opt_de_wide_bounds_init.wls`.

use math_audio_optimisation::{DEConfigBuilder, Init, differential_evolution};
use math_qa::{QaResult, assert_close, emit_result, provenance, reference, rel_error};
use ndarray::Array1;

const CASE: &str = "opt_de_wide_bounds_init";
const CASE_ID: &str = "math-qa.opt-de-wide-bounds-init.v1";
const TOL: f64 = 1e-12;

#[test]
fn wolfram_opt_de_wide_bounds_init() {
    let Some(ref_json) = reference(CASE, "opt_de_wide_bounds_init.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let lo: f64 = serde_json::from_value(ref_json["lo"].clone()).unwrap();
    let hi: f64 = serde_json::from_value(ref_json["hi"].clone()).unwrap();
    let interp_pts: Vec<f64> = serde_json::from_value(ref_json["interp_pts"].clone()).unwrap();
    let obj_vals: Vec<f64> = serde_json::from_value(ref_json["obj_vals"].clone()).unwrap();

    let obj = |x: &Array1<f64>| (x[0] / hi).powi(2);

    // Check Wolfram reference points against objective formula
    let mut max_err = 0.0_f64;
    for (&pt, &expected_f) in interp_pts.iter().zip(obj_vals.iter()) {
        let actual_f = obj(&Array1::from(vec![pt]));
        if expected_f == 0.0 {
            assert_eq!(actual_f, 0.0);
        } else {
            max_err = max_err.max(rel_error(actual_f, expected_f));
            assert_close(actual_f, expected_f, TOL, "wide-bounds objective");
        }
    }

    // Both LatinHypercube and Random init must remain finite and strictly within [lo, hi].
    for init in [Init::LatinHypercube, Init::Random] {
        let cfg = DEConfigBuilder::new()
            .seed(42)
            .maxiter(0)
            .popsize(12)
            .init(init)
            .build()
            .unwrap();
        let rep = differential_evolution(&obj, &[(lo, hi)], cfg).unwrap();
        for (idx, &val) in rep.population.iter().enumerate() {
            assert!(
                val.is_finite() && val >= lo && val <= hi,
                "{init:?} pop[{idx}] = {val} out of finite bounds [{lo}, {hi}]"
            );
        }
        assert!(
            rep.x[0].is_finite() && rep.x[0] >= lo && rep.x[0] <= hi,
            "{init:?} best x[0] = {} out of finite bounds [{lo}, {hi}]",
            rep.x[0]
        );
        let expected_best = obj(&rep.x);
        if expected_best == 0.0 {
            assert_eq!(rep.fun, 0.0);
        } else {
            max_err = max_err.max(rel_error(rep.fun, expected_best));
            assert_close(rep.fun, expected_best, TOL, "wide-bounds best_f");
        }
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_relative_error".to_string(),
        unit: "ratio".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
