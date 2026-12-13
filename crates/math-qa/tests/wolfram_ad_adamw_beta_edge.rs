//! Wolfram cross-check: `AdamW` boundary hyperparameters (`beta1 = 1.0`,
//! `beta2 = 1.0`, `eps = 0.0` with zero gradient).
//!
//! Oracle: `wolfram/ad_adamw_beta_edge.wls`.

use math_audio_autodiff::optim::AdamW;
use math_qa::{QaResult, emit_result, provenance, reference, rel_error};
use ndarray::{ArrayD, IxDyn};

const CASE: &str = "ad_adamw_beta_edge";
const CASE_ID: &str = "math-qa.ad-adamw-beta-edge.v1";
const TOL: f64 = 1e-12;

#[test]
fn wolfram_ad_adamw_beta_edge() {
    let Some(ref_json) = reference(CASE, "ad_adamw_beta_edge.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let p0 = ref_json["p0"].as_f64().unwrap();
    let g0 = ref_json["g0"].as_f64().unwrap();
    let lr = ref_json["lr"].as_f64().unwrap();
    let wd = ref_json["wd"].as_f64().unwrap();
    let eps = ref_json["eps"].as_f64().unwrap();

    let mut max_err = 0.0_f64;

    let cases = [
        ("beta1_one", 1.0_f64, 0.999_f64, eps, g0),
        ("beta2_one", 0.9_f64, 1.0_f64, eps, g0),
        ("both_one", 1.0_f64, 1.0_f64, eps, g0),
        ("eps_zero_grad_zero", 0.9_f64, 0.999_f64, 0.0_f64, 0.0_f64),
    ];

    for (key, beta1, beta2, eps_val, grad_val) in cases {
        let mut opt = AdamW::new(lr).with_weight_decay(wd);
        opt.beta1 = beta1;
        opt.beta2 = beta2;
        opt.eps = eps_val;

        let mut p = ArrayD::from_shape_vec(IxDyn(&[1]), vec![p0]).unwrap();
        let g = ArrayD::from_shape_vec(IxDyn(&[1]), vec![grad_val]).unwrap();
        opt.step(&mut [&mut p], &[&g]).unwrap();

        let exp = ref_json[key].as_f64().unwrap();
        let act = p[[0]];
        assert!(act.is_finite(), "{key}: produced non-finite value {act}");
        let err = rel_error(act, exp);
        assert!(
            err <= TOL,
            "{key}: actual={act} expected={exp} rel_err={err}"
        );
        max_err = max_err.max(err);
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
