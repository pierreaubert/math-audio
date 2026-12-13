//! Wolfram cross-check: IFT diode clipper convergence and singular-Jacobian
//! guards in `math_audio_autodiff::implicit`.
//!
//! Oracle: `wolfram/ad_implicit_diode_edge.wls`.

use math_audio_autodiff::implicit::{
    DiffDiodeClipperParams, diode_clipper_backward, diode_clipper_forward, implicit_root_1d_vjp,
    implicit_root_nd_vjp,
};
use math_qa::{QaResult, emit_result, provenance, reference, rel_error};

const CASE: &str = "ad_implicit_diode_edge";
const CASE_ID: &str = "math-qa.ad-implicit-diode-edge.v1";
const TOL: f64 = 1e-9;

#[test]
fn wolfram_ad_implicit_diode_edge() {
    let Some(ref_json) = reference(CASE, "ad_implicit_diode_edge.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let violent_u: Vec<f64> = serde_json::from_value(ref_json["violent_u"].clone()).unwrap();
    let violent_grad_v: Vec<f64> =
        serde_json::from_value(ref_json["violent_grad_v"].clone()).unwrap();
    let exp_v_out: Vec<f64> = serde_json::from_value(ref_json["violent_v_out"].clone()).unwrap();
    let exp_grad_u: Vec<f64> = serde_json::from_value(ref_json["violent_grad_u"].clone()).unwrap();
    let exp_grad_s0: f64 = serde_json::from_value(ref_json["violent_grad_s0"].clone()).unwrap();
    let exp_grad_r: f64 = serde_json::from_value(ref_json["violent_grad_r"].clone()).unwrap();
    let exp_grad_c: f64 = serde_json::from_value(ref_json["violent_grad_c"].clone()).unwrap();
    let exp_grad_is: f64 = serde_json::from_value(ref_json["violent_grad_is"].clone()).unwrap();
    let exp_grad_vt: f64 = serde_json::from_value(ref_json["violent_grad_vt"].clone()).unwrap();

    let linear_u: Vec<f64> = serde_json::from_value(ref_json["linear_u"].clone()).unwrap();
    let exp_linear_v: Vec<f64> = serde_json::from_value(ref_json["linear_v_out"].clone()).unwrap();

    let violent_params = DiffDiodeClipperParams {
        r_ohm: 10.0,
        c_farad: 10e-9,
        i_sat: 2.52e-9,
        eta_vt: 0.04529,
        sample_rate: 48_000.0,
    };
    let (v_out, s_hist) = diode_clipper_forward(&violent_u, 0.0, violent_params);
    let grads =
        diode_clipper_backward(&violent_u, &v_out, &s_hist, &violent_grad_v, violent_params);

    let mut max_err = 0.0_f64;
    for (i, (&act, &exp)) in v_out.iter().zip(exp_v_out.iter()).enumerate() {
        let err = rel_error(act, exp);
        assert!(
            err <= TOL,
            "violent v_out[{i}]={act} exp={exp} rel={err:.3e}"
        );
        max_err = max_err.max(err);
    }
    for (i, (&act, &exp)) in grads.grad_u.iter().zip(exp_grad_u.iter()).enumerate() {
        let err = rel_error(act, exp);
        assert!(
            err <= TOL,
            "violent grad_u[{i}]={act} exp={exp} rel={err:.3e}"
        );
        max_err = max_err.max(err);
    }
    for (name, act, exp) in [
        ("grad_s0", grads.grad_s0, exp_grad_s0),
        ("grad_r_ohm", grads.grad_r_ohm, exp_grad_r),
        ("grad_c_farad", grads.grad_c_farad, exp_grad_c),
        ("grad_i_sat", grads.grad_i_sat, exp_grad_is),
        ("grad_eta_vt", grads.grad_eta_vt, exp_grad_vt),
    ] {
        let err = rel_error(act, exp);
        assert!(err <= TOL, "{name}={act} exp={exp} rel={err:.3e}");
        max_err = max_err.max(err);
    }

    // Linear limit Is = 0, C = 0, R = 100, large step u = {50, -80}.
    let linear_params = DiffDiodeClipperParams {
        r_ohm: 100.0,
        c_farad: 0.0,
        i_sat: 0.0,
        eta_vt: 0.045,
        sample_rate: 48_000.0,
    };
    let (lin_v, _) = diode_clipper_forward(&linear_u, 0.0, linear_params);
    for (i, (&act, &exp)) in lin_v.iter().zip(exp_linear_v.iter()).enumerate() {
        let err = rel_error(act, exp);
        assert!(
            err <= TOL,
            "linear v_out[{i}]={act} exp={exp} rel={err:.3e}"
        );
        max_err = max_err.max(err);
    }

    // Singular Jacobian guards: must stay finite / return None without NaN corruption.
    let mut gt = [1.25_f64, -0.75];
    let lam = implicit_root_1d_vjp(0.0, &[1.0, 2.0], 0.0, &mut gt);
    assert!(lam.is_finite() && gt.iter().all(|x| x.is_finite()));
    let nan_jac = [[f64::NAN, 0.0], [0.0, 1.0]];
    assert!(implicit_root_nd_vjp(&nan_jac, &[[1.0, 0.0]], &[1.0, 1.0], &mut [0.0]).is_none());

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
