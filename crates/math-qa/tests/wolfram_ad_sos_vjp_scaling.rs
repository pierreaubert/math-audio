//! Wolfram cross-check: SOS VJP & Jacobian scaling stability in `f32`.
//!
//! Oracle: `wolfram/ad_sos_vjp_scaling.wls`.
//! Proves fixes for:
//! 1. K=10 cascade with unnormalized 1e5 coefficients (num/den product overflow).
//! 2. K=2 cascade with subnormal 1e-39 numerator in section 0 (0 * inf = NaN).
//! 3. K=1 Jacobian dH/da_0 with 1e20 denominator coefficients (a^2 overflow).

#![allow(
    deprecated,
    reason = "Gate 4 verification of legacy sos_frequency_response_jacobian"
)]

use math_audio_autodiff::iir::response::sos_frequency_response_jacobian;
use math_audio_autodiff::iir::sos_filter::SosFilter;
use math_audio_autodiff::module::DiffModule;
use math_audio_autodiff::tensor::DiffTensor;
use math_qa::{QaResult, complex_rel_error, emit_result, provenance, reference, rel_error};
use ndarray::{Array3, Array4};
use num_complex::{Complex, Complex64};

const CASE: &str = "ad_sos_vjp_scaling";
const CASE_ID: &str = "math-qa.ad-sos-vjp-scaling.v1";
const TOL: f64 = 1e-4;

#[test]
fn wolfram_ad_sos_vjp_scaling() {
    let Some(ref_json) = reference(CASE, "ad_sos_vjp_scaling.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let mut max_err: f64 = 0.0;

    // 1. K=10 cascade with 1e5 unnormalized coefficients in f32
    let k10 = &ref_json["k10_scaled"];
    let nfft1 = k10["nfft"].as_u64().unwrap() as usize;
    let scale1 = k10["scale"].as_f64().unwrap() as f32;
    let b_base: [f64; 3] = serde_json::from_value(k10["b_base"].clone()).unwrap();
    let a_base: [f64; 3] = serde_json::from_value(k10["a_base"].clone()).unwrap();
    let x_re_im: Vec<[f64; 2]> = serde_json::from_value(k10["x_re_im"].clone()).unwrap();
    let g_re_im: Vec<[f64; 2]> = serde_json::from_value(k10["g_re_im"].clone()).unwrap();
    let exp_gb0: [f64; 3] = serde_json::from_value(k10["grad_b0"].clone()).unwrap();
    let exp_ga0: [f64; 3] = serde_json::from_value(k10["grad_a0"].clone()).unwrap();

    let n_bins1 = nfft1 / 2 + 1;
    let mut sos1 = SosFilter::<f32>::new(nfft1, 10, 1, 1, 0.0).unwrap();
    for s in 0..10 {
        for t in 0..3 {
            sos1.param[[s, t, 0, 0]] = scale1 * (b_base[t] as f32);
            sos1.param[[s, 3 + t, 0, 0]] = scale1 * (a_base[t] as f32);
        }
    }
    let x1 = DiffTensor::from_array(
        Array3::from_shape_fn((1, n_bins1, 1), |(_, b, _)| {
            Complex::new(x_re_im[b][0] as f32, x_re_im[b][1] as f32)
        })
        .into_dyn(),
    );
    let g1 = DiffTensor::from_array(
        Array3::from_shape_fn((1, n_bins1, 1), |(_, b, _)| {
            Complex::new(g_re_im[b][0] as f32, g_re_im[b][1] as f32)
        })
        .into_dyn(),
    );
    let y1 = sos1.forward(&x1).unwrap();
    sos1.backward(&x1, &y1, &g1).unwrap();
    for t in 0..3 {
        let act_b = f64::from(sos1.param_grad[[0, t, 0, 0]]);
        assert!(
            act_b.is_finite(),
            "k10_scaled grad_b0[{t}] is non-finite: {act_b}"
        );
        let err_b = rel_error(act_b, exp_gb0[t]);
        assert!(
            err_b <= TOL,
            "k10_scaled grad_b0[{t}] act={act_b} exp={} rel_err={err_b}",
            exp_gb0[t]
        );
        max_err = max_err.max(err_b);

        let act_a = f64::from(sos1.param_grad[[0, 3 + t, 0, 0]]);
        assert!(
            act_a.is_finite(),
            "k10_scaled grad_a0[{t}] is non-finite: {act_a}"
        );
        let err_a = rel_error(act_a, exp_ga0[t]);
        assert!(
            err_a <= TOL,
            "k10_scaled grad_a0[{t}] act={act_a} exp={} rel_err={err_a}",
            exp_ga0[t]
        );
        max_err = max_err.max(err_a);
    }

    // 2. K=2 cascade with subnormal 1e-39 numerator in section 0
    let sub = &ref_json["subnormal_b"];
    let nfft2 = sub["nfft"].as_u64().unwrap() as usize;
    let b0_tap0 = sub["b0_tap0"].as_f64().unwrap() as f32;
    let b1: [f64; 3] = serde_json::from_value(sub["b1"].clone()).unwrap();
    let a1: [f64; 3] = serde_json::from_value(sub["a1"].clone()).unwrap();
    let exp_sub_gb = sub["grad_b0_tap0"].as_f64().unwrap();

    let n_bins2 = nfft2 / 2 + 1;
    let mut sos2 = SosFilter::<f32>::new(nfft2, 2, 1, 1, 0.0).unwrap();
    sos2.param[[0, 0, 0, 0]] = b0_tap0;
    sos2.param[[0, 3, 0, 0]] = 1.0;
    for t in 0..3 {
        sos2.param[[1, t, 0, 0]] = b1[t] as f32;
        sos2.param[[1, 3 + t, 0, 0]] = a1[t] as f32;
    }
    let x2 = DiffTensor::from_array(
        Array3::from_elem((1, n_bins2, 1), Complex::new(1.0_f32, 0.0_f32)).into_dyn(),
    );
    let g2 = x2.clone();
    let y2 = sos2.forward(&x2).unwrap();
    sos2.backward(&x2, &y2, &g2).unwrap();
    let act_sub_gb = f64::from(sos2.param_grad[[0, 0, 0, 0]]);
    assert!(
        act_sub_gb.is_finite(),
        "subnormal_b grad_b0_tap0 is non-finite: {act_sub_gb}"
    );
    let err_sub = rel_error(act_sub_gb, exp_sub_gb);
    assert!(
        err_sub <= TOL,
        "subnormal_b grad_b0_tap0 act={act_sub_gb} exp={exp_sub_gb} rel_err={err_sub}"
    );
    max_err = max_err.max(err_sub);

    // 3. K=1 Jacobian dH/da_0 with 1e20 denominator scaling in f32
    let jac = &ref_json["large_a_jacobian"];
    let nfft3 = jac["nfft"].as_u64().unwrap() as usize;
    let scale3 = jac["scale"].as_f64().unwrap() as f32;
    let a3_base: [f64; 3] = serde_json::from_value(jac["a_base"].clone()).unwrap();
    let exp_dh_da0: Vec<[f64; 2]> = serde_json::from_value(jac["dh_da0_re_im"].clone()).unwrap();

    let mut b3_arr = Array4::<Complex<f32>>::zeros((1, 3, 1, 1));
    let mut a3_arr = Array4::<Complex<f32>>::zeros((1, 3, 1, 1));
    b3_arr[[0, 0, 0, 0]] = Complex::new(scale3, 0.0);
    for t in 0..3 {
        a3_arr[[0, t, 0, 0]] = Complex::new(scale3 * (a3_base[t] as f32), 0.0);
    }
    let (_dh_db, dh_da) = sos_frequency_response_jacobian(&b3_arr, &a3_arr, nfft3, None).unwrap();
    for (bin, pair) in exp_dh_da0.iter().enumerate() {
        let act = dh_da[[bin, 0, 0, 0, 0]];
        let act64 = Complex64::new(f64::from(act.re), f64::from(act.im));
        let want = Complex64::new(pair[0], pair[1]);
        let err = complex_rel_error(act64, want);
        assert!(
            err <= TOL,
            "large_a_jacobian bin={bin} act={act64:?} exp={want:?} rel_err={err}"
        );
        max_err = max_err.max(err);
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "complex_response_relative_error".to_string(),
        unit: "ratio".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
