//! Wolfram cross-check: 2x2 Recursion with high-Q near-unit feedback
//! (`I - H_fb ~ 1e-10 * I`, condition number ~ 1.0).
//!
//! Pre-fix, `invert_complex_matrix` rejected well-conditioned 2x2 matrices
//! whose `|det|^2 <= 1e-30` (`(1e-20)^2 = 1e-40 <= 1e-30`) even though 1x1
//! and 3x3 succeeded.
//!
//! Oracle: `wolfram/ad_recursion_2x2_scale.wls`.

use math_audio_autodiff::delay::Delay;
use math_audio_autodiff::gain::Gain;
use math_audio_autodiff::module::DiffModule;
use math_audio_autodiff::recursion::Recursion;
use math_audio_autodiff::tensor::DiffTensor;
use math_qa::{
    QaResult, assert_close, complex_rel_error, emit_result, provenance, reference, rel_error,
};
use ndarray::{ArrayD, IxDyn};
use num_complex::Complex64;

const CASE: &str = "ad_recursion_2x2_scale";
const CASE_ID: &str = "math-qa.ad-recursion-2x2-scale.v1";
const TOL: f64 = 1e-5;

#[test]
fn wolfram_ad_recursion_2x2_scale() {
    let Some(ref_json) = reference(CASE, "ad_recursion_2x2_scale.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let nfft: usize = serde_json::from_value(ref_json["nfft"].clone()).unwrap();
    let n_in: usize = serde_json::from_value(ref_json["n_in"].clone()).unwrap();
    let n_out: usize = serde_json::from_value(ref_json["n_out"].clone()).unwrap();
    let n_bins = nfft / 2 + 1;

    let ff_raw: Vec<Vec<f64>> = serde_json::from_value(ref_json["ff_raw"].clone()).unwrap();
    let fb_mat: Vec<Vec<f64>> = serde_json::from_value(ref_json["fb"].clone()).unwrap();
    let x_vals: Vec<Vec<[f64; 2]>> = serde_json::from_value(ref_json["x"].clone()).unwrap();
    let t_vals: Vec<Vec<[f64; 2]>> = serde_json::from_value(ref_json["target"].clone()).unwrap();
    let exp_y: Vec<Vec<[f64; 2]>> = serde_json::from_value(ref_json["y_bins"].clone()).unwrap();
    let exp_grad_ff: Vec<Vec<f64>> = serde_json::from_value(ref_json["grad_ff"].clone()).unwrap();
    let exp_grad_fb: Vec<Vec<f64>> = serde_json::from_value(ref_json["grad_fb"].clone()).unwrap();

    let mut ff = Delay::<f64>::new(nfft, n_out, n_in, 0.0).unwrap();
    for o in 0..n_out {
        for i in 0..n_in {
            ff.param[[o, i]] = ff_raw[o][i];
        }
    }
    let mut fb = Gain::<f64>::new(nfft, n_out, n_out).unwrap();
    for r in 0..n_out {
        for c in 0..n_out {
            fb.param[[r, c]] = fb_mat[r][c];
        }
    }

    let mut rec = Recursion::new(Box::new(ff), Box::new(fb)).unwrap();
    rec.zero_grad();

    let input = DiffTensor::from_array(ArrayD::from_shape_fn(IxDyn(&[1, n_bins, n_in]), |idx| {
        let [_, k, i] = [idx[0], idx[1], idx[2]];
        Complex64::new(x_vals[k][i][0], x_vals[k][i][1])
    }));
    let target = DiffTensor::from_array(ArrayD::from_shape_fn(IxDyn(&[1, n_bins, n_out]), |idx| {
        let [_, k, o] = [idx[0], idx[1], idx[2]];
        Complex64::new(t_vals[k][o][0], t_vals[k][o][1])
    }));

    let output = rec.forward(&input).unwrap();
    let grad_output =
        DiffTensor::from_array(ArrayD::from_shape_fn(IxDyn(&[1, n_bins, n_out]), |idx| {
            let [b, k, o] = [idx[0], idx[1], idx[2]];
            2.0 * (output.data[[b, k, o]] - target.data[[b, k, o]])
        }));
    let _grad_in = rec.backward(&input, &output, &grad_output).unwrap();

    let mut max_err = 0.0_f64;
    for k in 0..n_bins {
        for o in 0..n_out {
            let act = output.data[[0, k, o]];
            let want = Complex64::new(exp_y[k][o][0], exp_y[k][o][1]);
            let err = complex_rel_error(act, want);
            assert!(
                err <= TOL,
                "y[{k},{o}]: act={act:?} want={want:?} rel_err={err:.3e}"
            );
            max_err = max_err.max(err);
        }
    }

    let grads = rec.gradients();
    let act_grad_ff = grads[0];
    for o in 0..n_out {
        for i in 0..n_in {
            let act = act_grad_ff[[o, i]];
            let exp = exp_grad_ff[o][i];
            assert_close(act, exp, TOL, &format!("grad_ff[{o},{i}]"));
            max_err = max_err.max(rel_error(act, exp));
        }
    }
    let act_grad_fb = grads[1];
    for r in 0..n_out {
        for c in 0..n_out {
            let act = act_grad_fb[[r, c]];
            let exp = exp_grad_fb[r][c];
            assert_close(act, exp, TOL, &format!("grad_fb[{r},{c}]"));
            max_err = max_err.max(rel_error(act, exp));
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
