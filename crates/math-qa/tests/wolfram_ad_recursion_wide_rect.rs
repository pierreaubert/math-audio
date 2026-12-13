//! Wolfram cross-check: closed-loop rectangular wide-channel Recursion
//! (`n_in = 1`, `n_out = 17 > MAX_STACK_CHANNELS`).
//!
//! Pre-fix, `Recursion::backward` panicked in the buffered fallback path at
//! `matmul_into(&self.a_h_buf, &self.dl_dh_closed_f_buf, &mut self.work_buf)`
//! because `work_buf` had shape `(n_out, n_out)` instead of `(n_out, n_in)`.
//!
//! Oracle: `wolfram/ad_recursion_wide_rect.wls`.

use math_audio_autodiff::delay::Delay;
use math_audio_autodiff::gain::Gain;
use math_audio_autodiff::module::DiffModule;
use math_audio_autodiff::recursion::Recursion;
use math_audio_autodiff::tensor::DiffTensor;
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};
use ndarray::{ArrayD, IxDyn};
use num_complex::Complex64;

const CASE: &str = "ad_recursion_wide_rect";
const CASE_ID: &str = "math-qa.ad-recursion-wide-rect.v1";
const TOL: f64 = 1e-10;

#[test]
fn wolfram_ad_recursion_wide_rect() {
    let Some(ref_json) = reference(CASE, "ad_recursion_wide_rect.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let nfft: usize = serde_json::from_value(ref_json["nfft"].clone()).unwrap();
    let n_in: usize = serde_json::from_value(ref_json["n_in"].clone()).unwrap();
    let n_out: usize = serde_json::from_value(ref_json["n_out"].clone()).unwrap();
    let n_bins = nfft / 2 + 1;

    let ff_raw: Vec<f64> = serde_json::from_value(ref_json["ff_raw"].clone()).unwrap();
    let fb_mat: Vec<Vec<f64>> = serde_json::from_value(ref_json["fb"].clone()).unwrap();
    let x_vals: Vec<[f64; 2]> = serde_json::from_value(ref_json["x"].clone()).unwrap();
    let t_vals: Vec<Vec<[f64; 2]>> = serde_json::from_value(ref_json["target"].clone()).unwrap();
    let exp_y: Vec<Vec<[f64; 2]>> = serde_json::from_value(ref_json["y_bins"].clone()).unwrap();
    let exp_grad_ff: Vec<f64> = serde_json::from_value(ref_json["grad_ff"].clone()).unwrap();
    let exp_grad_fb: Vec<Vec<f64>> = serde_json::from_value(ref_json["grad_fb"].clone()).unwrap();

    let mut ff = Delay::<f64>::new(nfft, n_out, n_in, 0.0).unwrap();
    for o in 0..n_out {
        ff.param[[o, 0]] = ff_raw[o];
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
        let [_, k, _] = [idx[0], idx[1], idx[2]];
        Complex64::new(x_vals[k][0], x_vals[k][1])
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
            let [er, ei] = exp_y[k][o];
            assert_close_abs(act.re, er, TOL, &format!("y[{k},{o}].re"));
            assert_close_abs(act.im, ei, TOL, &format!("y[{k},{o}].im"));
            max_err = max_err.max((act.re - er).abs()).max((act.im - ei).abs());
        }
    }

    let grads = rec.gradients();
    let act_grad_ff = grads[0];
    for o in 0..n_out {
        let act = act_grad_ff[[o, 0]];
        let exp = exp_grad_ff[o];
        assert_close_abs(act, exp, TOL, &format!("grad_ff[{o}]"));
        max_err = max_err.max((act - exp).abs());
    }
    let act_grad_fb = grads[1];
    for r in 0..n_out {
        for c in 0..n_out {
            let act = act_grad_fb[[r, c]];
            let exp = exp_grad_fb[r][c];
            assert_close_abs(act, exp, TOL, &format!("grad_fb[{r},{c}]"));
            max_err = max_err.max((act - exp).abs());
        }
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "amplitude_or_gradient".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
