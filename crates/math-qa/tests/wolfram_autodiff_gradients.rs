//! Wolfram cross-check: analytical reverse-mode gradients in `math-autodiff`.
//!
//! Oracle: `wolfram/autodiff_gradients.wls` (symbolic Mathematica `D[...]`
//! derivatives for TDF-II biquad filtering and damped frequency-domain `Delay`).

use math_audio_autodiff::delay::Delay;
use math_audio_autodiff::module::DiffModule;
use math_audio_autodiff::tensor::DiffTensor;
use math_audio_autodiff::time_iir::{BiquadCoeffs, biquad_backward_tdf2, biquad_forward_tdf2};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};
use ndarray::{ArrayD, IxDyn};
use num_complex::Complex64;

const CASE: &str = "autodiff_gradients";
const CASE_ID: &str = "math-qa.autodiff-gradients.v1";
const TOL_ABS: f64 = 1e-11;

#[test]
fn wolfram_autodiff_gradients() {
    let Some(ref_json) = reference(CASE, "autodiff_gradients.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let mut max_err: f64 = 0.0;

    // 1. Time-domain TDF-II biquad forward + reverse-mode adjoint
    let tdf2 = &ref_json["tdf2"];
    let x: Vec<f64> = serde_json::from_value(tdf2["x"].clone()).unwrap();
    let grad_y: Vec<f64> = serde_json::from_value(tdf2["grad_y"].clone()).unwrap();
    let grad_final: [f64; 2] = serde_json::from_value(tdf2["grad_final_state"].clone()).unwrap();
    let b: [f64; 3] = serde_json::from_value(tdf2["b"].clone()).unwrap();
    let a: [f64; 2] = serde_json::from_value(tdf2["a"].clone()).unwrap();
    let init_state: [f64; 2] = serde_json::from_value(tdf2["init_state"].clone()).unwrap();

    let exp_y: Vec<f64> = serde_json::from_value(tdf2["y"].clone()).unwrap();
    let exp_final: [f64; 2] = serde_json::from_value(tdf2["final_state"].clone()).unwrap();
    let exp_gx: Vec<f64> = serde_json::from_value(tdf2["grad_x"].clone()).unwrap();
    let exp_gb: [f64; 3] = serde_json::from_value(tdf2["grad_b"].clone()).unwrap();
    let exp_ga: [f64; 2] = serde_json::from_value(tdf2["grad_a"].clone()).unwrap();
    let exp_gi: [f64; 2] = serde_json::from_value(tdf2["grad_init_state"].clone()).unwrap();

    let coeffs = BiquadCoeffs { b, a };
    let (y, final_state) = biquad_forward_tdf2(&x, coeffs, init_state);
    let grads = biquad_backward_tdf2(&x, &y, &grad_y, coeffs, grad_final);

    for (i, (&act, &exp)) in y.iter().zip(exp_y.iter()).enumerate() {
        assert_close_abs(act, exp, TOL_ABS, &format!("tdf2 y[{i}]"));
        max_err = max_err.max((act - exp).abs());
    }
    for (i, (&act, &exp)) in final_state.iter().zip(exp_final.iter()).enumerate() {
        assert_close_abs(act, exp, TOL_ABS, &format!("tdf2 final_state[{i}]"));
        max_err = max_err.max((act - exp).abs());
    }
    for (i, (&act, &exp)) in grads.grad_x.iter().zip(exp_gx.iter()).enumerate() {
        assert_close_abs(act, exp, TOL_ABS, &format!("tdf2 grad_x[{i}]"));
        max_err = max_err.max((act - exp).abs());
    }
    for (i, (&act, &exp)) in grads.grad_b.iter().zip(exp_gb.iter()).enumerate() {
        assert_close_abs(act, exp, TOL_ABS, &format!("tdf2 grad_b[{i}]"));
        max_err = max_err.max((act - exp).abs());
    }
    for (i, (&act, &exp)) in grads.grad_a.iter().zip(exp_ga.iter()).enumerate() {
        assert_close_abs(act, exp, TOL_ABS, &format!("tdf2 grad_a[{i}]"));
        max_err = max_err.max((act - exp).abs());
    }
    for (i, (&act, &exp)) in grads.grad_init_state.iter().zip(exp_gi.iter()).enumerate() {
        assert_close_abs(act, exp, TOL_ABS, &format!("tdf2 grad_init_state[{i}]"));
        max_err = max_err.max((act - exp).abs());
    }

    // 2. Damped frequency-domain Delay forward + symbolic dL/d(raw)
    let del = &ref_json["delay"];
    let nfft = del["nfft"].as_u64().unwrap() as usize;
    let n_bins = nfft / 2 + 1;
    let tau_min = del["tau_min"].as_f64().unwrap();
    let alias_decay_db = del["alias_decay_db"].as_f64().unwrap();
    let raw = del["raw"].as_f64().unwrap();
    let x_re: Vec<f64> = serde_json::from_value(del["x_re"].clone()).unwrap();
    let x_im: Vec<f64> = serde_json::from_value(del["x_im"].clone()).unwrap();
    let g_re: Vec<f64> = serde_json::from_value(del["g_re"].clone()).unwrap();
    let g_im: Vec<f64> = serde_json::from_value(del["g_im"].clone()).unwrap();
    let exp_ybins: Vec<[f64; 2]> = serde_json::from_value(del["y_bins"].clone()).unwrap();
    let exp_grad_raw = del["grad_raw"].as_f64().unwrap();

    let mut delay = Delay::<f64>::new(nfft, 1, 1, tau_min)
        .unwrap()
        .with_alias_decay_db(alias_decay_db);
    delay.param[[0, 0]] = raw;

    let x_data = ArrayD::from_shape_fn(IxDyn(&[1, n_bins, 1]), |idx| {
        Complex64::new(x_re[idx[1]], x_im[idx[1]])
    });
    let g_data = ArrayD::from_shape_fn(IxDyn(&[1, n_bins, 1]), |idx| {
        Complex64::new(g_re[idx[1]], g_im[idx[1]])
    });
    let x_tensor = DiffTensor::from_array(x_data);
    let g_tensor = DiffTensor::from_array(g_data);

    let y_tensor = delay.forward(&x_tensor).unwrap();
    for k in 0..n_bins {
        let act = y_tensor.data[[0, k, 0]];
        let [er, ei] = exp_ybins[k];
        assert_close_abs(act.re, er, TOL_ABS, &format!("delay y[{k}].re"));
        assert_close_abs(act.im, ei, TOL_ABS, &format!("delay y[{k}].im"));
        max_err = max_err.max((act.re - er).abs()).max((act.im - ei).abs());
    }

    let _grad_in = delay.backward(&x_tensor, &y_tensor, &g_tensor).unwrap();
    let act_grad_raw = delay.param_grad[[0, 0]];
    assert_close_abs(act_grad_raw, exp_grad_raw, TOL_ABS, "delay grad_raw");
    max_err = max_err.max((act_grad_raw - exp_grad_raw).abs());

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "gradient".to_string(),
        error: max_err,
        tolerance: TOL_ABS,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
