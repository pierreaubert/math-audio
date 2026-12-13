//! Wolfram cross-check: `math-autodiff::loss` extreme scales & 0-D tensor fixes.
//!
//! Oracle: `wolfram/ad_loss_edge_scales.wls`.

use math_audio_autodiff::loss::{
    magnitude_mse_loss_backward, multi_scale_spectral_loss, multi_scale_spectral_loss_backward,
    spectral_convergence_loss, spectral_convergence_loss_backward, weighted_mse_loss,
    weighted_mse_loss_backward,
};
use math_audio_autodiff::tensor::DiffTensor;
use math_qa::{QaResult, complex_rel_error, emit_result, provenance, reference, rel_error};
use ndarray::{Array, IxDyn};
use num_complex::{Complex, Complex64};

const CASE: &str = "ad_loss_edge_scales";
const CASE_ID: &str = "math-qa.ad-loss-edge-scales.v1";
const TOL: f64 = 1e-5;

fn tensor_f32(vals: &[Complex<f32>], shape: &[usize]) -> DiffTensor<f32> {
    DiffTensor::from_array(Array::from_shape_vec(IxDyn(shape), vals.to_vec()).unwrap())
}

fn c64(c: Complex<f32>) -> Complex64 {
    Complex64::new(f64::from(c.re), f64::from(c.im))
}

#[test]
fn wolfram_ad_loss_edge_scales() {
    let Some(ref_json) = reference(CASE, "ad_loss_edge_scales.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let mut max_err = 0.0_f64;

    // 1a. spectral_convergence tiny f32 scale (1e-25)
    {
        let p = tensor_f32(&[Complex::new(1e-25, 0.0), Complex::new(0.0, 3e-25)], &[2]);
        let t = tensor_f32(&[Complex::new(4e-25, 0.0), Complex::new(0.0, 0.0)], &[2]);
        let loss = spectral_convergence_loss(&p, &t, 1e-30_f32).unwrap();
        let grad = spectral_convergence_loss_backward(&p, &t, 1e-30_f32).unwrap();

        let exp_loss = ref_json["sc_tiny"]["loss"].as_f64().unwrap();
        let exp_grad: Vec<[f64; 2]> =
            serde_json::from_value(ref_json["sc_tiny"]["grad"].clone()).unwrap();

        let lerr = rel_error(f64::from(loss), exp_loss);
        assert!(
            lerr <= TOL,
            "sc_tiny loss: actual={loss} expected={exp_loss} rel_err={lerr}"
        );
        max_err = max_err.max(lerr);

        for (i, pair) in exp_grad.iter().enumerate() {
            let gerr = complex_rel_error(c64(grad.data[i]), Complex64::new(pair[0], pair[1]));
            assert!(
                gerr <= TOL,
                "sc_tiny grad[{i}]: actual={:?} expected={pair:?} rel_err={gerr}",
                grad.data[i]
            );
            max_err = max_err.max(gerr);
        }
    }

    // 1b. spectral_convergence huge f32 scale (1e20)
    {
        let p = tensor_f32(&[Complex::new(1e20, 0.0), Complex::new(0.0, 2e20)], &[2]);
        let t = tensor_f32(&[Complex::new(3e20, 0.0), Complex::new(4e20, 0.0)], &[2]);
        let loss = spectral_convergence_loss(&p, &t, 1e-8_f32).unwrap();
        let grad = spectral_convergence_loss_backward(&p, &t, 1e-8_f32).unwrap();

        let exp_loss = ref_json["sc_huge"]["loss"].as_f64().unwrap();
        let exp_grad: Vec<[f64; 2]> =
            serde_json::from_value(ref_json["sc_huge"]["grad"].clone()).unwrap();

        let lerr = rel_error(f64::from(loss), exp_loss);
        assert!(
            lerr <= TOL,
            "sc_huge loss: actual={loss} expected={exp_loss} rel_err={lerr}"
        );
        max_err = max_err.max(lerr);

        for (i, pair) in exp_grad.iter().enumerate() {
            let gerr = complex_rel_error(c64(grad.data[i]), Complex64::new(pair[0], pair[1]));
            assert!(
                gerr <= TOL,
                "sc_huge grad[{i}]: actual={:?} expected={pair:?} rel_err={gerr}",
                grad.data[i]
            );
            max_err = max_err.max(gerr);
        }
    }

    // 2. magnitude_mse_loss_backward asymmetric f32 (tiny pred 1e-35 vs large target 1e6)
    {
        let p = tensor_f32(&[Complex::new(1e-35, 0.0), Complex::new(0.0, 1e-35)], &[2]);
        let t = tensor_f32(&[Complex::new(1e6, 0.0), Complex::new(2e6, 0.0)], &[2]);
        let grad = magnitude_mse_loss_backward(&p, &t).unwrap();
        let exp_grad: Vec<[f64; 2]> =
            serde_json::from_value(ref_json["mag_mse_asym"]["grad"].clone()).unwrap();
        for (i, pair) in exp_grad.iter().enumerate() {
            let gerr = complex_rel_error(c64(grad.data[i]), Complex64::new(pair[0], pair[1]));
            assert!(
                gerr <= TOL,
                "mag_mse_asym grad[{i}]: actual={:?} expected={pair:?} rel_err={gerr}",
                grad.data[i]
            );
            max_err = max_err.max(gerr);
        }
    }

    // 3. multi_scale_spectral_loss & backward on 0-D (1-element) f64 tensor
    {
        let p = DiffTensor::from_array(
            Array::from_shape_vec(IxDyn(&[]), vec![Complex64::new(3.0, 4.0)]).unwrap(),
        );
        let t = DiffTensor::from_array(
            Array::from_shape_vec(IxDyn(&[]), vec![Complex64::new(1.0, 0.0)]).unwrap(),
        );
        let loss = multi_scale_spectral_loss(&p, &t, &[1, 2]).unwrap();
        let grad = multi_scale_spectral_loss_backward(&p, &t, &[1, 2]).unwrap();

        let exp_loss = ref_json["ms_0d"]["loss"].as_f64().unwrap();
        let exp_grad: [f64; 2] = serde_json::from_value(ref_json["ms_0d"]["grad"].clone()).unwrap();
        let lerr = rel_error(loss, exp_loss);
        assert!(
            lerr <= TOL,
            "ms_0d loss: actual={loss} expected={exp_loss} rel_err={lerr}"
        );
        max_err = max_err.max(lerr);

        let g0 = grad.data[IxDyn(&[])];
        let gerr = complex_rel_error(g0, Complex64::new(exp_grad[0], exp_grad[1]));
        assert!(
            gerr <= TOL,
            "ms_0d grad: actual={g0:?} expected={exp_grad:?} rel_err={gerr}"
        );
        max_err = max_err.max(gerr);
    }

    // 4. weighted_mse_loss & backward with extreme f32 weights (2e38 and 1e-40)
    {
        let p = tensor_f32(&[Complex::new(3.0, 0.0), Complex::new(1.0, 2.0)], &[2]);
        let t = tensor_f32(&[Complex::new(1.0, 0.0), Complex::new(1.0, 0.0)], &[2]);
        let exp_loss = ref_json["weighted_extreme"]["loss"].as_f64().unwrap();
        let exp_grad: Vec<[f64; 2]> =
            serde_json::from_value(ref_json["weighted_extreme"]["grad"].clone()).unwrap();

        for weights in [vec![2e38_f32, 2e38_f32], vec![1e-40_f32, 1e-40_f32]] {
            let loss = weighted_mse_loss(&p, &t, &weights).unwrap();
            let grad = weighted_mse_loss_backward(&p, &t, &weights).unwrap();
            let lerr = rel_error(f64::from(loss), exp_loss);
            assert!(
                lerr <= TOL,
                "weighted_extreme loss ({weights:?}): actual={loss} expected={exp_loss} rel_err={lerr}"
            );
            max_err = max_err.max(lerr);

            for (i, pair) in exp_grad.iter().enumerate() {
                let gerr = complex_rel_error(c64(grad.data[i]), Complex64::new(pair[0], pair[1]));
                assert!(
                    gerr <= TOL,
                    "weighted_extreme grad[{i}] ({weights:?}): actual={:?} expected={pair:?} rel_err={gerr}",
                    grad.data[i]
                );
                max_err = max_err.max(gerr);
            }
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
