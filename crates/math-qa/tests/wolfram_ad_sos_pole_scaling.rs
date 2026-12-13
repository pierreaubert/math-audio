//! Wolfram cross-check: `SosFilter` pole-stability check under 1e20 scaling in `f32`.
//!
//! Oracle: `wolfram/ad_sos_pole_scaling.wls`.
//! Proves fix for `validate_stable_denominators` discriminant overflow when
//! denominator coefficients are scaled by `1e20` in `f32`.

use math_audio_autodiff::iir::sos_filter::SosFilter;
use math_audio_autodiff::module::DiffModule;
use math_audio_autodiff::tensor::DiffTensor;
use math_qa::{QaResult, complex_rel_error, emit_result, provenance, reference, rel_error};
use ndarray::Array3;
use num_complex::{Complex, Complex64};

const CASE: &str = "ad_sos_pole_scaling";
const CASE_ID: &str = "math-qa.ad-sos-pole-scaling.v1";
const TOL: f64 = 1e-4;

#[test]
fn wolfram_ad_sos_pole_scaling() {
    let Some(ref_json) = reference(CASE, "ad_sos_pole_scaling.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let nfft = ref_json["nfft"].as_u64().unwrap() as usize;
    let scale = ref_json["scale"].as_f64().unwrap() as f32;
    let b_base: [f64; 3] = serde_json::from_value(ref_json["b_base"].clone()).unwrap();
    let a_base: [f64; 3] = serde_json::from_value(ref_json["a_base"].clone()).unwrap();
    let max_pole_mod = ref_json["max_pole_modulus"].as_f64().unwrap();
    assert!(
        max_pole_mod < 1.0,
        "reference filter must be strictly stable"
    );

    let x_re_im: Vec<[f64; 2]> = serde_json::from_value(ref_json["x_re_im"].clone()).unwrap();
    let y_re_im: Vec<[f64; 2]> = serde_json::from_value(ref_json["y_re_im"].clone()).unwrap();
    let exp_gb: [f64; 3] = serde_json::from_value(ref_json["grad_b"].clone()).unwrap();
    let exp_ga: [f64; 3] = serde_json::from_value(ref_json["grad_a"].clone()).unwrap();

    let n_bins = nfft / 2 + 1;
    let mut sos = SosFilter::<f32>::new(nfft, 1, 1, 1, 0.0).unwrap();
    for t in 0..3 {
        sos.param[[0, t, 0, 0]] = scale * (b_base[t] as f32);
        sos.param[[0, 3 + t, 0, 0]] = scale * (a_base[t] as f32);
    }

    let x = DiffTensor::from_array(
        Array3::from_shape_fn((1, n_bins, 1), |(_, b, _)| {
            Complex::new(x_re_im[b][0] as f32, x_re_im[b][1] as f32)
        })
        .into_dyn(),
    );
    let g = DiffTensor::from_array(
        Array3::from_elem((1, n_bins, 1), Complex::new(1.0_f32, 0.0_f32)).into_dyn(),
    );

    let y = sos
        .forward(&x)
        .expect("stable scaled SosFilter::forward must succeed");
    sos.backward(&x, &y, &g)
        .expect("stable scaled SosFilter::backward must succeed");

    let mut max_err: f64 = 0.0;
    for (bin, pair) in y_re_im.iter().enumerate() {
        let act = y.data[[0, bin, 0]];
        let act64 = Complex64::new(f64::from(act.re), f64::from(act.im));
        let want = Complex64::new(pair[0], pair[1]);
        let err = complex_rel_error(act64, want);
        assert!(
            err <= TOL,
            "y[{bin}] act={act64:?} exp={want:?} rel_err={err}"
        );
        max_err = max_err.max(err);
    }
    for t in 0..3 {
        let act_b = f64::from(sos.param_grad[[0, t, 0, 0]]);
        let err_b = rel_error(act_b, exp_gb[t]);
        assert!(
            err_b <= TOL,
            "grad_b[{t}] act={act_b} exp={} rel_err={err_b}",
            exp_gb[t]
        );
        max_err = max_err.max(err_b);

        let act_a = f64::from(sos.param_grad[[0, 3 + t, 0, 0]]);
        let err_a = rel_error(act_a, exp_ga[t]);
        assert!(
            err_a <= TOL,
            "grad_a[{t}] act={act_a} exp={} rel_err={err_a}",
            exp_ga[t]
        );
        max_err = max_err.max(err_a);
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
