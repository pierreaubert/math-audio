//! Wolfram cross-check: FFT/IFFT packed-endpoint trig-residual projection
//! (`Ifft` and `IfftAntiAlias` across `f32`/`f64`, large signal scales, and
//! anti-aliased `FftAntiAlias -> Delay -> IfftAntiAlias` pipelines) and
//! `FftAntiAlias`/`IfftAntiAlias` `f32` envelope accuracy at `N = 4096`.
//!
//! Oracle: `wolfram/ad_fft_ifft_endpoints.wls`.

use math_audio_autodiff::delay::Delay;
use math_audio_autodiff::fft::{Fft, FftAntiAlias, Ifft, IfftAntiAlias};
use math_audio_autodiff::module::DiffModule;
use math_audio_autodiff::tensor::DiffTensor;
use math_qa::{
    QaResult, allowance_digest, complex_rel_error, emit_result, provenance, reference, rel_error,
};
use ndarray::Array3;
use num_complex::{Complex, Complex64};

const CASE: &str = "ad_fft_ifft_endpoints";
const CASE_ID: &str = "math-qa.ad-fft-ifft-endpoints.v1";
const TOL: f64 = 1e-5;

#[test]
fn wolfram_ad_fft_ifft_endpoints() {
    let Some(ref_json) = reference(CASE, "ad_fft_ifft_endpoints.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let nfft1: usize = serde_json::from_value(ref_json["nfft1"].clone()).unwrap();
    let tau1: f64 = serde_json::from_value(ref_json["tau1"].clone()).unwrap();
    let scale1: f64 = serde_json::from_value(ref_json["scale1"].clone()).unwrap();
    let expected_imp_out1: Vec<f64> =
        serde_json::from_value(ref_json["expected_imp_out1"].clone()).unwrap();

    let nfft2: usize = serde_json::from_value(ref_json["nfft2"].clone()).unwrap();
    let decay_db2: f64 = serde_json::from_value(ref_json["decay_db2"].clone()).unwrap();
    let tau2: f64 = serde_json::from_value(ref_json["tau2"].clone()).unwrap();
    let x2: Vec<f64> = serde_json::from_value(ref_json["x2"].clone()).unwrap();
    let expected_aa_spec2: Vec<[f64; 2]> =
        serde_json::from_value(ref_json["expected_aa_spec2_re_im"].clone()).unwrap();
    let expected_aa_out2: Vec<f64> =
        serde_json::from_value(ref_json["expected_aa_out2"].clone()).unwrap();

    let nfft3: usize = serde_json::from_value(ref_json["nfft3"].clone()).unwrap();
    let decay_db3: f64 = serde_json::from_value(ref_json["decay_db3"].clone()).unwrap();
    let indices3: Vec<usize> = serde_json::from_value(ref_json["indices3"].clone()).unwrap();
    let env_fwd3: Vec<f64> = serde_json::from_value(ref_json["env_fwd3"].clone()).unwrap();
    let env_inv3: Vec<f64> = serde_json::from_value(ref_json["env_inv3"].clone()).unwrap();

    let mut max_err = 0.0_f64;

    // 1a. f64 Fft -> Delay -> Ifft at huge signal scale (1e6)
    {
        let fft = Fft::<f64>::new(nfft1);
        let ifft = Ifft::<f64>::new(nfft1);
        let delay = Delay::<f64>::new(nfft1, 1, 1, tau1).unwrap();
        let mut imp = Array3::<Complex64>::zeros((1, nfft1, 1));
        imp[[0, 1, 0]] = Complex64::new(scale1, 0.0);
        let spec = fft.forward(&DiffTensor::from_array(imp)).unwrap();
        let delayed = delay.forward(&spec).unwrap();
        let out = ifft
            .forward(&delayed)
            .expect("f64 huge-scale Ifft after Delay must succeed");
        for (t, &want) in expected_imp_out1.iter().enumerate() {
            let got = out.data[[0, t, 0]].re;
            let err = if want == 0.0 {
                (got - want).abs() / scale1
            } else {
                rel_error(got, want)
            };
            assert!(
                err <= TOL,
                "f64 huge-scale t={t}: got={got}, want={want}, err={err:.3e}"
            );
            max_err = max_err.max(err);
        }
    }

    // 1b. f32 Fft -> Delay -> Ifft
    {
        let fft32 = Fft::<f32>::new(nfft1);
        let ifft32 = Ifft::<f32>::new(nfft1);
        let delay32 = Delay::<f32>::new(nfft1, 1, 1, tau1 as f32).unwrap();
        let mut imp32 = Array3::<Complex<f32>>::zeros((1, nfft1, 1));
        imp32[[0, 1, 0]] = Complex::new(1.0, 0.0);
        let spec32 = fft32.forward(&DiffTensor::from_array(imp32)).unwrap();
        let delayed32 = delay32.forward(&spec32).unwrap();
        let out32 = ifft32
            .forward(&delayed32)
            .expect("f32 Ifft after Delay must succeed");
        for (t, &want_scaled) in expected_imp_out1.iter().enumerate() {
            let want = want_scaled / scale1;
            let got = f64::from(out32.data[[0, t, 0]].re);
            let err = if want == 0.0 {
                (got - want).abs()
            } else {
                rel_error(got, want)
            };
            assert!(
                err <= TOL,
                "f32 delay t={t}: got={got}, want={want}, err={err:.3e}"
            );
            max_err = max_err.max(err);
        }
    }

    // 2. Anti-aliased pipeline: FftAntiAlias -> Delay(with_alias_decay_db) -> IfftAntiAlias
    {
        let fft_aa = FftAntiAlias::<f64>::new(nfft2, decay_db2);
        let ifft_aa = IfftAntiAlias::<f64>::new(nfft2, decay_db2);
        let delay_aa = Delay::<f64>::new(nfft2, 1, 1, tau2)
            .unwrap()
            .with_alias_decay_db(decay_db2);
        let x_tensor = DiffTensor::from_array(Array3::from_shape_fn((1, nfft2, 1), |(_, t, _)| {
            Complex64::new(x2[t], 0.0)
        }));
        let spec = fft_aa.forward(&x_tensor).unwrap();
        for (k, pair) in expected_aa_spec2.iter().enumerate() {
            let err = complex_rel_error(spec.data[[0, k, 0]], Complex64::new(pair[0], pair[1]));
            assert!(err <= TOL, "FftAntiAlias bin={k}: err={err:.3e}");
            max_err = max_err.max(err);
        }
        let delayed = delay_aa.forward(&spec).unwrap();
        let out = ifft_aa
            .forward(&delayed)
            .expect("IfftAntiAlias after Delay must succeed");
        for (t, &want) in expected_aa_out2.iter().enumerate() {
            let got = out.data[[0, t, 0]].re;
            let err = rel_error(got, want);
            assert!(
                err <= TOL,
                "IfftAntiAlias out t={t}: got={got}, want={want}, err={err:.3e}"
            );
            max_err = max_err.max(err);
        }
    }

    // 3. FftAntiAlias / IfftAntiAlias f32 envelope accuracy at N=4096, decay=60 dB
    {
        let fft_aa32 = FftAntiAlias::<f32>::new(nfft3, decay_db3 as f32);
        let ifft_aa32 = IfftAntiAlias::<f32>::new(nfft3, decay_db3 as f32);
        for ((&idx, &want_fwd), &want_inv) in
            indices3.iter().zip(env_fwd3.iter()).zip(env_inv3.iter())
        {
            let err_fwd = rel_error(f64::from(fft_aa32.envelope[idx]), want_fwd);
            let err_inv = rel_error(f64::from(ifft_aa32.envelope[idx]), want_inv);
            assert!(
                err_fwd <= TOL,
                "f32 env_fwd[{idx}]: got={}, want={want_fwd}, err={err_fwd:.3e}",
                fft_aa32.envelope[idx]
            );
            assert!(
                err_inv <= TOL,
                "f32 env_inv[{idx}]: got={}, want={want_inv}, err={err_inv:.3e}",
                ifft_aa32.envelope[idx]
            );
            max_err = max_err.max(err_fwd).max(err_inv);
        }
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_relative_error".to_string(),
        unit: "ratio".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
