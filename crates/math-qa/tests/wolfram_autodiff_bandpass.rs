//! Wolfram cross-check: autodiff RBJ bandpass centre frequency.
//!
//! Oracle: `wolfram/autodiff_bandpass.wls` (geometric centre
//! `sqrt(f1 f2)`, octave bandwidth). The module is fed a unit
//! spectrum, so its output bins are the transfer function itself.

use math_audio_autodiff::iir::biquad::Biquad;
use math_audio_autodiff::module::DiffModule;
use math_audio_autodiff::tensor::DiffTensor;
use math_audio_iir_fir::BiquadFilterType;
use math_qa::{QaResult, complex_rel_error, emit_result, provenance, reference};
use ndarray::{ArrayD, IxDyn};
use num_complex::Complex64;

const CASE: &str = "autodiff_bandpass";
const CASE_ID: &str = "math-qa.autodiff-bandpass.v1";
const TOL: f64 = 1e-9;

fn fc_raw_from_hz(fc: f64, fs: f64) -> f64 {
    let fc_norm = fc / (fs / 2.0);
    (fc_norm / (1.0 - fc_norm)).ln()
}

#[test]
fn wolfram_autodiff_bandpass() {
    let Some(ref_json) = reference(CASE, "autodiff_bandpass.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let nfft: usize = serde_json::from_value(ref_json["nfft"].clone()).unwrap();
    let bins: Vec<usize> = serde_json::from_value(ref_json["bins"].clone()).unwrap();
    let expected: Vec<[f64; 2]> =
        serde_json::from_value(ref_json["response_re_im"].clone()).unwrap();

    let fs = 48_000.0f64;
    let n_bins = nfft / 2 + 1;
    let mut biquad = Biquad::new(nfft, fs, 1, BiquadFilterType::Bandpass, 1, 1, 0.0).unwrap();
    biquad.param[[0, 0, 0, 0]] = fc_raw_from_hz(300.0, fs);
    biquad.param[[0, 1, 0, 0]] = fc_raw_from_hz(3000.0, fs);
    biquad.param[[0, 2, 0, 0]] = 1.0;

    let input = DiffTensor::from_array(ArrayD::from_elem(
        IxDyn(&[1, n_bins, 1]),
        Complex64::new(1.0, 0.0),
    ));
    let output = biquad.forward(&input).unwrap();

    let mut max_err = 0.0f64;
    for (bin, pair) in bins.iter().zip(expected.iter()) {
        let rust = output.data[[0, *bin, 0]];
        let want = Complex64::new(pair[0], pair[1]);
        let err = complex_rel_error(rust, want);
        assert!(
            err <= TOL,
            "bin {bin}: rust={rust:?} expected={want:?} rel_err={err:.3e}"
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
