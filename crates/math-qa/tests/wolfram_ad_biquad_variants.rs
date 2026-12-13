//! Wolfram cross-check: autodiff Biquad and ParallelBiquad across RBJ variants
//! (Peak, Lowshelf, Highshelf, Notch, AllPass) — both complex frequency
//! response H(z) and analytical VJP gradients via symbolic D[...] in Wolfram.

use math_audio_autodiff::iir::biquad::{Biquad, ParallelBiquad};
use math_audio_autodiff::module::DiffModule;
use math_audio_autodiff::tensor::DiffTensor;
use math_audio_iir_fir::BiquadFilterType;
use math_qa::{QaResult, complex_rel_error, emit_result, provenance, reference, rel_error};
use ndarray::{ArrayD, IxDyn};
use num_complex::Complex64;
use serde::Deserialize;

const CASE: &str = "ad_biquad_variants";
const CASE_ID: &str = "math-qa.ad-biquad-variants.v1";
const TOL: f64 = 1e-9;

#[derive(Deserialize)]
struct VariantCase {
    kind: String,
    fs: f64,
    nfft: usize,
    bins: Vec<usize>,
    fc_raw: f64,
    q_raw: f64,
    gain_db: f64,
    response_re_im: Vec<[f64; 2]>,
    grads: Vec<f64>,
}

fn parse_filter_type(kind: &str) -> BiquadFilterType {
    match kind {
        "Peak" => BiquadFilterType::Peak,
        "Lowshelf" => BiquadFilterType::Lowshelf,
        "Highshelf" => BiquadFilterType::Highshelf,
        "Notch" => BiquadFilterType::Notch,
        "AllPass" => BiquadFilterType::AllPass,
        other => panic!("unexpected filter kind {other}"),
    }
}

#[test]
fn wolfram_ad_biquad_variants() {
    let Some(ref_json) = reference(CASE, "ad_biquad_variants.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let cases: Vec<VariantCase> = serde_json::from_value(ref_json["cases"].clone()).unwrap();

    let target_val = Complex64::new(0.5, 0.3);
    let mut max_err = 0.0f64;

    for c in &cases {
        let filter_type = parse_filter_type(&c.kind);
        let n_bins = c.nfft / 2 + 1;
        let input = DiffTensor::from_array(ArrayD::from_elem(
            IxDyn(&[1, n_bins, 1]),
            Complex64::new(1.0, 0.0),
        ));

        // 1. Test Biquad
        let mut bq = Biquad::new(c.nfft, c.fs, 1, filter_type, 1, 1, 0.0)
            .unwrap_or_else(|e| panic!("Biquad::new({filter_type:?}) failed: {e}"));
        bq.param[[0, 0, 0, 0]] = c.fc_raw;
        bq.param[[0, 1, 0, 0]] = c.q_raw;
        if bq.param.shape()[1] == 3 {
            bq.param[[0, 2, 0, 0]] = c.gain_db;
        }

        let out = bq.forward(&input).unwrap();
        for (&bin, pair) in c.bins.iter().zip(c.response_re_im.iter()) {
            let rust = out.data[[0, bin, 0]];
            let want = Complex64::new(pair[0], pair[1]);
            let err = if want.norm() < 1e-12 {
                (rust - want).norm()
            } else {
                complex_rel_error(rust, want)
            };
            assert!(
                err <= TOL,
                "Biquad({filter_type:?}) bin {bin}: rust={rust:?} want={want:?} err={err:.3e}"
            );
            max_err = max_err.max(err);
        }

        let grad_output = DiffTensor::from_array(out.data.mapv(|y| 2.0 * (y - target_val)));
        bq.zero_grad();
        let _ = bq.backward(&input, &out, &grad_output).unwrap();
        for (p, &want_g) in c.grads.iter().enumerate() {
            let got_g = bq.param_grad[[0, p, 0, 0]];
            let err = if want_g.abs() < 1e-12 {
                (got_g - want_g).abs()
            } else {
                rel_error(got_g, want_g)
            };
            assert!(
                err <= TOL,
                "Biquad({filter_type:?}) grad[{p}]: rust={got_g:.12e} want={want_g:.12e} err={err:.3e}"
            );
            max_err = max_err.max(err);
        }

        // 2. Test ParallelBiquad
        let mut pbq = ParallelBiquad::new(c.nfft, c.fs, 1, filter_type, 1, 0.0)
            .unwrap_or_else(|e| panic!("ParallelBiquad::new({filter_type:?}) failed: {e}"));
        pbq.param[[0, 0, 0]] = c.fc_raw;
        pbq.param[[0, 1, 0]] = c.q_raw;
        if pbq.param.shape()[1] == 3 {
            pbq.param[[0, 2, 0]] = c.gain_db;
        }

        let pout = pbq.forward(&input).unwrap();
        for (&bin, pair) in c.bins.iter().zip(c.response_re_im.iter()) {
            let rust = pout.data[[0, bin, 0]];
            let want = Complex64::new(pair[0], pair[1]);
            let err = if want.norm() < 1e-12 {
                (rust - want).norm()
            } else {
                complex_rel_error(rust, want)
            };
            assert!(
                err <= TOL,
                "ParallelBiquad({filter_type:?}) bin {bin}: rust={rust:?} want={want:?} err={err:.3e}"
            );
            max_err = max_err.max(err);
        }

        let pgrad_output = DiffTensor::from_array(pout.data.mapv(|y| 2.0 * (y - target_val)));
        pbq.zero_grad();
        let _ = pbq.backward(&input, &pout, &pgrad_output).unwrap();
        for (p, &want_g) in c.grads.iter().enumerate() {
            let got_g = pbq.param_grad[[0, p, 0]];
            let err = if want_g.abs() < 1e-12 {
                (got_g - want_g).abs()
            } else {
                rel_error(got_g, want_g)
            };
            assert!(
                err <= TOL,
                "ParallelBiquad({filter_type:?}) grad[{p}]: rust={got_g:.12e} want={want_g:.12e} err={err:.3e}"
            );
            max_err = max_err.max(err);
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
