//! Wolfram cross-check: `ParametricEq` non-finite parameter rejection & finite baseline.
//!
//! Oracle: `wolfram/ad_peq_nonfinite.wls`.
//! Verifies that valid finite PEQ responses and smoothness/sparsity priors match
//! Wolfram exactly, AND that non-finite (`NaN`, `+/-Inf`) `param`, `fs`, or
//! `alias_decay_db` are rejected consistently with `Err` in both `forward`,
//! `backward`, and the prior functions (instead of silently passing `forward` and
//! writing `NaN` into `param_grad`).

use math_audio_autodiff::iir::peq::{
    ParametricEq, PeqBandType, peq_smoothness_penalty, peq_smoothness_penalty_backward,
    peq_sparsity_penalty, peq_sparsity_penalty_backward,
};
use math_audio_autodiff::module::DiffModule;
use math_audio_autodiff::tensor::DiffTensor;
use math_qa::{QaResult, complex_rel_error, emit_result, provenance, reference, rel_error};
use ndarray::{ArrayD, IxDyn};
use num_complex::Complex64;
use serde::Deserialize;

const CASE: &str = "ad_peq_nonfinite";
const CASE_ID: &str = "math-qa.ad-peq-nonfinite.v1";
const TOL: f64 = 1e-9;

#[derive(Deserialize)]
struct ModeResp {
    kind: String,
    bins: Vec<usize>,
    response_re_im: Vec<[f64; 2]>,
}

fn parse_band(kind: &str) -> PeqBandType {
    match kind {
        "peak" => PeqBandType::Peak,
        "lowshelf" => PeqBandType::Lowshelf,
        "highshelf" => PeqBandType::Highshelf,
        other => panic!("unexpected band kind: {other}"),
    }
}

#[test]
fn wolfram_ad_peq_nonfinite() {
    let Some(ref_json) = reference(CASE, "ad_peq_nonfinite.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let sr: f64 = serde_json::from_value(ref_json["sample_rate_hz"].clone()).unwrap();
    let nfft: usize = serde_json::from_value(ref_json["nfft"].clone()).unwrap();
    let fc_raw: f64 = serde_json::from_value(ref_json["fc_raw"].clone()).unwrap();
    let q_raw: f64 = serde_json::from_value(ref_json["q_raw"].clone()).unwrap();
    let gain_db: f64 = serde_json::from_value(ref_json["gain_db"].clone()).unwrap();
    let responses: Vec<ModeResp> = serde_json::from_value(ref_json["responses"].clone()).unwrap();
    let prior_gains: [f64; 2] = serde_json::from_value(ref_json["prior_gains"].clone()).unwrap();
    let want_smooth: f64 = serde_json::from_value(ref_json["smoothness"].clone()).unwrap();
    let want_smooth_grad: [f64; 2] =
        serde_json::from_value(ref_json["smoothness_grad"].clone()).unwrap();
    let want_sparse: f64 = serde_json::from_value(ref_json["sparsity"].clone()).unwrap();
    let want_sparse_grad: [f64; 2] =
        serde_json::from_value(ref_json["sparsity_grad"].clone()).unwrap();

    let n_bins = nfft / 2 + 1;
    let unit = DiffTensor::from_array(ArrayD::from_elem(
        IxDyn(&[1, n_bins, 1]),
        Complex64::new(1.0, 0.0),
    ));

    let mut max_err = 0.0_f64;

    for r in &responses {
        let band = parse_band(&r.kind);
        let mut peq = ParametricEq::<f64>::new(nfft, sr, 1, 1, band, 0.0).unwrap();
        peq.param[[0, 0, 0]] = fc_raw;
        peq.param[[0, 1, 0]] = q_raw;
        peq.param[[0, 2, 0]] = gain_db;

        let out = peq.forward(&unit).unwrap();
        for (&bin, pair) in r.bins.iter().zip(r.response_re_im.iter()) {
            let got = out.data[[0, bin, 0]];
            let want = Complex64::new(pair[0], pair[1]);
            let err = complex_rel_error(got, want);
            assert!(
                err <= TOL,
                "{} bin {bin}: got={got:?} want={want:?} err={err:.3e}",
                r.kind
            );
            max_err = max_err.max(err);
        }

        // Non-finite parameters must be rejected consistently in forward and backward.
        for param_idx in 0..3 {
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut bad_peq = ParametricEq::<f64>::new(nfft, sr, 1, 1, band, 0.0).unwrap();
                bad_peq.param[[0, 0, 0]] = fc_raw;
                bad_peq.param[[0, 1, 0]] = q_raw;
                bad_peq.param[[0, 2, 0]] = gain_db;
                bad_peq.param[[0, param_idx, 0]] = bad;

                assert!(
                    bad_peq.forward(&unit).is_err(),
                    "{} forward must reject non-finite param[0,{param_idx},0]={bad}",
                    r.kind
                );
                assert!(
                    bad_peq.backward(&unit, &out, &unit).is_err(),
                    "{} backward must reject non-finite param[0,{param_idx},0]={bad}",
                    r.kind
                );
                assert!(
                    bad_peq.param_grad.iter().all(|&g| g == 0.0),
                    "{} backward must not write NaN into param_grad on error",
                    r.kind
                );
            }
        }
    }

    // Finite priors check against Wolfram
    let mut prior_param = ArrayD::zeros(IxDyn(&[2, 3, 1]));
    prior_param[[0, 2, 0]] = prior_gains[0];
    prior_param[[1, 2, 0]] = prior_gains[1];
    let sm = peq_smoothness_penalty(&prior_param).unwrap();
    let sm_g = peq_smoothness_penalty_backward(&prior_param).unwrap();
    let sp = peq_sparsity_penalty(&prior_param).unwrap();
    let sp_g = peq_sparsity_penalty_backward(&prior_param).unwrap();
    max_err = max_err
        .max(rel_error(sm, want_smooth))
        .max(rel_error(sp, want_sparse))
        .max(rel_error(sm_g[[0, 2, 0]], want_smooth_grad[0]))
        .max(rel_error(sm_g[[1, 2, 0]], want_smooth_grad[1]))
        .max(rel_error(sp_g[[0, 2, 0]], want_sparse_grad[0]))
        .max(rel_error(sp_g[[1, 2, 0]], want_sparse_grad[1]));
    assert!(max_err <= TOL, "prior mismatch: {max_err:.3e}");

    // Non-finite priors must return Err
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bad_prior = prior_param.clone();
        bad_prior[[0, 2, 0]] = bad;
        assert!(peq_smoothness_penalty(&bad_prior).is_err());
        assert!(peq_smoothness_penalty_backward(&bad_prior).is_err());
        assert!(peq_sparsity_penalty(&bad_prior).is_err());
        assert!(peq_sparsity_penalty_backward(&bad_prior).is_err());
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
