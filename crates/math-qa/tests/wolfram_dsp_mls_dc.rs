//! Wolfram cross-check: `deconvolve_mls_to_ir` DC accuracy and scale robustness.
//!
//! Oracle: `wolfram/dsp_mls_dc.wls`. Guards against DC attenuation on long
//! MLS sequences (where `|X[0]|^2 = A^2` vs `|X[k]|^2 = (N+1) A^2`) and
//! `f32` overflow/underflow across amplitude scales.

use math_audio_dsp::analysis::deconvolve_mls_to_ir;
use math_audio_dsp::signals::gen_mls;
use math_qa::{QaResult, assert_close, emit_result, provenance, reference};

const CASE: &str = "dsp_mls_dc";
const CASE_ID: &str = "math-qa.dsp-mls-dc.v1";
const TOL: f64 = 1e-4;

#[test]
fn wolfram_dsp_mls_dc() {
    let Some(ref_json) = reference(CASE, "dsp_mls_dc.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let order = ref_json["order"].as_u64().unwrap() as u8;
    let base_mls = gen_mls(order, 1.0);
    let n = base_mls.len();

    let cases = ref_json["cases"].as_array().unwrap();
    let mut max_err = 0.0_f64;

    for entry in cases {
        let id = entry["id"].as_str().unwrap();
        let amp = entry["amp"].as_f64().unwrap() as f32;
        let fir: Vec<f32> = entry["fir"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let want_dc_sum = entry["dc_sum"].as_f64().unwrap();
        let want_taps: Vec<f64> = entry["first_taps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();

        let mls: Vec<f32> = base_mls.iter().map(|&s| s * amp).collect();
        let mut recording = vec![0.0_f32; n];
        for (i, out) in recording.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for (k, &coef) in fir.iter().enumerate() {
                acc += f64::from(coef) * f64::from(mls[(i + n - k) % n]);
            }
            *out = acc as f32;
        }

        let got = deconvolve_mls_to_ir(&recording, &mls).unwrap();
        assert_eq!(got.len(), n, "{id}: IR length mismatch");

        let dc_sum: f64 = got.iter().map(|&v| f64::from(v)).sum();
        assert_close(dc_sum, want_dc_sum, TOL, &format!("{id} dc_sum"));
        max_err = max_err.max(math_qa::rel_error(dc_sum, want_dc_sum));

        for (k, (&g, &w)) in got.iter().zip(want_taps.iter()).enumerate() {
            assert_close(f64::from(g), w, TOL, &format!("{id} tap[{k}]"));
            max_err = max_err.max(math_qa::rel_error(f64::from(g), w));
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
