//! Wolfram cross-check: `compute_h1_transfer_response` across amplitude scales.
//!
//! Oracle: `wolfram/dsp_h1_scale.wls`. Guards against `f32::EPSILON`
//! thresholding and `f32` overflow/underflow in `H1 = <Y X*> / <X X*>`.

use math_audio_dsp::analysis::compute_h1_transfer_response;
use math_qa::{QaResult, complex_rel_error, emit_result, provenance, reference};
use num_complex::Complex64;
use rustfft::num_complex::Complex;

const CASE: &str = "dsp_h1_scale";
const CASE_ID: &str = "math-qa.dsp-h1-scale.v1";
const TOL: f64 = 1e-5;

#[test]
fn wolfram_dsp_h1_scale() {
    let Some(ref_json) = reference(CASE, "dsp_h1_scale.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let cases = ref_json["cases"].as_array().unwrap();
    let mut max_err = 0.0_f64;

    for entry in cases {
        let id = entry["id"].as_str().unwrap();
        let parse_spectra = |field: &str| -> Vec<Vec<Complex<f32>>> {
            entry[field]
                .as_array()
                .unwrap()
                .iter()
                .map(|spec| {
                    spec.as_array()
                        .unwrap()
                        .iter()
                        .map(|pair| {
                            let arr = pair.as_array().unwrap();
                            Complex::new(
                                arr[0].as_f64().unwrap() as f32,
                                arr[1].as_f64().unwrap() as f32,
                            )
                        })
                        .collect()
                })
                .collect()
        };
        let inputs = parse_spectra("inputs");
        let outputs = parse_spectra("outputs");
        let got = compute_h1_transfer_response(&inputs, &outputs).unwrap();

        let expected: Vec<Complex64> = entry["expected"]
            .as_array()
            .unwrap()
            .iter()
            .map(|pair| {
                let arr = pair.as_array().unwrap();
                Complex64::new(arr[0].as_f64().unwrap(), arr[1].as_f64().unwrap())
            })
            .collect();
        assert_eq!(got.len(), expected.len(), "{id}: bin count mismatch");

        for (bin, (&g, &w)) in got.iter().zip(expected.iter()).enumerate() {
            let ga = Complex64::new(f64::from(g.re), f64::from(g.im));
            let err = complex_rel_error(ga, w);
            assert!(
                err.is_finite() && err <= TOL,
                "{id}[{bin}]: actual={ga} expected={w} rel_err={err:.3e} tol={TOL:.1e}"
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
