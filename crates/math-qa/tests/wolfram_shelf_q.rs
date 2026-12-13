//! Wolfram cross-check: RBJ shelf Q actually controls the shelf.
//!
//! Oracle: `wolfram/shelf_q.wls` (RBJ cookbook with Q specified,
//! shelf term `2 sqrt(A) alpha`, `alpha = sin(w0)/(2Q)`).

use math_audio_dsp::biquad_complex_response;
use math_audio_iir_fir::{Biquad, BiquadFilterType};
use math_qa::{QaResult, complex_rel_error, emit_result, provenance, reference};
use num_complex::Complex64;

const CASE: &str = "shelf_q";
const CASE_ID: &str = "math-qa.shelf-q.v1";
const TOL: f64 = 1e-9;

#[test]
fn wolfram_shelf_q() {
    let Some(ref_json) = reference(CASE, "shelf_q.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let freqs: Vec<f64> = serde_json::from_value(ref_json["freqs_hz"].clone()).unwrap();

    let mut max_err = 0.0f64;
    for (key, filter_type, q) in [
        ("lowshelf_q2", BiquadFilterType::Lowshelf, 2.0),
        ("lowshelf_q05", BiquadFilterType::Lowshelf, 0.5),
        ("highshelf_q2", BiquadFilterType::Highshelf, 2.0),
    ] {
        let pairs: Vec<[f64; 2]> = serde_json::from_value(ref_json[key].clone()).unwrap();
        let biquad = Biquad::new(filter_type, 1000.0, 48_000.0, q, 6.0);
        for (f, pair) in freqs.iter().zip(pairs.iter()) {
            let rust = biquad_complex_response(&biquad, *f);
            let expected = Complex64::new(pair[0], pair[1]);
            let err = complex_rel_error(rust, expected);
            assert!(
                err <= TOL,
                "{key} H({f} Hz): rust={rust:?} expected={expected:?} rel_err={err:.3e}"
            );
            max_err = max_err.max(err);
        }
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
