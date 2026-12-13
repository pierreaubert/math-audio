//! Wolfram cross-check: fractional-octave smoothing pairing contract.
//!
//! Oracle: `wolfram/smooth_response.wls` (arithmetic mean over the
//! `[fc/r, fc r]` band; mismatched slices return the paired prefix,
//! including when octaves = 0).

use math_audio_dsp::{smooth_response_f32, smooth_response_f64};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "smooth_response";
const CASE_ID: &str = "math-qa.smooth-response.v1";
const TOL: f64 = 1e-12;

#[test]
fn wolfram_smooth_response() {
    let Some(ref_json) = reference(CASE, "smooth_response.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let freqs: Vec<f64> = serde_json::from_value(ref_json["freqs"].clone()).unwrap();
    let values: Vec<f64> = serde_json::from_value(ref_json["values"].clone()).unwrap();
    let smoothed: Vec<f64> = serde_json::from_value(ref_json["smoothed_1oct"].clone()).unwrap();
    let mismatch_values: Vec<f64> =
        serde_json::from_value(ref_json["mismatch_values"].clone()).unwrap();
    let mismatch_expected: Vec<f64> =
        serde_json::from_value(ref_json["mismatch_expected"].clone()).unwrap();

    let got = smooth_response_f64(&freqs, &values, 1.0);
    assert_eq!(got.len(), smoothed.len());
    let mut max_err = 0.0f64;
    for (g, w) in got.iter().zip(smoothed.iter()) {
        assert_close_abs(*g, *w, TOL, "1-octave smoothed");
        max_err = max_err.max((g - w).abs());
    }

    let short_freqs = vec![100.0, 200.0, 400.0, 800.0, 1600.0];
    for octaves in [0.0, 1.0] {
        let got = smooth_response_f64(&short_freqs, &mismatch_values, octaves);
        assert_eq!(
            got.len(),
            mismatch_expected.len(),
            "f64 octaves={octaves}: unpaired tail returned"
        );
        if octaves == 0.0 {
            assert_eq!(got, mismatch_expected, "f64 octaves=0 must be identity");
        }
        let got32 = smooth_response_f32(
            &short_freqs.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            &mismatch_values
                .iter()
                .map(|&v| v as f32)
                .collect::<Vec<_>>(),
            octaves as f32,
        );
        assert_eq!(
            got32.len(),
            mismatch_expected.len(),
            "f32 octaves={octaves}: unpaired tail returned"
        );
    }
    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "amplitude".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
