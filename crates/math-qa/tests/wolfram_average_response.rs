//! Wolfram cross-check: `compute_average_response` DC handling & clipped interpolation.
//!
//! Oracle: `wolfram/average_response.wls`. Guards against DC (`f = 0`) yielding
//! NaN and against un-interpolated endpoints on clipped frequency ranges.

use math_audio_dsp::analysis::compute_average_response;
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "average_response";
const CASE_ID: &str = "math-qa.average-response.v1";
const TOL_DB: f64 = 1e-4;

#[test]
fn wolfram_average_response() {
    let Some(ref_json) = reference(CASE, "average_response.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let values = ref_json["values"].clone();

    let dc_got = compute_average_response(&[0.0, 100.0, 200.0, 400.0], &[10.0; 4], None);
    let slope_freqs = [100.0_f32, 1000.0, 10000.0];
    let slope_db: Vec<f32> = slope_freqs
        .iter()
        .map(|&f| 10.0 * (f / 100.0).log2())
        .collect();
    let clip_100_200 = compute_average_response(&slope_freqs, &slope_db, Some((100.0, 200.0)));
    let clip_200_800 = compute_average_response(&slope_freqs, &slope_db, Some((200.0, 800.0)));

    let mut max_err = 0.0_f64;
    for (key, got) in [
        ("dc_flat_10db", dc_got),
        ("slope_100_200_db", clip_100_200),
        ("slope_200_800_db", clip_200_800),
    ] {
        let want: f64 = serde_json::from_value(values[key].clone()).unwrap();
        assert!(got.is_finite(), "{key}: expected finite {want}, got {got}");
        assert_close_abs(f64::from(got), want, TOL_DB, key);
        max_err = max_err.max((f64::from(got) - want).abs());
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "dB".to_string(),
        error: max_err,
        tolerance: TOL_DB,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
