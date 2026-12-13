//! Wolfram cross-check: `cross_correlate_envelope` across tiny (1e-7) and
//! quiet (-90 dB) signal scales, verifying analytic envelope peak, normalized
//! correlation, and scale-invariant parabolic sub-sample refinement.
//!
//! Oracle: `wolfram/dsp_xcorr_envelope_scale.wls`

use math_audio_dsp::analysis::cross_correlate_envelope;
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "dsp_xcorr_envelope_scale";
const CASE_ID: &str = "math-qa.dsp-xcorr-envelope-scale.v1";
const TOL: f64 = 1e-3;

#[test]
fn wolfram_dsp_xcorr_envelope_scale() {
    let Some(ref_json) = reference(CASE, "dsp_xcorr_envelope_scale.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let sr = ref_json["sample_rate"].as_u64().unwrap() as u32;

    let mut max_err = 0.0_f64;
    for label in [
        "tiny_integer",
        "quiet_attenuated",
        "tiny_fractional",
        "tiny_1e_16",
        "huge_1e20",
    ] {
        let entry = &ref_json[label];
        let probe: Vec<f32> = entry["probe"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let recorded: Vec<f32> = entry["recorded"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let exp_peak_sample = entry["peak_sample"].as_u64().unwrap() as usize;
        let exp_refined = entry["peak_sample_refined"].as_f64().unwrap();
        let exp_norm_peak = entry["normalized_peak"].as_f64().unwrap();
        let exp_arrival_ms = entry["arrival_ms"].as_f64().unwrap();

        let got = cross_correlate_envelope(&probe, &recorded, sr)
            .unwrap_or_else(|e| panic!("{label}: cross_correlate_envelope failed: {e}"));

        assert_eq!(
            got.peak_sample, exp_peak_sample,
            "{label}: peak_sample mismatch"
        );
        assert_close_abs(
            got.peak_sample_refined,
            exp_refined,
            TOL,
            &format!("{label} peak_sample_refined"),
        );
        assert_close_abs(
            f64::from(got.normalized_peak),
            exp_norm_peak,
            TOL,
            &format!("{label} normalized_peak"),
        );
        assert_close_abs(
            got.arrival_ms,
            exp_arrival_ms,
            TOL,
            &format!("{label} arrival_ms"),
        );

        max_err = max_err
            .max((got.peak_sample_refined - exp_refined).abs())
            .max((f64::from(got.normalized_peak) - exp_norm_peak).abs())
            .max((got.arrival_ms - exp_arrival_ms).abs());
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "samples".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
