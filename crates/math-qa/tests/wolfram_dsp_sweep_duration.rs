//! Wolfram cross-check: `effective_sweep_duration_seconds` across scales.
//!
//! Oracle: `wolfram/dsp_sweep_duration.wls`. Guards against `f32::EPSILON`
//! thresholding rejecting valid low-amplitude (`1e-7`, `1e-30`) sweeps.

use math_audio_dsp::analysis::effective_sweep_duration_seconds;
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "dsp_sweep_duration";
const CASE_ID: &str = "math-qa.dsp-sweep-duration.v1";
const TOL: f64 = 1e-6;

#[test]
fn wolfram_dsp_sweep_duration() {
    let Some(ref_json) = reference(CASE, "dsp_sweep_duration.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let cases = ref_json["cases"].as_array().unwrap();
    let mut max_err = 0.0_f64;

    for entry in cases {
        let id = entry["id"].as_str().unwrap();
        let fs = entry["sample_rate"].as_u64().unwrap() as u32;
        let lead = entry["lead_zeros"].as_u64().unwrap() as usize;
        let active = entry["active_samples"].as_u64().unwrap() as usize;
        let trail = entry["trail_zeros"].as_u64().unwrap() as usize;
        let amp = entry["amp"].as_f64().unwrap() as f32;
        let want = entry["expected_duration_seconds"].as_f64().unwrap();

        let mut signal = vec![0.0_f32; lead + active + trail];
        for i in 0..active {
            let phase = 2.0 * std::f32::consts::PI * (i as f32 + 0.5) / 17.0;
            signal[lead + i] = amp * phase.sin();
        }

        let got = effective_sweep_duration_seconds(&signal, fs)
            .unwrap_or_else(|| panic!("{id}: returned None for nonzero signal"));
        assert_close_abs(f64::from(got), want, TOL, id);
        max_err = max_err.max((f64::from(got) - want).abs());
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "seconds".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
