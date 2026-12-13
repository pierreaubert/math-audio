//! Wolfram cross-check: Schroeder backward integration & RT60 scale invariance.
//!
//! Oracle: `wolfram/dsp_schroeder_scale.wls` (closed-form discrete Schroeder
//! decay for h(t) = A * exp(-alpha * t) across A in {1e-24, 1, 1e20}).
//! Proves f64 accumulation prevents f32 overflow at huge scales and underflow
//! at tiny scales.

use math_audio_dsp::analysis::{compute_rt60_broadband, compute_rt60_spectrum};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};
use std::f64::consts::PI;

const CASE: &str = "dsp_schroeder_scale";
const CASE_ID: &str = "math-qa.dsp-schroeder-scale.v1";
const TOL_S: f64 = 0.03;

#[test]
fn wolfram_dsp_schroeder_scale() {
    let Some(ref_json) = reference(CASE, "dsp_schroeder_scale.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let want_t60: f64 = serde_json::from_value(ref_json["t60_discrete_s"].clone()).unwrap();
    let scales: Vec<f64> = serde_json::from_value(ref_json["scales"].clone()).unwrap();

    let sr = 48_000.0_f64;
    let len = (2.0 * sr) as usize;
    let alpha = 3.0 * 10.0_f64.ln() / want_t60;

    let mut max_err = 0.0_f64;
    for &scale in &scales {
        let ir_broadband: Vec<f32> = (0..len)
            .map(|i| {
                let t = i as f64 / sr;
                (scale * (-alpha * t).exp()) as f32
            })
            .collect();
        let got_broadband = f64::from(compute_rt60_broadband(&ir_broadband, sr as f32));
        assert_close_abs(
            got_broadband,
            want_t60,
            TOL_S,
            &format!("compute_rt60_broadband scale={scale:.1e}"),
        );
        max_err = max_err.max((got_broadband - want_t60).abs());

        let ir_1k: Vec<f32> = (0..len)
            .map(|i| {
                let t = i as f64 / sr;
                (scale * (-alpha * t).exp() * (2.0 * PI * 1000.0 * t).sin()) as f32
            })
            .collect();
        let got_spec_ms = compute_rt60_spectrum(&ir_1k, sr as f32, &[1000.0]);
        let got_spec_s = f64::from(got_spec_ms[0]) / 1000.0;
        assert_close_abs(
            got_spec_s,
            want_t60,
            TOL_S,
            &format!("compute_rt60_spectrum(1kHz) scale={scale:.1e}"),
        );
        max_err = max_err.max((got_spec_s - want_t60).abs());
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "s".to_string(),
        error: max_err,
        tolerance: TOL_S,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
