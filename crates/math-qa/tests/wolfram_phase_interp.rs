//! Wolfram cross-check: unwrapped-phase interpolation keeps winding.
//!
//! Oracle: `wolfram/phase_interp.wls` (log-linear interpolation of
//! unwrapped phase for a 1 ms pure delay on a sparse grid).

use math_audio_iir_fir::interpolate_phase_unwrapped;
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "phase_interp";
const CASE_ID: &str = "math-qa.phase-interp.v1";
const TOL: f64 = 1e-9;

#[test]
fn wolfram_phase_interp() {
    let Some(ref_json) = reference(CASE, "phase_interp.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let src_freqs: Vec<f64> = serde_json::from_value(ref_json["src_freqs_hz"].clone()).unwrap();
    let src_phase: Vec<f64> = serde_json::from_value(ref_json["src_phase_rad"].clone()).unwrap();
    let target: f64 = serde_json::from_value(ref_json["target_hz"].clone()).unwrap();
    let expected: f64 = serde_json::from_value(ref_json["expected_rad"].clone()).unwrap();

    let got = interpolate_phase_unwrapped(&src_freqs, &src_phase, &[target]);
    assert_eq!(got.len(), 1);
    assert_close_abs(got[0], expected, TOL, "unwrapped phase at log-midpoint");
    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "rad".to_string(),
        error: (got[0] - expected).abs(),
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
