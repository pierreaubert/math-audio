//! Wolfram cross-check: windowed-IR frequency-response level.
//!
//! Oracle: `wolfram/windowed_fr.wls` (IR DFT is a transfer function:
//! unit delta = 0 dB at any FFT size, amplitude-a delta = 20log10(a)).
//! Tolerance 0.01 dB (f32 FFT of a delta).

use math_audio_dsp::compute_windowed_fr;
use math_qa::{QaResult, emit_result, provenance, reference};

const CASE: &str = "windowed_fr";
const CASE_ID: &str = "math-qa.windowed-fr.v1";
const TOL: f64 = 0.01;

fn max_deviation(spl: &[f32], expected: f64) -> f64 {
    spl.iter()
        .map(|&v| (f64::from(v) - expected).abs())
        .fold(0.0, f64::max)
}

#[test]
fn wolfram_windowed_fr() {
    let Some(ref_json) = reference(CASE, "windowed_fr.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let unit_db: f64 = serde_json::from_value(ref_json["values"]["unit_delta_db"].clone()).unwrap();
    let half_db: f64 = serde_json::from_value(ref_json["values"]["half_delta_db"].clone()).unwrap();

    let sr = 48_000u32;
    // Short direct window (FFT 256) and a 0.5 delta inside the early
    // window, away from both fades.
    let mut ir = vec![0.0f32; 4096];
    ir[0] = 1.0;
    ir[240 + 480] = 0.5;
    let short = compute_windowed_fr(&ir, 240, 1920, sr, 200).unwrap();
    // Long direct window (FFT 8192): level must not depend on FFT size.
    let mut ir_long = vec![0.0f32; 9600];
    ir_long[0] = 1.0;
    let long = compute_windowed_fr(&ir_long, 4800, 9600, sr, 200).unwrap();

    let mut max_err = 0.0f64;
    for (spl, expected, what) in [
        (&short.direct_sound_spl, unit_db, "direct FFT256"),
        (&short.early_reflections_spl, half_db, "early FFT2048"),
        (&long.direct_sound_spl, unit_db, "direct FFT8192"),
    ] {
        let err = max_deviation(spl, expected);
        assert!(
            err <= TOL,
            "{what}: max deviation {err:.4} dB from {expected} dB (tol {TOL})"
        );
        max_err = max_err.max(err);
    }
    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "dB".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
