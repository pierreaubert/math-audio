//! Wolfram cross-check: `LevelDetector` dB floor monotonicity and RMS detection.
//!
//! Oracle: `wolfram/dsp_detector_db_floor.wls`. Tolerance `1e-4` dB (f32 detector).

use math_audio_dsp::detector::{DetectionMode, LevelDetector};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "dsp_detector_db_floor";
const CASE_ID: &str = "math-qa.dsp-detector-db-floor.v1";
const TOL: f64 = 1e-4;

#[test]
fn wolfram_dsp_detector_db_floor() {
    let Some(ref_json) = reference(CASE, "dsp_detector_db_floor.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let amplitudes: Vec<f64> = serde_json::from_value(ref_json["amplitudes"].clone()).unwrap();
    let expected_db: Vec<f64> = serde_json::from_value(ref_json["expected_db"].clone()).unwrap();
    let expected_rms_lin: f64 = serde_json::from_value(ref_json["rms_alt_linear"].clone()).unwrap();
    let expected_rms_db: f64 = serde_json::from_value(ref_json["rms_alt_db"].clone()).unwrap();

    let mut peak = LevelDetector::new(DetectionMode::Peak, 48_000);
    let mut rms = LevelDetector::new(DetectionMode::Rms { window_ms: 1.0 }, 1_000);

    let mut max_err = 0.0_f64;
    for (&amp, &exp_db) in amplitudes.iter().zip(expected_db.iter()) {
        let p_db = f64::from(peak.process(amp as f32));
        assert_close_abs(p_db, exp_db, TOL, &format!("Peak process({amp:e})"));
        max_err = max_err.max((p_db - exp_db).abs());

        rms.reset();
        let r_db = f64::from(rms.process(amp as f32));
        assert_close_abs(
            r_db,
            exp_db,
            TOL,
            &format!("RMS(1-sample) process({amp:e})"),
        );
        max_err = max_err.max((r_db - exp_db).abs());
    }

    // RMS alternating {1.0, 0.0} over a 10-sample window (10 ms @ 1 kHz)
    let mut rms10 = LevelDetector::new(DetectionMode::Rms { window_ms: 10.0 }, 1_000);
    let mut last_lin = 0.0_f32;
    let mut last_db = 0.0_f32;
    for i in 0..10 {
        let s = if i % 2 == 0 { 1.0 } else { 0.0 };
        last_lin = rms10.process_linear(s);
    }
    assert_close_abs(
        f64::from(last_lin),
        expected_rms_lin,
        TOL,
        "RMS alternating linear",
    );
    max_err = max_err.max((f64::from(last_lin) - expected_rms_lin).abs());

    let mut rms10_db = LevelDetector::new(DetectionMode::Rms { window_ms: 10.0 }, 1_000);
    for i in 0..10 {
        let s = if i % 2 == 0 { 1.0 } else { 0.0 };
        last_db = rms10_db.process(s);
    }
    assert_close_abs(
        f64::from(last_db),
        expected_rms_db,
        TOL,
        "RMS alternating dB",
    );
    max_err = max_err.max((f64::from(last_db) - expected_rms_db).abs());

    // Non-finite inputs must be sanitized to 0.0 and never poison the RMS window.
    // Replacing the oldest 1.0 in the 10-sample {1,0,...} window with 0.0 leaves 4/10 energy.
    let nan_after_alt = f64::from(rms10_db.process(f32::NAN));
    assert_close_abs(
        nan_after_alt,
        10.0 * 0.4_f64.log10(),
        TOL,
        "RMS NaN input treated as 0.0",
    );
    let recovered = f64::from(rms10_db.process(1.0));
    assert!(
        recovered.is_finite() && recovered > -120.0,
        "RMS did not recover after NaN: {recovered}"
    );
    rms10_db.reset();
    assert_close_abs(
        f64::from(rms10_db.process(f32::NAN)),
        -120.0,
        TOL,
        "RMS NaN on empty window",
    );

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
