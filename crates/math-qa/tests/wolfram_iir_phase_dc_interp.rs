//! Wolfram cross-check: phase interpolation and Kirkeby excess-phase design on
//! DC-inclusive frequency grids (`src_freqs[0] == 0.0`).
//!
//! Oracle: `wolfram/iir_phase_dc_interp.wls`.

use math_audio_iir_fir::{
    FirDesignConfig, FirPhase, WindowType, generate_kirkeby_correction, interpolate_phase_complex,
    interpolate_phase_unwrapped,
};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "iir_phase_dc_interp";
const CASE_ID: &str = "math-qa.iir-phase-dc-interp.v1";
const TOL: f64 = 1e-9;

#[test]
fn wolfram_iir_phase_dc_interp() {
    let Some(ref_json) = reference(CASE, "iir_phase_dc_interp.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let src_freqs: Vec<f64> = serde_json::from_value(ref_json["src_freqs_hz"].clone()).unwrap();
    let src_phase: Vec<f64> = serde_json::from_value(ref_json["src_phase_rad"].clone()).unwrap();
    let target_dc: f64 = serde_json::from_value(ref_json["target_dc_hz"].clone()).unwrap();
    let target_mid: f64 = serde_json::from_value(ref_json["target_mid_hz"].clone()).unwrap();
    let expected_dc: f64 = serde_json::from_value(ref_json["expected_dc_rad"].clone()).unwrap();
    let expected_complex_mid: f64 =
        serde_json::from_value(ref_json["expected_complex_mid_rad"].clone()).unwrap();
    let expected_unwrapped_mid: f64 =
        serde_json::from_value(ref_json["expected_unwrapped_mid_rad"].clone()).unwrap();
    let expected_kirkeby_tap: f64 =
        serde_json::from_value(ref_json["expected_kirkeby_flat_center_tap"].clone()).unwrap();

    let got_complex = interpolate_phase_complex(&src_freqs, &src_phase, &[target_dc, target_mid]);
    let got_unwrapped =
        interpolate_phase_unwrapped(&src_freqs, &src_phase, &[target_dc, target_mid]);

    assert_close_abs(got_complex[0], expected_dc, TOL, "complex interp near DC");
    assert_close_abs(
        got_complex[1],
        expected_complex_mid,
        TOL,
        "complex interp at log-midpoint",
    );
    assert_close_abs(
        got_unwrapped[0],
        expected_dc,
        TOL,
        "unwrapped interp near DC",
    );
    assert_close_abs(
        got_unwrapped[1],
        expected_unwrapped_mid,
        TOL,
        "unwrapped interp at log-midpoint",
    );

    let meas_freqs = [0.0, 100.0, 1000.0, 10000.0, 20000.0];
    let flat_db = [0.0; 5];
    let zero_phase = [0.0; 5];
    let cfg = FirDesignConfig {
        n_taps: 65,
        sample_rate: 48_000.0,
        phase: FirPhase::Kirkeby,
        min_freq: 0.0,
        max_freq: 24_000.0,
        window: WindowType::Rectangular,
        correct_excess_phase: true,
        phase_smoothing_octaves: 0.0,
        pre_ringing: None,
    };
    let taps =
        generate_kirkeby_correction(&meas_freqs, &flat_db, Some(&zero_phase), &flat_db, &cfg);
    let center_tap = taps[cfg.n_taps / 2];
    assert_close_abs(
        center_tap,
        expected_kirkeby_tap,
        TOL,
        "Kirkeby DC-inclusive excess-phase center tap",
    );

    let max_err = [
        (got_complex[0] - expected_dc).abs(),
        (got_complex[1] - expected_complex_mid).abs(),
        (got_unwrapped[0] - expected_dc).abs(),
        (got_unwrapped[1] - expected_unwrapped_mid).abs(),
        (center_tap - expected_kirkeby_tap).abs(),
    ]
    .into_iter()
    .fold(0.0_f64, f64::max);

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "rad".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
