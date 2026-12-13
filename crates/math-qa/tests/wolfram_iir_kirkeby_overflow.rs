//! Wolfram cross-check: Kirkeby regularized inversion under extreme positive
//! level offsets (`rel_mag -> Infinity` must clamp cleanly to `-20 dB = 0.1`
//! rather than producing `Inf/Inf = NaN`).
//!
//! Oracle: `wolfram/iir_kirkeby_overflow.wls`.

use math_audio_iir_fir::{FirDesignConfig, FirPhase, WindowType, generate_kirkeby_correction};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "iir_kirkeby_overflow";
const CASE_ID: &str = "math-qa.iir-kirkeby-overflow.v1";
const TOL: f64 = 1e-9;

#[test]
fn wolfram_iir_kirkeby_overflow() {
    let Some(ref_json) = reference(CASE, "iir_kirkeby_overflow.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let huge_db: f64 = serde_json::from_value(ref_json["huge_diff_db"].clone()).unwrap();
    let expected_huge: f64 =
        serde_json::from_value(ref_json["expected_huge_center_tap"].clone()).unwrap();
    let expected_p20: f64 =
        serde_json::from_value(ref_json["plus_20_db_center_tap"].clone()).unwrap();
    let expected_m15: f64 =
        serde_json::from_value(ref_json["minus_15_db_center_tap"].clone()).unwrap();
    let expected_m30: f64 =
        serde_json::from_value(ref_json["minus_30_db_center_tap"].clone()).unwrap();

    let freqs = [20.0, 100.0, 1000.0, 10_000.0, 20_000.0];
    let target = [0.0; 5];
    let cfg = FirDesignConfig {
        n_taps: 65,
        sample_rate: 48_000.0,
        phase: FirPhase::Kirkeby,
        min_freq: 0.0,
        max_freq: 24_000.0,
        window: WindowType::Rectangular,
        correct_excess_phase: false,
        phase_smoothing_octaves: 0.0,
        pre_ringing: None,
    };

    let mut max_err = 0.0_f64;
    for (diff_db, expected) in [
        (huge_db, expected_huge),
        (20.0, expected_p20),
        (-15.0, expected_m15),
        (-30.0, expected_m30),
    ] {
        let meas = [diff_db; 5];
        let taps = generate_kirkeby_correction(&freqs, &meas, None, &target, &cfg);
        assert!(
            taps.iter().all(|t| t.is_finite()),
            "non-finite taps for diff_db={diff_db}"
        );
        let center = taps[cfg.n_taps / 2];
        assert_close_abs(
            center,
            expected,
            TOL,
            &format!("Kirkeby center tap at diff_db={diff_db}"),
        );
        max_err = max_err.max((center - expected).abs());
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
