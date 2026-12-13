//! Wolfram cross-check: Kirkeby design honours `config.window`.
//!
//! Oracle: `wolfram/kirkeby_window.wls` (closed-form Hann/Blackman
//! windows). Two designs differing only in the configured window
//! must have tap ratios equal to the window ratios.

use math_audio_iir_fir::{FirDesignConfig, FirPhase, WindowType, generate_kirkeby_correction};
use math_qa::{QaResult, emit_result, provenance, reference};

const CASE: &str = "kirkeby_window";
const CASE_ID: &str = "math-qa.kirkeby-window.v1";
const TOL: f64 = 1e-9;

#[test]
fn wolfram_kirkeby_window() {
    let Some(ref_json) = reference(CASE, "kirkeby_window.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let indices: Vec<usize> = serde_json::from_value(ref_json["indices"].clone()).unwrap();
    let hann_w: Vec<f64> = serde_json::from_value(ref_json["hann"].clone()).unwrap();
    let blackman_w: Vec<f64> = serde_json::from_value(ref_json["blackman"].clone()).unwrap();
    let kaiser_w: Vec<f64> = serde_json::from_value(ref_json["kaiser"].clone()).unwrap();

    let freqs = vec![20.0, 100.0, 500.0, 1000.0, 5000.0, 20000.0];
    let meas_db = vec![75.0, 82.0, 80.0, 78.0, 72.0, 65.0];
    let target_db = vec![80.0; freqs.len()];
    let make = |window: WindowType| {
        let config = FirDesignConfig {
            n_taps: 2048,
            sample_rate: 48_000.0,
            phase: FirPhase::Kirkeby,
            min_freq: 20.0,
            max_freq: 1000.0,
            window,
            ..Default::default()
        };
        generate_kirkeby_correction(&freqs, &meas_db, None, &target_db, &config)
    };
    let hann = make(WindowType::Hann);
    let blackman = make(WindowType::Blackman);
    let kaiser = make(WindowType::Kaiser);
    assert_eq!(hann.len(), 2048);
    assert_eq!(blackman.len(), 2048);
    assert_eq!(kaiser.len(), 2048);

    let max_diff = hann
        .iter()
        .zip(blackman.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(
        max_diff > 1e-6,
        "window choice had no effect: max|Blackman-Hann| = {max_diff:e}"
    );

    // Ratio check at the recorded index with the largest Hann tap.
    let (best, _) = indices
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| hann[**a].abs().total_cmp(&hann[**b].abs()))
        .unwrap();
    let i = indices[best];
    assert!(hann[i].abs() > 1e-12, "tap {i} too small for a ratio check");
    let got_ratio = blackman[i] / hann[i];
    let want_ratio = blackman_w[best] / hann_w[best];
    let err = (got_ratio - want_ratio).abs() / want_ratio;
    assert!(
        err <= TOL,
        "tap {i} ratio {got_ratio} vs window ratio {want_ratio} rel {err:.3e}"
    );
    // Kaiser must use beta = 5 (the fir_phase convention): with
    // beta = 0 it would silently be the rectangular window.
    let got_kaiser = kaiser[i] / hann[i];
    let want_kaiser = kaiser_w[best] / hann_w[best];
    let err_kaiser = (got_kaiser - want_kaiser).abs() / want_kaiser;
    assert!(
        err_kaiser <= TOL,
        "tap {i} Kaiser ratio {got_kaiser} vs window ratio {want_kaiser} rel {err_kaiser:.3e}"
    );
    let err = err.max(err_kaiser);
    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "ratio".to_string(),
        error: err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
