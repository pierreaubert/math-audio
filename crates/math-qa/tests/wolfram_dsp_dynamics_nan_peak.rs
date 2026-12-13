//! Wolfram cross-check: `DynamicsCore` default `SidechainFilterMode::Off` and
//! `Peak` detection sanitization of `NaN`/`Inf` inputs.
//!
//! Oracle: `wolfram/dsp_dynamics_nan_peak.wls`. Tolerance `1e-6` absolute.

use math_audio_dsp::dynamics_core::{DynamicsCore, DynamicsMode};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "dsp_dynamics_nan_peak";
const CASE_ID: &str = "math-qa.dsp-dynamics-nan-peak.v1";
const TOL: f64 = 1e-6;

#[test]
fn wolfram_dsp_dynamics_nan_peak() {
    let Some(ref_json) = reference(CASE, "dsp_dynamics_nan_peak.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let finite_inputs: Vec<f64> =
        serde_json::from_value(ref_json["finite_inputs"].clone()).unwrap();
    let expected_off_finite: Vec<f64> =
        serde_json::from_value(ref_json["expected_off_finite"].clone()).unwrap();
    let expected_peak_finite: Vec<f64> =
        serde_json::from_value(ref_json["expected_peak_finite"].clone()).unwrap();
    let expected_sanitized: f64 =
        serde_json::from_value(ref_json["expected_sanitized"].clone()).unwrap();
    let comp_gr_silence: f64 =
        serde_json::from_value(ref_json["comp_gr_at_silence_db"].clone()).unwrap();
    let exp_atten_silence: f64 =
        serde_json::from_value(ref_json["exp_atten_at_silence_db"].clone()).unwrap();

    let mut comp = DynamicsCore::new(DynamicsMode::Compress, 1, 48_000.0);
    let mut exp = DynamicsCore::new(DynamicsMode::Expand, 1, 48_000.0);
    exp.set_expand_params(3.0, 0.0, 40.0);

    let mut max_err = 0.0_f64;

    // 1. Finite inputs in default Off + Peak mode
    for ((&x, &exp_off), &exp_peak) in finite_inputs
        .iter()
        .zip(expected_off_finite.iter())
        .zip(expected_peak_finite.iter())
    {
        let off = f64::from(comp.apply_sidechain_filter(0, x as f32));
        assert_close_abs(off, exp_off, TOL, &format!("Off filter({x})"));
        max_err = max_err.max((off - exp_off).abs());

        let pk = f64::from(comp.detect_level(0, x as f32));
        assert_close_abs(pk, exp_peak, TOL, &format!("Peak detect({x})"));
        max_err = max_err.max((pk - exp_peak).abs());
    }

    // 2. Non-finite inputs (NaN, +Inf, -Inf) must sanitize to 0.0 in both Off and Peak modes
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let sc = f64::from(comp.apply_sidechain_filter(0, bad));
        assert_close_abs(sc, expected_sanitized, TOL, &format!("Off filter({bad})"));
        max_err = max_err.max((sc - expected_sanitized).abs());

        let pk = f64::from(comp.detect_level(0, bad));
        assert_close_abs(pk, expected_sanitized, TOL, &format!("Peak detect({bad})"));
        max_err = max_err.max((pk - expected_sanitized).abs());

        // Chained sidechain -> detect -> dB -> GR -> envelope in default mode
        let filtered = comp.apply_sidechain_filter(0, bad);
        let lvl = comp.detect_level(0, filtered);
        let db = if lvl <= 1e-6 {
            -120.0
        } else {
            20.0 * lvl.log10()
        };
        let gr = f64::from(comp.calculate_gain_reduction(db, -20.0, 4.0, 0.0));
        assert_close_abs(gr, comp_gr_silence, TOL, "Compress GR after sanitized bad");
        max_err = max_err.max((gr - comp_gr_silence).abs());

        let atten = f64::from(exp.calculate_gain_reduction(db, -20.0, 4.0, 0.0));
        assert_close_abs(
            atten,
            exp_atten_silence,
            TOL,
            "Expand atten after sanitized bad",
        );
        max_err = max_err.max((atten - exp_atten_silence).abs());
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
