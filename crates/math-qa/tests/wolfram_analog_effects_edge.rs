//! Wolfram cross-check: `effects.rs` boundary/overflow & non-finite recovery.
//!
//! Oracle: `wolfram/analog_effects_edge.wls` (exact log-frequency linear
//! interpolation across 50 decades, `PowerSupplySag` recurrence, and
//! `SlewRateLimiter` recurrence).

use math_audio_analog::{
    DefectConfig, DefectState, PowerSupplySag, SlewRateLimiter, TapeEqCurve, TapeEqPoint,
};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "analog_effects_edge";
const CASE_ID: &str = "math-qa.analog-effects-edge.v1";
const TOL_ABS: f64 = 1e-5;

#[test]
fn wolfram_analog_effects_edge() {
    let Some(ref_json) = reference(CASE, "analog_effects_edge.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let mut max_err: f64 = 0.0;

    // 1. Wide-span TapeEqCurve log-frequency interpolation (1e-25 .. 1e25 Hz)
    let wide_curve = TapeEqCurve::new(&[
        TapeEqPoint {
            frequency_hz: 1e-25,
            gain_db: -6.0,
        },
        TapeEqPoint {
            frequency_hz: 1e25,
            gain_db: 6.0,
        },
    ])
    .unwrap();
    let wide_freqs: Vec<String> =
        serde_json::from_value(ref_json["wide_eq"]["freqs_str"].clone()).unwrap();
    let wide_exp: Vec<f64> =
        serde_json::from_value(ref_json["wide_eq"]["expected_db"].clone()).unwrap();
    for (f_str, &exp) in wide_freqs.iter().zip(wide_exp.iter()) {
        let f: f32 = f_str.parse().unwrap();
        let got = f64::from(wide_curve.gain_db_at(f));
        assert_close_abs(got, exp, TOL_ABS, &format!("wide_eq({f_str})"));
        max_err = max_err.max((got - exp).abs());
    }

    // 2. Audio-band TapeEqCurve log-frequency interpolation
    let audio_curve = TapeEqCurve::new(&[
        TapeEqPoint {
            frequency_hz: 20.0,
            gain_db: 6.0,
        },
        TapeEqPoint {
            frequency_hz: 1_000.0,
            gain_db: -2.0,
        },
        TapeEqPoint {
            frequency_hz: 20_000.0,
            gain_db: 4.0,
        },
    ])
    .unwrap();
    let audio_freqs: Vec<f64> =
        serde_json::from_value(ref_json["audio_eq"]["freqs"].clone()).unwrap();
    let audio_exp: Vec<f64> =
        serde_json::from_value(ref_json["audio_eq"]["expected_db"].clone()).unwrap();
    for (&f, &exp) in audio_freqs.iter().zip(audio_exp.iter()) {
        let got = f64::from(audio_curve.gain_db_at(f as f32));
        assert_close_abs(got, exp, TOL_ABS, &format!("audio_eq({f})"));
        max_err = max_err.max((got - exp).abs());
    }

    // 3. PowerSupplySag exact recurrence + NaN recovery
    let sag_block = &ref_json["sag"];
    let sag_fs = sag_block["sample_rate"].as_f64().unwrap() as f32;
    let sag_time = sag_block["time_ms"].as_f64().unwrap() as f32;
    let sag_depth = sag_block["depth"].as_f64().unwrap() as f32;
    let sag_envs: Vec<f64> = serde_json::from_value(sag_block["envelopes"].clone()).unwrap();
    let sag_exp: Vec<f64> = serde_json::from_value(sag_block["rails"].clone()).unwrap();
    let mut sag = PowerSupplySag::new(sag_fs, sag_time, sag_depth);
    for (i, (&env, &exp)) in sag_envs.iter().zip(sag_exp.iter()).enumerate() {
        let got = f64::from(sag.process(env as f32));
        assert_close_abs(got, exp, TOL_ABS, &format!("sag[{i}]"));
        max_err = max_err.max((got - exp).abs());
    }
    let rail_after_nan = sag.process(f32::NAN);
    assert!(
        (0.0..=1.0).contains(&rail_after_nan),
        "sag rail poisoned by NaN: {rail_after_nan}"
    );
    assert!(
        (0.0..=1.0).contains(&sag.process(0.0)),
        "sag rail stayed poisoned after NaN"
    );

    // 4. SlewRateLimiter exact recurrence + NaN recovery
    let slew_block = &ref_json["slew"];
    let slew_fs = slew_block["sample_rate"].as_f64().unwrap() as f32;
    let slew_v = slew_block["v_per_us"].as_f64().unwrap() as f32;
    let slew_in: Vec<f64> = serde_json::from_value(slew_block["inputs"].clone()).unwrap();
    let slew_exp: Vec<f64> = serde_json::from_value(slew_block["outputs"].clone()).unwrap();
    let mut slew = SlewRateLimiter::new(slew_fs, slew_v);
    for (i, (&x, &exp)) in slew_in.iter().zip(slew_exp.iter()).enumerate() {
        let got = f64::from(slew.process(x as f32));
        assert_close_abs(got, exp, TOL_ABS, &format!("slew[{i}]"));
        max_err = max_err.max((got - exp).abs());
    }
    let slew_after_nan = slew.process(f32::NAN);
    assert!(
        slew_after_nan.is_finite(),
        "slew poisoned by NaN: {slew_after_nan}"
    );
    assert!(
        slew.process(0.5).is_finite(),
        "slew stayed poisoned after NaN"
    );

    // 5. DefectState zero-crosstalk must ignore non-finite crosstalk_input
    let mut defect = DefectState::new(
        DefectConfig {
            hum_amplitude: 0.001,
            ..DefectConfig::default()
        },
        48_000.0,
        16,
    );
    let defect_out = defect.process(0.5, f32::INFINITY);
    assert!(
        defect_out.is_finite(),
        "DefectState produced non-finite on crosstalk=0 with Inf crosstalk_input: {defect_out}"
    );

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "unit".to_string(),
        error: max_err,
        tolerance: TOL_ABS,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
