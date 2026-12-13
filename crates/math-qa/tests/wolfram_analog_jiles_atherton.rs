//! Wolfram cross-check: Jiles-Atherton hysteresis susceptibility & non-finite recovery.
//!
//! Oracle: `wolfram/analog_jiles_atherton.wls` (high-precision 4-substep
//! midpoint Jiles-Atherton ODE with non-negative pinning denominator).

use math_audio_analog::{HysteresisMode, HysteresisState};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "analog_jiles_atherton";
const CASE_ID: &str = "math-qa.analog-jiles-atherton.v1";
const TOL_ABS: f64 = 1e-4;

#[test]
fn wolfram_analog_jiles_atherton() {
    let Some(ref_json) = reference(CASE, "analog_jiles_atherton.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let mut max_err: f64 = 0.0;
    for key in ["normal", "reversal", "steep_reversal"] {
        let block = &ref_json[key];
        let coercivity = block["coercivity"].as_f64().unwrap() as f32;
        let loop_gain = block["loop_gain"].as_f64().unwrap() as f32;
        let inputs: Vec<f64> = serde_json::from_value(block["inputs"].clone()).unwrap();
        let expected: Vec<f64> = serde_json::from_value(block["outputs"].clone()).unwrap();

        let mut hyst = HysteresisState::new(HysteresisMode::JilesAtherton, coercivity, loop_gain);
        for (i, (&x, &exp)) in inputs.iter().zip(expected.iter()).enumerate() {
            let actual = f64::from(hyst.process(x as f32));
            assert_close_abs(actual, exp, TOL_ABS, &format!("{key}[{i}] x={x}"));
            max_err = max_err.max((actual - exp).abs());
        }
    }

    for key in ["normal", "reversal", "steep_reversal"] {
        let block = &ref_json[key];
        let coercivity = block["coercivity"].as_f64().unwrap() as f32;
        let loop_gain = block["loop_gain"].as_f64().unwrap() as f32;
        let inputs: Vec<f64> = serde_json::from_value(block["inputs"].clone()).unwrap();
        let expected: Vec<f64> = serde_json::from_value(block["outputs"].clone()).unwrap();

        // Verify non-finite input does not poison subsequent finite evaluation.
        let mut poisoned =
            HysteresisState::new(HysteresisMode::JilesAtherton, coercivity, loop_gain);
        let nan_out = poisoned.process(f32::NAN);
        assert!(nan_out.is_finite(), "{key} NaN input produced {nan_out}");
        let inf_out = poisoned.process(f32::INFINITY);
        assert!(inf_out.is_finite(), "{key} Inf input produced {inf_out}");
        for (i, (&x, &exp)) in inputs.iter().zip(expected.iter()).enumerate() {
            let actual = f64::from(poisoned.process(x as f32));
            assert_close_abs(
                actual,
                exp,
                TOL_ABS,
                &format!("{key} post-nonfinite[{i}] x={x}"),
            );
            max_err = max_err.max((actual - exp).abs());
        }
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "amplitude".to_string(),
        error: max_err,
        tolerance: TOL_ABS,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
