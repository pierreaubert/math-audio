//! Wolfram cross-check: `HermiteAdaaProcessor` (ADAA1 and tent-kernel ADAA2)
//! on `f(x) = tanh(x)` across symmetric crests, `fs/3`, quiet `-60 dBFS`,
//! near-equal consecutive samples, and large-signal nonlinear sine.

use math_audio_analog::hermite_lut::{HermiteAdaaProcessor, HermiteAdaaTable};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "analog_hermite_adaa2";
const CASE_ID: &str = "math-qa.analog-hermite-adaa2.v1";
const TOL_ABS: f64 = 1e-5;

#[test]
fn wolfram_analog_hermite_adaa2() {
    let Some(ref_json) = reference(CASE, "analog_hermite_adaa2.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let table = HermiteAdaaTable::build(-6.0, 6.0, 512, f64::tanh, |x| 1.0 / x.cosh().powi(2));
    let mut max_err: f64 = 0.0;

    for (name, in_key, out_key) in [
        ("crest_adaa2", "crest_in", "crest_adaa2_out"),
        ("fs3_adaa2", "fs3_in", "fs3_adaa2_out"),
        ("quiet_adaa2", "quiet_in", "quiet_adaa2_out"),
        ("near_equal_adaa2", "near_equal_in", "near_equal_adaa2_out"),
        ("sine_adaa2", "sine_in", "sine_adaa2_out"),
    ] {
        let input: Vec<f64> = serde_json::from_value(ref_json[in_key].clone()).unwrap();
        let expected: Vec<f64> = serde_json::from_value(ref_json[out_key].clone()).unwrap();
        let mut proc2 = HermiteAdaaProcessor::new();
        for (i, (&x, &exp)) in input.iter().zip(expected.iter()).enumerate() {
            let actual = proc2.process_adaa2(&table, x);
            assert_close_abs(actual, exp, TOL_ABS, &format!("{name}[{i}]"));
            max_err = max_err.max((actual - exp).abs());
        }
    }

    for (name, in_key, out_key) in [
        ("near_equal_adaa1", "near_equal_in", "near_equal_adaa1_out"),
        ("sine_adaa1", "sine_in", "sine_adaa1_out"),
    ] {
        let input: Vec<f64> = serde_json::from_value(ref_json[in_key].clone()).unwrap();
        let expected: Vec<f64> = serde_json::from_value(ref_json[out_key].clone()).unwrap();
        let mut proc1 = HermiteAdaaProcessor::new();
        for (i, (&x, &exp)) in input.iter().zip(expected.iter()).enumerate() {
            let actual = proc1.process_adaa1(&table, x);
            assert_close_abs(actual, exp, TOL_ABS, &format!("{name}[{i}]"));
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
