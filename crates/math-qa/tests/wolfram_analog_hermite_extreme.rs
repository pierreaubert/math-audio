//! Wolfram cross-check: `HermiteAdaaProcessor` (`process_adaa1`,
//! `process_adaa2`) on huge out-of-range finite inputs (`1e200 -> 0.0`) and
//! boundary-straddling inputs (`10.0 -> 0.0 -> -10.0`).

use math_audio_analog::hermite_lut::{HermiteAdaaProcessor, HermiteAdaaTable};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference, rel_error};

const CASE: &str = "analog_hermite_extreme";
const CASE_ID: &str = "math-qa.analog-hermite-extreme.v1";
const TOL_REL: f64 = 1e-5;

#[test]
fn wolfram_analog_hermite_extreme() {
    let Some(ref_json) = reference(CASE, "analog_hermite_extreme.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let table = HermiteAdaaTable::build(-6.0, 6.0, 512, f64::tanh, |x| 1.0 / x.cosh().powi(2));
    let mut max_rel_err = 0.0_f64;

    for (name, in_key, out_key, is_adaa2) in [
        ("huge_adaa1", "huge_in", "huge_adaa1_out", false),
        ("huge_adaa2", "huge_in", "huge_adaa2_out", true),
        ("straddle_adaa1", "straddle_in", "straddle_adaa1_out", false),
        ("straddle_adaa2", "straddle_in", "straddle_adaa2_out", true),
    ] {
        let input: Vec<f64> = serde_json::from_value(ref_json[in_key].clone()).unwrap();
        let expected: Vec<f64> = serde_json::from_value(ref_json[out_key].clone()).unwrap();
        let mut proc = HermiteAdaaProcessor::new();
        for (i, (&x, &exp)) in input.iter().zip(expected.iter()).enumerate() {
            let actual = if is_adaa2 {
                proc.process_adaa2(&table, x)
            } else {
                proc.process_adaa1(&table, x)
            };
            assert!(
                actual.is_finite(),
                "{name}[{i}] produced non-finite {actual}"
            );
            if exp.abs() < 1e-12 {
                assert_close_abs(actual, exp, 1e-7, &format!("{name}[{i}]"));
                max_rel_err = max_rel_err.max((actual - exp).abs());
            } else {
                let err = rel_error(actual, exp);
                assert!(
                    err <= TOL_REL,
                    "{name}[{i}]: actual={actual:e} expected={exp:e} rel_err={err:e} tol={TOL_REL:e}"
                );
                max_rel_err = max_rel_err.max(err);
            }
        }
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_relative_error".to_string(),
        unit: "ratio".to_string(),
        error: max_rel_err,
        tolerance: TOL_REL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
