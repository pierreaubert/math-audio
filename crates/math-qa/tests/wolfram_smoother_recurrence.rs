//! Wolfram cross-check: one-pole smoother recurrence.
//!
//! Oracle: `wolfram/smoother_recurrence.wls`
//! (`target + coeff^n (current - target)`, identity at n = 0).
//! Tolerance 5e-6 absolute (f32 coefficient raised to n = 480).

use math_audio_dsp::smoothing::Smoother;
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "smoother_recurrence";
const CASE_ID: &str = "math-qa.smoother-recurrence.v1";
const TOL: f64 = 5e-6;

#[test]
fn wolfram_smoother_recurrence() {
    let Some(ref_json) = reference(CASE, "smoother_recurrence.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let values = ref_json["values"].clone();

    let mut max_err = 0.0f64;
    for (key, n) in [("n0", 0usize), ("n1", 1), ("n10", 10), ("n480", 480)] {
        let mut smoother = Smoother::new(0.0, 10.0, 48_000.0_f64);
        smoother.set_target(1.0);
        let rust = f64::from(smoother.next_n(n));
        let expected: f64 = serde_json::from_value(values[key].clone()).unwrap();
        assert_close_abs(rust, expected, TOL, key);
        max_err = max_err.max((rust - expected).abs());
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
