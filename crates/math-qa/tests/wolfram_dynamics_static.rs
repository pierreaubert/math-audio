//! Wolfram cross-check: compressor/expander static curves.
//!
//! Oracle: `wolfram/dynamics_static.wls` (Giannoulis et al. static
//! curves: compressor `T + (in - T)/R`, downward expander
//! `T + R (in - T)`). Tolerance 1e-5 dB absolute (f32 core).

use math_audio_dsp::dynamics_core::{DynamicsCore, DynamicsMode};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "dynamics_static";
const CASE_ID: &str = "math-qa.dynamics-static.v1";
const TOL: f64 = 1e-5;
const THRESHOLD: f32 = -20.0;

#[test]
fn wolfram_dynamics_static() {
    let Some(ref_json) = reference(CASE, "dynamics_static.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let values = ref_json["values"].clone();

    let comp = DynamicsCore::new(DynamicsMode::Compress, 1, 48_000);
    let mut exp = DynamicsCore::new(DynamicsMode::Expand, 1, 48_000);
    exp.set_expand_params(3.0, 50.0, 40.0);

    let cases: [(&str, f32); 7] = [
        (
            "comp_r4_m8",
            comp.calculate_gain_reduction(-8.0, THRESHOLD, 4.0, 0.0),
        ),
        (
            "comp_r4_knee_m20",
            comp.calculate_gain_reduction(-20.0, THRESHOLD, 4.0, 6.0),
        ),
        (
            "exp_r2_m30",
            exp.calculate_gain_reduction(-30.0, THRESHOLD, 2.0, 0.0),
        ),
        (
            "exp_r4_m30",
            exp.calculate_gain_reduction(-30.0, THRESHOLD, 4.0, 0.0),
        ),
        (
            "exp_r4_m32",
            exp.calculate_gain_reduction(-32.0, THRESHOLD, 4.0, 0.0),
        ),
        (
            "exp_r4_knee_m20",
            exp.calculate_gain_reduction(-20.0, THRESHOLD, 4.0, 6.0),
        ),
        (
            "exp_r4_m80_capped",
            exp.calculate_gain_reduction(-80.0, THRESHOLD, 4.0, 0.0),
        ),
    ];
    let mut max_err = 0.0f64;
    for (key, rust) in cases {
        let expected: f64 = serde_json::from_value(values[key].clone()).unwrap();
        assert_close_abs(f64::from(rust), expected, TOL, key);
        max_err = max_err.max((f64::from(rust) - expected).abs());
    }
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
