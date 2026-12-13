//! Wolfram cross-check: optimisation test-function values.
//!
//! Oracle: `wolfram/test_functions.wls` (textbook closed forms).
//! Exact agreement expected; tolerance 1e-12 relative (1e-9 absolute
//! at the known zeros).

use math_audio_test_functions::{
    ackley, ackley_n2, binh_korn_constraint1, expanded_griewank_rosenbrock, katsuura, levy_n13,
    perm_d_beta, pinter, rastrigin, ridge, rosenbrock, sphere, xin_she_yang_n3, xin_she_yang_n4,
};
use math_qa::{
    QaResult, assert_close_abs, assert_finite_close, emit_result, provenance, reference,
};
use ndarray::Array1;

const CASE: &str = "test_functions";
const CASE_ID: &str = "math-qa.test-functions.v1";
const TOL_REL: f64 = 1e-12;
const TOL_ZERO_ABS: f64 = 1e-9;

#[test]
fn wolfram_test_functions() {
    let Some(ref_json) = reference(CASE, "test_functions.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let values: serde_json::Value = ref_json["values"].clone();

    let cases: [(&str, f64, Option<f64>); 25] = [
        (
            "sphere_123",
            sphere(&Array1::from(vec![1.0, 2.0, 3.0])),
            Some(14.0),
        ),
        (
            "rosenbrock_11",
            rosenbrock(&Array1::from(vec![1.0, 1.0])),
            Some(0.0),
        ),
        (
            "rosenbrock_m11",
            rosenbrock(&Array1::from(vec![-1.0, 1.0])),
            Some(4.0),
        ),
        (
            "rastrigin_half",
            rastrigin(&Array1::from(vec![0.5, -0.5])),
            Some(40.5),
        ),
        (
            "ackley_00",
            ackley(&Array1::from(vec![0.0, 0.0])),
            Some(0.0),
        ),
        (
            "ackley_11",
            ackley(&Array1::from(vec![1.0, 1.0])),
            Some(20.0 - 20.0 * (-0.2f64).exp()),
        ),
        (
            "katsuura_0",
            katsuura(&Array1::from(vec![0.0, 0.0])),
            Some(0.0),
        ),
        (
            "katsuura_asym",
            katsuura(&Array1::from(vec![0.15, -0.35])),
            None,
        ),
        (
            "pinter_0",
            pinter(&Array1::from(vec![0.0, 0.0, 0.0])),
            Some(0.0),
        ),
        (
            "pinter_asym",
            pinter(&Array1::from(vec![0.3, -0.7, 0.5])),
            None,
        ),
        (
            "xsy4_0",
            xin_she_yang_n4(&Array1::from(vec![0.0, 0.0])),
            Some(-1.0),
        ),
        (
            "xsy4_asym",
            xin_she_yang_n4(&Array1::from(vec![0.4, -0.6])),
            None,
        ),
        (
            "egr_11",
            expanded_griewank_rosenbrock(&Array1::from(vec![1.0, 1.0])),
            Some(0.0),
        ),
        (
            "egr_asym",
            expanded_griewank_rosenbrock(&Array1::from(vec![0.5, -0.25, 0.75])),
            None,
        ),
        (
            "binh_korn_c1",
            binh_korn_constraint1(&Array1::from(vec![2.0, 3.0])),
            Some(-7.0),
        ),
        (
            "ackley_n2_00",
            ackley_n2(&Array1::from(vec![0.0, 0.0])),
            Some(-200.0),
        ),
        (
            "ackley_n2_asym",
            ackley_n2(&Array1::from(vec![0.5, 0.25])),
            None,
        ),
        (
            "levy_n13_00",
            levy_n13(&Array1::from(vec![0.0, 0.0])),
            Some(2.0),
        ),
        (
            "levy_n13_asym",
            levy_n13(&Array1::from(vec![2.0, 0.5])),
            Some(2.25),
        ),
        (
            "xsy3_00",
            xin_she_yang_n3(&Array1::from(vec![0.0, 0.0])),
            Some(-1.0),
        ),
        (
            "xsy3_12",
            xin_she_yang_n3(&Array1::from(vec![1.0, 2.0])),
            None,
        ),
        (
            "perm_d_12",
            perm_d_beta(&Array1::from(vec![1.0, 2.0])),
            Some(0.0),
        ),
        (
            "perm_d_21",
            perm_d_beta(&Array1::from(vec![2.0, 1.0])),
            Some(1.328125),
        ),
        (
            "ridge_m50",
            ridge(&Array1::from(vec![-5.0, 0.0])),
            Some(-5.0),
        ),
        (
            "ridge_12",
            ridge(&Array1::from(vec![1.0, 2.0])),
            Some(201.0),
        ),
    ];
    let mut max_err: f64 = 0.0;
    for (key, rust, hand_opt) in cases {
        let expected: f64 = serde_json::from_value(values[key].clone()).unwrap();
        if let Some(hand) = hand_opt {
            assert_close_abs(expected, hand, TOL_ZERO_ABS, &format!("oracle {key}"));
        }
        if expected.abs() < 1e-12 {
            assert_close_abs(rust, expected, TOL_ZERO_ABS, key);
        } else {
            assert_finite_close(rust, expected, TOL_REL, key);
            max_err = max_err.max(math_qa::rel_error(rust, expected));
        }
    }
    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "nonzero_relative_error".to_string(),
        unit: "ratio".to_string(),
        error: max_err,
        tolerance: TOL_REL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
