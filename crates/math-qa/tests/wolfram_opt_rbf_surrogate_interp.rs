//! Wolfram cross-check: RBF augmented saddle-point interpolation and affine
//! polynomial tail reproduction for Cubic, Gaussian, and Multiquadric kernels.
//!
//! Oracle: `wolfram/opt_rbf_surrogate_interp.wls`.

use math_audio_optimisation::{RbfKind, RbfSurrogate};
use math_qa::{NormalizedErrors, assert_finite_close, reference, rel_error};
use ndarray::Array1;

const CASE: &str = "opt_rbf_surrogate_interp";
const CASE_ID: &str = "math-qa.opt-rbf-surrogate-interp.v1";

#[test]
fn wolfram_opt_rbf_surrogate_interp() {
    let Some(ref_json) = reference(CASE, "opt_rbf_surrogate_interp.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let raw_centers: Vec<Vec<f64>> = serde_json::from_value(ref_json["centers"].clone()).unwrap();
    let raw_probes: Vec<Vec<f64>> = serde_json::from_value(ref_json["probes"].clone()).unwrap();
    let centers: Vec<Array1<f64>> = raw_centers.into_iter().map(Array1::from).collect();
    let probes: Vec<Array1<f64>> = raw_probes.into_iter().map(Array1::from).collect();

    let affine_ys: Vec<f64> = serde_json::from_value(ref_json["affine_ys"].clone()).unwrap();
    let affine_expected: Vec<f64> =
        serde_json::from_value(ref_json["affine_probe_exact"].clone()).unwrap();
    let affine_tol = ref_json["affine_tolerance"].as_f64().unwrap();

    let nonlin_ys: Vec<f64> = serde_json::from_value(ref_json["nonlinear_ys"].clone()).unwrap();
    let saddle_tol = ref_json["saddle_tolerance"].as_f64().unwrap();

    let mut errors = NormalizedErrors::try_new(CASE_ID).expect("valid manifest case");

    let kinds = [
        (RbfKind::Cubic, "cubic", "cubic_probe_exact"),
        (RbfKind::Gaussian, "gaussian", "gaussian_probe_exact"),
        (
            RbfKind::Multiquadric,
            "multiquadric",
            "multiquadric_probe_exact",
        ),
    ];

    for (kind, label, key) in kinds {
        // Part A: exact affine tail reproduction across all kernels.
        let affine_model =
            RbfSurrogate::fit(&centers, &affine_ys, kind).expect("affine RBF fit should succeed");
        let affine_preds = affine_model.predict_many(&probes);
        for (idx, (&actual, &expected)) in
            affine_preds.iter().zip(affine_expected.iter()).enumerate()
        {
            assert_finite_close(
                actual,
                expected,
                affine_tol,
                &format!("affine {label} probe[{idx}]"),
            );
            errors.record("affine", rel_error(actual, expected));
        }

        // Part B: augmented saddle-point interpolation on nonlinear data.
        let nonlin_model = RbfSurrogate::fit(&centers, &nonlin_ys, kind)
            .expect("nonlinear RBF fit should succeed");
        // Verify training centers are interpolated within saddle tolerance.
        for (idx, (c, &y)) in centers.iter().zip(nonlin_ys.iter()).enumerate() {
            let actual = nonlin_model.predict(c);
            assert_finite_close(
                actual,
                y,
                saddle_tol,
                &format!("interp {label} center[{idx}]"),
            );
            errors.record("saddle", rel_error(actual, y));
        }
        // Verify probe predictions match exact CAS saddle-point solution.
        let expected_preds: Vec<f64> = serde_json::from_value(ref_json[key].clone()).unwrap();
        let actual_preds = nonlin_model.predict_many(&probes);
        for (idx, (&actual, &expected)) in
            actual_preds.iter().zip(expected_preds.iter()).enumerate()
        {
            assert_finite_close(
                actual,
                expected,
                saddle_tol,
                &format!("saddle {label} probe[{idx}]"),
            );
            errors.record("saddle", rel_error(actual, expected));
        }
    }

    errors.emit(CASE_ID, &ref_json);
}
