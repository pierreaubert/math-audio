//! Wolfram cross-check: continuous-area Gauss-Legendre polynomial exactness,
//! custom importance weighting, Uniform CVaR, and truncated-Gaussian variance.
//!
//! Oracle: `wolfram/opt_continuous_area_cvar.wls`.

use std::sync::Arc;

use math_audio_optimisation::{AreaScalarisation, Prior, Quadrature, try_evaluate_area_loss};
use math_qa::{NormalizedErrors, assert_finite_close, reference, rel_error};

const CASE: &str = "opt_continuous_area_cvar";
const CASE_ID: &str = "math-qa.opt-continuous-area-cvar.v1";

#[test]
fn wolfram_opt_continuous_area_cvar() {
    let Some(ref_json) = reference(CASE, "opt_continuous_area_cvar.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let mut errors = NormalizedErrors::try_new(CASE_ID).expect("valid manifest case");

    // 1. 2-D Gauss-Legendre exactness on degree-4 polynomial over [0, 2] x [-1, 3].
    let gl_2d_expected = ref_json["gl_2d_exact"].as_f64().unwrap();
    let gl_2d_tol = ref_json["gl_2d_tolerance"].as_f64().unwrap();
    let prior_2d = Prior::Uniform {
        bounds: [(0.0, 2.0), (-1.0, 3.0)],
    };
    let quad_2d = Quadrature::GaussLegendre { points_per_axis: 4 };
    let loss_2d = |_params: &[f64], p: [f64; 2]| -> f64 {
        let (x, y) = (p[0], p[1]);
        x.powi(4) * y.powi(2) + 3.0 * x.powi(2) * y - 2.0 * x + 5.0 * y.powi(4) + 1.0
    };
    let gl_2d_actual = try_evaluate_area_loss(
        &loss_2d,
        &[],
        &prior_2d,
        &quad_2d,
        AreaScalarisation::ExpectedValue,
    )
    .expect("2D GL should succeed");
    assert_finite_close(gl_2d_actual, gl_2d_expected, gl_2d_tol, "gl_2d");
    errors.record("gl_2d", rel_error(gl_2d_actual, gl_2d_expected));

    // 2. 3-D Gauss-Legendre exactness over [-1, 1] x [0, 1] x [1, 3].
    let gl_3d_expected = ref_json["gl_3d_exact"].as_f64().unwrap();
    let gl_3d_tol = ref_json["gl_3d_tolerance"].as_f64().unwrap();
    let prior_3d = Prior::Uniform {
        bounds: [(-1.0, 1.0), (0.0, 1.0), (1.0, 3.0)],
    };
    let quad_3d = Quadrature::GaussLegendre { points_per_axis: 3 };
    let loss_3d = |_params: &[f64], p: [f64; 3]| -> f64 {
        let (x, y, z) = (p[0], p[1], p[2]);
        x.powi(4) + 2.0 * y.powi(3) * z.powi(2) - 4.0 * x.powi(2) * z + 7.0
    };
    let gl_3d_actual = try_evaluate_area_loss(
        &loss_3d,
        &[],
        &prior_3d,
        &quad_3d,
        AreaScalarisation::ExpectedValue,
    )
    .expect("3D GL should succeed");
    assert_finite_close(gl_3d_actual, gl_3d_expected, gl_3d_tol, "gl_3d");
    errors.record("gl_3d", rel_error(gl_3d_actual, gl_3d_expected));

    // 3. 1-D Custom prior density 3 x^2 on [0, 1] with loss x^2.
    let gl_custom_expected = ref_json["gl_custom_exact"].as_f64().unwrap();
    let gl_custom_tol = ref_json["gl_custom_tolerance"].as_f64().unwrap();
    let prior_custom = Prior::Custom {
        bounds: [(0.0, 1.0)],
        density: Arc::new(|p: [f64; 1]| 3.0 * p[0] * p[0]),
    };
    let quad_custom = Quadrature::GaussLegendre { points_per_axis: 3 };
    let loss_custom = |_params: &[f64], p: [f64; 1]| -> f64 { p[0] * p[0] };
    let gl_custom_actual = try_evaluate_area_loss(
        &loss_custom,
        &[],
        &prior_custom,
        &quad_custom,
        AreaScalarisation::ExpectedValue,
    )
    .expect("custom GL should succeed");
    assert_finite_close(
        gl_custom_actual,
        gl_custom_expected,
        gl_custom_tol,
        "gl_custom",
    );
    errors.record("gl_custom", rel_error(gl_custom_actual, gl_custom_expected));

    // 4. Analytical CVaR_alpha(U) = 1 - alpha/2 for U ~ Uniform(0, 1).
    let cvar_alphas: Vec<f64> = serde_json::from_value(ref_json["cvar_alphas"].clone()).unwrap();
    let cvar_expected: Vec<f64> =
        serde_json::from_value(ref_json["cvar_uniform_exact"].clone()).unwrap();
    let cvar_tol = ref_json["cvar_uniform_tolerance"].as_f64().unwrap();
    let prior_u = Prior::Uniform {
        bounds: [(0.0, 1.0)],
    };
    let quad_sobol = Quadrature::Sobol {
        num_points: 4096,
        seed: 42,
    };
    let loss_u = |_params: &[f64], p: [f64; 1]| -> f64 { p[0] };
    for (&alpha, &expected) in cvar_alphas.iter().zip(cvar_expected.iter()) {
        let actual = try_evaluate_area_loss(
            &loss_u,
            &[],
            &prior_u,
            &quad_sobol,
            AreaScalarisation::Cvar { alpha },
        )
        .expect("CVaR should succeed");
        assert_finite_close(actual, expected, cvar_tol, &format!("cvar alpha={alpha}"));
        errors.record("cvar_uniform", rel_error(actual, expected));
    }

    // 5. Truncated Gaussian variance via Sobol inverse-CDF quadrature.
    let mean = ref_json["trunc_gaussian_mean"].as_f64().unwrap();
    let var_in = ref_json["trunc_gaussian_var_input"].as_f64().unwrap();
    let k = ref_json["trunc_gaussian_k"].as_f64().unwrap();
    let trunc_expected = ref_json["trunc_gaussian_exact_var"].as_f64().unwrap();
    let trunc_tol = ref_json["trunc_gaussian_tolerance"].as_f64().unwrap();
    let prior_g = Prior::Gaussian {
        mean: [mean],
        cov_diag: [var_in],
        truncation_sigmas: k,
    };
    let loss_var = |_params: &[f64], p: [f64; 1]| -> f64 { (p[0] - mean).powi(2) };
    let trunc_actual = try_evaluate_area_loss(
        &loss_var,
        &[],
        &prior_g,
        &quad_sobol,
        AreaScalarisation::ExpectedValue,
    )
    .expect("truncated Gaussian expected value should succeed");
    assert_finite_close(trunc_actual, trunc_expected, trunc_tol, "trunc_gaussian");
    errors.record("trunc_gaussian", rel_error(trunc_actual, trunc_expected));

    errors.emit(CASE_ID, &ref_json);
}
