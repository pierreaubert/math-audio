//! Wolfram cross-check: 2-D and 3-D Pareto hypervolume convergence for
//! `bayesian_multi_objective` (qEHVI) against analytical continuous integrals
//! and exact 3-D inclusion-exclusion box decompositions.
//!
//! Oracle: `wolfram/opt_ehvi_hypervolume.wls`.

use math_audio_optimisation::{BayesOptConfig, bayesian_multi_objective};
use math_qa::{NormalizedErrors, assert_finite_close, reference, rel_error};
use ndarray::Array1;

const CASE: &str = "opt_ehvi_hypervolume";
const CASE_ID: &str = "math-qa.opt-ehvi-hypervolume.v1";

#[test]
fn wolfram_opt_ehvi_hypervolume() {
    let Some(ref_json) = reference(CASE, "opt_ehvi_hypervolume.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let mut errors = NormalizedErrors::try_new(CASE_ID).expect("valid manifest case");

    // Helper closures inside #[test] (exact 2-D sweep and exact 3-D slice hypervolume).
    let hv_2d = |front: &[Vec<f64>], r: &[f64]| -> f64 {
        let mut pts: Vec<(f64, f64)> = front
            .iter()
            .filter(|p| p[0] < r[0] && p[1] < r[1])
            .map(|p| (p[0], p[1]))
            .collect();
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut vol = 0.0_f64;
        let mut prev_y = r[1];
        for (x, y) in pts {
            if y < prev_y {
                vol += (r[0] - x) * (prev_y - y);
                prev_y = y;
            }
        }
        vol
    };

    let hv_3d = |front: &[Vec<f64>], r: &[f64]| -> f64 {
        let mut pts: Vec<(f64, f64, f64)> = front
            .iter()
            .filter(|p| p[0] < r[0] && p[1] < r[1] && p[2] < r[2])
            .map(|p| (p[0], p[1], p[2]))
            .collect();
        if pts.is_empty() {
            return 0.0;
        }
        // Exact z-slice decomposition: sort unique z levels ascending, integrate 2-D HV over z slices.
        pts.sort_by(|a, b| a.2.total_cmp(&b.2));
        let mut z_levels: Vec<f64> = pts.iter().map(|p| p.2).collect();
        z_levels.push(r[2]);
        let mut vol = 0.0_f64;
        for w in z_levels.windows(2) {
            let dz = w[1] - w[0];
            if dz <= 0.0 {
                continue;
            }
            let active_2d: Vec<Vec<f64>> = pts
                .iter()
                .filter(|p| p.2 <= w[0])
                .map(|p| vec![p.0, p.1])
                .collect();
            vol += dz * hv_2d(&active_2d, &[r[0], r[1]]);
        }
        vol
    };

    // 1. Exact 3-D discrete box-decomposition hypervolume cross-check vs inclusion-exclusion.
    let pts_3d: Vec<Vec<f64>> =
        serde_json::from_value(ref_json["discrete_3d_points"].clone()).unwrap();
    let ref_3d: Vec<f64> = serde_json::from_value(ref_json["ref_3d"].clone()).unwrap();
    let discrete_expected = ref_json["discrete_3d_hv_exact"].as_f64().unwrap();
    let discrete_tol = ref_json["discrete_3d_tolerance"].as_f64().unwrap();
    let discrete_actual = hv_3d(&pts_3d, &ref_3d);
    assert_finite_close(
        discrete_actual,
        discrete_expected,
        discrete_tol,
        "discrete_3d_hv",
    );
    errors.record("discrete_3d", rel_error(discrete_actual, discrete_expected));

    // 2. 2-D convex Schaffer front: f1(x) = x^2, f2(x) = (1 - x)^2 on [0, 1], exact HV = 5/6.
    let ref_2d: Vec<f64> = serde_json::from_value(ref_json["ref_2d"].clone()).unwrap();
    let hv_2d_exact = ref_json["hv_2d_continuous_exact"].as_f64().unwrap();
    let hv_2d_tol = ref_json["hv_2d_gap_tolerance"].as_f64().unwrap();
    let f2d = |x: &Array1<f64>| -> Vec<f64> { vec![x[0].powi(2), (1.0 - x[0]).powi(2)] };
    let cfg_2d = BayesOptConfig {
        bounds: vec![(0.0, 1.0)],
        initial_samples: 6,
        batch_size: 2,
        maxeval: 28,
        candidate_pool_size: 64,
        seed: Some(7),
        ..Default::default()
    };
    let report_2d = bayesian_multi_objective(&f2d, cfg_2d).expect("2D qEHVI should succeed");
    assert!(report_2d.pareto_front.len() >= 8);
    let front_2d: Vec<Vec<f64>> = report_2d
        .pareto_front
        .iter()
        .map(|s| s.objectives.clone())
        .collect();
    let hv_2d_actual = hv_2d(&front_2d, &ref_2d);
    assert!(
        hv_2d_actual <= hv_2d_exact + 1e-12,
        "discrete 2-D HV ({hv_2d_actual}) cannot exceed continuous exact ({hv_2d_exact})"
    );
    let gap_2d = rel_error(hv_2d_actual, hv_2d_exact);
    assert_finite_close(hv_2d_actual, hv_2d_exact, hv_2d_tol, "hv_2d_schaffer");
    errors.record("hv_2d_gap", gap_2d);

    // 3. 3-D unit-simplex Pareto front: f1 + f2 + f3 = 1 on [0, 1]^2, exact HV = 5/6.
    let hv_3d_exact = ref_json["hv_3d_continuous_exact"].as_f64().unwrap();
    let hv_3d_tol = ref_json["hv_3d_gap_tolerance"].as_f64().unwrap();
    let f3d = |x: &Array1<f64>| -> Vec<f64> {
        let a = std::f64::consts::FRAC_PI_2 * x[0];
        let b = std::f64::consts::FRAC_PI_2 * x[1];
        let ca2 = a.cos().powi(2);
        vec![
            ca2 * b.cos().powi(2),
            ca2 * b.sin().powi(2),
            a.sin().powi(2),
        ]
    };
    let cfg_3d = BayesOptConfig {
        bounds: vec![(0.0, 1.0), (0.0, 1.0)],
        initial_samples: 8,
        batch_size: 2,
        maxeval: 30,
        candidate_pool_size: 64,
        seed: Some(11),
        ..Default::default()
    };
    let report_3d = bayesian_multi_objective(&f3d, cfg_3d).expect("3D qEHVI should succeed");
    assert!(report_3d.pareto_front.len() >= 10);
    let front_3d: Vec<Vec<f64>> = report_3d
        .pareto_front
        .iter()
        .map(|s| s.objectives.clone())
        .collect();
    let hv_3d_actual = hv_3d(&front_3d, &ref_3d);
    assert!(
        hv_3d_actual <= hv_3d_exact + 1e-12,
        "discrete 3-D HV ({hv_3d_actual}) cannot exceed continuous exact ({hv_3d_exact})"
    );
    let gap_3d = rel_error(hv_3d_actual, hv_3d_exact);
    assert_finite_close(hv_3d_actual, hv_3d_exact, hv_3d_tol, "hv_3d_simplex");
    errors.record("hv_3d_gap", gap_3d);

    errors.emit(CASE_ID, &ref_json);
}
