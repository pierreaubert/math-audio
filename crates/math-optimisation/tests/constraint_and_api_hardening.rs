//! Regression tests for single-pass `NonlinearConstraintHelper` evaluation,
//! non-panicking solver/utility APIs, and deterministic sequential-vs-parallel
//! replay across stochastic solvers.

use math_audio_optimisation::bayesian::{BayesOptConfig, bayesian_optimization};
use math_audio_optimisation::cmaes::{CmaEsConfig, cma_es};
use math_audio_optimisation::{
    DEConfigBuilder, NonlinearConstraintHelper, ParallelConfig, Strategy, differential_evolution,
};
use ndarray::{Array1, array};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

// ---------------------------------------------------------------------------
// T003: Single-pass vector constraint evaluation & short/NaN safety
// ---------------------------------------------------------------------------

#[test]
fn nonlinear_constraint_helper_evaluates_vector_closure_once_per_candidate() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cl = calls.clone();
    let helper = NonlinearConstraintHelper {
        fun: Arc::new(move |x: &Array1<f64>| {
            calls_cl.fetch_add(1, Ordering::SeqCst);
            array![x[0] + x[1], x[0] - x[1], x[0] * x[0] + x[1] * x[1]]
        }),
        lb: array![-1.0, -2.0, 0.5],
        ub: array![1.0, 2.0, 0.5], // two 2-sided ineqs (4 closures) + 1 eq (1 closure) = 5 closures
    };
    let mut cfg = DEConfigBuilder::new().build().expect("valid defaults");
    helper.apply_to(&mut cfg, 10.0, 25.0);

    let pt = array![0.3, 0.4];
    for (f, _w) in &cfg.penalty_ineq {
        let _ = f(&pt);
    }
    for (h, _w) in &cfg.penalty_eq {
        let _ = h(&pt);
    }

    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "m-component vector constraint must be invoked at most once per candidate evaluation"
    );
}

#[test]
fn nonlinear_constraint_helper_handles_short_and_nan_outputs_without_panicking() {
    // Returns only 1 element even though lb/ub have length 3.
    let short_helper = NonlinearConstraintHelper {
        fun: Arc::new(|_x: &Array1<f64>| array![0.0]),
        lb: array![-1.0, -1.0, 0.0],
        ub: array![1.0, 1.0, 0.0],
    };
    let mut cfg = DEConfigBuilder::new().build().expect("valid defaults");
    short_helper.apply_to(&mut cfg, 10.0, 10.0);

    let pt = array![0.2, 0.3];
    let mut saw_infinite = false;
    for (f, _w) in &cfg.penalty_ineq {
        let v = f(&pt);
        if v.is_infinite() && v.is_sign_positive() {
            saw_infinite = true;
        }
    }
    for (h, _w) in &cfg.penalty_eq {
        let v = h(&pt);
        if v.is_infinite() && v.is_sign_positive() {
            saw_infinite = true;
        }
    }
    assert!(
        saw_infinite,
        "short vector constraint output must produce +Inf penalty without panicking"
    );

    // NaN output must map to +Inf (infeasible), never NaN
    let nan_helper = NonlinearConstraintHelper {
        fun: Arc::new(|_x: &Array1<f64>| array![f64::NAN]),
        lb: array![-1.0],
        ub: array![1.0],
    };
    let mut nan_cfg = DEConfigBuilder::new().build().expect("valid defaults");
    nan_helper.apply_to(&mut nan_cfg, 10.0, 10.0);
    for (f, _w) in &nan_cfg.penalty_ineq {
        let v = f(&pt);
        assert!(
            v.is_infinite() && v.is_sign_positive(),
            "NaN constraint output must map to +Inf, got {v}"
        );
    }
}

#[test]
fn seeded_sequential_and_parallel_runs_match_bit_for_bit() {
    let sphere = |x: &Array1<f64>| x.iter().map(|v| (v - 0.3).powi(2)).sum::<f64>();
    let bounds = vec![(-3.0, 3.0); 3];

    // DE (Best1Bin)
    let de_seq = differential_evolution(
        &sphere,
        &bounds,
        DEConfigBuilder::new()
            .strategy(Strategy::Best1Bin)
            .popsize(6)
            .maxiter(12)
            .seed(12345)
            .parallel(ParallelConfig {
                enabled: false,
                ..Default::default()
            })
            .build()
            .expect("valid DE seq config"),
    )
    .expect("DE seq");
    let de_par = differential_evolution(
        &sphere,
        &bounds,
        DEConfigBuilder::new()
            .strategy(Strategy::Best1Bin)
            .popsize(6)
            .maxiter(12)
            .seed(12345)
            .parallel(ParallelConfig {
                enabled: true,
                num_threads: Some(2),
            })
            .build()
            .expect("valid DE par config"),
    )
    .expect("DE par");
    assert_eq!(de_seq.nfev, de_par.nfev);
    assert_eq!(de_seq.fun.to_bits(), de_par.fun.to_bits());
    for (a, b) in de_seq.x.iter().zip(de_par.x.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // CMA-ES
    let cma_seq = cma_es(
        &sphere,
        CmaEsConfig {
            bounds: bounds.clone(),
            maxeval: 120,
            seed: Some(987),
            parallel: ParallelConfig {
                enabled: false,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .expect("CMA-ES seq");
    let cma_par = cma_es(
        &sphere,
        CmaEsConfig {
            bounds: bounds.clone(),
            maxeval: 120,
            seed: Some(987),
            parallel: ParallelConfig {
                enabled: true,
                num_threads: Some(2),
            },
            ..Default::default()
        },
    )
    .expect("CMA-ES par");
    assert_eq!(cma_seq.nfev, cma_par.nfev);
    assert_eq!(cma_seq.fun.to_bits(), cma_par.fun.to_bits());
    for (a, b) in cma_seq.x.iter().zip(cma_par.x.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // Bayesian Optimization
    let bo_seq = bayesian_optimization(
        &sphere,
        BayesOptConfig {
            bounds: vec![(-2.0, 2.0); 2],
            initial_samples: 6,
            batch_size: 4,
            maxeval: 14,
            candidate_pool_size: 32,
            seed: Some(55),
            parallel: ParallelConfig {
                enabled: false,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .expect("BO seq");
    let bo_par = bayesian_optimization(
        &sphere,
        BayesOptConfig {
            bounds: vec![(-2.0, 2.0); 2],
            initial_samples: 6,
            batch_size: 4,
            maxeval: 14,
            candidate_pool_size: 32,
            seed: Some(55),
            parallel: ParallelConfig {
                enabled: true,
                num_threads: Some(2),
            },
            ..Default::default()
        },
    )
    .expect("BO par");
    assert_eq!(bo_seq.nfev, bo_par.nfev);
    assert_eq!(bo_seq.fun.to_bits(), bo_par.fun.to_bits());
    for (a, b) in bo_seq.x.iter().zip(bo_par.x.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn fallible_builders_and_solvers_return_err_without_panicking() {
    use math_audio_optimisation::{
        AreaScalarisation, DifferentialEvolution, LMConfigBuilder, Prior, Quadrature,
        evaluate_area_loss, try_evaluate_area_loss,
    };

    // LMConfigBuilder::try_build returns Err when x0 is missing or maxeval == 0.
    assert!(LMConfigBuilder::new().try_build().is_err());
    assert!(
        LMConfigBuilder::new()
            .x0(array![0.0])
            .maxeval(0)
            .try_build()
            .is_err()
    );
    assert!(
        LMConfigBuilder::new()
            .x0(array![f64::NAN])
            .try_build()
            .is_err()
    );
    let ok_lm = LMConfigBuilder::new()
        .x0(array![0.0, 1.0])
        .maxeval(10)
        .try_build();
    assert!(ok_lm.is_ok());

    // DifferentialEvolution::try_solve returns Err on underfunded maxeval,
    // and solve() returns a failure report without panicking.
    let sphere = |x: &Array1<f64>| x.iter().map(|v| v * v).sum::<f64>();
    let mut de = DifferentialEvolution::new(&sphere, array![-2.0, -2.0], array![2.0, 2.0])
        .expect("valid bounds");
    de.config_mut().maxeval = Some(1);
    assert!(de.try_solve().is_err());
    let fail_report = de.solve();
    assert!(!fail_report.success);
    assert_eq!(fail_report.nfev, 0);

    // evaluate_area_loss returns +Inf instead of panicking on invalid quadrature/scalarisation.
    let prior = Prior::Uniform {
        bounds: [(0.0, 1.0)],
    };
    let bad_quad = Quadrature::Sobol {
        num_points: 0,
        seed: 1,
    };
    let loss = |_params: &[f64], p: [f64; 1]| p[0] * p[0];
    assert!(
        try_evaluate_area_loss(
            &loss,
            &[0.0],
            &prior,
            &bad_quad,
            AreaScalarisation::ExpectedValue
        )
        .is_err()
    );
    let fallback = evaluate_area_loss(
        &loss,
        &[0.0],
        &prior,
        &bad_quad,
        AreaScalarisation::ExpectedValue,
    );
    assert!(fallback.is_infinite() && fallback.is_sign_positive());
}

#[test]
fn continuous_area_custom_gaussian_and_validation_branches() {
    use math_audio_optimisation::{
        AreaScalarisation, Prior, Quadrature, build_quadrature_points, try_evaluate_area_loss,
    };

    let uniform: Prior<1> = Prior::Uniform {
        bounds: [(0.0, 2.0)],
    };
    let gaussian: Prior<1> = Prior::Gaussian {
        mean: [0.5],
        cov_diag: [0.25],
        truncation_sigmas: 3.0,
    };
    let custom: Prior<1> = Prior::Custom {
        bounds: [(0.0, 2.0)],
        density: Arc::new(|p: [f64; 1]| 1.0 + p[0]),
    };
    let zero_custom: Prior<1> = Prior::Custom {
        bounds: [(0.0, 2.0)],
        density: Arc::new(|_p: [f64; 1]| 0.0),
    };

    // Exercise Debug impls on all Prior variants
    assert!(format!("{uniform:?}").contains("Uniform"));
    assert!(format!("{gaussian:?}").contains("Gaussian"));
    assert!(format!("{custom:?}").contains("Custom"));

    // Custom prior across Sobol, LHS, and GaussLegendre
    let loss = |_params: &[f64], p: [f64; 1]| p[0];
    let gl = Quadrature::GaussLegendre { points_per_axis: 3 };
    let v_gl = try_evaluate_area_loss(&loss, &[], &custom, &gl, AreaScalarisation::ExpectedValue)
        .expect("custom GL");
    assert!(v_gl > 1.0 && v_gl < 2.0);
    let lhs = Quadrature::LatinHypercube {
        num_points: 16,
        seed: 3,
    };
    let v_lhs = try_evaluate_area_loss(&loss, &[], &custom, &lhs, AreaScalarisation::ExpectedValue)
        .expect("custom LHS");
    assert!(v_lhs.is_finite());

    // Error branches
    assert!(build_quadrature_points(&zero_custom, &gl).is_err());
    assert!(build_quadrature_points(&gaussian, &gl).is_err());
    assert!(
        build_quadrature_points(
            &uniform,
            &Quadrature::LatinHypercube {
                num_points: 0,
                seed: 1,
            },
        )
        .is_err()
    );
    assert!(
        build_quadrature_points(&uniform, &Quadrature::GaussLegendre { points_per_axis: 0 })
            .is_err()
    );
    assert!(
        try_evaluate_area_loss(
            &loss,
            &[],
            &uniform,
            &gl,
            AreaScalarisation::Cvar { alpha: 0.0 }
        )
        .is_err()
    );
    assert!(
        try_evaluate_area_loss(
            &loss,
            &[],
            &uniform,
            &gl,
            AreaScalarisation::Cvar { alpha: 1.5 }
        )
        .is_err()
    );
    let bad_gauss_trunc: Prior<1> = Prior::Gaussian {
        mean: [0.0],
        cov_diag: [1.0],
        truncation_sigmas: 0.0,
    };
    assert!(bad_gauss_trunc.validate().is_err());
    let bad_gauss_var: Prior<1> = Prior::Gaussian {
        mean: [0.0],
        cov_diag: [-0.1],
        truncation_sigmas: 3.0,
    };
    assert!(bad_gauss_var.validate().is_err());
}

#[test]
fn recorder_and_surrogate_edge_branches() {
    use math_audio_optimisation::{OptimizationRecorder, RbfKind, RbfSurrogate};

    let tmp_dir = std::env::temp_dir().join("math_optimisation_recorder_t011_test");
    let dir_str = tmp_dir.to_string_lossy().to_string();
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let recorder = OptimizationRecorder::with_output_dir("sphere_t011".into(), dir_str.clone());
    recorder.set_generation(1);
    recorder.record_evaluation(&array![1.0, 2.0], 5.0);
    recorder.record_evaluation(&array![0.5, 0.5], 0.5);
    recorder.record_evaluation(&array![2.0, 2.0], 8.0);

    assert_eq!(recorder.num_iterations(), 3);
    assert!(recorder.get_records().is_empty());
    let (evals, best, blocks) = recorder.get_stats();
    assert_eq!(evals, 3);
    assert_eq!(best, Some(0.5));
    assert_eq!(blocks, 0);
    assert_eq!(recorder.get_best_solution(), Some((Vec::new(), 0.5)));

    let csv = recorder.save_to_csv(&dir_str).expect("save_to_csv");
    assert!(csv.contains("sphere_t011"));

    recorder.clear();
    assert_eq!(recorder.num_iterations(), 0);
    assert_eq!(recorder.get_best_solution(), None);

    // Run DE with recorder callback into temp dir
    let sphere = |x: &Array1<f64>| x.iter().map(|v| v * v).sum::<f64>();
    let cfg = DEConfigBuilder::new()
        .maxiter(4)
        .popsize(4)
        .seed(11)
        .callback(recorder.create_callback())
        .build()
        .expect("valid config");
    let rep = differential_evolution(
        &|x: &Array1<f64>| {
            let v = sphere(x);
            recorder.record_evaluation(x, v);
            v
        },
        &[(-2.0, 2.0); 2],
        cfg,
    )
    .expect("recorded DE should succeed");
    assert!(rep.nfev > 0);
    assert!(!recorder.finalize().expect("finalize").is_empty());
    let _ = std::fs::remove_dir_all(&tmp_dir);

    // Exercise CmaEsReport Debug impl
    let cma_rep = cma_es(
        &sphere,
        CmaEsConfig {
            bounds: vec![(-2.0, 2.0); 2],
            maxeval: 10,
            seed: Some(7),
            ..Default::default()
        },
    )
    .expect("cma_es");
    assert!(format!("{cma_rep:?}").contains("CmaEsReport"));

    // Exercise RbfSurrogate across all kernels including fit_auto
    let xs = vec![
        array![0.0, 0.0],
        array![1.0, 0.0],
        array![0.0, 1.0],
        array![1.0, 1.0],
        array![0.5, 0.5],
    ];
    let ys: Vec<f64> = xs.iter().map(sphere).collect();
    for kind in [RbfKind::Cubic, RbfKind::Gaussian, RbfKind::Multiquadric] {
        let model = RbfSurrogate::fit(&xs, &ys, kind).expect("RbfSurrogate fit");
        let pred = model.predict(&array![0.5, 0.5]);
        assert!(pred.is_finite());
    }
}
