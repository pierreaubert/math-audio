//! Regression and property tests for evaluation-budget enforcement,
//! non-finite (`NaN`/`±Inf`) resilience, active-bound finite differences,
//! wide-bound overflow safety, and degenerate-bound validation across all
//! eight solver families in `math-optimisation`.

use math_audio_optimisation::bayesian::{
    BayesAcquisition, BayesOptConfig, BayesOptConstraint, ConstrainedBayesOptConfig,
    bayesian_multi_objective, bayesian_optimization, constrained_bayesian_optimization,
};
use math_audio_optimisation::cmaes::{CmaEsConfig, CmaEsConstraint, cma_es};
use math_audio_optimisation::cobra::{CobraConfig, CobraConstraint, cobra};
use math_audio_optimisation::cobyla::{
    CobylaConfig, CobylaConstraint, CobylaRhoBegin, CobylaStopTols, cobyla, cobyla_with_termination,
};
use math_audio_optimisation::init_sobol::init_halton;
use math_audio_optimisation::isres::{IsresConfig, IsresConstraint, isres};
use math_audio_optimisation::nsga::{NsgaConfig, nsga2, nsga3};
use math_audio_optimisation::{
    DEConfigBuilder, DEError, LMConfigBuilder, LShadeConfig, PolishConfig, Strategy,
    differential_evolution, levenberg_marquardt,
};
use ndarray::{Array1, array};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

// ---------------------------------------------------------------------------
// T001: Strict evaluation-budget accounting across all solver families
// ---------------------------------------------------------------------------

#[test]
fn cma_es_rejects_zero_maxeval_without_calling_objective() {
    let calls = AtomicUsize::new(0);
    let f = |x: &Array1<f64>| {
        calls.fetch_add(1, Ordering::SeqCst);
        x.iter().map(|v| v * v).sum()
    };
    let cfg = CmaEsConfig {
        bounds: vec![(-5.0, 5.0); 2],
        maxeval: 0,
        seed: Some(7),
        ..Default::default()
    };
    let res = cma_es(&f, cfg);
    assert!(
        res.is_err(),
        "cma_es with maxeval == 0 must return InvalidConfig error"
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "cma_es with maxeval == 0 must not invoke objective"
    );
}

#[test]
fn cma_es_honors_small_and_ipop_budgets_exactly() {
    for maxeval in [1, 2, 3, 5, 7, 13, 25, 45, 60] {
        let calls = AtomicUsize::new(0);
        let f = |x: &Array1<f64>| {
            calls.fetch_add(1, Ordering::SeqCst);
            x.iter().map(|v| (v - 0.5).powi(2)).sum()
        };
        let cfg = CmaEsConfig {
            bounds: vec![(-5.0, 5.0); 2],
            x0: Some(array![1.0, -1.0]),
            maxeval,
            max_restarts: 2,
            stagnation_window: 2,
            seed: Some(42),
            ..Default::default()
        };
        let report = cma_es(&f, cfg).expect("cma_es should succeed for maxeval >= 1");
        let actual = calls.load(Ordering::SeqCst);
        assert_eq!(
            actual, report.nfev,
            "cma_es(maxeval={maxeval}): actual calls {actual} != report.nfev {}",
            report.nfev
        );
        assert!(
            actual <= maxeval,
            "cma_es(maxeval={maxeval}): actual calls {actual} exceeded budget"
        );
    }
}

#[test]
fn isres_rejects_zero_maxeval_without_calling_objective() {
    let calls = AtomicUsize::new(0);
    let f = |x: &Array1<f64>| {
        calls.fetch_add(1, Ordering::SeqCst);
        x.iter().map(|v| v * v).sum()
    };
    let cfg = IsresConfig {
        bounds: vec![(-5.0, 5.0); 2],
        mu: 4,
        lambda: 8,
        maxeval: 0,
        seed: Some(7),
        ..Default::default()
    };
    let res = isres(&f, &[], cfg);
    assert!(
        res.is_err(),
        "isres with maxeval == 0 must return InvalidConfig error"
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "isres with maxeval == 0 must not invoke objective"
    );
}

#[test]
fn isres_honors_exact_budgets_from_1_to_60() {
    for maxeval in [1, 2, 3, 4, 7, 15, 31, 60] {
        let calls = AtomicUsize::new(0);
        let f = |x: &Array1<f64>| {
            calls.fetch_add(1, Ordering::SeqCst);
            x.iter().map(|v| v * v).sum()
        };
        let cfg = IsresConfig {
            bounds: vec![(-5.0, 5.0); 2],
            x0: Some(array![1.0, -1.0]),
            mu: 4,
            lambda: 12,
            maxeval,
            seed: Some(19),
            ..Default::default()
        };
        let report = isres(&f, &[], cfg).expect("isres should succeed");
        let actual = calls.load(Ordering::SeqCst);
        assert_eq!(actual, report.nfev, "isres(maxeval={maxeval}) mismatch");
        assert!(actual <= maxeval, "isres(maxeval={maxeval}) exceeded cap");
    }
}

#[test]
fn cobyla_rejects_zero_maxeval_and_honors_exact_budgets() {
    let zero_calls = AtomicUsize::new(0);
    let f_zero = |x: &Array1<f64>| {
        zero_calls.fetch_add(1, Ordering::SeqCst);
        x.iter().map(|v| v * v).sum()
    };
    let cfg_zero = CobylaConfig {
        x0: array![1.0, 1.0],
        bounds: vec![(-5.0, 5.0); 2],
        maxeval: 0,
        ..Default::default()
    };
    let zero_res = cobyla(&f_zero, &[], cfg_zero);
    assert!(
        zero_res.is_err(),
        "cobyla with maxeval == 0 must return setup error"
    );
    assert_eq!(
        zero_calls.load(Ordering::SeqCst),
        0,
        "cobyla with maxeval == 0 must not invoke objective"
    );

    for maxeval in [1, 2, 3, 5, 11, 25, 60] {
        let obj_calls = AtomicUsize::new(0);
        let con_calls = Arc::new(AtomicUsize::new(0));
        let f = |x: &Array1<f64>| {
            obj_calls.fetch_add(1, Ordering::SeqCst);
            (x[0] - 2.0).powi(2) + (x[1] + 1.0).powi(2)
        };
        let con_calls_cl = con_calls.clone();
        let cons = vec![CobylaConstraint {
            fun: Arc::new(move |x: &Array1<f64>| {
                con_calls_cl.fetch_add(1, Ordering::SeqCst);
                x[0] + x[1] - 1.5
            }),
        }];
        let cfg = CobylaConfig {
            x0: array![0.0, 0.0],
            bounds: vec![(-5.0, 5.0); 2],
            rho_begin: CobylaRhoBegin::All(0.5),
            maxeval,
            stop_tol: CobylaStopTols {
                ftol_rel: 1e-12,
                xtol_rel: 1e-10,
                ..Default::default()
            },
        };
        let (report, _) = cobyla_with_termination(&f, &cons, cfg).expect("cobyla should succeed");
        let actual_obj = obj_calls.load(Ordering::SeqCst);
        let actual_con = con_calls.load(Ordering::SeqCst);
        assert_eq!(
            actual_obj, report.nfev,
            "cobyla(maxeval={maxeval}): actual obj {actual_obj} != report.nfev {}",
            report.nfev
        );
        assert!(actual_obj <= maxeval);
        assert_eq!(
            actual_con, actual_obj,
            "cobyla(maxeval={maxeval}): uncounted post-loop constraint calls detected (con={actual_con}, obj={actual_obj})"
        );
    }
}

#[test]
fn cobra_and_scbo_report_exact_nfev_after_cobyla_polish() {
    // Easy quadratic where COBYLA polish converges early (< remaining budget),
    // catching hardcoded `nfev = config.maxeval`.
    for maxeval in [1, 3, 8, 18, 40, 60] {
        let calls = AtomicUsize::new(0);
        let f = |x: &Array1<f64>| {
            calls.fetch_add(1, Ordering::SeqCst);
            x[0] * x[0] + x[1] * x[1]
        };
        let cons = vec![CobraConstraint {
            fun: Arc::new(|x: &Array1<f64>| -x[0] - x[1] - 4.0),
        }];
        let cfg = CobraConfig {
            bounds: vec![(-2.0, 2.0); 2],
            maxeval,
            initial_samples: 4,
            polish_fraction: 0.4,
            target_f: f64::NEG_INFINITY,
            seed: Some(11),
            ..Default::default()
        };
        let report = cobra(&f, &cons, cfg).expect("cobra should succeed");
        let actual = calls.load(Ordering::SeqCst);
        assert_eq!(
            actual, report.nfev,
            "cobra(maxeval={maxeval}): actual {actual} != report.nfev {}",
            report.nfev
        );
        assert!(actual <= maxeval, "cobra(maxeval={maxeval}) exceeded cap");
    }

    for maxeval in [1, 3, 8, 18, 40, 60] {
        let calls = AtomicUsize::new(0);
        let f = |x: &Array1<f64>| {
            calls.fetch_add(1, Ordering::SeqCst);
            x[0] * x[0] + x[1] * x[1]
        };
        let cons = vec![BayesOptConstraint {
            fun: Arc::new(|x: &Array1<f64>| -x[0] - x[1] - 4.0),
        }];
        let cfg = ConstrainedBayesOptConfig {
            bounds: vec![(-2.0, 2.0); 2],
            maxeval,
            initial_samples: 4,
            polish_fraction: 0.4,
            target_f: f64::NEG_INFINITY,
            seed: Some(11),
            ..Default::default()
        };
        let report = constrained_bayesian_optimization(&f, &cons, cfg)
            .expect("constrained BO should succeed");
        let actual = calls.load(Ordering::SeqCst);
        assert_eq!(
            actual, report.nfev,
            "scbo(maxeval={maxeval}): actual {actual} != report.nfev {}",
            report.nfev
        );
        assert!(actual <= maxeval, "scbo(maxeval={maxeval}) exceeded cap");
    }
}

#[test]
fn de_lshade_bo_nsga_honor_budgets_and_report_exact_nfev() {
    // DE & L-SHADE with polish enabled
    for strategy in [Strategy::Best1Bin, Strategy::LShadeBin] {
        for maxeval in [0, 1, 15, 25, 40, 60] {
            let calls = AtomicUsize::new(0);
            let f = |x: &Array1<f64>| {
                calls.fetch_add(1, Ordering::SeqCst);
                x.iter().map(|v| v * v).sum()
            };
            let mut builder = DEConfigBuilder::new()
                .strategy(strategy)
                .popsize(4)
                .maxiter(5)
                .maxeval(maxeval)
                .x0(array![0.5, -0.5])
                .polish(PolishConfig {
                    enabled: true,
                    maxeval: 20,
                })
                .seed(7);
            if matches!(strategy, Strategy::LShadeBin) {
                builder = builder.lshade(LShadeConfig {
                    np_init: 6,
                    np_final: 4,
                    ..Default::default()
                });
            }
            let cfg = builder.build().expect("valid DE config");
            let res = differential_evolution(&f, &[(-2.0, 2.0), (-2.0, 2.0)], cfg);
            let actual = calls.load(Ordering::SeqCst);
            match res {
                Ok(report) => {
                    assert_eq!(actual, report.nfev, "DE({strategy:?}, maxeval={maxeval})");
                    assert!(actual <= maxeval, "DE({strategy:?}, maxeval={maxeval})");
                }
                Err(_) => {
                    assert_eq!(
                        actual, 0,
                        "DE({strategy:?}, maxeval={maxeval}) rejected config must not evaluate"
                    );
                }
            }
        }
    }

    // Unconstrained BO
    for maxeval in [0, 1, 2, 5, 12, 25] {
        let calls = AtomicUsize::new(0);
        let f = |x: &Array1<f64>| {
            calls.fetch_add(1, Ordering::SeqCst);
            x.iter().map(|v| v * v).sum()
        };
        let cfg = BayesOptConfig {
            bounds: vec![(-2.0, 2.0); 2],
            x0: Some(array![0.5, -0.5]),
            initial_samples: 3,
            batch_size: 2,
            maxeval,
            candidate_pool_size: 24,
            seed: Some(9),
            acquisition: BayesAcquisition::ExpectedImprovement,
            ..Default::default()
        };
        let res = bayesian_optimization(&f, cfg);
        let actual = calls.load(Ordering::SeqCst);
        match res {
            Ok(report) => {
                assert_eq!(actual, report.nfev);
                assert!(actual <= maxeval);
            }
            Err(_) => assert_eq!(actual, 0),
        }
    }

    // NSGA-II and NSGA-III
    for is_nsga3 in [false, true] {
        for maxeval in [0, 3, 4, 8, 13, 24] {
            let calls = AtomicUsize::new(0);
            let f = |x: &Array1<f64>| {
                calls.fetch_add(1, Ordering::SeqCst);
                vec![x[0] * x[0], (x[0] - 1.0).powi(2) + x[1] * x[1]]
            };
            let cfg = NsgaConfig {
                bounds: vec![(-2.0, 2.0); 2],
                population_size: 4,
                maxeval,
                seed: Some(13),
                ..Default::default()
            };
            let res = if is_nsga3 {
                nsga3(&f, cfg)
            } else {
                nsga2(&f, cfg)
            };
            let actual = calls.load(Ordering::SeqCst);
            match res {
                Ok(report) => {
                    assert_eq!(actual, report.nfev);
                    assert!(actual <= maxeval);
                }
                Err(_) => assert_eq!(actual, 0),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// T002: NaN/±Inf injection, active-bound FD, wide bounds, empty int intervals
// ---------------------------------------------------------------------------

#[test]
fn de_polish_rejects_nan_inequality_constraints_and_skips_fixed_dims() {
    // Objective gets strictly better for x[0] > 0.15 (right inside the first polish step
    // 0.1 + 0.1 = 0.2), but the inequality constraint returns NaN there.
    // Polish must NOT move into the NaN region.
    let f = |x: &Array1<f64>| {
        if x[0] > 0.15 {
            -1000.0
        } else {
            (x[0] - 0.1).powi(2)
        }
    };
    let mut cfg = DEConfigBuilder::new()
        .popsize(4)
        .maxiter(2)
        .x0(array![0.1, 3.0])
        .polish(PolishConfig {
            enabled: true,
            maxeval: 40,
        })
        .seed(5)
        .build()
        .expect("valid DE config");
    cfg.penalty_ineq.push((
        Arc::new(|x: &Array1<f64>| if x[0] > 0.15 { f64::NAN } else { -1.0 }),
        1e6,
    ));

    let report = differential_evolution(&f, &[(0.0, 1.0), (3.0, 3.0)], cfg).expect("DE runs");
    assert!(
        report.x[0] <= 0.15 && report.fun > -10.0,
        "DE polish accepted a NaN-violating candidate: x={:?}, fun={}",
        report.x,
        report.fun
    );
    assert_eq!(report.x[1], 3.0);
}

#[test]
fn de_polish_with_one_remaining_eval_does_not_waste_on_x0_re_evaluation() {
    // Set maxeval = initial_npop * 2 + 1 (exact 1 eval left for polish)
    // and ensure polish evaluates a perturbed point rather than re-scoring x0.
    let x0_hits = AtomicUsize::new(0);
    let f = |x: &Array1<f64>| {
        if (x[0] - 0.0).abs() < 1e-12 {
            x0_hits.fetch_add(1, Ordering::SeqCst);
        }
        (x[0] - 0.25).powi(2)
    };
    // 1 free dim (n_free = 1), popsize = 4 -> initial_npop = 4,
    // minimum_evaluations with maxiter=1 and x0=Some -> 4*2 + 1 = 9.
    // Give maxeval = 10 -> 1 eval left for polish!
    let cfg = DEConfigBuilder::new()
        .popsize(4)
        .maxiter(1)
        .maxeval(10)
        .x0(array![0.0, 5.0])
        .polish(PolishConfig {
            enabled: true,
            maxeval: 5,
        })
        .seed(1)
        .build()
        .expect("valid DE config");
    let report = differential_evolution(&f, &[(-1.0, 1.0), (5.0, 5.0)], cfg).expect("DE runs");
    assert!(report.nfev <= 10);
    // x0 was evaluated once at seed injection; polish should NOT re-evaluate x0.
    assert_eq!(
        x0_hits.load(Ordering::SeqCst),
        1,
        "polish wasted an evaluation re-evaluating x0"
    );
}

#[test]
fn de_rejects_empty_integer_interval() {
    let f = |x: &Array1<f64>| x[0] * x[0];
    let cfg = DEConfigBuilder::new()
        .popsize(4)
        .maxiter(5)
        .integrality(vec![true])
        .seed(42)
        .build()
        .expect("builder builds");
    let res = differential_evolution(&f, &[(0.2, 0.8)], cfg);
    assert!(
        matches!(res, Err(DEError::InvalidBounds { .. })),
        "empty integer interval [0.2, 0.8] must fail with InvalidBounds, got: {res:?}"
    );
}

#[test]
fn cobyla_nan_constraint_is_never_reported_feasible_and_no_extra_evals() {
    let con_calls = Arc::new(AtomicUsize::new(0));
    let obj_calls = AtomicUsize::new(0);
    let f = |x: &Array1<f64>| {
        obj_calls.fetch_add(1, Ordering::SeqCst);
        x[0] * x[0] + x[1] * x[1]
    };
    let cc = con_calls.clone();
    let cons = vec![CobylaConstraint {
        fun: Arc::new(move |_x: &Array1<f64>| {
            cc.fetch_add(1, Ordering::SeqCst);
            f64::NAN
        }),
    }];
    let cfg = CobylaConfig {
        x0: array![0.5, 0.5],
        bounds: vec![(-2.0, 2.0); 2],
        maxeval: 10,
        ..Default::default()
    };
    let (report, _) = cobyla_with_termination(&f, &cons, cfg).expect("cobyla should not panic");
    assert_eq!(
        con_calls.load(Ordering::SeqCst),
        obj_calls.load(Ordering::SeqCst),
        "cobyla ran uncounted post-loop constraint evaluations"
    );
    assert!(report.nfev <= 10);
}

#[test]
fn isres_recovers_from_initial_feasible_nan_objective() {
    // Parent 0 (x0 = [0.0]) is feasible but returns NaN; other points return finite.
    let f = |x: &Array1<f64>| {
        if x[0].abs() < 1e-9 {
            f64::NAN
        } else {
            (x[0] - 1.0).powi(2)
        }
    };
    let cons = vec![IsresConstraint {
        fun: Arc::new(|x: &Array1<f64>| x[0] - 3.0),
    }];
    let cfg = IsresConfig {
        bounds: vec![(-2.0, 2.0)],
        x0: Some(array![0.0]),
        mu: 4,
        lambda: 12,
        maxeval: 40,
        seed: Some(7),
        ..Default::default()
    };
    let report = isres(&f, &cons, cfg).expect("isres should succeed");
    assert!(
        report.fun.is_finite(),
        "isres must not leave a sticky NaN incumbent, got fun={}",
        report.fun
    );
}

#[test]
fn cma_es_and_init_halton_handle_wide_bounds_without_nan() {
    let wide = vec![(-1e308, 1e308), (-1e308, 1e308)];

    let samples = init_halton(2, 16, &wide);
    for (idx, s) in samples.iter().enumerate() {
        for (d, &v) in s.iter().enumerate() {
            assert!(
                v.is_finite() && (-1e308..=1e308).contains(&v),
                "init_halton wide bound sample[{idx}][{d}] = {v} is non-finite or out of bounds"
            );
        }
    }

    let saw_nan = Arc::new(AtomicUsize::new(0));
    let saw_nan_cl = saw_nan.clone();
    let f = move |x: &Array1<f64>| {
        if x.iter().any(|v| !v.is_finite()) {
            saw_nan_cl.fetch_add(1, Ordering::SeqCst);
        }
        x.iter().map(|v| (v * 1e-308).powi(2)).sum()
    };
    let cfg = CmaEsConfig {
        bounds: wide,
        maxeval: 40,
        seed: Some(21),
        ..Default::default()
    };
    let report = cma_es(&f, cfg).expect("cma_es on wide bounds should succeed");
    assert_eq!(
        saw_nan.load(Ordering::SeqCst),
        0,
        "cma_es passed NaN/Inf to objective on wide bounds"
    );
    assert!(report.x.iter().all(|v| v.is_finite()));
}

#[test]
fn cma_es_ipop_restarts_from_min_viol_x_when_infeasible() {
    // Everything is infeasible (g(x) = (x[0] - 0.8)^2 + 1.0 > 0), minimum violation at x[0] = 0.8.
    let f = |x: &Array1<f64>| x[0] * x[0];
    let cons = vec![CmaEsConstraint {
        fun: Arc::new(|x: &Array1<f64>| (x[0] - 0.8).powi(2) + 1.0),
    }];
    let cfg = CmaEsConfig {
        bounds: vec![(-2.0, 2.0)],
        x0: Some(array![-1.5]),
        constraints: cons,
        maxeval: 120,
        max_restarts: 2,
        stagnation_window: 3,
        restart_from_best: true,
        seed: Some(3),
        ..Default::default()
    };
    let report = cma_es(&f, cfg).expect("cma_es infeasible run should succeed");
    assert!(!report.feasible);
    assert!(
        (report.x[0] - 0.8).abs() < 0.3,
        "infeasible CMA-ES should converge near min-violation point 0.8, got {}",
        report.x[0]
    );
}

#[test]
fn bayesian_opt_handles_all_nan_objectives_and_validates_config() {
    // Non-finite bounds / x0 / hyperparameters must be rejected
    let bad_bounds = BayesOptConfig {
        bounds: vec![(f64::NAN, 1.0)],
        maxeval: 10,
        ..Default::default()
    };
    assert!(
        bayesian_optimization(&|x: &Array1<f64>| x[0], bad_bounds).is_err(),
        "bayesian_optimization must reject NaN bounds"
    );

    let bad_x0 = BayesOptConfig {
        bounds: vec![(0.0, 1.0)],
        x0: Some(array![f64::INFINITY]),
        maxeval: 10,
        ..Default::default()
    };
    assert!(
        bayesian_optimization(&|x: &Array1<f64>| x[0], bad_x0).is_err(),
        "bayesian_optimization must reject non-finite x0"
    );

    // All-NaN objective must keep best_x strictly inside bounds [2.0, 4.0], never zeros(n)
    let all_nan_cfg = BayesOptConfig {
        bounds: vec![(2.0, 4.0), (2.0, 4.0)],
        initial_samples: 3,
        maxeval: 8,
        candidate_pool_size: 16,
        seed: Some(17),
        ..Default::default()
    };
    let report = bayesian_optimization(&|_x: &Array1<f64>| f64::NAN, all_nan_cfg)
        .expect("bayesian_optimization must not fail or panic on all-NaN objective");
    for (i, &xi) in report.x.iter().enumerate() {
        assert!(
            xi.is_finite() && (2.0..=4.0).contains(&xi),
            "best_x[{i}]={xi} escaped bounds [2.0, 4.0] when all objectives were NaN"
        );
    }
    assert_eq!(report.nfev, 8);
}

#[test]
fn bayesian_multi_objective_rejects_mismatched_arity_without_panicking() {
    let counter = AtomicUsize::new(0);
    let inconsistent = |x: &Array1<f64>| {
        let k = counter.fetch_add(1, Ordering::SeqCst);
        if k == 0 {
            vec![x[0] * x[0], (x[0] - 1.0).powi(2)]
        } else {
            vec![x[0] * x[0]]
        }
    };
    let cfg = BayesOptConfig {
        bounds: vec![(-1.0, 1.0)],
        initial_samples: 3,
        maxeval: 6,
        candidate_pool_size: 16,
        seed: Some(4),
        ..Default::default()
    };
    let res = bayesian_multi_objective(&inconsistent, cfg);
    assert!(
        res.is_err(),
        "mismatched multi-objective vector lengths must return Err, not panic"
    );
}

#[test]
fn lm_clamps_fd_probes_to_active_bounds_and_validates_inputs() {
    // Domain-restricted residual that panics or flags if probed outside [0.0, 5.0]
    let oob_probes = AtomicUsize::new(0);
    let residual = |x: &Array1<f64>| {
        if x[0] < 0.0 || x[0] > 5.0 || x[1] < 1.0 || x[1] > 1.0 {
            oob_probes.fetch_add(1, Ordering::SeqCst);
        }
        array![x[0] - 2.0, x[1] - 1.0]
    };
    let cfg = LMConfigBuilder::new()
        .x0(array![0.0, 1.0])
        .maxiter(30)
        .build();
    let report = levenberg_marquardt(&residual, &[(0.0, 5.0), (1.0, 1.0)], cfg)
        .expect("LM on active bound should succeed");
    assert_eq!(
        oob_probes.load(Ordering::SeqCst),
        0,
        "LM finite differences probed outside bounds!"
    );
    assert!((report.x[0] - 2.0).abs() < 1e-4);
    assert_eq!(report.x[1], 1.0);

    // Non-finite bounds & x0 & negative weights must be rejected
    let bad_bounds = LMConfigBuilder::new().x0(array![0.0]).build();
    assert!(
        levenberg_marquardt(&|x: &Array1<f64>| x.clone(), &[(f64::NAN, 1.0)], bad_bounds).is_err(),
        "LM must reject NaN bounds"
    );

    let bad_x0 = LMConfigBuilder::new().x0(array![f64::INFINITY]).build();
    assert!(
        levenberg_marquardt(&|x: &Array1<f64>| x.clone(), &[(0.0, 1.0)], bad_x0).is_err(),
        "LM must reject non-finite x0"
    );

    let bad_weights = LMConfigBuilder::new()
        .x0(array![0.5])
        .weights(array![-1.0])
        .build();
    assert!(
        levenberg_marquardt(&|x: &Array1<f64>| x.clone(), &[(0.0, 1.0)], bad_weights).is_err(),
        "LM must reject negative weights"
    );
}

#[test]
fn lm_enforces_maxeval_across_fd_jacobians_and_handles_nan_residuals() {
    // maxeval == 0 must return Err with 0 residual calls.
    let zero_calls = AtomicUsize::new(0);
    let f_zero = |x: &Array1<f64>| {
        zero_calls.fetch_add(1, Ordering::SeqCst);
        x.clone()
    };
    let cfg_zero = LMConfigBuilder::new()
        .x0(array![1.0, 2.0])
        .maxeval(0)
        .build();
    assert!(levenberg_marquardt(&f_zero, &[(-5.0, 5.0); 2], cfg_zero).is_err());
    assert_eq!(zero_calls.load(Ordering::SeqCst), 0);

    // Finite maxeval budgets across FD Jacobian evaluations
    for maxeval in [1, 2, 3, 4, 5, 8, 15, 30, 60] {
        let calls = AtomicUsize::new(0);
        let residual = |x: &Array1<f64>| {
            calls.fetch_add(1, Ordering::SeqCst);
            array![10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]]
        };
        let cfg = LMConfigBuilder::new()
            .x0(array![-1.2, 1.0])
            .maxiter(200)
            .maxeval(maxeval)
            .tol(1e-15)
            .atol(0.0)
            .build();
        let report = levenberg_marquardt(&residual, &[(-5.0, 5.0); 2], cfg)
            .expect("LM with finite maxeval >= 1 should succeed");
        let actual = calls.load(Ordering::SeqCst);
        assert_eq!(
            actual, report.nfev,
            "LM(maxeval={maxeval}): actual {actual} != report.nfev {}",
            report.nfev
        );
        assert!(
            actual <= maxeval,
            "LM(maxeval={maxeval}): actual {actual} exceeded cap"
        );
    }

    // NaN residual during FD/trial must not spin through maxiter futile retries.
    let nan_calls = AtomicUsize::new(0);
    let nan_res = |_x: &Array1<f64>| {
        nan_calls.fetch_add(1, Ordering::SeqCst);
        array![f64::NAN, 1.0]
    };
    let cfg_nan = LMConfigBuilder::new()
        .x0(array![0.5, 0.5])
        .maxiter(100)
        .maxeval(25)
        .build();
    let report = levenberg_marquardt(&nan_res, &[(-5.0, 5.0); 2], cfg_nan)
        .expect("LM with NaN initial residual should exit cleanly");
    assert!(!report.success);
    assert_eq!(
        nan_calls.load(Ordering::SeqCst),
        1,
        "LM should exit immediately on non-finite initial residual without wasting FD evals"
    );
}
