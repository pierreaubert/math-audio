//! Phase 4 comprehensive audit tests for `cobra` and `constrained_bayesian_optimization`.
//!
//! Covers:
//! - Gate 2 boundary regimes (`dim = 1, 2, 5`, zero-width bounds `lo == hi`
//!   all-fixed and mixed, duplicate initial points, all-infeasible domains,
//!   zero constraints, `NaN`/`Inf` objective and constraint values, `maxeval`
//!   smaller than default initial DOE, invalid config rejection, `seed`
//!   determinism, tiny `1e-8` and huge `1e6` scales, callbacks, `target_f`,
//!   trust-region restarts, and batch size > 1).
//! - Gate 3 `proptest!` property invariants and randomized differential checks
//!   between `cobra`, `constrained_bayesian_optimization`, and closed-form KKT
//!   optima.

use math_audio_optimisation::{
    BayesOptConstraint, CallbackAction, CobraConfig, CobraConstraint, CobraIntermediate,
    CobraReport, ConstrainedBayesOptConfig, ConstrainedBayesOptIntermediate,
    ConstrainedBayesOptReport, cobra, constrained_bayesian_optimization,
};
use ndarray::Array1;
use proptest::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

fn sphere(x: &Array1<f64>) -> f64 {
    x.iter().map(|&v| v * v).sum()
}

fn check_in_bounds(x: &Array1<f64>, bounds: &[(f64, f64)]) {
    assert_eq!(x.len(), bounds.len());
    for (d, (&xi, &(lo, hi))) in x.iter().zip(bounds.iter()).enumerate() {
        assert!(
            xi.is_finite() && xi >= lo - 1e-12 && xi <= hi + 1e-12,
            "dim {d}: x={xi} outside [{lo}, {hi}]"
        );
    }
}

// ============================================================================
// Gate 2: Boundary Regimes — COBRA
// ============================================================================

#[test]
fn cobra_boundary_dimensions_1_2_5() {
    for dim in [1usize, 2, 5] {
        let bounds = vec![(-3.0, 3.0); dim];
        let cons = [CobraConstraint {
            fun: Arc::new(|x: &Array1<f64>| 0.5 - x[0]),
        }];
        let report: CobraReport = cobra(
            &sphere,
            &cons,
            CobraConfig {
                bounds: bounds.clone(),
                maxeval: 40 + 15 * dim,
                seed: Some(100 + dim as u64),
                ..Default::default()
            },
        )
        .expect("cobra should succeed");
        check_in_bounds(&report.x, &bounds);
        assert!(report.feasible, "dim={dim} should find a feasible point");
        assert_eq!(report.max_violation, 0.0);
        assert!(
            (report.fun - 0.25).abs() < 0.15,
            "dim={dim}: expected fun near 0.25, got {}",
            report.fun
        );
        // Exercise Debug + Clone on CobraReport.
        let cloned = report.clone();
        assert!(!format!("{cloned:?}").is_empty());
    }
}

#[test]
fn cobra_zero_width_bounds_all_fixed_and_mixed() {
    // All bounds zero-width: unique point evaluated once.
    let evals = Arc::new(AtomicUsize::new(0));
    let evals_c = Arc::clone(&evals);
    let f_fixed = move |x: &Array1<f64>| {
        evals_c.fetch_add(1, Ordering::SeqCst);
        (x[0] - 1.0).powi(2) + (x[1] + 2.0).powi(2)
    };
    let rep_all = cobra(
        &f_fixed,
        &[CobraConstraint {
            fun: Arc::new(|x: &Array1<f64>| x[0] + x[1]),
        }],
        CobraConfig {
            bounds: vec![(2.0, 2.0), (-3.0, -3.0)],
            maxeval: 40,
            seed: Some(1),
            ..Default::default()
        },
    )
    .expect("all-fixed bounds should succeed");
    assert_eq!(rep_all.nfev, 1);
    assert_eq!(evals.load(Ordering::SeqCst), 1);
    assert_eq!(rep_all.x, Array1::from(vec![2.0, -3.0]));
    assert!(rep_all.feasible);
    assert!((rep_all.fun - 2.0).abs() < 1e-12);

    // Mixed fixed + free bounds in 3D: dim 0 and dim 2 fixed, dim 1 free.
    let bounds = vec![(1.0, 1.0), (-5.0, 5.0), (-2.0, -2.0)];
    let f_mixed =
        |x: &Array1<f64>| (x[0] - 1.0).powi(2) + (x[1] - 1.5).powi(2) + (x[2] + 2.0).powi(2);
    let cons = [CobraConstraint {
        fun: Arc::new(|x: &Array1<f64>| 2.2 - x[1]),
    }];
    let rep_mixed = cobra(
        &f_mixed,
        &cons,
        CobraConfig {
            bounds: bounds.clone(),
            maxeval: 30,
            seed: Some(42),
            ..Default::default()
        },
    )
    .expect("mixed zero-width bounds should succeed");
    check_in_bounds(&rep_mixed.x, &bounds);
    assert!(rep_mixed.feasible);
    assert_eq!(rep_mixed.x[0], 1.0);
    assert_eq!(rep_mixed.x[2], -2.0);
    assert!(
        (rep_mixed.fun - 0.49).abs() < 1e-3,
        "expected (2.2-1.5)^2 = 0.49, got {}",
        rep_mixed.fun
    );
}

#[test]
fn cobra_tiny_budget_and_invalid_configs() {
    let bounds = vec![(-4.0, 4.0); 5];
    for maxeval in [1usize, 2, 4] {
        let rep = cobra(
            &sphere,
            &[],
            CobraConfig {
                bounds: bounds.clone(),
                maxeval,
                seed: Some(5),
                ..Default::default()
            },
        )
        .expect("tiny maxeval should succeed gracefully");
        assert_eq!(rep.nfev, maxeval);
        assert_eq!(rep.nit, 0);
        check_in_bounds(&rep.x, &bounds);
        assert!(rep.fun.is_finite());
    }

    // Also tiny initial_samples with larger maxeval and tiny max_train.
    let rep = cobra(
        &sphere,
        &[],
        CobraConfig {
            bounds: vec![(-2.0, 2.0); 2],
            initial_samples: 2,
            max_train: 1,
            maxeval: 25,
            seed: Some(9),
            ..Default::default()
        },
    )
    .expect("tiny initial_samples should not panic");
    assert!(rep.nfev <= 25);

    // Reject empty, inverted, NaN, and infinite bounds, and maxeval == 0.
    for bad_bounds in [
        vec![],
        vec![(2.0, 1.0)],
        vec![(f64::NAN, 1.0)],
        vec![(0.0, f64::NAN)],
        vec![(f64::NEG_INFINITY, 1.0)],
        vec![(0.0, f64::INFINITY)],
        vec![(-1e308, 1e308)],
    ] {
        assert!(
            cobra(
                &sphere,
                &[],
                CobraConfig {
                    bounds: bad_bounds,
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
    assert!(
        cobra(
            &sphere,
            &[],
            CobraConfig {
                bounds: vec![(-1.0, 1.0)],
                maxeval: 0,
                ..Default::default()
            }
        )
        .is_err()
    );
}

#[test]
fn cobra_all_nan_inf_and_all_infeasible_graceful() {
    // All NaN objective + NaN/Inf constraints -> graceful completion.
    let rep_nan = cobra(
        &|_| f64::NAN,
        &[
            CobraConstraint {
                fun: Arc::new(|_| f64::NAN),
            },
            CobraConstraint {
                fun: Arc::new(|_| f64::INFINITY),
            },
        ],
        CobraConfig {
            bounds: vec![(-2.0, 2.0); 2],
            maxeval: 20,
            seed: Some(3),
            ..Default::default()
        },
    )
    .expect("all-NaN problem should not fail");
    assert!(!rep_nan.feasible);
    assert!(rep_nan.max_violation.is_infinite());
    assert_eq!(rep_nan.nfev, 20);

    // All infeasible, finite violation -> returns least-violating point.
    let rep_inf = cobra(
        &sphere,
        &[CobraConstraint {
            fun: Arc::new(|x: &Array1<f64>| 10.0 - x[0]),
        }],
        CobraConfig {
            bounds: vec![(-3.0, 3.0); 2],
            maxeval: 35,
            seed: Some(4),
            ..Default::default()
        },
    )
    .expect("all-infeasible should succeed");
    assert!(!rep_inf.feasible);
    assert!((rep_inf.max_violation - 7.0).abs() < 0.25);
    assert!(rep_inf.fun.is_finite());
}

#[test]
fn cobra_scales_tiny_1e_8_and_huge_1e6() {
    // Uniformly tiny 1e-8 scale.
    let rep_tiny = cobra(
        &|x: &Array1<f64>| ((x[0] - 3e-9) * 1e8).powi(2) + ((x[1] - 7e-9) * 1e8).powi(2),
        &[],
        CobraConfig {
            bounds: vec![(0.0, 1e-8); 2],
            maxeval: 40,
            seed: Some(7),
            ..Default::default()
        },
    )
    .expect("tiny scale cobra");
    assert!(rep_tiny.feasible);
    assert!(rep_tiny.fun < 1e-3, "got {}", rep_tiny.fun);

    // Uniformly huge 1e6 scale.
    let rep_huge = cobra(
        &|x: &Array1<f64>| ((x[0] - 3e5) * 1e-6).powi(2) + ((x[1] + 2e5) * 1e-6).powi(2),
        &[],
        CobraConfig {
            bounds: vec![(-1e6, 1e6); 2],
            maxeval: 40,
            seed: Some(8),
            ..Default::default()
        },
    )
    .expect("huge scale cobra");
    assert!(rep_huge.feasible);
    assert!(rep_huge.fun < 1e-3, "got {}", rep_huge.fun);
}

#[test]
fn cobra_callback_and_early_target_f() {
    let seen = Arc::new(Mutex::new(Vec::<(usize, usize, bool)>::new()));
    let seen_cb = Arc::clone(&seen);
    let bounds = vec![(-4.0, 4.0); 2];
    let rep_cb = cobra(
        &sphere,
        &[],
        CobraConfig {
            bounds: bounds.clone(),
            maxeval: 60,
            seed: Some(12),
            callback: Some(Box::new(move |inter: &CobraIntermediate| {
                seen_cb
                    .lock()
                    .unwrap()
                    .push((inter.iter, inter.nfev, inter.feasible));
                assert!(inter.fun.is_finite());
                assert_eq!(inter.max_violation, 0.0);
                if inter.iter >= 3 {
                    CallbackAction::StopAcceptBest
                } else {
                    CallbackAction::Continue
                }
            })),
            ..Default::default()
        },
    )
    .expect("callback cobra");
    assert!(rep_cb.success);
    assert_eq!(rep_cb.nit, 3);
    assert_eq!(seen.lock().unwrap().len(), 3);

    // target_f already satisfied in initial design -> stops immediately without extra evals.
    let rep_target = cobra(
        &sphere,
        &[],
        CobraConfig {
            bounds,
            maxeval: 80,
            target_f: 1e6,
            seed: Some(15),
            ..Default::default()
        },
    )
    .expect("early target_f cobra");
    assert!(rep_target.success);
    assert_eq!(rep_target.nit, 0);
    assert_eq!(rep_target.nfev, 7);
}

// ============================================================================
// Gate 2: Boundary Regimes — Constrained Bayesian Optimization
// ============================================================================

#[test]
fn cbo_boundary_dimensions_1_2_5() {
    for dim in [1usize, 2, 5] {
        let bounds = vec![(-3.0, 3.0); dim];
        let cons = [BayesOptConstraint {
            fun: Arc::new(|x: &Array1<f64>| 0.5 - x[0]),
        }];
        let report: ConstrainedBayesOptReport = constrained_bayesian_optimization(
            &sphere,
            &cons,
            ConstrainedBayesOptConfig {
                bounds: bounds.clone(),
                maxeval: 35 + 10 * dim,
                seed: Some(200 + dim as u64),
                ..Default::default()
            },
        )
        .expect("CBO should succeed");
        check_in_bounds(&report.x, &bounds);
        assert!(report.feasible, "dim={dim} should find a feasible point");
        assert_eq!(report.max_violation, 0.0);
        assert!(
            (report.fun - 0.25).abs() < 0.2,
            "dim={dim}: expected fun near 0.25, got {}",
            report.fun
        );
        let cloned = report.clone();
        assert!(!format!("{cloned:?}").is_empty());
    }
}

#[test]
fn cbo_zero_width_bounds_and_duplicate_x0() {
    // All zero-width bounds: evaluates unique point once.
    let evals = Arc::new(AtomicUsize::new(0));
    let evals_c = Arc::clone(&evals);
    let rep_all = constrained_bayesian_optimization(
        &move |x: &Array1<f64>| {
            evals_c.fetch_add(1, Ordering::SeqCst);
            (x[0] - 1.0).powi(2) + (x[1] + 2.0).powi(2)
        },
        &[BayesOptConstraint {
            fun: Arc::new(|x: &Array1<f64>| x[0] + x[1]),
        }],
        ConstrainedBayesOptConfig {
            bounds: vec![(2.0, 2.0), (-3.0, -3.0)],
            maxeval: 30,
            seed: Some(1),
            ..Default::default()
        },
    )
    .expect("CBO all-fixed bounds");
    assert_eq!(rep_all.nfev, 1);
    assert_eq!(evals.load(Ordering::SeqCst), 1);
    assert_eq!(rep_all.x, Array1::from(vec![2.0, -3.0]));
    assert!(rep_all.feasible);
    assert!((rep_all.fun - 2.0).abs() < 1e-12);

    // 1D with x0 equal to the first Halton sample (midpoint 0.0) -> duplicate initial point.
    let rep_dup = constrained_bayesian_optimization(
        &|x: &Array1<f64>| (x[0] - 1.25).powi(2),
        &[],
        ConstrainedBayesOptConfig {
            bounds: vec![(-2.0, 2.0)],
            x0: Some(Array1::from(vec![0.0])),
            maxeval: 25,
            seed: Some(7),
            ..Default::default()
        },
    )
    .expect("CBO duplicate x0 should succeed");
    assert!(rep_dup.feasible);
    assert!(rep_dup.fun < 1e-3, "got {}", rep_dup.fun);
}

#[test]
fn cbo_tiny_budget_and_invalid_configs() {
    let bounds = vec![(-4.0, 4.0); 5];
    for maxeval in [1usize, 2, 5] {
        let rep = constrained_bayesian_optimization(
            &sphere,
            &[],
            ConstrainedBayesOptConfig {
                bounds: bounds.clone(),
                maxeval,
                seed: Some(5),
                ..Default::default()
            },
        )
        .expect("tiny maxeval CBO should succeed");
        assert_eq!(rep.nfev, maxeval);
        assert_eq!(rep.nit, 0);
        check_in_bounds(&rep.x, &bounds);
    }

    // Invalid configs must return Err rather than panic.
    for bad in [
        ConstrainedBayesOptConfig {
            bounds: vec![],
            ..Default::default()
        },
        ConstrainedBayesOptConfig {
            bounds: vec![(2.0, 1.0)],
            ..Default::default()
        },
        ConstrainedBayesOptConfig {
            bounds: vec![(f64::NAN, 1.0)],
            ..Default::default()
        },
        ConstrainedBayesOptConfig {
            bounds: vec![(0.0, f64::INFINITY)],
            ..Default::default()
        },
        ConstrainedBayesOptConfig {
            bounds: vec![(-1e308, 1e308)],
            ..Default::default()
        },
        ConstrainedBayesOptConfig {
            bounds: vec![(-1.0, 1.0)],
            maxeval: 0,
            ..Default::default()
        },
        ConstrainedBayesOptConfig {
            bounds: vec![(-1.0, 1.0)],
            x0: Some(Array1::from(vec![0.0, 0.0])),
            ..Default::default()
        },
        ConstrainedBayesOptConfig {
            bounds: vec![(-1.0, 1.0)],
            x0: Some(Array1::from(vec![f64::NAN])),
            ..Default::default()
        },
        ConstrainedBayesOptConfig {
            bounds: vec![(-1.0, 1.0)],
            lengthscales: Some(vec![f64::NAN]),
            ..Default::default()
        },
        ConstrainedBayesOptConfig {
            bounds: vec![(-1.0, 1.0)],
            lengthscales: Some(vec![-0.5]),
            ..Default::default()
        },
        ConstrainedBayesOptConfig {
            bounds: vec![(-1.0, 1.0)],
            kernel_variance: 0.0,
            ..Default::default()
        },
        ConstrainedBayesOptConfig {
            bounds: vec![(-1.0, 1.0)],
            noise: -1.0,
            ..Default::default()
        },
    ] {
        assert!(constrained_bayesian_optimization(&sphere, &[], bad).is_err());
    }
}

#[test]
fn cbo_all_nan_inf_and_all_infeasible_graceful() {
    // All NaN objective + NaN/Inf constraints -> graceful completion via random probing.
    let rep_nan = constrained_bayesian_optimization(
        &|_| f64::NAN,
        &[
            BayesOptConstraint {
                fun: Arc::new(|_| f64::NAN),
            },
            BayesOptConstraint {
                fun: Arc::new(|_| f64::INFINITY),
            },
        ],
        ConstrainedBayesOptConfig {
            bounds: vec![(-2.0, 2.0); 2],
            maxeval: 20,
            seed: Some(3),
            ..Default::default()
        },
    )
    .expect("all-NaN CBO should not panic or fail");
    assert!(!rep_nan.feasible);
    assert!(rep_nan.max_violation.is_infinite());
    assert_eq!(rep_nan.nfev, 20);

    // Partial -Inf/+Inf/NaN constraints & +Inf objective.
    let rep_partial = constrained_bayesian_optimization(
        &|x: &Array1<f64>| {
            if x[0] < -1.0 {
                f64::INFINITY
            } else {
                sphere(x)
            }
        },
        &[BayesOptConstraint {
            fun: Arc::new(|x: &Array1<f64>| {
                if x[1] > 1.5 {
                    f64::NAN
                } else if x[1] < -1.5 {
                    f64::NEG_INFINITY
                } else {
                    0.5 - x[0]
                }
            }),
        }],
        ConstrainedBayesOptConfig {
            bounds: vec![(-2.0, 2.0); 2],
            maxeval: 45,
            seed: Some(9),
            ..Default::default()
        },
    )
    .expect("partial non-finite CBO should succeed");
    assert!(rep_partial.feasible);
    assert!((rep_partial.fun - 0.25).abs() < 0.05);
}

#[test]
fn cbo_scales_tiny_huge_batch_restart_and_callback() {
    // Tiny 1e-8 scale.
    let rep_tiny = constrained_bayesian_optimization(
        &|x: &Array1<f64>| ((x[0] - 3e-9) * 1e8).powi(2) + ((x[1] - 7e-9) * 1e8).powi(2),
        &[],
        ConstrainedBayesOptConfig {
            bounds: vec![(0.0, 1e-8); 2],
            maxeval: 35,
            seed: Some(7),
            ..Default::default()
        },
    )
    .expect("tiny scale CBO");
    assert!(rep_tiny.feasible);
    assert!(rep_tiny.fun < 1e-3, "got {}", rep_tiny.fun);

    // Huge 1e6 scale, exact x preservation without denormalize drift.
    let bounds_offset = vec![(1e6, 1e6 + 1e-2), (1e6, 1e6 + 1e-2)];
    let rep_huge = constrained_bayesian_optimization(
        &|x: &Array1<f64>| (x[0] - (1e6 + 3e-3)).powi(2) + (x[1] - (1e6 + 7e-3)).powi(2),
        &[],
        ConstrainedBayesOptConfig {
            bounds: bounds_offset.clone(),
            maxeval: 35,
            seed: Some(8),
            ..Default::default()
        },
    )
    .expect("offset huge scale CBO");
    check_in_bounds(&rep_huge.x, &bounds_offset);
    assert!(rep_huge.fun < 1e-6, "got {}", rep_huge.fun);

    // Batch size > 1 + aggressive trust-region restart (tr_fail_tol = 1, tr_length_min = 0.25) + callback.
    let cb_log = Arc::new(Mutex::new(Vec::<(usize, usize)>::new()));
    let cb_log_c = Arc::clone(&cb_log);
    let rep_batch = constrained_bayesian_optimization(
        &sphere,
        &[BayesOptConstraint {
            fun: Arc::new(|x: &Array1<f64>| 0.5 - x[0]),
        }],
        ConstrainedBayesOptConfig {
            bounds: vec![(-3.0, 3.0); 2],
            batch_size: 3,
            maxeval: 40,
            tr_length_init: 0.4,
            tr_length_min: 0.25,
            tr_length_max: 0.8,
            tr_fail_tol: 1,
            tr_succ_tol: 2,
            seed: Some(21),
            callback: Some(Box::new(move |inter: &ConstrainedBayesOptIntermediate| {
                cb_log_c.lock().unwrap().push((inter.iter, inter.nfev));
                if inter.iter >= 4 {
                    CallbackAction::Stop
                } else {
                    CallbackAction::Continue
                }
            })),
            ..Default::default()
        },
    )
    .expect("batch + restart CBO");
    assert!(rep_batch.success);
    assert_eq!(rep_batch.nit, 4);
    assert_eq!(cb_log.lock().unwrap().len(), 4);

    // target_f satisfied in initial design stops immediately.
    let rep_target = constrained_bayesian_optimization(
        &sphere,
        &[],
        ConstrainedBayesOptConfig {
            bounds: vec![(-2.0, 2.0); 2],
            maxeval: 50,
            target_f: 1e6,
            seed: Some(33),
            ..Default::default()
        },
    )
    .expect("early target_f CBO");
    assert!(rep_target.success);
    assert_eq!(rep_target.nit, 0);
    assert_eq!(rep_target.nfev, 8);
}

// ============================================================================
// Gate 3: Proptest & Randomized Differential Checks
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// Box bounds, feasibility flag consistency, budget accounting, and seed determinism for `cobra`.
    #[test]
    fn cobra_proptest_bounds_determinism_and_feasibility(
        dim in 1usize..=4,
        lo in -5.0_f64..0.0_f64,
        span in 1.0_f64..6.0_f64,
        seed in 1u64..10_000,
        polish in prop_oneof![Just(0.0), Just(0.1)],
    ) {
        let bounds = vec![(lo, lo + span); dim];
        let threshold = lo + 0.4 * span;
        let cons = [CobraConstraint {
            fun: Arc::new(move |x: &Array1<f64>| threshold - x[0]),
        }];
        let run = || {
            cobra(
                &sphere,
                &cons,
                CobraConfig {
                    bounds: bounds.clone(),
                    maxeval: 16 + 4 * dim,
                    polish_fraction: polish,
                    seed: Some(seed),
                    ..Default::default()
                },
            )
            .expect("cobra should run")
        };
        let r1 = run();
        let r2 = run();

        prop_assert_eq!(&r1.x, &r2.x);
        prop_assert_eq!(r1.fun.to_bits(), r2.fun.to_bits());
        prop_assert_eq!(r1.feasible, r2.feasible);
        prop_assert_eq!(r1.nfev, r2.nfev);
        prop_assert_eq!(r1.nit, r2.nit);

        prop_assert!(r1.nfev <= 16 + 4 * dim);
        prop_assert!(r1.fun.is_finite());
        prop_assert_eq!(r1.x.len(), dim);
        for (d, &(b_lo, b_hi)) in bounds.iter().enumerate() {
            prop_assert!(r1.x[d].is_finite() && r1.x[d] >= b_lo - 1e-12 && r1.x[d] <= b_hi + 1e-12);
        }
        if r1.feasible {
            prop_assert_eq!(r1.max_violation, 0.0);
            prop_assert!(r1.x[0] >= threshold - 1e-12);
        } else {
            prop_assert!(r1.max_violation > 0.0);
        }
    }

    /// Box bounds, feasibility flag consistency, budget accounting, and seed determinism for `constrained_bayesian_optimization`.
    #[test]
    fn cbo_proptest_bounds_determinism_and_feasibility(
        dim in 1usize..=4,
        lo in -5.0_f64..0.0_f64,
        span in 1.0_f64..6.0_f64,
        batch_size in 1usize..=3,
        seed in 1u64..10_000,
    ) {
        let bounds = vec![(lo, lo + span); dim];
        let threshold = lo + 0.4 * span;
        let cons = [BayesOptConstraint {
            fun: Arc::new(move |x: &Array1<f64>| threshold - x[0]),
        }];
        let run = || {
            constrained_bayesian_optimization(
                &sphere,
                &cons,
                ConstrainedBayesOptConfig {
                    bounds: bounds.clone(),
                    batch_size,
                    maxeval: 16 + 4 * dim,
                    seed: Some(seed),
                    ..Default::default()
                },
            )
            .expect("CBO should run")
        };
        let r1 = run();
        let r2 = run();

        prop_assert_eq!(&r1.x, &r2.x);
        prop_assert_eq!(r1.fun.to_bits(), r2.fun.to_bits());
        prop_assert_eq!(r1.feasible, r2.feasible);
        prop_assert_eq!(r1.nfev, r2.nfev);
        prop_assert_eq!(r1.nit, r2.nit);

        prop_assert!(r1.nfev <= 16 + 4 * dim);
        prop_assert!(r1.fun.is_finite());
        prop_assert_eq!(r1.x.len(), dim);
        for (d, &(b_lo, b_hi)) in bounds.iter().enumerate() {
            prop_assert!(r1.x[d].is_finite() && r1.x[d] >= b_lo - 1e-12 && r1.x[d] <= b_hi + 1e-12);
        }
        if r1.feasible {
            prop_assert_eq!(r1.max_violation, 0.0);
            prop_assert!(r1.x[0] >= threshold - 1e-12);
        } else {
            prop_assert!(r1.max_violation > 0.0);
        }
    }

    /// Randomized differential test: `cobra` and `constrained_bayesian_optimization`
    /// agree with the exact KKT minimum of randomized 2D constrained quadratics.
    #[test]
    fn differential_cobra_vs_cbo_on_constrained_quadratic(
        cx in -1.5_f64..1.5_f64,
        cy in -1.5_f64..1.5_f64,
        margin in 0.5_f64..2.0_f64,
        seed in 1u64..1_000,
    ) {
        // Minimize (x0 - cx)^2 + (x1 - cy)^2 s.t. (cx + margin) - x0 <= 0 on [-4, 4]^2.
        // Active constraint at x0* = cx + margin (inside [-4, 4]), x1* = cy -> f* = margin^2.
        let bounds = vec![(-4.0, 4.0), (-4.0, 4.0)];
        let x0_min = cx + margin;
        let expected_fun = margin * margin;
        let obj = move |x: &Array1<f64>| (x[0] - cx).powi(2) + (x[1] - cy).powi(2);

        let r_cobra = cobra(
            &obj,
            &[CobraConstraint {
                fun: Arc::new(move |x: &Array1<f64>| x0_min - x[0]),
            }],
            CobraConfig {
                bounds: bounds.clone(),
                maxeval: 45,
                seed: Some(seed),
                ..Default::default()
            },
        )
        .expect("cobra should solve quadratic");

        let r_cbo = constrained_bayesian_optimization(
            &obj,
            &[BayesOptConstraint {
                fun: Arc::new(move |x: &Array1<f64>| x0_min - x[0]),
            }],
            ConstrainedBayesOptConfig {
                bounds,
                maxeval: 45,
                seed: Some(seed),
                ..Default::default()
            },
        )
        .expect("CBO should solve quadratic");

        prop_assert!(r_cobra.feasible);
        prop_assert!(r_cbo.feasible);
        prop_assert!(
            (r_cobra.fun - expected_fun).abs() < 0.05,
            "cobra fun={} vs expected={expected_fun}", r_cobra.fun
        );
        prop_assert!(
            (r_cbo.fun - expected_fun).abs() < 0.05,
            "CBO fun={} vs expected={expected_fun}", r_cbo.fun
        );
        prop_assert!(
            (r_cobra.fun - r_cbo.fun).abs() < 0.05,
            "differential mismatch: cobra={} vs cbo={}", r_cobra.fun, r_cbo.fun
        );
    }
}
