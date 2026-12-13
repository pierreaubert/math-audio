//! Phase 4 Gate 2 & Gate 3 audit tests for `math-optimisation` DE core
//! (`differential_evolution`, `DifferentialEvolution`, `DECheckpointCallback`).

use math_audio_optimisation::{
    AdaptiveConfig, CallbackAction, DECheckpoint, DEConfigBuilder, DEError, DEReport,
    DETermination, DifferentialEvolution, Init, LShadeConfig, LinearPenalty, Mutation,
    PolishConfig, Strategy, differential_evolution,
};
use ndarray::{Array1, Array2, array};
use proptest::prelude::*;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_checkpoint_path(tag: &str) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "math_opt_p4_de_{tag}_{}_{n}.json",
        std::process::id()
    ))
}

fn sphere(x: &Array1<f64>) -> f64 {
    x.iter().map(|&xi| xi * xi).sum()
}

fn strategy_from_index(idx: usize) -> Strategy {
    const ALL: [Strategy; 16] = [
        Strategy::Best1Bin,
        Strategy::Best1Exp,
        Strategy::Rand1Bin,
        Strategy::Rand1Exp,
        Strategy::Rand2Bin,
        Strategy::Rand2Exp,
        Strategy::CurrentToBest1Bin,
        Strategy::CurrentToBest1Exp,
        Strategy::Best2Bin,
        Strategy::Best2Exp,
        Strategy::RandToBest1Bin,
        Strategy::RandToBest1Exp,
        Strategy::AdaptiveBin,
        Strategy::AdaptiveExp,
        Strategy::LShadeBin,
        Strategy::LShadeExp,
    ];
    ALL[idx % ALL.len()]
}

fn assert_reports_identical(a: &DEReport, b: &DEReport) {
    assert_eq!(a.x, b.x);
    assert_eq!(a.fun, b.fun);
    assert_eq!(a.success, b.success);
    assert_eq!(a.message, b.message);
    assert_eq!(a.nit, b.nit);
    assert_eq!(a.nfev, b.nfev);
    assert_eq!(a.population, b.population);
    assert_eq!(a.population_energies, b.population_energies);
    assert_eq!(a.termination, b.termination);
}

// ============================================================================
// Gate 2: Boundary regimes
// ============================================================================

#[test]
fn gate2_dim_zero_and_all_fixed_with_penalties_and_nonfinite() {
    // dim = 0
    let cfg0 = DEConfigBuilder::new().seed(1).maxiter(5).build().unwrap();
    let r0 = differential_evolution(&sphere, &[], cfg0).unwrap();
    assert_eq!(r0.termination, DETermination::AllFixed);
    assert_eq!(r0.x.len(), 0);
    assert_eq!(r0.fun, 0.0);
    assert_eq!(r0.nfev, 1);
    assert_eq!(r0.nit, 0);
    assert_eq!(r0.population.shape(), &[1, 0]);

    // All-fixed non-zero bounds with inequality penalty must evaluate penalty and record x in population
    let cfg_fixed = DEConfigBuilder::new()
        .seed(1)
        .maxiter(5)
        .add_penalty_ineq(|x| x[0] - 1.0, 10.0)
        .build()
        .unwrap();
    let r_fixed = differential_evolution(&sphere, &[(2.0, 2.0), (3.0, 3.0)], cfg_fixed).unwrap();
    assert_eq!(r_fixed.termination, DETermination::AllFixed);
    assert_eq!(r_fixed.x, array![2.0, 3.0]);
    assert_eq!(r_fixed.population.row(0).to_owned(), array![2.0, 3.0]);
    // sphere(2, 3) + 10 * (2 - 1)^2 = 13 + 10 = 23
    assert!((r_fixed.fun - 23.0).abs() < 1e-12, "got {}", r_fixed.fun);
    assert_eq!(r_fixed.population_energies[0], r_fixed.fun);

    // All-fixed with NaN objective sanitizes to +INFINITY
    let nan_fn = |_: &Array1<f64>| f64::NAN;
    let cfg_nan = DEConfigBuilder::new().seed(1).maxiter(5).build().unwrap();
    let r_nan = differential_evolution(&nan_fn, &[(1.0, 1.0)], cfg_nan).unwrap();
    assert_eq!(r_nan.fun, f64::INFINITY);
    assert_eq!(r_nan.population.row(0).to_owned(), array![1.0]);
}

#[test]
fn gate2_dim_1_2_10_and_mixed_fixed_free_bounds() {
    for dim in [1usize, 2, 10] {
        let bounds = vec![(-3.0, 3.0); dim];
        let cfg = DEConfigBuilder::new()
            .seed(42)
            .maxiter(60)
            .popsize(8)
            .strategy(Strategy::Best1Bin)
            .build()
            .unwrap();
        let rep = differential_evolution(&sphere, &bounds, cfg).unwrap();
        assert_eq!(rep.x.len(), dim);
        assert!(rep.fun.is_finite());
    }

    // Mixed fixed + free bounds
    let bounds_mixed = vec![(2.0, 2.0), (-5.0, 5.0), (-1.5, -1.5)];
    let cfg_mixed = DEConfigBuilder::new()
        .seed(11)
        .maxiter(80)
        .popsize(10)
        .enable_wls(true)
        .build()
        .unwrap();
    let rep_mixed = differential_evolution(&sphere, &bounds_mixed, cfg_mixed).unwrap();
    assert_eq!(rep_mixed.x[0], 2.0);
    assert_eq!(rep_mixed.x[2], -1.5);
    assert!(rep_mixed.x[1].abs() < 0.2);
}

#[test]
fn gate2_tiny_and_huge_domains() {
    // Tiny domain: width 1e-12
    let bounds_tiny = vec![(1.0, 1.0 + 1e-12), (-2.0 - 1e-12, -2.0)];
    let cfg_tiny = DEConfigBuilder::new()
        .seed(7)
        .maxiter(20)
        .popsize(6)
        .build()
        .unwrap();
    let rep_tiny = differential_evolution(&sphere, &bounds_tiny, cfg_tiny).unwrap();
    assert!(rep_tiny.x[0] >= 1.0 && rep_tiny.x[0] <= 1.0 + 1e-12);
    assert!(rep_tiny.x[1] >= -2.0 - 1e-12 && rep_tiny.x[1] <= -2.0);
    assert!(rep_tiny.fun.is_finite());

    // Huge domain: [-1e6, 1e6]
    let bounds_huge = vec![(-1e6, 1e6), (-1e6, 1e6)];
    let cfg_huge = DEConfigBuilder::new()
        .seed(7)
        .maxiter(120)
        .popsize(15)
        .strategy(Strategy::LShadeBin)
        .build()
        .unwrap();
    let rep_huge = differential_evolution(&sphere, &bounds_huge, cfg_huge).unwrap();
    assert!(rep_huge.fun.is_finite());
    for &xi in &rep_huge.x {
        assert!((-1e6..=1e6).contains(&xi));
    }
}

#[test]
fn gate2_invalid_bounds_and_x0_mismatch_rejected() {
    for bad_bounds in [
        vec![(f64::NAN, 1.0)],
        vec![(0.0, f64::INFINITY)],
        vec![(f64::NEG_INFINITY, 1.0)],
    ] {
        let cfg = DEConfigBuilder::new().seed(1).maxiter(5).build().unwrap();
        let err = differential_evolution(&sphere, &bad_bounds, cfg)
            .expect_err("non-finite bounds must fail");
        assert!(matches!(err, DEError::InvalidConfig { .. }), "{err:?}");
        let msg = err.to_string();
        assert!(msg.contains("must be finite"), "{msg}");
        assert!(!msg.contains('>'), "misleading message: {msg}");
    }

    let cfg = DEConfigBuilder::new().seed(1).maxiter(5).build().unwrap();
    assert!(matches!(
        differential_evolution(&sphere, &[(2.0, -1.0)], cfg),
        Err(DEError::InvalidBounds { index: 0, .. })
    ));

    assert!(matches!(
        DifferentialEvolution::new(&sphere, array![0.0], array![1.0, 2.0]),
        Err(DEError::BoundsMismatch {
            lower_len: 1,
            upper_len: 2
        })
    ));

    // x0 dimension mismatch must return Err(X0DimensionMismatch), never panic
    let cfg_x0_bad = DEConfigBuilder::new()
        .seed(1)
        .maxiter(5)
        .x0(array![0.0, 0.0, 0.0])
        .build()
        .unwrap();
    let res = differential_evolution(&sphere, &[(-1.0, 1.0), (-1.0, 1.0)], cfg_x0_bad);
    assert!(matches!(
        res,
        Err(DEError::X0DimensionMismatch {
            expected: 2,
            got: 3
        })
    ));

    // Non-finite x0 (NaN / +Inf / -Inf) must return Err(InvalidConfig) with 0 objective calls
    for bad_x0 in [
        array![f64::NAN, 0.0],
        array![f64::INFINITY, 0.0],
        array![f64::NEG_INFINITY, 0.0],
    ] {
        let calls = AtomicUsize::new(0);
        let guarded = |x: &Array1<f64>| {
            calls.fetch_add(1, Ordering::Relaxed);
            assert!(
                x.iter().all(|v| v.is_finite()),
                "non-finite x passed: {x:?}"
            );
            sphere(x)
        };
        let cfg_nan_x0 = DEConfigBuilder::new()
            .seed(1)
            .maxiter(0)
            .popsize(4)
            .x0(bad_x0.clone())
            .build()
            .unwrap();
        let res = differential_evolution(&guarded, &[(-1.0, 1.0), (-1.0, 1.0)], cfg_nan_x0);
        assert!(
            matches!(res, Err(DEError::InvalidConfig { .. })),
            "bad x0 {bad_x0:?}: {res:?}"
        );
        assert_eq!(calls.load(Ordering::Relaxed), 0);
    }

    // Non-finite seed_candidates are skipped safely and never reach the objective
    let guarded_seed = |x: &Array1<f64>| {
        assert!(
            x.iter().all(|v| v.is_finite()),
            "non-finite seed reached obj: {x:?}"
        );
        sphere(x)
    };
    let cfg_bad_seeds = DEConfigBuilder::new()
        .seed(1)
        .maxiter(2)
        .popsize(4)
        .seed_candidates(vec![
            array![f64::NAN, 0.0],
            array![f64::INFINITY, 0.0],
            array![0.0],
        ])
        .build()
        .unwrap();
    let rep_seeds =
        differential_evolution(&guarded_seed, &[(-1.0, 1.0), (-1.0, 1.0)], cfg_bad_seeds).unwrap();
    assert_eq!(rep_seeds.initial_seed_count, 0);
}

#[test]
fn gate2_all_infeasible_and_nan_penalties() {
    // All-infeasible objective returning +INFINITY everywhere
    let all_inf = |_: &Array1<f64>| f64::INFINITY;
    let cfg = DEConfigBuilder::new()
        .seed(5)
        .maxiter(5)
        .popsize(6)
        .build()
        .unwrap();
    let rep = differential_evolution(&all_inf, &[(-1.0, 1.0), (-1.0, 1.0)], cfg).unwrap();
    assert_eq!(rep.fun, f64::INFINITY);
    assert!(!rep.success);
    assert_eq!(rep.termination, DETermination::MaxIterations);

    // Inequality returning NaN everywhere on x < 0 must NOT beat feasible region x >= 0
    let obj = |x: &Array1<f64>| (x[0] + 2.0).powi(2) + x[1].powi(2);
    let cfg_nan_ineq = DEConfigBuilder::new()
        .seed(42)
        .maxiter(120)
        .popsize(15)
        .x0(array![-2.0, 0.0])
        .add_penalty_ineq(|x| -x[0].sqrt(), 100.0)
        .build()
        .unwrap();
    let rep_nan_ineq =
        differential_evolution(&obj, &[(-3.0, 3.0), (-2.0, 2.0)], cfg_nan_ineq).unwrap();
    assert!(
        rep_nan_ineq.x[0] >= -1e-6,
        "NaN constraint leaked to x={:?}",
        rep_nan_ineq.x
    );
    assert!(
        (rep_nan_ineq.fun - 4.0).abs() < 0.1,
        "fun={}",
        rep_nan_ineq.fun
    );

    // Linear penalty with NaN matrix entry must be treated as infeasible (+Inf), not 0 penalty
    let lp_nan = LinearPenalty {
        a: Array2::from_shape_vec((1, 2), vec![f64::NAN, 0.0]).unwrap(),
        lb: array![-1.0],
        ub: array![1.0],
        weight: 100.0,
    };
    let cfg_lp_nan = DEConfigBuilder::new()
        .seed(3)
        .maxiter(3)
        .popsize(5)
        .linear_penalty(lp_nan)
        .build()
        .unwrap();
    let rep_lp_nan =
        differential_evolution(&sphere, &[(-2.0, 2.0), (-2.0, 2.0)], cfg_lp_nan).unwrap();
    assert_eq!(rep_lp_nan.fun, f64::INFINITY);
}

#[test]
fn gate2_maxeval_zero_one_and_lshade_np_final_guards() {
    for maxeval in [0usize, 1] {
        let cfg = DEConfigBuilder::new()
            .seed(1)
            .maxiter(5)
            .maxeval(maxeval)
            .build()
            .unwrap();
        let res = differential_evolution(&sphere, &[(-1.0, 1.0)], cfg);
        assert!(matches!(res, Err(DEError::InvalidConfig { .. })));
    }

    // L-SHADE np_final < 4 must be rejected cleanly
    for bad_np_final in [0usize, 1, 2, 3] {
        let cfg = DEConfigBuilder::new()
            .seed(1)
            .maxiter(5)
            .strategy(Strategy::LShadeBin)
            .lshade(LShadeConfig {
                np_final: bad_np_final,
                ..Default::default()
            })
            .build()
            .unwrap();
        let res = differential_evolution(&sphere, &[(-1.0, 1.0), (-1.0, 1.0)], cfg);
        assert!(matches!(
            res,
            Err(DEError::PopulationTooSmall { pop_size }) if pop_size == bad_np_final
        ));
    }

    // L-SHADE np_final > initial_npop and arc_rate == 0.0 must both pass checkpoint barriers
    for (np_final, arc_rate) in [(25usize, 2.1), (4, 0.0)] {
        let cfg = DEConfigBuilder::new()
            .seed(9)
            .maxiter(4)
            .strategy(Strategy::LShadeBin)
            .lshade(LShadeConfig {
                np_init: 10,
                np_final,
                p: 0.2,
                arc_rate,
                memory_size: 4,
            })
            .build()
            .unwrap();
        let mut solver =
            DifferentialEvolution::new(&sphere, array![-2.0, -2.0], array![2.0, 2.0]).unwrap();
        *solver.config_mut() = cfg;
        let mut count = 0usize;
        let rep = solver
            .solve_with_checkpoint(
                None,
                "lshade-edge-case",
                Some(&mut |_| {
                    count += 1;
                    Ok(())
                }),
            )
            .unwrap();
        assert!(count >= 2);
        assert!(rep.fun.is_finite());
    }
}

#[test]
fn gate2_all_16_strategies_and_config_variants() {
    for idx in 0..16 {
        let strategy = strategy_from_index(idx);
        let init = if idx % 2 == 0 {
            Init::LatinHypercube
        } else {
            Init::Random
        };
        let parallel = idx % 3 == 0;
        let cfg = DEConfigBuilder::new()
            .seed(100 + idx as u64)
            .maxiter(25)
            .popsize(6)
            .strategy(strategy)
            .init(init)
            .enable_parallel(parallel)
            .mutation(Mutation::Factor(0.7))
            .recombination(0.8)
            .build()
            .unwrap();
        let rep = differential_evolution(&sphere, &[(-2.0, 2.0), (-2.0, 2.0)], cfg).unwrap();
        assert!(rep.fun.is_finite(), "strategy={strategy:?}");
        assert!(rep.nfev > 0);
    }

    // Integrality at maxiter = 0 and with polish enabled
    let obj = |x: &Array1<f64>| (x[0] - 2.4).powi(2) + (x[1] - 1.7).powi(2);
    let cfg_zero = DEConfigBuilder::new()
        .seed(12)
        .maxiter(0)
        .popsize(8)
        .integrality(vec![true, true])
        .build()
        .unwrap();
    let r_zero = differential_evolution(&obj, &[(0.0, 4.0), (0.0, 4.0)], cfg_zero).unwrap();
    assert_eq!(r_zero.x[0], r_zero.x[0].round());
    assert_eq!(r_zero.x[1], r_zero.x[1].round());
    assert!((r_zero.fun - obj(&r_zero.x)).abs() < 1e-12);

    let cfg_pol = DEConfigBuilder::new()
        .seed(12)
        .maxiter(80)
        .popsize(10)
        .integrality(vec![true, false])
        .polish(PolishConfig {
            enabled: true,
            maxeval: 50,
        })
        .build()
        .unwrap();
    let r_pol = differential_evolution(&obj, &[(0.0, 4.0), (0.0, 4.0)], cfg_pol).unwrap();
    assert_eq!(r_pol.x[0], r_pol.x[0].round());
    assert!((r_pol.fun - 0.16).abs() < 1e-3, "fun={}", r_pol.fun);

    // Plateau window = 0 clamps reported window to 1
    let constant = |_: &Array1<f64>| 1.0;
    let cfg_plat0 = DEConfigBuilder::new()
        .seed(4)
        .popsize(4)
        .maxiter(5)
        .plateau_generations(0)
        .build()
        .unwrap();
    let r_plat0 = differential_evolution(&constant, &[(-1.0, 1.0)], cfg_plat0).unwrap();
    assert_eq!(
        r_plat0.termination,
        DETermination::Plateau {
            window_generations: 1
        }
    );

    // Checkpoint callback error propagates as DEError::CheckpointSave
    let mut solver =
        DifferentialEvolution::new(&sphere, array![-2.0, -2.0], array![2.0, 2.0]).unwrap();
    *solver.config_mut() = DEConfigBuilder::new().seed(1).maxiter(5).build().unwrap();
    let err = solver
        .solve_with_checkpoint(None, "save-fail", Some(&mut |_| Err("disk full".into())))
        .unwrap_err();
    assert!(matches!(err, DEError::CheckpointSave { .. }));

    // Callback Stop
    let cfg_cb = DEConfigBuilder::new()
        .seed(1)
        .maxiter(20)
        .tol(0.0)
        .atol(0.0)
        .callback(Box::new(|inter| {
            if inter.iter >= 2 {
                CallbackAction::Stop
            } else {
                CallbackAction::Continue
            }
        }))
        .build()
        .unwrap();
    let r_cb = differential_evolution(&sphere, &[(-2.0, 2.0), (-2.0, 2.0)], cfg_cb).unwrap();
    assert_eq!(r_cb.termination, DETermination::CallbackStop);
    assert_eq!(r_cb.nit, 2);
}

// ============================================================================
// Gate 3: Randomized differential tests / proptest invariants
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// DETERMINISM: fixed seed yields bit-identical DEReport across Strategy, Init, and parallel modes.
    #[test]
    fn proptest_determinism_fixed_seed(
        strategy_idx in 0usize..16,
        dim in 1usize..=4,
        seed in 1u64..100_000,
        use_random_init in any::<bool>(),
        parallel in any::<bool>(),
    ) {
        let strategy = strategy_from_index(strategy_idx);
        let init = if use_random_init { Init::Random } else { Init::LatinHypercube };
        let bounds = vec![(-3.0, 3.0); dim];

        let make_cfg = || {
            let mut b = DEConfigBuilder::new()
                .seed(seed)
                .maxiter(8)
                .popsize(6)
                .strategy(strategy)
                .init(init)
                .enable_parallel(parallel);
            if matches!(strategy, Strategy::LShadeBin | Strategy::LShadeExp) {
                b = b.lshade(LShadeConfig {
                    np_init: 6,
                    np_final: 4,
                    p: 0.2,
                    arc_rate: 1.5,
                    memory_size: 4,
                });
            }
            b.build().unwrap()
        };

        let r1 = differential_evolution(&sphere, &bounds, make_cfg()).unwrap();
        let r2 = differential_evolution(&sphere, &bounds, make_cfg()).unwrap();
        assert_reports_identical(&r1, &r2);
    }

    /// BOX BOUNDS: final solution and full population stay strictly within arbitrary [lo, hi].
    #[test]
    fn proptest_strict_box_bounds(
        lo0 in -100.0_f64..50.0_f64,
        span0 in 1e-12_f64..1000.0_f64,
        lo1 in -100.0_f64..50.0_f64,
        span1 in 0.0_f64..1000.0_f64,
        strategy_idx in 0usize..16,
        seed in 1u64..10_000,
        wls in any::<bool>(),
    ) {
        let bounds = vec![(lo0, lo0 + span0), (lo1, lo1 + span1)];
        let strategy = strategy_from_index(strategy_idx);
        // Optimum deliberately placed outside box to stress clamping
        let target = [lo0 + span0 + 50.0, lo1 - 50.0];
        let obj = |x: &Array1<f64>| (x[0] - target[0]).powi(2) + (x[1] - target[1]).powi(2);

        let mut b = DEConfigBuilder::new()
            .seed(seed)
            .maxiter(12)
            .popsize(6)
            .strategy(strategy)
            .enable_wls(wls);
        if matches!(strategy, Strategy::LShadeBin | Strategy::LShadeExp) {
            b = b.lshade(LShadeConfig {
                np_init: 8,
                np_final: 4,
                ..Default::default()
            });
        }
        let rep = differential_evolution(&obj, &bounds, b.build().unwrap()).unwrap();
        for (d, &(lo, hi)) in bounds.iter().enumerate() {
            prop_assert!(rep.x[d].is_finite() && rep.x[d] >= lo && rep.x[d] <= hi);
            for row in rep.population.rows() {
                prop_assert!(row[d].is_finite() && row[d] >= lo && row[d] <= hi);
            }
        }
    }

    /// FEASIBILITY DOMINANCE: NaN / penalized infeasible candidates never beat feasible candidates.
    #[test]
    fn proptest_constraint_feasibility_dominance(
        seed in 1u64..10_000,
        threshold in 0.2_f64..1.5_f64,
    ) {
        let obj = |x: &Array1<f64>| (x[0] + 2.0).powi(2) + x[1].powi(2);
        let cfg = DEConfigBuilder::new()
            .seed(seed)
            .maxiter(60)
            .popsize(12)
            // Constraint requires x[0] >= threshold; returns NaN for x[0] < 0 and positive for x[0] < threshold
            .add_penalty_ineq(move |x| {
                if x[0] < 0.0 {
                    f64::NAN
                } else {
                    threshold - x[0]
                }
            }, 1e4)
            .build()
            .unwrap();
        let rep = differential_evolution(&obj, &[(-2.0, 3.0), (-2.0, 2.0)], cfg).unwrap();
        prop_assert!(rep.fun.is_finite());
        prop_assert!(
            rep.x[0] >= threshold - 0.1,
            "constraint violated: x[0]={} < threshold={threshold}",
            rep.x[0]
        );
    }

    /// CHECKPOINT EQUIVALENCE: save JSON to disk (std::env::temp_dir) at barrier and resume yields bit-identical report.
    #[test]
    fn proptest_checkpoint_save_resume_equivalence(
        strategy_idx in 0usize..16,
        seed in 1u64..10_000,
        barrier_gen in 0usize..=4,
        parallel in any::<bool>(),
    ) {
        let strategy = strategy_from_index(strategy_idx);
        let maxiter = 8usize;
        let make_cfg = || {
            let mut b = DEConfigBuilder::new()
                .seed(seed)
                .maxiter(maxiter)
                .popsize(6)
                .tol(0.0)
                .atol(0.0)
                .strategy(strategy)
                .enable_parallel(parallel);
            if matches!(strategy, Strategy::LShadeBin | Strategy::LShadeExp) {
                b = b.lshade(LShadeConfig {
                    np_init: 8,
                    np_final: 4,
                    p: 0.2,
                    arc_rate: 1.5,
                    memory_size: 4,
                });
            }
            if matches!(strategy, Strategy::AdaptiveBin | Strategy::AdaptiveExp) {
                b = b.adaptive(AdaptiveConfig {
                    adaptive_mutation: true,
                    ..Default::default()
                });
            }
            b.build().unwrap()
        };

        let mut uninterrupted =
            DifferentialEvolution::new(&sphere, array![-2.5, -2.0], array![2.5, 2.0]).unwrap();
        *uninterrupted.config_mut() = make_cfg();
        let expected = uninterrupted.solve();

        let ckpt_path = unique_temp_checkpoint_path("proptest");
        let mut solver =
            DifferentialEvolution::new(&sphere, array![-2.5, -2.0], array![2.5, 2.0]).unwrap();
        *solver.config_mut() = make_cfg();
        let mut save_cb = |ckpt: &DECheckpoint| -> std::result::Result<(), String> {
            if ckpt.generation == barrier_gen {
                let bytes = serde_json::to_vec(ckpt).map_err(|e| e.to_string())?;
                std::fs::write(&ckpt_path, bytes).map_err(|e| e.to_string())?;
                return Err("intentional barrier stop".to_owned());
            }
            Ok(())
        };
        let _ = solver.solve_with_checkpoint(None, "p4-proptest-ckpt", Some(&mut save_cb));

        let loaded_bytes = std::fs::read(&ckpt_path).expect("checkpoint written");
        let _ = std::fs::remove_file(&ckpt_path);
        let loaded_ckpt: DECheckpoint =
            serde_json::from_slice(&loaded_bytes).expect("valid checkpoint json");

        let mut resumed =
            DifferentialEvolution::new(&sphere, array![-2.5, -2.0], array![2.5, 2.0]).unwrap();
        *resumed.config_mut() = make_cfg();
        let actual = resumed
            .solve_with_checkpoint(Some(&loaded_ckpt), "p4-proptest-ckpt", None)
            .expect("resume succeeds");
        assert_reports_identical(&expected, &actual);
    }

    /// L-SHADE MONOTONICITY: population size NP is non-increasing across generations and bounded in [np_final, initial_npop],
    /// and archive length never exceeds capacity.
    #[test]
    fn proptest_lshade_population_and_archive_monotonicity(
        dim in 1usize..=4,
        np_init in 6usize..=18,
        np_final in 4usize..=6,
        maxiter in 5usize..=20,
        use_exp in any::<bool>(),
        seed in 1u64..10_000,
    ) {
        let strategy = if use_exp { Strategy::LShadeExp } else { Strategy::LShadeBin };
        let lshade = LShadeConfig {
            np_init,
            np_final,
            p: 0.15,
            arc_rate: 2.1,
            memory_size: 5,
        };
        let initial_npop = lshade.initial_population_size(dim);
        let cfg = DEConfigBuilder::new()
            .seed(seed)
            .maxiter(maxiter)
            .tol(0.0)
            .atol(0.0)
            .strategy(strategy)
            .lshade(lshade)
            .build()
            .unwrap();

        let lower = Array1::from_elem(dim, -3.0);
        let upper = Array1::from_elem(dim, 3.0);
        let mut solver = DifferentialEvolution::new(&sphere, lower, upper).unwrap();
        *solver.config_mut() = cfg;

        let mut pop_sizes = Vec::new();
        let mut archive_ok = true;
        let mut cb = |ckpt: &DECheckpoint| -> std::result::Result<(), String> {
            pop_sizes.push(ckpt.population.len());
            if let Some(arch) = &ckpt.archive
                && arch.solutions.len() > arch.capacity
            {
                archive_ok = false;
            }
            Ok(())
        };
        let rep = solver
            .solve_with_checkpoint(None, "lshade-monotonicity", Some(&mut cb))
            .unwrap();
        prop_assert!(archive_ok);
        prop_assert!(!pop_sizes.is_empty());
        prop_assert_eq!(pop_sizes[0], initial_npop);
        for w in pop_sizes.windows(2) {
            prop_assert!(w[1] <= w[0], "L-SHADE NP increased: {} -> {}", w[0], w[1]);
        }
        let min_np = *pop_sizes.last().unwrap();
        prop_assert!(min_np >= np_final.min(initial_npop));
        prop_assert!(rep.population.nrows() == min_np);
    }
}
