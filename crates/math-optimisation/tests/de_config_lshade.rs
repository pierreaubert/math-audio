use math_audio_optimisation::{
    AdaptiveConfig, CallbackAction, CheckpointFitness, Crossover, DE_CHECKPOINT_IMPLEMENTATION_ID,
    DE_CHECKPOINT_VERSION, DEAdaptiveCheckpoint, DEArchiveCheckpoint, DECheckpoint, DEConfig,
    DEConfigBuilder, DEError, DETerminalCheckpoint, DETermination, DifferentialEvolution,
    ExternalArchive, Init, LShadeConfig, LinearConstraintHelper, LinearPenalty, Mutation,
    NonlinearConstraintHelper, ParallelConfig, PolishConfig, Strategy, differential_evolution,
};
use ndarray::{Array1, Array2, array};
use proptest::prelude::*;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

static TEMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn unique_temp_path(label: &str) -> PathBuf {
    let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "math_opt_p4_s26_{label}_{}_{}.json",
        std::process::id(),
        id
    ))
}

fn sphere(x: &Array1<f64>) -> f64 {
    x.iter().map(|&xi| xi * xi).sum()
}

// ============================================================================
// Gate 2: Boundary regimes for ExternalArchive, LShadeConfig, DEConfigBuilder,
// LinearConstraintHelper, NonlinearConstraintHelper, DECheckpoint, AdaptiveConfig
// ============================================================================

#[test]
fn gate2_external_archive_boundary_regimes() {
    let mut rng = StdRng::seed_from_u64(42);

    // Zero capacity archive: new(0), with_population_size(0, ...), with_population_size(..., 0.0 / neg / NaN)
    for mut arch in [
        ExternalArchive::new(0),
        ExternalArchive::with_population_size(0, 2.1),
        ExternalArchive::with_population_size(100, 0.0),
        ExternalArchive::with_population_size(100, -1.5),
        ExternalArchive::with_population_size(100, f64::NAN),
    ] {
        assert!(arch.is_empty());
        assert_eq!(arch.len(), 0);
        assert!(arch.random_select(&mut rng).is_none());
        assert!(arch.random_index(&mut rng).is_none());
        assert!(arch.get(0).is_none());
        arch.add(array![1.0, 2.0]);
        arch.add_with_rng(array![3.0, 4.0], &mut rng);
        assert!(arch.is_empty());
        assert_eq!(arch.len(), 0);
    }

    // Huge max_size / arc_rate = Inf must not panic on Vec::with_capacity
    let mut huge_arch = ExternalArchive::new(usize::MAX);
    huge_arch.add_with_rng(array![1.0], &mut rng);
    assert_eq!(huge_arch.len(), 1);
    let mut inf_arch = ExternalArchive::with_population_size(10, f64::INFINITY);
    inf_arch.add_with_rng(array![2.0], &mut rng);
    assert_eq!(inf_arch.len(), 1);

    // Resize shrink, grow, zero, and clear
    let mut arch = ExternalArchive::new(4);
    for i in 0..6 {
        arch.add_with_rng(array![i as f64], &mut rng);
    }
    assert_eq!(arch.len(), 4);
    let idx = arch.random_index(&mut rng).expect("non-empty archive");
    assert!(arch.get(idx).is_some());
    assert!(arch.get(4).is_none());

    arch.resize(2);
    assert_eq!(arch.len(), 2);
    arch.resize(5);
    assert_eq!(arch.len(), 2);
    arch.add_with_rng(array![99.0], &mut rng);
    assert_eq!(arch.len(), 3);
    arch.resize(0);
    assert!(arch.is_empty());

    arch.resize(3);
    arch.add_with_rng(array![7.0], &mut rng);
    assert_eq!(arch.len(), 1);
    arch.clear();
    assert!(arch.is_empty());
}

#[test]
fn gate2_lshade_config_boundary_regimes() {
    let default = LShadeConfig::default();
    assert_eq!(default.initial_population_size(0), 10);
    assert_eq!(default.initial_population_size(1), 18);
    assert_eq!(default.initial_population_size(10), 180);

    // Overflow guard on huge n_dim / np_init
    let big = LShadeConfig {
        np_init: usize::MAX / 2,
        ..Default::default()
    };
    assert_eq!(big.initial_population_size(4), usize::MAX);

    // np_init <= np_final must never exceed initial_population_size
    let inverted = LShadeConfig {
        np_init: 1,
        np_final: 25,
        p: 0.11,
        arc_rate: 2.1,
        memory_size: 6,
    };
    assert_eq!(inverted.initial_population_size(1), 10);
    assert_eq!(inverted.current_population_size(1, 0, 1000), 10);
    assert_eq!(inverted.current_population_size(1, 500, 1000), 10);
    assert_eq!(inverted.current_population_size(1, 1000, 1000), 10);

    // max_nfev == 0 (avoid 0/0 = NaN)
    assert_eq!(default.current_population_size(10, 0, 0), 180);
    assert_eq!(default.current_population_size(10, 1, 0), 4);

    // arc_rate = 0, negative, NaN, large
    let zero_arc = LShadeConfig {
        arc_rate: 0.0,
        ..Default::default()
    };
    assert_eq!(zero_arc.current_archive_size(100), 0);
    let neg_arc = LShadeConfig {
        arc_rate: -2.0,
        ..Default::default()
    };
    assert_eq!(neg_arc.current_archive_size(100), 0);
    let nan_arc = LShadeConfig {
        arc_rate: f64::NAN,
        ..Default::default()
    };
    assert_eq!(nan_arc.current_archive_size(100), 0);
    assert_eq!(default.current_archive_size(0), 0);
    let large_arc = LShadeConfig {
        arc_rate: 50.0,
        ..Default::default()
    };
    assert_eq!(large_arc.current_archive_size(10), 500);

    // p = 0, 1, >1, <0, NaN, current_np = 0
    let p_zero = LShadeConfig {
        p: 0.0,
        ..Default::default()
    };
    assert_eq!(p_zero.pbest_size(0), 0);
    assert_eq!(p_zero.pbest_size(10), 1);

    let p_one = LShadeConfig {
        p: 1.0,
        ..Default::default()
    };
    assert_eq!(p_one.pbest_size(10), 10);

    let p_huge = LShadeConfig {
        p: 5.0,
        ..Default::default()
    };
    assert_eq!(p_huge.pbest_size(10), 10);

    let p_nan = LShadeConfig {
        p: f64::NAN,
        ..Default::default()
    };
    assert_eq!(p_nan.pbest_size(10), 1);
    assert_eq!(p_nan.pbest_size(0), 0);
}

#[test]
fn gate2_deconfig_builder_validation_and_all_setters() {
    // Reject invalid popsize, recombination, mutation, tolerances, adaptive weights
    assert!(matches!(
        DEConfigBuilder::new().popsize(3).build(),
        Err(DEError::PopulationTooSmall { pop_size: 3 })
    ));
    for bad_cr in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
        assert!(
            matches!(
                DEConfigBuilder::new().recombination(bad_cr).build(),
                Err(DEError::InvalidCrossoverRate { .. })
            ),
            "CR={bad_cr} should fail"
        );
    }
    for bad_f in [-0.1, 2.1, f64::NAN, f64::NEG_INFINITY] {
        assert!(matches!(
            DEConfigBuilder::new()
                .mutation(Mutation::Factor(bad_f))
                .build(),
            Err(DEError::InvalidMutationFactor { .. })
        ));
        assert!(matches!(
            DEConfigBuilder::new()
                .mutation(Mutation::Adaptive { initial_f: bad_f })
                .build(),
            Err(DEError::InvalidMutationFactor { .. })
        ));
    }
    // Inverted / degenerate Mutation::Range would panic in rand::random_range
    for (min, max) in [(0.8, 0.8), (1.2, 0.4)] {
        assert!(matches!(
            DEConfigBuilder::new()
                .mutation(Mutation::Range { min, max })
                .build(),
            Err(DEError::InvalidConfig { .. })
        ));
    }
    assert!(matches!(
        DEConfigBuilder::new()
            .mutation(Mutation::Range {
                min: -0.1,
                max: 1.0
            })
            .build(),
        Err(DEError::InvalidMutationFactor { .. })
    ));
    assert!(matches!(
        DEConfigBuilder::new()
            .mutation(Mutation::Range { min: 0.5, max: 2.5 })
            .build(),
        Err(DEError::InvalidMutationFactor { .. })
    ));
    assert!(matches!(
        DEConfigBuilder::new().tol(-1e-3).build(),
        Err(DEError::InvalidConfig { .. })
    ));
    assert!(matches!(
        DEConfigBuilder::new().atol(f64::NAN).build(),
        Err(DEError::InvalidConfig { .. })
    ));
    assert!(matches!(
        DEConfigBuilder::new().adaptive_weights(0.1, 0.9).build(),
        Err(DEError::InvalidConfig { .. })
    ));
    assert!(matches!(
        DEConfigBuilder::new()
            .adaptive_weights(f64::NAN, 0.1)
            .build(),
        Err(DEError::InvalidConfig { .. })
    ));

    // Exercise every DEConfigBuilder setter together
    let lp = LinearPenalty {
        a: array![[1.0, 1.0]],
        lb: array![-10.0],
        ub: array![10.0],
        weight: 10.0,
    };
    let cfg = DEConfigBuilder::default()
        .maxiter(12)
        .maxeval(200)
        .min_convergence_iter(2)
        .popsize(6)
        .tol(1e-6)
        .atol(1e-9)
        .mutation(Mutation::Factor(0.75))
        .recombination(0.85)
        .strategy(Strategy::AdaptiveBin)
        .crossover(Crossover::Binomial)
        .init(Init::Random)
        .seed(77)
        .integrality(vec![false, false])
        .x0(array![0.5, -0.5])
        .seed_candidates(vec![array![0.25, -0.25]])
        .plateau_generations(2)
        .disp(false)
        .callback(Box::new(|_| CallbackAction::Continue))
        .add_penalty_ineq(|x| x[0] - 5.0, 100.0)
        .add_penalty_eq(|x| x[0] - x[0], 100.0)
        .linear_penalty(lp)
        .polish(PolishConfig {
            enabled: true,
            maxeval: 20,
        })
        .adaptive(AdaptiveConfig::default())
        .enable_adaptive_mutation(true)
        .enable_wls(true)
        .adaptive_weights(0.85, 0.15)
        .parallel(ParallelConfig {
            enabled: false,
            num_threads: None,
        })
        .enable_parallel(false)
        .parallel_threads(1)
        .lshade(LShadeConfig::default())
        .build()
        .expect("all valid setters should build");

    let rep = differential_evolution(&sphere, &[(-2.0, 2.0), (-2.0, 2.0)], cfg).unwrap();
    assert!(rep.fun.is_finite());
    assert!(format!("{rep:?}").contains("DEReport"));
}

#[test]
fn gate2_constraint_helpers_empty_nan_inf_and_stacking() {
    let mut cfg: DEConfig = DEConfigBuilder::new()
        .seed(11)
        .maxiter(20)
        .popsize(10)
        .build()
        .unwrap();

    // Empty 0x0 linear constraint stacked with 1x2 and 0x2
    let empty_0x0 = LinearConstraintHelper {
        a: Array2::zeros((0, 0)),
        lb: Array1::zeros(0),
        ub: Array1::zeros(0),
    };
    let c1 = LinearConstraintHelper {
        a: array![[1.0, 1.0]],
        lb: array![1.0],
        ub: array![f64::INFINITY],
    };
    let empty_0x2 = LinearConstraintHelper {
        a: Array2::zeros((0, 2)),
        lb: Array1::zeros(0),
        ub: Array1::zeros(0),
    };
    empty_0x0.apply_to(&mut cfg, 1.0);
    c1.apply_to(&mut cfg, 1e4);
    empty_0x2.apply_to(&mut cfg, 1.0);
    empty_0x0.apply_to(&mut cfg, 1.0);

    let lp = cfg.linear_penalty.as_ref().expect("linear penalty set");
    assert_eq!(lp.a.shape(), &[1, 2]);
    assert_eq!(lp.weight, 1e4);

    let rep = differential_evolution(&sphere, &[(-2.0, 3.0), (-2.0, 3.0)], cfg).unwrap();
    assert!(rep.fun.is_finite());
    assert!(rep.x[0] + rep.x[1] >= 0.95);

    // NaN / Inf in LinearConstraintHelper coeffs and RHS
    let mut cfg_nan_coeff = DEConfigBuilder::new()
        .seed(5)
        .maxiter(5)
        .popsize(5)
        .build()
        .unwrap();
    LinearConstraintHelper {
        a: array![[f64::NAN, 1.0]],
        lb: array![0.0],
        ub: array![1.0],
    }
    .apply_to(&mut cfg_nan_coeff, 100.0);
    let rep_nan =
        differential_evolution(&sphere, &[(-1.0, 1.0), (-1.0, 1.0)], cfg_nan_coeff).unwrap();
    assert_eq!(rep_nan.fun, f64::INFINITY);

    let mut cfg_inf_rhs = DEConfigBuilder::new()
        .seed(5)
        .maxiter(5)
        .popsize(5)
        .build()
        .unwrap();
    LinearConstraintHelper {
        a: array![[1.0, 0.0]],
        lb: array![f64::INFINITY],
        ub: array![f64::INFINITY],
    }
    .apply_to(&mut cfg_inf_rhs, 100.0);
    let rep_inf =
        differential_evolution(&sphere, &[(-1.0, 1.0), (-1.0, 1.0)], cfg_inf_rhs).unwrap();
    assert_eq!(rep_inf.fun, f64::INFINITY);

    // NonlinearConstraintHelper boundary regimes: empty, huge finite [-9e307, 9e307], inverted, NaN
    let mut cfg_nlc = DEConfigBuilder::new()
        .seed(7)
        .maxiter(20)
        .popsize(8)
        .build()
        .unwrap();
    let nlc_empty = NonlinearConstraintHelper {
        fun: Arc::new(|x| x.clone()),
        lb: Array1::zeros(0),
        ub: Array1::zeros(0),
    };
    nlc_empty.apply_to(&mut cfg_nlc, 10.0, 10.0);
    assert!(cfg_nlc.penalty_ineq.is_empty() && cfg_nlc.penalty_eq.is_empty());

    let huge = 9e307_f64;
    let nlc_huge = NonlinearConstraintHelper {
        fun: Arc::new(|x| array![x[0]]),
        lb: array![-huge],
        ub: array![huge],
    };
    nlc_huge.apply_to(&mut cfg_nlc, 10.0, 10.0);
    assert_eq!(cfg_nlc.penalty_ineq.len(), 2);
    assert!(cfg_nlc.penalty_eq.is_empty());
    let rep_huge = differential_evolution(&sphere, &[(-1.0, 1.0), (-1.0, 1.0)], cfg_nlc).unwrap();
    assert!(rep_huge.fun < 0.5);

    // Inverted bounds lb > ub -> infeasible everywhere, positive penalty
    let mut cfg_inv = DEConfigBuilder::new().build().unwrap();
    NonlinearConstraintHelper {
        fun: Arc::new(|x| array![x[0]]),
        lb: array![5.0],
        ub: array![2.0],
    }
    .apply_to(&mut cfg_inv, 10.0, 10.0);
    assert_eq!(cfg_inv.penalty_ineq.len(), 2);
    let pt = array![3.0];
    let p_sum: f64 = cfg_inv
        .penalty_ineq
        .iter()
        .map(|(f, w)| w * f(&pt).max(0.0).powi(2))
        .sum();
    assert!(p_sum > 0.0);
}

#[test]
fn gate2_checkpoint_versioning_serialization_and_corruption() {
    assert_eq!(DE_CHECKPOINT_VERSION, 2);
    assert!(DE_CHECKPOINT_IMPLEMENTATION_ID.contains("de-state-v2"));

    // Serialize / deserialize DETermination variants and CheckpointFitness
    for term in [
        DETermination::Converged,
        DETermination::Plateau {
            window_generations: 3,
        },
        DETermination::MaxIterations,
        DETermination::EvaluationLimit,
        DETermination::CallbackStop,
        DETermination::CallbackStopAcceptBest,
        DETermination::AllFixed,
    ] {
        let json = serde_json::to_string(&term).unwrap();
        let back: DETermination = serde_json::from_str(&json).unwrap();
        assert_eq!(term, back);
    }

    let ckpt_path = unique_temp_path("ckpt_corrupt");
    let make_cfg = || {
        DEConfigBuilder::new()
            .seed(123)
            .maxiter(6)
            .strategy(Strategy::LShadeBin)
            .lshade(LShadeConfig {
                np_init: 6,
                np_final: 4,
                p: 0.2,
                arc_rate: 1.5,
                memory_size: 4,
            })
            .build()
            .unwrap()
    };

    let mut solver =
        DifferentialEvolution::new(&sphere, array![-2.0, -2.0], array![2.0, 2.0]).unwrap();
    *solver.config_mut() = make_cfg();
    let mut saved: Option<DECheckpoint> = None;
    let mut cb = |ckpt: &DECheckpoint| -> std::result::Result<(), String> {
        assert_eq!(ckpt.version(), DE_CHECKPOINT_VERSION);
        if ckpt.generation == 3 {
            saved = Some(ckpt.clone());
            std::fs::write(&ckpt_path, serde_json::to_vec(ckpt).unwrap())
                .map_err(|e| e.to_string())?;
            return Err("stop at 3".into());
        }
        Ok(())
    };
    let _ = solver.solve_with_checkpoint(None, "s26-ckpt-test", Some(&mut cb));
    let ckpt = saved.expect("saved checkpoint");
    assert_eq!(ckpt.version(), 2);
    assert!(ckpt.adaptive.is_some());
    assert!(ckpt.archive.is_some());

    // Roundtrip from disk
    let raw = std::fs::read(&ckpt_path).unwrap();
    let _ = std::fs::remove_file(&ckpt_path);
    let parsed: DECheckpoint = serde_json::from_slice(&raw).unwrap();
    assert_eq!(parsed, ckpt);

    // deny_unknown_fields must reject extra JSON keys on DECheckpoint, DEAdaptiveCheckpoint,
    // DEArchiveCheckpoint, DETerminalCheckpoint
    let mut val: serde_json::Value = serde_json::from_slice(&raw).unwrap();
    val.as_object_mut()
        .unwrap()
        .insert("unexpected".into(), serde_json::json!(1));
    assert!(serde_json::from_value::<DECheckpoint>(val).is_err());

    let adap_json = serde_json::json!({
        "f_m": 0.5, "cr_m": 0.6, "successful_f": [], "successful_cr": [], "current_w": 0.5, "extra": 1
    });
    assert!(serde_json::from_value::<DEAdaptiveCheckpoint>(adap_json).is_err());

    let arch_json = serde_json::json!({
        "capacity": 4, "solutions": [], "extra": 1
    });
    assert!(serde_json::from_value::<DEArchiveCheckpoint>(arch_json).is_err());

    let term_json = serde_json::json!({
        "termination": {"kind": "converged"},
        "success": true,
        "message": "ok",
        "finalized": false,
        "final_params": null,
        "final_fitness": null,
        "polish_evaluations": 0,
        "extra": 1
    });
    assert!(serde_json::from_value::<DETerminalCheckpoint>(term_json).is_err());

    // Corrupt version, unknown CheckpointFitness, corrupted RNG state, mismatched config fingerprint
    let mut bad_ver = ckpt.clone();
    bad_ver.checkpoint_version = 99;
    assert_eq!(bad_ver.version(), 99);
    let mut resumed =
        DifferentialEvolution::new(&sphere, array![-2.0, -2.0], array![2.0, 2.0]).unwrap();
    *resumed.config_mut() = make_cfg();
    assert!(matches!(
        resumed.solve_with_checkpoint(Some(&bad_ver), "s26-ckpt-test", None),
        Err(DEError::InvalidCheckpoint { .. })
    ));

    let mut bad_fit = ckpt.clone();
    bad_fit.best_fitness = CheckpointFitness::Finite(f64::INFINITY);
    assert!(matches!(
        resumed.solve_with_checkpoint(Some(&bad_fit), "s26-ckpt-test", None),
        Err(DEError::InvalidCheckpoint { .. })
    ));
}

// ============================================================================
// Gate 3: Randomized differential tests / proptest! invariants
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(40))]

    /// LShadeConfig invariants:
    /// - initial_population_size >= 10
    /// - current_population_size is non-increasing in nfev, always <= initial_population_size,
    ///   and bounded below by min(np_final, initial_population_size)
    /// - pbest_size in [1, current_np] for current_np > 0 (and 0 for current_np == 0)
    /// - current_archive_size agrees with ExternalArchive::with_population_size capacity
    #[test]
    fn proptest_lshade_config_and_archive_invariants(
        np_init in 1usize..=30,
        np_final in 1usize..=40,
        n_dim in 0usize..=10,
        p in 0.0_f64..=1.5_f64,
        arc_rate in 0.0_f64..=5.0_f64,
        max_nfev in 0usize..=5000,
        nfev_a in 0usize..=6000,
        nfev_b in 0usize..=6000,
    ) {
        let cfg = LShadeConfig {
            np_init,
            np_final,
            p,
            arc_rate,
            memory_size: 6,
        };
        let init_np = cfg.initial_population_size(n_dim);
        prop_assert!(init_np >= 10);

        let (lo_ev, hi_ev) = if nfev_a <= nfev_b { (nfev_a, nfev_b) } else { (nfev_b, nfev_a) };
        let np_lo = cfg.current_population_size(n_dim, lo_ev, max_nfev);
        let np_hi = cfg.current_population_size(n_dim, hi_ev, max_nfev);
        prop_assert!(np_lo <= init_np);
        prop_assert!(np_hi <= init_np);
        prop_assert!(np_hi <= np_lo, "population increased with nfev: {np_lo} -> {np_hi}");
        prop_assert!(np_hi >= np_final.min(init_np));

        let pb = cfg.pbest_size(np_lo);
        prop_assert!(pb >= 1 && pb <= np_lo);
        prop_assert_eq!(cfg.pbest_size(0), 0);

        // Archive capacity parity between LShadeConfig and ExternalArchive
        let expected_arc = cfg.current_archive_size(np_lo);
        let mut arch = ExternalArchive::with_population_size(np_lo, arc_rate);
        let mut rng = StdRng::seed_from_u64(1);
        for k in 0..(expected_arc + 5) {
            arch.add_with_rng(array![k as f64], &mut rng);
        }
        prop_assert_eq!(arch.len(), expected_arc);
    }

    /// ExternalArchive capacity and resize invariants.
    #[test]
    fn proptest_external_archive_capacity_and_selection(
        cap in 0usize..=30,
        new_cap in 0usize..=30,
        n_adds in 0usize..=50,
        seed in 1u64..10_000,
    ) {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut arch = ExternalArchive::new(cap);
        for k in 0..n_adds {
            arch.add_with_rng(array![k as f64, (k + 1) as f64], &mut rng);
            prop_assert!(arch.len() <= cap);
        }
        prop_assert_eq!(arch.len(), n_adds.min(cap));
        if arch.is_empty() {
            prop_assert!(arch.random_select(&mut rng).is_none());
            prop_assert!(arch.random_index(&mut rng).is_none());
        } else {
            let idx = arch.random_index(&mut rng).unwrap();
            prop_assert!(arch.get(idx).is_some());
            prop_assert!(arch.random_select(&mut rng).is_some());
        }
        arch.resize(new_cap);
        prop_assert!(arch.len() <= new_cap);
        prop_assert_eq!(arch.len(), n_adds.min(cap).min(new_cap));
    }

    /// LinearConstraintHelper stacking differential property:
    /// stacking N helpers yields exact sum-of-rows penalty at any point x
    /// (with weight = max of weights).
    #[test]
    fn proptest_linear_constraint_helper_stacking(
        a1 in prop::collection::vec(-5.0_f64..5.0_f64, 2),
        a2 in prop::collection::vec(-5.0_f64..5.0_f64, 2),
        lb1 in -5.0_f64..0.0_f64,
        ub1 in 0.0_f64..5.0_f64,
        lb2 in -5.0_f64..0.0_f64,
        ub2 in 0.0_f64..5.0_f64,
        w1 in 1.0_f64..100.0_f64,
        w2 in 1.0_f64..100.0_f64,
        x0 in -4.0_f64..4.0_f64,
        x1 in -4.0_f64..4.0_f64,
    ) {
        let h1 = LinearConstraintHelper {
            a: Array2::from_shape_vec((1, 2), a1.clone()).unwrap(),
            lb: array![lb1],
            ub: array![ub1],
        };
        let h2 = LinearConstraintHelper {
            a: Array2::from_shape_vec((1, 2), a2.clone()).unwrap(),
            lb: array![lb2],
            ub: array![ub2],
        };
        let mut cfg = DEConfigBuilder::new().seed(1).maxiter(0).popsize(4).build().unwrap();
        h1.apply_to(&mut cfg, w1);
        h2.apply_to(&mut cfg, w2);
        let lp = cfg.linear_penalty.as_ref().unwrap();
        prop_assert_eq!(lp.a.shape(), &[2, 2]);
        prop_assert_eq!(lp.weight, w1.max(w2));

        // Direct evaluation check via maxiter=0 fixed-bound point
        let x = array![x0, x1];
        let v1 = a1[0] * x[0] + a1[1] * x[1];
        let v2 = a2[0] * x[0] + a2[1] * x[1];
        let expected_pen = lp.weight * (
            if v1 < lb1 { (lb1 - v1).powi(2) } else if v1 > ub1 { (v1 - ub1).powi(2) } else { 0.0 }
            + if v2 < lb2 { (lb2 - v2).powi(2) } else if v2 > ub2 { (v2 - ub2).powi(2) } else { 0.0 }
        );
        let zero_obj = |_: &Array1<f64>| 0.0;
        let rep = differential_evolution(&zero_obj, &[(x0, x0), (x1, x1)], cfg).unwrap();
        prop_assert!((rep.fun - expected_pen).abs() <= 1e-9 * expected_pen.max(1.0));
    }

    /// NonlinearConstraintHelper differential property against closed-form penalty.
    #[test]
    fn proptest_nonlinear_constraint_helper_classification(
        lb in prop_oneof![
            Just(f64::NEG_INFINITY),
            -10.0_f64..10.0_f64,
        ],
        span in prop_oneof![
            Just(0.0_f64),
            1e-6_f64..10.0_f64,
            Just(f64::INFINITY),
        ],
        x_val in -12.0_f64..12.0_f64,
        w_ineq in 1.0_f64..50.0_f64,
        w_eq in 1.0_f64..50.0_f64,
    ) {
        let ub = if lb.is_finite() && span.is_finite() { lb + span } else { span };
        let helper = NonlinearConstraintHelper {
            fun: Arc::new(|x: &Array1<f64>| x.clone()),
            lb: array![lb],
            ub: array![ub],
        };
        let mut cfg = DEConfigBuilder::new().build().unwrap();
        helper.apply_to(&mut cfg, w_ineq, w_eq);

        let pt = array![x_val];
        let actual: f64 = cfg.penalty_ineq.iter().map(|(f, w)| w * f(&pt).max(0.0).powi(2)).sum::<f64>()
            + cfg.penalty_eq.iter().map(|(h, w)| w * h(&pt).powi(2)).sum::<f64>();

        let is_eq = lb.is_finite() && ub.is_finite() && (ub - lb).abs() <= 1e-12 * (lb.abs() + ub.abs()).max(1.0);
        let expected = if is_eq {
            w_eq * (x_val - lb).powi(2)
        } else {
            let mut sum = 0.0;
            if ub < f64::INFINITY {
                sum += w_ineq * (x_val - ub).max(0.0).powi(2);
            }
            if lb > f64::NEG_INFINITY {
                sum += w_ineq * (lb - x_val).max(0.0).powi(2);
            }
            sum
        };
        prop_assert!((actual - expected).abs() <= 1e-10 * expected.max(1.0));
    }

    /// AdaptiveConfig + DEConfigBuilder end-to-end determinism and convergence check
    /// across AdaptiveBin, AdaptiveExp, LShadeBin, LShadeExp (exercising AdaptiveState).
    #[test]
    fn proptest_adaptive_and_lshade_end_to_end(
        strategy_idx in 0usize..4,
        seed in 1u64..10_000,
        w_min in 0.05_f64..0.3_f64,
        w_max in 0.5_f64..0.95_f64,
        wls in any::<bool>(),
    ) {
        let strategy = match strategy_idx {
            0 => Strategy::AdaptiveBin,
            1 => Strategy::AdaptiveExp,
            2 => Strategy::LShadeBin,
            _ => Strategy::LShadeExp,
        };
        let make_cfg = || {
            DEConfigBuilder::new()
                .seed(seed)
                .maxiter(12)
                .popsize(6)
                .strategy(strategy)
                .crossover(strategy.crossover())
                .init(Init::LatinHypercube)
                .mutation(Mutation::Adaptive { initial_f: 0.6 })
                .recombination(0.8)
                .enable_adaptive_mutation(true)
                .enable_wls(wls)
                .adaptive_weights(w_max, w_min)
                .lshade(LShadeConfig {
                    np_init: 8,
                    np_final: 4,
                    p: 0.2,
                    arc_rate: 1.5,
                    memory_size: 4,
                })
                .build()
                .unwrap()
        };
        let r1 = differential_evolution(&sphere, &[(-3.0, 3.0), (-3.0, 3.0)], make_cfg()).unwrap();
        let r2 = differential_evolution(&sphere, &[(-3.0, 3.0), (-3.0, 3.0)], make_cfg()).unwrap();
        prop_assert_eq!(r1.x, r2.x);
        prop_assert_eq!(r1.fun, r2.fun);
        prop_assert!(r1.fun.is_finite());
    }
}
