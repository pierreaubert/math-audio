//! Phase 4 Gate 2 & Gate 3 tests for Shard 30 (`optim_de_operators`).
//!
//! Covers all public entry points in `strategy`, `types`, `mutation`, `parallel_eval`,
//! and exercises every internal mutation, crossover, init, integrality, WLS, and
//! distinct-indices operator end-to-end via `differential_evolution` / `DEConfigBuilder`.

use math_audio_optimisation::parallel_eval::{
    IndexedEvaluation, ParallelConfig, evaluate_population_indexed, evaluate_population_parallel,
    evaluate_rows_parallel, evaluate_trials_parallel,
};
use math_audio_optimisation::{
    AdaptiveConfig, CallbackAction, CallbackFn, Crossover, DEConfigBuilder, DEIntermediate, Init,
    LShadeConfig, LinearPenalty, Mutation, PenaltyTuple, PolishConfig, ScalarConstraintFn,
    Strategy, Updating, VectorConstraintFn, differential_evolution,
};
use ndarray::{Array1, Array2, ShapeBuilder, array};
use proptest::prelude::*;
use std::sync::{Arc, Mutex};

fn all_strategies() -> [Strategy; 16] {
    [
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
    ]
}

// ============================================================================
// Gate 1 / Gate 4 Bug-Fix End-to-End Verification Tests
// ============================================================================

#[test]
fn gate1_lshade_archive_union_sampling_probability() {
    // Population NP = 20, archive size |A| = 1.
    // Exact L-SHADE union probability: |A| / ((NP - 2) + |A|) = 1 / 19 ~= 0.05263.
    let mut seeds_arch: Vec<Array1<f64>> = (0..19)
        .map(|k| Array1::from(vec![k as f64 * 1e-5]))
        .collect();
    seeds_arch.push(Array1::from(vec![1.0]));

    let mut arch_hits = 0usize;
    let mut arch_trials = 0usize;
    for seed in 1u64..=3000 {
        let log: Arc<Mutex<Vec<f64>>> = Arc::new(Mutex::new(Vec::with_capacity(60)));
        let log_cl = log.clone();
        let obj = move |x: &Array1<f64>| {
            let v = x[0];
            log_cl.lock().unwrap().push(v);
            if v.abs() <= 0.008 {
                0.0
            } else if (v - 1.0).abs() < 1e-12 {
                1.0
            } else {
                2.0
            }
        };
        let cfg = DEConfigBuilder::new()
            .seed(seed)
            .maxiter(2)
            .tol(0.0)
            .atol(0.0)
            .min_convergence_iter(2)
            .strategy(Strategy::LShadeBin)
            .lshade(LShadeConfig {
                np_init: 20,
                np_final: 20,
                p: 0.05,
                arc_rate: 2.0,
                memory_size: 6,
            })
            .adaptive(AdaptiveConfig {
                f_m: 1.0,
                ..AdaptiveConfig::default()
            })
            .seed_candidates(seeds_arch.clone())
            .parallel(ParallelConfig {
                enabled: false,
                num_threads: None,
            })
            .build()
            .unwrap();
        let _ = differential_evolution(&obj, &[(-10.0, 10.0)], cfg).unwrap();
        let evals = log.lock().unwrap();
        if evals.len() >= 60 && evals[39].abs() <= 0.008 {
            for &v in &evals[40..60] {
                arch_trials += 1;
                if v < -0.06 {
                    arch_hits += 1;
                }
            }
        }
    }
    assert!(arch_trials >= 500, "insufficient trials: {arch_trials}");
    let observed = arch_hits as f64 / arch_trials as f64;
    let expected = 1.0 / 19.0;
    assert!(
        (observed - expected).abs() < 0.025,
        "archive union rate {observed:.4} deviated from 1/19 ({expected:.4})"
    );
}

#[test]
fn gate1_lshade_pbest_size_equal_np_samples_full_population() {
    // Population {0, 1, ..., 9}, f(x) = x. With p = 1.0 (pbest_size == NP),
    // uniform pbest over 0..NP gives E[trial] = 4.5, not collapsed to x_best = 0.
    let seeds: Vec<Array1<f64>> = (0..10).map(|k| Array1::from(vec![k as f64])).collect();
    let mut trial_sum = 0.0;
    let mut trial_count = 0usize;
    for seed in 1u64..=400 {
        let log: Arc<Mutex<Vec<f64>>> = Arc::new(Mutex::new(Vec::with_capacity(20)));
        let log_cl = log.clone();
        let obj = move |x: &Array1<f64>| {
            let v = x[0];
            log_cl.lock().unwrap().push(v);
            v
        };
        let cfg = DEConfigBuilder::new()
            .seed(seed)
            .maxiter(1)
            .tol(0.0)
            .atol(0.0)
            .min_convergence_iter(1)
            .strategy(Strategy::LShadeBin)
            .lshade(LShadeConfig {
                np_init: 10,
                np_final: 10,
                p: 1.0,
                arc_rate: 2.0,
                memory_size: 6,
            })
            .seed_candidates(seeds.clone())
            .parallel(ParallelConfig {
                enabled: false,
                num_threads: None,
            })
            .build()
            .unwrap();
        let _ = differential_evolution(&obj, &[(-1000.0, 1000.0)], cfg).unwrap();
        let evals = log.lock().unwrap();
        for &v in &evals[10..20] {
            trial_sum += v;
            trial_count += 1;
        }
    }
    let observed_mean = trial_sum / trial_count as f64;
    assert!(
        (observed_mean - 4.5).abs() < 0.35,
        "p=1.0 pbest mean {observed_mean:.4} deviated from 4.5"
    );
}

#[test]
fn gate2_wide_bounds_init_no_overflow() {
    let lo = -1e308;
    let hi = 1e308;
    let obj = |x: &Array1<f64>| (x[0] / hi).powi(2);

    for init in [Init::LatinHypercube, Init::Random] {
        let cfg = DEConfigBuilder::new()
            .seed(42)
            .maxiter(0)
            .popsize(12)
            .init(init)
            .build()
            .unwrap();
        let rep = differential_evolution(&obj, &[(lo, hi)], cfg).unwrap();
        for &v in &rep.population {
            assert!(
                v.is_finite() && v >= lo && v <= hi,
                "{init:?} overflow: {v}"
            );
        }
        assert!(rep.x[0].is_finite() && rep.x[0] >= lo && rep.x[0] <= hi);
        assert!(rep.fun.is_finite());
    }
}

// ============================================================================
// Gate 2: Strategy, Types, Boundary Regimes & Parallel Eval
// ============================================================================

#[test]
fn gate2_strategy_min_population_and_crossover_and_from_str() {
    let sphere = |x: &Array1<f64>| x.iter().map(|&xi| xi * xi).sum::<f64>();

    for strategy in all_strategies() {
        let min_np = strategy.min_population();
        let expected_xover = strategy.crossover();
        match strategy {
            Strategy::Rand2Bin | Strategy::Rand2Exp => assert_eq!(min_np, 6),
            Strategy::Best2Bin | Strategy::Best2Exp => assert_eq!(min_np, 5),
            _ => assert_eq!(min_np, 4),
        }
        match strategy {
            Strategy::Best1Bin
            | Strategy::Rand1Bin
            | Strategy::Rand2Bin
            | Strategy::CurrentToBest1Bin
            | Strategy::Best2Bin
            | Strategy::RandToBest1Bin
            | Strategy::AdaptiveBin
            | Strategy::LShadeBin => assert!(matches!(expected_xover, Crossover::Binomial)),
            _ => assert!(matches!(expected_xover, Crossover::Exponential)),
        }

        // Exact min_population boundary for non-LShade strategies
        if !matches!(strategy, Strategy::LShadeBin | Strategy::LShadeExp) {
            let mut cfg = DEConfigBuilder::new()
                .seed(11)
                .maxiter(3)
                .popsize(min_np)
                .strategy(strategy)
                .build()
                .unwrap();
            cfg.popsize = min_np;
            let rep = differential_evolution(&sphere, &[(-3.0, 3.0)], cfg);
            assert!(
                rep.is_ok(),
                "{strategy:?} failed at exact min_population={min_np}: {rep:?}"
            );
        }
    }

    // FromStr aliases and invalid string
    let valid_names = [
        ("best1bin", Strategy::Best1Bin),
        ("best1", Strategy::Best1Bin),
        ("best1exp", Strategy::Best1Exp),
        ("rand1bin", Strategy::Rand1Bin),
        ("rand1", Strategy::Rand1Bin),
        ("rand1exp", Strategy::Rand1Exp),
        ("rand2bin", Strategy::Rand2Bin),
        ("rand2", Strategy::Rand2Bin),
        ("rand2exp", Strategy::Rand2Exp),
        ("current-to-best1bin", Strategy::CurrentToBest1Bin),
        ("current_to_best1exp", Strategy::CurrentToBest1Exp),
        ("best2bin", Strategy::Best2Bin),
        ("best2exp", Strategy::Best2Exp),
        ("rand-to-best1bin", Strategy::RandToBest1Bin),
        ("rand_to_best1exp", Strategy::RandToBest1Exp),
        ("adaptive", Strategy::AdaptiveBin),
        ("adaptive-exp", Strategy::AdaptiveExp),
        ("lshade", Strategy::LShadeBin),
        ("lshade-exp", Strategy::LShadeExp),
    ];
    for (s, expected) in valid_names {
        let parsed: Strategy = s.parse().expect(s);
        assert_eq!(
            std::mem::discriminant(&parsed),
            std::mem::discriminant(&expected)
        );
    }
    assert!("nonexistent_strategy".parse::<Strategy>().is_err());
}

#[test]
fn gate2_types_and_extreme_cr_f_regimes() {
    // Exercise all public types from types.rs & mutation.rs
    let _xover = Crossover::default();
    let _init = Init::default();
    let _upd = Updating::default();
    let _mut = Mutation::default();

    let scalar_c: ScalarConstraintFn = Arc::new(|x: &Array1<f64>| x[0] - 0.5);
    let vec_c: VectorConstraintFn = Arc::new(|x: &Array1<f64>| array![x[0] - 0.5]);
    let tuple_c: PenaltyTuple = (scalar_c.clone(), 10.0);
    assert_eq!(vec_c(&array![1.5])[0], 1.0);
    assert_eq!(tuple_c.1, 10.0);

    let lin_pen = LinearPenalty {
        a: array![[1.0, 1.0]],
        lb: array![-1.0],
        ub: array![1.0],
        weight: 5.0,
    };
    let polish = PolishConfig {
        enabled: true,
        maxeval: 10,
    };

    let mut seen_iters = Vec::new();
    let cb: CallbackFn = Box::new(move |inter: &DEIntermediate| {
        seen_iters.push((inter.iter, inter.fun, inter.convergence, inter.x.len()));
        if inter.iter >= 3 {
            CallbackAction::StopAcceptBest
        } else {
            CallbackAction::Continue
        }
    });

    let sphere = |x: &Array1<f64>| x[0] * x[0] + x[1] * x[1];
    let cfg = DEConfigBuilder::new()
        .seed(5)
        .maxiter(20)
        .popsize(6)
        .mutation(Mutation::Factor(0.0)) // F = 0 boundary
        .recombination(0.0) // CR = 0 boundary
        .linear_penalty(lin_pen)
        .polish(polish)
        .callback(cb)
        .build()
        .unwrap();
    let rep = differential_evolution(&sphere, &[(-2.0, 2.0), (-2.0, 2.0)], cfg).unwrap();
    assert!(rep.fun.is_finite());

    // F = 2.0, CR = 1.0 with Exponential crossover and Adaptive + WLS + integrality
    let cfg2 = DEConfigBuilder::new()
        .seed(7)
        .maxiter(10)
        .popsize(6)
        .strategy(Strategy::AdaptiveExp)
        .mutation(Mutation::Factor(2.0))
        .recombination(1.0)
        .integrality(vec![true, false])
        .enable_adaptive_mutation(true)
        .enable_wls(true)
        .build()
        .unwrap();
    let rep2 = differential_evolution(&sphere, &[(-2.0, 2.0), (-2.0, 2.0)], cfg2).unwrap();
    assert_eq!(rep2.x[0], rep2.x[0].round());
    assert!(rep2.fun.is_finite());

    // Large dimension (dim = 20) with mixed fixed/free bounds, Mutation::Range, and CallbackAction::Stop
    assert!(
        DEConfigBuilder::new()
            .mutation(Mutation::Range { min: 0.5, max: 0.5 })
            .build()
            .is_err()
    );
    let bounds20: Vec<(f64, f64)> = (0..20)
        .map(|k| if k % 5 == 0 { (1.5, 1.5) } else { (-2.0, 2.0) })
        .collect();
    let sphere20 = |x: &Array1<f64>| x.iter().map(|&v| v * v).sum::<f64>();
    let cfg20 = DEConfigBuilder::new()
        .seed(17)
        .maxiter(10)
        .popsize(6)
        .mutation(Mutation::Range { min: 0.3, max: 0.9 })
        .callback(Box::new(|inter| {
            if inter.iter >= 2 {
                CallbackAction::Stop
            } else {
                CallbackAction::Continue
            }
        }))
        .build()
        .unwrap();
    let rep20 = differential_evolution(&sphere20, &bounds20, cfg20).unwrap();
    assert_eq!(rep20.nit, 2);
    for k in (0..20).step_by(5) {
        assert_eq!(rep20.x[k], 1.5);
    }

    // L-SHADE with pbest_size = 1 and empty archive (maxiter = 1 -> no archive entries yet)
    let cfg_lshade_empty_arch = DEConfigBuilder::new()
        .seed(23)
        .maxiter(1)
        .strategy(Strategy::LShadeExp)
        .lshade(LShadeConfig {
            np_init: 6,
            np_final: 4,
            p: 0.01,
            arc_rate: 0.0,
            memory_size: 4,
        })
        .build()
        .unwrap();
    let rep_lshade =
        differential_evolution(&sphere, &[(-3.0, 3.0), (-3.0, 3.0)], cfg_lshade_empty_arch)
            .unwrap();
    assert!(rep_lshade.fun.is_finite());
}

#[test]
fn gate2_parallel_eval_boundary_regimes_and_equivalence() {
    let eval_fn = Arc::new(|x: &Array1<f64>| -> f64 {
        x.iter()
            .enumerate()
            .map(|(k, &v)| (k as f64 + 1.0) * v * v)
            .sum()
    });

    // Empty rows (npop = 0) and zero dim (dim = 0) and threshold crossings (1, 2, 3, 4, 17)
    for &(npop, dim) in &[
        (0usize, 0usize),
        (0, 3),
        (3, 0),
        (5, 0),
        (1, 4),
        (2, 4),
        (3, 4),
        (4, 4),
        (17, 5),
    ] {
        let mut pop = Array2::zeros((npop, dim));
        for i in 0..npop {
            for j in 0..dim {
                pop[[i, j]] = (i as f64) * 0.25 - (j as f64) * 0.1;
            }
        }
        let trials: Vec<Array1<f64>> = (0..npop).map(|i| pop.row(i).to_owned()).collect();

        let cfg_par = ParallelConfig {
            enabled: true,
            num_threads: Some(2),
        };
        let cfg_seq = ParallelConfig {
            enabled: false,
            num_threads: None,
        };

        let p_par = evaluate_population_parallel(&pop, eval_fn.clone(), &cfg_par);
        let p_seq = evaluate_population_parallel(&pop, eval_fn.clone(), &cfg_seq);
        assert_eq!(p_par, p_seq);

        let t_par = evaluate_trials_parallel(&trials, eval_fn.clone(), &cfg_par);
        let t_seq = evaluate_trials_parallel(&trials, eval_fn.clone(), &cfg_seq);
        assert_eq!(t_par, t_seq);
        assert_eq!(p_par.to_vec(), t_par);

        let r_par = evaluate_rows_parallel(&pop, eval_fn.clone(), &cfg_par);
        let r_seq = evaluate_rows_parallel(&pop, eval_fn.clone(), &cfg_seq);
        assert_eq!(r_par, r_seq);
        assert_eq!(r_par, t_par);

        let idx_par: Vec<IndexedEvaluation> =
            evaluate_population_indexed(&pop, eval_fn.clone(), &cfg_par);
        let idx_seq: Vec<IndexedEvaluation> =
            evaluate_population_indexed(&pop, eval_fn.clone(), &cfg_seq);
        assert_eq!(idx_par.len(), npop);
        for (a, b) in idx_par.iter().zip(idx_seq.iter()) {
            assert_eq!(a.index, b.index);
            assert_eq!(a.individual, b.individual);
            assert_eq!(a.fitness, b.fitness);
        }
    }

    // Column-major (non-standard layout) across enabled=true and enabled=false
    let mut f_pop = Array2::from_shape_vec((6, 3).f(), vec![0.0; 18]).unwrap();
    for i in 0..6 {
        for j in 0..3 {
            f_pop[[i, j]] = (i + j) as f64 * 0.5;
        }
    }
    let cfg_par = ParallelConfig::default();
    let cfg_seq = ParallelConfig {
        enabled: false,
        num_threads: None,
    };
    assert_eq!(
        evaluate_population_parallel(&f_pop, eval_fn.clone(), &cfg_par),
        evaluate_population_parallel(&f_pop, eval_fn.clone(), &cfg_seq)
    );
    assert_eq!(
        evaluate_rows_parallel(&f_pop, eval_fn.clone(), &cfg_par),
        evaluate_rows_parallel(&f_pop, eval_fn, &cfg_seq)
    );
}

// ============================================================================
// Gate 3: proptest! Invariants for Public Entry Points
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn proptest_parallel_vs_sequential_bit_exact(
        npop in 0usize..24,
        dim in 0usize..8,
        vals in prop::collection::vec(-100.0f64..100.0, 0..192),
    ) {
        let mut pop = Array2::zeros((npop, dim));
        for i in 0..npop {
            for j in 0..dim {
                let idx = i * dim + j;
                pop[[i, j]] = if idx < vals.len() { vals[idx] } else { 0.0 };
            }
        }
        let trials: Vec<Array1<f64>> = (0..npop).map(|i| pop.row(i).to_owned()).collect();
        let eval_fn = Arc::new(|x: &Array1<f64>| -> f64 {
            x.iter().enumerate().map(|(k, &v)| (k as f64 + 1.0) * v.sin() + v * v).sum()
        });
        let cfg_par = ParallelConfig { enabled: true, num_threads: Some(2) };
        let cfg_seq = ParallelConfig { enabled: false, num_threads: None };

        let ep = evaluate_population_parallel(&pop, eval_fn.clone(), &cfg_par);
        let es = evaluate_population_parallel(&pop, eval_fn.clone(), &cfg_seq);
        prop_assert_eq!(&ep, &es);

        let tp = evaluate_trials_parallel(&trials, eval_fn.clone(), &cfg_par);
        let ts = evaluate_trials_parallel(&trials, eval_fn.clone(), &cfg_seq);
        prop_assert_eq!(&tp, &ts);
        prop_assert_eq!(ep.to_vec(), tp);

        let rp = evaluate_rows_parallel(&pop, eval_fn.clone(), &cfg_par);
        let rs = evaluate_rows_parallel(&pop, eval_fn.clone(), &cfg_seq);
        prop_assert_eq!(&rp, &rs);

        let ip = evaluate_population_indexed(&pop, eval_fn.clone(), &cfg_par);
        let is = evaluate_population_indexed(&pop, eval_fn, &cfg_seq);
        prop_assert_eq!(ip.len(), npop);
        for k in 0..npop {
            prop_assert_eq!(ip[k].index, k);
            prop_assert_eq!(ip[k].fitness, is[k].fitness);
            prop_assert_eq!(&ip[k].individual, &is[k].individual);
        }
    }

    #[test]
    fn proptest_all_strategies_respect_bounds_and_determinism(
        strat_idx in 0usize..16,
        init_idx in 0usize..2,
        cr in 0.0f64..=1.0,
        f_val in 0.0f64..=2.0,
        seed in 1u64..10_000,
    ) {
        let strategy = all_strategies()[strat_idx];
        let init = if init_idx == 0 { Init::LatinHypercube } else { Init::Random };
        let bounds = vec![(-3.5, 2.5), (-1.0, 4.0)];
        let obj = |x: &Array1<f64>| (x[0] - 0.5).powi(2) + (x[1] + 0.25).powi(2);

        let run = || {
            let mut cfg = DEConfigBuilder::new()
                .seed(seed)
                .maxiter(6)
                .popsize(6)
                .strategy(strategy)
                .init(init)
                .mutation(Mutation::Factor(f_val))
                .recombination(cr)
                .parallel(ParallelConfig { enabled: false, num_threads: None })
                .build()
                .unwrap();
            if matches!(strategy, Strategy::LShadeBin | Strategy::LShadeExp) {
                cfg.lshade.np_init = 8;
                cfg.lshade.np_final = 4;
            }
            differential_evolution(&obj, &bounds, cfg).unwrap()
        };
        let r1 = run();
        let r2 = run();
        prop_assert_eq!(r1.fun, r2.fun);
        prop_assert_eq!(&r1.x, &r2.x);
        for (j, &(lo, hi)) in bounds.iter().enumerate() {
            prop_assert!(r1.x[j] >= lo && r1.x[j] <= hi);
        }
        prop_assert!(r1.population.nrows() >= strategy.min_population());
    }
}
