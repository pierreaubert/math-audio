//! Phase 4 Gate 2 & Gate 3 audit tests for NSGA-II and NSGA-III (`nsga` module).
//!
//! Covers:
//! - Gate 2 boundary regimes: dim=1, n_obj=1/2/3/5, small/odd pop_size, duplicate &
//!   identical objectives, all-infeasible & partial-NaN/Inf objectives, zero-width bounds,
//!   max_generations=0 (maxeval == pop_size), invalid config rejection, and file-backed
//!   checkpoint save/resume.
//! - Gate 3 `proptest!` invariants: Pareto non-dominance of rank-0 front, dominated
//!   higher-rank property, strict box-bound satisfaction, feasibility-first dominance,
//!   determinism under fixed seed, and bit-exact checkpoint save-and-resume equivalence.

use math_audio_optimisation::nsga::{
    NsgaCheckpoint, NsgaCheckpointAction, NsgaCheckpointError, NsgaCheckpointOutcome, NsgaConfig,
    NsgaReport, NsgaVariant, ParetoSolution, nsga, nsga_checkpointed, nsga2, nsga3,
};
use ndarray::Array1;
use proptest::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_path(label: &str) -> std::path::PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "math_opt_nsga_{}_{}_{}.json",
        std::process::id(),
        label,
        n
    ))
}

fn dominates(a: &[f64], b: &[f64]) -> bool {
    if a.len() != b.len() || a.is_empty() {
        return false;
    }
    let mut strictly_better = false;
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        if ai > bi {
            return false;
        }
        if ai < bi {
            strictly_better = true;
        }
    }
    strictly_better
}

fn assert_valid_report(report: &NsgaReport, bounds: &[(f64, f64)], n_obj: usize) {
    assert!(!report.population.is_empty());
    assert!(!report.pareto_front.is_empty());

    let rank0_count = report.population.iter().filter(|s| s.rank == 0).count();
    assert_eq!(report.pareto_front.len(), rank0_count);

    for sol in &report.population {
        assert_eq!(sol.x.len(), bounds.len());
        assert_eq!(sol.objectives.len(), n_obj);
        for (d, &(lo, hi)) in bounds.iter().enumerate() {
            assert!(
                sol.x[d].is_finite() && sol.x[d] >= lo && sol.x[d] <= hi,
                "x[{d}]={} outside [{lo}, {hi}]",
                sol.x[d]
            );
        }
        assert!(
            !sol.crowding_distance.is_nan() && sol.crowding_distance >= 0.0,
            "invalid crowding distance: {}",
            sol.crowding_distance
        );
        for &obj in &sol.objectives {
            assert!(!obj.is_nan() && obj != f64::NEG_INFINITY);
        }
    }

    // Rank-0 front must be pairwise non-dominated.
    for (i, a) in report.pareto_front.iter().enumerate() {
        assert_eq!(a.rank, 0);
        for (j, b) in report.pareto_front.iter().enumerate() {
            if i != j {
                assert!(
                    !dominates(&a.objectives, &b.objectives),
                    "rank-0 solution {i} dominates rank-0 solution {j}: {:?} vs {:?}",
                    a.objectives,
                    b.objectives
                );
            }
        }
    }

    // Every higher-rank individual must be dominated by at least one rank-0 solution.
    for sol in report.population.iter().filter(|s| s.rank > 0) {
        assert!(
            report
                .pareto_front
                .iter()
                .any(|f0| dominates(&f0.objectives, &sol.objectives)),
            "rank-{} solution {:?} not dominated by any rank-0 solution",
            sol.rank,
            sol.objectives
        );
    }
}

fn solution_bits(sols: &[ParetoSolution]) -> Vec<(Vec<u64>, Vec<u64>, usize, u64)> {
    sols.iter()
        .map(|s| {
            (
                s.x.iter().map(|v| v.to_bits()).collect(),
                s.objectives.iter().map(|v| v.to_bits()).collect(),
                s.rank,
                s.crowding_distance.to_bits(),
            )
        })
        .collect()
}

// ============================================================================
// Gate 2: Boundary Regimes
// ============================================================================

#[test]
fn gate2_dim1_and_objective_counts_1_2_3_5() {
    for variant in [NsgaVariant::Nsga2, NsgaVariant::Nsga3] {
        for n_obj in [1usize, 2, 3, 5] {
            let bounds = vec![(-2.0, 2.0)];
            let report = nsga(
                &|x: &Array1<f64>| {
                    (0..n_obj)
                        .map(|k| (x[0] - (-1.0 + 0.5 * k as f64)).powi(2))
                        .collect()
                },
                NsgaConfig {
                    bounds: bounds.clone(),
                    population_size: 16,
                    maxeval: 96,
                    variant,
                    reference_partitions: if n_obj <= 3 { 6 } else { 2 },
                    seed: Some(101 + n_obj as u64),
                    ..Default::default()
                },
            )
            .expect("dim=1 run must succeed");
            assert_valid_report(&report, &bounds, n_obj);
            assert!(report.success);
            assert!(report.nfev <= 96);
        }
    }
}

#[test]
fn gate2_small_and_odd_population_sizes() {
    let bounds = vec![(0.0, 1.0), (0.0, 1.0)];
    for variant in [NsgaVariant::Nsga2, NsgaVariant::Nsga3] {
        // population_size = 1 clamps to 4; odd sizes 5 and 7 must work cleanly.
        for (req_pop, expected_pop, maxeval) in [(1, 4, 20), (4, 4, 20), (5, 5, 23), (7, 7, 30)] {
            let report = nsga(
                &|x: &Array1<f64>| vec![x[0], (1.0 - x[0]) + x[1]],
                NsgaConfig {
                    bounds: bounds.clone(),
                    population_size: req_pop,
                    maxeval,
                    variant,
                    reference_partitions: 4,
                    seed: Some(7),
                    ..Default::default()
                },
            )
            .expect("small/odd pop_size should run");
            assert_eq!(report.population.len(), expected_pop);
            assert_eq!(report.nfev, maxeval);
            assert_valid_report(&report, &bounds, 2);
        }
    }
}

#[test]
fn gate2_identical_and_duplicate_objectives_avoid_div_zero_and_nan() {
    let bounds = vec![(-1.0, 1.0), (-1.0, 1.0)];
    for variant in [NsgaVariant::Nsga2, NsgaVariant::Nsga3] {
        // All individuals return identical constant objectives -> zero span.
        let r_const = nsga(
            &|_| vec![3.5, -1.25, 0.0],
            NsgaConfig {
                bounds: bounds.clone(),
                population_size: 9,
                maxeval: 36,
                variant,
                reference_partitions: 3,
                seed: Some(3),
                ..Default::default()
            },
        )
        .expect("constant objectives must succeed");
        assert_valid_report(&r_const, &bounds, 3);
        assert_eq!(r_const.pareto_front.len(), 9);

        // Quantized step objective creates many duplicate vectors in splitting fronts.
        let r_dup = nsga(
            &|x: &Array1<f64>| {
                let q = (x[0] * 2.0).round() / 2.0;
                vec![q * q, (q - 1.0).powi(2)]
            },
            NsgaConfig {
                bounds: bounds.clone(),
                population_size: 12,
                maxeval: 60,
                variant,
                reference_partitions: 4,
                seed: Some(5),
                ..Default::default()
            },
        )
        .expect("duplicate objectives must succeed");
        assert_valid_report(&r_dup, &bounds, 2);
    }
}

#[test]
fn gate2_all_infeasible_and_partial_nan_objectives() {
    let bounds = vec![(0.0, 2.0), (0.0, 2.0)];
    for variant in [NsgaVariant::Nsga2, NsgaVariant::Nsga3] {
        // Every evaluation returns NaN / -Inf / +Inf -> all mapped to +Inf sentinel.
        let r_all_inf = nsga(
            &|_| vec![f64::NAN, f64::NEG_INFINITY, f64::INFINITY],
            NsgaConfig {
                bounds: bounds.clone(),
                population_size: 8,
                maxeval: 24,
                variant,
                reference_partitions: 3,
                seed: Some(9),
                ..Default::default()
            },
        )
        .expect("all-infeasible run must not panic or produce NaN");
        assert_valid_report(&r_all_inf, &bounds, 3);
        assert_eq!(r_all_inf.pareto_front.len(), 8);
        assert!(
            r_all_inf
                .pareto_front
                .iter()
                .all(|s| s.objectives.iter().all(|&v| v == f64::INFINITY))
        );

        // Partial infeasible region (x[0] > 1.0 returns NaN) with feasible region x[0] <= 1.0.
        let r_partial = nsga(
            &|x: &Array1<f64>| {
                if x[0] > 1.0 {
                    vec![f64::NAN, 0.5]
                } else {
                    vec![x[0], 1.0 - x[0] + x[1] * 0.1]
                }
            },
            NsgaConfig {
                bounds: bounds.clone(),
                x0: Some(Array1::from(vec![0.5, 0.0])),
                population_size: 12,
                maxeval: 120,
                variant,
                reference_partitions: 6,
                seed: Some(15),
                ..Default::default()
            },
        )
        .expect("partial NaN run must succeed");
        assert_valid_report(&r_partial, &bounds, 2);
        // Feasibility-first: rank-0 front must contain only finite solutions when feasible exists.
        assert!(
            r_partial
                .pareto_front
                .iter()
                .all(|s| s.objectives.iter().all(|v| v.is_finite()))
        );
    }
}

#[test]
fn gate2_zero_width_bounds_and_max_generations_zero() {
    // Zero-width bounds across all dimensions, plus max_generations = 0 (maxeval == pop_size).
    let bounds = vec![(1.25, 1.25), (-0.5, -0.5)];
    for variant in [NsgaVariant::Nsga2, NsgaVariant::Nsga3] {
        let r_zero_gen = nsga(
            &|x: &Array1<f64>| vec![x[0] + x[1], (x[0] - x[1]).powi(2)],
            NsgaConfig {
                bounds: bounds.clone(),
                x0: Some(Array1::from(vec![1.25, -0.5])),
                population_size: 6,
                maxeval: 6, // 0 generations after initial population
                variant,
                seed: Some(21),
                ..Default::default()
            },
        )
        .expect("max_generations=0 must succeed");
        assert_eq!(r_zero_gen.nfev, 6);
        assert_eq!(r_zero_gen.nit, 0);
        assert!(!r_zero_gen.success);
        assert_eq!(r_zero_gen.message, "initial population evaluated");
        assert_valid_report(&r_zero_gen, &bounds, 2);

        // Now run multiple generations with mixed zero-width and free bounds.
        let mixed_bounds = vec![(1.25, 1.25), (-1.0, 1.0)];
        let r_mixed = nsga(
            &|x: &Array1<f64>| vec![x[0] + x[1] * x[1], (x[1] - 0.5).powi(2)],
            NsgaConfig {
                bounds: mixed_bounds.clone(),
                population_size: 8,
                maxeval: 40,
                variant,
                seed: Some(22),
                ..Default::default()
            },
        )
        .expect("mixed zero-width bounds must succeed");
        assert_valid_report(&r_mixed, &mixed_bounds, 2);
        assert!(r_mixed.success);
        assert!(r_mixed.nit > 0);
        assert!(
            r_mixed
                .population
                .iter()
                .all(|s| (s.x[0] - 1.25).abs() == 0.0)
        );
    }
}

#[test]
fn gate2_invalid_configs_and_objectives_are_rejected_without_panic() {
    let f2 = |x: &Array1<f64>| vec![x[0] * x[0], (x[0] - 1.0).powi(2)];
    let bad_configs = [
        // Empty bounds
        NsgaConfig::default(),
        // Reversed bounds
        NsgaConfig {
            bounds: vec![(2.0, 1.0)],
            ..Default::default()
        },
        // NaN bounds
        NsgaConfig {
            bounds: vec![(f64::NAN, 1.0)],
            ..Default::default()
        },
        NsgaConfig {
            bounds: vec![(0.0, f64::NAN)],
            ..Default::default()
        },
        // Inf bounds / overflowing span
        NsgaConfig {
            bounds: vec![(f64::NEG_INFINITY, 1.0)],
            ..Default::default()
        },
        NsgaConfig {
            bounds: vec![(-1e308, 1e308)],
            ..Default::default()
        },
        // x0 mismatch and non-finite x0
        NsgaConfig {
            bounds: vec![(0.0, 1.0)],
            x0: Some(Array1::from(vec![0.5, 0.5])),
            ..Default::default()
        },
        NsgaConfig {
            bounds: vec![(0.0, 1.0)],
            x0: Some(Array1::from(vec![f64::NAN])),
            ..Default::default()
        },
        // Invalid probabilities & distribution indices
        NsgaConfig {
            bounds: vec![(0.0, 1.0)],
            crossover_prob: 1.5,
            ..Default::default()
        },
        NsgaConfig {
            bounds: vec![(0.0, 1.0)],
            crossover_prob: f64::NAN,
            ..Default::default()
        },
        NsgaConfig {
            bounds: vec![(0.0, 1.0)],
            mutation_prob: Some(-0.1),
            ..Default::default()
        },
        NsgaConfig {
            bounds: vec![(0.0, 1.0)],
            eta_c: f64::NAN,
            ..Default::default()
        },
        NsgaConfig {
            bounds: vec![(0.0, 1.0)],
            eta_m: f64::INFINITY,
            ..Default::default()
        },
        // maxeval = 0 or < pop_size
        NsgaConfig {
            bounds: vec![(0.0, 1.0)],
            population_size: 4,
            maxeval: 0,
            ..Default::default()
        },
        NsgaConfig {
            bounds: vec![(0.0, 1.0)],
            population_size: 10,
            maxeval: 9,
            ..Default::default()
        },
    ];

    for (idx, cfg) in bad_configs.into_iter().enumerate() {
        assert!(
            nsga(&f2, cfg.clone()).is_err(),
            "bad config {idx} should fail in nsga()"
        );
        assert!(
            nsga2(&f2, cfg.clone()).is_err(),
            "bad config {idx} should fail in nsga2()"
        );
        assert!(
            nsga3(&f2, cfg.clone()).is_err(),
            "bad config {idx} should fail in nsga3()"
        );
        assert!(
            nsga_checkpointed(&f2, cfg, 2, "bad-cfg", None, |_| {
                Ok(NsgaCheckpointAction::Continue)
            })
            .is_err(),
            "bad config {idx} should fail in nsga_checkpointed()"
        );
    }

    // Empty objective vector and inconsistent objective lengths must return Err, not panic.
    let valid_cfg = NsgaConfig {
        bounds: vec![(0.0, 1.0)],
        population_size: 4,
        maxeval: 12,
        seed: Some(1),
        ..Default::default()
    };
    assert!(nsga(&|_| Vec::new(), valid_cfg.clone()).is_err());
    let call = std::sync::atomic::AtomicUsize::new(0);
    assert!(
        nsga(
            &|_| {
                if call.fetch_add(1, Ordering::Relaxed) == 0 {
                    vec![1.0, 2.0]
                } else {
                    vec![1.0]
                }
            },
            valid_cfg
        )
        .is_err()
    );
}

#[test]
fn gate2_checkpoint_file_persistence_and_error_surface() {
    let path = unique_temp_path("resume");
    let cfg = NsgaConfig {
        bounds: vec![(0.0, 1.0), (0.0, 1.0)],
        population_size: 8,
        maxeval: 32,
        variant: NsgaVariant::Nsga3,
        reference_partitions: 4,
        seed: Some(77),
        ..Default::default()
    };
    let obj = |x: &Array1<f64>| vec![x[0], 1.0 - x[0].sqrt() + x[1], (x[0] - 0.5).powi(2) + x[1]];

    let full = match nsga_checkpointed(&obj, cfg.clone(), 3, "file-roundtrip", None, |_| {
        Ok(NsgaCheckpointAction::Continue)
    })
    .unwrap()
    {
        NsgaCheckpointOutcome::Completed(r) => r,
        NsgaCheckpointOutcome::Paused(_) => panic!("expected completion"),
    };

    let paused = match nsga_checkpointed(&obj, cfg.clone(), 3, "file-roundtrip", None, |cp| {
        let bytes = serde_json::to_vec(cp).map_err(|e| e.to_string())?;
        std::fs::write(&path, bytes).map_err(|e| e.to_string())?;
        Ok(if cp.generation() == 1 {
            NsgaCheckpointAction::Pause
        } else {
            NsgaCheckpointAction::Continue
        })
    })
    .unwrap()
    {
        NsgaCheckpointOutcome::Paused(cp) => cp,
        NsgaCheckpointOutcome::Completed(_) => panic!("expected pause"),
    };
    assert_eq!(paused.generation(), 1);
    assert_eq!(paused.evaluations(), 16);

    let loaded: NsgaCheckpoint =
        serde_json::from_slice(&std::fs::read(&path).expect("read checkpoint file"))
            .expect("deserialize checkpoint");
    let _ = std::fs::remove_file(&path);

    let resumed = match nsga_checkpointed(&obj, cfg, 3, "file-roundtrip", Some(&loaded), |_| {
        Ok(NsgaCheckpointAction::Continue)
    })
    .unwrap()
    {
        NsgaCheckpointOutcome::Completed(r) => r,
        NsgaCheckpointOutcome::Paused(_) => panic!("expected completion on resume"),
    };

    assert_eq!(resumed.nfev, full.nfev);
    assert_eq!(resumed.nit, full.nit);
    assert_eq!(
        solution_bits(&resumed.population),
        solution_bits(&full.population)
    );
    assert_eq!(
        solution_bits(&resumed.pareto_front),
        solution_bits(&full.pareto_front)
    );

    // Exercise NsgaCheckpointError Display + std::error::Error.
    let err: NsgaCheckpointError =
        nsga_checkpointed(&obj, NsgaConfig::default(), 3, "bad", None, |_| {
            Ok(NsgaCheckpointAction::Continue)
        })
        .unwrap_err();
    let _: &dyn std::error::Error = &err;
    assert!(!err.to_string().is_empty());
}

// ============================================================================
// Gate 3: Proptest Invariants for All Public NSGA Entry Points
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// PARETO NON-DOMINANCE, BOX BOUNDS & DETERMINISM:
    /// For both `nsga2` and `nsga3`, rank-0 front is strictly non-dominated,
    /// dominates all higher-rank members, respects box bounds, and is bit-exact
    /// deterministic under a fixed seed.
    #[test]
    fn proptest_nsga2_nsga3_pareto_bounds_and_determinism(
        lo0 in -4.0_f64..0.0_f64,
        span0 in 0.2_f64..4.0_f64,
        lo1 in -4.0_f64..0.0_f64,
        span1 in 0.2_f64..4.0_f64,
        pop_size in 5usize..17,
        gens in 1usize..6,
        seed in 1u64..10_000,
        use_nsga3 in any::<bool>(),
        zero_width_dim1 in any::<bool>(),
    ) {
        let bounds = if zero_width_dim1 {
            vec![(lo0, lo0 + span0), (lo1, lo1)]
        } else {
            vec![(lo0, lo0 + span0), (lo1, lo1 + span1)]
        };
        let maxeval = pop_size * (1 + gens);
        let obj = |x: &Array1<f64>| {
            vec![
                (x[0] - lo0).powi(2) + x[1] * x[1],
                (x[0] - (lo0 + span0)).powi(2) + (x[1] - 0.5).powi(2),
                (x[0] - (lo0 + 0.5 * span0)).powi(2) + (x[1] + 0.5).powi(2),
            ]
        };
        let cfg = NsgaConfig {
            bounds: bounds.clone(),
            population_size: pop_size,
            maxeval,
            reference_partitions: 4,
            seed: Some(seed),
            ..Default::default()
        };

        let r1 = if use_nsga3 {
            nsga3(&obj, cfg.clone()).expect("nsga3 run 1")
        } else {
            nsga2(&obj, cfg.clone()).expect("nsga2 run 1")
        };
        let r2 = if use_nsga3 {
            nsga3(&obj, cfg.clone()).expect("nsga3 run 2")
        } else {
            nsga2(&obj, cfg.clone()).expect("nsga2 run 2")
        };
        let mut cfg_nsga = cfg;
        cfg_nsga.variant = if use_nsga3 {
            NsgaVariant::Nsga3
        } else {
            NsgaVariant::Nsga2
        };
        let r3 = nsga(&obj, cfg_nsga).expect("nsga run");

        assert_valid_report(&r1, &bounds, 3);
        prop_assert_eq!(r1.nfev, maxeval);
        prop_assert_eq!(r1.nit, gens);
        prop_assert_eq!(solution_bits(&r1.population), solution_bits(&r2.population));
        prop_assert_eq!(solution_bits(&r1.pareto_front), solution_bits(&r2.pareto_front));
        prop_assert_eq!(solution_bits(&r1.population), solution_bits(&r3.population));
    }

    /// FEASIBILITY-FIRST DOMINANCE:
    /// When infeasible inputs return NaN/-Inf/Inf alongside a feasible subregion,
    /// finite feasible solutions always strictly outrank infeasible sentinel points.
    #[test]
    fn proptest_nsga_feasibility_dominance(
        seed in 1u64..5_000,
        use_nsga3 in any::<bool>(),
    ) {
        let bounds = vec![(0.0, 2.0), (0.0, 2.0)];
        let obj = |x: &Array1<f64>| {
            if x[0] > 1.0 && x[1] > 1.0 {
                vec![f64::NAN, f64::NEG_INFINITY]
            } else {
                vec![x[0] * x[0] + x[1], (x[0] - 1.0).powi(2) + (x[1] - 0.5).powi(2)]
            }
        };
        let cfg = NsgaConfig {
            bounds: bounds.clone(),
            x0: Some(Array1::from(vec![0.5, 0.5])),
            population_size: 10,
            maxeval: 60,
            variant: if use_nsga3 { NsgaVariant::Nsga3 } else { NsgaVariant::Nsga2 },
            reference_partitions: 5,
            seed: Some(seed),
            ..Default::default()
        };
        let report = nsga(&obj, cfg).expect("partial infeasible run");
        assert_valid_report(&report, &bounds, 2);
        // Because x0 is feasible, pareto_front must be 100% finite.
        prop_assert!(
            report
                .pareto_front
                .iter()
                .all(|s| s.objectives.iter().all(|v| v.is_finite())),
            "infeasible point leaked into rank-0 front"
        );
    }

    /// CHECKPOINT SAVE/RESUME BIT-EXACT EQUIVALENCE:
    /// Pausing at arbitrary generation barrier and resuming from JSON serialization
    /// matches unpaused `nsga_checkpointed` and `nsga` bit-for-bit.
    #[test]
    fn proptest_checkpoint_save_resume_equivalence(
        pop_size in 4usize..12,
        gens in 1usize..5,
        pause_gen in 0usize..5,
        crossover_prob in 0.1_f64..1.0_f64,
        mutation_prob in 0.05_f64..0.9_f64,
        eta_c in 1.0_f64..30.0_f64,
        eta_m in 1.0_f64..30.0_f64,
        seed in 1u64..10_000,
        use_nsga3 in any::<bool>(),
    ) {
        let pause_at = pause_gen % gens;
        let maxeval = pop_size * (1 + gens);
        let cfg = NsgaConfig {
            bounds: vec![(-1.0, 1.0), (0.0, 2.0)],
            x0: Some(Array1::from(vec![0.0, 1.0])),
            population_size: pop_size,
            maxeval,
            crossover_prob,
            mutation_prob: Some(mutation_prob),
            eta_c,
            eta_m,
            variant: if use_nsga3 { NsgaVariant::Nsga3 } else { NsgaVariant::Nsga2 },
            reference_partitions: 4,
            seed: Some(seed),
        };
        let obj = |x: &Array1<f64>| vec![x[0] * x[0] + x[1], (x[0] - 0.5).powi(2) + (2.0 - x[1])];

        let direct = nsga(&obj, cfg.clone()).expect("direct nsga");
        let paused = nsga_checkpointed(&obj, cfg.clone(), 2, "proptest-cp", None, |cp| {
            Ok(if cp.generation() == pause_at {
                NsgaCheckpointAction::Pause
            } else {
                NsgaCheckpointAction::Continue
            })
        })
        .expect("paused checkpoint");

        let NsgaCheckpointOutcome::Paused(cp) = paused else {
            return Err(TestCaseError::fail("expected pause before terminal budget"));
        };
        let encoded = serde_json::to_vec(&cp).expect("serialize checkpoint");
        let decoded: NsgaCheckpoint = serde_json::from_slice(&encoded).expect("deserialize");

        let resumed = nsga_checkpointed(&obj, cfg, 2, "proptest-cp", Some(&decoded), |_| {
            Ok(NsgaCheckpointAction::Continue)
        })
        .expect("resume checkpoint");
        let NsgaCheckpointOutcome::Completed(resumed_report) = resumed else {
            return Err(TestCaseError::fail("expected completion after resume"));
        };

        prop_assert_eq!(resumed_report.nfev, direct.nfev);
        prop_assert_eq!(resumed_report.nit, direct.nit);
        prop_assert_eq!(
            solution_bits(&resumed_report.population),
            solution_bits(&direct.population)
        );
        prop_assert_eq!(
            solution_bits(&resumed_report.pareto_front),
            solution_bits(&direct.pareto_front)
        );
    }
}
