use math_audio_optimisation::{
    CallbackAction, DECheckpoint, DEConfig, DEConfigBuilder, DEReport, DETermination,
    DifferentialEvolution, PolishConfig, Strategy,
};
use ndarray::{Array1, array};
use std::sync::atomic::{AtomicUsize, Ordering};

fn config(strategy: Strategy, parallel: bool, budget: Option<usize>) -> DEConfig {
    let mut config = DEConfigBuilder::new()
        .seed(19)
        .maxiter(20)
        .min_convergence_iter(1000)
        .popsize(6)
        .strategy(strategy)
        .enable_parallel(parallel)
        .parallel_threads(2)
        .x0(array![0.5, -0.5])
        .build()
        .unwrap();
    config.maxeval = budget;
    config
}

fn objective(x: &Array1<f64>) -> f64 {
    (x[0] - 0.17).powi(2) + 1.3 * (x[1] + 0.29).powi(2)
}

fn solve(config: DEConfig, resume: Option<&DECheckpoint>) -> (DEReport, Vec<DECheckpoint>, usize) {
    let calls = AtomicUsize::new(0);
    let counted = |x: &Array1<f64>| {
        calls.fetch_add(1, Ordering::Relaxed);
        objective(x)
    };
    let mut solver =
        DifferentialEvolution::new(&counted, array![-2.0, -2.0], array![2.0, 2.0]).unwrap();
    *solver.config_mut() = config;
    let mut checkpoints = Vec::new();
    let report = solver
        .solve_with_checkpoint(
            resume,
            "evaluation-budget",
            Some(&mut |checkpoint| {
                checkpoints.push(checkpoint.clone());
                Ok(())
            }),
        )
        .unwrap();
    (report, checkpoints, calls.load(Ordering::Relaxed))
}

fn assert_same_report(left: &DEReport, right: &DEReport) {
    assert_eq!(left.x, right.x);
    assert_eq!(left.fun, right.fun);
    assert_eq!(left.population, right.population);
    assert_eq!(left.population_energies, right.population_energies);
    assert_eq!(left.nfev, right.nfev);
    assert_eq!(left.nit, right.nit);
    assert_eq!(left.success, right.success);
    assert_eq!(left.message, right.message);
    assert_eq!(left.termination, right.termination);
}

#[test]
fn evaluation_cap_preserves_every_completed_generation_of_the_uncapped_search() {
    for strategy in [Strategy::Best1Bin, Strategy::LShadeBin, Strategy::LShadeExp] {
        for parallel in [false, true] {
            let (_, baseline, _) = solve(config(strategy, parallel, None), None);
            for budget in [73, 100, 200] {
                let (report, checkpoints, calls) =
                    solve(config(strategy, parallel, Some(budget)), None);
                assert_eq!(report.termination, DETermination::EvaluationLimit);
                assert!(!report.success);
                assert!(report.nit > 0);
                assert_eq!(report.nfev, calls);
                assert!(calls <= budget);
                assert!(report.population.nrows() > budget - calls);
                for actual in &checkpoints {
                    let expected = baseline
                        .iter()
                        .find(|c| c.generation == actual.generation)
                        .unwrap();
                    assert_eq!(actual.evaluations, expected.evaluations);
                    assert_eq!(actual.population, expected.population);
                    assert_eq!(actual.population_fitness, expected.population_fitness);
                    assert_eq!(actual.best_params, expected.best_params);
                    assert_eq!(actual.best_fitness, expected.best_fitness);
                    assert_eq!(actual.rng_state, expected.rng_state);
                    assert_eq!(actual.archive, expected.archive);
                    assert_eq!(actual.adaptive, expected.adaptive);
                }
            }
        }
    }
}

#[test]
fn unaffordable_initial_unit_is_refused_without_objective_calls() {
    for strategy in [Strategy::Best1Bin, Strategy::LShadeBin, Strategy::LShadeExp] {
        let population = if matches!(strategy, Strategy::Best1Bin) {
            12
        } else {
            36
        };
        for maxiter in [0, 1] {
            let required = population * (1 + maxiter) + 1;
            let calls = AtomicUsize::new(0);
            let counted = |x: &Array1<f64>| {
                calls.fetch_add(1, Ordering::Relaxed);
                objective(x)
            };
            let mut solver =
                DifferentialEvolution::new(&counted, array![-2.0, -2.0], array![2.0, 2.0]).unwrap();
            *solver.config_mut() = config(strategy, false, Some(required - 1));
            solver.config_mut().maxiter = maxiter;
            let error = solver.solve_with_checkpoint(None, "", None).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains(&format!("requires at least {required}"))
            );
            assert_eq!(calls.load(Ordering::Relaxed), 0);
            solver.config_mut().maxeval = Some(required);
            let report = solver.solve_with_checkpoint(None, "", None).unwrap();
            assert_eq!(report.nfev, required);
            assert_eq!(calls.load(Ordering::Relaxed), required);
        }
    }
}

#[test]
fn polishing_only_spends_the_remaining_absolute_budget() {
    for budget in [25, 26, 30] {
        let build = || {
            let mut config = config(Strategy::Best1Bin, false, Some(budget));
            config.maxiter = 1;
            config.polish = Some(PolishConfig {
                enabled: true,
                maxeval: 100,
            });
            config
        };
        let (report, checkpoints, calls) = solve(build(), None);
        assert_eq!(calls, budget);
        assert_eq!(report.nfev, calls);
        let final_checkpoint = checkpoints.last().unwrap();
        assert_eq!(final_checkpoint.evaluations, 25);
        assert_eq!(
            final_checkpoint
                .terminal
                .as_ref()
                .unwrap()
                .polish_evaluations,
            budget - 25
        );
        for checkpoint in checkpoints.iter().filter(|c| c.terminal.is_some()) {
            let (resumed, _, calls) = solve(build(), Some(checkpoint));
            assert_same_report(&report, &resumed);
            assert_eq!(
                calls
                    + checkpoint.evaluations
                    + checkpoint.terminal.as_ref().unwrap().polish_evaluations,
                report.nfev,
            );
        }
    }
}

#[test]
fn convenience_api_returns_unaffordable_budget_errors_without_panicking() {
    let calls = AtomicUsize::new(0);
    let counted = |x: &Array1<f64>| {
        calls.fetch_add(1, Ordering::Relaxed);
        objective(x)
    };
    let result = math_audio_optimisation::differential_evolution(
        &counted,
        &[(-2.0, 2.0), (-2.0, 2.0)],
        config(Strategy::Best1Bin, false, Some(24)),
    );
    assert!(result.unwrap_err().is_config_error());
    assert_eq!(calls.load(Ordering::Relaxed), 0);
}

#[test]
fn capped_resume_preserves_results_counts_and_terminal_reason() {
    for strategy in [Strategy::Best1Bin, Strategy::LShadeBin, Strategy::LShadeExp] {
        for parallel in [false, true] {
            let (expected, checkpoints, _) = solve(config(strategy, parallel, Some(200)), None);
            for checkpoint in checkpoints {
                let encoded = serde_json::to_string(&checkpoint).unwrap();
                let checkpoint = serde_json::from_str(&encoded).unwrap();
                let (actual, _, calls) =
                    solve(config(strategy, parallel, Some(200)), Some(&checkpoint));
                assert_same_report(&expected, &actual);
                assert_eq!(calls + checkpoint.evaluations, expected.nfev);
            }
        }
    }
}

#[test]
fn changed_cap_is_rejected_before_resuming_the_objective() {
    let (_, checkpoints, _) = solve(config(Strategy::LShadeBin, false, Some(200)), None);
    let calls = AtomicUsize::new(0);
    let counted = |x: &Array1<f64>| {
        calls.fetch_add(1, Ordering::Relaxed);
        objective(x)
    };
    let mut solver =
        DifferentialEvolution::new(&counted, array![-2.0, -2.0], array![2.0, 2.0]).unwrap();
    *solver.config_mut() = config(Strategy::LShadeBin, false, Some(201));
    let error = solver
        .solve_with_checkpoint(Some(&checkpoints[1]), "evaluation-budget", None)
        .unwrap_err();
    assert!(error.to_string().contains("configuration differs"));
    assert_eq!(calls.load(Ordering::Relaxed), 0);
}

#[test]
fn native_convergence_and_callback_reasons_take_priority_over_the_cap_and_survive_resume() {
    for (action, reason) in [
        (0, DETermination::Converged),
        (1, DETermination::CallbackStop),
        (2, DETermination::CallbackStopAcceptBest),
    ] {
        let calls = AtomicUsize::new(0);
        let constant = |_: &Array1<f64>| {
            calls.fetch_add(1, Ordering::Relaxed);
            7.0
        };
        let build = || {
            let mut cfg = config(Strategy::LShadeBin, false, Some(73));
            cfg.min_convergence_iter = 0;
            cfg.callback = Some(Box::new(move |_| match action {
                0 => CallbackAction::Continue,
                1 => CallbackAction::Stop,
                _ => CallbackAction::StopAcceptBest,
            }));
            cfg
        };
        let mut solver =
            DifferentialEvolution::new(&constant, array![-2.0, -2.0], array![2.0, 2.0]).unwrap();
        *solver.config_mut() = build();
        let mut checkpoints = Vec::new();
        let expected = solver
            .solve_with_checkpoint(
                None,
                "priority",
                Some(&mut |checkpoint| {
                    checkpoints.push(checkpoint.clone());
                    Ok(())
                }),
            )
            .unwrap();
        assert_eq!(expected.termination, reason);
        assert_eq!(expected.nfev, 73);
        assert!(expected.success);
        for checkpoint in checkpoints.iter().filter(|c| c.terminal.is_some()) {
            calls.store(0, Ordering::Relaxed);
            *solver.config_mut() = build();
            let resumed = solver
                .solve_with_checkpoint(Some(checkpoint), "priority", None)
                .unwrap();
            assert_same_report(&expected, &resumed);
            assert_eq!(calls.load(Ordering::Relaxed), 0);
        }
    }
}

#[test]
fn fixed_bounds_respect_zero_and_one_evaluation_caps() {
    let calls = AtomicUsize::new(0);
    let counted = |x: &Array1<f64>| {
        calls.fetch_add(1, Ordering::Relaxed);
        objective(x)
    };
    let mut solver =
        DifferentialEvolution::new(&counted, array![0.5, 0.5], array![0.5, 0.5]).unwrap();
    solver.config_mut().maxeval = Some(0);
    assert!(solver.solve_with_checkpoint(None, "", None).is_err());
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    solver.config_mut().maxeval = Some(1);
    let report = solver.solve_with_checkpoint(None, "", None).unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(report.nfev, 1);
    assert_eq!(report.termination, DETermination::AllFixed);
}
