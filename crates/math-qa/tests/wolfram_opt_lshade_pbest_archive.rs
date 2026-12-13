//! Wolfram cross-check: L-SHADE current-to-pbest/1 archive union sampling & pbest selection.
//!
//! Oracle: `wolfram/opt_lshade_pbest_archive.wls`.

use math_audio_optimisation::{
    AdaptiveConfig, DEConfigBuilder, LShadeConfig, ParallelConfig, Strategy, differential_evolution,
};
use math_qa::{QaResult, assert_close, emit_result, provenance, reference, rel_error};
use ndarray::Array1;
use std::sync::{Arc, Mutex};

const CASE: &str = "opt_lshade_pbest_archive";
const CASE_ID: &str = "math-qa.opt-lshade-pbest-archive.v1";
const TOL: f64 = 0.30;

#[test]
fn wolfram_opt_lshade_pbest_archive() {
    let Some(ref_json) = reference(CASE, "opt_lshade_pbest_archive.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let p_arch_20_1: f64 = serde_json::from_value(ref_json["p_arch_20_1"].clone()).unwrap();
    let pbest_mean_np10: f64 = serde_json::from_value(ref_json["pbest_mean_np10"].clone()).unwrap();

    // 1) Archive union probability test: NP = 20, |A| = 1.
    //    Seed 19 individuals in [0.0, 1.8e-4] (energy 0.0) and 1 outlier at 1.0 (energy 1.0).
    //    When the outlier's gen-1 trial lands in [-0.008, 0.008], |A| == 1 ({[1.0]}) and all
    //    20 members of P are in [-0.008, 0.008]. In gen 2, trial < -0.06 iff r2 came from A.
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
        // evals[0..20] = init, evals[20..40] = gen 1, evals[40..60] = gen 2.
        if evals.len() >= 60 && evals[39].abs() <= 0.008 {
            for &v in &evals[40..60] {
                arch_trials += 1;
                if v < -0.06 {
                    arch_hits += 1;
                }
            }
        }
    }
    assert!(
        arch_trials >= 500,
        "expected >= 500 qualifying gen-2 trials, got {arch_trials}"
    );
    let observed_arch_rate = arch_hits as f64 / arch_trials as f64;
    let err_arch = rel_error(observed_arch_rate, p_arch_20_1);
    assert_close(observed_arch_rate, p_arch_20_1, TOL, "archive union rate");

    // 2) pbest selection at p = 1.0 (pbest_size == NP = 10):
    //    Population {0, 1, ..., 9}, f(x) = x. Uniform pbest gives E[trial] = 4.5.
    let seeds_pbest: Vec<Array1<f64>> = (0..10).map(|k| Array1::from(vec![k as f64])).collect();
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
            .seed_candidates(seeds_pbest.clone())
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
    let observed_pbest_mean = trial_sum / trial_count as f64;
    let err_pbest = rel_error(observed_pbest_mean, pbest_mean_np10);
    assert_close(
        observed_pbest_mean,
        pbest_mean_np10,
        TOL,
        "p=1.0 pbest trial mean",
    );

    let max_err = err_arch.max(err_pbest);
    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_relative_error".to_string(),
        unit: "ratio".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
