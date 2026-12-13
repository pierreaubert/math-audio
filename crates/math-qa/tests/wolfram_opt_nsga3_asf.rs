//! Wolfram cross-check: Deb & Jain (2014) NSGA-III ASF normalization and ZDT1 Pareto front.
//!
//! Oracle: `wolfram/opt_nsga3_asf.wls` computes Das-Dennis reference lattice counts,
//! exact ASF extreme-point hyperplane intercepts on a 3-objective scaled simplex front
//! with a dominated outlier in S_t \ F_1, and exact ZDT1 Pareto front points.
//!
//! Cross-check:
//! 1. Run `nsga3` on the 3-objective scaled simplex front with an asymmetric dominated
//!    outlier region (both large-finite and NaN/Inf) and verify that `nsga3` covers all
//!    three corners (using ASF hyperplane normalization rather than raw S_t min/max).
//! 2. Run `nsga2` and `nsga3` on ZDT1 (n = 4) and verify proximity to the exact Wolfram
//!    Pareto front `f2 = 1 - sqrt(f1)`.

use math_audio_optimisation::nsga::{NsgaConfig, nsga2, nsga3};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};
use ndarray::Array1;

const CASE: &str = "opt_nsga3_asf";
const CASE_ID: &str = "math-qa.opt-nsga3-asf.v1";
const TOL: f64 = 0.05;

fn scaled_simplex_with_outlier(x: &Array1<f64>, use_nan: bool) -> Vec<f64> {
    let s = x[0] + x[1];
    if s <= 1.0 {
        vec![1.0 + 2.0 * x[0], 2.0 + 4.0 * x[1], 3.0 + 6.0 * (1.0 - s)]
    } else if use_nan {
        vec![f64::NAN, 3.0, 6.5]
    } else {
        vec![1200.0 + 100.0 * s, 3.0, 6.5]
    }
}

fn zdt1(x: &Array1<f64>) -> Vec<f64> {
    let n = x.len() as f64;
    let sum_rest: f64 = x.iter().skip(1).sum();
    let g = 1.0 + 9.0 * sum_rest / (n - 1.0);
    let f1 = x[0];
    let f2 = g * (1.0 - (f1 / g).sqrt());
    vec![f1, f2]
}

#[test]
fn wolfram_opt_nsga3_asf() {
    let Some(ref_json) = reference(CASE, "opt_nsga3_asf.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let ideal: Vec<f64> = serde_json::from_value(ref_json["ideal"].clone()).unwrap();
    let intercepts: Vec<f64> = serde_json::from_value(ref_json["intercepts"].clone()).unwrap();
    let zdt1_f1: Vec<f64> = serde_json::from_value(ref_json["zdt1_f1"].clone()).unwrap();
    let zdt1_f2: Vec<f64> = serde_json::from_value(ref_json["zdt1_f2"].clone()).unwrap();

    let mut worst_err = 0.0_f64;

    // 1. NSGA-III on the 3-objective scaled simplex with both large-finite and NaN outlier regions.
    // Because population_size = 15 == Das-Dennis |W(3,4)| and every generation evaluates 15
    // offspring (several in x0+x1 > 1), S_t = 30 contains dominated outliers in x0+x1 > 1.
    // Pre-fix `objective_ranges` sets nadir[0] >= 1200 (or Inf for NaN), collapsing norm[0] ~ 0
    // and failing to retain the f0-extreme corner (norm[0] = 1.0).
    for use_nan in [false, true] {
        let report = nsga3(
            &|x| scaled_simplex_with_outlier(x, use_nan),
            NsgaConfig {
                bounds: vec![(0.0, 1.0), (0.0, 1.0)],
                population_size: 15,
                maxeval: 450,
                reference_partitions: 4,
                seed: Some(42),
                ..Default::default()
            },
        )
        .expect("nsga3 should run on scaled simplex");

        let mut max_norm = [0.0_f64; 3];
        for sol in &report.pareto_front {
            let norm: Vec<f64> = (0..3)
                .map(|k| (sol.objectives[k] - ideal[k]) / intercepts[k])
                .collect();
            let plane_err = (norm[0] + norm[1] + norm[2] - 1.0).abs();
            assert_close_abs(plane_err, 0.0, 1e-12, "simplex hyperplane residual");
            for k in 0..3 {
                max_norm[k] = max_norm[k].max(norm[k]);
            }
        }
        for (k, &m) in max_norm.iter().enumerate() {
            let gap = (1.0 - m).max(0.0);
            worst_err = worst_err.max(gap);
            assert!(
                gap <= TOL,
                "nsga3 (use_nan={use_nan}) missed corner {k}: max normalized coord = {m:.4} (gap = {gap:.4} > {TOL})"
            );
        }
    }

    // 2. ZDT1 front verification against Wolfram analytical curve for both nsga2 and nsga3.
    for variant_is_3 in [false, true] {
        let cfg = NsgaConfig {
            bounds: vec![(0.0, 1.0); 4],
            population_size: 40,
            maxeval: 4000,
            reference_partitions: 39,
            seed: Some(7),
            ..Default::default()
        };
        let report = if variant_is_3 {
            nsga3(&zdt1, cfg).expect("nsga3 zdt1")
        } else {
            nsga2(&zdt1, cfg).expect("nsga2 zdt1")
        };
        for (&f1_ref, &f2_ref) in zdt1_f1.iter().zip(zdt1_f2.iter()) {
            let min_dist = report
                .pareto_front
                .iter()
                .map(|s| (s.objectives[0] - f1_ref).hypot(s.objectives[1] - f2_ref))
                .fold(f64::INFINITY, f64::min);
            worst_err = worst_err.max(min_dist);
            assert!(
                min_dist <= TOL,
                "ZDT1 (nsga3={variant_is_3}) missed ({f1_ref}, {f2_ref}): min_dist={min_dist:.4}"
            );
        }
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "ratio".to_string(),
        error: worst_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
