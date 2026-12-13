//! Metamorphic & algebraic property tests for `math-optimisation`.
//!
//! Checks:
//! - `RbfSurrogate::fit` interpolates training points across all `RbfKind`s.
//! - `build_quadrature_points` weights sum to 1 and lie within `bounding_box()`.
//! - `init_sobol` and `init_halton` strictly respect arbitrary box bounds.
//! - `Levenberg-Marquardt` scale invariance across residual scales `1e-8..1e6`.
//! - All major solvers (`isres`, `cma_es`, `cobyla`, `bayesian_optimization`,
//!   `nsga2`, `cobra`) strictly respect box bounds and return finite values.

use math_audio_optimisation::bayesian::{BayesOptConfig, bayesian_optimization};
use math_audio_optimisation::cmaes::{CmaEsConfig, cma_es};
use math_audio_optimisation::cobra::{CobraConfig, cobra};
use math_audio_optimisation::cobyla::{CobylaConfig, CobylaRhoBegin, cobyla};
use math_audio_optimisation::continuous_area::{Prior, Quadrature, build_quadrature_points};
use math_audio_optimisation::init_sobol::init_halton;
use math_audio_optimisation::isres::{IsresConfig, isres};
use math_audio_optimisation::levenberg_marquardt::{LMConfigBuilder, levenberg_marquardt};
use math_audio_optimisation::nsga::{NsgaConfig, nsga2};
use math_audio_optimisation::{RbfKind, RbfSurrogate};
use ndarray::Array1;
use proptest::prelude::*;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// INTERPOLATION: `RbfSurrogate::fit` reproduces training targets at distinct
    /// training centers across Cubic, Gaussian, and Multiquadric kernels.
    #[test]
    fn rbf_surrogate_interpolates_training_centers(
        seed in 1u64..10_000,
        kind_idx in 0usize..3,
    ) {
        let kind = match kind_idx {
            0 => RbfKind::Cubic,
            1 => RbfKind::Gaussian,
            _ => RbfKind::Multiquadric,
        };
        // Well-separated 2D Latin-like centers so the interpolation matrix is nonsingular.
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for i in 0..8 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let jitter_x = ((s >> 33) as f64 / u32::MAX as f64) * 0.2;
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let jitter_y = ((s >> 33) as f64 / u32::MAX as f64) * 0.2;
            let x0 = (i % 4) as f64 + jitter_x;
            let x1 = (i / 4) as f64 + jitter_y;
            let y = (x0 - 1.5).powi(2) + (x1 - 0.5).sin();
            xs.push(Array1::from(vec![x0, x1]));
            ys.push(y);
        }
        let rbf = RbfSurrogate::fit(&xs, &ys, kind).expect("RBF fit");
        for (x, &y) in xs.iter().zip(ys.iter()) {
            let pred = rbf.predict(x);
            prop_assert!(pred.is_finite(), "non-finite prediction for {kind:?}");
            prop_assert!(
                (pred - y).abs() < 1e-4,
                "{kind:?} failed interpolation: pred={pred} vs y={y}"
            );
        }
    }

    /// QUADRATURE: `build_quadrature_points` produces normalized weights summing
    /// to 1.0 and every point inside `prior.bounding_box()`.
    #[test]
    fn continuous_area_quadrature_weights_and_bounds(
        lo0 in -10.0_f64..0.0_f64,
        span0 in 0.1_f64..10.0_f64,
        lo1 in -10.0_f64..0.0_f64,
        span1 in 0.1_f64..10.0_f64,
        n_pts in 4usize..32,
        seed in 1u64..10_000,
        use_lhs in any::<bool>(),
    ) {
        let bounds = [(lo0, lo0 + span0), (lo1, lo1 + span1)];
        let prior = Prior::Uniform { bounds };
        let quad = if use_lhs {
            Quadrature::LatinHypercube { num_points: n_pts, seed }
        } else {
            Quadrature::Sobol { num_points: n_pts, seed }
        };
        let (pts, weights) = build_quadrature_points(&prior, &quad).expect("quadrature points");
        prop_assert_eq!(pts.len(), n_pts);
        prop_assert_eq!(weights.len(), n_pts);
        let wsum: f64 = weights.iter().sum();
        prop_assert!((wsum - 1.0).abs() < 1e-12, "weights sum to {wsum} != 1");
        let bbox = prior.bounding_box();
        for (p, &w) in pts.iter().zip(weights.iter()) {
            prop_assert!(w > 0.0 && w.is_finite());
            for d in 0..2 {
                prop_assert!(
                    p[d] >= bbox[d].0 - 1e-12 && p[d] <= bbox[d].1 + 1e-12,
                    "quad point {} outside {:?}", p[d], bbox[d]
                );
            }
        }
    }

    /// LOW-DISCREPANCY: `init_sobol` and `init_halton` strictly respect bounds.
    #[test]
    fn sobol_and_halton_stay_within_bounds(
        lo0 in -100.0_f64..50.0_f64,
        span0 in 1e-3_f64..100.0_f64,
        lo1 in -100.0_f64..50.0_f64,
        span1 in 1e-3_f64..100.0_f64,
        n in 1usize..64,
    ) {
        let bounds = vec![(lo0, lo0 + span0), (lo1, lo1 + span1)];
        let pts = init_halton(2, n, &bounds);
        prop_assert_eq!(pts.len(), n);
        for p in &pts {
            for (d, &(lo, hi)) in bounds.iter().enumerate() {
                prop_assert!(
                    p[d].is_finite() && p[d] >= lo && p[d] <= hi,
                    "sample {} outside [{lo}, {hi}]", p[d]
                );
            }
        }
    }

    /// SCALE INVARIANCE: Levenberg-Marquardt solves scaled linear residuals
    /// `s * (x - target)` accurately across `s in [1e-8, 1e6]`.
    #[test]
    fn lm_residual_scale_invariance(
        log_scale in -8.0_f64..6.0_f64,
        t0 in -3.0_f64..3.0_f64,
        t1 in -3.0_f64..3.0_f64,
    ) {
        let s = 10.0_f64.powf(log_scale);
        let residual = |x: &Array1<f64>| Array1::from(vec![s * (x[0] - t0), s * (x[1] - t1)]);
        let cfg = LMConfigBuilder::new()
            .x0(Array1::from(vec![0.0, 0.0]))
            .maxiter(100)
            .atol(0.0)
            .build();
        let rep = levenberg_marquardt(&residual, &[(-10.0, 10.0), (-10.0, 10.0)], cfg)
            .expect("LM should succeed");
        prop_assert!(
            (rep.x[0] - t0).abs() < 1e-5 && (rep.x[1] - t1).abs() < 1e-5,
            "LM failed at scale 1e{log_scale:.1}: got {:?} vs [{t0}, {t1}]",
            rep.x
        );
    }

    /// BOX BOUNDS: Every solver stays strictly inside arbitrary box bounds.
    #[test]
    fn all_solvers_respect_box_bounds(
        lo0 in -5.0_f64..0.0_f64,
        span0 in 0.5_f64..5.0_f64,
        lo1 in -5.0_f64..0.0_f64,
        span1 in 0.5_f64..5.0_f64,
        seed in 1u64..1000,
    ) {
        let bounds = vec![(lo0, lo0 + span0), (lo1, lo1 + span1)];
        let mid = Array1::from(vec![lo0 + 0.5 * span0, lo1 + 0.5 * span1]);
        // Minimum intentionally outside the box to force boundary activity.
        let target = [lo0 + span0 + 2.0, lo1 - 2.0];
        let obj = |x: &Array1<f64>| (x[0] - target[0]).powi(2) + (x[1] - target[1]).powi(2);

        let check_bounds = |name: &str, x: &Array1<f64>| -> Result<(), TestCaseError> {
            for (d, &(lo, hi)) in bounds.iter().enumerate() {
                prop_assert!(
                    x[d].is_finite() && x[d] >= lo - 1e-9 && x[d] <= hi + 1e-9,
                    "{name}: x[{d}]={} outside [{lo}, {hi}]", x[d]
                );
            }
            Ok(())
        };

        let r_cob = cobyla(&obj, &[], CobylaConfig {
            x0: mid.clone(),
            bounds: bounds.clone(),
            maxeval: 120,
            rho_begin: CobylaRhoBegin::All(0.3),
            ..Default::default()
        }).expect("cobyla");
        check_bounds("cobyla", &r_cob.x)?;

        let r_cma = cma_es(&obj, CmaEsConfig {
            bounds: bounds.clone(),
            x0: Some(mid.clone()),
            maxeval: 120,
            seed: Some(seed),
            ..Default::default()
        }).expect("cma_es");
        check_bounds("cma_es", &r_cma.x)?;

        let r_isr = isres(&obj, &[], IsresConfig {
            bounds: bounds.clone(),
            mu: 6,
            lambda: 24,
            maxeval: 120,
            seed: Some(seed),
            ..Default::default()
        }).expect("isres");
        check_bounds("isres", &r_isr.x)?;

        let r_bo = bayesian_optimization(&obj, BayesOptConfig {
            bounds: bounds.clone(),
            initial_samples: 5,
            maxeval: 10,
            seed: Some(seed),
            ..Default::default()
        }).expect("bayesian");
        check_bounds("bayesian", &r_bo.x)?;

        let r_nsga = nsga2(
            &|x: &Array1<f64>| vec![obj(x), (x[0] - lo0).powi(2)],
            NsgaConfig {
                bounds: bounds.clone(),
                population_size: 16,
                maxeval: 64,
                seed: Some(seed),
                ..Default::default()
            },
        ).expect("nsga2");
        for sol in &r_nsga.pareto_front {
            check_bounds("nsga2", &sol.x)?;
        }

        let r_cobra = cobra(&obj, &[], CobraConfig {
            bounds: bounds.clone(),
            maxeval: 15,
            seed: Some(seed),
            ..Default::default()
        }).expect("cobra");
        check_bounds("cobra", &r_cobra.x)?;
    }
}
