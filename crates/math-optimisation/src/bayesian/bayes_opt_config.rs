use super::consts::learn_lengthscales;
use super::gaussian_process::GaussianProcess;
use super::misc::clip_to_bounds;
use super::misc::is_new_point;
use super::misc::normalize;
use super::misc::random_point;
use super::types::BayesAcquisition;
use super::types::BayesOptCallback;
use crate::bounds_validation::{validate_bounds_finite_span, validate_x0};
use crate::error::{DEError, Result};
use crate::init_sobol::{init_halton, init_halton_offset};
use crate::parallel_eval::ParallelConfig;
use ndarray::Array1;
use rand::rngs::StdRng;

/// Configuration for [`bayesian_optimization`].
pub struct BayesOptConfig {
    /// `(lower, upper)` bounds per parameter.
    pub bounds: Vec<(f64, f64)>,
    /// Optional initial point. Values outside bounds are clipped.
    pub x0: Option<Array1<f64>>,
    /// Number of Sobol hot-start samples. `0` uses a dimension-dependent default.
    pub initial_samples: usize,
    /// Number of candidates evaluated per BO iteration. `0` uses `1`.
    pub batch_size: usize,
    /// Maximum objective evaluations.
    pub maxeval: usize,
    /// Number of acquisition candidates considered per iteration.
    pub candidate_pool_size: usize,
    /// Optional ARD lengthscales in normalised parameter coordinates.
    pub lengthscales: Option<Vec<f64>>,
    /// Signal variance for the Matérn-5/2 kernel.
    pub kernel_variance: f64,
    /// Diagonal observation-noise/jitter floor.
    pub noise: f64,
    /// EI exploration offset. Larger values prefer uncertain candidates.
    pub exploration: f64,
    /// Stop once the candidate-pool posterior standard deviation drops below
    /// this value. `0.0` disables the uncertainty stop.
    pub posterior_std_threshold: f64,
    /// Parallel batch-evaluation configuration.
    pub parallel: ParallelConfig,
    /// Optional RNG seed for deterministic runs.
    pub seed: Option<u64>,
    /// Acquisition strategy.
    pub acquisition: BayesAcquisition,
    /// Optional per-iteration callback. Returning [`CallbackAction::Stop`]
    /// terminates early with the best point seen so far.
    pub callback: Option<BayesOptCallback>,
}

impl Default for BayesOptConfig {
    fn default() -> Self {
        Self {
            bounds: Vec::new(),
            x0: None,
            initial_samples: 0,
            batch_size: 1,
            maxeval: 500,
            candidate_pool_size: 0,
            lengthscales: None,
            kernel_variance: 1.0,
            noise: 1e-8,
            exploration: 0.01,
            posterior_std_threshold: 0.0,
            parallel: ParallelConfig::default(),
            seed: None,
            acquisition: BayesAcquisition::QExpectedImprovement,
            callback: None,
        }
    }
}

pub(super) fn validate_config(config: &BayesOptConfig) -> Result<()> {
    validate_bounds_finite_span(&config.bounds)?;
    if let Some(ref x0) = config.x0 {
        validate_x0(x0, config.bounds.len())?;
    }
    if let Some(ref ls) = config.lengthscales
        && ls.iter().any(|v| !v.is_finite() || *v <= 0.0)
    {
        return Err(DEError::InvalidConfig {
            message: "lengthscales must be finite and positive".into(),
        });
    }
    if !config.kernel_variance.is_finite() || config.kernel_variance <= 0.0 {
        return Err(DEError::InvalidConfig {
            message: "kernel_variance must be finite and positive".into(),
        });
    }
    if !config.noise.is_finite() || config.noise < 0.0 {
        return Err(DEError::InvalidConfig {
            message: "noise must be finite and non-negative".into(),
        });
    }
    if !config.exploration.is_finite() || config.exploration < 0.0 {
        return Err(DEError::InvalidConfig {
            message: "exploration must be finite and non-negative".into(),
        });
    }
    if !config.posterior_std_threshold.is_finite() || config.posterior_std_threshold < 0.0 {
        return Err(DEError::InvalidConfig {
            message: "posterior_std_threshold must be finite and non-negative".into(),
        });
    }
    if config.maxeval == 0 {
        return Err(DEError::InvalidConfig {
            message: "maxeval must be greater than zero".into(),
        });
    }
    Ok(())
}

/// Sanitize objective targets for GP fitting.
///
/// Returns `None` when zero finite observations exist (caller should fall back
/// to bounded low-discrepancy/random infill). When finite and non-finite
/// observations are mixed, non-finite targets are replaced by
/// `finite_max + max(finite_max - finite_min, 1.0)`.
pub(super) fn sanitize_targets(ys: &[f64]) -> Option<Vec<f64>> {
    let mut finite_min = f64::INFINITY;
    let mut finite_max = f64::NEG_INFINITY;
    let mut any_non_finite = false;
    for &y in ys {
        if y.is_finite() {
            finite_min = finite_min.min(y);
            finite_max = finite_max.max(y);
        } else {
            any_non_finite = true;
        }
    }
    if !finite_min.is_finite() {
        return None;
    }
    if !any_non_finite {
        return Some(ys.to_vec());
    }
    let span = (finite_max - finite_min).abs().max(1.0);
    let penalty = finite_max + span;
    Some(
        ys.iter()
            .map(|&y| if y.is_finite() { y } else { penalty })
            .collect(),
    )
}

pub(super) fn fit_gp(
    xs_norm: &[Array1<f64>],
    ys: &[f64],
    initial_lengthscales: &[f64],
    fixed_lengthscales: bool,
    config: &BayesOptConfig,
) -> Result<GaussianProcess> {
    let kernel_variance = config.kernel_variance.max(1e-12);
    let lengthscales = if fixed_lengthscales {
        initial_lengthscales.to_vec()
    } else {
        learn_lengthscales(
            xs_norm,
            ys,
            initial_lengthscales,
            kernel_variance,
            config.noise,
        )?
    };
    GaussianProcess::fit(xs_norm, ys, &lengthscales, kernel_variance, config.noise)
}

pub(super) fn fit_gp_with_stop(
    xs_norm: &[Array1<f64>],
    ys: &[f64],
    initial_lengthscales: &[f64],
    fixed_lengthscales: bool,
    config: &BayesOptConfig,
    stop: &super::stop::StopCheck<'_>,
) -> Result<Option<GaussianProcess>> {
    if stop.requested() {
        return Ok(None);
    }
    let kernel_variance = config.kernel_variance.max(1e-12);
    let lengthscales = if fixed_lengthscales {
        initial_lengthscales.to_vec()
    } else {
        super::consts::learn_lengthscales_with_stop(
            xs_norm,
            ys,
            initial_lengthscales,
            kernel_variance,
            config.noise,
            stop,
        )?
    };
    if stop.requested() {
        return Ok(None);
    }
    GaussianProcess::fit(xs_norm, ys, &lengthscales, kernel_variance, config.noise).map(Some)
}

pub(super) fn initial_design(config: &BayesOptConfig, initial_samples: usize) -> Vec<Array1<f64>> {
    let mut samples = Vec::with_capacity(initial_samples);
    if let Some(ref x0) = config.x0 {
        samples.push(clip_to_bounds(x0, &config.bounds));
    }

    let needed = initial_samples.saturating_sub(samples.len());
    for s in init_halton(config.bounds.len(), needed, &config.bounds) {
        samples.push(Array1::from(s));
    }
    samples
}

pub(super) fn candidate_pool(
    config: &BayesOptConfig,
    size: usize,
    existing_norm: &[Array1<f64>],
    halton_offset: usize,
    rng: &mut StdRng,
) -> Vec<Array1<f64>> {
    let mut candidates = Vec::with_capacity(size);
    let sobol_count = size / 2;
    for s in init_halton_offset(
        config.bounds.len(),
        sobol_count,
        halton_offset,
        &config.bounds,
    ) {
        let x = Array1::from(s);
        if is_new_point(
            &normalize(&x, &config.bounds),
            existing_norm,
            &candidates,
            &config.bounds,
        ) {
            candidates.push(x);
        }
    }
    let mut attempts = 0usize;
    while candidates.len() < size && attempts < size.saturating_mul(20).max(1000) {
        let x = random_point(&config.bounds, rng);
        if is_new_point(
            &normalize(&x, &config.bounds),
            existing_norm,
            &candidates,
            &config.bounds,
        ) {
            candidates.push(x);
        }
        attempts += 1;
    }
    candidates
}
