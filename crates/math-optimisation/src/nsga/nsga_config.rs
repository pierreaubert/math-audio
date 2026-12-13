use super::individual::nsga;
use super::types::NsgaReport;
use super::types::NsgaVariant;
use crate::error::{DEError, Result};
use ndarray::Array1;

/// Configuration for [`nsga`].
#[derive(Debug, Clone)]
pub struct NsgaConfig {
    /// `(lower, upper)` bounds per parameter.
    pub bounds: Vec<(f64, f64)>,
    /// Optional initial individual. Values outside bounds are clipped.
    pub x0: Option<Array1<f64>>,
    /// Population size. `0` uses `max(40, 10 * n_params)`.
    pub population_size: usize,
    /// Maximum objective evaluations.
    pub maxeval: usize,
    /// Simulated-binary crossover probability.
    pub crossover_prob: f64,
    /// Per-variable polynomial mutation probability. `None` uses `1 / n`.
    pub mutation_prob: Option<f64>,
    /// Simulated-binary crossover distribution index.
    pub eta_c: f64,
    /// Polynomial mutation distribution index.
    pub eta_m: f64,
    /// NSGA-II or NSGA-III survival selection.
    pub variant: NsgaVariant,
    /// Das-Dennis reference-direction partitions for NSGA-III.
    ///
    /// `0` selects a dimension-dependent default.
    pub reference_partitions: usize,
    /// Optional RNG seed for deterministic runs.
    pub seed: Option<u64>,
}

impl Default for NsgaConfig {
    fn default() -> Self {
        Self {
            bounds: Vec::new(),
            x0: None,
            population_size: 0,
            maxeval: 10_000,
            crossover_prob: 0.9,
            mutation_prob: None,
            eta_c: 15.0,
            eta_m: 20.0,
            variant: NsgaVariant::Nsga2,
            reference_partitions: 0,
            seed: None,
        }
    }
}

/// Run NSGA-II with crowding-distance survival selection.
pub fn nsga2<F>(f: &F, mut config: NsgaConfig) -> Result<NsgaReport>
where
    F: Fn(&Array1<f64>) -> Vec<f64> + Sync,
{
    config.variant = NsgaVariant::Nsga2;
    nsga(f, config)
}

/// Run NSGA-III with reference-direction niching survival selection.
pub fn nsga3<F>(f: &F, mut config: NsgaConfig) -> Result<NsgaReport>
where
    F: Fn(&Array1<f64>) -> Vec<f64> + Sync,
{
    config.variant = NsgaVariant::Nsga3;
    nsga(f, config)
}

pub(super) fn effective_population_size(config: &NsgaConfig) -> Result<usize> {
    let n = config.bounds.len();
    if n == 0 {
        return Err(DEError::BoundsMismatch {
            lower_len: 0,
            upper_len: 0,
        });
    }
    for (i, (lo, hi)) in config.bounds.iter().enumerate() {
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(DEError::InvalidBounds {
                index: i,
                lower: *lo,
                upper: *hi,
            });
        }
        if !(hi - lo).is_finite() {
            return Err(DEError::InvalidConfig {
                message: format!("bound span at index {i} overflows finite f64"),
            });
        }
    }
    if let Some(ref x0) = config.x0 {
        if x0.len() != n {
            return Err(DEError::X0DimensionMismatch {
                expected: n,
                got: x0.len(),
            });
        }
        if x0.iter().any(|v| !v.is_finite()) {
            return Err(DEError::InvalidConfig {
                message: "initial guess x0 contains non-finite values".into(),
            });
        }
    }
    if !config.crossover_prob.is_finite() || !(0.0..=1.0).contains(&config.crossover_prob) {
        return Err(DEError::InvalidCrossoverRate {
            rate: config.crossover_prob,
        });
    }
    if config
        .mutation_prob
        .is_some_and(|p| !p.is_finite() || !(0.0..=1.0).contains(&p))
    {
        return Err(DEError::InvalidConfig {
            message: "mutation probability must be finite and in [0, 1]".into(),
        });
    }
    if !config.eta_c.is_finite() || !config.eta_m.is_finite() {
        return Err(DEError::InvalidConfig {
            message: "distribution indices eta_c and eta_m must be finite".into(),
        });
    }
    let pop_size = if config.population_size == 0 {
        n.checked_mul(10)
            .ok_or_else(|| DEError::InvalidConfig {
                message: "population size overflow".into(),
            })?
            .max(40)
    } else {
        config.population_size
    }
    .max(4);
    if config.maxeval < pop_size {
        return Err(DEError::InvalidConfig {
            message: "evaluation budget cannot initialize the full NSGA population".into(),
        });
    }
    Ok(pop_size)
}
