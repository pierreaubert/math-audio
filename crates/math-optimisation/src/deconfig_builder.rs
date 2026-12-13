use super::adaptive_config::AdaptiveConfig;
use super::deconfig::DEConfig;
pub use super::error::DEError;
use super::mutation::Mutation;
use super::strategy::Strategy;
use super::types::CallbackAction;
use super::types::Crossover;
use super::types::DEIntermediate;
use super::types::Init;
use super::types::LinearPenalty;
use super::types::PolishConfig;
use ndarray::Array1;
use std::sync::Arc;

/// Fluent builder for `DEConfig` for ergonomic configuration.
///
/// # Example
///
/// ```rust
/// use math_audio_optimisation::{DEConfigBuilder, Strategy, Mutation};
///
/// let config = DEConfigBuilder::new()
///     .maxiter(500)
///     .popsize(20)
///     .strategy(Strategy::Best1Bin)
///     .mutation(Mutation::Factor(0.8))
///     .recombination(0.9)
///     .seed(42)
///     .build();
/// ```
pub struct DEConfigBuilder {
    pub(super) cfg: DEConfig,
}

impl Default for DEConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl DEConfigBuilder {
    /// Creates a new builder with default configuration.
    pub fn new() -> Self {
        Self {
            cfg: DEConfig::default(),
        }
    }
    /// Sets the maximum number of iterations.
    pub fn maxiter(mut self, v: usize) -> Self {
        self.cfg.maxiter = v;
        self
    }
    /// Caps objective evaluations without changing the generation or population schedule.
    ///
    /// Includes initialization, the optional initial guess, and polishing.
    /// The solver refuses a fresh run that cannot afford initialization and
    /// one complete generation (or initialization alone when `maxiter` is zero).
    pub fn maxeval(mut self, v: usize) -> Self {
        self.cfg.maxeval = Some(v);
        self
    }
    /// Delays the unchanged population convergence test until generation `v`.
    pub fn min_convergence_iter(mut self, v: usize) -> Self {
        self.cfg.min_convergence_iter = v;
        self
    }
    /// Sets the population size multiplier (validated on [`Self::build`]).
    pub fn popsize(mut self, v: usize) -> Self {
        self.cfg.popsize = v;
        self
    }
    /// Sets the relative convergence tolerance.
    pub fn tol(mut self, v: f64) -> Self {
        self.cfg.tol = v;
        self
    }
    /// Sets the absolute convergence tolerance.
    pub fn atol(mut self, v: f64) -> Self {
        self.cfg.atol = v;
        self
    }
    /// Sets the mutation factor configuration.
    pub fn mutation(mut self, v: Mutation) -> Self {
        self.cfg.mutation = v;
        self
    }
    /// Sets the crossover probability (CR).
    pub fn recombination(mut self, v: f64) -> Self {
        self.cfg.recombination = v;
        self
    }
    /// Sets the mutation/crossover strategy.
    pub fn strategy(mut self, v: Strategy) -> Self {
        self.cfg.strategy = v;
        self
    }
    /// Sets the crossover type.
    pub fn crossover(mut self, v: Crossover) -> Self {
        self.cfg.crossover = v;
        self
    }
    /// Sets the population initialization scheme.
    pub fn init(mut self, v: Init) -> Self {
        self.cfg.init = v;
        self
    }
    /// Sets the random seed for reproducibility.
    pub fn seed(mut self, v: u64) -> Self {
        self.cfg.seed = Some(v);
        self
    }
    /// Sets the integrality mask for mixed-integer optimization.
    pub fn integrality(mut self, v: Vec<bool>) -> Self {
        self.cfg.integrality = Some(v);
        self
    }
    /// Sets an initial guess to seed the population.
    pub fn x0(mut self, v: Array1<f64>) -> Self {
        self.cfg.x0 = Some(v);
        self
    }
    /// Seeds deliberately constructed candidates into the initial population.
    pub fn seed_candidates(mut self, v: Vec<Array1<f64>>) -> Self {
        self.cfg.seed_candidates = v;
        self
    }
    /// Sets the plateau window: consecutive generations within
    /// tolerance before convergence is accepted.
    pub fn plateau_generations(mut self, v: usize) -> Self {
        self.cfg.plateau_generations = Some(v);
        self
    }
    /// Enables/disables progress display.
    pub fn disp(mut self, v: bool) -> Self {
        self.cfg.disp = v;
        self
    }
    /// Sets a per-iteration callback function.
    pub fn callback(mut self, cb: Box<dyn FnMut(&DEIntermediate) -> CallbackAction>) -> Self {
        self.cfg.callback = Some(cb);
        self
    }
    /// Adds an inequality constraint penalty function.
    pub fn add_penalty_ineq<FN>(mut self, f: FN, w: f64) -> Self
    where
        FN: Fn(&Array1<f64>) -> f64 + Send + Sync + 'static,
    {
        self.cfg.penalty_ineq.push((Arc::new(f), w));
        self
    }
    /// Adds an equality constraint penalty function.
    pub fn add_penalty_eq<FN>(mut self, f: FN, w: f64) -> Self
    where
        FN: Fn(&Array1<f64>) -> f64 + Send + Sync + 'static,
    {
        self.cfg.penalty_eq.push((Arc::new(f), w));
        self
    }
    /// Sets a linear constraint penalty.
    pub fn linear_penalty(mut self, lp: LinearPenalty) -> Self {
        self.cfg.linear_penalty = Some(lp);
        self
    }
    /// Sets the polishing configuration.
    pub fn polish(mut self, pol: PolishConfig) -> Self {
        self.cfg.polish = Some(pol);
        self
    }
    /// Sets the adaptive DE configuration.
    pub fn adaptive(mut self, adaptive: AdaptiveConfig) -> Self {
        self.cfg.adaptive = adaptive;
        self
    }
    /// Enables/disables adaptive mutation.
    pub fn enable_adaptive_mutation(mut self, enable: bool) -> Self {
        self.cfg.adaptive.adaptive_mutation = enable;
        self
    }
    /// Enables/disables Wrapper Local Search.
    pub fn enable_wls(mut self, enable: bool) -> Self {
        self.cfg.adaptive.wls_enabled = enable;
        self
    }
    /// Sets the adaptive weight bounds.
    pub fn adaptive_weights(mut self, w_max: f64, w_min: f64) -> Self {
        self.cfg.adaptive.w_max = w_max;
        self.cfg.adaptive.w_min = w_min;
        self
    }
    /// Sets the parallel evaluation configuration.
    pub fn parallel(mut self, parallel: super::parallel_eval::ParallelConfig) -> Self {
        self.cfg.parallel = parallel;
        self
    }
    /// Enables/disables parallel evaluation.
    pub fn enable_parallel(mut self, enable: bool) -> Self {
        self.cfg.parallel.enabled = enable;
        self
    }
    /// Sets the number of parallel threads.
    pub fn parallel_threads(mut self, num_threads: usize) -> Self {
        self.cfg.parallel.num_threads = Some(num_threads);
        self
    }
    /// Sets the L-SHADE configuration.
    pub fn lshade(mut self, lshade: super::lshade::LShadeConfig) -> Self {
        self.cfg.lshade = lshade;
        self
    }
    /// Builds and returns the configuration.
    ///
    /// # Errors
    ///
    /// Returns `DEError::PopulationTooSmall` if `popsize < 4`,
    /// `DEError::InvalidCrossoverRate` if `recombination` is outside `[0, 1]`,
    /// `DEError::InvalidMutationFactor` if mutation factors are outside `[0, 2]`,
    /// or `DEError::InvalidConfig` if mutation range, tolerances, or adaptive
    /// weights are invalid.
    pub fn build(self) -> super::error::Result<DEConfig> {
        if self.cfg.popsize < 4 {
            return Err(DEError::PopulationTooSmall {
                pop_size: self.cfg.popsize,
            });
        }
        if !self.cfg.recombination.is_finite() || !(0.0..=1.0).contains(&self.cfg.recombination) {
            return Err(DEError::InvalidCrossoverRate {
                rate: self.cfg.recombination,
            });
        }
        match self.cfg.mutation {
            Mutation::Factor(factor) | Mutation::Adaptive { initial_f: factor } => {
                if !factor.is_finite() || !(0.0..=2.0).contains(&factor) {
                    return Err(DEError::InvalidMutationFactor { factor });
                }
            }
            Mutation::Range { min, max } => {
                if !min.is_finite() || !(0.0..=2.0).contains(&min) {
                    return Err(DEError::InvalidMutationFactor { factor: min });
                }
                if !max.is_finite() || !(0.0..=2.0).contains(&max) {
                    return Err(DEError::InvalidMutationFactor { factor: max });
                }
                if min >= max {
                    return Err(DEError::InvalidConfig {
                        message: format!(
                            "invalid mutation range: min ({min}) must be strictly less than max ({max})"
                        ),
                    });
                }
            }
        }
        if !self.cfg.tol.is_finite() || self.cfg.tol < 0.0 {
            return Err(DEError::InvalidConfig {
                message: format!("invalid relative tolerance tol={}", self.cfg.tol),
            });
        }
        if !self.cfg.atol.is_finite() || self.cfg.atol < 0.0 {
            return Err(DEError::InvalidConfig {
                message: format!("invalid absolute tolerance atol={}", self.cfg.atol),
            });
        }
        if !self.cfg.adaptive.w_max.is_finite()
            || !self.cfg.adaptive.w_min.is_finite()
            || self.cfg.adaptive.w_max < self.cfg.adaptive.w_min
        {
            return Err(DEError::InvalidConfig {
                message: format!(
                    "invalid adaptive weights: w_max ({}) must be >= w_min ({}) and finite",
                    self.cfg.adaptive.w_max, self.cfg.adaptive.w_min
                ),
            });
        }
        Ok(self.cfg)
    }
}
