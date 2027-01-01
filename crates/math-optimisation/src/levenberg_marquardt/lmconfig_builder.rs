use super::error::LMError;
use super::types::JacobianFn;
use super::types::LMCallback;
use super::types::LMCallbackAction;
use super::types::LMConfig;
use super::types::LMIntermediate;
use super::types::LMResult;
use ndarray::{Array1, Array2};

/// Fluent builder for [`LMConfig`].
pub struct LMConfigBuilder {
    pub(super) maxiter: usize,
    pub(super) maxeval: Option<usize>,
    pub(super) tol: f64,
    pub(super) atol: f64,
    pub(super) lambda_init: f64,
    pub(super) jacobian_epsilon: f64,
    pub(super) jacobian: Option<JacobianFn>,
    pub(super) x0: Option<Array1<f64>>,
    pub(super) weights: Option<Array1<f64>>,
    pub(super) disp: bool,
    pub(super) callback: Option<LMCallback>,
}

impl LMConfigBuilder {
    /// Create a new builder with defaults.
    pub fn new() -> Self {
        Self {
            maxiter: 100,
            maxeval: None,
            tol: 1e-10,
            atol: 1e-14,
            lambda_init: 1.0,
            jacobian_epsilon: 1e-8,
            jacobian: None,
            x0: None,
            weights: None,
            disp: false,
            callback: None,
        }
    }

    /// Set the initial guess (required).
    pub fn x0(mut self, x0: Array1<f64>) -> Self {
        self.x0 = Some(x0);
        self
    }

    /// Maximum number of iterations.
    pub fn maxiter(mut self, n: usize) -> Self {
        self.maxiter = n;
        self
    }

    /// Maximum number of residual function evaluations (including finite-difference
    /// Jacobian probes and trial steps).
    pub fn maxeval(mut self, n: usize) -> Self {
        self.maxeval = Some(n);
        self
    }

    /// Relative convergence tolerance.
    pub fn tol(mut self, t: f64) -> Self {
        self.tol = t;
        self
    }

    /// Absolute convergence tolerance.
    pub fn atol(mut self, t: f64) -> Self {
        self.atol = t;
        self
    }

    /// Initial damping factor.
    pub fn lambda_init(mut self, l: f64) -> Self {
        self.lambda_init = l;
        self
    }

    /// Finite-difference epsilon for Jacobian.
    pub fn jacobian_epsilon(mut self, eps: f64) -> Self {
        self.jacobian_epsilon = eps;
        self
    }

    /// Analytic Jacobian `J[i, j] = dr_i/dx_j` as an
    /// `(n_residuals x n_params)` matrix. When set, the solver skips central
    /// finite differences (saving `2 * n_params` residual evaluations per
    /// iteration); `jacobian_epsilon` is then ignored.
    pub fn jacobian<F>(mut self, f: F) -> Self
    where
        F: Fn(&Array1<f64>) -> Array2<f64> + 'static,
    {
        self.jacobian = Some(Box::new(f));
        self
    }

    /// Per-residual weights.
    pub fn weights(mut self, w: Array1<f64>) -> Self {
        self.weights = Some(w);
        self
    }

    /// Print progress.
    pub fn disp(mut self, d: bool) -> Self {
        self.disp = d;
        self
    }

    /// Progress callback.
    pub fn callback(mut self, cb: Box<dyn FnMut(&LMIntermediate) -> LMCallbackAction>) -> Self {
        self.callback = Some(cb);
        self
    }

    /// Fallibly build the config, returning [`LMError::InvalidConfig`] when `x0`
    /// was not provided or when configuration scalars are invalid.
    pub fn try_build(self) -> LMResult<LMConfig> {
        let Some(x0) = self.x0 else {
            return Err(LMError::InvalidConfig(
                "LMConfigBuilder: x0 is required".into(),
            ));
        };
        if x0.is_empty() {
            return Err(LMError::InvalidConfig(
                "LMConfigBuilder: x0 must be non-empty".into(),
            ));
        }
        if x0.iter().any(|v| !v.is_finite()) {
            return Err(LMError::InvalidConfig(
                "LMConfigBuilder: x0 must contain only finite values".into(),
            ));
        }
        if self.maxeval == Some(0) {
            return Err(LMError::InvalidConfig(
                "LMConfigBuilder: maxeval must be greater than zero".into(),
            ));
        }
        Ok(LMConfig {
            maxiter: self.maxiter,
            maxeval: self.maxeval,
            tol: self.tol,
            atol: self.atol,
            lambda_init: self.lambda_init,
            jacobian_epsilon: self.jacobian_epsilon,
            jacobian: self.jacobian,
            x0,
            weights: self.weights,
            disp: self.disp,
            callback: self.callback,
        })
    }

    /// Build the config.
    ///
    /// Prefer [`Self::try_build`] for upfront validation. If `x0` was omitted,
    /// `x0` defaults to an empty vector which [`super::levenberg_marquardt`]
    /// rejects with [`LMError::DimensionMismatch`] rather than panicking.
    pub fn build(self) -> LMConfig {
        LMConfig {
            maxiter: self.maxiter,
            maxeval: self.maxeval,
            tol: self.tol,
            atol: self.atol,
            lambda_init: self.lambda_init,
            jacobian_epsilon: self.jacobian_epsilon,
            jacobian: self.jacobian,
            x0: self.x0.unwrap_or_else(|| Array1::zeros(0)),
            weights: self.weights,
            disp: self.disp,
            callback: self.callback,
        }
    }
}

impl Default for LMConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}
