use super::error::LMError;
use super::jtw::jtw_j;
use super::jtw::jtw_r;
use super::misc::jacobian_step;
use super::misc::project;
use super::misc::solve_linear_system;
use super::misc::weighted_sos;
use ndarray::{Array1, Array2};

/// Result alias for LM operations.
pub type LMResult<T> = std::result::Result<T, LMError>;

/// Action returned by a progress callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LMCallbackAction {
    /// Keep iterating.
    Continue,
    /// Stop early.
    Stop,
}

/// Snapshot of solver state passed to the callback.
pub struct LMIntermediate {
    /// Current parameter vector.
    pub x: Array1<f64>,
    /// Current objective value (weighted sum of squared residuals).
    pub fun: f64,
    /// Current damping parameter.
    pub lambda: f64,
    /// Iteration number.
    pub iter: usize,
}

/// Progress callback type for the LM solver.
pub type LMCallback = Box<dyn FnMut(&LMIntermediate) -> LMCallbackAction>;

/// Analytic Jacobian function for the LM solver.
///
/// Maps `x` to the `(n_residuals x n_params)` Jacobian matrix `J[i, j] =
/// dr_i/dx_j`. When supplied via [`LMConfig::jacobian`], the solver calls it
/// instead of the built-in central finite differences, saving `2 * n_params`
/// residual evaluations per iteration and avoiding differencing error.
pub type JacobianFn = Box<dyn Fn(&Array1<f64>) -> Array2<f64>>;

/// Configuration for the LM solver.
pub struct LMConfig {
    /// Maximum iterations (default 100).
    pub maxiter: usize,
    /// Optional maximum number of residual function evaluations (default `None`).
    pub maxeval: Option<usize>,
    /// Relative convergence tolerance on the objective.
    pub tol: f64,
    /// Absolute convergence tolerance on the objective.
    pub atol: f64,
    /// Initial damping parameter (default 1.0).
    pub lambda_init: f64,
    /// Finite-difference step for Jacobian approximation (default 1e-8).
    pub jacobian_epsilon: f64,
    /// Optional analytic Jacobian. When `Some`, the solver uses it instead of
    /// central finite differences (and `jacobian_epsilon` is ignored).
    /// The function must return an `(n_residuals x n_params)` matrix; a shape
    /// mismatch returns [`LMError::JacobianDimensionMismatch`].
    pub jacobian: Option<JacobianFn>,
    /// Initial guess (required).
    pub x0: Array1<f64>,
    /// Per-residual weights (optional; default = uniform).
    pub weights: Option<Array1<f64>>,
    /// Print progress to stderr.
    pub disp: bool,
    /// Optional progress callback.
    pub callback: Option<LMCallback>,
}

/// Result of a Levenberg-Marquardt optimization.
#[derive(Debug)]
pub struct LMReport {
    /// Optimal parameter vector.
    pub x: Array1<f64>,
    /// Final objective value (weighted sum of squared residuals).
    pub fun: f64,
    /// Final residual vector.
    pub residuals: Array1<f64>,
    /// Whether the solver converged.
    pub success: bool,
    /// Human-readable termination message.
    pub message: String,
    /// Number of iterations performed.
    pub nit: usize,
    /// Number of residual function evaluations.
    pub nfev: usize,
}

/// Bounded Levenberg-Marquardt nonlinear least-squares solver.
///
/// Minimizes `sum_i  w_i * r_i(x)^2` subject to `bounds[j].0 <= x[j] <= bounds[j].1`.
///
/// # Arguments
/// * `residual_fn` — returns the residual vector `r(x)`.
/// * `bounds` — per-parameter `(lower, upper)` pairs.
/// * `config` — solver configuration (must include `x0`). Set
///   [`LMConfig::jacobian`] to supply an analytic Jacobian instead of the
///   default central finite differences.
///
/// # Example: fit a linear model to data
///
/// ```rust
/// use math_audio_optimisation::{LMConfigBuilder, levenberg_marquardt};
/// use ndarray::Array1;
///
/// // Data from y = 2.5 * x - 1.0, sampled at x = 0, 1, 2, 3.
/// let xs = [0.0, 1.0, 2.0, 3.0];
/// let ys = [-1.0, 1.5, 4.0, 6.5];
/// let residuals = |p: &Array1<f64>| {
///     xs.iter()
///         .zip(ys.iter())
///         .map(|(&x, &y)| p[0] * x + p[1] - y)
///         .collect::<Vec<_>>()
///         .into()
/// };
/// let config = LMConfigBuilder::new()
///     .x0(Array1::from_vec(vec![0.0, 0.0]))
///     .maxiter(50)
///     .build();
/// let report = levenberg_marquardt(&residuals, &[(0.0, 10.0), (-10.0, 10.0)], config)
///     .expect("levenberg_marquardt");
/// assert!((report.x[0] - 2.5).abs() < 1e-6);
/// assert!((report.x[1] + 1.0).abs() < 1e-6);
/// ```
pub fn levenberg_marquardt<F>(
    residual_fn: &F,
    bounds: &[(f64, f64)],
    config: LMConfig,
) -> LMResult<LMReport>
where
    F: Fn(&Array1<f64>) -> Array1<f64>,
{
    let n_params = config.x0.len();

    // --- Validate inputs ---
    if n_params == 0 || bounds.len() != n_params {
        return Err(LMError::DimensionMismatch {
            x0_len: n_params,
            bounds_len: bounds.len(),
        });
    }
    for (i, &(lo, hi)) in bounds.iter().enumerate() {
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(LMError::InvalidBounds {
                index: i,
                lower: lo,
                upper: hi,
            });
        }
    }
    if config.x0.iter().any(|v| !v.is_finite()) {
        return Err(LMError::InvalidConfig(
            "initial guess x0 must contain only finite values".into(),
        ));
    }
    if config.maxeval == Some(0) {
        return Err(LMError::InvalidConfig(
            "maxeval must be greater than zero".into(),
        ));
    }
    if !config.tol.is_finite() || config.tol < 0.0 {
        return Err(LMError::InvalidConfig(
            "tol must be finite and non-negative".into(),
        ));
    }
    if !config.atol.is_finite() || config.atol < 0.0 {
        return Err(LMError::InvalidConfig(
            "atol must be finite and non-negative".into(),
        ));
    }
    if !config.lambda_init.is_finite() || config.lambda_init <= 0.0 {
        return Err(LMError::InvalidConfig(
            "lambda_init must be finite and positive".into(),
        ));
    }
    if !config.jacobian_epsilon.is_finite() || config.jacobian_epsilon <= 0.0 {
        return Err(LMError::InvalidConfig(
            "jacobian_epsilon must be finite and positive".into(),
        ));
    }
    if let Some(ref weights) = config.weights
        && weights.iter().any(|&wi| !wi.is_finite() || wi < 0.0)
    {
        return Err(LMError::InvalidConfig(
            "weights must contain only finite non-negative values".into(),
        ));
    }

    // --- Initialize ---
    let mut x = project(&config.x0, bounds);
    let mut r = residual_fn(&x);
    let n_residuals = r.len();
    let mut nfev: usize = 1;

    let w = match config.weights {
        Some(w) => {
            if w.len() != n_residuals {
                return Err(LMError::InvalidConfig(format!(
                    "weights length ({}) must match residual length ({n_residuals})",
                    w.len()
                )));
            }
            w
        }
        None => Array1::ones(n_residuals),
    };
    let mut f_val = weighted_sos(&r, &w);
    let mut lambda = config.lambda_init;
    let eps = config.jacobian_epsilon;
    let analytic_jacobian = config.jacobian;
    let maxeval = config.maxeval;
    let mut x_work = x.clone();

    let mut success = false;
    let mut message = format!("max iterations ({}) reached", config.maxiter);
    let mut callback = config.callback;
    let mut nit: usize = 0;
    let mut cached_normal: Option<(Array2<f64>, Array1<f64>, Array1<f64>)> = None;

    for iter in 0..config.maxiter {
        nit = iter + 1;
        // --- Callback ---
        if let Some(ref mut cb) = callback {
            let intermediate = LMIntermediate {
                x: x.clone(),
                fun: f_val,
                lambda,
                iter,
            };
            if cb(&intermediate) == LMCallbackAction::Stop {
                message = "stopped by callback".to_string();
                break;
            }
        }

        // --- Check for already-converged ---
        if f_val.is_finite() && f_val <= config.atol {
            success = true;
            message = format!(
                "converged: objective {:.2e} <= atol {:.2e}",
                f_val, config.atol
            );
            break;
        }
        if !f_val.is_finite() || r.iter().any(|v| !v.is_finite()) {
            message = "non-finite residual encountered".to_string();
            break;
        }

        // --- Jacobian & normal equations: reuse across rejected damping steps ---
        if cached_normal.is_none() {
            let jac = match analytic_jacobian {
                Some(ref jac_fn) => {
                    let jac = jac_fn(&x);
                    if jac.nrows() != n_residuals || jac.ncols() != n_params {
                        return Err(LMError::JacobianDimensionMismatch {
                            expected_rows: n_residuals,
                            expected_cols: n_params,
                            got_rows: jac.nrows(),
                            got_cols: jac.ncols(),
                        });
                    }
                    jac
                }
                None => {
                    match compute_jacobian(
                        residual_fn,
                        &x,
                        &mut x_work,
                        &r,
                        bounds,
                        n_residuals,
                        eps,
                        maxeval,
                        &mut nfev,
                    )? {
                        Some(jac) => jac,
                        None => {
                            message =
                                format!("max evaluations ({}) reached", maxeval.unwrap_or(nfev));
                            break;
                        }
                    }
                }
            };

            if jac.iter().any(|v| !v.is_finite()) {
                message = "non-finite Jacobian encountered".to_string();
                break;
            }

            let jtwj = jtw_j(&jac, &w);
            let jtwr = jtw_r(&jac, &w, &r);
            if jtwj.iter().any(|v| !v.is_finite()) || jtwr.iter().any(|v| !v.is_finite()) {
                message = "non-finite normal equations encountered".to_string();
                break;
            }
            let diag: Array1<f64> = (0..n_params).map(|j| jtwj[[j, j]].max(1e-20)).collect();
            cached_normal = Some((jtwj, jtwr, diag));
        }
        let Some((jtwj, jtwr, diag)) = cached_normal.as_ref() else {
            break;
        };

        // H = J^T W J + λ·diag(D)
        let mut h = jtwj.clone();
        let mut max_free_diag = 0.0_f64;
        for ((j, &(lo, hi)), &dj) in bounds.iter().enumerate().zip(diag.iter()) {
            if let Some(cell) = h.get_mut((j, j)) {
                *cell += lambda * dj;
                if hi > lo {
                    max_free_diag = max_free_diag.max(cell.abs());
                }
            }
        }

        // RHS = −J^T W r  (descent direction)
        let mut neg_jtwr = jtwr.mapv(|v| -v);

        // Pin zero-width fixed dimensions so their zero Jacobian columns never
        // make the normal-equation matrix singular.
        let fixed_diag = max_free_diag.max(1.0);
        for (j, &(lo, hi)) in bounds.iter().enumerate() {
            if hi <= lo {
                h.row_mut(j).fill(0.0);
                h.column_mut(j).fill(0.0);
                if let Some(cell) = h.get_mut((j, j)) {
                    *cell = fixed_diag;
                }
                if let Some(rhs) = neg_jtwr.get_mut(j) {
                    *rhs = 0.0;
                }
            }
        }

        // Solve H · δ = −J^T W r
        let delta = match solve_linear_system(&h, &neg_jtwr) {
            Some(d) => d,
            None => {
                // Increase damping and retry
                lambda = (lambda * 4.0).min(1e15);
                continue;
            }
        };

        // --- Trial step with bounds projection ---
        let x_trial = project(&(&x + &delta), bounds);
        let actual_step = &x_trial - &x;
        let step_norm_sq: f64 = actual_step.iter().map(|v| v * v).sum();
        if step_norm_sq <= 1e-30 {
            success = true;
            message = "converged: projected step is zero on active bounds".to_string();
            break;
        }
        if let Some(limit) = maxeval
            && nfev >= limit
        {
            message = format!("max evaluations ({limit}) reached");
            break;
        }
        let r_trial = residual_fn(&x_trial);
        nfev += 1;

        if r_trial.len() != n_residuals {
            return Err(LMError::ResidualDimensionChanged {
                expected: n_residuals,
                got: r_trial.len(),
            });
        }

        let f_trial = weighted_sos(&r_trial, &w);
        if !f_trial.is_finite() || r_trial.iter().any(|v| !v.is_finite()) {
            lambda = (lambda * 2.0).min(1e15);
            continue;
        }

        // --- Gain ratio using the projected step `s = x_trial - x` ---
        // Quadratic model reduction for f(x) = r^T W r:
        //   pred = -2 s^T (J^T W r) - s^T (J^T W J) s
        let pred: f64 = jtwj
            .rows()
            .into_iter()
            .zip(actual_step.iter())
            .zip(jtwr.iter())
            .map(|((row, &sj), &gj)| {
                let jtwj_s_j: f64 = row
                    .iter()
                    .zip(actual_step.iter())
                    .map(|(&hjk, &sk)| hjk * sk)
                    .sum();
                -2.0 * sj * gj - sj * jtwj_s_j
            })
            .sum();

        let actual = f_val - f_trial;
        let rho = if pred.abs() > 1e-30 {
            actual / pred
        } else {
            0.0
        };

        if rho > 0.0 && f_trial < f_val {
            // Accept step
            let f_old = f_val;
            x = x_trial;
            r = r_trial;
            f_val = f_trial;
            cached_normal = None;
            lambda = (lambda / 2.0).max(1e-15);

            // Convergence check
            if (f_old - f_val).abs() < config.tol * f_old + config.atol {
                success = true;
                message = format!(
                    "converged: |df|={:.2e} < tol*f+atol={:.2e}",
                    (f_old - f_val).abs(),
                    config.tol * f_old + config.atol
                );
                break;
            }
        } else {
            // Reject step — increase damping
            lambda = (lambda * 2.0).min(1e15);
        }

        if config.disp && iter % 10 == 0 {
            eprintln!(
                "LM iter {}: f={:.6e}, lambda={:.2e}, rho={:.3}",
                iter, f_val, lambda, rho
            );
        }
    }

    Ok(LMReport {
        x,
        fun: f_val,
        residuals: r,
        success,
        message,
        nit,
        nfev,
    })
}

/// Compute Jacobian via bound-clamped finite differences while reusing a single
/// perturbation buffer `x_work` and respecting `maxeval`.
///
/// Returns `Ok(None)` if `maxeval` would be exceeded while constructing the Jacobian.
#[allow(clippy::too_many_arguments)]
fn compute_jacobian<F>(
    residual_fn: &F,
    x: &Array1<f64>,
    x_work: &mut Array1<f64>,
    r0: &Array1<f64>,
    bounds: &[(f64, f64)],
    n_residuals: usize,
    eps: f64,
    maxeval: Option<usize>,
    nfev: &mut usize,
) -> LMResult<Option<Array2<f64>>>
where
    F: Fn(&Array1<f64>) -> Array1<f64>,
{
    let n_params = x.len();
    let mut jac = Array2::zeros((n_residuals, n_params));
    x_work.assign(x);

    for (j, (&(lo, hi), &orig)) in bounds.iter().zip(x.iter()).enumerate() {
        if hi <= lo {
            // Fixed zero-width coordinate: derivative column stays zero with 0 evals.
            continue;
        }
        let h = jacobian_step(eps, orig);
        let x_plus = (orig + h).min(hi);
        let x_minus = (orig - h).max(lo);
        let has_plus = x_plus > orig;
        let has_minus = x_minus < orig;

        if !has_plus && !has_minus {
            continue;
        }

        if has_plus && has_minus {
            if let Some(limit) = maxeval
                && *nfev + 2 > limit
            {
                return Ok(None);
            }
            if let Some(slot) = x_work.get_mut(j) {
                *slot = x_plus;
            }
            let r_plus = residual_fn(x_work);
            *nfev += 1;
            if r_plus.len() != n_residuals {
                if let Some(slot) = x_work.get_mut(j) {
                    *slot = orig;
                }
                return Err(LMError::ResidualDimensionChanged {
                    expected: n_residuals,
                    got: r_plus.len(),
                });
            }

            if let Some(slot) = x_work.get_mut(j) {
                *slot = x_minus;
            }
            let r_minus = residual_fn(x_work);
            *nfev += 1;
            if let Some(slot) = x_work.get_mut(j) {
                *slot = orig;
            }
            if r_minus.len() != n_residuals {
                return Err(LMError::ResidualDimensionChanged {
                    expected: n_residuals,
                    got: r_minus.len(),
                });
            }

            let denom = x_plus - x_minus;
            if denom > 0.0 && denom.is_finite() {
                let inv_denom = 1.0 / denom;
                for (dst, (&rp, &rm)) in jac
                    .column_mut(j)
                    .iter_mut()
                    .zip(r_plus.iter().zip(r_minus.iter()))
                {
                    *dst = (rp - rm) * inv_denom;
                }
            }
        } else if has_plus {
            if let Some(limit) = maxeval
                && *nfev + 1 > limit
            {
                return Ok(None);
            }
            if let Some(slot) = x_work.get_mut(j) {
                *slot = x_plus;
            }
            let r_plus = residual_fn(x_work);
            *nfev += 1;
            if let Some(slot) = x_work.get_mut(j) {
                *slot = orig;
            }
            if r_plus.len() != n_residuals {
                return Err(LMError::ResidualDimensionChanged {
                    expected: n_residuals,
                    got: r_plus.len(),
                });
            }

            let denom = x_plus - orig;
            if denom > 0.0 && denom.is_finite() {
                let inv_denom = 1.0 / denom;
                for (dst, (&rp, &r_base)) in jac
                    .column_mut(j)
                    .iter_mut()
                    .zip(r_plus.iter().zip(r0.iter()))
                {
                    *dst = (rp - r_base) * inv_denom;
                }
            }
        } else {
            if let Some(limit) = maxeval
                && *nfev + 1 > limit
            {
                return Ok(None);
            }
            if let Some(slot) = x_work.get_mut(j) {
                *slot = x_minus;
            }
            let r_minus = residual_fn(x_work);
            *nfev += 1;
            if let Some(slot) = x_work.get_mut(j) {
                *slot = orig;
            }
            if r_minus.len() != n_residuals {
                return Err(LMError::ResidualDimensionChanged {
                    expected: n_residuals,
                    got: r_minus.len(),
                });
            }

            let denom = orig - x_minus;
            if denom > 0.0 && denom.is_finite() {
                let inv_denom = 1.0 / denom;
                for (dst, (&r_base, &rm)) in jac
                    .column_mut(j)
                    .iter_mut()
                    .zip(r0.iter().zip(r_minus.iter()))
                {
                    *dst = (r_base - rm) * inv_denom;
                }
            }
        }
    }

    Ok(Some(jac))
}
