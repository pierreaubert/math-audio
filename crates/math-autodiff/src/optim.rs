//! Optimizers and flat parameter-vector bridges for differentiable DSP.

use std::collections::VecDeque;

use ndarray::ArrayD;

use crate::error::AutodiffError;
use crate::module::{Scalar, fconst};

/// Stochastic gradient descent optimizer with a constant learning rate.
#[derive(Debug, Clone)]
pub struct Sgd<T = f64> {
    /// Learning rate.
    pub lr: T,
}

impl<T> Sgd<T> {
    /// Create a new SGD optimizer with the given learning rate.
    #[must_use]
    pub const fn new(lr: T) -> Self {
        Self { lr }
    }
}

impl<T: Scalar> Sgd<T> {
    /// Apply a single SGD update: `param -= lr * grad`.
    ///
    /// # Errors
    ///
    /// Returns an error if the parameter and gradient counts or shapes differ.
    pub fn step(
        &self,
        params: &mut [&mut ArrayD<T>],
        grads: &[&ArrayD<T>],
    ) -> Result<(), AutodiffError> {
        if !self.lr.is_finite() || self.lr < T::zero() {
            return Err(AutodiffError::Message(format!(
                "SGD: learning rate must be finite and non-negative, got {}",
                self.lr
            )));
        }
        validate_param_grad_shapes("SGD", params, grads)?;
        for (p, g) in params.iter_mut().zip(grads) {
            ndarray::Zip::from(&mut **p)
                .and(&**g)
                .for_each(|parameter, &gradient| *parameter -= self.lr * gradient);
        }
        Ok(())
    }
}

/// `AdamW` optimizer with decoupled weight decay, bias correction, and optional
/// global L2 gradient-norm clipping.
#[derive(Debug, Clone)]
pub struct AdamW<T = f64> {
    /// Learning rate.
    pub lr: T,
    /// First-moment decay rate (typically `0.9`).
    pub beta1: T,
    /// Second-moment decay rate (typically `0.999`).
    pub beta2: T,
    /// Numerical stability epsilon (typically `1e-8`).
    pub eps: T,
    /// Decoupled weight decay coefficient (typically `0.0` or `1e-4`).
    pub weight_decay: T,
    /// Optional maximum global L2 gradient norm before the step.
    pub max_grad_norm: Option<T>,
    step_count: u64,
    m: Vec<ArrayD<T>>,
    v: Vec<ArrayD<T>>,
}

impl<T: Scalar> AdamW<T> {
    /// Create an `AdamW` optimizer with standard defaults
    /// (`beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8`, `weight_decay = 0`).
    #[must_use]
    pub fn new(lr: T) -> Self {
        Self {
            lr,
            beta1: fconst::<T>(0.9),
            beta2: fconst::<T>(0.999),
            eps: fconst::<T>(1e-8),
            weight_decay: T::zero(),
            max_grad_norm: None,
            step_count: 0,
            m: Vec::new(),
            v: Vec::new(),
        }
    }

    /// Set decoupled weight decay.
    #[must_use]
    pub const fn with_weight_decay(mut self, weight_decay: T) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// Set global L2 gradient-norm clipping threshold.
    #[must_use]
    pub const fn with_max_grad_norm(mut self, max_grad_norm: T) -> Self {
        self.max_grad_norm = Some(max_grad_norm);
        self
    }

    /// Reset optimizer moment buffers and step counter.
    pub fn reset(&mut self) {
        self.step_count = 0;
        self.m.clear();
        self.v.clear();
    }

    fn validate_hyperparams(&self) -> Result<(), AutodiffError> {
        if !self.lr.is_finite() || self.lr < T::zero() {
            return Err(AutodiffError::Message(format!(
                "AdamW: lr must be finite and non-negative, got {}",
                self.lr
            )));
        }
        if !self.beta1.is_finite() || self.beta1 < T::zero() || self.beta1 > T::one() {
            return Err(AutodiffError::Message(format!(
                "AdamW: beta1 must be finite and in [0, 1], got {}",
                self.beta1
            )));
        }
        if !self.beta2.is_finite() || self.beta2 < T::zero() || self.beta2 > T::one() {
            return Err(AutodiffError::Message(format!(
                "AdamW: beta2 must be finite and in [0, 1], got {}",
                self.beta2
            )));
        }
        if !self.eps.is_finite() || self.eps < T::zero() {
            return Err(AutodiffError::Message(format!(
                "AdamW: eps must be finite and non-negative, got {}",
                self.eps
            )));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < T::zero() {
            return Err(AutodiffError::Message(format!(
                "AdamW: weight_decay must be finite and non-negative, got {}",
                self.weight_decay
            )));
        }
        if let Some(max_norm) = self.max_grad_norm
            && (!max_norm.is_finite() || max_norm < T::zero())
        {
            return Err(AutodiffError::Message(format!(
                "AdamW: max_grad_norm must be finite and non-negative, got {max_norm}"
            )));
        }
        Ok(())
    }

    /// Apply one `AdamW` update step.
    ///
    /// # Errors
    ///
    /// Returns an error if parameter and gradient counts or shapes differ, or
    /// if any hyperparameter is invalid (`NaN`/infinite, negative `lr`/`eps`/
    /// `weight_decay`/`max_grad_norm`, or `beta1`/`beta2` outside `[0, 1]`).
    pub fn step(
        &mut self,
        params: &mut [&mut ArrayD<T>],
        grads: &[&ArrayD<T>],
    ) -> Result<(), AutodiffError> {
        self.validate_hyperparams()?;
        validate_param_grad_shapes("AdamW", params, grads)?;

        if self.m.len() != params.len()
            || self
                .m
                .iter()
                .zip(params.iter())
                .any(|(buf, p)| buf.shape() != p.shape())
        {
            self.m = params.iter().map(|p| ArrayD::zeros(p.raw_dim())).collect();
            self.v = params.iter().map(|p| ArrayD::zeros(p.raw_dim())).collect();
        }

        let grad_scale = if let Some(max_norm) = self.max_grad_norm {
            let clamped_max = max_norm.max(T::zero());
            let max_abs = grads
                .iter()
                .flat_map(|g| g.iter())
                .map(|&v| v.abs())
                .fold(T::zero(), T::max);
            if max_abs > T::zero() {
                let mut scaled_sq = T::zero();
                for g in grads {
                    for &val in *g {
                        let s = val / max_abs;
                        scaled_sq += s * s;
                    }
                }
                let sqrt_scaled = scaled_sq.sqrt();
                if max_abs > clamped_max || max_abs * sqrt_scaled > clamped_max {
                    (clamped_max / max_abs) / sqrt_scaled
                } else {
                    T::one()
                }
            } else {
                T::one()
            }
        } else {
            T::one()
        };

        self.step_count = self.step_count.saturating_add(1);
        let t_pow = i32::try_from(self.step_count).unwrap_or(i32::MAX);
        let bias_corr1 = T::one() - self.beta1.powi(t_pow);
        let bias_corr2 = T::one() - self.beta2.powi(t_pow);
        let one_minus_b1 = T::one() - self.beta1;
        let one_minus_b2 = T::one() - self.beta2;
        let decay_factor = T::one() - self.lr * self.weight_decay;

        for ((p, g), (m_buf, v_buf)) in params
            .iter_mut()
            .zip(grads.iter())
            .zip(self.m.iter_mut().zip(self.v.iter_mut()))
        {
            ndarray::Zip::from(&mut **p)
                .and(&**g)
                .and(&mut *m_buf)
                .and(&mut *v_buf)
                .for_each(|param, &grad_raw, m_val, v_val| {
                    let g_val = grad_raw * grad_scale;
                    *m_val = self.beta1 * *m_val + one_minus_b1 * g_val;
                    *v_val = self.beta2 * *v_val + one_minus_b2 * g_val * g_val;
                    let m_hat = if bias_corr1 > T::zero() {
                        *m_val / bias_corr1
                    } else {
                        *m_val
                    };
                    let v_hat = if bias_corr2 > T::zero() {
                        *v_val / bias_corr2
                    } else {
                        *v_val
                    };
                    let denom = v_hat.sqrt() + self.eps;
                    let step_dir = if denom > T::zero() {
                        m_hat / denom
                    } else {
                        T::zero()
                    };
                    *param = *param * decay_factor - self.lr * step_dir;
                });
        }
        Ok(())
    }
}

/// Limited-memory BFGS (L-BFGS) quasi-Newton optimizer with two-loop recursion
/// and Armijo backtracking line search.
#[derive(Debug, Clone)]
pub struct Lbfgs {
    /// Number of `(s_k, y_k)` curvature pairs retained in history.
    pub history_size: usize,
    /// Convergence tolerance on the L2 gradient norm.
    pub grad_tol: f64,
    /// Maximum iterations per `minimize` call.
    pub max_iters: usize,
    /// Armijo sufficient-decrease constant `c1` (typically `1e-4`).
    pub armijo_c1: f64,
}

impl Default for Lbfgs {
    fn default() -> Self {
        Self {
            history_size: 10,
            grad_tol: 1e-8,
            max_iters: 100,
            armijo_c1: 1e-4,
        }
    }
}

/// Result returned by [`Lbfgs::minimize`].
#[derive(Debug, Clone)]
pub struct LbfgsResult {
    /// Final parameter vector.
    pub params: Vec<f64>,
    /// Final objective value.
    pub loss: f64,
    /// Final gradient L2 norm.
    pub grad_norm: f64,
    /// Number of iterations performed.
    pub iterations: usize,
    /// Whether `grad_norm <= grad_tol` was reached.
    pub converged: bool,
}

impl Lbfgs {
    fn two_loop_direction(
        grad: &[f64],
        s_hist: &VecDeque<Vec<f64>>,
        y_hist: &VecDeque<Vec<f64>>,
        rho_hist: &VecDeque<f64>,
    ) -> Vec<f64> {
        let dim = grad.len();
        let hist_len = s_hist.len();
        let mut work = grad.to_vec();
        let mut alphas = vec![0.0_f64; hist_len];
        for i in (0..hist_len).rev() {
            let alpha = rho_hist[i] * dot(&s_hist[i], &work);
            alphas[i] = alpha;
            for j in 0..dim {
                work[j] -= alpha * y_hist[i][j];
            }
        }
        let gamma = if let (Some(s_last), Some(y_last)) = (s_hist.back(), y_hist.back()) {
            let yy = dot(y_last, y_last);
            let sy = dot(s_last, y_last);
            if yy > 0.0 && sy > 0.0 {
                let g = sy / yy;
                if g.is_finite() && g > 0.0 { g } else { 1.0 }
            } else {
                1.0
            }
        } else {
            1.0
        };
        let mut dir: Vec<f64> = work.iter().map(|&wi| gamma * wi).collect();
        for i in 0..hist_len {
            let beta = rho_hist[i] * dot(&y_hist[i], &dir);
            let coeff = alphas[i] - beta;
            for j in 0..dim {
                dir[j] += coeff * s_hist[i][j];
            }
        }
        for val in &mut dir {
            *val = -*val;
        }
        dir
    }

    fn push_curvature_pair(
        history_size: usize,
        s_hist: &mut VecDeque<Vec<f64>>,
        y_hist: &mut VecDeque<Vec<f64>>,
        rho_hist: &mut VecDeque<f64>,
        delta_x: Vec<f64>,
        delta_g: Vec<f64>,
    ) {
        if history_size == 0 {
            return;
        }
        let curvature = dot(&delta_x, &delta_g);
        let step_norm = l2_norm(&delta_x);
        let grad_diff_norm = l2_norm(&delta_g);
        if curvature > 1e-12 * step_norm * grad_diff_norm {
            let rho = 1.0 / curvature;
            if rho.is_finite() {
                if s_hist.len() == history_size {
                    s_hist.pop_front();
                    y_hist.pop_front();
                    rho_hist.pop_front();
                }
                s_hist.push_back(delta_x);
                y_hist.push_back(delta_g);
                rho_hist.push_back(rho);
            }
        }
    }

    fn valid_hyperparams(&self) -> bool {
        self.grad_tol.is_finite()
            && self.grad_tol >= 0.0
            && self.armijo_c1.is_finite()
            && self.armijo_c1 >= 0.0
            && self.armijo_c1 < 1.0
    }

    /// Minimize a differentiable scalar objective `eval(x) -> (loss, grad)`
    /// starting from `x0`.
    pub fn minimize<F>(&self, x0: &[f64], mut eval: F) -> LbfgsResult
    where
        F: FnMut(&[f64]) -> (f64, Vec<f64>),
    {
        let dim = x0.len();
        let mut params = x0.to_vec();
        let (mut loss, mut grad) = eval(&params);
        let mut s_hist: VecDeque<Vec<f64>> = VecDeque::with_capacity(self.history_size);
        let mut y_hist: VecDeque<Vec<f64>> = VecDeque::with_capacity(self.history_size);
        let mut rho_hist: VecDeque<f64> = VecDeque::with_capacity(self.history_size);

        let mut iter = 0;
        let mut grad_norm = l2_norm(&grad);
        if !self.valid_hyperparams() || !loss.is_finite() || !grad_norm.is_finite() {
            return LbfgsResult {
                params,
                loss,
                grad_norm,
                iterations: 0,
                converged: false,
            };
        }
        if grad_norm <= self.grad_tol {
            return LbfgsResult {
                params,
                loss,
                grad_norm,
                iterations: 0,
                converged: true,
            };
        }

        while iter < self.max_iters {
            iter += 1;
            let mut dir = Self::two_loop_direction(&grad, &s_hist, &y_hist, &rho_hist);
            let mut dir_deriv = dot(&dir, &grad);
            if dir_deriv >= 0.0 {
                for j in 0..dim {
                    dir[j] = -grad[j];
                }
                dir_deriv = -dot(&grad, &grad);
                s_hist.clear();
                y_hist.clear();
                rho_hist.clear();
            }

            // Armijo backtracking line search.
            // Scale initial steepest-descent step by 1/||g|| (Nocedal & Wright Alg. 7.5).
            let mut step = if s_hist.is_empty() {
                1.0 / grad_norm.max(1.0)
            } else {
                1.0_f64
            };
            let mut trial_params = vec![0.0_f64; dim];
            let mut next_loss = loss;
            let mut next_grad = grad.clone();
            let mut accepted = false;
            for _ in 0..50 {
                for j in 0..dim {
                    trial_params[j] = params[j] + step * dir[j];
                }
                let (cand_loss, cand_grad) = eval(&trial_params);
                if cand_loss.is_finite() && cand_loss <= loss + self.armijo_c1 * step * dir_deriv {
                    next_loss = cand_loss;
                    next_grad = cand_grad;
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            if !accepted {
                break;
            }

            let delta_x: Vec<f64> = (0..dim).map(|j| trial_params[j] - params[j]).collect();
            let delta_g: Vec<f64> = (0..dim).map(|j| next_grad[j] - grad[j]).collect();
            Self::push_curvature_pair(
                self.history_size,
                &mut s_hist,
                &mut y_hist,
                &mut rho_hist,
                delta_x,
                delta_g,
            );

            params = trial_params;
            loss = next_loss;
            grad = next_grad;
            grad_norm = l2_norm(&grad);
            if grad_norm <= self.grad_tol {
                return LbfgsResult {
                    params,
                    loss,
                    grad_norm,
                    iterations: iter,
                    converged: true,
                };
            }
        }

        LbfgsResult {
            params,
            loss,
            grad_norm,
            iterations: iter,
            converged: grad_norm <= self.grad_tol,
        }
    }
}

/// Flatten a slice of parameter tensors into a single contiguous `Vec<T>`
/// suitable for second-order optimizers ([`Lbfgs`] or `math-optimisation`).
#[must_use]
pub fn flatten_params<T: Scalar>(params: &[&ArrayD<T>]) -> Vec<T> {
    let total: usize = params.iter().map(|p| p.len()).sum();
    let mut flat = Vec::with_capacity(total);
    for p in params {
        flat.extend(p.iter().copied());
    }
    flat
}

/// Write a flat parameter vector back into a slice of mutable parameter tensors.
///
/// # Errors
///
/// Returns an error if `flat.len()` does not match the total number of
/// elements across `params`.
pub fn unflatten_params<T: Scalar>(
    flat: &[T],
    params: &mut [&mut ArrayD<T>],
) -> Result<(), AutodiffError> {
    let total: usize = params.iter().map(|p| p.len()).sum();
    if flat.len() != total {
        return Err(AutodiffError::Message(format!(
            "unflatten_params: flat length {} does not match total parameter count {}",
            flat.len(),
            total
        )));
    }
    let mut offset = 0;
    for p in params.iter_mut() {
        for elem in p.iter_mut() {
            *elem = flat[offset];
            offset += 1;
        }
    }
    Ok(())
}

/// Flatten a slice of gradient tensors into a single contiguous `Vec<T>`.
#[must_use]
pub fn flatten_gradients<T: Scalar>(grads: &[&ArrayD<T>]) -> Vec<T> {
    flatten_params(grads)
}

fn validate_param_grad_shapes<T: Scalar>(
    name: &str,
    params: &[&mut ArrayD<T>],
    grads: &[&ArrayD<T>],
) -> Result<(), AutodiffError> {
    if params.len() != grads.len() {
        return Err(AutodiffError::Message(format!(
            "{name}: received {} parameters but {} gradients",
            params.len(),
            grads.len()
        )));
    }
    for (index, (param, grad)) in params.iter().zip(grads).enumerate() {
        if param.shape() != grad.shape() {
            return Err(AutodiffError::Message(format!(
                "{name}: parameter {index} shape {:?} does not match gradient shape {:?}",
                param.shape(),
                grad.shape()
            )));
        }
    }
    Ok(())
}

/// Analytical-Jacobian Levenberg–Marquardt (Gauss–Newton) solver for
/// nonlinear least-squares audio fitting `min 0.5 * ||r(x)||_2^2`.
///
/// Caches `(J^T J, J^T r)` across rejected damping steps and converges
/// parametric EQ / Kautz / FDN fits in 10–30 iterations.
#[derive(Debug, Clone)]
pub struct GaussNewtonLm {
    /// Maximum outer iterations.
    pub max_iters: usize,
    /// Convergence tolerance on `||J^T r||_2`.
    pub grad_tol: f64,
    /// Initial damping parameter `lambda`.
    pub init_lambda: f64,
}

impl Default for GaussNewtonLm {
    fn default() -> Self {
        Self {
            max_iters: 50,
            grad_tol: 1e-8,
            init_lambda: 1e-3,
        }
    }
}

impl GaussNewtonLm {
    fn assemble_normal_equations(res: &[f64], jac: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
        let m = res.len();
        assert_eq!(jac.len(), m * n, "GaussNewtonLm: jacobian size mismatch");
        let mut jtj = vec![0.0_f64; n * n];
        let mut grad = vec![0.0_f64; n];
        for row in 0..m {
            let r_i = res[row];
            let j_row = &jac[row * n..(row + 1) * n];
            for c1 in 0..n {
                let j1 = j_row[c1];
                grad[c1] += j1 * r_i;
                for c2 in c1..n {
                    jtj[c1 * n + c2] += j1 * j_row[c2];
                }
            }
        }
        for c1 in 0..n {
            for c2 in (c1 + 1)..n {
                jtj[c2 * n + c1] = jtj[c1 * n + c2];
            }
        }
        (jtj, grad)
    }

    fn compute_jt_r(res: &[f64], jac: &[f64], n: usize) -> Vec<f64> {
        let m = res.len();
        assert_eq!(jac.len(), m * n, "GaussNewtonLm: jacobian size mismatch");
        let mut grad = vec![0.0_f64; n];
        for row in 0..m {
            let r_i = res[row];
            let j_row = &jac[row * n..(row + 1) * n];
            for c in 0..n {
                grad[c] += j_row[c] * r_i;
            }
        }
        grad
    }

    /// Minimize `0.5 * ||r(x)||_2^2` given `eval(x) -> (r, jac)` where `r` has
    /// length `m` and `jac` is row-major `m * n` (`jac[i * n + j] = dr_i / dx_j`).
    ///
    /// # Panics
    ///
    /// Panics if `jac.len() != r.len() * x0.len()`.
    pub fn minimize<F>(&self, x0: &[f64], mut eval: F) -> LbfgsResult
    where
        F: FnMut(&[f64]) -> (Vec<f64>, Vec<f64>),
    {
        let n = x0.len();
        let mut params = x0.to_vec();
        let (mut res, mut jac) = eval(&params);
        let mut loss = 0.5 * dot(&res, &res);
        if !self.grad_tol.is_finite()
            || self.grad_tol < 0.0
            || !self.init_lambda.is_finite()
            || self.init_lambda < 0.0
        {
            let grad = Self::compute_jt_r(&res, &jac, n);
            return LbfgsResult {
                params,
                loss,
                grad_norm: l2_norm(&grad),
                iterations: 0,
                converged: false,
            };
        }
        let mut lambda = self.init_lambda.max(1e-12);
        let mut iter = 0;

        while iter < self.max_iters {
            let (jtj, grad) = Self::assemble_normal_equations(&res, &jac, n);

            let grad_norm = l2_norm(&grad);
            if !loss.is_finite() || !grad_norm.is_finite() {
                return LbfgsResult {
                    params,
                    loss,
                    grad_norm,
                    iterations: iter,
                    converged: false,
                };
            }
            if grad_norm <= self.grad_tol {
                return LbfgsResult {
                    params,
                    loss,
                    grad_norm,
                    iterations: iter,
                    converged: true,
                };
            }

            let max_diag = (0..n).map(|i| jtj[i * n + i]).fold(0.0_f64, f64::max);
            let zero_diag_fallback = (max_diag * 1e-6).max(1e-30);
            iter += 1;
            let mut accepted = false;
            for _ in 0..16 {
                let mut mat = jtj.clone();
                let mut rhs: Vec<f64> = grad.iter().map(|&g| -g).collect();
                for i in 0..n {
                    let d = jtj[i * n + i];
                    let diag = if d > 0.0 { d } else { zero_diag_fallback };
                    mat[i * n + i] += lambda * diag;
                }
                if let Some(delta) = solve_linear_dense(&mut mat, &mut rhs, n) {
                    let trial: Vec<f64> = params
                        .iter()
                        .zip(delta.iter())
                        .map(|(p, d)| p + d)
                        .collect();
                    let (cand_res, cand_jac) = eval(&trial);
                    let cand_loss = 0.5 * dot(&cand_res, &cand_res);
                    if cand_loss.is_finite() && cand_loss < loss {
                        params = trial;
                        res = cand_res;
                        jac = cand_jac;
                        loss = cand_loss;
                        lambda = (lambda * 0.3).max(1e-12);
                        accepted = true;
                        break;
                    }
                }
                lambda = (lambda * 5.0).min(1e12);
            }
            if !accepted {
                return LbfgsResult {
                    params,
                    loss,
                    grad_norm,
                    iterations: iter,
                    converged: false,
                };
            }
        }

        let grad = Self::compute_jt_r(&res, &jac, n);
        let grad_norm = l2_norm(&grad);
        LbfgsResult {
            params,
            loss,
            grad_norm,
            iterations: iter,
            converged: grad_norm <= self.grad_tol,
        }
    }
}

fn solve_linear_dense(mat: &mut [f64], rhs: &mut [f64], n: usize) -> Option<Vec<f64>> {
    for col in 0..n {
        let mut pivot_row = col;
        let mut max_abs = mat[col * n + col].abs();
        for row in (col + 1)..n {
            let v = mat[row * n + col].abs();
            if v > max_abs {
                max_abs = v;
                pivot_row = row;
            }
        }
        if !max_abs.is_finite() || max_abs <= 1e-300 {
            return None;
        }
        if pivot_row != col {
            for k in col..n {
                mat.swap(col * n + k, pivot_row * n + k);
            }
            rhs.swap(col, pivot_row);
        }
        let pivot = mat[col * n + col];
        for row in (col + 1)..n {
            let factor = mat[row * n + col] / pivot;
            for k in col..n {
                mat[row * n + k] -= factor * mat[col * n + k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = rhs[i];
        for j in (i + 1)..n {
            sum -= mat[i * n + j] * x[j];
        }
        x[i] = sum / mat[i * n + i];
    }
    Some(x)
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[inline]
fn l2_norm(v: &[f64]) -> f64 {
    let max_abs = v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    if max_abs == 0.0 {
        return 0.0;
    }
    if !max_abs.is_finite() {
        return max_abs;
    }
    let scaled_sq: f64 = v
        .iter()
        .map(|&x| {
            let s = x / max_abs;
            s * s
        })
        .sum();
    max_abs * scaled_sq.sqrt()
}

#[cfg(test)]
mod tests {
    use ndarray::{ArrayD, IxDyn};

    use super::{AdamW, GaussNewtonLm, Lbfgs, flatten_params, unflatten_params};

    #[test]
    fn adamw_minimizes_ill_conditioned_quadratic() {
        let mut p = ArrayD::from_shape_vec(IxDyn(&[2]), vec![4.0_f64, -3.0]).expect("shape");
        let mut opt = AdamW::new(0.1_f64).with_max_grad_norm(10.0);

        for _ in 0..400 {
            // f(x, y) = 100*(x - 1)^2 + (y + 2)^2
            let g = ArrayD::from_shape_vec(
                IxDyn(&[2]),
                vec![200.0 * (p[[0]] - 1.0), 2.0 * (p[[1]] + 2.0)],
            )
            .expect("shape");
            opt.step(&mut [&mut p], &[&g]).expect("step");
        }
        assert!((p[[0]] - 1.0).abs() < 1e-3, "p[0] = {}", p[[0]]);
        assert!((p[[1]] + 2.0).abs() < 1e-3, "p[1] = {}", p[[1]]);
    }

    #[test]
    fn lbfgs_minimizes_rosenbrock_quickly() {
        let opt = Lbfgs {
            history_size: 10,
            grad_tol: 1e-8,
            max_iters: 80,
            armijo_c1: 1e-4,
        };
        let res = opt.minimize(&[-1.2, 1.0], |x| {
            let a = 1.0 - x[0];
            let b = x[1] - x[0] * x[0];
            let loss = a * a + 100.0 * b * b;
            let gx = -2.0 * a - 400.0 * x[0] * b;
            let gy = 200.0 * b;
            (loss, vec![gx, gy])
        });
        assert!(res.converged, "did not converge: {res:?}");
        assert!(res.iterations <= 50, "too many iters: {}", res.iterations);
        assert!((res.params[0] - 1.0).abs() < 1e-6);
        assert!((res.params[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn flatten_and_unflatten_roundtrip() {
        let mut a = ArrayD::from_shape_vec(IxDyn(&[2]), vec![1.0_f64, 2.0]).expect("shape");
        let mut b = ArrayD::from_shape_vec(IxDyn(&[1, 2]), vec![3.0_f64, 4.0]).expect("shape");
        let mut flat = flatten_params(&[&a, &b]);
        assert_eq!(flat, vec![1.0, 2.0, 3.0, 4.0]);
        flat[2] = 9.0;
        unflatten_params(&flat, &mut [&mut a, &mut b]).expect("unflatten");
        assert_eq!(b[[0, 0]], 9.0);
    }

    #[test]
    fn gauss_newton_lm_solves_rosenbrock_in_few_steps() {
        let lm = GaussNewtonLm::default();
        // Rosenbrock as 2 residuals: r0 = 1 - x0, r1 = 10 * (x1 - x0^2).
        let res = lm.minimize(&[-1.2, 1.0], |x| {
            let r = vec![1.0 - x[0], 10.0 * (x[1] - x[0] * x[0])];
            let j = vec![-1.0, 0.0, -20.0 * x[0], 10.0];
            (r, j)
        });
        assert!(res.converged, "LM did not converge: {res:?}");
        assert!(res.iterations <= 25, "too many iters: {}", res.iterations);
        assert!((res.params[0] - 1.0).abs() < 1e-7);
        assert!((res.params[1] - 1.0).abs() < 1e-7);
    }
}
