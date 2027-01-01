//! Well-conditioned audio parameterizations with exact analytical Jacobians.
//!
//! - [`LogFrequency`]: maps unconstrained `raw` to `[f_min, f_max]` on a
//!   logarithmic (perceptual octave) scale, equalizing gradient norms across
//!   20 Hz – 20 kHz.
//! - [`SchurCohnBiquad`]: maps unconstrained `(theta_1, theta_2)` to lattice
//!   reflection coefficients `k_i = tanh(theta_i) in (-1, 1)` and guaranteed
//!   strictly stable biquad denominator `(a1, a2)` (`a1 = k1 * (1 + k2)`, `a2 = k2`).
//! - [`householder_matrix`] / [`householder_matrix_vjp`]: parameterizes full
//!   orthogonal reflections `H(v) = I - 2 * v v^T / ||v||^2` in `O(n)` (covering
//!   both `det = +1` and `det = -1` components of `O(n)`, unlike skew-symmetric
//!   matrix exponentials which are restricted to `SO(n)`).

use crate::error::AutodiffError;
use crate::module::{Scalar, fconst};

/// Log-frequency coordinate map: `fc = f_min * (f_max / f_min)^sigmoid(raw)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogFrequency<T: Scalar> {
    /// Minimum frequency in Hz (must be finite and `> 0`).
    pub f_min: T,
    /// Maximum frequency in Hz (must be finite and `> f_min`).
    pub f_max: T,
}

impl<T: Scalar> LogFrequency<T> {
    /// Fallible constructor for a log-frequency map on `[f_min, f_max]`.
    ///
    /// # Errors
    ///
    /// Returns an error if `f_min` or `f_max` is non-finite, `f_min <= 0`, or `f_max <= f_min`.
    pub fn try_new(f_min: T, f_max: T) -> Result<Self, AutodiffError> {
        if !f_min.is_finite() || !f_max.is_finite() {
            return Err(AutodiffError::Message(
                "LogFrequency: f_min and f_max must be finite".to_string(),
            ));
        }
        if f_min <= T::zero() {
            return Err(AutodiffError::Message(
                "LogFrequency: f_min must be positive".to_string(),
            ));
        }
        if f_max <= f_min {
            return Err(AutodiffError::Message(
                "LogFrequency: f_max must exceed f_min".to_string(),
            ));
        }
        Ok(Self { f_min, f_max })
    }

    /// Create a new log-frequency map for `[f_min, f_max]`.
    ///
    /// # Panics
    ///
    /// Panics if `f_min` or `f_max` is non-finite, `f_min <= 0`, or `f_max <= f_min`.
    #[must_use]
    pub fn new(f_min: T, f_max: T) -> Self {
        assert!(
            f_min.is_finite() && f_max.is_finite(),
            "LogFrequency: bounds must be finite"
        );
        assert!(f_min > T::zero(), "LogFrequency: f_min must be positive");
        assert!(f_max > f_min, "LogFrequency: f_max must exceed f_min");
        Self { f_min, f_max }
    }

    /// Map unconstrained `raw` to `(fc, d_fc / d_raw)`.
    ///
    /// Non-finite inputs clamp safely to the boundary (`f_min` for `NaN`/`-Inf`,
    /// `f_max` for `+Inf`) with zero derivative.
    #[must_use]
    pub fn forward_with_deriv(&self, raw: T) -> (T, T) {
        if raw.is_nan() {
            return (self.f_min, T::zero());
        }
        if !raw.is_finite() {
            return if raw > T::zero() {
                (self.f_max, T::zero())
            } else {
                (self.f_min, T::zero())
            };
        }
        let sig = if raw >= T::zero() {
            T::one() / (T::one() + (-raw).exp())
        } else {
            let e = raw.exp();
            e / (T::one() + e)
        };
        let log_ratio = (self.f_max / self.f_min).ln();
        let fc = self.f_min * (log_ratio * sig).exp();
        let dfc_draw = fc * log_ratio * sig * (T::one() - sig);
        (fc, dfc_draw)
    }

    /// Inverse map from `fc in (f_min, f_max)` to unconstrained `raw`.
    ///
    /// Non-positive or non-finite inputs clamp safely to the interior logit margin.
    #[must_use]
    pub fn inverse(&self, fc: T) -> T {
        let eps = fconst::<T>(1e-6);
        let sig = if fc.is_nan() || fc <= T::zero() {
            eps
        } else if !fc.is_finite() {
            T::one() - eps
        } else {
            let log_ratio = (self.f_max / self.f_min).ln();
            ((fc / self.f_min).ln() / log_ratio).clamp(eps, T::one() - eps)
        };
        (sig / (T::one() - sig)).ln()
    }
}

/// Unconditionally stable 2nd-order IIR denominator parameterization via
/// Schur–Cohn / lattice reflection coefficients `k1 = tanh(u1)`, `k2 = tanh(u2)`.
///
/// Maps `(u1, u2) in R^2` onto the open Schur–Cohn stability triangle:
/// `a1 = k1 * (1 + k2)`, `a2 = k2`, guaranteeing all poles lie strictly inside
/// the unit disk (`|z_p| < 1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchurCohnBiquad;

impl SchurCohnBiquad {
    /// Map unconstrained `(u1, u2)` to `([a1, a2], [[da1/du1, da1/du2], [da2/du1, da2/du2]])`.
    ///
    /// Non-finite inputs return the origin of the stability triangle (`[0, 0]`)
    /// with zero Jacobian so poles remain strictly inside the unit disk.
    #[must_use]
    pub fn forward_with_jacobian<T: Scalar>(u1: T, u2: T) -> ([T; 2], [[T; 2]; 2]) {
        if !u1.is_finite() || !u2.is_finite() {
            return ([T::zero(), T::zero()], [[T::zero(); 2]; 2]);
        }
        let k1 = u1.tanh();
        let k2 = u2.tanh();
        let dk1 = T::one() - k1 * k1;
        let dk2 = T::one() - k2 * k2;

        let a1 = k1 * (T::one() + k2);
        let a2 = k2;

        let jac = [[dk1 * (T::one() + k2), k1 * dk2], [T::zero(), dk2]];
        ([a1, a2], jac)
    }

    /// Pull back upstream gradient `[grad_a1, grad_a2]` to `[grad_u1, grad_u2]`.
    #[must_use]
    pub fn backward<T: Scalar>(u1: T, u2: T, grad_a: [T; 2]) -> [T; 2] {
        if !u1.is_finite() || !u2.is_finite() || !grad_a[0].is_finite() || !grad_a[1].is_finite() {
            return [T::zero(), T::zero()];
        }
        let (_, jac) = Self::forward_with_jacobian(u1, u2);
        [
            jac[0][0] * grad_a[0] + jac[1][0] * grad_a[1],
            jac[0][1] * grad_a[0] + jac[1][1] * grad_a[1],
        ]
    }
}

/// Construct the orthogonal Householder reflection matrix
/// `H(v) = I - 2 * v v^T / ||v||^2` as a flat row-major `n x n` vector.
///
/// If `||v|| <= 1e-12` (equivalently `||v||^2 <= 1e-24`) or `v` is non-finite,
/// returns the identity matrix.
#[must_use]
pub fn householder_matrix<T: Scalar>(v: &[T]) -> Vec<T> {
    let n = v.len();
    let mut h = vec![T::zero(); n * n];
    for i in 0..n {
        h[i * n + i] = T::one();
    }
    let mut max_abs = T::zero();
    for &vi in v {
        let a = vi.abs();
        if !a.is_finite() {
            return h;
        }
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == T::zero() {
        return h;
    }
    // Scale by max_abs so ||u||^2 in [1, n] never overflows or underflows.
    let mut u = Vec::with_capacity(n);
    let mut norm2_u = T::zero();
    for &vi in v {
        let ui = vi / max_abs;
        norm2_u += ui * ui;
        u.push(ui);
    }
    if max_abs * norm2_u.sqrt() <= fconst::<T>(1e-12) {
        return h;
    }
    let scale = fconst::<T>(2.0) / norm2_u;
    for i in 0..n {
        for j in 0..n {
            h[i * n + j] -= scale * u[i] * u[j];
        }
    }
    h
}

/// Fallible reverse-mode VJP of [`householder_matrix`]: given upstream matrix
/// gradient `grad_h` (row-major `n x n`), returns `grad_v` (length `n`).
///
/// # Errors
///
/// Returns an error if `grad_h.len() != v.len() * v.len()`.
pub fn try_householder_matrix_vjp<T: Scalar>(
    v: &[T],
    grad_h: &[T],
) -> Result<Vec<T>, AutodiffError> {
    let n = v.len();
    if grad_h.len() != n.saturating_mul(n) {
        return Err(AutodiffError::Message(format!(
            "householder_matrix_vjp: expected grad_h length {}, got {}",
            n.saturating_mul(n),
            grad_h.len()
        )));
    }
    Ok(householder_matrix_vjp(v, grad_h))
}

/// Exact reverse-mode VJP of [`householder_matrix`]: given upstream matrix
/// gradient `grad_h` (row-major `n x n`), returns `grad_v` (length `n`).
///
/// # Panics
///
/// Panics if `grad_h.len() != v.len() * v.len()`.
#[must_use]
pub fn householder_matrix_vjp<T: Scalar>(v: &[T], grad_h: &[T]) -> Vec<T> {
    let n = v.len();
    assert_eq!(
        grad_h.len(),
        n * n,
        "householder_matrix_vjp: grad_h length mismatch"
    );
    let mut max_abs = T::zero();
    for &vi in v {
        let a = vi.abs();
        if !a.is_finite() {
            return vec![T::zero(); n];
        }
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == T::zero() {
        return vec![T::zero(); n];
    }

    let mut u = Vec::with_capacity(n);
    let mut norm2_u = T::zero();
    for &vi in v {
        let ui = vi / max_abs;
        norm2_u += ui * ui;
        u.push(ui);
    }
    if max_abs * norm2_u.sqrt() <= fconst::<T>(1e-12) {
        return vec![T::zero(); n];
    }

    // d/du_k (-2 u_i u_j / ||u||^2) contracted with grad_h[i, j], then divided by max_abs:
    // = (-(2 / ||u||^2) * sum_j (grad_h[k, j] + grad_h[j, k]) u_j
    //   + (4 / ||u||^4) * (u^T grad_h u) * u_k) / max_abs
    let mut quad_u = T::zero();
    let mut sym_mu = vec![T::zero(); n];
    for i in 0..n {
        let mut row_dot = T::zero();
        for j in 0..n {
            let g_ij = grad_h[i * n + j];
            let g_ji = grad_h[j * n + i];
            row_dot += g_ij * u[j];
            sym_mu[i] += (g_ij + g_ji) * u[j];
        }
        quad_u += u[i] * row_dot;
    }

    let c1 = fconst::<T>(2.0) / norm2_u;
    let c2 = fconst::<T>(4.0) * quad_u / (norm2_u * norm2_u);
    let mut grad_v = vec![T::zero(); n];
    for k in 0..n {
        grad_v[k] = (-c1 * sym_mu[k] + c2 * u[k]) / max_abs;
    }
    grad_v
}

#[cfg(test)]
mod tests {
    use super::{LogFrequency, SchurCohnBiquad, householder_matrix, householder_matrix_vjp};

    #[test]
    fn log_frequency_roundtrip_and_derivative() {
        let map = LogFrequency::new(20.0_f64, 20_000.0);
        let raw = map.inverse(1_000.0);
        let (fc, dfc) = map.forward_with_deriv(raw);
        assert!((fc - 1_000.0).abs() < 1e-9);

        let h = 1e-6;
        let fd =
            (map.forward_with_deriv(raw + h).0 - map.forward_with_deriv(raw - h).0) / (2.0 * h);
        assert!((dfc - fd).abs() < 1e-5);
    }

    #[test]
    fn schur_cohn_guarantees_stability_and_exact_jacobian() {
        for &u1 in &[-3.0_f64, -0.5, 0.0, 0.8, 4.0] {
            for &u2 in &[-3.0_f64, -0.4, 0.0, 0.9, 4.0] {
                let ([a1, a2], _) = SchurCohnBiquad::forward_with_jacobian(u1, u2);
                // Jury / Schur-Cohn stability triangle: |a2| < 1 and |a1| < 1 + a2.
                assert!(a2.abs() < 1.0);
                assert!(a1.abs() < 1.0 + a2);
            }
        }

        let (u1, u2) = (0.6_f64, -0.35_f64);
        let grad_a = [1.3_f64, -0.7_f64];
        let g = SchurCohnBiquad::backward(u1, u2, grad_a);
        let loss = |x1: f64, x2: f64| -> f64 {
            let (a, _) = SchurCohnBiquad::forward_with_jacobian(x1, x2);
            a[0] * grad_a[0] + a[1] * grad_a[1]
        };
        let h = 1e-7;
        let fd0 = (loss(u1 + h, u2) - loss(u1 - h, u2)) / (2.0 * h);
        let fd1 = (loss(u1, u2 + h) - loss(u1, u2 - h)) / (2.0 * h);
        assert!((g[0] - fd0).abs() < 1e-8);
        assert!((g[1] - fd1).abs() < 1e-8);
    }

    #[test]
    fn householder_is_orthogonal_and_vjp_matches_fd() {
        let v = vec![0.7_f64, -1.2, 0.4, 0.9];
        let n = v.len();
        let hmat = householder_matrix(&v);

        // Verify H^T H = I.
        for i in 0..n {
            for j in 0..n {
                let mut dot = 0.0;
                for k in 0..n {
                    dot += hmat[k * n + i] * hmat[k * n + j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((dot - expected).abs() < 1e-12);
            }
        }

        let grad_h: Vec<f64> = (0..(n * n))
            .map(|i| (f64::from(u32::try_from(i).expect("small")) * 0.43).cos())
            .collect();
        let grad_v = householder_matrix_vjp(&v, &grad_h);

        let loss = |vv: &[f64]| -> f64 {
            householder_matrix(vv)
                .iter()
                .zip(grad_h.iter())
                .map(|(a, b)| a * b)
                .sum()
        };
        let eps = 1e-7;
        for k in 0..n {
            let mut vp = v.clone();
            let mut vm = v.clone();
            vp[k] += eps;
            vm[k] -= eps;
            let fd = (loss(&vp) - loss(&vm)) / (2.0 * eps);
            assert!((grad_v[k] - fd).abs() < 1e-8);
        }
    }
}
