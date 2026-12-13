//! Implicit Function Theorem (IFT) reverse-mode adjoints for nonlinear
//! virtual-analog circuits.
//!
//! Instead of unrolling 8–64 Newton iterations through a tape (which wastes
//! memory and loses gradient accuracy when iterations terminate early), the
//! backward pass evaluates a single linear solve at the converged root
//! `F(v*, x_prev, u, theta) = 0`:
//!
//! `(dF/dv)^T * lambda = g_v`,  `g_theta -= (dF/dtheta)^T * lambda`.
//!
//! This is exact regardless of how `v*` was found (LUT, Newton, Halley, or
//! bisection) and runs in a single scalar division for 1-port circuits.

use crate::module::{Scalar, fconst};

/// 1-D Implicit Function Theorem VJP at a converged scalar root `F(v*, theta) = 0`.
///
/// Given `df_dv = dF/dv|_{v*}`, `df_dtheta[p] = dF/dtheta_p|_{v*}`, and upstream
/// gradient `grad_v = dL/dv*`, accumulates `- (grad_v / df_dv) * df_dtheta[p]`
/// into `grad_theta_out[p]` and returns the adjoint multiplier `lambda = grad_v / df_dv`.
///
/// # Panics
///
/// Panics if `df_dtheta.len() != grad_theta_out.len()`.
#[inline]
pub fn implicit_root_1d_vjp<T: Scalar>(
    df_dv: T,
    df_dtheta: &[T],
    grad_v: T,
    grad_theta_out: &mut [T],
) -> T {
    assert_eq!(
        df_dtheta.len(),
        grad_theta_out.len(),
        "implicit_root_1d_vjp: parameter slice length mismatch"
    );
    if df_dv == T::zero() || !df_dv.is_finite() {
        return T::zero();
    }
    let lambda = grad_v / df_dv;
    for (g, &df_dp) in grad_theta_out.iter_mut().zip(df_dtheta.iter()) {
        *g -= lambda * df_dp;
    }
    lambda
}

/// Small `N`-D Implicit Function Theorem VJP at a converged vector root
/// `F(v*, theta) = 0` (`F: R^N -> R^N`).
///
/// Solves `(dF/dv)^T * lambda = grad_v` via partial-pivoting Gaussian
/// elimination, accumulates `grad_theta_out[p] -= dot(lambda, dF/dtheta_p)`,
/// and returns `Some(lambda)` (or `None` if `jac_v` is singular).
///
/// `jac_v[i][j] = dF_i / dv_j` and `jac_theta[p][i] = dF_i / dtheta_p`.
///
/// # Panics
///
/// Panics if `jac_theta.len() != grad_theta_out.len()`.
pub fn implicit_root_nd_vjp<T: Scalar, const N: usize>(
    jac_v: &[[T; N]; N],
    jac_theta: &[[T; N]],
    grad_v: &[T; N],
    grad_theta_out: &mut [T],
) -> Option<[T; N]> {
    assert_eq!(
        jac_theta.len(),
        grad_theta_out.len(),
        "implicit_root_nd_vjp: parameter slice length mismatch"
    );

    // Build augmented system for J^T * lambda = grad_v.
    let mut mat = [[T::zero(); N]; N];
    let mut rhs = *grad_v;
    for i in 0..N {
        for j in 0..N {
            mat[i][j] = jac_v[j][i];
        }
    }

    for col in 0..N {
        let mut pivot_row = col;
        let mut max_abs = mat[col][col].abs();
        for (row, r_vals) in mat.iter().enumerate().skip(col + 1) {
            let v = r_vals[col].abs();
            if v > max_abs {
                max_abs = v;
                pivot_row = row;
            }
        }
        if !max_abs.is_finite() || max_abs <= fconst::<T>(1e-18) {
            return None;
        }
        if pivot_row != col {
            mat.swap(col, pivot_row);
            rhs.swap(col, pivot_row);
        }
        let pivot = mat[col][col];
        for row in (col + 1)..N {
            let factor = mat[row][col] / pivot;
            for k in col..N {
                mat[row][k] -= factor * mat[col][k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }

    let mut lambda = [T::zero(); N];
    for i in (0..N).rev() {
        let mut sum = rhs[i];
        for j in (i + 1)..N {
            sum -= mat[i][j] * lambda[j];
        }
        lambda[i] = sum / mat[i][i];
    }

    for (g, df_dp) in grad_theta_out.iter_mut().zip(jac_theta.iter()) {
        let mut dot = T::zero();
        for i in 0..N {
            dot += lambda[i] * df_dp[i];
        }
        *g -= dot;
    }

    Some(lambda)
}

/// Parameters for a differentiable RC antiparallel Shockley diode clipper.
///
/// Circuit KCL under trapezoidal integration with conductance `g_r = 1/R` and
/// companion capacitor conductance `g_c = 2 * C * fs`:
///
/// `F(v_n) = (g_r + g_c) * v_n + 2 * i_s * sinh(v_n / eta_vt) - g_r * u_n - s_{n-1} = 0`
/// `s_n = 2 * g_c * v_n - s_{n-1}`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiffDiodeClipperParams {
    /// Series resistance in Ohms.
    pub r_ohm: f64,
    /// Shunt capacitance in Farads.
    pub c_farad: f64,
    /// Diode saturation current `I_s` in Amperes.
    pub i_sat: f64,
    /// Thermal voltage product `eta * V_t` in Volts.
    pub eta_vt: f64,
    /// Sample rate in Hz.
    pub sample_rate: f64,
}

/// Exact IFT reverse-mode gradients for [`diode_clipper_forward`].
#[derive(Debug, Clone, PartialEq)]
pub struct DiffDiodeClipperGrads {
    /// Gradient w.r.t. input voltage sequence `u`.
    pub grad_u: Vec<f64>,
    /// Gradient w.r.t. initial capacitor companion state `s0`.
    pub grad_s0: f64,
    /// Gradient w.r.t. series resistance `r_ohm`.
    pub grad_r_ohm: f64,
    /// Gradient w.r.t. shunt capacitance `c_farad`.
    pub grad_c_farad: f64,
    /// Gradient w.r.t. saturation current `i_sat`.
    pub grad_i_sat: f64,
    /// Gradient w.r.t. thermal voltage product `eta_vt`.
    pub grad_eta_vt: f64,
}

/// Forward pass of the trapezoidal RC antiparallel Shockley diode clipper.
///
/// Returns `(v_out, s_history)` where `s_history[n]` is the capacitor companion
/// state *before* step `n` (`s_history[0] = s0`).
#[must_use]
pub fn diode_clipper_forward(
    u: &[f64],
    s0: f64,
    params: DiffDiodeClipperParams,
) -> (Vec<f64>, Vec<f64>) {
    let g_r = 1.0 / params.r_ohm;
    let g_c = 2.0 * params.c_farad * params.sample_rate;
    let g_lin = g_r + g_c;
    let inv_vt = 1.0 / params.eta_vt;

    let mut v_out = Vec::with_capacity(u.len());
    let mut s_hist = Vec::with_capacity(u.len());
    let mut state = s0;
    let mut v_prev = 0.0_f64;

    for &un in u {
        s_hist.push(state);
        let rhs = g_r * un + state;

        // Safeguarded Newton-bisection for F(v) = g_lin * v + 2*Is*sinh(v/vt) - rhs = 0.
        let v = if params.i_sat == 0.0 {
            rhs / g_lin
        } else {
            let lin_bound = rhs.abs() / g_lin;
            let diode_bound = params.eta_vt * (rhs.abs() / (2.0 * params.i_sat)).asinh();
            let bound = lin_bound.min(diode_bound);
            let (mut lo, mut hi) = if rhs >= 0.0 {
                (0.0_f64, bound)
            } else {
                (-bound, 0.0_f64)
            };
            let mut v = if v_prev > lo && v_prev < hi {
                v_prev
            } else {
                f64::midpoint(lo, hi)
            };
            let tol = 1e-13 * (1.0 + rhs.abs());
            for _ in 0..64 {
                let arg = (v * inv_vt).clamp(-500.0, 500.0);
                let e = arg.exp();
                let inv_e = 1.0 / e;
                let sinh_v = 0.5 * (e - inv_e);
                let cosh_v = f64::midpoint(e, inv_e);
                let f = g_lin * v + 2.0 * params.i_sat * sinh_v - rhs;
                if f.abs() <= tol || (hi - lo) <= 1e-14 * (1.0 + v.abs()) {
                    break;
                }
                if f < 0.0 {
                    lo = v;
                } else {
                    hi = v;
                }
                let df = g_lin + 2.0 * params.i_sat * inv_vt * cosh_v;
                let next = v - f / df;
                let v_next = if next > lo && next < hi {
                    next
                } else {
                    f64::midpoint(lo, hi)
                };
                if (v_next - v).abs() <= 1e-14 * (1.0 + v.abs()) {
                    v = v_next;
                    break;
                }
                v = v_next;
            }
            v
        };

        v_out.push(v);
        v_prev = v;
        state = 2.0 * g_c * v - state;
    }

    (v_out, s_hist)
}

/// Exact IFT reverse-mode adjoint of [`diode_clipper_forward`].
///
/// Computes exact gradients w.r.t. `u`, `s0`, and all physical circuit
/// parameters in a single backward pass (one scalar division per sample, zero
/// Newton unrolling).
///
/// # Panics
///
/// Panics if `u.len()`, `v_out.len()`, `s_hist.len()`, and `grad_v_out.len()`
/// do not all match.
#[must_use]
pub fn diode_clipper_backward(
    u: &[f64],
    v_out: &[f64],
    s_hist: &[f64],
    grad_v_out: &[f64],
    params: DiffDiodeClipperParams,
) -> DiffDiodeClipperGrads {
    let n = u.len();
    assert_eq!(n, v_out.len());
    assert_eq!(n, s_hist.len());
    assert_eq!(n, grad_v_out.len());

    let g_r = 1.0 / params.r_ohm;
    let dg_r_dr = -1.0 / (params.r_ohm * params.r_ohm);
    let g_c = 2.0 * params.c_farad * params.sample_rate;
    let dg_c_dc = 2.0 * params.sample_rate;
    let g_lin = g_r + g_c;
    let inv_vt = 1.0 / params.eta_vt;

    let mut grad_u = vec![0.0_f64; n];
    // [r_ohm, c_farad, i_sat, eta_vt]
    let mut grad_theta = [0.0_f64; 4];
    let mut grad_s_next = 0.0_f64;

    for i in (0..n).rev() {
        let v = v_out[i];
        let s_prev = s_hist[i];
        let ui = u[i];

        // From s_n = 2 * g_c * v_n - s_{n-1}:
        // total upstream gradient on v_n includes the state update path.
        let total_gv = grad_v_out[i] + 2.0 * g_c * grad_s_next;
        grad_theta[1] += 2.0 * dg_c_dc * v * grad_s_next;

        let arg = (v * inv_vt).clamp(-500.0, 500.0);
        let e = arg.exp();
        let inv_e = 1.0 / e;
        let sinh_v = 0.5 * (e - inv_e);
        let cosh_v = f64::midpoint(e, inv_e);

        let df_dv = g_lin + 2.0 * params.i_sat * inv_vt * cosh_v;
        // Partial derivatives of F(v, s_prev, u, theta) w.r.t. [r_ohm, c_farad, i_sat, eta_vt].
        let df_dtheta = [
            dg_r_dr * (v - ui),
            dg_c_dc * v,
            2.0 * sinh_v,
            -2.0 * params.i_sat * cosh_v * v * inv_vt * inv_vt,
        ];

        let lambda = implicit_root_1d_vjp(df_dv, &df_dtheta, total_gv, &mut grad_theta);

        // dF/du = -g_r  =>  g_u -= lambda * (-g_r) = +lambda * g_r
        grad_u[i] = lambda * g_r;
        // dF/ds_prev = -1 and ds_n/ds_prev = -1  =>  grad_s_prev = lambda - grad_s_next
        let _ = s_prev;
        grad_s_next = lambda - grad_s_next;
    }

    DiffDiodeClipperGrads {
        grad_u,
        grad_s0: grad_s_next,
        grad_r_ohm: grad_theta[0],
        grad_c_farad: grad_theta[1],
        grad_i_sat: grad_theta[2],
        grad_eta_vt: grad_theta[3],
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DiffDiodeClipperParams, diode_clipper_backward, diode_clipper_forward, implicit_root_nd_vjp,
    };

    #[test]
    fn diode_clipper_ift_gradients_match_finite_difference() {
        let params = DiffDiodeClipperParams {
            r_ohm: 2_200.0,
            c_farad: 47e-9,
            i_sat: 2.52e-9,
            eta_vt: 1.752 * 0.02585,
            sample_rate: 48_000.0,
        };
        let u = vec![0.0, 0.8, 1.4, -1.2, 0.6, -0.9, 1.1, -0.3];
        let s0 = 1e-4_f64;
        let weights = vec![0.3, -0.5, 0.8, -0.4, 0.7, 0.2, -0.9, 0.6];

        let (v_out, s_hist) = diode_clipper_forward(&u, s0, params);
        let grads = diode_clipper_backward(&u, &v_out, &s_hist, &weights, params);

        let loss = |uv: &[f64], init: f64, p: DiffDiodeClipperParams| -> f64 {
            let (vs, _) = diode_clipper_forward(uv, init, p);
            vs.iter().zip(weights.iter()).map(|(a, b)| a * b).sum()
        };

        let eps_u = 1e-6;
        for i in 0..u.len() {
            let mut up = u.clone();
            let mut um = u.clone();
            up[i] += eps_u;
            um[i] -= eps_u;
            let fd = (loss(&up, s0, params) - loss(&um, s0, params)) / (2.0 * eps_u);
            assert!(
                (grads.grad_u[i] - fd).abs() < 1e-7,
                "grad_u[{i}]: got {}, fd {}",
                grads.grad_u[i],
                fd
            );
        }

        let eps_s = 1e-7;
        let fd_s0 = (loss(&u, s0 + eps_s, params) - loss(&u, s0 - eps_s, params)) / (2.0 * eps_s);
        assert!((grads.grad_s0 - fd_s0).abs() < 1e-5);

        let check_param = |got: f64,
                           base: f64,
                           mut make: Box<dyn FnMut(f64) -> DiffDiodeClipperParams>,
                           name: &str| {
            let h = base * 1e-5;
            let fd = (loss(&u, s0, make(base + h)) - loss(&u, s0, make(base - h))) / (2.0 * h);
            let rel = (got - fd).abs() / fd.abs().max(1e-12);
            assert!(rel < 1e-5, "{name}: got {got}, fd {fd}, rel {rel}");
        };

        check_param(
            grads.grad_r_ohm,
            params.r_ohm,
            Box::new(|v| DiffDiodeClipperParams { r_ohm: v, ..params }),
            "r_ohm",
        );
        check_param(
            grads.grad_c_farad,
            params.c_farad,
            Box::new(|v| DiffDiodeClipperParams {
                c_farad: v,
                ..params
            }),
            "c_farad",
        );
        check_param(
            grads.grad_i_sat,
            params.i_sat,
            Box::new(|v| DiffDiodeClipperParams { i_sat: v, ..params }),
            "i_sat",
        );
        check_param(
            grads.grad_eta_vt,
            params.eta_vt,
            Box::new(|v| DiffDiodeClipperParams {
                eta_vt: v,
                ..params
            }),
            "eta_vt",
        );
    }

    #[test]
    fn implicit_root_2d_vjp_matches_analytic_linear_system() {
        // Linear system F(v, theta) = A * v - b(theta) = 0, so v* = A^-1 b.
        // A = [[3, 1], [1, 2]], b = [theta0, 2 * theta1].
        let jac_v = [[3.0_f64, 1.0], [1.0, 2.0]];
        let jac_theta = [[-1.0_f64, 0.0], [0.0, -2.0]];
        let grad_v = [1.0_f64, -0.5];
        let mut grad_theta = [0.0_f64; 2];

        let lambda =
            implicit_root_nd_vjp(&jac_v, &jac_theta, &grad_v, &mut grad_theta).expect("invertible");
        // A^-1 = (1/5) * [[2, -1], [-1, 3]]
        // grad_theta0 = (A^-T grad_v)[0] = (2*1 + (-1)*(-0.5))/5 = 0.5
        // grad_theta1 = 2 * (A^-T grad_v)[1] = 2 * (-1*1 + 3*(-0.5))/5 = -1.0
        assert!((lambda[0] - 0.5).abs() < 1e-12);
        assert!((lambda[1] - (-0.5)).abs() < 1e-12);
        assert!((grad_theta[0] - 0.5).abs() < 1e-12);
        assert!((grad_theta[1] - (-1.0)).abs() < 1e-12);
    }
}
