//! Unified Nodal DK-Method discrete-time circuit engine (Yeh, Abel & Smith 2010;
//! Holters & Zölzer).
//!
//! Any passive/active nonlinear circuit discretized with trapezoidal integration
//! reduces offline (at `prepare()` time) to the canonical state-space form:
//!
//! ```text
//! p[n]    = D * x[n-1] + E * u[n]
//! v_nl    = p[n] - K * f(v_nl)          (solved via damped Newton)
//! i_nl    = f(v_nl)
//! x[n]    = A * x[n-1] + B * u[n] + C * i_nl
//! y[n]    = L * x[n-1] + M * u[n] + N * i_nl
//! ```
//!
//! Because all matrices are fixed-size const-generic arrays (`S` reactive
//! states, `N` nonlinear ports), `DkCircuit<S, N>` executes with zero heap
//! allocations in the realtime audio loop.

/// Const-generic discrete-time Nodal DK-Method circuit (`S` states, `N` nonlinear ports).
#[derive(Debug, Clone)]
pub struct DkCircuit<const S: usize, const N: usize> {
    /// State transition matrix `A` (`S x S`).
    pub a: [[f64; S]; S],
    /// Input-to-state vector `B` (`S`).
    pub b: [f64; S],
    /// Nonlinear-current-to-state matrix `C` (`S x N`).
    pub c: [[f64; N]; S],
    /// State-to-nonlinear-driving matrix `D` (`N x S`).
    pub d: [[f64; S]; N],
    /// Input-to-nonlinear-driving vector `E` (`N`).
    pub e: [f64; N],
    /// Nonlinear port impedance matrix `K` (`N x N`).
    pub k: [[f64; N]; N],
    /// State-to-output vector `L` (`S`).
    pub l: [f64; S],
    /// Direct input-to-output feedthrough `M`.
    pub m: f64,
    /// Nonlinear-current-to-output vector `N_out` (`N`).
    pub n_out: [f64; N],
    /// Reactive state vector `x`.
    state: [f64; S],
    /// Last converged nonlinear port voltages (warm-start for Newton).
    v_last: [f64; N],
}

impl<const S: usize, const N: usize> DkCircuit<S, N> {
    /// Reset reactive state and Newton warm-start to zero.
    pub fn reset(&mut self) {
        self.state = [0.0; S];
        self.v_last = [0.0; N];
    }

    /// Inspect current reactive state vector.
    #[inline]
    #[must_use]
    pub fn state(&self) -> &[f64; S] {
        &self.state
    }

    /// Process one scalar input sample `u` with a user-supplied nonlinear port
    /// constitutive law `nl_law(v_nl) -> (i_nl, jac_i_nl)` where
    /// `jac_i_nl[i][j] = d i_nl[i] / d v_nl[j]`.
    pub fn process_sample<F>(&mut self, u: f64, mut nl_law: F) -> f64
    where
        F: FnMut(&[f64; N]) -> ([f64; N], [[f64; N]; N]),
    {
        let u = if u.is_finite() { u } else { 0.0 };
        for s in &mut self.state {
            if !s.is_finite() {
                *s = 0.0;
            }
        }
        for v_i in &mut self.v_last {
            if !v_i.is_finite() {
                *v_i = 0.0;
            }
        }

        // 1. Driving vector p[n] = D * x[n-1] + E * u[n].
        let mut p = [0.0_f64; N];
        for i in 0..N {
            let mut acc = self.e[i] * u;
            for j in 0..S {
                acc += self.d[i][j] * self.state[j];
            }
            p[i] = if acc.is_finite() { acc } else { 0.0 };
        }

        // 2. Damped Newton solve for F(v) = v + K * f(v) - p = 0.
        let mut v = self.v_last;
        let mut v_valid = v;
        let mut i_nl = [0.0_f64; N];
        for _ in 0..24 {
            let (curr, jac_f) = nl_law(&v);
            if !curr.iter().all(|c| c.is_finite())
                || !jac_f.iter().all(|row| row.iter().all(|j| j.is_finite()))
            {
                break;
            }

            let mut res = [0.0_f64; N];
            let mut max_res = 0.0_f64;
            let mut res_finite = true;
            for i in 0..N {
                let mut kf = 0.0;
                for j in 0..N {
                    kf += self.k[i][j] * curr[j];
                }
                res[i] = v[i] + kf - p[i];
                if !res[i].is_finite() {
                    res_finite = false;
                    break;
                }
                max_res = max_res.max(res[i].abs());
            }
            if !res_finite {
                break;
            }
            v_valid = v;
            i_nl = curr;
            if max_res < 1e-13 {
                break;
            }

            // Build Jacobian J = I + K * jac_f.
            let mut jac = [[0.0_f64; N]; N];
            for i in 0..N {
                for j in 0..N {
                    let mut sum = if i == j { 1.0 } else { 0.0 };
                    for m in 0..N {
                        sum += self.k[i][m] * jac_f[m][j];
                    }
                    jac[i][j] = sum;
                }
            }

            let Some(step) = solve_small_linear(&jac, &res) else {
                break;
            };

            let mut max_step = 0.0_f64;
            let mut step_finite = true;
            for i in 0..N {
                if !step[i].is_finite() {
                    step_finite = false;
                    break;
                }
                let s = step[i].clamp(-0.5, 0.5);
                let next_v = v[i] - s;
                if !next_v.is_finite() {
                    step_finite = false;
                    break;
                }
                v[i] = next_v;
                max_step = max_step.max(s.abs());
            }
            if !step_finite {
                break;
            }
            if max_step < 1e-13 {
                let (curr_final, _) = nl_law(&v);
                if curr_final.iter().all(|c| c.is_finite()) {
                    v_valid = v;
                    i_nl = curr_final;
                }
                break;
            }
        }
        self.v_last = v_valid;

        // 3. Output y[n] = L * x[n-1] + M * u[n] + N_out * i_nl.
        let mut y = self.m * u;
        for j in 0..S {
            y += self.l[j] * self.state[j];
        }
        for j in 0..N {
            y += self.n_out[j] * i_nl[j];
        }

        // 4. State update x[n] = A * x[n-1] + B * u[n] + C * i_nl.
        let mut next_state = [0.0_f64; S];
        for i in 0..S {
            let mut acc = self.b[i] * u;
            for j in 0..S {
                acc += self.a[i][j] * self.state[j];
            }
            for j in 0..N {
                acc += self.c[i][j] * i_nl[j];
            }
            next_state[i] = if acc.is_finite() { acc } else { 0.0 };
        }
        self.state = next_state;
        if y.is_finite() { y } else { 0.0 }
    }
}

impl DkCircuit<1, 1> {
    /// Construct the exact Nodal DK state-space matrices for a series-R / shunt-C
    /// / shunt-nonlinear-element stage (e.g. RC diode clipper).
    #[must_use]
    pub fn rc_shunt_nonlinear(r_ohm: f64, c_farad: f64, sample_rate: f64) -> Self {
        let r = clamp_finite_positive(r_ohm, 1e-9, 1e12, 1e-9);
        let c = clamp_finite_positive(c_farad, 1e-15, 1.0, 1e-15);
        let fs = clamp_finite_positive(sample_rate, 1.0, 1e7, 48_000.0);
        let g_r = 1.0 / r;
        let g_c = 2.0 * c * fs;
        let r_eq = 1.0 / (g_r + g_c);

        // From KCL: v = r_eq * (x_prev + g_r * u - i_nl)
        // x_next = 2 * g_c * v - x_prev
        //        = (2 * g_c * r_eq - 1) * x_prev + (2 * g_c * r_eq * g_r) * u - (2 * g_c * r_eq) * i_nl
        Self {
            a: [[2.0 * g_c * r_eq - 1.0]],
            b: [2.0 * g_c * r_eq * g_r],
            c: [[-2.0 * g_c * r_eq]],
            d: [[r_eq]],
            e: [r_eq * g_r],
            k: [[r_eq]],
            l: [r_eq],
            m: r_eq * g_r,
            n_out: [-r_eq],
            state: [0.0],
            v_last: [0.0],
        }
    }
}

#[inline]
fn clamp_finite_positive(value: f64, min: f64, max: f64, fallback: f64) -> f64 {
    if value.is_finite() {
        value.clamp(min, max)
    } else if value.is_infinite() && value.is_sign_positive() {
        max
    } else {
        fallback
    }
}

fn solve_small_linear<const N: usize>(
    mat_in: &[[f64; N]; N],
    rhs_in: &[f64; N],
) -> Option<[f64; N]> {
    let mut mat = *mat_in;
    let mut rhs = *rhs_in;

    for col in 0..N {
        let mut pivot_row = col;
        let mut max_abs = mat[col][col].abs();
        if !max_abs.is_finite() {
            return None;
        }
        for (row, vals) in mat.iter().enumerate().skip(col + 1) {
            let candidate = vals[col].abs();
            if !candidate.is_finite() {
                return None;
            }
            if candidate > max_abs {
                max_abs = candidate;
                pivot_row = row;
            }
        }
        if !max_abs.is_finite() || max_abs <= 1e-18 {
            return None;
        }
        if pivot_row != col {
            mat.swap(col, pivot_row);
            rhs.swap(col, pivot_row);
        }
        let pivot = mat[col][col];
        for row in (col + 1)..N {
            let factor = mat[row][col] / pivot;
            if !factor.is_finite() {
                return None;
            }
            for k in col..N {
                mat[row][k] -= factor * mat[col][k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }

    let mut x = [0.0_f64; N];
    for i in (0..N).rev() {
        let mut sum = rhs[i];
        for j in (i + 1)..N {
            sum -= mat[i][j] * x[j];
        }
        let xi = sum / mat[i][i];
        if !xi.is_finite() {
            return None;
        }
        x[i] = xi;
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::DkCircuit;
    use crate::wdf::WdfDiodeClipper;

    #[test]
    fn dk_rc_diode_clipper_matches_wdf_to_machine_precision() {
        let r = 2_200.0;
        let c = 47e-9;
        let i_sat = 2.52e-9;
        let eta_vt = 1.752 * 0.02585;
        let fs = 48_000.0;

        let mut dk = DkCircuit::<1, 1>::rc_shunt_nonlinear(r, c, fs);
        let mut wdf = WdfDiodeClipper::new(r, c, i_sat, eta_vt, fs);

        for n in 0..256 {
            let t = n as f64 / fs;
            let u = 1.8 * (2.0 * std::f64::consts::PI * 750.0 * t).sin();
            let y_wdf = wdf.process_sample(u);
            let y_dk = dk.process_sample(u, |v| {
                let arg = (v[0] / eta_vt).clamp(-40.0, 40.0);
                let i_d = 2.0 * i_sat * arg.sinh();
                let di_dv = 2.0 * i_sat / eta_vt * arg.cosh();
                ([i_d], [[di_dv]])
            });
            assert!(
                (y_dk - y_wdf).abs() < 1e-11,
                "sample {n}: dk={y_dk}, wdf={y_wdf}"
            );
        }
    }
}
