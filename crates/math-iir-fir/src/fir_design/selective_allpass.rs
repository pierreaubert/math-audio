#![forbid(unsafe_code)]
//! Selective all-pass pole reflection for pre-ringing suppression (FA2026 `000617`).
//!
//! Zero-phase Tikhonov regularization produces symmetric impulse responses with
//! equal causal and anticausal energy (`AER = 50%`). Instead of reflecting all
//! anticausal poles (which maximizes phase distortion) or clipping time-domain
//! samples (which perturbs the magnitude response), selective all-pass
//! regularization extracts the anticausal poles `Re(q_j) > 0` of the
//! regularized zero-phase denominator `|H(omega)|^2 + lambda(omega)`, orders
//! them ascending by `Re(q_j)` (slowest-decaying pre-ringing first), and
//! reflects up to `J <= max_poles` poles into the causal left half-plane via:
//!
//! ```text
//! A(j*omega) = prod_{j=1}^J (j*omega - q_j) / (j*omega + q_j)
//! ```
//!
//! When a frequency-dependent group-delay budget `max_group_delay_ms` is
//! supplied, the largest prefix `J' <= max_poles` whose cumulative excess
//! all-pass group delay remains strictly below the budget across all active
//! frequencies is selected.
//!
//! Reference: Hahn & Fazi (2026), *Nonlinear-Phase Regularisation for Reducing
//! Non-Causal Components in Radial Filters for Spherical Microphone Arrays*,
//! Forum Acusticum 2026 (`doi:10.61782/fa.2026.0617`).

use num_complex::Complex64;
use rustfft::FftPlanner;
use std::f64::consts::PI;

/// An anticausal pole unit (`Re(q) > 0`) in the continuous Laplace domain `s` (rad/s).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AnticausalPole {
    /// Simple real right-half-plane pole `s = sigma` (`sigma > 0`). Order 1.
    Real(f64),
    /// Complex conjugate right-half-plane pole pair `s = sigma +- j * omega`
    /// (`sigma > 0`, `omega > 0`). Order 2.
    ConjugatePair {
        /// Positive real part `Re(q) > 0` in rad/s (governs temporal decay rate).
        sigma: f64,
        /// Positive imaginary part `Im(q) > 0` in rad/s (angular resonance frequency).
        omega: f64,
    },
}

impl AnticausalPole {
    /// Returns the positive real part `Re(q) > 0` in rad/s.
    #[inline]
    pub fn sigma(&self) -> f64 {
        match *self {
            Self::Real(sigma) => sigma,
            Self::ConjugatePair { sigma, .. } => sigma,
        }
    }

    /// Returns the pole order (`1` for a real pole, `2` for a conjugate pair).
    #[inline]
    pub fn order(&self) -> usize {
        match *self {
            Self::Real(_) => 1,
            Self::ConjugatePair { .. } => 2,
        }
    }

    /// Evaluates the unit-magnitude all-pass factor at angular frequency `omega_rad` (rad/s):
    /// `(j*omega - q) / (j*omega + q)` (and its conjugate factor for complex pairs).
    #[inline]
    pub fn eval_allpass(&self, omega_rad: f64) -> Complex64 {
        let s = Complex64::new(0.0, omega_rad);
        match *self {
            Self::Real(sigma) => {
                let q = Complex64::new(sigma, 0.0);
                (s - q) / (s + q)
            }
            Self::ConjugatePair { sigma, omega } => {
                let q = Complex64::new(sigma, omega);
                let qc = Complex64::new(sigma, -omega);
                ((s - q) / (s + q)) * ((s - qc) / (s + qc))
            }
        }
    }

    /// Returns the analytical excess group delay in seconds at angular frequency `omega_rad` (rad/s).
    #[inline]
    pub fn group_delay_s(&self, omega_rad: f64) -> f64 {
        match *self {
            Self::Real(sigma) => (2.0 * sigma) / (sigma * sigma + omega_rad * omega_rad),
            Self::ConjugatePair { sigma, omega } => {
                let d_minus = omega_rad - omega;
                let d_plus = omega_rad + omega;
                let s2 = sigma * sigma;
                (2.0 * sigma) / (s2 + d_minus * d_minus) + (2.0 * sigma) / (s2 + d_plus * d_plus)
            }
        }
    }

    /// Returns the analytical excess group delay in milliseconds at `freq_hz`.
    #[inline]
    pub fn group_delay_ms(&self, freq_hz: f64) -> f64 {
        self.group_delay_s(2.0 * PI * freq_hz) * 1000.0
    }
}

/// Result of selective all-pass pole selection.
#[derive(Debug, Clone, PartialEq)]
pub struct SelectiveAllpassPlan {
    /// Extracted candidate anticausal poles sorted ascending by `Re(q) > 0`.
    pub candidate_poles: Vec<AnticausalPole>,
    /// Selected anticausal poles reflected into the causal left half-plane.
    pub reflected_poles: Vec<AnticausalPole>,
    /// Total reflected pole order `J'` (`<= max_poles`).
    pub reflected_order: usize,
}

impl SelectiveAllpassPlan {
    /// Evaluates the combined all-pass filter `A(j*2*pi*freq_hz)`.
    pub fn eval_allpass(&self, freq_hz: f64) -> Complex64 {
        let omega = 2.0 * PI * freq_hz;
        let mut acc = Complex64::new(1.0, 0.0);
        for pole in &self.reflected_poles {
            acc *= pole.eval_allpass(omega);
        }
        acc
    }

    /// Evaluates the cumulative excess all-pass group delay in milliseconds at `freq_hz`.
    pub fn group_delay_ms(&self, freq_hz: f64) -> f64 {
        let omega = 2.0 * PI * freq_hz;
        self.reflected_poles
            .iter()
            .map(|p| p.group_delay_s(omega) * 1000.0)
            .sum()
    }

    /// Applies the selected all-pass phase factor `A(j*omega)` in-place across `spectrum`.
    pub fn apply_to_spectrum(&self, freqs_hz: &[f64], spectrum: &mut [Complex64]) {
        if self.reflected_poles.is_empty() {
            return;
        }
        let n = freqs_hz.len().min(spectrum.len());
        for i in 0..n {
            // Preserve exact DC real sign/value when A(0) = (-1)^num_real_poles or +1;
            // eval_allpass(0.0) is exact (+1 or -1) with unit norm.
            let a = self.eval_allpass(freqs_hz[i]);
            spectrum[i] *= a;
        }
    }
}

/// Pre-allocated scratch workspace for selective all-pass pole extraction and selection.
#[derive(Default)]
pub struct SelectiveAllpassWorkspace {
    even_poly: Vec<f64>,
    poly_complex: Vec<Complex64>,
    roots: Vec<Complex64>,
    next_roots: Vec<Complex64>,
    rhp_roots: Vec<Complex64>,
    used_flags: Vec<bool>,
    sample_freqs: Vec<f64>,
    sample_y: Vec<f64>,
    sample_x: Vec<f64>,
    sample_weights: Vec<f64>,
    cheb_t: Vec<f64>,
    cheb_prev: Vec<f64>,
    cheb_curr: Vec<f64>,
    ls_ata: Vec<f64>,
    ls_atb: Vec<f64>,
    ls_sol: Vec<f64>,
    ls_row: Vec<f64>,
    den_mono: Vec<f64>,
    cum_gd_ms: Vec<f64>,
    budget_ms: Vec<f64>,
    active_freqs: Vec<f64>,
    ir_complex: Vec<Complex64>,
    ir_mag: Vec<f64>,
    ir_freqs: Vec<f64>,
    planner: Option<FftPlanner<f64>>,
}

impl std::fmt::Debug for SelectiveAllpassWorkspace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SelectiveAllpassWorkspace")
            .field("roots_len", &self.roots.len())
            .field("sample_freqs_len", &self.sample_freqs.len())
            .field("has_planner", &self.planner.is_some())
            .finish()
    }
}

impl SelectiveAllpassWorkspace {
    /// Creates a new pre-allocated workspace.
    #[must_use]
    pub fn new() -> Self {
        Self {
            even_poly: Vec::with_capacity(64),
            poly_complex: Vec::with_capacity(64),
            roots: Vec::with_capacity(32),
            next_roots: Vec::with_capacity(32),
            rhp_roots: Vec::with_capacity(32),
            used_flags: Vec::with_capacity(32),
            sample_freqs: Vec::with_capacity(128),
            sample_y: Vec::with_capacity(128),
            sample_x: Vec::with_capacity(128),
            sample_weights: Vec::with_capacity(128),
            cheb_t: Vec::with_capacity(16),
            cheb_prev: Vec::with_capacity(16),
            cheb_curr: Vec::with_capacity(16),
            ls_ata: Vec::with_capacity(256),
            ls_atb: Vec::with_capacity(16),
            ls_sol: Vec::with_capacity(16),
            ls_row: Vec::with_capacity(16),
            den_mono: Vec::with_capacity(16),
            cum_gd_ms: Vec::with_capacity(4096),
            budget_ms: Vec::with_capacity(4096),
            active_freqs: Vec::with_capacity(4096),
            ir_complex: Vec::with_capacity(4096),
            ir_mag: Vec::with_capacity(2049),
            ir_freqs: Vec::with_capacity(2049),
            planner: Some(FftPlanner::new()),
        }
    }

    fn ensure_planner(&mut self) -> &mut FftPlanner<f64> {
        self.planner.get_or_insert_with(FftPlanner::new)
    }
}

/// Computes the anticausal energy ratio (`AER`) of a bilateral impulse response `ir`
/// whose `t = 0` main-reference sample sits at `zero_index`.
///
/// Defined as `sum_{n < zero_index} |h[n]|^2 / sum_n |h[n]|^2` (`000617` Eq. 15).
/// Returns `0.0` for empty or all-zero impulse responses.
#[must_use]
pub fn compute_anticausal_energy_ratio(ir: &[f64], zero_index: usize) -> f64 {
    if ir.is_empty() {
        return 0.0;
    }
    let split = zero_index.min(ir.len());
    let total_energy: f64 = ir.iter().map(|&x| x * x).sum();
    if total_energy <= 0.0 || !total_energy.is_finite() {
        return 0.0;
    }
    let anticausal_energy: f64 = ir[..split].iter().map(|&x| x * x).sum();
    (anticausal_energy / total_energy).clamp(0.0, 1.0)
}

/// Solves all complex roots of `poly(z) = sum_{k=0}^d coeffs[k] * z^k`
/// using the Aberth-Ehrlich iteration inside `workspace`.
fn solve_polynomial_roots(coeffs: &[Complex64], workspace: &mut SelectiveAllpassWorkspace) {
    workspace.roots.clear();
    let max_coeff = coeffs.iter().map(|c| c.norm()).fold(0.0_f64, f64::max);
    if max_coeff <= 0.0 || !max_coeff.is_finite() {
        return;
    }

    // Trim only exact-zero leading terms before scaling so large constant terms
    // (e.g. omega_c^(2n) at audio frequencies) never cause real high-degree terms to be dropped.
    let mut deg = coeffs.len().saturating_sub(1);
    while deg > 0 && coeffs[deg].norm() == 0.0 {
        deg -= 1;
    }
    if deg == 0 {
        return;
    }
    if deg == 1 {
        workspace.roots.push(-coeffs[0] / coeffs[1]);
        return;
    }

    let lead = coeffs[deg];
    workspace
        .poly_complex
        .resize(deg + 1, Complex64::new(0.0, 0.0));
    for (dst, &src) in workspace
        .poly_complex
        .iter_mut()
        .zip(coeffs.iter())
        .take(deg + 1)
    {
        *dst = src / lead;
    }

    // Fujiwara upper bound on root moduli for frequency/radius normalization.
    let mut bound = 0.0_f64;
    for (k, c) in workspace.poly_complex.iter().enumerate().take(deg) {
        let mut mag = c.norm();
        if k == 0 {
            mag *= 0.5;
        }
        let exp = 1.0 / (deg - k) as f64;
        bound = bound.max(mag.powf(exp));
    }
    let scale = (2.0 * bound).max(1e-12);

    // Rescale variable z = scale * w so all roots satisfy |w_k| <= 1.
    let inv_scale = 1.0 / scale;
    let mut factor = inv_scale.powi(deg as i32);
    for c in workspace.poly_complex.iter_mut().take(deg + 1) {
        *c *= factor;
        factor *= scale;
    }

    workspace.roots.resize(deg, Complex64::new(0.0, 0.0));
    workspace.next_roots.resize(deg, Complex64::new(0.0, 0.0));
    for (k, root) in workspace.roots.iter_mut().enumerate().take(deg) {
        let angle = 2.0 * PI * (k as f64) / (deg as f64) + 0.3719;
        let radius = 0.65 + 0.1 * ((k % 3) as f64);
        *root = Complex64::from_polar(radius, angle);
    }

    for _iter in 0..80 {
        let mut max_step = 0.0_f64;
        for k in 0..deg {
            let z = workspace.roots[k];
            // Horner evaluation of p(z) and p'(z)
            let mut p = workspace.poly_complex[deg];
            let mut dp = Complex64::new(0.0, 0.0);
            for j in (0..deg).rev() {
                dp = dp * z + p;
                p = p * z + workspace.poly_complex[j];
            }
            if p.norm() <= 1e-15 {
                workspace.next_roots[k] = z;
                continue;
            }
            if dp.norm() <= 1e-30 {
                workspace.next_roots[k] = z + Complex64::new(1e-7, 1e-7);
                continue;
            }
            let w = p / dp;
            let mut rep = Complex64::new(0.0, 0.0);
            for (j, &rj) in workspace.roots.iter().enumerate().take(deg) {
                if j != k {
                    let diff = z - rj;
                    if diff.norm() > 1e-30 {
                        rep += Complex64::new(1.0, 0.0) / diff;
                    }
                }
            }
            let denom = Complex64::new(1.0, 0.0) - w * rep;
            let step = if denom.norm() > 1e-14 {
                w / denom
            } else {
                w * 0.5
            };
            workspace.next_roots[k] = z - step;
            max_step = max_step.max(step.norm());
        }
        workspace.roots.copy_from_slice(&workspace.next_roots);
        if max_step < 1e-13 {
            break;
        }
    }

    // Polish each root with 3 Newton steps and rescale back.
    for k in 0..deg {
        let mut z = workspace.roots[k];
        for _ in 0..3 {
            let mut p = workspace.poly_complex[deg];
            let mut dp = Complex64::new(0.0, 0.0);
            for j in (0..deg).rev() {
                dp = dp * z + p;
                p = p * z + workspace.poly_complex[j];
            }
            if dp.norm() > 1e-30 {
                z -= p / dp;
            }
        }
        workspace.roots[k] = z * scale;
    }
}

/// Groups RHP complex roots `rhp_roots` (`Re(q) > 0`) into sorted [`AnticausalPole`] units.
fn group_rhp_roots_into_poles(workspace: &mut SelectiveAllpassWorkspace) -> Vec<AnticausalPole> {
    let n = workspace.rhp_roots.len();
    workspace.used_flags.clear();
    workspace.used_flags.resize(n, false);

    let mut poles = Vec::with_capacity(n);
    for i in 0..n {
        if workspace.used_flags[i] {
            continue;
        }
        let q = workspace.rhp_roots[i];
        if q.re <= 0.0 || !q.re.is_finite() || !q.im.is_finite() {
            workspace.used_flags[i] = true;
            continue;
        }
        let tol = 1e-5 * q.norm().max(1.0);
        if q.im.abs() <= tol {
            workspace.used_flags[i] = true;
            poles.push(AnticausalPole::Real(q.re));
            continue;
        }

        // Pair with closest conjugate root.
        let target_conj = q.conj();
        let mut best_j = None;
        let mut best_dist = f64::INFINITY;
        for j in (i + 1)..n {
            if workspace.used_flags[j] {
                continue;
            }
            let d = (workspace.rhp_roots[j] - target_conj).norm();
            if d < best_dist {
                best_dist = d;
                best_j = Some(j);
            }
        }
        workspace.used_flags[i] = true;
        if let Some(j) = best_j
            && best_dist <= 1e-2 * q.norm().max(1.0)
        {
            workspace.used_flags[j] = true;
            let paired = workspace.rhp_roots[j];
            let sigma = 0.5 * (q.re + paired.re);
            let omega = 0.5 * (q.im.abs() + paired.im.abs());
            poles.push(AnticausalPole::ConjugatePair { sigma, omega });
        } else {
            poles.push(AnticausalPole::ConjugatePair {
                sigma: q.re,
                omega: q.im.abs(),
            });
        }
    }

    poles.sort_by(|a, b| a.sigma().total_cmp(&b.sigma()));
    poles
}

/// Evaluates `C(s) * C(-s)` as an even polynomial in `u = s^2`, adding `scale * result`
/// into `out` (ascending powers of `u`).
fn accumulate_even_squared_poly(c: &[f64], scale: f64, out: &mut [f64]) {
    for (k, &ck) in c.iter().enumerate() {
        if ck == 0.0 {
            continue;
        }
        for (l, &cl) in c.iter().enumerate() {
            if cl == 0.0 || (k + l) % 2 != 0 {
                continue;
            }
            let sign = if l % 2 == 0 { 1.0 } else { -1.0 };
            let r = (k + l) / 2;
            if r < out.len() {
                out[r] += scale * sign * ck * cl;
            }
        }
    }
}

/// Extracts and orders the anticausal regularization poles (`Re(q_j) > 0`) of the
/// rational Tikhonov-regularized zero-phase filter `D(s) = |H(s)|^2 / (|H(s)|^2 + lambda)`
/// where `H(s) = num_s(s) / den_s(s)` (`000617` §2–3).
///
/// Polynomial slices `num_s` and `den_s` are ordered in **ascending** powers of `s`
/// (`c[0] + c[1]*s + ...`). Returned poles are sorted ascending by `Re(q_j) > 0`
/// (slowest-decaying pre-ringing components first).
pub fn extract_anticausal_poles_rational(
    num_s: &[f64],
    den_s: &[f64],
    lambda: f64,
    workspace: &mut SelectiveAllpassWorkspace,
) -> Vec<AnticausalPole> {
    if num_s.is_empty() || den_s.is_empty() || lambda <= 0.0 || !lambda.is_finite() {
        return Vec::new();
    }

    let deg_u = (num_s.len().saturating_sub(1)).max(den_s.len().saturating_sub(1));
    workspace.even_poly.clear();
    workspace.even_poly.resize(deg_u + 1, 0.0);

    accumulate_even_squared_poly(num_s, 1.0, &mut workspace.even_poly);
    accumulate_even_squared_poly(den_s, lambda, &mut workspace.even_poly);

    let max_c = workspace
        .even_poly
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    if max_c <= 0.0 {
        return Vec::new();
    }

    // Solve Q_even(u) = 0 in u = s^2 using pre-allocated workspace.
    let c_even: Vec<Complex64> = workspace
        .even_poly
        .iter()
        .map(|&v| Complex64::new(v, 0.0))
        .collect();
    solve_polynomial_roots(&c_even, workspace);

    workspace.rhp_roots.clear();
    for i in 0..workspace.roots.len() {
        let u = workspace.roots[i];
        let mut q = u.sqrt();
        if q.re < 0.0 {
            q = -q;
        }
        if q.re > 1e-12 * q.norm().max(1.0) {
            workspace.rhp_roots.push(q);
        }
    }

    group_rhp_roots_into_poles(workspace)
}

/// Evaluates the phase-modified regularized filter `D_tilde(j*omega) = D(j*omega) * A(j*omega)`
/// (`000617` Eq. 13) using explicit analytical pole-zero cancellation (`000617` §3)
/// so reflected anticausal poles are replaced by squared causal poles `(s + q_j)^2`
/// without floating-point division cancellation artefacts.
///
/// Evaluates into `out` (truncated to `freqs_hz.len().min(out.len())`).
pub fn evaluate_regularized_rational_with_allpass(
    num_s: &[f64],
    den_s: &[f64],
    lambda: f64,
    all_poles: &[AnticausalPole],
    reflected_poles: &[AnticausalPole],
    freqs_hz: &[f64],
    out: &mut [Complex64],
) {
    let n = freqs_hz.len().min(out.len());
    if n == 0 || num_s.is_empty() || den_s.is_empty() {
        return;
    }

    // Build Q_even(u) = B(s)B(-s) + lambda * P(s)P(-s) to obtain exact leading coefficient c_d.
    let deg_u = (num_s.len().saturating_sub(1)).max(den_s.len().saturating_sub(1));
    let mut q_even = vec![0.0_f64; deg_u + 1];
    accumulate_even_squared_poly(num_s, 1.0, &mut q_even);
    accumulate_even_squared_poly(den_s, lambda, &mut q_even);
    let max_q = q_even.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let mut d_eff = deg_u;
    while d_eff > 0 && q_even[d_eff] == 0.0 {
        d_eff -= 1;
    }
    let _ = max_q;
    let c_lead = q_even[d_eff];
    if c_lead == 0.0 || !c_lead.is_finite() {
        out[..n].fill(Complex64::new(0.0, 0.0));
        return;
    }

    // Identify which poles in `all_poles` are reflected vs unreflected.
    let mut is_reflected = vec![false; all_poles.len()];
    for r_pole in reflected_poles {
        let mut best_idx = None;
        let mut best_dist = f64::INFINITY;
        for (idx, a_pole) in all_poles.iter().enumerate() {
            if is_reflected[idx] || a_pole.order() != r_pole.order() {
                continue;
            }
            let dist = match (*a_pole, *r_pole) {
                (AnticausalPole::Real(s1), AnticausalPole::Real(s2)) => (s1 - s2).abs(),
                (
                    AnticausalPole::ConjugatePair {
                        sigma: s1,
                        omega: w1,
                    },
                    AnticausalPole::ConjugatePair {
                        sigma: s2,
                        omega: w2,
                    },
                ) => (s1 - s2).hypot(w1 - w2),
                _ => f64::INFINITY,
            };
            if dist < best_dist {
                best_dist = dist;
                best_idx = Some(idx);
            }
        }
        if let Some(idx) = best_idx
            && best_dist <= 1e-4 * r_pole.sigma().max(1.0)
        {
            is_reflected[idx] = true;
        }
    }

    for i in 0..n {
        let omega = 2.0 * PI * freqs_hz[i];
        let s = Complex64::new(0.0, omega);

        // Evaluate B(j*omega) -> |B(j*omega)|^2
        let mut b_val = Complex64::new(0.0, 0.0);
        let mut s_pow = Complex64::new(1.0, 0.0);
        for &bk in num_s {
            b_val += s_pow * bk;
            s_pow *= s;
        }
        let num_val = b_val.norm_sqr();

        // Evaluate denominator with explicit pole-zero cancellation:
        // reflected pole q -> (s + q)^2; unreflected pole q -> (s - q)(s + q).
        let mut denom = Complex64::new(c_lead, 0.0);
        for (idx, pole) in all_poles.iter().enumerate() {
            if is_reflected[idx] {
                match *pole {
                    AnticausalPole::Real(sigma) => {
                        let f = s + Complex64::new(sigma, 0.0);
                        denom *= f * f;
                    }
                    AnticausalPole::ConjugatePair { sigma, omega: w0 } => {
                        let f1 = s + Complex64::new(sigma, w0);
                        let f2 = s + Complex64::new(sigma, -w0);
                        let f = f1 * f2;
                        denom *= f * f;
                    }
                }
            } else {
                match *pole {
                    AnticausalPole::Real(sigma) => {
                        let q = Complex64::new(sigma, 0.0);
                        denom *= (s - q) * (s + q);
                    }
                    AnticausalPole::ConjugatePair { sigma, omega: w0 } => {
                        let q = Complex64::new(sigma, w0);
                        let qc = Complex64::new(sigma, -w0);
                        denom *= (s - q) * (s + q) * (s - qc) * (s + qc);
                    }
                }
            }
        }

        out[i] = if denom.norm() > 1e-300 {
            Complex64::new(num_val, 0.0) / denom
        } else {
            Complex64::new(0.0, 0.0)
        };
    }
}

/// Solves a small dense symmetric/general linear system `A * x = b` via Gaussian elimination
/// with partial pivoting inside pre-allocated `workspace` buffers.
fn solve_linear_system_in_workspace(dim: usize, workspace: &mut SelectiveAllpassWorkspace) -> bool {
    if dim == 0 {
        return false;
    }
    workspace.ls_sol.resize(dim, 0.0);
    // Augment check: copy ls_atb into ls_sol as RHS and pivot in ls_ata
    for i in 0..dim {
        workspace.ls_sol[i] = workspace.ls_atb[i];
    }

    for col in 0..dim {
        let mut pivot_row = col;
        let mut pivot_val = workspace.ls_ata[col * dim + col].abs();
        for r in (col + 1)..dim {
            let v = workspace.ls_ata[r * dim + col].abs();
            if v > pivot_val {
                pivot_val = v;
                pivot_row = r;
            }
        }
        if pivot_val <= 1e-18 || !pivot_val.is_finite() {
            return false;
        }
        if pivot_row != col {
            for c in col..dim {
                workspace.ls_ata.swap(col * dim + c, pivot_row * dim + c);
            }
            workspace.ls_sol.swap(col, pivot_row);
        }
        let diag = workspace.ls_ata[col * dim + col];
        for r in (col + 1)..dim {
            let factor = workspace.ls_ata[r * dim + col] / diag;
            if factor != 0.0 {
                for c in col..dim {
                    let val = workspace.ls_ata[col * dim + c];
                    workspace.ls_ata[r * dim + c] -= factor * val;
                }
                workspace.ls_sol[r] -= factor * workspace.ls_sol[col];
            }
        }
    }

    for r in (0..dim).rev() {
        let mut sum = workspace.ls_sol[r];
        for c in (r + 1)..dim {
            sum -= workspace.ls_ata[r * dim + c] * workspace.ls_sol[c];
        }
        let diag = workspace.ls_ata[r * dim + r];
        if diag.abs() <= 1e-18 {
            return false;
        }
        workspace.ls_sol[r] = sum / diag;
    }
    true
}

/// Evaluates Chebyshev polynomials `T_0(x)..=T_deg(x)` into `workspace.cheb_t`.
fn eval_chebyshev_basis(x: f64, deg: usize, workspace: &mut SelectiveAllpassWorkspace) {
    workspace.cheb_t.resize(deg + 1, 0.0);
    workspace.cheb_t[0] = 1.0;
    if deg >= 1 {
        workspace.cheb_t[1] = x;
        for k in 2..=deg {
            workspace.cheb_t[k] = 2.0 * x * workspace.cheb_t[k - 1] - workspace.cheb_t[k - 2];
        }
    }
}

/// Converts a Chebyshev series `c_0 + sum_{k=1}^deg a_k T_k(x)` into ascending monomial
/// coefficients in `workspace.den_mono`.
fn chebyshev_to_monomial(a_coeffs: &[f64], workspace: &mut SelectiveAllpassWorkspace) {
    let deg = a_coeffs.len(); // 1 + a_1*T_1 + ... + a_deg*T_deg
    workspace.den_mono.clear();
    workspace.den_mono.resize(deg + 1, 0.0);
    workspace.cheb_prev.clear();
    workspace.cheb_prev.resize(deg + 1, 0.0);
    workspace.cheb_curr.clear();
    workspace.cheb_curr.resize(deg + 1, 0.0);

    // T_0(x) = 1
    workspace.den_mono[0] = 1.0;
    if deg == 0 {
        return;
    }
    workspace.cheb_prev[0] = 1.0;
    // T_1(x) = x
    workspace.cheb_curr[1] = 1.0;
    workspace.den_mono[1] += a_coeffs[0];

    for (k_idx, &ak) in a_coeffs.iter().enumerate().skip(1) {
        let k = k_idx + 1;
        // T_k = 2*x*T_{k-1} - T_{k-2}
        let mut next = vec![0.0_f64; deg + 1];
        for p in 0..k {
            next[p + 1] += 2.0 * workspace.cheb_curr[p];
        }
        for p in 0..=deg {
            next[p] -= workspace.cheb_prev[p];
            workspace.den_mono[p] += ak * next[p];
        }
        workspace.cheb_prev.copy_from_slice(&workspace.cheb_curr);
        workspace.cheb_curr.copy_from_slice(&next);
    }
}

/// Extracts anticausal regularization poles (`Re(q_j) > 0`) from a sampled zero-phase
/// regularized magnitude spectrum `(freqs_hz, mag)` over `[min_freq, max_freq]`.
///
/// Combines a Chebyshev-Möbius rational denominator fit (`|H(omega)|^2` in warped
/// coordinates `x = (omega_0^2 - omega^2) / (omega_0^2 + omega^2)`) with local
/// half-power bandwidth extraction for narrow resonant peaks/notches, returning
/// poles sorted ascending by `Re(q_j) > 0` (slowest-decaying first).
pub fn extract_anticausal_poles_from_spectrum(
    freqs_hz: &[f64],
    mag: &[f64],
    min_freq: f64,
    max_freq: f64,
    workspace: &mut SelectiveAllpassWorkspace,
) -> Vec<AnticausalPole> {
    let n = freqs_hz.len().min(mag.len());
    if n < 4 || max_freq <= min_freq || min_freq <= 0.0 {
        return Vec::new();
    }

    // Check active band variation; flat responses have no regularization poles to reflect.
    let mut mag_min = f64::INFINITY;
    let mut mag_max = 0.0_f64;
    let mut active_count = 0usize;
    for i in 0..n {
        let f = freqs_hz[i];
        let m = mag[i];
        if f >= min_freq && f <= max_freq && f.is_finite() && m.is_finite() && m > 0.0 {
            mag_min = mag_min.min(m);
            mag_max = mag_max.max(m);
            active_count += 1;
        }
    }
    if active_count < 4 || !mag_min.is_finite() || (mag_max - mag_min) <= 1e-3 * mag_max {
        return Vec::new();
    }

    // Build up to 128 log-spaced sample points across [min_freq, max_freq].
    let n_samples = 128usize.min(active_count.max(16));
    workspace.sample_freqs.clear();
    workspace.sample_y.clear();
    let log_min = min_freq.ln();
    let log_max = max_freq.ln();

    let mut pos = 0usize;
    for s_idx in 0..n_samples {
        let t = s_idx as f64 / (n_samples - 1).max(1) as f64;
        let f = (log_min + t * (log_max - log_min)).exp();
        while pos + 1 < n && freqs_hz[pos + 1] < f {
            pos += 1;
        }
        let m = if pos + 1 < n && freqs_hz[pos + 1] > freqs_hz[pos] {
            let alpha = (f - freqs_hz[pos]) / (freqs_hz[pos + 1] - freqs_hz[pos]);
            (mag[pos] + alpha * (mag[pos + 1] - mag[pos])).max(1e-9)
        } else {
            mag[pos].max(1e-9)
        };
        workspace.sample_freqs.push(f);
        workspace.sample_y.push(m * m);
    }

    // Normalize Y to O(1) for numerical stability and find spectral variation centroid.
    let mean_y = workspace.sample_y.iter().sum::<f64>() / n_samples as f64;
    if mean_y <= 0.0 || !mean_y.is_finite() {
        return Vec::new();
    }
    for y in &mut workspace.sample_y {
        *y /= mean_y;
    }

    let mut slope_weight_sum = 0.0_f64;
    let mut log_f_weighted = 0.0_f64;
    for m in 1..n_samples {
        let dy = (workspace.sample_y[m].ln() - workspace.sample_y[m - 1].ln()).abs();
        let f_mid = 0.5 * (workspace.sample_freqs[m] + workspace.sample_freqs[m - 1]);
        slope_weight_sum += dy;
        log_f_weighted += dy * f_mid.ln();
    }
    let f0 = if slope_weight_sum > 1e-6 {
        (log_f_weighted / slope_weight_sum)
            .exp()
            .clamp(min_freq, max_freq)
    } else {
        (min_freq * max_freq).sqrt()
    };
    let omega0 = 2.0 * PI * f0;
    let omega0_sq = omega0 * omega0;

    workspace.sample_x.clear();
    for &f in &workspace.sample_freqs {
        let w = 2.0 * PI * f;
        let w_sq = w * w;
        workspace
            .sample_x
            .push((omega0_sq - w_sq) / (omega0_sq + w_sq));
    }

    let deg = if n_samples >= 32 { 6 } else { 4 };
    let n_unk = 2 * deg + 1; // b_0..=b_deg, a_1..=a_deg
    workspace.sample_weights.clear();
    workspace.sample_weights.resize(n_samples, 1.0);

    for _sk_iter in 0..3 {
        workspace.ls_ata.clear();
        workspace.ls_ata.resize(n_unk * n_unk, 0.0);
        workspace.ls_atb.clear();
        workspace.ls_atb.resize(n_unk, 0.0);
        workspace.ls_row.resize(n_unk, 0.0);

        for m in 0..n_samples {
            let x = workspace.sample_x[m];
            let y = workspace.sample_y[m];
            let wt = workspace.sample_weights[m];
            eval_chebyshev_basis(x, deg, workspace);
            for k in 0..=deg {
                workspace.ls_row[k] = workspace.cheb_t[k];
            }
            for k in 1..=deg {
                workspace.ls_row[deg + k] = -y * workspace.cheb_t[k];
            }
            let wt2 = wt * wt;
            for r in 0..n_unk {
                let row_r = workspace.ls_row[r];
                workspace.ls_atb[r] += wt2 * row_r * y;
                for c in 0..n_unk {
                    workspace.ls_ata[r * n_unk + c] += wt2 * row_r * workspace.ls_row[c];
                }
            }
        }
        // Small Tikhonov ridge for strict positive definiteness.
        for k in 0..=deg {
            workspace.ls_ata[k * n_unk + k] += 1e-11;
        }
        for k in (deg + 1)..n_unk {
            workspace.ls_ata[k * n_unk + k] += 1e-7;
        }

        if !solve_linear_system_in_workspace(n_unk, workspace) {
            break;
        }

        // Update Sanathanan-Koerner denominator weights.
        for m in 0..n_samples {
            let x = workspace.sample_x[m];
            eval_chebyshev_basis(x, deg, workspace);
            let mut den_val = 1.0_f64;
            for k in 1..=deg {
                den_val += workspace.ls_sol[deg + k] * workspace.cheb_t[k];
            }
            workspace.sample_weights[m] = 1.0 / den_val.abs().max(1e-3);
        }
    }

    // Extract roots of 1 + sum a_k T_k(x) in workspace.den_mono.
    let mut a_coeffs = Vec::with_capacity(deg);
    for k in 1..=deg {
        a_coeffs.push(workspace.ls_sol[deg + k]);
    }
    chebyshev_to_monomial(&a_coeffs, workspace);

    let poly_c: Vec<Complex64> = workspace
        .den_mono
        .iter()
        .map(|&v| Complex64::new(v, 0.0))
        .collect();
    solve_polynomial_roots(&poly_c, workspace);

    let max_omega_allowed = 2.0 * PI * (max_freq * 1.5).max(20_000.0);
    let min_sigma_allowed = 2.0 * PI * (min_freq * 0.1).max(0.5);

    workspace.rhp_roots.clear();
    for i in 0..workspace.roots.len() {
        let xr = workspace.roots[i];
        let denom_u = xr + Complex64::new(1.0, 0.0);
        if denom_u.norm() < 1e-6 {
            continue;
        }
        let u = Complex64::new(omega0_sq, 0.0) * (xr - Complex64::new(1.0, 0.0)) / denom_u;
        let mut q = u.sqrt();
        if q.re < 0.0 {
            q = -q;
        }
        if q.re >= min_sigma_allowed
            && q.re >= 0.02 * q.norm()
            && q.norm() <= max_omega_allowed
            && q.re.is_finite()
            && q.im.is_finite()
        {
            workspace.rhp_roots.push(q);
        }
    }

    let mut poles = group_rhp_roots_into_poles(workspace);

    // Augment with local spectral extremum poles for sharp room modes / notches
    // whose half-power bandwidth may be narrower than a global degree-6 rational fit.
    for idx in 1..(n_samples - 1) {
        let y_prev = workspace.sample_y[idx - 1];
        let y_curr = workspace.sample_y[idx];
        let y_next = workspace.sample_y[idx + 1];
        let is_peak = y_curr > y_prev && y_curr > y_next;
        if !is_peak {
            continue;
        }
        let f_peak = workspace.sample_freqs[idx];
        let half_y = 0.5 * y_curr;
        // Find -3 dB left/right crossings
        let mut f_left = workspace.sample_freqs[0];
        for l in (0..idx).rev() {
            if workspace.sample_y[l] <= half_y {
                f_left = workspace.sample_freqs[l];
                break;
            }
        }
        let mut f_right = workspace.sample_freqs[n_samples - 1];
        for r in (idx + 1)..n_samples {
            if workspace.sample_y[r] <= half_y {
                f_right = workspace.sample_freqs[r];
                break;
            }
        }
        let bw_hz = (f_right - f_left).max(1.0);
        if bw_hz < 0.5 * f_peak {
            let sigma = PI * bw_hz;
            let omega = 2.0 * PI * f_peak;
            // Only add if no existing pole is already near this frequency
            let already_present = poles.iter().any(|p| match *p {
                AnticausalPole::Real(_) => false,
                AnticausalPole::ConjugatePair { omega: w, .. } => (w - omega).abs() < 0.15 * omega,
            });
            if !already_present && sigma >= min_sigma_allowed {
                poles.push(AnticausalPole::ConjugatePair { sigma, omega });
            }
        }
    }

    poles.sort_by(|a, b| a.sigma().total_cmp(&b.sigma()));
    poles
}

/// Log-interpolates a piecewise-linear group-delay budget `(freq_hz, max_gd_ms)` at `freq_hz`.
fn interpolate_budget_ms(budget: &[(f64, f64)], freq_hz: f64) -> f64 {
    if budget.is_empty() {
        return f64::INFINITY;
    }
    if budget.len() == 1 || freq_hz <= budget[0].0 {
        return budget[0].1;
    }
    let last = budget.len() - 1;
    if freq_hz >= budget[last].0 {
        return budget[last].1;
    }
    let upper = budget.partition_point(|&(f, _)| f < freq_hz).min(last);
    let lower = upper.saturating_sub(1);
    let (f0, g0) = budget[lower];
    let (f1, g1) = budget[upper];
    if f1 <= f0 || f0 <= 0.0 || f1 <= 0.0 || freq_hz <= 0.0 {
        return g0;
    }
    let t = (freq_hz.ln() - f0.ln()) / (f1.ln() - f0.ln());
    g0 + t * (g1 - g0)
}

/// Selects the largest prefix `J' <= max_poles` of candidate poles (sorted ascending by
/// `Re(q_j)`) whose cumulative excess all-pass group delay remains strictly below
/// `max_group_delay_ms` across all `active_freqs_hz`.
pub fn select_poles_within_budget(
    candidates: &[AnticausalPole],
    max_poles: usize,
    max_group_delay_ms: Option<&[(f64, f64)]>,
    active_freqs_hz: &[f64],
    workspace: &mut SelectiveAllpassWorkspace,
) -> SelectiveAllpassPlan {
    let mut plan = SelectiveAllpassPlan {
        candidate_poles: candidates.to_vec(),
        reflected_poles: Vec::new(),
        reflected_order: 0,
    };

    if max_poles == 0 || candidates.is_empty() {
        return plan;
    }

    let n_active = active_freqs_hz.len();
    workspace.cum_gd_ms.clear();
    workspace.cum_gd_ms.resize(n_active, 0.0);

    if let Some(budget) = max_group_delay_ms {
        workspace.budget_ms.clear();
        workspace.budget_ms.reserve(n_active);
        for &f in active_freqs_hz {
            workspace
                .budget_ms
                .push(interpolate_budget_ms(budget, f).max(0.0));
        }
    }

    for &pole in candidates {
        let next_order = plan.reflected_order + pole.order();
        if next_order > max_poles {
            break;
        }
        if max_group_delay_ms.is_some() && n_active > 0 {
            let mut fits = true;
            for (idx, &f) in active_freqs_hz.iter().enumerate() {
                let candidate_gd = workspace.cum_gd_ms[idx] + pole.group_delay_ms(f);
                if candidate_gd >= workspace.budget_ms[idx] || !candidate_gd.is_finite() {
                    fits = false;
                    break;
                }
            }
            if !fits {
                break;
            }
            for (idx, &f) in active_freqs_hz.iter().enumerate() {
                workspace.cum_gd_ms[idx] += pole.group_delay_ms(f);
            }
        }
        plan.reflected_poles.push(pole);
        plan.reflected_order = next_order;
    }

    plan
}

/// Extracts anticausal regularization poles from `(freqs_hz, mag)`, selects up to
/// `max_poles` bounded by `max_group_delay_ms`, and applies the resulting unit-magnitude
/// all-pass phase modification `A(j*omega)` in-place across `spectrum`.
#[allow(clippy::too_many_arguments)]
pub fn apply_selective_allpass_to_spectrum(
    freqs_hz: &[f64],
    mag: &[f64],
    spectrum: &mut [Complex64],
    min_freq: f64,
    max_freq: f64,
    max_poles: usize,
    max_group_delay_ms: Option<&[(f64, f64)]>,
    workspace: &mut SelectiveAllpassWorkspace,
) -> SelectiveAllpassPlan {
    let candidates =
        extract_anticausal_poles_from_spectrum(freqs_hz, mag, min_freq, max_freq, workspace);

    workspace.active_freqs.clear();
    for &f in freqs_hz {
        if f >= min_freq && f <= max_freq && f > 0.0 {
            workspace.active_freqs.push(f);
        }
    }
    let active_owned = std::mem::take(&mut workspace.active_freqs);
    let plan = select_poles_within_budget(
        &candidates,
        max_poles,
        max_group_delay_ms,
        &active_owned,
        workspace,
    );
    workspace.active_freqs = active_owned;

    plan.apply_to_spectrum(freqs_hz, spectrum);
    plan
}

/// Applies selective all-pass pre-ringing suppression directly to a time-domain impulse
/// response `ir` when `suppress_pre_ringing` is invoked outside [`super::FirDesignContext`].
pub(super) fn suppress_ir_selective_allpass(
    ir: &mut [f64],
    sample_rate: f64,
    max_poles: usize,
    max_group_delay_ms: Option<&[(f64, f64)]>,
) {
    if ir.is_empty() || sample_rate <= 0.0 || max_poles == 0 {
        return;
    }
    let mut ws = SelectiveAllpassWorkspace::new();
    let fft_len = (ir.len() * 2).next_power_of_two().max(4096);
    let n_bins = fft_len / 2 + 1;

    ws.ir_complex.resize(fft_len, Complex64::new(0.0, 0.0));
    ws.ir_complex.fill(Complex64::new(0.0, 0.0));

    // Align main tap at index 0 so the zero-phase / anticausal decomposition matches FFT t = 0.
    let main_idx = ir
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
        .map(|(i, _)| i)
        .unwrap_or(0);
    for (i, &v) in ir.iter().enumerate() {
        let shifted = if i >= main_idx {
            i - main_idx
        } else {
            fft_len - (main_idx - i)
        };
        ws.ir_complex[shifted] = Complex64::new(v, 0.0);
    }

    let planner = ws.ensure_planner();
    let fft = planner.plan_fft_forward(fft_len);
    fft.process(&mut ws.ir_complex[..fft_len]);

    ws.ir_freqs.resize(n_bins, 0.0);
    ws.ir_mag.resize(n_bins, 0.0);
    let df = sample_rate / fft_len as f64;
    for i in 0..n_bins {
        ws.ir_freqs[i] = i as f64 * df;
        ws.ir_mag[i] = ws.ir_complex[i].norm();
    }

    let min_freq = 20.0_f64.max(df);
    let max_freq = (sample_rate * 0.45).min(20_000.0).max(min_freq * 2.0);
    let ir_freqs = std::mem::take(&mut ws.ir_freqs);
    let ir_mag = std::mem::take(&mut ws.ir_mag);
    let mut spectrum = std::mem::take(&mut ws.ir_complex);

    apply_selective_allpass_to_spectrum(
        &ir_freqs,
        &ir_mag,
        &mut spectrum[..n_bins],
        min_freq,
        max_freq,
        max_poles,
        max_group_delay_ms,
        &mut ws,
    );

    // Enforce Hermitian symmetry before IFFT.
    for i in 1..(fft_len / 2) {
        spectrum[fft_len - i] = spectrum[i].conj();
    }
    if fft_len.is_multiple_of(2) {
        spectrum[n_bins - 1] = Complex64::new(spectrum[n_bins - 1].re, 0.0);
    }

    let ifft = ws.ensure_planner().plan_fft_inverse(fft_len);
    ifft.process(&mut spectrum[..fft_len]);

    let inv_n = 1.0 / fft_len as f64;
    for (i, dst) in ir.iter_mut().enumerate() {
        let shifted = if i >= main_idx {
            i - main_idx
        } else {
            fft_len - (main_idx - i)
        };
        *dst = spectrum[shifted].re * inv_n;
    }

    ws.ir_freqs = ir_freqs;
    ws.ir_mag = ir_mag;
    ws.ir_complex = spectrum;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Constructs a continuous-time `order`-th order Butterworth high-pass transfer
    /// function `H(s) = s^order / P_order(s)` with cut-on `fc_hz`, in ascending powers of `s`.
    fn butterworth_highpass_poly(order: usize, fc_hz: f64) -> (Vec<f64>, Vec<f64>) {
        let wc = 2.0 * PI * fc_hz;
        let mut num = vec![0.0_f64; order + 1];
        num[order] = 1.0;

        // P_n(s) = prod_{k=1}^n (s - s_k) where s_k = wc * exp(j * pi * (2k + n - 1) / (2n))
        let mut den = vec![Complex64::new(1.0, 0.0)];
        for k in 1..=order {
            let theta = PI * ((2 * k + order - 1) as f64) / ((2 * order) as f64);
            let sk = Complex64::from_polar(wc, theta);
            let mut next = vec![Complex64::new(0.0, 0.0); den.len() + 1];
            for (idx, &c) in den.iter().enumerate() {
                next[idx] -= c * sk;
                next[idx + 1] += c;
            }
            den = next;
        }
        let den_real: Vec<f64> = den.into_iter().map(|c| c.re).collect();
        (num, den_real)
    }

    /// Evaluates bilateral impulse response of a continuous-time spectrum `H(j*omega)`
    /// centered at `fft_len / 2`.
    fn spectrum_to_bilateral_ir(pos_bins: &[Complex64], fft_len: usize) -> Vec<f64> {
        let mut planner = FftPlanner::<f64>::new();
        let ifft = planner.plan_fft_inverse(fft_len);
        let mut buf = vec![Complex64::new(0.0, 0.0); fft_len];
        let n_bins = fft_len / 2 + 1;
        buf[..n_bins].copy_from_slice(&pos_bins[..n_bins]);
        for i in 1..(fft_len / 2) {
            buf[fft_len - i] = buf[i].conj();
        }
        buf[n_bins - 1] = Complex64::new(buf[n_bins - 1].re, 0.0);
        ifft.process(&mut buf);
        let mut ir: Vec<f64> = buf.iter().map(|c| c.re / fft_len as f64).collect();
        ir.rotate_right(fft_len / 2);
        ir
    }

    #[test]
    fn annex_b_gmax_20db_highpass_prototype_aer_and_magnitude() {
        // 5th-order Butterworth high-pass prototype at fc = 200 Hz, G_max = 20 dB:
        // g_max = 10^(20/20) = 10 => lambda = 1 / (4 * g_max^2) = 0.0025.
        let order = 5usize;
        let fc_hz = 200.0;
        let g_max_linear = 10.0_f64.powf(20.0 / 20.0);
        let lambda = 1.0 / (4.0 * g_max_linear * g_max_linear);
        let (num_s, den_s) = butterworth_highpass_poly(order, fc_hz);

        let mut ws = SelectiveAllpassWorkspace::new();
        let poles = extract_anticausal_poles_rational(&num_s, &den_s, lambda, &mut ws);

        let total_order: usize = poles.iter().map(|p| p.order()).sum();
        assert_eq!(
            total_order, order,
            "5th-order regularized HP must yield 5 anticausal poles"
        );
        // Verify poles are sorted ascending by Re(q) > 0.
        for w in poles.windows(2) {
            assert!(w[0].sigma() <= w[1].sigma() + 1e-12);
            assert!(w[0].sigma() > 0.0);
        }

        let sample_rate = 48_000.0;
        let fft_len = 65_536usize;
        let n_bins = fft_len / 2 + 1;
        let df = sample_rate / fft_len as f64;
        let freqs: Vec<f64> = (0..n_bins).map(|i| i as f64 * df).collect();

        // Zero-phase baseline (J = 0)
        let mut d_zp = vec![Complex64::new(0.0, 0.0); n_bins];
        evaluate_regularized_rational_with_allpass(
            &num_s,
            &den_s,
            lambda,
            &poles,
            &[],
            &freqs,
            &mut d_zp,
        );

        // Reflect J >= 5 poles (here J = 5).
        let plan = select_poles_within_budget(&poles, 5, None, &freqs, &mut ws);
        assert_eq!(plan.reflected_order, 5);

        let mut d_apf = vec![Complex64::new(0.0, 0.0); n_bins];
        evaluate_regularized_rational_with_allpass(
            &num_s,
            &den_s,
            lambda,
            &poles,
            &plan.reflected_poles,
            &freqs,
            &mut d_apf,
        );

        // 1. Magnitude deviation across [20 Hz, 20000 Hz] must be <= 0.05 dB.
        let mut max_mag_dev_db = 0.0_f64;
        for (i, &f) in freqs.iter().enumerate() {
            if (20.0..=20_000.0).contains(&f) {
                let db_zp = 20.0 * d_zp[i].norm().log10();
                let db_apf = 20.0 * d_apf[i].norm().log10();
                max_mag_dev_db = max_mag_dev_db.max((db_zp - db_apf).abs());
            }
        }
        assert!(
            max_mag_dev_db <= 0.05,
            "magnitude deviation {max_mag_dev_db:.6} dB exceeds 0.05 dB"
        );

        // 2. Remove the frequency-independent feedthrough D(inf) = 1/(1 + lambda)
        //    (equivalently evaluate the strictly-proper ringing transient D(s) - D(inf),
        //     smoothed at Nyquist) so AER measures the true continuous-time transient
        //    without a Nyquist Dirac spike.
        let d_inf = 1.0 / (1.0 + lambda);
        let mut d_zp_prop = vec![Complex64::new(0.0, 0.0); n_bins];
        let mut d_apf_prop = vec![Complex64::new(0.0, 0.0); n_bins];
        for (i, &f) in freqs.iter().enumerate() {
            // Apply zero-phase complementary low-pass factor only to the subtracted constant?
            // Even cleaner: D(s) - D_inf * A(s) has strictly proper decay on both sides,
            // and for D(inf) subtracted before APF, D_prop(s) = D(s) - D_inf has AER = 50%,
            // while (D(s) - D_inf) * A(s) reflects all poles while keeping O(1/s^2) decay!
            let rolloff = if f > 18_000.0 {
                let t = ((f - 18_000.0) / 6_000.0).clamp(0.0, 1.0);
                0.5 * (1.0 + (PI * t).cos())
            } else {
                1.0
            };
            let a_val = plan.eval_allpass(f);
            d_zp_prop[i] = (d_zp[i] - Complex64::new(d_inf, 0.0)) * rolloff;
            d_apf_prop[i] = (d_apf[i] - Complex64::new(d_inf, 0.0) * a_val) * rolloff;
        }

        let ir_zp = spectrum_to_bilateral_ir(&d_zp_prop, fft_len);
        let ir_apf = spectrum_to_bilateral_ir(&d_apf_prop, fft_len);

        let aer_zp = compute_anticausal_energy_ratio(&ir_zp, fft_len / 2);
        let aer_apf = compute_anticausal_energy_ratio(&ir_apf, fft_len / 2);

        assert!(
            (aer_zp - 0.5).abs() < 0.02,
            "zero-phase AER should be ~50%, got {:.2}%",
            aer_zp * 100.0
        );
        assert!(
            aer_apf <= 0.01,
            "selective allpass (J=5) AER must be <= 1.0%, got {:.4}%",
            aer_apf * 100.0
        );
    }

    #[test]
    fn group_delay_budget_caps_selected_pole_order_strictly() {
        let (num_s, den_s) = butterworth_highpass_poly(5, 200.0);
        let lambda = 1.0 / (4.0 * 100.0); // G_max = 20 dB
        let mut ws = SelectiveAllpassWorkspace::new();
        let poles = extract_anticausal_poles_rational(&num_s, &den_s, lambda, &mut ws);

        let active_freqs: Vec<f64> = (20..=2000).step_by(10).map(|f| f as f64).collect();
        let full_plan = select_poles_within_budget(&poles, 5, None, &active_freqs, &mut ws);
        let full_peak_gd = active_freqs
            .iter()
            .map(|&f| full_plan.group_delay_ms(f))
            .fold(0.0_f64, f64::max);
        assert!(full_peak_gd > 1.0);

        // Supply a tighter budget equal to 65% of the full 5-pole peak group delay.
        let tight_cap_ms = full_peak_gd * 0.65;
        let budget = vec![(20.0, tight_cap_ms), (20_000.0, tight_cap_ms)];
        let bounded_plan =
            select_poles_within_budget(&poles, 5, Some(&budget), &active_freqs, &mut ws);

        assert!(
            bounded_plan.reflected_order < 5 && bounded_plan.reflected_order >= 2,
            "expected partial reflection within tight budget, got J'={}",
            bounded_plan.reflected_order
        );
        for &f in &active_freqs {
            let gd = bounded_plan.group_delay_ms(f);
            assert!(
                gd < tight_cap_ms,
                "excess group delay {gd:.4} ms at {f} Hz must be strictly < {tight_cap_ms:.4} ms"
            );
        }
    }
}
