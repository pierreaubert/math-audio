//! Exact time-domain adjoint IIR filtering and associative-scan LTV recurrences.
//!
//! Unlike frequency-sampling IIR differentiation (which wraps impulse tails
//! modulo `nfft` or requires $\gamma$-damping), time-domain reverse-mode
//! adjoints compute exact machine-precision gradients with zero circular
//! time-aliasing, exact initial/final state gradients for streaming chunks,
//! and $O(N \cdot K)$ complexity.
//!
//! Includes:
//! - [`biquad_forward_tdf2`] / [`biquad_backward_tdf2`]: exact transposed
//!   Direct Form II biquad forward & reverse-mode adjoint.
//! - [`sos_forward_tdf2`] / [`sos_backward_tdf2`]: cascaded second-order
//!   sections with exact per-section coefficient and state gradients.
//! - [`ltv_one_pole_forward`] / [`ltv_one_pole_backward`]: Blelloch parallel
//!   associative prefix scan for time-varying 1st-order affine recurrences
//!   $s[n] = a[n] s[n-1] + b[n]$ (envelope followers, dynamic EQs, phasers).

use crate::module::Scalar;

/// Normalized biquad coefficients (`a0 = 1`):
/// `y[n] = b0*x[n] + b1*x[n-1] + b2*x[n-2] - a1*y[n-1] - a2*y[n-2]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiquadCoeffs<T: Scalar> {
    /// Feedforward coefficients `[b0, b1, b2]`.
    pub b: [T; 3],
    /// Feedback coefficients `[a1, a2]` (with implicit `a0 = 1`).
    pub a: [T; 2],
}

/// Exact reverse-mode gradients for a single TDF-II biquad section.
#[derive(Debug, Clone, PartialEq)]
pub struct BiquadGrads<T: Scalar> {
    /// Gradient w.r.t. input sequence `x`.
    pub grad_x: Vec<T>,
    /// Gradient w.r.t. `[b0, b1, b2]`.
    pub grad_b: [T; 3],
    /// Gradient w.r.t. `[a1, a2]`.
    pub grad_a: [T; 2],
    /// Gradient w.r.t. initial state `[s1_init, s2_init]`.
    pub grad_init_state: [T; 2],
}

/// Forward pass of a Transposed Direct Form II biquad filter.
///
/// Returns `(y, final_state)`.
#[must_use]
pub fn biquad_forward_tdf2<T: Scalar>(
    x: &[T],
    coeffs: BiquadCoeffs<T>,
    init_state: [T; 2],
) -> (Vec<T>, [T; 2]) {
    let mut y = Vec::with_capacity(x.len());
    let mut s1 = init_state[0];
    let mut s2 = init_state[1];
    let [b0, b1, b2] = coeffs.b;
    let [a1, a2] = coeffs.a;

    for &xn in x {
        let yn = b0 * xn + s1;
        s1 = b1 * xn - a1 * yn + s2;
        s2 = b2 * xn - a2 * yn;
        y.push(yn);
    }

    (y, [s1, s2])
}

/// Exact reverse-mode adjoint of [`biquad_forward_tdf2`].
///
/// Given input `x`, forward output `y`, upstream output gradient `grad_y`,
/// and upstream final-state gradient `grad_final_state`, computes exact
/// gradients w.r.t. `x`, `coeffs.b`, `coeffs.a`, and `init_state` in $O(N)$.
///
/// # Panics
///
/// Panics if `x.len() != y.len()` or `x.len() != grad_y.len()`.
#[must_use]
pub fn biquad_backward_tdf2<T: Scalar>(
    x: &[T],
    y: &[T],
    grad_y: &[T],
    coeffs: BiquadCoeffs<T>,
    grad_final_state: [T; 2],
) -> BiquadGrads<T> {
    assert_eq!(
        x.len(),
        y.len(),
        "biquad_backward_tdf2: x/y length mismatch"
    );
    assert_eq!(
        x.len(),
        grad_y.len(),
        "biquad_backward_tdf2: x/grad_y length mismatch"
    );

    let n = x.len();
    let mut grad_x = vec![T::zero(); n];
    let mut grad_b = [T::zero(); 3];
    let mut grad_a = [T::zero(); 2];

    let [b0, b1, b2] = coeffs.b;
    let [a1, a2] = coeffs.a;
    let mut lam1 = grad_final_state[0];
    let mut lam2 = grad_final_state[1];

    for i in (0..n).rev() {
        let xi = x[i];
        let yi = y[i];
        let y_bar = grad_y[i] - a1 * lam1 - a2 * lam2;

        grad_x[i] = b0 * y_bar + b1 * lam1 + b2 * lam2;
        grad_b[0] += y_bar * xi;
        grad_b[1] += lam1 * xi;
        grad_b[2] += lam2 * xi;
        grad_a[0] -= lam1 * yi;
        grad_a[1] -= lam2 * yi;

        let next_lam2 = lam1;
        lam1 = y_bar;
        lam2 = next_lam2;
    }

    BiquadGrads {
        grad_x,
        grad_b,
        grad_a,
        grad_init_state: [lam1, lam2],
    }
}

/// Forward pass of a cascade of `K` TDF-II second-order sections.
///
/// Returns `(stage_outputs, final_states)` where `stage_outputs[k]` is the
/// output of section `k` (so `stage_outputs.last()` is the cascade output).
///
/// # Panics
///
/// Panics if `sections.len() != init_states.len()`.
#[must_use]
pub fn sos_forward_tdf2<T: Scalar>(
    x: &[T],
    sections: &[BiquadCoeffs<T>],
    init_states: &[[T; 2]],
) -> (Vec<Vec<T>>, Vec<[T; 2]>) {
    assert_eq!(
        sections.len(),
        init_states.len(),
        "sos_forward_tdf2: sections/init_states length mismatch"
    );
    let mut stage_outputs = Vec::with_capacity(sections.len());
    let mut final_states = Vec::with_capacity(sections.len());
    let mut current: &[T] = x;

    for (coeffs, &state) in sections.iter().zip(init_states.iter()) {
        let (y, st) = biquad_forward_tdf2(current, *coeffs, state);
        stage_outputs.push(y);
        final_states.push(st);
        current = stage_outputs.last().expect("just pushed");
    }

    (stage_outputs, final_states)
}

/// Exact reverse-mode gradients for a cascade of `K` TDF-II second-order sections.
#[derive(Debug, Clone, PartialEq)]
pub struct SosGrads<T: Scalar> {
    /// Gradient w.r.t. cascade input `x`.
    pub grad_x: Vec<T>,
    /// Per-section `[b0, b1, b2]` gradients.
    pub grad_b: Vec<[T; 3]>,
    /// Per-section `[a1, a2]` gradients.
    pub grad_a: Vec<[T; 2]>,
    /// Per-section initial-state gradients.
    pub grad_init_states: Vec<[T; 2]>,
}

/// Exact reverse-mode adjoint of [`sos_forward_tdf2`].
///
/// # Panics
///
/// Panics if `sections.len() != stage_outputs.len()`,
/// `sections.len() != grad_final_states.len()`, or `x.len() != grad_y.len()`.
#[must_use]
pub fn sos_backward_tdf2<T: Scalar>(
    x: &[T],
    stage_outputs: &[Vec<T>],
    grad_y: &[T],
    sections: &[BiquadCoeffs<T>],
    grad_final_states: &[[T; 2]],
) -> SosGrads<T> {
    let k = sections.len();
    assert_eq!(k, stage_outputs.len());
    assert_eq!(k, grad_final_states.len());
    assert_eq!(
        x.len(),
        grad_y.len(),
        "sos_backward_tdf2: x/grad_y length mismatch"
    );

    if k == 0 {
        return SosGrads {
            grad_x: grad_y.to_vec(),
            grad_b: Vec::new(),
            grad_a: Vec::new(),
            grad_init_states: Vec::new(),
        };
    }

    let mut grad_b = vec![[T::zero(); 3]; k];
    let mut grad_a = vec![[T::zero(); 2]; k];
    let mut grad_init_states = vec![[T::zero(); 2]; k];
    let mut upstream = grad_y.to_vec();

    for idx in (0..k).rev() {
        let stage_in: &[T] = if idx == 0 { x } else { &stage_outputs[idx - 1] };
        let g = biquad_backward_tdf2(
            stage_in,
            &stage_outputs[idx],
            &upstream,
            sections[idx],
            grad_final_states[idx],
        );
        grad_b[idx] = g.grad_b;
        grad_a[idx] = g.grad_a;
        grad_init_states[idx] = g.grad_init_state;
        upstream = g.grad_x;
    }

    SosGrads {
        grad_x: upstream,
        grad_b,
        grad_a,
        grad_init_states,
    }
}

/// In-place inclusive Blelloch-style associative prefix scan for affine maps
/// `(a_2, b_2) o (a_1, b_1) = (a_2 * a_1, a_2 * b_1 + b_2)`.
///
/// Depth is $O(\log N)$ with exact associativity, matching the parallel-scan
/// formulation of Yu & Fazekas (2024–2026) for time-varying linear recurrences.
fn affine_prefix_scan_in_place<T: Scalar>(elems: &mut Vec<(T, T)>) {
    let n = elems.len();
    if n <= 1 {
        return;
    }
    let m = n.next_power_of_two();
    let orig_len = n;
    elems.resize(m, (T::one(), T::zero()));

    // Up-sweep (reduce) phase.
    let mut stride = 1;
    while stride < m {
        let step = stride << 1;
        let mut i = step - 1;
        while i < m {
            let (a1, b1) = elems[i - stride];
            let (a2, b2) = elems[i];
            elems[i] = (a2 * a1, a2 * b1 + b2);
            i += step;
        }
        stride = step;
    }

    // Save total product before down-sweep for inclusive conversion.
    let total = elems[m - 1];
    elems[m - 1] = (T::one(), T::zero());

    // Down-sweep phase (produces exclusive scan).
    let mut stride = m >> 1;
    while stride >= 1 {
        let step = stride << 1;
        let mut i = step - 1;
        while i < m {
            let left = elems[i - stride];
            let right = elems[i];
            elems[i - stride] = right;
            // right o left
            elems[i] = (left.0 * right.0, left.0 * right.1 + left.1);
            i += step;
        }
        stride >>= 1;
    }

    // Shift left by 1 and append `total` to turn exclusive scan into inclusive scan.
    for i in 0..(m - 1) {
        elems[i] = elems[i + 1];
    }
    elems[m - 1] = total;
    elems.truncate(orig_len);
}

/// Forward pass of a time-varying 1st-order affine recurrence
/// `s[n] = a[n] * s[n-1] + b[n]` (with `s[-1] = s0`), evaluated via an
/// `O(log N)`-depth associative Blelloch prefix scan.
///
/// # Panics
///
/// Panics if `a.len() != b.len()`.
#[must_use]
pub fn ltv_one_pole_forward<T: Scalar>(a: &[T], b: &[T], s0: T) -> Vec<T> {
    assert_eq!(
        a.len(),
        b.len(),
        "ltv_one_pole_forward: a/b length mismatch"
    );
    let n = a.len();
    if n == 0 {
        return Vec::new();
    }
    let mut scan: Vec<(T, T)> = a.iter().copied().zip(b.iter().copied()).collect();
    affine_prefix_scan_in_place(&mut scan);
    scan.into_iter().map(|(ak, bk)| ak * s0 + bk).collect()
}

/// Exact reverse-mode gradients for [`ltv_one_pole_forward`].
#[derive(Debug, Clone, PartialEq)]
pub struct LtvOnePoleGrads<T: Scalar> {
    /// Gradient w.r.t. time-varying feedback coefficients `a[n]`.
    pub grad_a: Vec<T>,
    /// Gradient w.r.t. time-varying input sequence `b[n]`.
    pub grad_b: Vec<T>,
    /// Gradient w.r.t. initial state `s0`.
    pub grad_s0: T,
}

/// Exact reverse-mode adjoint of [`ltv_one_pole_forward`] via time-reversed
/// associative Blelloch prefix scan.
///
/// # Panics
///
/// Panics if `a.len()`, `s.len()`, and `grad_s.len()` do not all match.
#[must_use]
pub fn ltv_one_pole_backward<T: Scalar>(
    a: &[T],
    s: &[T],
    s0: T,
    grad_s: &[T],
) -> LtvOnePoleGrads<T> {
    let n = a.len();
    assert_eq!(n, s.len(), "ltv_one_pole_backward: a/s length mismatch");
    assert_eq!(
        n,
        grad_s.len(),
        "ltv_one_pole_backward: a/grad_s length mismatch"
    );
    if n == 0 {
        return LtvOnePoleGrads {
            grad_a: Vec::new(),
            grad_b: Vec::new(),
            grad_s0: T::zero(),
        };
    }

    // Adjoint recurrence in reversed index k = n - 1 - t:
    // lam[t] = a[t + 1] * lam[t + 1] + grad_s[t], with lam[n] = 0.
    let mut rev_scan: Vec<(T, T)> = Vec::with_capacity(n);
    for k in 0..n {
        let t = n - 1 - k;
        let coeff = if t + 1 < n { a[t + 1] } else { T::zero() };
        rev_scan.push((coeff, grad_s[t]));
    }
    affine_prefix_scan_in_place(&mut rev_scan);

    let mut grad_b = vec![T::zero(); n];
    let mut grad_a = vec![T::zero(); n];
    for t in 0..n {
        let lam_t = rev_scan[n - 1 - t].1;
        grad_b[t] = lam_t;
        let s_prev = if t == 0 { s0 } else { s[t - 1] };
        grad_a[t] = lam_t * s_prev;
    }
    let grad_s0 = a[0] * grad_b[0];

    LtvOnePoleGrads {
        grad_a,
        grad_b,
        grad_s0,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BiquadCoeffs, biquad_backward_tdf2, biquad_forward_tdf2, ltv_one_pole_backward,
        ltv_one_pole_forward, sos_backward_tdf2, sos_forward_tdf2,
    };

    #[test]
    fn biquad_tdf2_adjoint_matches_finite_difference() {
        let x = vec![0.3, -0.7, 0.5, 0.9, -0.2, 0.1, -0.4, 0.6];
        let coeffs = BiquadCoeffs {
            b: [0.25, 0.5, 0.25],
            a: [-0.45, 0.2],
        };
        let init_state = [0.12, -0.08];
        let weights = vec![1.0, -0.5, 0.8, -0.3, 0.4, 0.7, -0.9, 0.2];
        let final_state_weights = [0.3, -0.6];

        let loss = |xv: &[f64], c: BiquadCoeffs<f64>, st: [f64; 2]| -> f64 {
            let (y, fst) = biquad_forward_tdf2(xv, c, st);
            let mut l = 0.0;
            for (yi, wi) in y.iter().zip(weights.iter()) {
                l += yi * wi;
            }
            l + fst[0] * final_state_weights[0] + fst[1] * final_state_weights[1]
        };

        let (y, _) = biquad_forward_tdf2(&x, coeffs, init_state);
        let grads = biquad_backward_tdf2(&x, &y, &weights, coeffs, final_state_weights);
        let eps = 1e-6;

        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let fd = (loss(&xp, coeffs, init_state) - loss(&xm, coeffs, init_state)) / (2.0 * eps);
            assert!((grads.grad_x[i] - fd).abs() < 1e-8);
        }

        for k in 0..3 {
            let mut cp = coeffs;
            let mut cm = coeffs;
            cp.b[k] += eps;
            cm.b[k] -= eps;
            let fd = (loss(&x, cp, init_state) - loss(&x, cm, init_state)) / (2.0 * eps);
            assert!((grads.grad_b[k] - fd).abs() < 1e-8);
        }

        for k in 0..2 {
            let mut cp = coeffs;
            let mut cm = coeffs;
            cp.a[k] += eps;
            cm.a[k] -= eps;
            let fd = (loss(&x, cp, init_state) - loss(&x, cm, init_state)) / (2.0 * eps);
            assert!((grads.grad_a[k] - fd).abs() < 1e-8);
        }

        for k in 0..2 {
            let mut sp = init_state;
            let mut sm = init_state;
            sp[k] += eps;
            sm[k] -= eps;
            let fd = (loss(&x, coeffs, sp) - loss(&x, coeffs, sm)) / (2.0 * eps);
            assert!((grads.grad_init_state[k] - fd).abs() < 1e-8);
        }
    }

    #[test]
    fn sos_cascade_adjoint_matches_finite_difference() {
        let x = vec![0.5, -0.3, 0.2, 0.8, -0.6, 0.1];
        let sections = vec![
            BiquadCoeffs {
                b: [0.3, 0.4, 0.1],
                a: [-0.3, 0.15],
            },
            BiquadCoeffs {
                b: [0.8, -0.2, 0.05],
                a: [0.25, 0.1],
            },
        ];
        let init_states = vec![[0.05, -0.02], [-0.03, 0.04]];
        let grad_y = vec![0.4, -0.7, 0.2, 0.9, -0.1, 0.5];
        let grad_final = vec![[0.0, 0.0], [0.0, 0.0]];

        let (outs, _) = sos_forward_tdf2(&x, &sections, &init_states);
        let grads = sos_backward_tdf2(&x, &outs, &grad_y, &sections, &grad_final);

        let loss = |secs: &[BiquadCoeffs<f64>]| -> f64 {
            let (ys, _) = sos_forward_tdf2(&x, secs, &init_states);
            ys.last()
                .expect("non-empty")
                .iter()
                .zip(grad_y.iter())
                .map(|(a, b)| a * b)
                .sum()
        };

        let eps = 1e-7;
        for s_idx in 0..sections.len() {
            for k in 0..3 {
                let mut sp = sections.clone();
                let mut sm = sections.clone();
                sp[s_idx].b[k] += eps;
                sm[s_idx].b[k] -= eps;
                let fd = (loss(&sp) - loss(&sm)) / (2.0 * eps);
                assert!((grads.grad_b[s_idx][k] - fd).abs() < 1e-8);
            }
            for k in 0..2 {
                let mut sp = sections.clone();
                let mut sm = sections.clone();
                sp[s_idx].a[k] += eps;
                sm[s_idx].a[k] -= eps;
                let fd = (loss(&sp) - loss(&sm)) / (2.0 * eps);
                assert!((grads.grad_a[s_idx][k] - fd).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn ltv_one_pole_scan_forward_and_backward_match_reference() {
        // Non-power-of-two length to test padding & truncation.
        let a = vec![0.9, 0.7, 0.85, 0.5, 0.95, 0.6, 0.8, 0.4, 0.75, 0.65, 0.55];
        let b = vec![0.1, -0.3, 0.4, 0.2, -0.5, 0.6, -0.1, 0.3, 0.25, -0.2, 0.15];
        let s0 = 0.25_f64;

        let s_scan = ltv_one_pole_forward(&a, &b, s0);
        // Compare against sequential reference.
        let mut s_ref = Vec::with_capacity(a.len());
        let mut prev = s0;
        for i in 0..a.len() {
            let cur = a[i] * prev + b[i];
            s_ref.push(cur);
            prev = cur;
        }
        for (got, expected) in s_scan.iter().zip(s_ref.iter()) {
            assert!((got - expected).abs() < 1e-13);
        }

        let upstream: Vec<f64> = (0..a.len())
            .map(|i| (f64::from(u32::try_from(i).expect("small")) * 0.37).sin())
            .collect();
        let grads = ltv_one_pole_backward(&a, &s_scan, s0, &upstream);

        let loss = |av: &[f64], bv: &[f64], init: f64| -> f64 {
            ltv_one_pole_forward(av, bv, init)
                .iter()
                .zip(upstream.iter())
                .map(|(si, gi)| si * gi)
                .sum()
        };

        let eps = 1e-7;
        for i in 0..a.len() {
            let mut ap = a.clone();
            let mut am = a.clone();
            ap[i] += eps;
            am[i] -= eps;
            let fd_a = (loss(&ap, &b, s0) - loss(&am, &b, s0)) / (2.0 * eps);
            assert!((grads.grad_a[i] - fd_a).abs() < 1e-8);

            let mut bp = b.clone();
            let mut bm = b.clone();
            bp[i] += eps;
            bm[i] -= eps;
            let fd_b = (loss(&a, &bp, s0) - loss(&a, &bm, s0)) / (2.0 * eps);
            assert!((grads.grad_b[i] - fd_b).abs() < 1e-8);
        }
        let fd_s0 = (loss(&a, &b, s0 + eps) - loss(&a, &b, s0 - eps)) / (2.0 * eps);
        assert!((grads.grad_s0 - fd_s0).abs() < 1e-8);
    }
}
