use super::status::cobylb;
use super::stop_criteria::StopCriteria;
use crate::cobyla::CobylaTermination;
use crate::error::{DEError, Result};

/// Result of a [`cobyla_native`] run.
#[derive(Debug, Clone)]
#[allow(dead_code)] // max_violation and feasible are inspected by external callers
pub struct NativeReport {
    pub x: Vec<f64>,
    pub fun: f64,
    pub max_violation: f64,
    pub feasible: bool,
    pub success: bool,
    pub message: &'static str,
    pub nfev: usize,
}

/// Native report entry point retained for direct module tests.
///
/// Returns a report on terminal status, or a setup error (bounds mismatch, etc.).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn cobyla_native<F, G>(
    n: usize,
    f: F,
    constraints: &[G],
    bounds: &[(f64, f64)],
    x: &mut [f64],
    dx: &[f64],
    stop: &StopCriteria,
) -> Result<NativeReport>
where
    F: Fn(&[f64]) -> f64,
    G: Fn(&[f64]) -> f64,
{
    let (report, _) = cobyla_native_with_termination(n, f, constraints, bounds, x, dx, stop)?;
    Ok(report)
}

/// Runs COBYLA and returns its typed completion without changing report fields.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cobyla_native_with_termination<F, G>(
    n: usize,
    f: F,
    constraints: &[G],
    bounds: &[(f64, f64)],
    x: &mut [f64],
    dx: &[f64],
    stop: &StopCriteria,
) -> Result<(NativeReport, CobylaTermination)>
where
    F: Fn(&[f64]) -> f64,
    G: Fn(&[f64]) -> f64,
{
    if x.len() != n || bounds.len() != n || dx.len() != n {
        return Err(DEError::BoundsMismatch {
            lower_len: bounds.len(),
            upper_len: n,
        });
    }
    for (i, (lo, hi)) in bounds.iter().enumerate() {
        if lo > hi {
            return Err(DEError::InvalidBounds {
                index: i,
                lower: *lo,
                upper: *hi,
            });
        }
    }

    // --- Rescaling (mirror nlopt_compute_rescaling + nlopt_rescale) -------
    //
    // s[i] = dx[i] / dx[0]  if any dx differ; otherwise s[i] = 1.
    // Algorithm runs in rescaled space where x' = x / s, and rhobeg = |dx[0]|.
    let mut s = vec![1.0_f64; n];
    if n > 1 && dx.iter().any(|&v| v != dx[0]) {
        for i in 1..n {
            s[i] = dx[i] / dx[0];
        }
    }
    for j in 0..n {
        if s[j] == 0.0 || !s[j].is_finite() {
            return Err(DEError::InvalidBounds {
                index: j,
                lower: bounds[j].0,
                upper: bounds[j].1,
            });
        }
    }

    let lb_rescaled: Vec<f64> = bounds.iter().zip(&s).map(|((lo, _), si)| lo / si).collect();
    let ub_rescaled: Vec<f64> = bounds.iter().zip(&s).map(|((_, hi), si)| hi / si).collect();
    // Reorder if rescaling negated bounds.
    let (lb_rescaled, ub_rescaled): (Vec<f64>, Vec<f64>) = lb_rescaled
        .iter()
        .zip(ub_rescaled.iter())
        .map(|(&lo, &hi)| if lo > hi { (hi, lo) } else { (lo, hi) })
        .unzip();
    let mut x_rescaled: Vec<f64> = x.iter().zip(&s).map(|(xi, si)| xi / si).collect();

    let rhobeg = (dx[0] / s[0]).abs();
    // rhoend = xtol_rel * rhobeg, floored by xtol_abs / |s[i]| per dim
    // (mirrors cobyla.c L218-225).
    let mut rhoend = if stop.xtol_rel > 0.0 {
        stop.xtol_rel * rhobeg
    } else {
        // Sensible fallback when caller didn't set xtol_rel — matches
        // NLopt's default tolerance behaviour for unset fields.
        1e-4 * rhobeg
    };
    if stop.xtol_abs > 0.0 {
        for j in 0..n {
            let candidate = stop.xtol_abs / s[j].abs();
            if rhoend < candidate {
                rhoend = candidate;
            }
        }
    }

    let m = constraints.len();

    // Bounds → constraints conversion: the C code (cobyla_minimize) appends
    // 2n bounds-as-inequality constraints `lb_i - x_i <= 0` and
    // `x_i - ub_i <= 0`. We do the same so `cobylb` only sees ≤-style.
    // Total constraint count m_total = m + 2n (bounds always present in our
    // setup; an unbounded dim has lb = -INF so the wrapper clips).
    let n_bound_lo = bounds.iter().filter(|b| b.0.is_finite()).count();
    let n_bound_hi = bounds.iter().filter(|b| b.1.is_finite()).count();
    let m_total = m + n_bound_lo + n_bound_hi;
    let mpp = m_total + 2; // m + objective slot + resmax slot

    // Workspace allocations (all the scratch arrays cobylb needs).
    let mut con = vec![0.0_f64; mpp];
    let mut sim = vec![0.0_f64; n * (n + 1)]; // n × (n+1)
    let mut simi = vec![0.0_f64; n * n];
    let mut datmat = vec![0.0_f64; mpp * (n + 1)];
    let mut a_mat = vec![0.0_f64; n * (m_total + 1)]; // n × (m+1)
    let mut vsig = vec![0.0_f64; n];
    let mut veta = vec![0.0_f64; n];
    let mut sigbar = vec![0.0_f64; n];
    let mut dx_ws = vec![0.0_f64; n];
    let mut iact = vec![0_usize; m_total + 1];
    // trstlp workspace: z (n×n) + zdota (n) + vmultc (m+1) + sdirn (n) + dxnew (n) + vmultd (m+1)
    let mut z_ws = vec![0.0_f64; n * n];
    let mut zdota = vec![0.0_f64; n];
    let mut vmultc = vec![0.0_f64; m_total + 1];
    let mut sdirn = vec![0.0_f64; n];
    let mut dxnew = vec![0.0_f64; n];
    let mut vmultd = vec![0.0_f64; m_total + 1];

    // Wrap user objective + constraints + bound-as-constraints into a
    // single calcfc closure.
    //
    // Convention (NLopt's `func_wrap`): the input `x_rs` is in *rescaled*
    // coordinates (cobylb works in rescaled space). User functions are
    // evaluated at the unscaled point. Bound constraints are evaluated in
    // *rescaled* space — `con = x_rs[i] - lb_rescaled[i]` and
    // `ub_rescaled[i] - x_rs[i]` — so their gradient magnitudes match
    // C-NLopt's (gradient = ±1 in rescaled space, regardless of the
    // per-dim rescaling factor `s[i]`).
    let lb_rs_for_cfc = lb_rescaled.clone();
    let ub_rs_for_cfc = ub_rescaled.clone();
    let x_orig_buf = std::cell::RefCell::new(vec![0.0_f64; n]);
    let calcfc = |x_rs: &[f64], con: &mut [f64]| -> f64 {
        // Unscale into reusable scratch buffer to evaluate user functions in
        // original coordinates without per-evaluation heap allocation.
        let mut x_orig = x_orig_buf.borrow_mut();
        for ((dst, &xr), &si) in x_orig.iter_mut().zip(x_rs.iter()).zip(s.iter()) {
            *dst = xr * si;
        }

        // User-provided inequality constraints: feasible when g(x) <= 0,
        // so con[k] = -g(x) (feasible when con[k] >= 0). Map NaN to -Inf
        // so NaN constraint values are always treated as infeasible.
        for (dst, g) in con.iter_mut().zip(constraints.iter()) {
            let g_val = g(&x_orig);
            *dst = if g_val.is_nan() {
                f64::NEG_INFINITY
            } else {
                -g_val
            };
        }
        // Bound constraints in RESCALED space, ordered (lb_i, ub_i) per dim
        // to match the order in `func_wrap` (cobyla.c L114-122). Skip
        // infinite bounds — those dims aren't constrained.
        let mut idx = m;
        for (((&(lo, hi), &xr), &lb_r), &ub_r) in bounds
            .iter()
            .zip(x_rs.iter())
            .zip(lb_rs_for_cfc.iter())
            .zip(ub_rs_for_cfc.iter())
        {
            if lo.is_finite() {
                if let Some(slot) = con.get_mut(idx) {
                    *slot = xr - lb_r;
                }
                idx += 1;
            }
            if hi.is_finite() {
                if let Some(slot) = con.get_mut(idx) {
                    *slot = ub_r - xr;
                }
                idx += 1;
            }
        }
        let val = f(&x_orig);
        if val.is_finite() { val } else { f64::INFINITY }
    };

    let mut nfev = 0usize;
    let mut minf = f64::INFINITY;

    let status = cobylb(
        n,
        m_total,
        mpp,
        &mut x_rescaled,
        &mut minf,
        rhobeg,
        rhoend,
        stop,
        &lb_rescaled,
        &ub_rescaled,
        &mut con,
        &mut sim,
        &mut simi,
        &mut datmat,
        &mut a_mat,
        &mut vsig,
        &mut veta,
        &mut sigbar,
        &mut dx_ws,
        &mut iact,
        &mut z_ws,
        &mut zdota,
        &mut vmultc,
        &mut sdirn,
        &mut dxnew,
        &mut vmultd,
        &mut nfev,
        &calcfc,
    );

    // Unscale back into x.
    for (((dst, &xr), &si), &(lo, hi)) in x
        .iter_mut()
        .zip(x_rescaled.iter())
        .zip(s.iter())
        .zip(bounds.iter())
    {
        // Round-off can push slightly out of bounds — clip.
        *dst = (xr * si).clamp(lo, hi);
    }

    // Read final user-constraint violation directly from the already-evaluated
    // simplex vertex (`datmat` column `n`) or current `con` slice on stopval
    // exit — zero uncounted post-loop evaluations and NaN-safe folding.
    let mut max_v = 0.0_f64;
    if nfev > 0 {
        for k in 0..m {
            let ck = if status == super::status::Status::StopvalReached {
                con.get(k).copied().unwrap_or(f64::NEG_INFINITY)
            } else {
                datmat
                    .get(super::misc::idx2(k, n, mpp))
                    .copied()
                    .unwrap_or(f64::NEG_INFINITY)
            };
            let v = -ck;
            if v.is_nan() {
                max_v = f64::INFINITY;
            } else if v > max_v {
                max_v = v;
            }
        }
    } else if m > 0 {
        max_v = f64::INFINITY;
    }

    let termination = status.typed_termination();
    Ok((
        NativeReport {
            x: x.to_vec(),
            fun: minf,
            max_violation: max_v.max(0.0),
            feasible: max_v <= 0.0,
            success: status.is_success(),
            message: status.message(),
            nfev,
        },
        termination,
    ))
}

#[derive(Debug, Clone, Copy)]
pub(super) enum BodyState {
    EvalCallback,        // L40: evaluate calcfc, then dispatch
    AfterInitialSimplex, // L130: ibrnch=1; identify best vertex
    IdentifyBest,        // L140: pick best vertex, build linear models
    SolveLp,             // L370: trust-region LP, evaluate trial step
    PostTrial,           // L440: accept/reject, update simplex
    RhoCheck,            // L550: shrink rho or terminate
    CleanExit,           // L600: copy best vertex back to x
    UseCurrentExit,      // L620: keep current x/f/resmax
}

#[derive(Debug, Clone, Copy)]
pub(super) enum TrLoopState {
    OuterStart,       // L60
    Cycle,            // L70
    AfterAdd,         // L210
    DeleteFromActive, // L260
    SetSdirn,         // L320 / L340 setup
    ComputeStep,      // L340
    /// L490 dispatch: if `mcon == m`, transition to stage 2 (L480) and
    /// re-enter the outer loop; else set `ifull = 0` and return success.
    L490Dispatch,
}
