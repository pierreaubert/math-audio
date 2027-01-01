use rand::{Rng, RngExt};

/// Standard normal sample via Box-Muller (only the cosine half is used —
/// the sine half is discarded for simplicity; for ISRES the small loss in
/// efficiency is negligible compared to objective cost).
pub(super) fn standard_normal<R: Rng + ?Sized>(rng: &mut R) -> f64 {
    let u1: f64 = rng.random::<f64>().max(1e-300);
    let u2: f64 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Reflect `v` into `[lo, hi]`. If `v` falls outside, mirror it back across
/// the violated boundary; if it overshoots after one reflection, clamp.
pub(super) fn reflect_into_bounds(v: f64, lo: f64, hi: f64) -> f64 {
    if hi <= lo {
        return lo;
    }
    let mid = f64::midpoint(lo, hi);
    if !v.is_finite() {
        return mid;
    }
    if v < lo {
        let r = lo + (lo - v);
        if !r.is_finite() || r > hi { mid } else { r }
    } else if v > hi {
        let r = hi - (v - hi);
        if !r.is_finite() || r < lo { mid } else { r }
    } else {
        v
    }
}
