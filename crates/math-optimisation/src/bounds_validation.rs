//! Shared bound, initial-guess, span-overflow, and integrality validation
//! helpers used across all solver families in `math-optimisation`.

use crate::error::{DEError, Result};
use ndarray::Array1;

/// Map any non-finite scalar (`NaN`, `+Inf`, `-Inf`) to `+Inf` so invalid
/// objective or constraint evaluations never displace a finite incumbent or
/// poison surrogate linear algebra.
#[inline]
pub(crate) fn finite_or_infinity(v: f64) -> f64 {
    if v.is_finite() { v } else { f64::INFINITY }
}

/// Overflow-safe linear interpolation on `[lo, hi]` for `u in [0, 1]`.
///
/// When `hi - lo` is finite, evaluates `(lo + u * (hi - lo)).clamp(lo, hi)`.
/// When `hi - lo` overflows `f64::MAX` (which requires `lo < 0 < hi`),
/// evaluates `((1.0 - u) * lo + u * hi).clamp(lo, hi)` so `u = 0.0` or
/// `u = 1.0` never triggers `0.0 * f64::INFINITY = NaN`.
#[inline]
pub(crate) fn lerp_bounded(lo: f64, hi: f64, u: f64) -> f64 {
    if hi <= lo {
        return lo;
    }
    let u = if u.is_finite() {
        u.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let span = hi - lo;
    if span.is_finite() {
        (lo + u * span).clamp(lo, hi)
    } else {
        ((1.0 - u) * lo + u * hi).clamp(lo, hi)
    }
}

/// Overflow-safe normalisation mapping `x in [lo, hi]` to `[0, 1]`.
///
/// Returns `0.5` for zero-width bounds (`hi <= lo`). When `hi - lo` overflows
/// `f64::MAX`, scales both numerator and denominator by `0.5`.
#[inline]
pub(crate) fn normalise_bounded(x: f64, lo: f64, hi: f64) -> f64 {
    if hi <= lo {
        return 0.5;
    }
    let clamped = x.clamp(lo, hi);
    let span = hi - lo;
    if span.is_finite() {
        ((clamped - lo) / span).clamp(0.0, 1.0)
    } else {
        let half_span = 0.5 * hi - 0.5 * lo;
        if half_span > 0.0 && half_span.is_finite() {
            ((0.5 * clamped - 0.5 * lo) / half_span).clamp(0.0, 1.0)
        } else {
            0.5
        }
    }
}

/// Overflow-safe finite coordinate step `fraction * span`, capped below
/// `f64::MAX` so multiplying a step factor by wide bounds never yields `Inf`.
#[inline]
pub(crate) fn scaled_span_step(lo: f64, hi: f64, fraction: f64) -> f64 {
    if hi <= lo {
        return 0.0;
    }
    let span = hi - lo;
    if span.is_finite() {
        let scaled = fraction * span.max(1.0);
        if scaled.is_finite() {
            scaled
        } else {
            (fraction * 0.5) * span
        }
    } else {
        // hi - lo overflowed => 0.5*hi - 0.5*lo is finite and in (f64::MAX/2, f64::MAX].
        let half_span = 0.5 * hi - 0.5 * lo;
        (fraction * 2.0 * half_span).min(half_span)
    }
}

/// Validate non-empty bounds where every endpoint is finite and `lo <= hi`.
pub(crate) fn validate_bounds_pairs(bounds: &[(f64, f64)]) -> Result<()> {
    if bounds.is_empty() {
        return Err(DEError::BoundsMismatch {
            lower_len: 0,
            upper_len: 0,
        });
    }
    for (i, &(lo, hi)) in bounds.iter().enumerate() {
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(DEError::InvalidBounds {
                index: i,
                lower: lo,
                upper: hi,
            });
        }
    }
    Ok(())
}

/// Validate non-empty finite bounds and additionally require `(hi - lo).is_finite()`
/// for surrogate solvers whose Euclidean coordinate normalisation needs finite spans.
pub(crate) fn validate_bounds_finite_span(bounds: &[(f64, f64)]) -> Result<()> {
    validate_bounds_pairs(bounds)?;
    for (i, &(lo, hi)) in bounds.iter().enumerate() {
        if !(hi - lo).is_finite() {
            return Err(DEError::InvalidConfig {
                message: format!("bound span at index {i} overflows finite f64"),
            });
        }
    }
    Ok(())
}

/// Validate an optional initial guess against parameter dimension `n` and finiteness.
pub(crate) fn validate_x0(x0: &Array1<f64>, n: usize) -> Result<()> {
    if x0.len() != n {
        return Err(DEError::X0DimensionMismatch {
            expected: n,
            got: x0.len(),
        });
    }
    if x0.iter().any(|v| !v.is_finite()) {
        return Err(DEError::InvalidConfig {
            message: "initial guess x0 must contain only finite values".into(),
        });
    }
    Ok(())
}

/// Validate that every integer-constrained coordinate encloses at least one
/// integer (`lower[i].ceil() <= upper[i].floor()`).
pub(crate) fn validate_integrality_bounds(
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    mask: &[bool],
) -> Result<()> {
    for (i, ((&is_int, &lo), &hi)) in mask.iter().zip(lower.iter()).zip(upper.iter()).enumerate() {
        if is_int && lo.ceil() > hi.floor() {
            return Err(DEError::InvalidBounds {
                index: i,
                lower: lo,
                upper: hi,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn lerp_and_normalise_handle_wide_overflowing_bounds() {
        let lo = -1e308;
        let hi = 1e308;
        for u in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let v = lerp_bounded(lo, hi, u);
            assert!(v.is_finite(), "u={u} yielded non-finite {v}");
            assert!((lo..=hi).contains(&v), "u={u} yielded out-of-bounds {v}");
            let back = normalise_bounded(v, lo, hi);
            assert!(
                (back - u).abs() < 1e-12,
                "round-trip failed for u={u}: back={back}"
            );
        }
        assert_eq!(lerp_bounded(3.0, 3.0, 0.7), 3.0);
        assert_eq!(normalise_bounded(3.0, 3.0, 3.0), 0.5);
    }

    #[test]
    fn integrality_validation_rejects_empty_integer_interval() {
        let lo = array![0.2, -1.5];
        let hi = array![0.8, 1.5];
        assert!(matches!(
            validate_integrality_bounds(&lo, &hi, &[true, true]),
            Err(DEError::InvalidBounds { index: 0, .. })
        ));
        assert!(validate_integrality_bounds(&lo, &hi, &[false, true]).is_ok());
    }
}
