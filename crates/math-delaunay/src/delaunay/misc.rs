use delaunator::EMPTY;

pub(super) const NO_EDGE: usize = EMPTY;

/// Finite bounding-box `[xmin, ymin, xmax, ymax]` of complete coordinate pairs.
pub(super) fn finite_bbox(coords: &[f64]) -> Option<[f64; 4]> {
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    // Complete pairs only: Delaunay::new retains an unpaired trailing
    // coordinate, which is not a point.
    for pair in coords.as_chunks::<2>().0 {
        let x = pair[0];
        let y = pair[1];
        if !x.is_finite() || !y.is_finite() {
            continue;
        }
        if x < xmin {
            xmin = x;
        }
        if x > xmax {
            xmax = x;
        }
        if y < ymin {
            ymin = y;
        }
        if y > ymax {
            ymax = y;
        }
    }
    if xmin.is_finite() && ymin.is_finite() {
        Some([xmin, ymin, xmax, ymax])
    } else {
        None
    }
}

/// Overflow-free half-diagonal of the finite bounding box:
/// `hypot(0.5 * xmax - 0.5 * xmin, 0.5 * ymax - 0.5 * ymin)`.
pub(super) fn bbox_half_diag(coords: &[f64]) -> f64 {
    let Some([xmin, ymin, xmax, ymax]) = finite_bbox(coords) else {
        return 0.0;
    };
    let half_dx = 0.5 * xmax - 0.5 * xmin;
    let half_dy = 0.5 * ymax - 0.5 * ymin;
    half_dx.hypot(half_dy)
}

/// Squared bounding-box diagonal of a flat coordinate array.
///
/// Translation-invariant — moving the entire point set by a large offset
/// (e.g. lon/lat shifted by `1e6`) does not inflate the scale.
///
/// Returns at least `1.0` so the threshold never collapses to zero on
/// degenerate (single-point or coincident) inputs.
#[cfg(test)]
pub(super) fn bbox_scale_sq(coords: &[f64]) -> f64 {
    let Some([xmin, ymin, xmax, ymax]) = finite_bbox(coords) else {
        return 1.0;
    };
    let dx = xmax - xmin;
    let dy = ymax - ymin;
    let s2 = dx * dx + dy * dy;
    if s2 > 0.0 { s2 } else { 1.0 }
}

/// Overflow- and underflow-safe distance comparison helper: returns `true` when
/// `(ax, ay)` is strictly closer to `(qx, qy)` than `(bx, by)`.
#[inline]
pub(super) fn is_closer(qx: f64, qy: f64, ax: f64, ay: f64, bx: f64, by: f64) -> bool {
    let adx = qx - ax;
    let ady = qy - ay;
    let bdx = qx - bx;
    let bdy = qy - by;
    let da = adx * adx + ady * ady;
    let db = bdx * bdx + bdy * bdy;
    if da.is_finite()
        && db.is_finite()
        && (da > 0.0 || (adx == 0.0 && ady == 0.0))
        && (db > 0.0 || (bdx == 0.0 && bdy == 0.0))
    {
        da < db
    } else {
        adx.hypot(ady) < bdx.hypot(bdy)
    }
}

pub(super) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

pub(super) fn jitter_unit(i: usize, x: f64, y: f64, salt: u64) -> f64 {
    let seed = (i as u64).wrapping_mul(0xd6e8_feb8_6659_fd93)
        ^ x.to_bits().rotate_left(17)
        ^ y.to_bits().rotate_left(41)
        ^ salt;
    let unit = ((splitmix64(seed) >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
    unit * 2.0 - 1.0
}

/// Test whether all returned triangles are degenerate (collinear within
/// a bounding-box-relative tolerance).
///
/// The 2D cross product has units of area (`length²`), so we normalize each
/// half-edge by `bbox_half_diag` before forming the cross product and compare
/// against `1e-10`. This is mathematically identical to
/// `|cross| <= 1e-10 · bbox_diagonal²` while remaining free of intermediate
/// overflow or underflow across the full IEEE 754 binary64 exponent range.
///
/// **NaN handling.** If any vertex coordinate is non-finite we return
/// `false` (treat as not-collinear) so the caller skips the jitter path.
pub(super) fn is_collinear(triangles: &[usize], coords: &[f64]) -> bool {
    let half_diag = bbox_half_diag(coords);
    if half_diag == 0.0 || !half_diag.is_finite() {
        return true;
    }
    for tri in triangles.as_chunks::<3>().0 {
        let a = 2 * tri[0];
        let b = 2 * tri[1];
        let c = 2 * tri[2];
        let (Some(&ax), Some(&ay), Some(&bx), Some(&by), Some(&cx), Some(&cy)) = (
            coords.get(a),
            coords.get(a + 1),
            coords.get(b),
            coords.get(b + 1),
            coords.get(c),
            coords.get(c + 1),
        ) else {
            return false;
        };
        if !(ax.is_finite()
            && ay.is_finite()
            && bx.is_finite()
            && by.is_finite()
            && cx.is_finite()
            && cy.is_finite())
        {
            return false;
        }
        // `(0.5 * cx - 0.5 * ax) / half_diag == (cx - ax) / diag`
        // so `|ux * vy - vx * uy| == |cross| / diag²`.
        let ux = (0.5 * cx - 0.5 * ax) / half_diag;
        let uy = (0.5 * cy - 0.5 * ay) / half_diag;
        let vx = (0.5 * bx - 0.5 * ax) / half_diag;
        let vy = (0.5 * by - 0.5 * ay) / half_diag;
        let cross_norm = ux * vy - vx * uy;
        if cross_norm.abs() > 1e-10 {
            return false;
        }
    }
    true
}
