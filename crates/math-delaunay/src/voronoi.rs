//! Voronoi diagram — port of d3-delaunay/src/voronoi.js
//!
//! Constructs Voronoi cells from a Delaunay triangulation, clipped to a bounding box.
//! Uses Cohen-Sutherland clipping with corner walking, matching D3 exactly.

use crate::Delaunay;
use delaunator::EMPTY as NO_EDGE;

#[cfg(test)]
mod tests;

/// Reusable clipping buffers to avoid intermediate per-cell heap allocations.
struct ClipScratch {
    raw: Vec<f64>,
    work: Vec<f64>,
    clipped: Vec<f64>,
}

impl ClipScratch {
    fn new() -> Self {
        Self {
            raw: Vec::with_capacity(32),
            work: Vec::with_capacity(36),
            clipped: Vec::with_capacity(36),
        }
    }
}

/// Expand a degenerate equal bound `[val, val]` into a strictly ordered finite
/// interval `(lo, hi)` with `lo < hi` across the entire IEEE 754 binary64 domain,
/// including `|val| >= 2^53` and `val == f64::MAX`.
fn expand_equal_bound(val: f64) -> (f64, f64) {
    if val == f64::MAX {
        let lo = (f64::MAX * (1.0 - 1e-9)).min(f64::MAX.next_down());
        (lo, f64::MAX)
    } else {
        let ulp = val.next_up() - val;
        let pad = (val.abs() * 1e-9).max(1.0).max(ulp);
        let hi = (val + pad).min(f64::MAX);
        if hi > val {
            (val, hi)
        } else {
            (val.next_down(), val)
        }
    }
}

/// Voronoi diagram with D3-compatible API.
///
/// **Encapsulation.** The internal buffers are `pub(crate)` rather than
/// `pub` to plug a mutable-state leak — callers previously could mutate
/// `circumcenters` / `vectors` / bounds and silently break every
/// subsequent query. Read-only access is exposed via `delaunay()`,
/// `bounds()`, `xmin()` / `xmax()` / `ymin()` / `ymax()`,
/// `circumcenters()`, and `vectors()`.
pub struct Voronoi<'a> {
    pub(crate) delaunay: &'a Delaunay,
    pub(crate) xmin: f64,
    pub(crate) ymin: f64,
    pub(crate) xmax: f64,
    pub(crate) ymax: f64,
    /// Circumcenters of all triangles, flat [cx0, cy0, cx1, cy1, ...].
    pub(crate) circumcenters: Vec<f64>,
    /// Exterior cell ray vectors, 4 per point [vx_in, vy_in, vx_out, vy_out].
    pub(crate) vectors: Vec<f64>,
}

impl<'a> Voronoi<'a> {
    /// Create a Voronoi diagram from a Delaunay triangulation and bounds
    /// `[xmin, ymin, xmax, ymax]`.
    ///
    /// **Invalid bounds are sanitized, not rejected** (this crate has no
    /// error type, and the constructor must keep its signature). This
    /// runs in all build modes (release included):
    /// - each non-finite component is replaced with the corresponding
    ///   edge of the triangulation's point bounding box (or of the unit
    ///   box `[0, 0, 1, 1]` when there are no finite points);
    /// - reversed pairs are swapped so `xmin <= xmax`, `ymin <= ymax`;
    /// - degenerate equal pairs are expanded (`xmax = xmin + 1.0`,
    ///   `ymax = ymin + 1.0`).
    ///
    /// After sanitizing, bounds are always finite and strictly ordered
    /// (`xmin < xmax`, `ymin < ymax`).
    pub fn new(delaunay: &'a Delaunay, bounds: [f64; 4]) -> Self {
        let [xmin, ymin, xmax, ymax] = Self::sanitize_bounds(delaunay, bounds);
        debug_assert!(
            xmin.is_finite()
                && ymin.is_finite()
                && xmax.is_finite()
                && ymax.is_finite()
                && xmin < xmax
                && ymin < ymax,
            "Voronoi bounds must be finite and ordered"
        );
        let n_triangles = delaunay.triangles.len() / 3;
        let n_points = delaunay.len();
        let mut circumcenters = vec![0.0; n_triangles * 2];
        let mut vectors = vec![0.0; n_points * 4];

        // Compute circumcenters
        for t in 0..n_triangles {
            let (cx, cy) = delaunay.circumcenter(t);
            circumcenters[t * 2] = cx;
            circumcenters[t * 2 + 1] = cy;
        }

        // Compute exterior cell rays for hull edges
        if let Some(&last_h) = delaunay.hull.last() {
            let hull = &delaunay.hull;
            // Hull rays follow the jittered hull cycle for collinear
            // input, so they must use the triangulation coordinates.
            let points = delaunay.triangulation_points();
            let mut h = last_h;
            let mut x1 = points[2 * h];
            let mut y1 = points[2 * h + 1];
            for &hi in hull.iter() {
                let h_prev = h;
                h = hi;
                let x0 = x1;
                let y0 = y1;
                x1 = points[2 * h];
                y1 = points[2 * h + 1];
                let p0 = h_prev * 4;
                let p1 = h * 4;
                vectors[p0 + 2] = y0 - y1; // outgoing vector of previous hull point
                vectors[p0 + 3] = x1 - x0;
                vectors[p1] = y0 - y1; // incoming vector of current hull point
                vectors[p1 + 1] = x1 - x0;
            }
        }

        Self {
            delaunay,
            xmin,
            ymin,
            xmax,
            ymax,
            circumcenters,
            vectors,
        }
    }

    /// Repair caller-supplied bounds into finite, strictly ordered bounds.
    ///
    /// Non-finite components fall back to the triangulation's point
    /// bounding box (finite coordinates only; `Delaunay::new` already
    /// sanitizes, so this is just the min/max), or to the unit box
    /// `[0, 0, 1, 1]` when there are no finite points at all.
    fn sanitize_bounds(delaunay: &Delaunay, [xmin, ymin, xmax, ymax]: [f64; 4]) -> [f64; 4] {
        let mut fx0 = f64::INFINITY;
        let mut fy0 = f64::INFINITY;
        let mut fx1 = f64::NEG_INFINITY;
        let mut fy1 = f64::NEG_INFINITY;
        let pts = delaunay.points();
        // Complete pairs only: an unpaired trailing coordinate is not a point.
        for pair in pts.as_chunks::<2>().0 {
            let (x, y) = (pair[0], pair[1]);
            if !x.is_finite() || !y.is_finite() {
                continue;
            }
            if x < fx0 {
                fx0 = x;
            }
            if x > fx1 {
                fx1 = x;
            }
            if y < fy0 {
                fy0 = y;
            }
            if y > fy1 {
                fy1 = y;
            }
        }
        if !fx0.is_finite() {
            // No finite points: fall back to the unit box.
            fx0 = 0.0;
            fy0 = 0.0;
            fx1 = 1.0;
            fy1 = 1.0;
        }
        let (mut xmin, mut ymin, mut xmax, mut ymax) = (xmin, ymin, xmax, ymax);
        if !xmin.is_finite() {
            xmin = fx0;
        }
        if !ymin.is_finite() {
            ymin = fy0;
        }
        if !xmax.is_finite() {
            xmax = fx1;
        }
        if !ymax.is_finite() {
            ymax = fy1;
        }
        if xmin > xmax {
            std::mem::swap(&mut xmin, &mut xmax);
        }
        if ymin > ymax {
            std::mem::swap(&mut ymin, &mut ymax);
        }
        if xmin >= xmax {
            let (lo, hi) = expand_equal_bound(xmin);
            xmin = lo;
            xmax = hi;
        }
        if ymin >= ymax {
            let (lo, hi) = expand_equal_bound(ymin);
            ymin = lo;
            ymax = hi;
        }
        [xmin, ymin, xmax, ymax]
    }

    /// The Delaunay triangulation this Voronoi diagram was built from.
    pub fn delaunay(&self) -> &Delaunay {
        self.delaunay
    }

    /// Clipping bounds as `[xmin, ymin, xmax, ymax]`.
    pub fn bounds(&self) -> [f64; 4] {
        [self.xmin, self.ymin, self.xmax, self.ymax]
    }

    /// `xmin` of the clipping bounding box.
    pub fn xmin(&self) -> f64 {
        self.xmin
    }
    /// `ymin` of the clipping bounding box.
    pub fn ymin(&self) -> f64 {
        self.ymin
    }
    /// `xmax` of the clipping bounding box.
    pub fn xmax(&self) -> f64 {
        self.xmax
    }
    /// `ymax` of the clipping bounding box.
    pub fn ymax(&self) -> f64 {
        self.ymax
    }

    /// Read-only access to triangle circumcenters,
    /// flat `[cx0, cy0, cx1, cy1, ...]`.
    pub fn circumcenters(&self) -> &[f64] {
        &self.circumcenters
    }

    /// Read-only access to the per-hull-point exterior ray vectors,
    /// 4 floats per point: `[vx_in, vy_in, vx_out, vy_out]`.
    pub fn vectors(&self) -> &[f64] {
        &self.vectors
    }

    /// Get the polygon for Voronoi cell i, clipped to bounds.
    /// Returns coordinates as `Vec<(f64, f64)>`, or None if the cell is degenerate.
    ///
    /// Returns `None` (no panic) when `i` is out of bounds
    /// (`i >= delaunay.len()`).
    ///
    /// **Epsilon scale.** Duplicate-vertex removal and edge-code tests use
    /// `eps = 1e-9 · max(width, height)` (floored only by `f64::MIN_POSITIVE`),
    /// so both sub-nanometer and large bounding boxes scale proportionally.
    pub fn cell_polygon(&self, i: usize) -> Option<Vec<(f64, f64)>> {
        let mut out = Vec::new();
        if self.cell_polygon_into(i, &mut out) {
            Some(out)
        } else {
            None
        }
    }

    /// Populate `out` with the clipped Voronoi cell polygon for site `i`.
    ///
    /// Clears `out` before writing. Returns `true` if the cell is non-degenerate
    /// (`out.len() >= 3`), or `false` (leaving `out` empty) otherwise.
    pub fn cell_polygon_into(&self, i: usize, out: &mut Vec<(f64, f64)>) -> bool {
        let mut scratch = ClipScratch::new();
        self.cell_polygon_with_scratch(i, &mut scratch, out)
    }

    fn cell_polygon_with_scratch(
        &self,
        i: usize,
        scratch: &mut ClipScratch,
        out: &mut Vec<(f64, f64)>,
    ) -> bool {
        out.clear();
        // Fully collinear sites have no circumcenters (they lie at
        // infinity perpendicular to the line); their cells are exact
        // bisector strips clipped to the bounds.
        if self.delaunay.collinear().len() == self.delaunay.len() && self.delaunay.len() >= 2 {
            return self.strip_cell_polygon_into(i, out);
        }
        if !self.clip_into(i, scratch) {
            return false;
        }
        let clipped = &scratch.clipped;
        if clipped.len() < 4 {
            return false; // need at least 2 points (4 floats)
        }

        // Convert flat array to Vec<(f64, f64)>, removing duplicate closing point
        let n = clipped.len();
        let eps = self.epsilon();
        let mut end = n;
        while end >= 4
            && (clipped[0] - clipped[end - 2]).abs() <= eps
            && (clipped[1] - clipped[end - 1]).abs() <= eps
        {
            end -= 2;
        }
        out.reserve(end / 2);
        for idx in (0..end).step_by(2) {
            // Skip consecutive duplicates
            if idx >= 2
                && (clipped[idx] - clipped[idx - 2]).abs() <= eps
                && (clipped[idx + 1] - clipped[idx - 1]).abs() <= eps
            {
                continue;
            }
            out.push((clipped[idx], clipped[idx + 1]));
        }
        if out.len() < 3 {
            out.clear();
            return false;
        }
        true
    }

    /// Exact cell for fully collinear sites: the perpendicular
    /// bisector strip between neighbouring sites along the line,
    /// clipped to the bounds rectangle. Coincident duplicates after
    /// the first own no cell, as in the generic path.
    ///
    /// Uses precomputed along-line site tables and fixed stack arrays so
    /// every cell runs in O(1) time with zero intermediate heap allocations.
    fn strip_cell_polygon_into(&self, i: usize, out: &mut Vec<(f64, f64)>) -> bool {
        let delaunay = self.delaunay;
        let Some(&pos) = delaunay.collinear_pos.get(i) else {
            return false;
        };
        if pos == NO_EDGE {
            return false;
        }
        let rect = [
            (self.xmin, self.ymin),
            (self.xmax, self.ymin),
            (self.xmax, self.ymax),
            (self.xmin, self.ymax),
        ];
        if delaunay.collinear_unique.len() < 2 {
            out.extend_from_slice(&rect);
            return true;
        }
        let Some((x0, y0, ux, uy)) = delaunay.collinear_line else {
            out.extend_from_slice(&rect);
            return true;
        };
        let Some(&s) = delaunay.collinear_s.get(pos) else {
            return false;
        };
        let lo = if pos == 0 {
            f64::NEG_INFINITY
        } else {
            let prev_s = delaunay.collinear_s.get(pos - 1).copied().unwrap_or(s);
            0.5 * (prev_s + s)
        };
        let hi = if pos + 1 == delaunay.collinear_unique.len() {
            f64::INFINITY
        } else {
            let next_s = delaunay.collinear_s.get(pos + 1).copied().unwrap_or(s);
            0.5 * (s + next_s)
        };

        // Sutherland-Hodgman clip of the 4-vertex bounds rectangle against
        // lo <= s(p) <= hi using stack buffers (at most 6 vertices).
        let s_of = |p: (f64, f64)| (p.0 - x0) * ux + (p.1 - y0) * uy;
        let clip_half = |src: &[(f64, f64)],
                         dst: &mut [(f64, f64); 8],
                         keep_above: bool,
                         bound: f64|
         -> usize {
            let inside = |p: (f64, f64)| {
                if keep_above {
                    s_of(p) >= bound
                } else {
                    s_of(p) <= bound
                }
            };
            let Some(&mut_prev) = src.last() else {
                return 0;
            };
            let mut prev = mut_prev;
            let mut len = 0usize;
            for &curr in src {
                if inside(curr) {
                    if !inside(prev) {
                        let t = (bound - s_of(prev)) / (s_of(curr) - s_of(prev));
                        if let Some(slot) = dst.get_mut(len) {
                            *slot = (
                                prev.0 + t * (curr.0 - prev.0),
                                prev.1 + t * (curr.1 - prev.1),
                            );
                            len += 1;
                        }
                    }
                    if let Some(slot) = dst.get_mut(len) {
                        *slot = curr;
                        len += 1;
                    }
                } else if inside(prev) {
                    let t = (bound - s_of(prev)) / (s_of(curr) - s_of(prev));
                    if let Some(slot) = dst.get_mut(len) {
                        *slot = (
                            prev.0 + t * (curr.0 - prev.0),
                            prev.1 + t * (curr.1 - prev.1),
                        );
                        len += 1;
                    }
                }
                prev = curr;
            }
            len
        };

        let mut buf1 = [(0.0, 0.0); 8];
        let len1 = clip_half(&rect, &mut buf1, true, lo);
        let mut buf2 = [(0.0, 0.0); 8];
        let len2 = clip_half(buf1.get(..len1).unwrap_or(&[]), &mut buf2, false, hi);

        let eps = self.epsilon();
        for &p in buf2.get(..len2).unwrap_or(&[]) {
            if out.last().is_none_or(|last: &(f64, f64)| {
                (p.0 - last.0).abs() > eps || (p.1 - last.1).abs() > eps
            }) {
                out.push(p);
            }
        }
        while out.len() > 1 {
            if let (Some(&first), Some(&last)) = (out.first(), out.last())
                && (first.0 - last.0).abs() <= eps
                && (first.1 - last.1).abs() <= eps
            {
                out.pop();
            } else {
                break;
            }
        }
        if out.len() < 3 {
            out.clear();
            return false;
        }
        true
    }

    /// Iterate over all cell polygons, reusing internal clipping scratch buffers
    /// across all cells.
    pub fn cell_polygons(&self) -> Vec<(usize, Vec<(f64, f64)>)> {
        let mut scratch = ClipScratch::new();
        let mut result = Vec::with_capacity(self.delaunay.len());
        for i in 0..self.delaunay.len() {
            let mut poly = Vec::new();
            if self.cell_polygon_with_scratch(i, &mut scratch, &mut poly) {
                result.push((i, poly));
            }
        }
        result
    }

    /// Test if point (x, y) is inside cell i.
    ///
    /// Returns `false` (no panic) for out-of-bounds `i` or non-finite (`NaN` / `±Infinity`)
    /// coordinates.
    pub fn contains(&self, i: usize, x: f64, y: f64) -> bool {
        if i >= self.delaunay.len() {
            return false;
        }
        if !x.is_finite() || !y.is_finite() {
            return false;
        }
        self.delaunay.step(i, x, y) == i
    }

    // ========================================================================
    // Internal: cell construction and clipping (direct port of D3)
    // ========================================================================

    /// Construct raw (unclipped) cell into `out` — returns `false` when `i` is
    /// out of bounds or coincident (`NO_EDGE`).
    fn cell_into(&self, i: usize, out: &mut Vec<f64>) -> bool {
        out.clear();
        if i >= self.delaunay.len() {
            return false;
        }
        let e0 = self.delaunay.inedges[i];
        if e0 == NO_EDGE {
            return false; // coincident point
        }
        let mut e = e0;
        loop {
            let t = e / 3;
            out.push(self.circumcenters[t * 2]);
            out.push(self.circumcenters[t * 2 + 1]);
            e = if e % 3 == 2 { e - 2 } else { e + 1 };
            if self.delaunay.triangles[e] != i {
                break; // bad triangulation
            }
            let he = self.delaunay.halfedges[e];
            if he == NO_EDGE {
                break; // reached hull
            }
            e = he;
            if e == e0 {
                break; // completed the loop
            }
        }
        true
    }

    /// Construct raw (unclipped) cell — exposed for debugging and tests.
    /// Returns `None` when `i` is out of bounds.
    #[cfg(test)]
    pub(crate) fn cell(&self, i: usize) -> Option<Vec<f64>> {
        let mut points = Vec::new();
        if self.cell_into(i, &mut points) {
            Some(points)
        } else {
            None
        }
    }

    /// Clip cell `i` into `scratch.clipped`, returning `true` when non-empty.
    fn clip_into(&self, i: usize, scratch: &mut ClipScratch) -> bool {
        // Degenerate: single point on hull
        if i == 0 && self.delaunay.hull.len() == 1 {
            scratch.clipped.clear();
            scratch.clipped.extend_from_slice(&[
                self.xmax, self.ymin, self.xmax, self.ymax, self.xmin, self.ymax, self.xmin,
                self.ymin,
            ]);
            return true;
        }
        if !self.cell_into(i, &mut scratch.raw) {
            return false;
        }
        let v = i * 4;
        let has_vectors = self.vectors[v] != 0.0 || self.vectors[v + 1] != 0.0;
        if has_vectors {
            self.clip_infinite_into(
                i,
                self.vectors[v],
                self.vectors[v + 1],
                self.vectors[v + 2],
                self.vectors[v + 3],
                scratch,
            )
        } else {
            if !self.clip_finite_into(i, &scratch.raw, &mut scratch.clipped) {
                return false;
            }
            self.simplify_in_place(&mut scratch.clipped)
        }
    }

    /// Clip a finite cell (interior point, not on hull) into `out`.
    fn clip_finite_into(&self, i: usize, points: &[f64], out: &mut Vec<f64>) -> bool {
        out.clear();
        let n = points.len();
        if n < 2 {
            return false;
        }
        let mut x1 = points[n - 2];
        let mut y1 = points[n - 1];
        let mut c1 = self.regioncode(x1, y1);
        let mut e1: u8 = 0;

        for j in (0..n).step_by(2) {
            let x0 = x1;
            let y0 = y1;
            x1 = points[j];
            y1 = points[j + 1];
            let c0 = c1;
            c1 = self.regioncode(x1, y1);
            let e0 = e1;

            if c0 == 0 && c1 == 0 {
                e1 = 0;
                out.push(x1);
                out.push(y1);
            } else if c0 == 0 {
                let Some(s) = self.clip_segment(x0, y0, x1, y1, c0, c1) else {
                    continue;
                };
                // s = [sx0, sy0, sx1, sy1], sx0=x0, sy0=y0 (unchanged)
                let sx1 = s[2];
                let sy1 = s[3];
                e1 = self.edgecode(sx1, sy1);
                out.push(sx1);
                out.push(sy1);
            } else {
                let Some(s) = self.clip_segment(x1, y1, x0, y0, c1, c0) else {
                    continue;
                };
                let sx0 = s[2];
                let sy0 = s[3];
                let sx1 = s[0];
                let sy1 = s[1];
                e1 = self.edgecode(sx0, sy0);
                if e0 != 0 && e1 != 0 && !out.is_empty() {
                    let len = out.len();
                    self.edge(i, e0, e1, out, len);
                }
                out.push(sx0);
                out.push(sy0);
                e1 = self.edgecode(sx1, sy1);
                out.push(sx1);
                out.push(sy1);
            }
        }

        if !out.is_empty() {
            let e0 = e1;
            e1 = self.edgecode(out[0], out[1]);
            if e0 != 0 && e1 != 0 {
                let len = out.len();
                self.edge(i, e0, e1, out, len);
            }
            true
        } else if self.contains(
            i,
            0.5 * self.xmin + 0.5 * self.xmax,
            0.5 * self.ymin + 0.5 * self.ymax,
        ) {
            out.extend_from_slice(&[
                self.xmax, self.ymin, self.xmax, self.ymax, self.xmin, self.ymax, self.xmin,
                self.ymin,
            ]);
            true
        } else {
            false
        }
    }

    #[cfg(test)]
    fn clip_finite(&self, i: usize, points: &[f64]) -> Option<Vec<f64>> {
        let mut out = Vec::new();
        if self.clip_finite_into(i, points, &mut out) {
            Some(out)
        } else {
            None
        }
    }

    /// Clip an infinite cell (hull point with exterior rays) into `scratch.clipped`.
    fn clip_infinite_into(
        &self,
        i: usize,
        vx0: f64,
        vy0: f64,
        vxn: f64,
        vyn: f64,
        scratch: &mut ClipScratch,
    ) -> bool {
        let raw_len = scratch.raw.len();
        if raw_len < 2 {
            return false;
        }
        scratch.work.clear();
        scratch.work.reserve(raw_len + 4);

        // Project the incoming ray first to avoid O(k) front-insert shifts.
        if let Some([px, py]) = self.project(scratch.raw[0], scratch.raw[1], vx0, vy0) {
            scratch.work.push(px);
            scratch.work.push(py);
        }
        scratch.work.extend_from_slice(&scratch.raw);

        // Project the outgoing ray
        let n = scratch.work.len();
        if let Some([px, py]) = self.project(scratch.work[n - 2], scratch.work[n - 1], vxn, vyn) {
            scratch.work.push(px);
            scratch.work.push(py);
        }

        if self.clip_finite_into(i, &scratch.work, &mut scratch.clipped) {
            // Walk corners
            let clipped = &mut scratch.clipped;
            let n = clipped.len();
            if n >= 2 {
                let mut c1 = self.edgecode(clipped[n - 2], clipped[n - 1]);
                let mut j = 0;
                while j < clipped.len() {
                    let c0 = c1;
                    c1 = self.edgecode(clipped[j], clipped[j + 1]);
                    if c0 != 0 && c1 != 0 {
                        j = self.edge(i, c0, c1, clipped, j);
                    }
                    j += 2;
                }
            }
            if self.simplify_in_place(&mut scratch.clipped) && scratch.clipped.len() >= 6 {
                return true;
            }
        }
        if self.contains(
            i,
            0.5 * self.xmin + 0.5 * self.xmax,
            0.5 * self.ymin + 0.5 * self.ymax,
        ) {
            scratch.clipped.clear();
            scratch.clipped.extend_from_slice(&[
                self.xmin, self.ymin, self.xmax, self.ymin, self.xmax, self.ymax, self.xmin,
                self.ymax,
            ]);
            true
        } else {
            scratch.clipped.clear();
            false
        }
    }

    /// Cohen-Sutherland segment clipping.
    fn clip_segment(
        &self,
        mut x0: f64,
        mut y0: f64,
        mut x1: f64,
        mut y1: f64,
        mut c0: u8,
        mut c1: u8,
    ) -> Option<[f64; 4]> {
        let flip = c0 < c1;
        if flip {
            std::mem::swap(&mut x0, &mut x1);
            std::mem::swap(&mut y0, &mut y1);
            std::mem::swap(&mut c0, &mut c1);
        }
        for _ in 0..20 {
            if c0 == 0 && c1 == 0 {
                return if flip {
                    Some([x1, y1, x0, y0])
                } else {
                    Some([x0, y0, x1, y1])
                };
            }
            if c0 & c1 != 0 {
                return None;
            }
            let c = if c0 != 0 { c0 } else { c1 };
            let (x, y);
            if c & 0b1000 != 0 {
                x = x0 + (x1 - x0) * (self.ymax - y0) / (y1 - y0);
                y = self.ymax;
            } else if c & 0b0100 != 0 {
                x = x0 + (x1 - x0) * (self.ymin - y0) / (y1 - y0);
                y = self.ymin;
            } else if c & 0b0010 != 0 {
                y = y0 + (y1 - y0) * (self.xmax - x0) / (x1 - x0);
                x = self.xmax;
            } else {
                y = y0 + (y1 - y0) * (self.xmin - x0) / (x1 - x0);
                x = self.xmin;
            }
            if c0 != 0 {
                x0 = x;
                y0 = y;
                c0 = self.regioncode(x0, y0);
            } else {
                x1 = x;
                y1 = y;
                c1 = self.regioncode(x1, y1);
            }
        }
        if c0 == 0 && c1 == 0 {
            return if flip {
                Some([x1, y1, x0, y0])
            } else {
                Some([x0, y0, x1, y1])
            };
        }
        debug_assert!(
            c0 == 0 && c1 == 0,
            "clip_segment exceeded its safety iteration limit"
        );
        None // safety limit reached
    }

    /// Walk corners of the bounding box from edge e0 to e1, inserting corner points.
    /// Returns the index `j` after all insertions (matching D3's `_edge` return value).
    fn edge(&self, i: usize, mut e0: u8, e1: u8, p: &mut Vec<f64>, mut j: usize) -> usize {
        for _ in 0..8 {
            if e0 == e1 {
                break;
            }
            let (x, y);
            match e0 {
                0b0101 => {
                    e0 = 0b0100;
                    continue;
                }
                0b0100 => {
                    e0 = 0b0110;
                    x = self.xmax;
                    y = self.ymin;
                }
                0b0110 => {
                    e0 = 0b0010;
                    continue;
                }
                0b0010 => {
                    e0 = 0b1010;
                    x = self.xmax;
                    y = self.ymax;
                }
                0b1010 => {
                    e0 = 0b1000;
                    continue;
                }
                0b1000 => {
                    e0 = 0b1001;
                    x = self.xmin;
                    y = self.ymax;
                }
                0b1001 => {
                    e0 = 0b0001;
                    continue;
                }
                0b0001 => {
                    e0 = 0b0101;
                    x = self.xmin;
                    y = self.ymin;
                }
                _ => {
                    debug_assert!(
                        matches!(
                            e0,
                            0b0101 | 0b0100 | 0b0110 | 0b0010 | 0b1010 | 0b1000 | 0b1001 | 0b0001
                        ),
                        "unexpected Voronoi edge code {e0:04b}"
                    );
                    return j;
                }
            }
            // D3: if ((P[j] !== x || P[j + 1] !== y) && this.contains(i, x, y))
            let eps = self.epsilon();
            let dup = j + 1 < p.len() && (p[j] - x).abs() <= eps && (p[j + 1] - y).abs() <= eps;
            if !dup && self.contains(i, x, y) {
                p.splice(j..j, [x, y]);
                j += 2;
            }
        }
        j
    }

    /// Project a ray from (x0, y0) in direction (vx, vy) to the bounding box edge.
    fn project(&self, x0: f64, y0: f64, vx: f64, vy: f64) -> Option<[f64; 2]> {
        let mut t = f64::INFINITY;
        let mut x = f64::NAN;
        let mut y = f64::NAN;

        if vy < 0.0 {
            if y0 <= self.ymin {
                return None;
            }
            let c = (self.ymin - y0) / vy;
            if c < t {
                t = c;
                y = self.ymin;
                x = x0 + t * vx;
            }
        } else if vy > 0.0 {
            if y0 >= self.ymax {
                return None;
            }
            let c = (self.ymax - y0) / vy;
            if c < t {
                t = c;
                y = self.ymax;
                x = x0 + t * vx;
            }
        }

        if vx > 0.0 {
            if x0 >= self.xmax {
                return None;
            }
            let c = (self.xmax - x0) / vx;
            if c < t {
                x = self.xmax;
                y = y0 + c * vy;
            }
        } else if vx < 0.0 {
            if x0 <= self.xmin {
                return None;
            }
            let c = (self.xmin - x0) / vx;
            if c < t {
                x = self.xmin;
                y = y0 + c * vy;
            }
        }

        if x.is_nan() { None } else { Some([x, y]) }
    }

    /// Characteristic length scale of the bounding box:
    /// `max(width, height)` floored only by `f64::MIN_POSITIVE` so sub-nanometer
    /// boxes retain proportional tolerances without collapsing valid cells.
    fn bbox_scale(&self) -> f64 {
        let half_w = (0.5 * self.xmax - 0.5 * self.xmin).abs();
        let half_h = (0.5 * self.ymax - 0.5 * self.ymin).abs();
        let max_half = half_w.max(half_h);
        let scale = max_half * 2.0;
        if scale.is_finite() {
            scale.max(f64::MIN_POSITIVE)
        } else {
            f64::MAX
        }
    }

    /// Geometric epsilon relative to the bounding box size:
    /// `1e-9 · bbox_scale`. Used for duplicate-vertex removal in
    /// `cell_polygon` and for on-edge tests in `edgecode`/`edge`.
    /// Assumes coordinates within ~1e9 of the box scale; see
    /// `cell_polygon` for the full scale assumptions.
    fn epsilon(&self) -> f64 {
        1e-9 * self.bbox_scale()
    }

    /// Edge code: which edge(s) of the bounding box a point lies on.
    fn edgecode(&self, x: f64, y: f64) -> u8 {
        let eps = self.epsilon();
        let mut code = 0u8;
        if (x - self.xmin).abs() <= eps {
            code |= 0b0001;
        } else if (x - self.xmax).abs() <= eps {
            code |= 0b0010;
        }
        if (y - self.ymin).abs() <= eps {
            code |= 0b0100;
        } else if (y - self.ymax).abs() <= eps {
            code |= 0b1000;
        }
        code
    }

    /// Region code: which side(s) of the bounding box a point is outside of.
    fn regioncode(&self, x: f64, y: f64) -> u8 {
        let mut code = 0u8;
        if x < self.xmin {
            code |= 0b0001;
        } else if x > self.xmax {
            code |= 0b0010;
        }
        if y < self.ymin {
            code |= 0b0100;
        } else if y > self.ymax {
            code |= 0b1000;
        }
        code
    }

    /// Remove collinear or duplicate points from `p` in place.
    ///
    /// Tests collinearity relative to the local adjacent edge lengths
    /// (`|sin θ| <= 1e-8` with non-negative forward dot product), so small
    /// valid cells inside a large bounding box (or in sub-unit boxes) keep
    /// their genuine corners while near-collinear midpoints are removed.
    fn simplify_in_place(&self, p: &mut Vec<f64>) -> bool {
        if p.len() > 4 {
            let mut i = 0;
            while i < p.len() && p.len() > 4 {
                let j = (i + 2) % p.len();
                let k = (i + 4) % p.len();
                let dx1 = p[j] - p[i];
                let dy1 = p[j + 1] - p[i + 1];
                let dx2 = p[k] - p[j];
                let dy2 = p[k + 1] - p[j + 1];
                let s1 = dx1.abs().max(dy1.abs());
                let s2 = dx2.abs().max(dy2.abs());
                let is_degenerate = s1 == 0.0 || s2 == 0.0;
                let is_collinear_forward = if is_degenerate {
                    false
                } else {
                    let ux1 = dx1 / s1;
                    let uy1 = dy1 / s1;
                    let ux2 = dx2 / s2;
                    let uy2 = dy2 / s2;
                    let cross = ux1 * uy2 - uy1 * ux2;
                    let dot = ux1 * ux2 + uy1 * uy2;
                    let len1_sq = ux1 * ux1 + uy1 * uy1;
                    let len2_sq = ux2 * ux2 + uy2 * uy2;
                    dot >= 0.0 && cross * cross <= 1e-16 * len1_sq * len2_sq
                };
                if is_degenerate || is_collinear_forward {
                    p.remove(j + 1);
                    p.remove(j);
                    if i >= 2 {
                        i -= 2;
                    }
                } else {
                    i += 2;
                }
            }
            if p.is_empty() {
                return false;
            }
        }
        !p.is_empty()
    }

    #[cfg(test)]
    fn simplify(&self, p: Option<Vec<f64>>) -> Option<Vec<f64>> {
        let mut p = p?;
        if self.simplify_in_place(&mut p) {
            Some(p)
        } else {
            None
        }
    }
}
