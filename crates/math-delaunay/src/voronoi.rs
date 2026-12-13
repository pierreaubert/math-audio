//! Voronoi diagram — port of d3-delaunay/src/voronoi.js
//!
//! Constructs Voronoi cells from a Delaunay triangulation, clipped to a bounding box.
//! Uses Cohen-Sutherland clipping with corner walking, matching D3 exactly.

use crate::Delaunay;
use delaunator::EMPTY as NO_EDGE;

#[cfg(test)]
mod tests;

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
        if !delaunay.hull.is_empty() {
            let hull = &delaunay.hull;
            // Hull rays follow the jittered hull cycle for collinear
            // input, so they must use the triangulation coordinates.
            let points = delaunay.triangulation_points();
            let mut h = *hull.last().unwrap();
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
            xmax = xmin + 1.0;
        }
        if ymin >= ymax {
            ymax = ymin + 1.0;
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
    /// **Epsilon scale assumptions.** Duplicate-vertex removal compares
    /// coordinates with tolerance `eps = 1e-9 · max(width, height, 1.0)`,
    /// i.e. relative to the clipping-box size for boxes at least 1 unit
    /// across, with an absolute `1e-9` floor for smaller boxes. This assumes the geometry lives
    /// within ~1e9 of the box scale: vertices closer than `eps` are
    /// treated as identical, so boxes far below 1 unit still dedupe at
    /// the `1e-9` floor, and coordinates vastly larger than the box may
    /// dedupe more aggressively than expected.
    pub fn cell_polygon(&self, i: usize) -> Option<Vec<(f64, f64)>> {
        // Fully collinear sites have no circumcenters (they lie at
        // infinity perpendicular to the line); their cells are exact
        // bisector strips clipped to the bounds.
        if self.delaunay.collinear().len() == self.delaunay.len() && self.delaunay.len() >= 2 {
            return self.strip_cell_polygon(i);
        }
        let clipped = self.clip(i)?;
        if clipped.len() < 4 {
            return None; // need at least 2 points (4 floats)
        }

        // Convert flat array to Vec<(f64, f64)>, removing duplicate closing point
        let mut result = Vec::new();
        let n = clipped.len();
        // Remove trailing duplicate of first point
        let eps = self.epsilon();
        let mut end = n;
        while end >= 4
            && (clipped[0] - clipped[end - 2]).abs() <= eps
            && (clipped[1] - clipped[end - 1]).abs() <= eps
        {
            end -= 2;
        }
        for i in (0..end).step_by(2) {
            // Skip consecutive duplicates
            if i >= 2
                && (clipped[i] - clipped[i - 2]).abs() <= eps
                && (clipped[i + 1] - clipped[i - 1]).abs() <= eps
            {
                continue;
            }
            result.push((clipped[i], clipped[i + 1]));
        }
        if result.len() < 3 {
            return None;
        }
        Some(result)
    }

    /// Exact cell for fully collinear sites: the perpendicular
    /// bisector strip between neighbouring sites along the line,
    /// clipped to the bounds rectangle. Coincident duplicates after
    /// the first own no cell, as in the generic path.
    fn strip_cell_polygon(&self, i: usize) -> Option<Vec<(f64, f64)>> {
        let delaunay = self.delaunay;
        if i >= delaunay.len() {
            return None;
        }
        let (xi, yi) = delaunay.point(i);
        if (0..i).any(|j| delaunay.point(j) == (xi, yi)) {
            return None;
        }
        // Unique sites in along-line (lexicographic) order.
        let mut unique: Vec<usize> = Vec::new();
        for &j in delaunay.collinear() {
            if unique
                .last()
                .is_none_or(|&last| delaunay.point(last) != delaunay.point(j))
            {
                unique.push(j);
            }
        }
        let rect = vec![
            (self.xmin, self.ymin),
            (self.xmax, self.ymin),
            (self.xmax, self.ymax),
            (self.xmin, self.ymax),
        ];
        if unique.len() < 2 {
            return Some(rect);
        }
        let (x0, y0) = delaunay.point(unique[0]);
        let (x1, y1) = delaunay.point(*unique.last().unwrap());
        let len = ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt();
        if len == 0.0 {
            return Some(rect);
        }
        let (ux, uy) = ((x1 - x0) / len, (y1 - y0) / len);
        let along = |j: usize| {
            let (x, y) = delaunay.point(j);
            (x - x0) * ux + (y - y0) * uy
        };
        let m = unique.iter().position(|&j| j == i)?;
        let s = along(i);
        let lo = if m == 0 {
            f64::NEG_INFINITY
        } else {
            0.5 * (along(unique[m - 1]) + s)
        };
        let hi = if m + 1 == unique.len() {
            f64::INFINITY
        } else {
            0.5 * (s + along(unique[m + 1]))
        };
        // Sutherland-Hodgman clip of the bounds rectangle against
        // lo <= s(p) <= hi, with s measured from the first site.
        let s_of = |p: (f64, f64)| (p.0 - x0) * ux + (p.1 - y0) * uy;
        let clip_half = |poly: Vec<(f64, f64)>, keep_above: bool, bound: f64| {
            let inside = |p: (f64, f64)| {
                if keep_above {
                    s_of(p) >= bound
                } else {
                    s_of(p) <= bound
                }
            };
            let mut out = Vec::new();
            if poly.is_empty() {
                return out;
            }
            let mut prev = *poly.last().unwrap();
            for curr in poly {
                if inside(curr) {
                    if !inside(prev) {
                        let t = (bound - s_of(prev)) / (s_of(curr) - s_of(prev));
                        out.push((
                            prev.0 + t * (curr.0 - prev.0),
                            prev.1 + t * (curr.1 - prev.1),
                        ));
                    }
                    out.push(curr);
                } else if inside(prev) {
                    let t = (bound - s_of(prev)) / (s_of(curr) - s_of(prev));
                    out.push((
                        prev.0 + t * (curr.0 - prev.0),
                        prev.1 + t * (curr.1 - prev.1),
                    ));
                }
                prev = curr;
            }
            out
        };
        let clipped = clip_half(clip_half(rect, true, lo), false, hi);
        // Inclusive half-plane bounds emit duplicate vertices when a
        // bisector passes through a box corner (intersection at
        // t == 0 or t == 1 next to the corner itself), and a bisector
        // grazing one corner emits that corner three times. Apply the
        // same epsilon deduplication as the generic cell path so
        // degenerate results collapse to None below.
        let eps = self.epsilon();
        let mut poly: Vec<(f64, f64)> = Vec::new();
        for p in clipped {
            if poly.last().is_none_or(|last: &(f64, f64)| {
                (p.0 - last.0).abs() > eps || (p.1 - last.1).abs() > eps
            }) {
                poly.push(p);
            }
        }
        while poly.len() > 1 {
            let first = poly[0];
            let last = *poly.last().unwrap();
            if (first.0 - last.0).abs() <= eps && (first.1 - last.1).abs() <= eps {
                poly.pop();
            } else {
                break;
            }
        }
        if poly.len() < 3 {
            return None;
        }
        Some(poly)
    }

    /// Iterate over all cell polygons.
    pub fn cell_polygons(&self) -> Vec<(usize, Vec<(f64, f64)>)> {
        (0..self.delaunay.len())
            .filter_map(|i| self.cell_polygon(i).map(|poly| (i, poly)))
            .collect()
    }

    /// Test if point (x, y) is inside cell i.
    ///
    /// Returns `false` (no panic) for out-of-bounds `i` or `NaN`
    /// coordinates.
    pub fn contains(&self, i: usize, x: f64, y: f64) -> bool {
        if i >= self.delaunay.len() {
            return false;
        }
        if x.is_nan() || y.is_nan() {
            return false;
        }
        self.delaunay.step(i, x, y) == i
    }

    // ========================================================================
    // Internal: cell construction and clipping (direct port of D3)
    // ========================================================================

    /// Construct the raw (unclipped) Voronoi cell for point i.
    /// Returns flat coordinates [x0, y0, x1, y1, ...] or None.
    /// Construct raw (unclipped) cell — exposed for debugging.
    /// Returns `None` when `i` is out of bounds.
    pub(crate) fn cell(&self, i: usize) -> Option<Vec<f64>> {
        if i >= self.delaunay.len() {
            return None;
        }
        let e0 = self.delaunay.inedges[i];
        if e0 == NO_EDGE {
            return None; // coincident point
        }
        let mut points = Vec::new();
        let mut e = e0;
        loop {
            let t = e / 3;
            points.push(self.circumcenters[t * 2]);
            points.push(self.circumcenters[t * 2 + 1]);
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
        Some(points)
    }

    /// Clip cell i to the bounding box.
    fn clip(&self, i: usize) -> Option<Vec<f64>> {
        // Degenerate: single point on hull
        if i == 0 && self.delaunay.hull.len() == 1 {
            return Some(vec![
                self.xmax, self.ymin, self.xmax, self.ymax, self.xmin, self.ymax, self.xmin,
                self.ymin,
            ]);
        }
        let points = self.cell(i)?;
        let v = i * 4;
        let has_vectors = self.vectors[v] != 0.0 || self.vectors[v + 1] != 0.0;
        if has_vectors {
            self.clip_infinite(
                i,
                &points,
                self.vectors[v],
                self.vectors[v + 1],
                self.vectors[v + 2],
                self.vectors[v + 3],
            )
        } else {
            self.clip_finite(i, &points)
        }
    }

    /// Clip a finite cell (interior point, not on hull).
    fn clip_finite(&self, i: usize, points: &[f64]) -> Option<Vec<f64>> {
        let n = points.len();
        let mut p: Option<Vec<f64>> = None;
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
                if let Some(ref mut pp) = p {
                    pp.push(x1);
                    pp.push(y1);
                } else {
                    p = Some(vec![x1, y1]);
                }
            } else {
                let seg;
                if c0 == 0 {
                    seg = self.clip_segment(x0, y0, x1, y1, c0, c1);
                    if seg.is_none() {
                        continue;
                    }
                    let s = seg.unwrap();
                    // s = [sx0, sy0, sx1, sy1], sx0=x0, sy0=y0 (unchanged)
                    let sx1 = s[2];
                    let sy1 = s[3];
                    e1 = self.edgecode(sx1, sy1);
                    if e0 != 0 && e1 != 0 {
                        {
                            let len = p.as_ref().unwrap().len();
                            self.edge(i, e0, e1, p.as_mut().unwrap(), len);
                        }
                    }
                    if let Some(ref mut pp) = p {
                        pp.push(sx1);
                        pp.push(sy1);
                    } else {
                        p = Some(vec![sx1, sy1]);
                    }
                } else {
                    seg = self.clip_segment(x1, y1, x0, y0, c1, c0);
                    if seg.is_none() {
                        continue;
                    }
                    let s = seg.unwrap();
                    let sx0 = s[2];
                    let sy0 = s[3];
                    let sx1 = s[0];
                    let sy1 = s[1];
                    e1 = self.edgecode(sx0, sy0);
                    if e0 != 0 && e1 != 0 {
                        {
                            let len = p.as_ref().unwrap().len();
                            self.edge(i, e0, e1, p.as_mut().unwrap(), len);
                        }
                    }
                    if let Some(ref mut pp) = p {
                        pp.push(sx0);
                        pp.push(sy0);
                    } else {
                        p = Some(vec![sx0, sy0]);
                    }
                    e1 = self.edgecode(sx1, sy1);
                    if e0 != 0 && e1 != 0 {
                        {
                            let len = p.as_ref().unwrap().len();
                            self.edge(i, e0, e1, p.as_mut().unwrap(), len);
                        }
                    }
                    if let Some(ref mut pp) = p {
                        pp.push(sx1);
                        pp.push(sy1);
                    } else {
                        p = Some(vec![sx1, sy1]);
                    }
                }
            }
        }

        if let Some(ref mut pp) = p {
            let e0 = e1;
            e1 = self.edgecode(pp[0], pp[1]);
            if e0 != 0 && e1 != 0 {
                let len = pp.len();
                self.edge(i, e0, e1, pp, len);
            }
        } else if self.contains(
            i,
            (self.xmin + self.xmax) / 2.0,
            (self.ymin + self.ymax) / 2.0,
        ) {
            return Some(vec![
                self.xmax, self.ymin, self.xmax, self.ymax, self.xmin, self.ymax, self.xmin,
                self.ymin,
            ]);
        }

        self.simplify(p)
    }

    /// Clip an infinite cell (hull point with exterior rays).
    fn clip_infinite(
        &self,
        i: usize,
        points: &[f64],
        vx0: f64,
        vy0: f64,
        vxn: f64,
        vyn: f64,
    ) -> Option<Vec<f64>> {
        let mut p = points.to_vec();

        // Project the incoming ray
        if let Some([px, py]) = self.project(p[0], p[1], vx0, vy0) {
            p.insert(0, py);
            p.insert(0, px);
        }

        // Project the outgoing ray
        let n = p.len();
        if let Some([px, py]) = self.project(p[n - 2], p[n - 1], vxn, vyn) {
            p.push(px);
            p.push(py);
        }

        if let Some(mut clipped) = self.clip_finite(i, &p) {
            // Walk corners
            let n = clipped.len();
            let mut c1 = self.edgecode(clipped[n - 2], clipped[n - 1]);
            let mut j = 0;
            while j < clipped.len() {
                let c0 = c1;
                c1 = self.edgecode(clipped[j], clipped[j + 1]);
                if c0 != 0 && c1 != 0 {
                    j = self.edge(i, c0, c1, &mut clipped, j);
                    // edge may have inserted points, recheck
                }
                j += 2;
            }
            self.simplify(Some(clipped))
        } else if self.contains(
            i,
            (self.xmin + self.xmax) / 2.0,
            (self.ymin + self.ymax) / 2.0,
        ) {
            Some(vec![
                self.xmin, self.ymin, self.xmax, self.ymin, self.xmax, self.ymax, self.xmin,
                self.ymax,
            ])
        } else {
            None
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
    /// `max(width, height)` with a floor of `1.0` so sub-unit boxes
    /// still get a usable absolute epsilon (see `epsilon`).
    fn bbox_scale(&self) -> f64 {
        let w = (self.xmax - self.xmin).abs();
        let h = (self.ymax - self.ymin).abs();
        w.max(h).max(1.0)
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

    /// Remove collinear points from the polygon.
    ///
    /// The 2D cross product `(j − i) × (k − i)` has units of area
    /// (`length²`), so the natural relative tolerance is
    /// `1e-9 · bbox_scale²`. The previous implementation used
    /// `eps² = (1e-9 · bbox_scale)²`, which is nine orders of magnitude
    /// tighter than intended and silently retained near-collinear
    /// vertices that should have been simplified.
    fn simplify(&self, p: Option<Vec<f64>>) -> Option<Vec<f64>> {
        let mut p = p?;
        if p.len() > 4 {
            let bbox = self.bbox_scale();
            let area_eps = bbox * bbox * 1e-9;
            let mut i = 0;
            while i < p.len() && p.len() > 4 {
                let j = (i + 2) % p.len();
                let k = (i + 4) % p.len();
                // 2D cross product for collinearity (axis-aligned or diagonal)
                let cross =
                    (p[j] - p[i]) * (p[k + 1] - p[i + 1]) - (p[j + 1] - p[i + 1]) * (p[k] - p[i]);
                if cross.abs() <= area_eps {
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
                return None;
            }
        }
        Some(p)
    }
}
