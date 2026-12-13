//! Metamorphic & geometric invariant property tests for `math-delaunay`.
//!
//! Checks:
//! - Clipped Voronoi cell areas partition the bounding box (`sum == box_area`)
//!   across general, small-scale, large-scale, duplicate, and collinear clouds.
//! - `Delaunay::find` matches brute-force nearest site on general and collinear sets.
//! - Every triangle's `circumcenter` is equidistant to all 3 vertices.
//! - Empty-circumcircle (Delaunay) property holds for every non-degenerate triangle.

use math_delaunay::Delaunay;
use proptest::prelude::*;

fn polygon_area(poly: &[(f64, f64)]) -> f64 {
    let n = poly.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let (x0, y0) = poly[i];
        let (x1, y1) = poly[(i + 1) % n];
        sum += x0 * y1 - x1 * y0;
    }
    0.5 * sum.abs()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// INVARIANT: Clipped Voronoi cells partition the bounding box across
    /// arbitrary scales (including sub-unit and large boxes).
    #[test]
    fn voronoi_areas_partition_box_across_scales(
        raw in prop::collection::vec((0.0_f64..1.0_f64, 0.0_f64..1.0_f64), 1..20),
        log_scale in -4.0_f64..4.0_f64,
    ) {
        let s = 10.0_f64.powf(log_scale);
        let pts: Vec<(f64, f64)> = raw.iter().map(|&(x, y)| (x * s, y * s)).collect();
        let d = Delaunay::from_points(&pts);
        let bounds = [-0.2 * s, -0.2 * s, 1.2 * s, 1.2 * s];
        let v = d.voronoi(bounds);
        let box_area = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1]);

        let mut total_area = 0.0;
        for i in 0..pts.len() {
            if let Some(poly) = v.cell_polygon(i) {
                let area = polygon_area(&poly);
                prop_assert!(area.is_finite() && area >= 0.0);
                // Every vertex must lie inside or on the box boundary.
                let tol = 1e-6 * s.max(1e-12);
                for &(px, py) in &poly {
                    prop_assert!(
                        px >= bounds[0] - tol && px <= bounds[2] + tol
                            && py >= bounds[1] - tol && py <= bounds[3] + tol,
                        "cell vertex ({px}, {py}) outside bounds {bounds:?}"
                    );
                }
                total_area += area;
            }
        }
        let rel_err = (total_area - box_area).abs() / box_area;
        prop_assert!(
            rel_err < 1e-4,
            "Voronoi area sum {total_area} != box_area {box_area} (rel={rel_err}, s={s}, n={})",
            pts.len()
        );
    }

    /// INVARIANT: Collinear sites on arbitrary angles & scales partition the box
    /// cleanly and `find` matches brute-force nearest neighbor.
    #[test]
    fn collinear_voronoi_and_find_invariants(
        ts in prop::collection::vec(-1.0_f64..1.0_f64, 1..12),
        angle in 0.0_f64..std::f64::consts::PI,
        log_scale in -4.0_f64..3.0_f64,
        qx in -1.5_f64..1.5_f64,
        qy in -1.5_f64..1.5_f64,
    ) {
        let s = 10.0_f64.powf(log_scale);
        let (ca, sa) = (angle.cos(), angle.sin());
        let pts: Vec<(f64, f64)> = ts.iter().map(|&t| (t * s * ca, t * s * sa)).collect();
        let d = Delaunay::from_points(&pts);
        let bounds = [-2.0 * s, -2.0 * s, 2.0 * s, 2.0 * s];
        let v = d.voronoi(bounds);
        let box_area = 16.0 * s * s;

        let total_area: f64 = (0..pts.len())
            .filter_map(|i| v.cell_polygon(i))
            .map(|p| polygon_area(&p))
            .sum();
        let rel_err = (total_area - box_area).abs() / box_area;
        prop_assert!(rel_err < 1e-4, "collinear area sum rel_err={rel_err}");

        let found = d.find(qx * s, qy * s, 0);
        prop_assert!(found < pts.len());
        let found_d2 = (pts[found].0 - qx * s).powi(2) + (pts[found].1 - qy * s).powi(2);
        let brute_d2 = pts
            .iter()
            .map(|&(x, y)| (x - qx * s).powi(2) + (y - qy * s).powi(2))
            .fold(f64::INFINITY, f64::min);
        prop_assert!(
            (found_d2 - brute_d2).abs() <= 1e-6 * s * s + 1e-12,
            "find() dist^2 {found_d2} != brute min {brute_d2}"
        );
    }

    /// INVARIANT: `find` matches brute-force nearest site and `circumcenter` is
    /// equidistant to all 3 triangle vertices with no strictly interior site.
    #[test]
    fn delaunay_find_circumcenter_and_empty_circle(
        pts in prop::collection::vec((-10.0_f64..10.0_f64, -10.0_f64..10.0_f64), 3..18),
        qx in -12.0_f64..12.0_f64,
        qy in -12.0_f64..12.0_f64,
    ) {
        let d = Delaunay::from_points(&pts);
        let found = d.find(qx, qy, 0);
        prop_assert!(found < pts.len());
        let found_d2 = (pts[found].0 - qx).powi(2) + (pts[found].1 - qy).powi(2);
        let brute_d2 = pts
            .iter()
            .map(|&(x, y)| (x - qx).powi(2) + (y - qy).powi(2))
            .fold(f64::INFINITY, f64::min);
        prop_assert!(
            found_d2 <= brute_d2 + 1e-9,
            "find() returned non-nearest site: found_d2={found_d2} > brute_d2={brute_d2}"
        );

        let tris = d.triangles();
        for t in 0..tris.len() / 3 {
            let (i0, i1, i2) = (tris[3 * t], tris[3 * t + 1], tris[3 * t + 2]);
            let (p0, p1, p2) = (pts[i0], pts[i1], pts[i2]);
            let cross = ((p1.0 - p0.0) * (p2.1 - p0.1) - (p1.1 - p0.1) * (p2.0 - p0.0)).abs();
            if cross < 1e-8 {
                continue;
            }
            let (cx, cy) = d.circumcenter(t);
            let r0 = (p0.0 - cx).hypot(p0.1 - cy);
            let r1 = (p1.0 - cx).hypot(p1.1 - cy);
            let r2 = (p2.0 - cx).hypot(p2.1 - cy);
            let tol = 1e-6 * r0.max(1.0);
            prop_assert!((r0 - r1).abs() <= tol && (r0 - r2).abs() <= tol);
            // Empty circumcircle property
            for (k, &(px, py)) in pts.iter().enumerate() {
                if k == i0 || k == i1 || k == i2 {
                    continue;
                }
                let rk = (px - cx).hypot(py - cy);
                prop_assert!(
                    rk >= r0 - 1e-5 * r0.max(1.0),
                    "point {k} inside circumcircle of tri {t}: rk={rk} < r={r0}"
                );
            }
        }
    }
}
