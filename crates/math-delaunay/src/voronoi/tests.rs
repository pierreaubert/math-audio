use crate::Delaunay;

use std::f64::consts::PI;

mod misc;

#[test]
fn test_voronoi_basic() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    for i in 0..3 {
        let cell = v.cell_polygon(i);
        assert!(cell.is_some(), "cell {i} should exist");
        let cell = cell.unwrap();
        assert!(
            cell.len() >= 3,
            "cell {i} should have >= 3 vertices, got {}",
            cell.len()
        );
    }
}

#[test]
fn test_voronoi_contains() {
    let points = vec![(2.0, 2.0), (8.0, 2.0), (5.0, 8.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    assert!(v.contains(0, 1.0, 1.0));
    assert!(v.contains(1, 9.0, 1.0));
}

/// Diagonal collinear points in a polygon should be simplified.
/// Three points on the line y = x should reduce to two points.
#[test]
fn test_simplify_diagonal_collinear() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    // Craft a polygon with a diagonal collinear middle point
    let poly = vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 0.0];
    let simplified = v.simplify(Some(poly));
    assert!(simplified.is_some());
    let s = simplified.unwrap();
    assert_eq!(
        s.len(),
        6,
        "should remove the middle diagonal collinear point, got {s:?}"
    );
}

/// Near-collinear (but not exactly collinear) middle point should still
/// be removed by `simplify` when its perpendicular offset from the line
/// is well within the area-scale epsilon. The OLD `eps²` threshold was
/// nine orders of magnitude tighter than intended, so this case
/// silently failed to simplify.
#[test]
fn test_simplify_near_collinear() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    // Bounding box scale = max(10, 10) = 10, area_eps = 10² · 1e-9 = 1e-7.
    // We offset the middle vertex perpendicular to y=x by ~5e-9, well
    // below 1e-7 but well above the OLD eps² ≈ 1e-16.
    let poly = vec![0.0, 0.0, 1.0, 1.0 + 5e-9, 2.0, 2.0, 3.0, 0.0];
    let simplified = v.simplify(Some(poly));
    assert!(simplified.is_some());
    let s = simplified.unwrap();
    assert_eq!(
        s.len(),
        6,
        "near-collinear middle point should be removed under the \
             area-scale epsilon, got {s:?}"
    );
}

/// Points computed near the clipping boundary should still be recognized as on-edge.
#[test]
fn test_edgecode_near_boundary() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    // A point that is mathematically exactly on xmin but computed with tiny fp error
    let code = v.edgecode(1e-15, 5.0);
    assert!(
        code != 0,
        "point extremely close to xmin should have an edge code"
    );
}

#[test]
fn test_voronoi_many_points() {
    let points: Vec<(f64, f64)> = (0..50)
        .map(|i| {
            let t = i as f64 / 49.0;
            (t * 100.0, 50.0 + 30.0 * (i as f64 * 0.3).sin())
        })
        .collect();
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 100.0, 100.0]);

    let mut cell_count = 0;
    for i in 0..50 {
        if v.cell_polygon(i).is_some() {
            cell_count += 1;
        }
    }
    assert!(
        cell_count >= 45,
        "should have >= 45 valid cells, got {cell_count}"
    );
}

/// Voronoi of sphere-minus-cylinder points.
/// Simulates the common pattern of excluding a region around the z-axis.
#[test]
fn test_voronoi_sphere_minus_cylinder() {
    let golden = (1.0 + 5.0_f64.sqrt()) / 2.0;
    let n = 150;
    let cyl_r = 0.3;
    let mut pts = Vec::new();

    for i in 0..n {
        let theta = 2.0 * PI * i as f64 / golden;
        let phi = (1.0 - 2.0 * (i as f64 + 0.5) / n as f64).acos();
        let x = phi.sin() * theta.cos();
        let y = phi.sin() * theta.sin();
        if (x * x + y * y).sqrt() < cyl_r {
            continue;
        }
        pts.push((theta % (2.0 * PI), PI / 2.0 - phi));
    }

    let d = Delaunay::from_points(&pts);
    let v = d.voronoi([0.0, -PI / 2.0, 2.0 * PI, PI / 2.0]);

    let mut valid = 0;
    let mut missing_reasons: Vec<String> = Vec::new();
    for (i, &(x, y)) in pts.iter().enumerate() {
        if v.cell_polygon(i).is_some() {
            valid += 1;
        } else {
            let inedge = d.inedges[i];
            let on_hull = d.hull.contains(&i);
            let has_cell = v.cell(i).is_some();
            let cell_len = v.cell(i).map(|c| c.len()).unwrap_or(0);
            missing_reasons.push(format!(
                    "  cell {i}: pt=({x:.3},{y:.3}) inedge={inedge} hull={on_hull} raw_cell={has_cell}(len={cell_len})"
                ));
        }
    }
    if !missing_reasons.is_empty() {
        eprintln!("Missing {} cells:", missing_reasons.len());
        for r in missing_reasons.iter().take(10) {
            eprintln!("{r}");
        }
    }
    eprintln!("sphere-minus-cylinder: {valid}/{} cells valid", pts.len());
    assert_eq!(
        valid,
        pts.len(),
        "ALL cells should be valid: {valid}/{}",
        pts.len()
    );
}

#[test]
fn test_regioncode_inside_and_outside() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    assert_eq!(v.regioncode(5.0, 5.0), 0b0000);
    assert_eq!(v.regioncode(-1.0, 5.0), 0b0001);
    assert_eq!(v.regioncode(11.0, 5.0), 0b0010);
    assert_eq!(v.regioncode(5.0, -1.0), 0b0100);
    assert_eq!(v.regioncode(5.0, 11.0), 0b1000);
}

#[test]
fn test_edgecode_on_boundaries() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    assert_eq!(v.edgecode(1e-12, 5.0), 0b0001);
    assert_eq!(v.edgecode(10.0 - 1e-12, 5.0), 0b0010);
    assert_eq!(v.edgecode(5.0, 1e-12), 0b0100);
    assert_eq!(v.edgecode(5.0, 10.0 - 1e-12), 0b1000);
    assert_eq!(v.edgecode(5.0, 5.0), 0b0000);
}

#[test]
fn test_bbox_scale_and_epsilon() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    assert!((v.bbox_scale() - 10.0).abs() < 1e-12);
    assert!((v.epsilon() - 1e-8).abs() < 1e-12);
}

#[test]
fn test_project_to_bottom_boundary() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    assert_eq!(v.project(5.0, 5.0, 0.0, -1.0), Some([5.0, 0.0]));
    assert_eq!(v.project(5.0, 5.0, 1.0, 0.0), Some([10.0, 5.0]));
    assert_eq!(v.project(5.0, 5.0, 0.0, 1.0), Some([5.0, 10.0]));
    assert_eq!(v.project(5.0, 5.0, -1.0, 0.0), Some([0.0, 5.0]));
}

#[test]
fn test_project_returns_none_when_already_outside() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    assert_eq!(v.project(5.0, -1.0, 0.0, -1.0), None);
    assert_eq!(v.project(11.0, 5.0, 1.0, 0.0), None);
}

#[test]
fn test_simplify_none_returns_none() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    assert!(v.simplify(None).is_none());
}

#[test]
fn test_simplify_short_polygon_unchanged() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    let poly = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
    let s = v.simplify(Some(poly.clone())).unwrap();
    assert_eq!(s, poly);
}

// ============================================================================
// Direct tests for internal Voronoi methods
// ============================================================================

#[test]
fn test_edge_walks_corners_clockwise() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    // Walk from bottom-left (0b0001) to bottom-right (0b0010)
    // via bottom-left corner (0b0101)
    let mut poly = vec![0.0, 5.0];
    let j = v.edge(0, 0b0001, 0b0010, &mut poly, 2);
    assert!(j >= 2, "edge should insert at least one corner point");
    // The inserted point should be near a corner of the bbox
    assert!(poly.len() >= 4, "poly should have grown");
}

#[test]
fn test_edge_e0_equals_e1_returns_immediately() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    let mut poly = vec![0.0, 0.0];
    let j = v.edge(0, 0b0101, 0b0101, &mut poly, 0);
    assert_eq!(j, 0, "edge with e0==e1 should return immediately");
    assert_eq!(poly.len(), 2, "poly should be unchanged");
}

#[test]
fn test_clip_segment_fully_inside() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    let seg = v.clip_segment(2.0, 2.0, 8.0, 8.0, 0, 0);
    assert!(seg.is_some());
    let s = seg.unwrap();
    assert!((s[0] - 2.0).abs() < 1e-9);
    assert!((s[1] - 2.0).abs() < 1e-9);
    assert!((s[2] - 8.0).abs() < 1e-9);
    assert!((s[3] - 8.0).abs() < 1e-9);
}

#[test]
fn test_clip_segment_fully_outside() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    // Both points outside left side
    let seg = v.clip_segment(-2.0, 5.0, -1.0, 5.0, 0b0001, 0b0001);
    assert!(
        seg.is_none(),
        "segment fully outside should be clipped away"
    );
}

#[test]
fn test_clip_segment_crossing_left_boundary() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    let seg = v.clip_segment(-2.0, 5.0, 5.0, 5.0, 0b0001, 0);
    assert!(seg.is_some());
    let s = seg.unwrap();
    assert!(
        (s[0] - 0.0).abs() < 1e-9,
        "clipped x0 should be on left boundary"
    );
    assert!((s[1] - 5.0).abs() < 1e-9);
    assert!((s[2] - 5.0).abs() < 1e-9);
    assert!((s[3] - 5.0).abs() < 1e-9);
}

#[test]
fn test_clip_segment_crossing_top_boundary() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    let seg = v.clip_segment(5.0, 5.0, 5.0, 15.0, 0, 0b1000);
    assert!(seg.is_some());
    let s = seg.unwrap();
    assert!(
        (s[3] - 10.0).abs() < 1e-9,
        "clipped y1 should be on top boundary"
    );
}

#[test]
fn test_clip_segment_flip_when_c0_less_than_c1() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    // c0=0b0001 (1), c1=0b1000 (8) → flip because 1 < 8
    let seg = v.clip_segment(-2.0, 5.0, 5.0, 15.0, 0b0001, 0b1000);
    assert!(seg.is_some());
    let s = seg.unwrap();
    // After flip, x0/y0 should correspond to the point that was originally x1/y1
    // because c0 < c1 triggers a swap. The result is returned flipped back.
    // Just verify it returns a valid segment within bounds.
    assert!(s[0] >= 0.0 && s[0] <= 10.0);
    assert!(s[1] >= 0.0 && s[1] <= 10.0);
    assert!(s[2] >= 0.0 && s[2] <= 10.0);
    assert!(s[3] >= 0.0 && s[3] <= 10.0);
}

#[test]
fn test_project_zero_direction_returns_none() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    assert_eq!(v.project(5.0, 5.0, 0.0, 0.0), None);
}

#[test]
fn test_project_from_center_to_all_boundaries() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    assert_eq!(v.project(5.0, 5.0, 0.0, -1.0), Some([5.0, 0.0]));
    assert_eq!(v.project(5.0, 5.0, 1.0, 0.0), Some([10.0, 5.0]));
    assert_eq!(v.project(5.0, 5.0, 0.0, 1.0), Some([5.0, 10.0]));
    assert_eq!(v.project(5.0, 5.0, -1.0, 0.0), Some([0.0, 5.0]));
}

#[test]
fn test_project_diagonal_to_corner() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    // From center, direction (1,1) should hit top or right boundary first
    let p = v.project(5.0, 5.0, 1.0, 1.0);
    assert!(p.is_some());
    let [px, py] = p.unwrap();
    // Should hit xmax=10 or ymax=10. Distance to xmax: 5, to ymax: 5, so corner.
    assert!((px - 10.0).abs() < 1e-9 || (py - 10.0).abs() < 1e-9);
}

#[test]
fn test_regioncode_corner_combinations() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    // bottom-left outside
    assert_eq!(v.regioncode(-1.0, -1.0), 0b0101);
    // bottom-right outside
    assert_eq!(v.regioncode(11.0, -1.0), 0b0110);
    // top-right outside
    assert_eq!(v.regioncode(11.0, 11.0), 0b1010);
    // top-left outside
    assert_eq!(v.regioncode(-1.0, 11.0), 0b1001);
}

#[test]
fn test_edgecode_on_corners() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    // Exact corners (within epsilon)
    assert_eq!(v.edgecode(1e-12, 1e-12), 0b0101);
    assert_eq!(v.edgecode(10.0 - 1e-12, 1e-12), 0b0110);
    assert_eq!(v.edgecode(10.0 - 1e-12, 10.0 - 1e-12), 0b1010);
    assert_eq!(v.edgecode(1e-12, 10.0 - 1e-12), 0b1001);
}

#[test]
fn test_clip_finite_interior_point() {
    let points = vec![(5.0, 5.0), (0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    // Point 0 is interior — its cell should be finite and clip_finite should handle it
    let cell = v.cell_polygon(0);
    assert!(cell.is_some(), "interior point should have a cell");
    let poly = cell.unwrap();
    assert!(poly.len() >= 3, "interior cell should be a polygon");
}

#[test]
fn test_clip_finite_all_points_outside() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    // A polygon completely outside the bbox should return None or be empty
    let outside = vec![20.0, 20.0, 25.0, 20.0, 25.0, 25.0];
    let clipped = v.clip_finite(0, &outside);
    assert!(
        clipped.is_none() || clipped.as_ref().unwrap().is_empty(),
        "fully outside polygon should produce no clipped result"
    );
}

#[test]
fn test_simplify_all_collinear_returns_none_or_short() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    // All points on a straight line — should simplify down to nothing or a segment
    let poly = vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0];
    let s = v.simplify(Some(poly));
    // simplify returns None if p becomes empty, or a short poly if not enough to simplify
    if let Some(p) = s {
        assert!(
            p.len() <= 4,
            "all-collinear poly should collapse to a segment"
        );
    }
}

#[test]
fn test_voronoi_new_and_accessors() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);

    assert_eq!(v.bounds(), [0.0, 0.0, 10.0, 10.0]);
    assert_eq!(v.xmin(), 0.0);
    assert_eq!(v.ymin(), 0.0);
    assert_eq!(v.xmax(), 10.0);
    assert_eq!(v.ymax(), 10.0);
    assert_eq!(v.delaunay().len(), 3);
    assert!(!v.circumcenters().is_empty());
    assert_eq!(v.vectors().len(), 3 * 4);
}

/// P1: `Voronoi::new` sanitizes non-finite bounds in all build modes
/// (previously a `debug_assert` only, so release silently kept garbage).
/// NaN components fall back to the triangulation's point bounding box.
#[test]
fn test_voronoi_new_sanitizes_nonfinite_bounds() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([f64::NAN, f64::NEG_INFINITY, 10.0, f64::NAN]);
    let [xmin, ymin, xmax, ymax] = v.bounds();
    assert!(xmin.is_finite() && ymin.is_finite() && xmax.is_finite() && ymax.is_finite());
    assert!(
        xmin < xmax && ymin < ymax,
        "bounds must be ordered, got {:?}",
        v.bounds()
    );
    // Finite components are kept, non-finite ones fall back to the points bbox.
    assert_eq!(xmax, 10.0);
    assert_eq!(xmin, 0.0);
    assert_eq!(ymin, 0.0);
    assert_eq!(ymax, 10.0);
    // The diagram is still usable.
    assert!(v.cell_polygon(0).is_some());
}

/// P1: reversed bounds are swapped, not kept as an inverted box.
#[test]
fn test_voronoi_new_sorts_reversed_bounds() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([10.0, 10.0, 0.0, 0.0]);
    assert_eq!(v.bounds(), [0.0, 0.0, 10.0, 10.0]);
}

/// P1: degenerate equal bounds are expanded to a strictly ordered box.
#[test]
fn test_voronoi_new_expands_degenerate_bounds() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([5.0, 0.0, 5.0, 10.0]);
    let [xmin, ymin, xmax, ymax] = v.bounds();
    assert!(
        xmin < xmax && ymin < ymax,
        "bounds must be strictly ordered, got {:?}",
        v.bounds()
    );
    assert_eq!((xmin, ymin), (5.0, 0.0));
}

/// P1: fully non-finite bounds on an empty triangulation fall back to
/// the unit box (no NaN leaks into the diagram).
#[test]
fn test_voronoi_new_all_nonfinite_bounds_fallback() {
    let d = Delaunay::new(vec![]);
    let v = d.voronoi([f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::NAN]);
    let [xmin, ymin, xmax, ymax] = v.bounds();
    assert!(xmin.is_finite() && ymin.is_finite() && xmax.is_finite() && ymax.is_finite());
    assert!(xmin < xmax && ymin < ymax);
}

/// P2: out-of-bounds cell queries return None/false instead of panicking.
#[test]
fn test_cell_polygon_and_contains_out_of_bounds() {
    let points = vec![(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 10.0, 10.0]);
    assert!(v.cell_polygon(d.len()).is_none());
    assert!(v.cell_polygon(usize::MAX).is_none());
    assert!(!v.contains(d.len(), 5.0, 5.0));
    assert!(!v.contains(usize::MAX, 5.0, 5.0));
}

/// Sub-unit boxes scale `bbox_scale` and `epsilon` proportionally without a 1.0 floor.
#[test]
fn test_bbox_scale_floor_for_subunit_box() {
    let points = vec![(0.0, 0.0), (1e-6, 0.0), (0.0, 1e-6)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 1e-6, 1e-6]);
    assert!(
        (v.bbox_scale() - 1e-6).abs() < 1e-18,
        "sub-unit box must scale proportionally, got {}",
        v.bbox_scale()
    );
    assert!(
        (v.epsilon() - 1e-15).abs() < 1e-27,
        "epsilon must scale proportionally, got {}",
        v.epsilon()
    );
}

#[test]
fn test_voronoi_bbox_scale_and_epsilon_small() {
    let points = vec![(0.0, 0.0), (1.0, 0.0), (0.5, 1.0)];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 1.0, 1.0]);

    assert!((v.bbox_scale() - 1.0).abs() < 1e-12);
    assert!((v.epsilon() - 1e-9).abs() < 1e-12);
}

#[test]
fn test_voronoi_collinear_strips_single_and_corner_clipping() {
    let poly_area = |poly: &[(f64, f64)]| -> f64 {
        let n = poly.len();
        let mut s = 0.0;
        for i in 0..n {
            let (x0, y0) = poly[i];
            let (x1, y1) = poly[(i + 1) % n];
            s += x0 * y1 - x1 * y0;
        }
        0.5 * s.abs()
    };

    // Single point covers full box
    let d1 = Delaunay::from_points(&[(2.0, 3.0)]);
    let v1 = d1.voronoi([0.0, 0.0, 10.0, 10.0]);
    let p1 = v1.cell_polygon(0).expect("single-point cell");
    assert!((poly_area(&p1) - 100.0).abs() < 1e-9);
    assert!(v1.contains(0, 5.0, 5.0));

    // Collinear diagonal sites with a duplicate site
    let pts_diag = [(0.0, 0.0), (5.0, 5.0), (10.0, 10.0), (5.0, 5.0)];
    let dd = Delaunay::from_points(&pts_diag);
    let vd = dd.voronoi([0.0, 0.0, 10.0, 10.0]);
    assert!(vd.cell_polygon(3).is_none()); // duplicate site yields None
    assert!(vd.cell_polygon(99).is_none());
    let total_diag: f64 = (0..3)
        .map(|i| poly_area(&vd.cell_polygon(i).expect("strip cell")))
        .sum();
    assert!((total_diag - 100.0).abs() < 1e-6);

    // All-coincident sites (degenerate len == 0 strip)
    let dc = Delaunay::from_points(&[(3.0, 4.0), (3.0, 4.0)]);
    let vc = dc.voronoi([0.0, 0.0, 10.0, 10.0]);
    assert!((poly_area(&vc.cell_polygon(0).unwrap()) - 100.0).abs() < 1e-9);
    assert!(vc.cell_polygon(1).is_none());

    // Circumcenter on box corner + chord clipping
    let d_corner = Delaunay::from_points(&[(2.0, 2.0), (2.0, -2.0), (-2.0, 2.0)]);
    let v_corner = d_corner.voronoi([0.0, 0.0, 10.0, 10.0]);
    let p_corner = v_corner.cell_polygon(0).expect("corner cell");
    assert!((poly_area(&p_corner) - 100.0).abs() < 1e-6);

    let d_chord = Delaunay::from_points(&[
        (5.0, 5.0),
        (25.0, 5.0),
        (-15.0, 5.0),
        (5.0, 25.0),
        (5.0, -15.0),
    ]);
    let v_chord = d_chord.voronoi([0.0, 0.0, 10.0, 10.0]);
    let p_chord = v_chord.cell_polygon(0).expect("chord cell");
    assert!((poly_area(&p_chord) - 100.0).abs() < 1e-6);
}

#[test]
fn test_voronoi_ulp_equal_bounds_above_2_pow_53_and_f64_max() {
    let d = Delaunay::from_points(&[(0.0, 0.0), (1.0, 0.0), (0.5, 1.0)]);

    for bounds in [
        [1e20, 0.0, 1e20, 1.0],
        [0.0, 1e20, 1.0, 1e20],
        [-1e20, 0.0, -1e20, 1.0],
        [f64::MAX, 0.0, f64::MAX, 1.0],
        [0.0, f64::MAX, 1.0, f64::MAX],
        [-f64::MAX, 0.0, -f64::MAX, 1.0],
    ] {
        let v = d.voronoi(bounds);
        assert!(
            v.xmin().is_finite()
                && v.ymin().is_finite()
                && v.xmax().is_finite()
                && v.ymax().is_finite(),
            "bounds {bounds:?} produced non-finite sanitized bounds {:?}",
            v.bounds()
        );
        assert!(
            v.xmin() < v.xmax(),
            "bounds {bounds:?} failed strict x ordering: {:?}",
            v.bounds()
        );
        assert!(
            v.ymin() < v.ymax(),
            "bounds {bounds:?} failed strict y ordering: {:?}",
            v.bounds()
        );
    }
}

#[test]
fn test_voronoi_sub_nanometer_box_preserves_cells_and_area() {
    let s = 1.0e-12_f64;
    let pts = [
        (0.2 * s, 0.2 * s),
        (0.8 * s, 0.2 * s),
        (0.8 * s, 0.8 * s),
        (0.2 * s, 0.8 * s),
        (0.5 * s, 0.5 * s),
    ];
    let d = Delaunay::from_points(&pts);
    let v = d.voronoi([0.0, 0.0, s, s]);
    let polys = v.cell_polygons();
    assert_eq!(
        polys.len(),
        pts.len(),
        "all 5 cells in 1e-12 box must survive clipping"
    );

    let total_area: f64 = polys
        .iter()
        .map(|(_, poly)| {
            assert!(poly.len() >= 3);
            let n = poly.len();
            let mut sum = 0.0;
            for k in 0..n {
                let (x0, y0) = poly[k];
                let (x1, y1) = poly[(k + 1) % n];
                sum += x0 * y1 - x1 * y0;
            }
            0.5 * sum.abs()
        })
        .sum();
    let expected = s * s;
    let rel_err = (total_area - expected).abs() / expected;
    assert!(
        rel_err < 1e-6,
        "sub-nanometer Voronoi area mismatch: got {total_area:e}, expected {expected:e}, rel_err={rel_err:e}"
    );
}
