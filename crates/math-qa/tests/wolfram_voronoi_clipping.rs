//! Wolfram cross-check: Voronoi cell clipping on interior chords, infinite cells,
//! corner circumcenters, small cells in large boxes, and diagonal collinear corners.
//!
//! Oracle: `wolfram/voronoi_clipping.wls`.

use math_delaunay::{Delaunay, Voronoi};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "voronoi_clipping";
const CASE_ID: &str = "math-qa.voronoi-clipping.v1";
const TOL: f64 = 1e-6;

fn polygon_area(poly: &[(f64, f64)]) -> f64 {
    let mut sum = 0.0;
    for i in 0..poly.len() {
        let (x1, y1) = poly[i];
        let (x2, y2) = poly[(i + 1) % poly.len()];
        sum += x1 * y2 - x2 * y1;
    }
    0.5 * sum.abs()
}

fn cell_area(vor: &Voronoi<'_>, i: usize) -> f64 {
    vor.cell_polygon(i).map_or(0.0, |p| polygon_area(&p))
}

#[test]
fn wolfram_voronoi_clipping() {
    let Some(ref_json) = reference(CASE, "voronoi_clipping.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let mut max_err = 0.0_f64;

    // Case 1: interior chord clipping (stale e0 double edge() call bug)
    let tri1 = Delaunay::from_points(&[
        (5.0, 5.0),
        (-3.0, -3.0),
        (25.0, -15.0),
        (13.0, 13.0),
        (-15.0, 25.0),
    ]);
    let vor1 = Voronoi::new(&tri1, [0.0, 0.0, 10.0, 10.0]);
    let want1_s0: f64 = serde_json::from_value(ref_json["case1_site0_area"].clone()).unwrap();
    let want1_tot: f64 = serde_json::from_value(ref_json["case1_total_area"].clone()).unwrap();
    let got1_s0 = cell_area(&vor1, 0);
    let got1_tot: f64 = (0..5).map(|i| cell_area(&vor1, i)).sum();
    assert_close_abs(got1_s0, want1_s0, TOL, "case1 site 0 area");
    assert_close_abs(got1_tot, want1_tot, TOL, "case1 total area");
    max_err = max_err
        .max((got1_s0 - want1_s0).abs())
        .max((got1_tot - want1_tot).abs());

    // Case 2: mirror-symmetric infinite cells (premature simplify in clip_finite)
    let tri2 = Delaunay::from_points(&[(0.0, -5.0), (10.0, -5.0), (5.0, -4.0)]);
    let vor2 = Voronoi::new(&tri2, [0.0, 0.0, 10.0, 10.0]);
    let want2: Vec<f64> = serde_json::from_value(ref_json["case2_areas"].clone()).unwrap();
    for (i, &w) in want2.iter().enumerate() {
        let g = cell_area(&vor2, i);
        assert_close_abs(g, w, TOL, &format!("case2 site {i} area"));
        max_err = max_err.max((g - w).abs());
    }

    // Case 3: circumcenter on box corner, both rays exiting -> site 1 owns full box
    let tri3 = Delaunay::from_points(&[(-7.0, -1.0), (5.0, 5.0), (-1.0, -7.0)]);
    let vor3 = Voronoi::new(&tri3, [0.0, 0.0, 10.0, 10.0]);
    let want3: Vec<f64> = serde_json::from_value(ref_json["case3_areas"].clone()).unwrap();
    for (i, &w) in want3.iter().enumerate() {
        let g = cell_area(&vor3, i);
        assert_close_abs(g, w, TOL, &format!("case3 site {i} area"));
        max_err = max_err.max((g - w).abs());
    }

    // Case 4: small valid cell inside large bounding box (simplify global area_eps bug)
    let tri4 = Delaunay::from_points(&[
        (500.0, 500.0),
        (500.02, 500.0),
        (499.98, 500.0),
        (500.0, 500.02),
        (500.0, 499.98),
    ]);
    let vor4 = Voronoi::new(&tri4, [0.0, 0.0, 1000.0, 1000.0]);
    let want4: f64 = serde_json::from_value(ref_json["case4_site0_area"].clone()).unwrap();
    let got4 = cell_area(&vor4, 0);
    assert_close_abs(got4, want4, 1e-8, "case4 small square cell area");
    max_err = max_err.max((got4 - want4).abs());

    // Case 5a: diagonal collinear bisector grazing single corner (10, 10) -> site 2 must be None
    let tri5a = Delaunay::from_points(&[(0.0, 0.0), (5.0, 5.0), (15.0, 15.0)]);
    let vor5a = Voronoi::new(&tri5a, [0.0, 0.0, 10.0, 10.0]);
    assert!(
        vor5a.cell_polygon(2).is_none(),
        "corner-grazing collinear site 2 must return None, got {:?}",
        vor5a.cell_polygon(2)
    );
    let want5a: Vec<f64> = serde_json::from_value(ref_json["case5_graze_areas"].clone()).unwrap();
    for (i, &w) in want5a.iter().enumerate() {
        let g = cell_area(&vor5a, i);
        assert_close_abs(g, w, TOL, &format!("case5a site {i} area"));
        max_err = max_err.max((g - w).abs());
    }

    // Case 5b: diagonal collinear bisector passing through two box corners -> no duplicate vertices
    let tri5b = Delaunay::from_points(&[(-10.0, -10.0), (10.0, 10.0), (30.0, 30.0)]);
    let vor5b = Voronoi::new(&tri5b, [-10.0, -10.0, 10.0, 10.0]);
    let poly5b = vor5b.cell_polygon(0).expect("site 0 triangle cell");
    let want5b_verts: usize =
        serde_json::from_value(ref_json["case5_corner_site0_vertices"].clone()).unwrap();
    assert_eq!(
        poly5b.len(),
        want5b_verts,
        "corner-hitting bisector must not emit duplicate vertices: {poly5b:?}"
    );
    let want5b_area: f64 =
        serde_json::from_value(ref_json["case5_corner_site0_area"].clone()).unwrap();
    let got5b_area = polygon_area(&poly5b);
    assert_close_abs(got5b_area, want5b_area, TOL, "case5b site 0 area");
    max_err = max_err.max((got5b_area - want5b_area).abs());

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "area".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
