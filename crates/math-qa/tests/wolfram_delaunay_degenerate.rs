//! Wolfram cross-check: Delaunay/Voronoi degenerate and thin-triangle invariants.
//!
//! Oracle: `wolfram/delaunay_degenerate.wls`.
//! Guards against:
//! 1. Single-point `step`/`find`/`contains` panicking and `neighbors` returning `[usize::MAX]`.
//! 2. Over-aggressive `circumcenter` cutoff collapsing thin valid triangles to centroid.
//! 3. Collinear `step`/`find`/`contains` getting stuck on the jittered triangulation.
//! 4. Signed zero `-0.0` vs `+0.0` losing a collinear Voronoi cell.

use math_delaunay::{Delaunay, Voronoi};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "delaunay_degenerate";
const CASE_ID: &str = "math-qa.delaunay-degenerate.v1";
const TOL: f64 = 1e-4;

fn polygon_area(poly: &[(f64, f64)]) -> f64 {
    let mut sum = 0.0;
    for i in 0..poly.len() {
        let (x1, y1) = poly[i];
        let (x2, y2) = poly[(i + 1) % poly.len()];
        sum += x1 * y2 - x2 * y1;
    }
    0.5 * sum.abs()
}

#[test]
fn wolfram_delaunay_degenerate() {
    let Some(ref_json) = reference(CASE, "delaunay_degenerate.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let mut max_err = 0.0_f64;

    // 1. Single point: no panic on step/find/contains, empty neighbors
    let d1 = Delaunay::from_points(&[(5.0, 5.0)]);
    let v1 = Voronoi::new(&d1, [0.0, 0.0, 10.0, 10.0]);
    assert_eq!(d1.step(0, 5.0, 5.0), 0);
    assert_eq!(d1.find(5.0, 5.0, 0), 0);
    assert!(v1.contains(0, 5.0, 5.0));
    assert!(d1.neighbors(0).is_empty());

    // 2. Thin valid triangle: exact circumcenter and Voronoi areas
    let d_thin = Delaunay::from_points(&[(0.0, 0.0), (1.0, 0.0), (0.5, 2e-10)]);
    let want_cc: [f64; 2] = serde_json::from_value(ref_json["thin_circumcenter"].clone()).unwrap();
    let got_cc = d_thin.circumcenter(0);
    let cc_rel_err =
        ((got_cc.0 - want_cc[0]).hypot(got_cc.1 - want_cc[1])) / want_cc[0].hypot(want_cc[1]);
    assert!(
        cc_rel_err < 1e-6,
        "thin circumcenter {got_cc:?} vs {want_cc:?} (rel {cc_rel_err:.3e})"
    );
    let v_thin = Voronoi::new(&d_thin, [0.0, 0.0, 1.0, 1.0]);
    let want_thin: Vec<f64> =
        serde_json::from_value(ref_json["thin_voronoi_areas"].clone()).unwrap();
    for (i, &w) in want_thin.iter().enumerate() {
        let g = v_thin.cell_polygon(i).map_or(0.0, |p| polygon_area(&p));
        assert_close_abs(g, w, TOL, &format!("thin triangle cell {i} area"));
        max_err = max_err.max((g - w).abs());
    }

    // 3. Closely spaced collinear points: exact nearest-site containment
    let d_col = Delaunay::from_points(&[
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0 + 2e-9, 0.0),
        (1.0 + 4e-9, 0.0),
        (2.0, 0.0),
    ]);
    let v_col = Voronoi::new(&d_col, [-1.0, -1.0, 3.0, 1.0]);
    assert!(!v_col.contains(1, 0.0, 0.0), "site 1 cannot contain site 0");
    assert_eq!(d_col.find(0.0, 0.0, 1), 0, "find(0, 0) from 1 must reach 0");

    // 4. Signed zero duplicate in collinear input: cell at (0, 0) must not disappear
    let d_sz = Delaunay::from_points(&[(0.0, 0.0), (5.0, 0.0), (10.0, 0.0), (0.0, -0.0)]);
    let v_sz = Voronoi::new(&d_sz, [0.0, 0.0, 10.0, 10.0]);
    let want_sz: Vec<f64> = serde_json::from_value(ref_json["signed_zero_areas"].clone()).unwrap();
    let got_sz_total: f64 = (0..4)
        .map(|i| v_sz.cell_polygon(i).map_or(0.0, |p| polygon_area(&p)))
        .sum();
    let want_sz_total: f64 = want_sz.iter().sum();
    assert_close_abs(got_sz_total, want_sz_total, TOL, "signed zero total area");
    max_err = max_err.max((got_sz_total - want_sz_total).abs());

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
