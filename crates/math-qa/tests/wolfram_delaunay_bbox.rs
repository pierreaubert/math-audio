//! Wolfram cross-check: odd-length flat coordinates keep complete pairs.
//!
//! Oracle: `wolfram/delaunay_bbox.wls` (bbox squared diagonal and
//! triangle area of the complete pairs only).

use math_delaunay::{Delaunay, Voronoi};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "delaunay_bbox";
const CASE_ID: &str = "math-qa.delaunay-bbox.v1";
const TOL: f64 = 1e-12;

#[test]
fn wolfram_delaunay_bbox() {
    let Some(ref_json) = reference(CASE, "delaunay_bbox.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let point_count: usize = serde_json::from_value(ref_json["point_count"].clone()).unwrap();
    let scale_sq: f64 = serde_json::from_value(ref_json["bbox_scale_sq"].clone()).unwrap();
    let expected_area: f64 = serde_json::from_value(ref_json["triangle_area"].clone()).unwrap();

    // Trailing 999.0 is documented as retained-but-not-a-point.
    let tri = Delaunay::new(vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 999.0]);
    assert_eq!(tri.len(), point_count);
    let triangles = tri.triangles();
    assert_eq!(triangles.len(), 3, "expected one triangle: {triangles:?}");
    let (ax, ay) = tri.point(triangles[0]);
    let (bx, by) = tri.point(triangles[1]);
    let (cx, cy) = tri.point(triangles[2]);
    let area = 0.5 * ((bx - ax) * (cy - ay) - (cx - ax) * (by - ay)).abs();
    assert_close_abs(area, expected_area, TOL, "triangle area");

    // Squared bbox diagonal over the complete pairs.
    let pts = tri.points();
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for i in 0..tri.len() {
        min_x = min_x.min(pts[2 * i]);
        max_x = max_x.max(pts[2 * i]);
        min_y = min_y.min(pts[2 * i + 1]);
        max_y = max_y.max(pts[2 * i + 1]);
    }
    let got_scale = (max_x - min_x).powi(2) + (max_y - min_y).powi(2);
    assert_close_abs(got_scale, scale_sq, TOL, "bbox scale sq");

    // Voronoi bounds sanitizing iterates the same flat array.
    let vor = Voronoi::new(&tri, [f64::NAN, f64::NAN, f64::NAN, f64::NAN]);
    assert!(
        vor.cell_polygons()
            .iter()
            .all(|(_, poly)| { poly.iter().all(|(x, y)| x.is_finite() && y.is_finite()) })
    );

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "area".to_string(),
        error: (area - expected_area)
            .abs()
            .max((got_scale - scale_sq).abs()),
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
