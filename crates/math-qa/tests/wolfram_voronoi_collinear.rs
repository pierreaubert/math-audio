//! Wolfram cross-check: Voronoi cells of collinear sites are strips.
//!
//! Oracle: `wolfram/voronoi_collinear.wls` (bisector strips clipped
//! to the bounds; every site owns a cell of positive area).

use math_delaunay::{Delaunay, Voronoi};
use math_qa::{QaResult, emit_result, provenance, reference};

const CASE: &str = "voronoi_collinear";
const CASE_ID: &str = "math-qa.voronoi-collinear.v1";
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

fn check(sites: &[f64], bounds: [f64; 4], expected: &[f64], max_err: &mut f64) {
    let tri = Delaunay::new(sites.to_vec());
    let vor = Voronoi::new(&tri, bounds);
    assert_eq!(expected.len(), tri.len());
    for (i, want) in expected.iter().enumerate() {
        let cell = vor.cell_polygon(i);
        if *want == 0.0 {
            assert!(
                cell.is_none(),
                "site {i}: zero-area strip must own no cell, got {cell:?}"
            );
            continue;
        }
        let poly = cell.unwrap_or_else(|| panic!("site {i} must own a cell"));
        // No duplicate consecutive (or wrap-around) vertices, as the
        // generic cell path guarantees after epsilon deduplication.
        for w in 0..poly.len() {
            let a = poly[w];
            let b = poly[(w + 1) % poly.len()];
            assert!(
                (a.0 - b.0).abs() > 1e-12 || (a.1 - b.1).abs() > 1e-12,
                "site {i}: duplicate vertex {a:?} at position {w}"
            );
        }
        let got = polygon_area(&poly);
        let err = (got - want).abs();
        assert!(
            err <= TOL,
            "site {i}: cell area {got} vs strip area {want} (err {err:.3e})"
        );
        *max_err = max_err.max(err);
    }
}

#[test]
fn wolfram_voronoi_collinear() {
    let Some(ref_json) = reference(CASE, "voronoi_collinear.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let areas3: Vec<f64> = serde_json::from_value(ref_json["areas3"].clone()).unwrap();
    let areas4: Vec<f64> = serde_json::from_value(ref_json["areas4"].clone()).unwrap();
    let areas_diag: Vec<f64> = serde_json::from_value(ref_json["areas_diag"].clone()).unwrap();
    let areas_hit: Vec<f64> = serde_json::from_value(ref_json["areas_corner_hit"].clone()).unwrap();
    let areas_graze: Vec<f64> =
        serde_json::from_value(ref_json["areas_corner_graze"].clone()).unwrap();

    let mut max_err = 0.0f64;
    check(
        &[0.0, 0.0, 1.0, 0.0, 2.0, 0.0],
        [-1.0, -1.0, 3.0, 1.0],
        &areas3,
        &mut max_err,
    );
    check(
        &[0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0],
        [-1.0, -1.0, 4.0, 1.0],
        &areas4,
        &mut max_err,
    );
    // Diagonal sites, a bisector through both box corners, and a
    // bisector grazing a single corner (zero-area strip owns no cell).
    check(
        &[0.0, 0.0, 1.0, 1.0, 2.0, 2.0],
        [-1.0, -1.0, 3.0, 3.0],
        &areas_diag,
        &mut max_err,
    );
    check(
        &[-10.0, -10.0, 10.0, 10.0, 30.0, 30.0],
        [-10.0, -10.0, 10.0, 10.0],
        &areas_hit,
        &mut max_err,
    );
    check(
        &[0.0, 0.0, 5.0, 5.0, 15.0, 15.0],
        [0.0, 0.0, 10.0, 10.0],
        &areas_graze,
        &mut max_err,
    );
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
