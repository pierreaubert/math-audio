//! Wolfram cross-check: 3D convex hull volume, area, convexity, and manifoldness
//! on near-coplanar and sliver point sets.
//!
//! Oracle: `wolfram/convex_hull_3d.wls`. Guards against:
//! - Case A: non-convex hull leaving input vertices strictly outside created faces.
//! - Case B: pinched horizon producing non-manifold edges (4 incident faces) and +66.7% volume error.
//! - Case C: dropped valid sliver horizon face tearing an open hole (`V - E + F = 1 != 2`).

use std::collections::{HashMap, HashSet};

use math_convex_hull::{ConvexHull3D, Vertex};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "convex_hull_3d";
const CASE_ID: &str = "math-qa.convex-hull-3d.v1";
const TOL: f64 = 1e-4;

fn assert_watertight_convex_manifold(label: &str, input: &[Vertex], hull: &ConvexHull3D) {
    let faces = hull.faces();
    let verts = hull.vertices();
    assert!(faces.len() >= 4, "{label}: too few faces ({})", faces.len());

    let mut edge_counts: HashMap<(usize, usize), usize> = HashMap::new();
    let mut directed: HashSet<(usize, usize)> = HashSet::new();
    let mut used_verts: HashSet<usize> = HashSet::new();
    for f in faces {
        let [a, b, c] = [f.v0, f.v1, f.v2];
        used_verts.insert(a);
        used_verts.insert(b);
        used_verts.insert(c);
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            *edge_counts.entry(key).or_insert(0) += 1;
            assert!(
                directed.insert((u, v)),
                "{label}: duplicate directed edge ({u}, {v})"
            );
        }
        // Convexity: every input vertex must be on or inside every face plane.
        let p0 = verts[a];
        let n = verts[b].sub(&p0).cross(&verts[c].sub(&p0));
        let mag = n.magnitude();
        if mag > 0.0 {
            let n = n.scale(1.0 / mag);
            for (idx, p) in input.iter().enumerate() {
                let sd = n.dot(&p.sub(&p0));
                assert!(
                    sd <= 1e-6,
                    "{label}: input vertex {idx} outside face ({a},{b},{c}) by {sd:.3e}"
                );
            }
        }
    }

    for (&edge, &count) in &edge_counts {
        assert_eq!(
            count, 2,
            "{label}: non-manifold or open boundary edge {edge:?} has incidence {count}"
        );
    }
    let chi = used_verts.len() as isize - edge_counts.len() as isize + faces.len() as isize;
    assert_eq!(
        chi,
        2,
        "{label}: Euler characteristic V-E+F = {chi} != 2 (V={}, E={}, F={})",
        used_verts.len(),
        edge_counts.len(),
        faces.len()
    );
}

#[test]
fn wolfram_convex_hull_3d() {
    let Some(ref_json) = reference(CASE, "convex_hull_3d.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let pts_a = vec![
        Vertex::new(0.0, 0.0, 0.0),
        Vertex::new(1.0, 0.0, 0.0),
        Vertex::new(0.0, 1.0, 0.0),
        Vertex::new(0.0, 0.0, 1.0),
        Vertex::new(1.0, 1.0, 0.0),
        Vertex::new(1.0, 1.0 - 1e-6, 1e-6),
        Vertex::new(0.0, 1.0, 1e-4),
    ];
    let pts_b = vec![
        Vertex::new(0.5000000346435421, 0.4999999798805345, 1.0000000372991371),
        Vertex::new(
            1.0000000000038902,
            1.4541849592414877e-11,
            -3.5556792197503253e-12,
        ),
        Vertex::new(
            0.9999999999963842,
            -1.6291578320706982e-10,
            0.49999999984623944,
        ),
        Vertex::new(0.9999999999146242, 7.569819468726226e-11, 0.999999999921249),
        Vertex::new(0.9999999997693069, 0.4999999996526921, 0.9999999995717366),
        Vertex::new(0.9999999998060689, 0.9999999998463268, 0.4999999998447154),
        Vertex::new(0.9999999994161892, 1.0000000005399663, 0.9999999990187822),
    ];
    let pts_c = vec![
        Vertex::new(
            1.9636621916544405e-11,
            -3.350846299562477e-12,
            -1.3490262574196635e-11,
        ),
        Vertex::new(
            -2.109670017749408e-08,
            1.000000041978833,
            -2.5042577125119557e-08,
        ),
        Vertex::new(
            0.4999999999773456,
            1.4479501905193872e-12,
            1.4794470428359733e-11,
        ),
        Vertex::new(
            1.000000000217926,
            -1.6985601059488708e-10,
            -2.854410805445258e-11,
        ),
        Vertex::new(
            0.9999999975521467,
            -8.125360786000927e-09,
            0.4999999902935301,
        ),
        Vertex::new(1.0000000000705351, 0.9999999999234774, 0.4999999998950077),
        Vertex::new(0.9999999997467672, 1.000000000301663, 0.9999999997023032),
    ];

    let mut max_err = 0.0_f64;
    for (label, pts, vol_key, area_key) in [
        ("case_a", &pts_a, "case_a_volume", "case_a_area"),
        ("case_b", &pts_b, "case_b_volume", "case_b_area"),
        ("case_c", &pts_c, "case_c_volume", "case_c_area"),
    ] {
        let hull = ConvexHull3D::build(pts).expect(label);
        assert_watertight_convex_manifold(label, pts, &hull);

        let want_v: f64 = serde_json::from_value(ref_json[vol_key].clone()).unwrap();
        let want_a: f64 = serde_json::from_value(ref_json[area_key].clone()).unwrap();
        let got_v = hull.volume();
        let got_a = hull.surface_area();
        assert_close_abs(got_v, want_v, TOL, vol_key);
        assert_close_abs(got_a, want_a, TOL, area_key);
        max_err = max_err
            .max((got_v - want_v).abs())
            .max((got_a - want_a).abs());
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "measure".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
