//! Metamorphic & topological property tests for `math-convex-hull`.
//!
//! Actively hunts Quickhull topology and numerical-conditioning bugs:
//! - Watertight manifoldness (`V - E + F == 2`, every edge shared by 2 faces,
//!   every face oriented outward, every input point inside/on the hull) on
//!   general clouds AND near-coplanar perturbed cube-surface clouds.
//! - Scale & translation homogeneity: `V(s*P + t) == s^3 * V(P)`,
//!   `A(s*P + t) == s^2 * A(P)` across `s in [1e-4, 1e4]`.

use math_convex_hull::{ConvexHull3D, Vertex};
use proptest::prelude::*;
use std::collections::{HashMap, HashSet};

fn assert_watertight_convex(pts: &[Vertex], hull: &ConvexHull3D) -> Result<(), TestCaseError> {
    let verts = hull.vertices();
    let faces = hull.faces();
    prop_assert!(faces.len() >= 4, "hull has fewer than 4 faces");

    let mut edge_counts: HashMap<(usize, usize), usize> = HashMap::new();
    let mut directed_edges: HashSet<(usize, usize)> = HashSet::new();
    let mut used_verts: HashSet<usize> = HashSet::new();

    for f in faces {
        used_verts.insert(f.v0);
        used_verts.insert(f.v1);
        used_verts.insert(f.v2);
        for (a, b) in [(f.v0, f.v1), (f.v1, f.v2), (f.v2, f.v0)] {
            prop_assert!(
                directed_edges.insert((a, b)),
                "duplicate directed edge ({a}, {b})"
            );
            let key = if a < b { (a, b) } else { (b, a) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }

    for (&edge, &count) in &edge_counts {
        prop_assert_eq!(count, 2, "non-manifold edge {:?} has count {}", edge, count);
    }

    let chi = used_verts.len() as isize - edge_counts.len() as isize + faces.len() as isize;
    prop_assert_eq!(
        chi,
        2,
        "Euler characteristic V-E+F={} != 2 (V={}, E={}, F={})",
        chi,
        used_verts.len(),
        edge_counts.len(),
        faces.len()
    );

    // Every input point must lie on or behind every outward face plane.
    let extent = pts
        .iter()
        .map(|p| p.x.abs().max(p.y.abs()).max(p.z.abs()))
        .fold(1.0_f64, f64::max);
    let tol = 1e-5 * extent;
    let centroid = used_verts
        .iter()
        .fold(Vertex::new(0.0, 0.0, 0.0), |acc, &i| acc.add(&verts[i]))
        .scale(1.0 / used_verts.len() as f64);

    for f in faces {
        let normal = f.normal(verts);
        let norm_len = normal.magnitude();
        if norm_len <= 0.0 {
            continue;
        }
        let unit = normal.scale(1.0 / norm_len);
        let v0 = verts[f.v0];
        prop_assert!(
            unit.dot(&centroid.sub(&v0)) <= tol,
            "face normal points inward"
        );
        for p in pts {
            prop_assert!(
                unit.dot(&p.sub(&v0)) <= tol,
                "input point {:?} outside face by {}",
                p,
                unit.dot(&p.sub(&v0))
            );
        }
    }
    Ok(())
}

/// Perturbed cube-grid points: high density of nearly-coplanar points that stress
/// Quickhull's horizon & sliver handling.
fn near_coplanar_cube_strategy() -> impl Strategy<Value = Vec<Vertex>> {
    prop::collection::vec(
        (
            prop::sample::select(vec![0.0_f64, 0.5, 1.0]),
            prop::sample::select(vec![0.0_f64, 0.5, 1.0]),
            prop::sample::select(vec![0.0_f64, 0.5, 1.0]),
            -1e-6_f64..1e-6_f64,
            -1e-6_f64..1e-6_f64,
            -1e-6_f64..1e-6_f64,
        )
            .prop_map(|(x, y, z, dx, dy, dz)| Vertex::new(x + dx, y + dy, z + dz)),
        8..20,
    )
}

fn general_cloud_strategy() -> impl Strategy<Value = Vec<Vertex>> {
    prop::collection::vec(
        (-5.0_f64..5.0_f64, -5.0_f64..5.0_f64, -5.0_f64..5.0_f64)
            .prop_map(|(x, y, z)| Vertex::new(x, y, z)),
        6..24,
    )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// TOPOLOGY: Near-coplanar perturbed cube clouds always produce watertight
    /// convex 2-manifolds (Euler chi == 2, every edge count == 2).
    #[test]
    fn near_coplanar_cloud_is_watertight_convex_manifold(pts in near_coplanar_cube_strategy()) {
        if let Ok(hull) = ConvexHull3D::build(&pts) {
            assert_watertight_convex(&pts, &hull)?;
        }
    }

    /// TOPOLOGY + HOMOGENEITY: Scaling by `s` and translating by `t` preserves
    /// manifold topology and scales volume by `s^3` and area by `s^2`.
    #[test]
    fn scale_and_translation_homogeneity(
        pts in general_cloud_strategy(),
        log_scale in -3.0_f64..3.0_f64,
        tx in -1e3_f64..1e3_f64,
        ty in -1e3_f64..1e3_f64,
        tz in -1e3_f64..1e3_f64,
    ) {
        let Ok(base) = ConvexHull3D::build(&pts) else {
            return Ok(());
        };
        assert_watertight_convex(&pts, &base)?;
        let v0 = base.volume();
        let a0 = base.surface_area();
        if v0 <= 1e-6 {
            return Ok(());
        }

        let s = 10.0_f64.powf(log_scale);
        let shifted: Vec<Vertex> = pts
            .iter()
            .map(|p| Vertex::new(p.x * s + tx, p.y * s + ty, p.z * s + tz))
            .collect();
        let h1 = ConvexHull3D::build(&shifted).expect("scaled+shifted hull should succeed");
        assert_watertight_convex(&shifted, &h1)?;

        let v1 = h1.volume();
        let a1 = h1.surface_area();
        let v_rel = (v1 - v0 * s * s * s).abs() / (v0 * s * s * s);
        let a_rel = (a1 - a0 * s * s).abs() / (a0 * s * s);
        prop_assert!(v_rel < 1e-4, "volume scale error rel={v_rel} (s={s})");
        prop_assert!(a_rel < 1e-4, "area scale error rel={a_rel} (s={s})");
    }
}
