use math_convex_hull::{ConvexHull3D, Vertex};

#[test]
fn tetrahedron_volume_survives_scale_and_translation() {
    for (scale, offset) in [(1.0e-6, 0.0), (1.0, 1.0e12)] {
        let points = [
            Vertex::new(offset, offset, offset),
            Vertex::new(offset + scale, offset, offset),
            Vertex::new(offset, offset + scale, offset),
            Vertex::new(offset, offset, offset + scale),
        ];
        let hull = ConvexHull3D::build(&points)
            .unwrap_or_else(|e| panic!("scale={scale}, offset={offset}: {e}"));
        let expected = scale * scale * scale / 6.0;
        assert!(
            (hull.volume() - expected).abs() < expected * 1e-8,
            "scale={scale}, offset={offset}: {} vs {expected}",
            hull.volume()
        );
        assert_eq!(hull.num_faces(), 4);
        for face in hull.faces() {
            let magnitude = face.normal(hull.vertices()).magnitude();
            assert!(
                (magnitude - 1.0).abs() < 1e-12,
                "normal magnitude {magnitude}"
            );
        }
    }
}

#[test]
fn translated_cube_contains_every_input_point_for_each_permutation() {
    let offset = 1.0e12;
    let points: Vec<_> = (0..8)
        .map(|i| {
            Vertex::new(
                offset + f64::from(i & 1),
                offset + f64::from((i >> 1) & 1),
                offset + f64::from((i >> 2) & 1),
            )
        })
        .collect();
    for shift in 0..points.len() {
        let mut rotated = points.clone();
        rotated.rotate_left(shift);
        let hull = ConvexHull3D::build(&rotated).unwrap();
        assert!((hull.volume() - 1.0).abs() < 1e-12);
        assert_eq!(hull.num_faces(), 12);
        for face in hull.faces() {
            for point in &points {
                assert!(
                    !face.is_visible_from(point, hull.vertices()),
                    "shift={shift}, face={face:?}, point={point:?}"
                );
            }
        }
    }
}

#[test]
fn thin_tetrahedron_respects_extent_relative_tolerance() {
    for (height, accepted) in [(1.0e-8, true), (1.0e-12, false)] {
        let mut points = vec![
            Vertex::new(0.0, 0.0, 0.0),
            Vertex::new(1.0, 0.0, 0.0),
            Vertex::new(0.0, 1.0, 0.0),
            Vertex::new(0.0, 0.0, height),
        ];
        for _ in 0..4 {
            let hull = ConvexHull3D::build(&points);
            if accepted {
                let hull = hull.expect("tetrahedron exceeds the distance tolerance");
                assert!((hull.volume() - height / 6.0).abs() < height * 1e-12);
                assert_eq!(hull.num_faces(), 4);
            } else {
                assert!(
                    hull.is_err(),
                    "tetrahedron is thinner than the distance tolerance"
                );
            }
            points.rotate_left(1);
        }
    }
}

#[test]
fn extreme_scales_deduplicate_and_build_valid_hulls() {
    // Tiny scale (1e-150 and 1e-155) with exact duplicates: old eps_sq = eps*eps
    // underflows or cross-product magnitude underflows, failing to build or
    // failing to deduplicate.
    for scale in [1.0e-150_f64, 1.0e-155_f64] {
        let mut points = vec![
            Vertex::new(0.0, 0.0, 0.0),
            Vertex::new(scale, 0.0, 0.0),
            Vertex::new(0.0, scale, 0.0),
            Vertex::new(0.0, 0.0, scale),
        ];
        // Add exact duplicates of every vertex
        let dup = points.clone();
        points.extend(dup);

        let hull =
            ConvexHull3D::build(&points).unwrap_or_else(|e| panic!("scale={scale:e} failed: {e}"));
        assert_eq!(hull.num_faces(), 4, "scale={scale:e}");
        assert_eq!(
            hull.num_vertices(),
            4,
            "scale={scale:e}: duplicates must be removed"
        );
        for face in hull.faces() {
            let mag = face.normal(hull.vertices()).magnitude();
            assert!(
                (mag - 1.0).abs() < 1e-12,
                "scale={scale:e}: normal magnitude {mag}"
            );
        }
    }

    // Extreme large scales (1e150 and 1e165): old eps_sq = eps*eps overflows to
    // +INFINITY above ~1.35e164 (collapsing all vertices into 1) and cross
    // product magnitude overflows above 1e77.
    for scale in [1.0e150_f64, 1.0e165_f64] {
        let cube: Vec<Vertex> = (0..8)
            .map(|i| {
                Vertex::new(
                    f64::from(i & 1) * scale,
                    f64::from((i >> 1) & 1) * scale,
                    f64::from((i >> 2) & 1) * scale,
                )
            })
            .collect();
        let hull =
            ConvexHull3D::build(&cube).unwrap_or_else(|e| panic!("scale={scale:e} failed: {e}"));
        assert_eq!(hull.num_faces(), 12, "scale={scale:e}");
        assert_eq!(hull.num_vertices(), 8, "scale={scale:e}");
        for face in hull.faces() {
            let mag = face.normal(hull.vertices()).magnitude();
            assert!(
                (mag - 1.0).abs() < 1e-12,
                "scale={scale:e}: normal magnitude {mag}"
            );
        }
    }
}
