use math_convex_hull::{ConvexHull3D, ConvexHullError, Vertex};

#[test]
fn nonfinite_coordinates_are_rejected() {
    let tetrahedron = [
        Vertex::new(0.0, 0.0, 0.0),
        Vertex::new(1.0, 0.0, 0.0),
        Vertex::new(0.0, 1.0, 0.0),
        Vertex::new(0.0, 0.0, 1.0),
    ];
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut points = tetrahedron.to_vec();
        points.push(Vertex::new(value, 0.2, 0.2));
        assert!(
            matches!(
                ConvexHull3D::build(&points),
                Err(ConvexHullError::NonFiniteVertex { index: 4 })
            ),
            "accepted {value}"
        );
    }
}
