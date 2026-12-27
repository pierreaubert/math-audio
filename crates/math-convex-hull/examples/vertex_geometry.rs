//! Vertex arithmetic, spherical conversion, and the minimum-vertex error.

use math_convex_hull::{ConvexHull3D, Vertex};

fn main() {
    let a = Vertex::new(1.0, 0.0, 0.0);
    let b = Vertex::new(0.0, 1.0, 0.0);
    println!("distance: {:.6}", a.distance(&b));
    println!("dot: {:.6}", a.dot(&b));
    let cross = a.cross(&b);
    println!("cross: ({:.1}, {:.1}, {:.1})", cross.x, cross.y, cross.z);
    assert!((a.distance(&b) - std::f64::consts::SQRT_2).abs() < 1e-12);
    assert_eq!(a.dot(&b), 0.0);
    assert_eq!((cross.x, cross.y, cross.z), (0.0, 0.0, 1.0));

    let unit = Vertex::from_spherical_deg(0.0, 0.0, 1.0);
    println!(
        "from_spherical_deg(0, 0, 1): ({:.6}, {:.6}, {:.6})",
        unit.x, unit.y, unit.z
    );
    assert!((unit.magnitude() - 1.0).abs() < 1e-12);

    let too_few = vec![a, b, Vertex::new(0.0, 0.0, 1.0)];
    let err = ConvexHull3D::build(&too_few).unwrap_err();
    println!("error with 3 vertices: {err}");
    assert!(matches!(
        err,
        math_convex_hull::ConvexHullError::InsufficientVertices
    ));
}
