//! Convex hull of a unit tetrahedron: volume and face count.

use math_convex_hull::Vertex;

fn main() {
    let vertices = vec![
        Vertex::new(0.0, 0.0, 0.0),
        Vertex::new(1.0, 0.0, 0.0),
        Vertex::new(0.0, 1.0, 0.0),
        Vertex::new(0.0, 0.0, 1.0),
    ];
    let hull = math_convex_hull::ConvexHull3D::build(&vertices).unwrap();
    println!(
        "faces: {}, vertices: {}",
        hull.num_faces(),
        hull.num_vertices()
    );
    println!("volume: {:.6}", hull.volume());
    println!("surface area: {:.6}", hull.surface_area());
    assert_eq!(hull.num_faces(), 4);
    assert_eq!(hull.num_vertices(), 4);
    assert!((hull.volume() - 1.0 / 6.0).abs() < 1e-9);
    assert!(hull.surface_area() > 0.0);
}
