//! Convex hull of a unit cube: volume 1 and surface area 6.

use math_convex_hull::Vertex;

fn main() {
    let mut vertices = Vec::new();
    for x in [0.0, 1.0] {
        for y in [0.0, 1.0] {
            for z in [0.0, 1.0] {
                vertices.push(Vertex::new(x, y, z));
            }
        }
    }
    let hull = math_convex_hull::ConvexHull3D::build(&vertices).unwrap();
    println!(
        "faces: {}, vertices: {}",
        hull.num_faces(),
        hull.num_vertices()
    );
    println!("volume: {:.6}", hull.volume());
    println!("surface area: {:.6}", hull.surface_area());
    assert_eq!(hull.num_vertices(), 8);
    assert!(hull.num_faces() >= 6);
    assert!((hull.volume() - 1.0).abs() < 1e-9);
    assert!((hull.surface_area() - 6.0).abs() < 1e-9);
}
