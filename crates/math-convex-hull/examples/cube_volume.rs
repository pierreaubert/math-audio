//! Hull of a unit cube: 8 corners, volume 1, surface area 6.
//!
//! Run with:
//! ```shell
//! cargo run --release -p math-convex-hull --example cube_volume
//! ```

use math_convex_hull::{ConvexHull3D, testdata};

fn main() {
    let corners = testdata::cube_vertices(1.0);
    let hull = ConvexHull3D::build(&corners).expect("cube corners form a hull");

    println!("input vertices: {}", corners.len());
    println!("hull vertices:  {}", hull.num_vertices());
    println!("hull faces:     {}", hull.num_faces());
    println!("volume:         {:.12}", hull.volume());
    println!("surface area:   {:.12}", hull.surface_area());

    assert_eq!(hull.num_vertices(), 8);
    assert!((hull.volume() - 1.0).abs() < 1e-12);
    assert!((hull.surface_area() - 6.0).abs() < 1e-12);
    // The hull triangulates each of the 6 square faces into 2 triangles.
    assert_eq!(hull.num_faces(), 12);

    for face in hull.faces() {
        println!("face: {:?} -> {:?} -> {:?}", face.v0, face.v1, face.v2);
    }
}
