//! Triangulate a 3 by 3 grid and inspect triangle and hull counts.

use math_delaunay::Delaunay;

fn main() {
    let mut points = Vec::new();
    for y in [0.0, 1.0, 2.0] {
        for x in [0.0, 1.0, 2.0] {
            points.push((x, y));
        }
    }
    let d = Delaunay::from_points(&points);
    let triangles = d.triangles();
    println!(
        "points: {}, triangles: {}, hull: {:?}",
        d.len(),
        triangles.len() / 3,
        d.hull()
    );
    assert_eq!(d.len(), 9);
    assert!(triangles.len().is_multiple_of(3));
    assert_eq!(triangles.len() / 3, 8);
    assert_eq!(d.hull().len(), 8);
    assert!(triangles.iter().all(|&i| i < 9));
    assert!(!d.neighbors(4).is_empty());
}
