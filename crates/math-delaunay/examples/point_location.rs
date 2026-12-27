//! Nearest-site lookup with `Delaunay::find`.
//!
//! Run with:
//! ```shell
//! cargo run --release -p math-delaunay --example point_location
//! ```

use math_delaunay::Delaunay;

fn main() {
    // A triangle with an interior site.
    let points = vec![(0.0, 0.0), (4.0, 0.0), (2.0, 3.0), (2.0, 1.0), (1.0, 0.5)];
    let delaunay = Delaunay::from_points(&points);

    println!(
        "{} sites, {} triangles",
        delaunay.len(),
        delaunay.triangles().len() / 3
    );
    for &(x, y) in &points {
        println!(
            "site {}: ({x}, {y})",
            points.iter().position(|p| *p == (x, y)).unwrap()
        );
    }
    println!();

    // Warm the greedy descent from the previous answer, as intended.
    let mut start = 0;
    for query in [(3.9, 0.1), (2.1, 1.1), (0.2, 0.1), (1.9, 2.8), (1.1, 0.6)] {
        let hit = delaunay.find(query.0, query.1, start);
        start = hit;
        println!(
            "query ({:.1}, {:.1}) -> site {hit} at {:?}",
            query.0, query.1, points[hit]
        );
    }

    // The query sits almost on site 3, so it must win regardless of start.
    assert_eq!(delaunay.find(2.01, 1.02, 0), 3);
    assert_eq!(delaunay.find(2.01, 1.02, 4), 3);
}
