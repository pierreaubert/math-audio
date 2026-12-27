//! Voronoi cells of a jittered grid of sites.
//!
//! Every cell is clipped to the `[0, 0, 4, 4]` bounds, so the cell areas
//! sum to the full bounds area. Interior cells are the largest.
//!
//! Run with:
//! ```shell
//! cargo run --release -p math-delaunay --example voronoi_cells
//! ```

use math_delaunay::Delaunay;

fn polygon_area(poly: &[(f64, f64)]) -> f64 {
    let mut area = 0.0;
    for i in 0..poly.len() {
        let (x1, y1) = poly[i];
        let (x2, y2) = poly[(i + 1) % poly.len()];
        area += x1 * y2 - x2 * y1;
    }
    area.abs() / 2.0
}

fn main() {
    // 3x3 grid with a small deterministic jitter.
    let mut points = Vec::new();
    for row in 0..3 {
        for col in 0..3 {
            points.push((
                col as f64 + 0.5 + 0.1 * ((row * 3 + col) % 2) as f64,
                row as f64 + 0.5 - 0.05 * ((row + col) % 2) as f64,
            ));
        }
    }

    let delaunay = Delaunay::from_points(&points);
    let voronoi = delaunay.voronoi([0.0, 0.0, 4.0, 4.0]);

    let mut total = 0.0;
    for (i, poly) in voronoi.cell_polygons() {
        let area = polygon_area(&poly);
        total += area;
        println!(
            "site {i}: ({:.2}, {:.2}) -> {} vertices, area {area:.4}",
            points[i].0,
            points[i].1,
            poly.len()
        );
    }
    println!("sum of cell areas: {total:.6} (bounds area: 16)");
    assert!((total - 16.0).abs() < 1e-9);
}
