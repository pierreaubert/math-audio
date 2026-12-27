//! Build a Voronoi diagram for a square plus centre point and read one cell.

use math_delaunay::Delaunay;

fn main() {
    let points = vec![
        (0.0, 0.0),
        (2.0, 0.0),
        (2.0, 2.0),
        (0.0, 2.0),
        (1.0, 1.0),
    ];
    let d = Delaunay::from_points(&points);
    let v = d.voronoi([0.0, 0.0, 2.0, 2.0]);
    println!("bounds: {:?}", v.bounds());
    println!("circumcenters: {}", v.circumcenters().len());
    let cell = v.cell_polygon(0).expect("corner cell");
    println!("cell 0: {cell:?}");
    assert_eq!(v.bounds(), [0.0, 0.0, 2.0, 2.0]);
    assert_eq!(v.circumcenters().len(), d.triangles().len() / 3 * 2);
    assert!(cell.len() >= 3);
    assert!(cell.iter().all(|(x, y)| (0.0..=2.0).contains(x) && (0.0..=2.0).contains(y)));
}
