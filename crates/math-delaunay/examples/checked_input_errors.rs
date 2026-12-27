//! Checked constructors reject odd-length and non-finite input.

use math_delaunay::{CoordinateError, Delaunay};

fn main() {
    let odd = Delaunay::try_new(vec![0.0, 0.0, 1.0]);
    println!("odd length is_err: {}", odd.is_err());
    assert!(matches!(odd, Err(CoordinateError::OddLength)));

    let bad = Delaunay::try_from_points(&[(0.0, 0.0), (f64::NAN, 1.0)]);
    println!("non-finite is_err: {}", bad.is_err());
    assert!(matches!(bad, Err(CoordinateError::NonFinite { index: 2 })));

    let good = Delaunay::try_from_points(&[(0.0, 0.0), (1.0, 0.0), (0.5, 1.0)]).unwrap();
    println!("valid triangle: {} triangles", good.triangles().len() / 3);
    assert_eq!(good.len(), 3);
    assert!(!good.triangles().is_empty());
}
