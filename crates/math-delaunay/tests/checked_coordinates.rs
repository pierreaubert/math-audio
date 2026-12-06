use math_delaunay::{CoordinateError, Delaunay};

#[test]
fn checked_constructors_reject_malformed_coordinates() {
    assert!(matches!(
        Delaunay::try_new(vec![1.0]),
        Err(CoordinateError::OddLength)
    ));
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            Delaunay::try_from_points(&[(1.0, 2.0), (3.0, value)]),
            Err(CoordinateError::NonFinite { index: 3 })
        ));
    }
}

#[test]
fn checked_constructors_preserve_valid_coordinates() {
    let points = vec![0.0, 0.0, 2.0, 0.0, 0.0, 2.0];
    let triangulation = Delaunay::try_new(points.clone()).unwrap();
    assert_eq!(triangulation.points(), points);
    assert_eq!(triangulation.len(), 3);
    assert_eq!(triangulation.find(1.9, 0.0, 0), 1);
    assert!(Delaunay::try_new(Vec::new()).unwrap().is_empty());
}
