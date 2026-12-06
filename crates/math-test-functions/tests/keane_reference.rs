// Reference: https://link.springer.com/article/10.1007/s00158-025-03987-z
use math_audio_test_functions::{get_function_metadata, keanes_bump_constraint1};
use ndarray::array;

#[test]
fn keane_constraints_use_every_coordinate_and_metadata_excludes_infeasible_minimum() {
    assert!((keanes_bump_constraint1(&array![1.0, 1.0]) + 0.25).abs() < 1e-12);
    assert!((keanes_bump_constraint1(&array![1.0, 1.0, 1.0, 1.0, 0.5]) - 0.25).abs() < 1e-12);
    let metadata = get_function_metadata();
    let meta = &metadata["keanes_bump_objective"];
    assert_eq!(meta.inequality_constraints.len(), 2);
    assert!(meta.global_minima.is_empty());
    assert!((meta.inequality_constraints[0])(&array![1.393_249, 0.0]) > 0.0);
    assert!((meta.inequality_constraints[0])(&array![1.0, 1.0]) < 0.0);
}
