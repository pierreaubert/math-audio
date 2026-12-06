// Reference: https://www.mathematik.uni-konstanz.de/en/volkwein/python/oppy/Notebooks_Web/conOpt_mishrabird_box.html
use math_audio_test_functions::{
    get_function_metadata, mishras_bird_constraint, mishras_bird_objective,
};
use ndarray::array;

#[test]
fn mishra_bird_matches_reference_and_constraint() {
    let minimum = array![-3.130_246_8, -1.582_142_2];
    assert!((mishras_bird_objective(&minimum) + 106.764_536_7).abs() < 1e-6);
    assert!((mishras_bird_objective(&array![0.0, 0.0]) - std::f64::consts::E).abs() < 1e-12);
    assert!(mishras_bird_constraint(&minimum) < 0.0);
    assert!(mishras_bird_constraint(&array![0.0, 0.0]) > 0.0);
    let metadata = get_function_metadata();
    let meta = &metadata["mishras_bird_objective"];
    assert_eq!(meta.bounds, [(-10.0, 0.0), (-6.5, 0.0)]);
    assert_eq!(meta.inequality_constraints.len(), 1);
    assert!((meta.inequality_constraints[0])(&minimum) < 0.0);
    assert!((meta.inequality_constraints[0])(&array![0.0, 0.0]) > 0.0);
}
