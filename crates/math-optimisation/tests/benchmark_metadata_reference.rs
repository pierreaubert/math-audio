use math_audio_optimisation::function_registry::FunctionRegistry;
use math_audio_test_functions::get_function_metadata;
use ndarray::Array1;

#[test]
fn registered_functions_match_declared_minima() {
    let registry = FunctionRegistry::new();
    let metadata = get_function_metadata();
    let mut mismatches = Vec::new();
    for (name, function) in registry.iter() {
        if let Some(meta) = metadata.get(name) {
            for (point, expected) in &meta.global_minima {
                let actual = function(&Array1::from_vec(point.clone()));
                let tolerance = 0.05_f64.max(expected.abs() * 0.01);
                if !actual.is_finite() || (actual - expected).abs() > tolerance {
                    mismatches.push(format!("{name}: expected {expected}, got {actual}"));
                }
            }
        }
    }
    mismatches.sort();
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}

#[test]
fn declared_minima_satisfy_declared_constraints() {
    let mut errors = Vec::new();
    for (name, meta) in get_function_metadata() {
        for (point, _) in &meta.global_minima {
            let point = Array1::from_vec(point.clone());
            for constraint in &meta.inequality_constraints {
                let value = constraint(&point);
                if !value.is_finite() || value > 1e-5 {
                    errors.push(format!("{name} {point:?}: inequality {value}"));
                }
            }
            for constraint in &meta.equality_constraints {
                let value = constraint(&point);
                if !value.is_finite() || value.abs() > 1e-5 {
                    errors.push(format!("{name} {point:?}: equality {value}"));
                }
            }
        }
    }
    errors.sort();
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}
