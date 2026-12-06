//! Mishras Bird Objective test function

use ndarray::Array1;

/// Mishra's Bird objective function
pub fn mishras_bird_objective(x: &Array1<f64>) -> f64 {
    assert!(
        x.len() == 2,
        "mishras_bird_objective requires 2 dimensions, got {}",
        x.len()
    );
    let x1 = x[0];
    let x2 = x[1];
    x2.sin() * (1.0 - x1.cos()).powi(2).exp()
        + x1.cos() * (1.0 - x2.sin()).powi(2).exp()
        + (x1 - x2).powi(2)
}
