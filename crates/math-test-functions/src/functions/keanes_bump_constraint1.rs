//! Keanes Bump Constraint1 test function

use ndarray::Array1;

/// First constraint for Keane's bump function: product(x_i) >= 0.75.
/// Returns a nonpositive value when satisfied.
pub fn keanes_bump_constraint1(x: &Array1<f64>) -> f64 {
    let product: f64 = x.iter().product();
    0.75 - product // Constraint: product >= 0.75, so violation is 0.75 - product
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn satisfied_when_first_four_product_is_large_enough() {
        let x = Array1::from(vec![1.0, 1.0, 1.0, 1.0]);
        assert!(keanes_bump_constraint1(&x) <= 0.0);
    }

    #[test]
    fn all_coordinates_contribute_to_the_product() {
        assert_eq!(
            keanes_bump_constraint1(&Array1::from(vec![1.0, 1.0])),
            -0.25
        );
        assert_eq!(
            keanes_bump_constraint1(&Array1::from(vec![1.0, 1.0, 1.0, 1.0, 0.5])),
            0.25
        );
    }
}
