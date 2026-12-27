//! Relative error helpers, including the zero and NaN rules.

use math_qa::{assert_close, complex_rel_error, rel_error};
use num_complex::Complex64;

fn main() {
    println!("rel_error(1.1, 1.0) = {:.3}", rel_error(1.1, 1.0));
    assert!((rel_error(1.1, 1.0) - 0.1).abs() < 1e-12);
    assert_eq!(rel_error(1.0, 1.0), 0.0);
    assert_eq!(rel_error(0.0, 0.0), 0.0);
    assert!(rel_error(1.0, 0.0).is_infinite());
    assert!(rel_error(f64::NAN, 1.0).is_nan());

    let a = Complex64::new(1.0, 0.0);
    let b = Complex64::new(1.1, 0.0);
    assert!((complex_rel_error(a, b) - 0.1 / 1.1).abs() < 1e-12);
    assert_eq!(complex_rel_error(a, a), 0.0);
    assert_close(1.1, 1.0, 0.2, "example tolerance");
    println!("assert_close passed for 1.1 against 1.0 at tolerance 0.2");
}
