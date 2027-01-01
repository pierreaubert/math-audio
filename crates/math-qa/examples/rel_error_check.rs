//! Relative-error helpers and a checked-in golden lookup, without Wolfram.
//!
//! `reference()` resolves live from the Wolfram Engine when
//! `WOLFRAMSCRIPT` is set, and otherwise reads `wolfram/goldens/*.json`.
//! This example exercises both paths of the comparison helpers and one
//! golden lookup so the harness can be smoke-tested in CI.
//!
//! Run with:
//! ```shell
//! cargo run --release -p math-qa --example rel_error_check
//! ```

use math_qa::{assert_close, complex_rel_error, reference, rel_error};
use num_complex::Complex64;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Scalar relative error: exact agreement is 0, a zero reference is
    // infinite unless both sides are zero.
    assert_eq!(rel_error(2.0, 2.0), 0.0);
    assert!((rel_error(1.05, 1.0) - 0.05).abs() < 1e-12);
    assert!(rel_error(1.0, 0.0).is_infinite());
    assert!(rel_error(f64::NAN, 1.0).is_nan());
    assert_close(1.000_000_1, 1.0, 1e-5, "near-unit value");

    // Complex relative error uses the norm of the difference, not the
    // difference of the norms.
    let a = Complex64::new(1.0, 1.0);
    let b = Complex64::new(1.0, 0.0);
    assert!((complex_rel_error(a, b) - 1.0).abs() < 1e-12);
    assert_eq!(complex_rel_error(a, a), 0.0);

    // Golden lookup without a Wolfram Engine: pick any checked-in golden
    // by name and confirm it parses as JSON.
    let golden = reference("ad_biquad_variants", "ad_biquad_variants.wls")
        .ok_or("golden file is checked in")?;
    println!(
        "golden ad_biquad_variants: {}",
        golden
            .get("name")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("<no name>")
    );
    println!("rel_error and golden lookup OK");
    Ok(())
}
