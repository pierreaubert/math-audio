//! Wolfram cross-check: `geometric_mean` on large FFT-sized arrays.
//!
//! Oracle: `wolfram/geometric_mean.wls`. Guards against `mantissas as f32`
//! overflowing to `+inf` for slices of >= 1088 elements.

use math_audio_dsp::audio_features::utils::geometric_mean;
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "geometric_mean";
const CASE_ID: &str = "math-qa.geometric-mean.v1";
const TOL: f64 = 1e-4;

#[test]
fn wolfram_geometric_mean() {
    let Some(ref_json) = reference(CASE, "geometric_mean.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let values = ref_json["values"].clone();

    let alt_half_two: Vec<f32> = (0..2048)
        .map(|i| if i % 2 == 0 { 0.5 } else { 2.0 })
        .collect();
    let geom_1_4: Vec<f32> = (0..2048)
        .map(|i| if i % 2 == 0 { 1.0 } else { 4.0 })
        .collect();

    let cases: [(&str, f32); 5] = [
        ("const_1p5_2048", geometric_mean(&vec![1.5_f32; 2048])),
        ("const_1p99_1088", geometric_mean(&vec![1.99_f32; 1088])),
        ("const_1p5_16384", geometric_mean(&vec![1.5_f32; 16384])),
        ("alt_half_two_2048", geometric_mean(&alt_half_two)),
        ("geom_1_4_2048", geometric_mean(&geom_1_4)),
    ];

    let mut max_err = 0.0f64;
    for (key, got) in cases {
        let want: f64 = serde_json::from_value(values[key].clone()).unwrap();
        assert!(got.is_finite(), "{key}: expected finite {want}, got {got}");
        assert_close_abs(f64::from(got), want, TOL, key);
        max_err = max_err.max((f64::from(got) - want).abs());
    }

    assert_eq!(geometric_mean(&[]), 0.0, "empty slice must not return NaN");

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "amplitude".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
