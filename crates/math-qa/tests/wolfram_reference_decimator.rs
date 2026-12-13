//! Wolfram cross-check: `downsample_reference` 127-tap Blackman windowed-sinc FIR.
//!
//! Oracle: `wolfram/reference_decimator.wls` (exact passband and stopband magnitude).
//! Multiplying non-center sinc taps by `2 * cutoff` twice collapsed stopband
//! rejection to -9.0 dB (2x) and -7.2 dB (4x) instead of < -110 dB.

use math_audio_analog::analysis::downsample_reference;
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "reference_decimator";
const CASE_ID: &str = "math-qa.reference-decimator.v1";
const TOL: f64 = 1e-3;

fn steady_state_gain(oversample: usize, norm_freq: f64) -> f64 {
    let n_high = 2048 * oversample;
    let input: Vec<f32> = (0..n_high)
        .map(|n| (2.0 * std::f64::consts::PI * norm_freq * n as f64).cos() as f32)
        .collect();
    let decimated = downsample_reference(&input, oversample).unwrap();
    // Skip 128 samples on each side so the 127-tap FIR is fully settled.
    let mid = &decimated[128..decimated.len() - 128];
    let rms = (mid.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / mid.len() as f64).sqrt();
    rms * std::f64::consts::SQRT_2
}

#[test]
fn wolfram_reference_decimator() {
    let Some(ref_json) = reference(CASE, "reference_decimator.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let values = ref_json["values"].clone();

    let cases = [
        ("m2_pass_0p05", 2usize, 0.05),
        ("m2_stop_0p35", 2, 0.35),
        ("m4_pass_0p05", 4, 0.05),
        ("m4_stop_0p25", 4, 0.25),
    ];

    let mut max_err = 0.0_f64;
    for (key, factor, freq) in cases {
        let want: f64 = serde_json::from_value(values[key].clone()).unwrap();
        let got = steady_state_gain(factor, freq);
        assert_close_abs(got, want, TOL, key);
        max_err = max_err.max((got - want).abs());
    }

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
