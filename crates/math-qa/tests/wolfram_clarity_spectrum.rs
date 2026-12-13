//! Wolfram cross-check: ISO 3382-1 clarity spectrum delay invariance.
//!
//! Oracle: `wolfram/clarity_spectrum.wls` (closed-form C50 and C80 for an
//! exponential decay with T60 = 0.5 s). Anchoring to direct sound arrival
//! rather than buffer index 0 keeps clarity invariant to a 60 ms leading delay.

use math_audio_dsp::analysis::compute_clarity_spectrum;
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "clarity_spectrum";
const CASE_ID: &str = "math-qa.clarity-spectrum.v1";
const TOL_DB: f64 = 0.5;

#[test]
fn wolfram_clarity_spectrum() {
    let Some(ref_json) = reference(CASE, "clarity_spectrum.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let t60: f64 = serde_json::from_value(ref_json["t60_s"].clone()).unwrap();
    let want_c50: f64 = serde_json::from_value(ref_json["c50_db"].clone()).unwrap();
    let want_c80: f64 = serde_json::from_value(ref_json["c80_db"].clone()).unwrap();

    let sr = 48_000.0_f64;
    let alpha = 3.0 * 10.0_f64.ln() / t60;
    let delay = (0.060 * sr) as usize; // 60 ms pre-delay (> 50 ms!)
    let total = (1.5 * sr) as usize;
    let mut ir = vec![0.0_f32; total];
    for (n, sample) in ir.iter_mut().enumerate().skip(delay) {
        let t = (n - delay) as f64 / sr;
        *sample = ((-alpha * t).exp() * (2.0 * std::f64::consts::PI * 1000.0 * t).sin()) as f32;
    }

    let freqs = [1000.0_f32];
    let (c50_a, c80_a) = compute_clarity_spectrum(&ir, sr as f32, &freqs);

    let mut max_err = 0.0_f64;
    for (label, got, want) in [
        (
            "compute_clarity_spectrum C50",
            f64::from(c50_a[0]),
            want_c50,
        ),
        (
            "compute_clarity_spectrum C80",
            f64::from(c80_a[0]),
            want_c80,
        ),
    ] {
        assert_close_abs(got, want, TOL_DB, label);
        max_err = max_err.max((got - want).abs());
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "dB".to_string(),
        error: max_err,
        tolerance: TOL_DB,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
