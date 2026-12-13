//! Wolfram cross-check: `DcBlocker` pole calculation, DC step decay, Nyquist
//! gain, and non-finite cutoff/input recovery.
//!
//! Oracle: `wolfram/dsp_dc_blocker.wls`. Tolerance `1e-4` (f32 IIR accumulation).

use math_audio_dsp::dc_blocker::DcBlocker;
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "dsp_dc_blocker";
const CASE_ID: &str = "math-qa.dsp-dc-blocker.v1";
const TOL: f64 = 1e-4;

#[test]
fn wolfram_dsp_dc_blocker() {
    let Some(ref_json) = reference(CASE, "dsp_dc_blocker.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let r_fallback: f64 = serde_json::from_value(ref_json["r_fallback"].clone()).unwrap();
    let step_indices: Vec<usize> =
        serde_json::from_value(ref_json["dc_step_indices"].clone()).unwrap();
    let step_expected: Vec<f64> =
        serde_json::from_value(ref_json["dc_step_48k_5hz"].clone()).unwrap();
    let nyq_48k: f64 = serde_json::from_value(ref_json["nyquist_gain_48k_5hz"].clone()).unwrap();
    let nyq_8k: f64 = serde_json::from_value(ref_json["nyquist_gain_8k_50hz"].clone()).unwrap();

    let mut max_err = 0.0_f64;

    // 1. Exact DC unit step response y[n] = R^n at 48 kHz, fc = 5 Hz
    let mut blocker = DcBlocker::new(1, 48_000, 5.0);
    let max_idx = *step_indices.last().unwrap();
    let mut y_samples = Vec::with_capacity(max_idx + 1);
    for _ in 0..=max_idx {
        y_samples.push(blocker.process_sample(1.0, 0));
    }
    for (&idx, &exp) in step_indices.iter().zip(step_expected.iter()) {
        let got = f64::from(y_samples[idx]);
        assert_close_abs(got, exp, TOL, &format!("DC step y[{idx}]"));
        max_err = max_err.max((got - exp).abs());
    }

    // 2. Nyquist steady-state magnitude 2 / (1 + R)
    for (sr, fc, exp, label) in [
        (48_000, 5.0, nyq_48k, "Nyquist gain 48k 5Hz"),
        (8_000, 50.0, nyq_8k, "Nyquist gain 8k 50Hz"),
    ] {
        let mut blk = DcBlocker::new(1, sr, fc);
        let mut last = 0.0_f32;
        for i in 0..40_000 {
            let x = if i % 2 == 0 { 1.0 } else { -1.0 };
            last = blk.process_sample(x, 0);
        }
        let got = f64::from(last.abs());
        assert_close_abs(got, exp, TOL, label);
        max_err = max_err.max((got - exp).abs());
    }

    // 3. NaN cutoff must fall back to R = 0.99999 (must NOT output NaN)
    let mut nan_cutoff = DcBlocker::new(1, 48_000, f32::NAN);
    let y0 = f64::from(nan_cutoff.process_sample(1.0, 0));
    let y1 = f64::from(nan_cutoff.process_sample(1.0, 0));
    assert_close_abs(y0, 1.0, TOL, "NaN cutoff step y[0]");
    assert_close_abs(y1, r_fallback, TOL, "NaN cutoff step y[1]");
    max_err = max_err.max((y0 - 1.0).abs()).max((y1 - r_fallback).abs());

    // 4. NaN / Inf sample must not permanently poison DcBlocker state
    let mut blk_nan = DcBlocker::new(1, 48_000, 5.0);
    for _ in 0..10 {
        blk_nan.process_sample(1.0, 0);
    }
    let _ = blk_nan.process_sample(f32::NAN, 0);
    let after_nan = blk_nan.process_sample(1.0, 0);
    assert!(
        after_nan.is_finite(),
        "DcBlocker poisoned by NaN: {after_nan}"
    );
    let _ = blk_nan.process_sample(f32::INFINITY, 0);
    let after_inf = blk_nan.process_sample(1.0, 0);
    assert!(
        after_inf.is_finite(),
        "DcBlocker poisoned by Inf: {after_inf}"
    );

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
