//! Wolfram cross-check: `HarmonicReport::distortion` and high-order bin folding.
//!
//! Oracle: `wolfram/analog_distortion.wls`.

use math_audio_analog::analysis::measure_harmonics;
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};
use std::f64::consts::TAU;

const CASE: &str = "analog_distortion";
const CASE_ID: &str = "math-qa.analog-distortion.v1";
const TOL: f64 = 1e-5;

#[test]
fn wolfram_analog_distortion() {
    let Some(ref_json) = reference(CASE, "analog_distortion.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let values = &ref_json["values"];

    let mut max_err = 0.0_f64;

    // Case 1: Nyquist-bin alias RMS & Parseval residual.
    let fs1 = 48_000.0_f64;
    let n1 = 8_usize;
    let x1: Vec<f32> = (0..n1)
        .map(|n| {
            ((TAU * 12_000.0 * n as f64 / fs1).cos() + 0.5 * if n % 2 == 0 { 1.0 } else { -1.0 })
                as f32
        })
        .collect();
    let rep1 = measure_harmonics(&x1, fs1 as f32, 12_000.0, 2).unwrap();
    let dist1 = rep1.distortion(&x1).unwrap();
    for (key, got) in [
        (
            "case1_h1_amp",
            f64::from(rep1.component(1).unwrap().amplitude),
        ),
        (
            "case1_h2_amp",
            f64::from(rep1.component(2).unwrap().amplitude),
        ),
        ("case1_alias_rms", f64::from(dist1.alias_rms)),
        ("case1_residual_rms", f64::from(dist1.residual_rms)),
        ("case1_thd_plus_n", f64::from(dist1.thd_plus_n)),
    ] {
        let want = values[key].as_f64().unwrap();
        assert_close_abs(got, want, TOL, key);
        max_err = max_err.max((got - want).abs());
    }

    // Case 2: Pure 8 kHz tone with H5 aliasing onto H1 bin.
    let fs2 = 48_000.0_f64;
    let n2 = 48_usize;
    let x2: Vec<f32> = (0..n2)
        .map(|n| (TAU * 8_000.0 * n as f64 / fs2).sin() as f32)
        .collect();
    let rep2 = measure_harmonics(&x2, fs2 as f32, 8_000.0, 5).unwrap();
    let dist2 = rep2.distortion(&x2).unwrap();
    for (key, got) in [
        ("case2_alias_rms", f64::from(dist2.alias_rms)),
        ("case2_thd", f64::from(dist2.thd)),
        ("case2_thd_plus_n", f64::from(dist2.thd_plus_n)),
    ] {
        let want = values[key].as_f64().unwrap();
        assert_close_abs(got, want, TOL, key);
        max_err = max_err.max((got - want).abs());
    }

    // Case 3: Huge-scale 1e20 signal (f32 squaring overflow guard).
    let fs3 = 48_000.0_f64;
    let n3 = 480_usize;
    let x3: Vec<f32> = (0..n3)
        .map(|n| {
            let phase = TAU * 1_000.0 * n as f64 / fs3;
            (1.0e20_f64 * (phase.cos() + 0.1 * (2.0 * phase).cos())) as f32
        })
        .collect();
    let rep3 = measure_harmonics(&x3, fs3 as f32, 1_000.0, 3).unwrap();
    let dist3 = rep3.distortion(&x3).unwrap();
    for (key, got) in [
        ("case3_thd", f64::from(dist3.thd)),
        ("case3_thd_plus_n", f64::from(dist3.thd_plus_n)),
    ] {
        let want = values[key].as_f64().unwrap();
        assert_close_abs(got, want, TOL, key);
        max_err = max_err.max((got - want).abs());
    }

    // Case 4: High-order folding & bin selection at 192 kHz, order 127.
    let fs4 = 192_000.0_f32;
    let f0_4 = 95_999.33_f32; // exact f32 value 95999.328125
    let zeros4 = vec![0.0_f32; 192_000];
    let rep4 = measure_harmonics(&zeros4, fs4, f0_4, 127).unwrap();
    let c127 = rep4.component(127).unwrap();
    let want_folded4 = values["case4_folded_hz"].as_f64().unwrap();
    let want_bin4 = values["case4_bin"].as_u64().unwrap() as usize;
    assert_close_abs(
        f64::from(c127.folded_frequency_hz),
        want_folded4,
        1e-2,
        "case4_folded_hz",
    );
    assert_eq!(c127.bin, want_bin4, "case4_bin mismatch");

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "ratio".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
