//! Wolfram cross-check: `reflect_pad` (including `pad >= len`, `len = 0, 1`)
//! and `convolve` (including empty input/kernel error handling).
//!
//! Oracle: `wolfram/dsp_reflect_pad_convolve.wls`.

use math_audio_dsp::audio_features::utils::{convolve, reflect_pad};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};
use ndarray::Array1;

const CASE: &str = "dsp_reflect_pad_convolve";
const CASE_ID: &str = "math-qa.dsp-reflect-pad-convolve.v1";
const TOL: f64 = 1e-6;

#[test]
fn wolfram_dsp_reflect_pad_convolve() {
    let Some(ref_json) = reference(CASE, "dsp_reflect_pad_convolve.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let mut max_err = 0.0_f64;

    let reflect_cases: [(&str, &[f32], usize); 6] = [
        ("reflect_2_pad2", &[0.0, 1.0], 2),
        ("reflect_2_pad5", &[0.0, 1.0], 5),
        ("reflect_3_pad4", &[10.0, 20.0, 30.0], 4),
        ("reflect_1_pad3", &[42.0], 3),
        ("reflect_4_pad0", &[1.0, 2.0, 3.0, 4.0], 0),
        ("reflect_0_pad2", &[], 2),
    ];

    for (key, input, pad) in reflect_cases {
        let want: Vec<f64> = serde_json::from_value(ref_json[key].clone()).unwrap();
        let got = reflect_pad(input, pad);
        assert_eq!(got.len(), want.len(), "{key} length mismatch");
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            let gf = f64::from(g);
            assert_close_abs(gf, w, TOL, &format!("{key}[{i}]"));
            max_err = max_err.max((gf - w).abs());
        }
    }

    // FFT convolution cases
    let want_smooth: Vec<f64> = serde_json::from_value(ref_json["conv_smooth"].clone()).unwrap();
    let got_smooth = convolve(
        &Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0]),
        &Array1::from_vec(vec![0.25, 0.5, 0.25]),
    )
    .expect("conv_smooth");
    assert_eq!(got_smooth.len(), want_smooth.len());
    for (i, (&g, &w)) in got_smooth.iter().zip(want_smooth.iter()).enumerate() {
        assert_close_abs(g, w, TOL, &format!("conv_smooth[{i}]"));
        max_err = max_err.max((g - w).abs());
    }

    let want_short: Vec<f64> = serde_json::from_value(ref_json["conv_short_in"].clone()).unwrap();
    let got_short = convolve(
        &Array1::from_vec(vec![2.0]),
        &Array1::from_vec(vec![3.0, 4.0, 5.0]),
    )
    .expect("conv_short_in");
    assert_eq!(got_short.len(), want_short.len());
    for (i, (&g, &w)) in got_short.iter().zip(want_short.iter()).enumerate() {
        assert_close_abs(g, w, TOL, &format!("conv_short_in[{i}]"));
        max_err = max_err.max((g - w).abs());
    }

    // Empty input / empty kernel must return Err rather than panicking on usize underflow
    assert!(convolve(&Array1::zeros(0), &Array1::from_vec(vec![1.0])).is_err());
    assert!(convolve(&Array1::from_vec(vec![1.0]), &Array1::zeros(0)).is_err());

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
