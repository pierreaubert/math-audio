//! Wolfram cross-check: small-N window coherent gain and log-chirp deconvolution.
//!
//! Oracle: `wolfram/analog_window_chirp.wls`.

use math_audio_analog::analysis::{WindowKind, deconvolve_log_chirp, measure_harmonics_windowed};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "analog_window_chirp";
const CASE_ID: &str = "math-qa.analog-window-chirp.v1";
const TOL: f64 = 1e-5;

#[test]
fn wolfram_analog_window_chirp() {
    let Some(ref_json) = reference(CASE, "analog_window_chirp.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let mut max_err = 0.0_f64;

    for entry in ref_json["small_n"].as_array().unwrap() {
        let win_name = entry["window"].as_str().unwrap();
        let window = match win_name {
            "Rectangular" => WindowKind::Rectangular,
            "Hann" => WindowKind::Hann,
            "Blackman" => WindowKind::Blackman,
            "FlatTop" => WindowKind::FlatTop,
            other => panic!("unknown window {other}"),
        };
        let n = entry["n"].as_u64().unwrap() as usize;
        let want_cg = entry["coherent_gain"].as_f64().unwrap();
        let want_dc = entry["dc_amplitude"].as_f64().unwrap();

        let ones = vec![1.0_f32; n];
        let report = measure_harmonics_windowed(&ones, 48_000.0, 1_000.0, 1, window).unwrap();
        let got_cg = f64::from(report.convention.coherent_gain);
        let got_dc = f64::from(report.dc_amplitude);

        assert_close_abs(got_cg, want_cg, TOL, &format!("{win_name} N={n} cg"));
        assert_close_abs(got_dc, want_dc, TOL, &format!("{win_name} N={n} dc"));
        max_err = max_err
            .max((got_cg - want_cg).abs())
            .max((got_dc - want_dc).abs());
    }

    let deconv1 = deconvolve_log_chirp(&[2.0], &[1.0], 48_000).unwrap();
    assert_eq!(deconv1.fft_size, 1);
    assert_eq!(deconv1.impulse_response.len(), 1);
    let want_n1 = ref_json["deconv_n1_ir0"].as_f64().unwrap();
    let got_n1 = f64::from(deconv1.impulse_response[0]);
    assert_close_abs(got_n1, want_n1, TOL, "deconv_n1_ir0");
    max_err = max_err.max((got_n1 - want_n1).abs());

    let mut x16 = vec![0.0_f32; 16];
    x16[0] = 1.0;
    let mut y16 = vec![0.0_f32; 16];
    y16[3] = 2.0;
    let deconv16 = deconvolve_log_chirp(&y16, &x16, 48_000).unwrap();
    let want_ir16: Vec<f64> = serde_json::from_value(ref_json["deconv_n16_ir"].clone()).unwrap();
    assert_eq!(deconv16.impulse_response.len(), want_ir16.len());
    for (i, (&got, &want)) in deconv16
        .impulse_response
        .iter()
        .zip(want_ir16.iter())
        .enumerate()
    {
        let g = f64::from(got);
        assert_close_abs(g, want, TOL, &format!("deconv_n16_ir[{i}]"));
        max_err = max_err.max((g - want).abs());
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
