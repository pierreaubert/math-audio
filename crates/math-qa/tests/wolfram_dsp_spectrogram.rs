//! Wolfram cross-check: spectrogram peak-amplitude dBFS at huge scale and
//! display_spectrogram normalization at narrow dynamic range.
//!
//! Oracle: `wolfram/dsp_spectrogram.wls`.

use math_audio_dsp::analysis::{compute_spectrogram, display_spectrogram};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};
use std::f32::consts::PI;

const CASE: &str = "dsp_spectrogram";
const CASE_ID: &str = "math-qa.dsp-spectrogram.v1";
const TOL: f64 = 0.05;

#[test]
fn wolfram_dsp_spectrogram() {
    let Some(ref_json) = reference(CASE, "dsp_spectrogram.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let want_quarter: f64 = serde_json::from_value(ref_json["dbfs_quarter"].clone()).unwrap();
    let want_huge: f64 = serde_json::from_value(ref_json["dbfs_1e37"].clone()).unwrap();
    let want_peak_norm: f64 =
        serde_json::from_value(ref_json["display_peak_norm"].clone()).unwrap();
    let want_low_norm: f64 = serde_json::from_value(ref_json["display_low_norm"].clone()).unwrap();

    let w = 1024usize;
    let bin = 32usize;
    let make_sine = |amp: f32| -> Vec<f32> {
        (0..w)
            .map(|n| amp * (2.0 * PI * bin as f32 * n as f32 / w as f32).sin())
            .collect()
    };

    let (m_quarter, _, _) = compute_spectrogram(&make_sine(0.25), 48_000.0, w, w / 4);
    let (m_huge, _, _) = compute_spectrogram(&make_sine(1e37), 48_000.0, w, w / 4);

    let peak_db = -100.0_f32;
    let dyn_range = 2.0_f32.powi(-17);
    let spec = vec![vec![peak_db - dyn_range, peak_db]];
    let disp = display_spectrogram(&spec, 2, 2, dyn_range).expect("valid spectrogram");
    // Row 0 = highest frequency bin (index 1 = peak_db), Row 1 = bin 0 (peak_db - dyn_range).
    let got_peak_norm = f64::from(disp.cells[0]);
    let got_low_norm = f64::from(disp.cells[1]);

    let mut max_err = 0.0_f64;
    for (label, got, want) in [
        ("dbfs_quarter", f64::from(m_quarter[0][bin]), want_quarter),
        ("dbfs_1e37", f64::from(m_huge[0][bin]), want_huge),
        ("display_peak_norm", got_peak_norm, want_peak_norm),
        ("display_low_norm", got_low_norm, want_low_norm),
    ] {
        assert_close_abs(got, want, TOL, label);
        max_err = max_err.max((got - want).abs());
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "dB".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
