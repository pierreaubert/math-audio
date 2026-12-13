//! Wolfram cross-check: `SvFilter::<f32>` TPT-SVF stability & precision.
//!
//! Oracle: `wolfram/ad_svf_f32_stability.wls`.
//! Proves that `SvFilter::<f32>` across all 8 `SvfType` modes remains stable
//! and accurate against Wolfram's exact Zavalishin TPT transfer function at
//! low-frequency clamped cutoffs, high-Q near-Nyquist cutoffs, and interior
//! high-Q / high-gain resonance bins.

use math_audio_autodiff::iir::svf::{SvFilter, SvfType};
use math_audio_autodiff::module::DiffModule;
use math_audio_autodiff::tensor::DiffTensor;
use math_qa::{QaResult, complex_rel_error, emit_result, provenance, reference};
use ndarray::{ArrayD, IxDyn};
use num_complex::{Complex32, Complex64};
use serde::Deserialize;

const CASE: &str = "ad_svf_f32_stability";
const CASE_ID: &str = "math-qa.ad-svf-f32-stability.v1";
const TOL: f64 = 0.05;
const INTERIOR_TOL: f64 = 1e-4;

#[derive(Deserialize)]
struct EndpointEntry {
    mode: String,
    fc_hz: f64,
    r: f64,
    gain_db: f64,
    dc_re_im: [f64; 2],
    nyq_re_im: [f64; 2],
}

#[derive(Deserialize)]
struct InteriorEntry {
    mode: String,
    fc_hz: f64,
    r: f64,
    gain_db: f64,
    bin: usize,
    resp_re_im: [f64; 2],
}

fn parse_mode(mode: &str) -> SvfType {
    match mode {
        "lowpass" => SvfType::Lowpass,
        "highpass" => SvfType::Highpass,
        "bandpass" => SvfType::Bandpass,
        "notch" => SvfType::Notch,
        "peak" => SvfType::Peak,
        "lowshelf" => SvfType::Lowshelf,
        "highshelf" => SvfType::Highshelf,
        "allpass" => SvfType::Allpass,
        other => panic!("unexpected svf mode: {other}"),
    }
}

fn bounded_complex_error(actual: Complex64, expected: Complex64) -> f64 {
    if expected.norm() < 1e-12 {
        (actual - expected).norm()
    } else {
        complex_rel_error(actual, expected)
    }
}

#[test]
fn wolfram_ad_svf_f32_stability() {
    let Some(ref_json) = reference(CASE, "ad_svf_f32_stability.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let sr: f64 = serde_json::from_value(ref_json["sample_rate_hz"].clone()).unwrap();
    let nfft: usize = serde_json::from_value(ref_json["nfft"].clone()).unwrap();
    let dc_entries: Vec<EndpointEntry> =
        serde_json::from_value(ref_json["dc_clamped_entries"].clone()).unwrap();
    let nyq_entries: Vec<EndpointEntry> =
        serde_json::from_value(ref_json["high_q_nyquist_entries"].clone()).unwrap();
    let interior_entries: Vec<InteriorEntry> =
        serde_json::from_value(ref_json["interior_entries"].clone()).unwrap();
    let n_bins = nfft / 2 + 1;

    let unit32 = DiffTensor::from_array(ArrayD::from_elem(
        IxDyn(&[1, n_bins, 1]),
        Complex32::new(1.0, 0.0),
    ));

    let mut max_err = 0.0_f64;

    for e in dc_entries.iter().chain(nyq_entries.iter()) {
        let ty = parse_mode(&e.mode);
        let mut svf32 = SvFilter::<f32>::new(nfft, sr as f32, 1, 1, ty, 0.0).unwrap();
        svf32.param[[0, 0, 0, 0]] = e.fc_hz as f32;
        svf32.param[[0, 1, 0, 0]] = e.r as f32;
        if ty.n_params() > 2 {
            svf32.param[[0, 2, 0, 0]] = e.gain_db as f32;
        }
        let out32 = svf32
            .forward(&unit32)
            .unwrap_or_else(|err| panic!("f32 SVF forward failed for {}: {err}", e.mode));
        let dc = Complex64::new(
            f64::from(out32.data[[0, 0, 0]].re),
            f64::from(out32.data[[0, 0, 0]].im),
        );
        let nyq = Complex64::new(
            f64::from(out32.data[[0, n_bins - 1, 0]].re),
            f64::from(out32.data[[0, n_bins - 1, 0]].im),
        );
        assert!(dc.is_finite() && nyq.is_finite());

        let want_dc = Complex64::new(e.dc_re_im[0], e.dc_re_im[1]);
        let want_nyq = Complex64::new(e.nyq_re_im[0], e.nyq_re_im[1]);
        let err_dc = bounded_complex_error(dc, want_dc);
        let err_nyq = bounded_complex_error(nyq, want_nyq);
        assert!(
            err_dc <= TOL,
            "f32 SVF DC {} ({},{},{}): got={dc:?} want={want_dc:?} err={err_dc:.3e}",
            e.mode,
            e.fc_hz,
            e.r,
            e.gain_db
        );
        assert!(
            err_nyq <= TOL,
            "f32 SVF Nyq {} ({},{},{}): got={nyq:?} want={want_nyq:?} err={err_nyq:.3e}",
            e.mode,
            e.fc_hz,
            e.r,
            e.gain_db
        );
        max_err = max_err.max(err_dc).max(err_nyq);
    }

    for e in &interior_entries {
        let ty = parse_mode(&e.mode);
        let mut svf32 = SvFilter::<f32>::new(nfft, sr as f32, 1, 1, ty, 0.0).unwrap();
        svf32.param[[0, 0, 0, 0]] = e.fc_hz as f32;
        svf32.param[[0, 1, 0, 0]] = e.r as f32;
        if ty.n_params() > 2 {
            svf32.param[[0, 2, 0, 0]] = e.gain_db as f32;
        }
        let out32 = svf32
            .forward(&unit32)
            .unwrap_or_else(|err| panic!("f32 SVF interior forward failed for {}: {err}", e.mode));
        let got = Complex64::new(
            f64::from(out32.data[[0, e.bin, 0]].re),
            f64::from(out32.data[[0, e.bin, 0]].im),
        );
        let want = Complex64::new(e.resp_re_im[0], e.resp_re_im[1]);
        let err = bounded_complex_error(got, want);
        assert!(
            err <= INTERIOR_TOL,
            "f32 SVF interior {} bin {}: got={got:?} want={want:?} err={err:.3e}",
            e.mode,
            e.bin
        );
        max_err = max_err.max(err);
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "complex_response_relative_error".to_string(),
        unit: "ratio".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
