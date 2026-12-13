//! Wolfram cross-check: `ParametricEq` endpoint margins near DC and Nyquist.
//!
//! Oracle: `wolfram/ad_peq_endpoint_margin.wls`.
//! Proves that extreme `fc_raw` (`-40`, `-20`, `+20`, `+40`) with extreme `Q`
//! and `gain_db` stays finite, stable, and matches the exact RBJ DC/Nyquist
//! transfer limits in both `f64` and `f32`.

use math_audio_autodiff::iir::peq::{ParametricEq, PeqBandType};
use math_audio_autodiff::module::DiffModule;
use math_audio_autodiff::tensor::DiffTensor;
use math_qa::{QaResult, complex_rel_error, emit_result, provenance, reference};
use ndarray::{ArrayD, IxDyn};
use num_complex::{Complex32, Complex64};
use serde::Deserialize;

const CASE: &str = "ad_peq_endpoint_margin";
const CASE_ID: &str = "math-qa.ad-peq-endpoint-margin.v1";
const TOL: f64 = 0.06;

#[derive(Deserialize)]
struct Entry {
    kind: String,
    fc_raw: f64,
    q: f64,
    gain_db: f64,
    dc_re_im: [f64; 2],
    nyq_re_im: [f64; 2],
}

fn parse_band(kind: &str) -> PeqBandType {
    match kind {
        "peak" => PeqBandType::Peak,
        "lowshelf" => PeqBandType::Lowshelf,
        "highshelf" => PeqBandType::Highshelf,
        other => panic!("unexpected band kind: {other}"),
    }
}

#[test]
fn wolfram_ad_peq_endpoint_margin() {
    let Some(ref_json) = reference(CASE, "ad_peq_endpoint_margin.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let sr: f64 = serde_json::from_value(ref_json["sample_rate_hz"].clone()).unwrap();
    let nfft: usize = serde_json::from_value(ref_json["nfft"].clone()).unwrap();
    let entries: Vec<Entry> = serde_json::from_value(ref_json["entries"].clone()).unwrap();
    let n_bins = nfft / 2 + 1;

    let unit64 = DiffTensor::from_array(ArrayD::from_elem(
        IxDyn(&[1, n_bins, 1]),
        Complex64::new(1.0, 0.0),
    ));
    let unit32 = DiffTensor::from_array(ArrayD::from_elem(
        IxDyn(&[1, n_bins, 1]),
        Complex32::new(1.0, 0.0),
    ));

    let mut max_err = 0.0_f64;
    for e in &entries {
        let band = parse_band(&e.kind);
        let want_dc = Complex64::new(e.dc_re_im[0], e.dc_re_im[1]);
        let want_nyq = Complex64::new(e.nyq_re_im[0], e.nyq_re_im[1]);

        let mut peq64 = ParametricEq::<f64>::new(nfft, sr, 1, 1, band, 0.0).unwrap();
        peq64.param[[0, 0, 0]] = e.fc_raw;
        peq64.param[[0, 1, 0]] = e.q.ln();
        peq64.param[[0, 2, 0]] = e.gain_db;
        let out64 = peq64
            .forward(&unit64)
            .expect("f64 PEQ forward must succeed");
        let dc64 = out64.data[[0, 0, 0]];
        let nyq64 = out64.data[[0, n_bins - 1, 0]];
        assert!(dc64.is_finite() && nyq64.is_finite());

        let err_dc64 = complex_rel_error(dc64, want_dc);
        let err_nyq64 = complex_rel_error(nyq64, want_nyq);
        assert!(
            err_dc64 <= 3e-5,
            "f64 DC {} ({},{},{}): got={dc64:?} want={want_dc:?} err={err_dc64:.3e}",
            e.kind,
            e.fc_raw,
            e.q,
            e.gain_db
        );
        assert!(
            err_nyq64 <= 3e-5,
            "f64 Nyq {} ({},{},{}): got={nyq64:?} want={want_nyq:?} err={err_nyq64:.3e}",
            e.kind,
            e.fc_raw,
            e.q,
            e.gain_db
        );
        max_err = max_err.max(err_dc64).max(err_nyq64);

        let mut peq32 = ParametricEq::<f32>::new(nfft, sr as f32, 1, 1, band, 0.0).unwrap();
        peq32.param[[0, 0, 0]] = e.fc_raw as f32;
        peq32.param[[0, 1, 0]] = e.q.ln() as f32;
        peq32.param[[0, 2, 0]] = e.gain_db as f32;
        let out32 = peq32
            .forward(&unit32)
            .expect("f32 PEQ forward must succeed");
        let dc32 = Complex64::new(
            f64::from(out32.data[[0, 0, 0]].re),
            f64::from(out32.data[[0, 0, 0]].im),
        );
        let nyq32 = Complex64::new(
            f64::from(out32.data[[0, n_bins - 1, 0]].re),
            f64::from(out32.data[[0, n_bins - 1, 0]].im),
        );
        assert!(dc32.is_finite() && nyq32.is_finite());

        let err_dc32 = complex_rel_error(dc32, want_dc);
        let err_nyq32 = complex_rel_error(nyq32, want_nyq);
        assert!(
            err_dc32 <= TOL,
            "f32 DC {} ({},{},{}): got={dc32:?} want={want_dc:?} err={err_dc32:.3e}",
            e.kind,
            e.fc_raw,
            e.q,
            e.gain_db
        );
        assert!(
            err_nyq32 <= TOL,
            "f32 Nyq {} ({},{},{}): got={nyq32:?} want={want_nyq:?} err={err_nyq32:.3e}",
            e.kind,
            e.fc_raw,
            e.q,
            e.gain_db
        );
        max_err = max_err.max(err_dc32).max(err_nyq32);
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
