//! Wolfram cross-check: `critical_bandwidth`, `excitation_pattern`,
//! `bark_spectrum`, and `specific_loudness` underflow/NaN boundary isolation.
//!
//! Oracle: `wolfram/dsp_psycho_calibration.wls`. Tolerance `1e-6`.

use math_audio_dsp::psychoacoustics::{
    bark_spectrum, critical_bandwidth, excitation_pattern, specific_loudness, total_loudness,
};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "dsp_psycho_calibration";
const CASE_ID: &str = "math-qa.dsp-psycho-calibration.v1";
const TOL: f64 = 1e-6;

#[test]
fn wolfram_dsp_psycho_calibration() {
    let Some(ref_json) = reference(CASE, "dsp_psycho_calibration.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let cbw_freqs: Vec<f64> = serde_json::from_value(ref_json["cbw_freqs"].clone()).unwrap();
    let cbw_vals: Vec<f64> = serde_json::from_value(ref_json["cbw_vals"].clone()).unwrap();
    let exc_want: Vec<f64> =
        serde_json::from_value(ref_json["excitation_1k_80db"].clone()).unwrap();
    let band8_want: f64 = serde_json::from_value(ref_json["band8_avg_db"].clone()).unwrap();

    let mut max_err = 0.0_f64;

    for (&f, &want) in cbw_freqs.iter().zip(cbw_vals.iter()) {
        let got = critical_bandwidth(f);
        assert_close_abs(got, want, TOL, &format!("CBW({f})"));
        max_err = max_err.max((got - want).abs());
    }

    // Excitation pattern from 1 kHz (band 8) at 80 dB, even with a NaN in another band!
    let mut levels = [-120.0_f64; 24];
    levels[8] = 80.0;
    levels[0] = f64::NAN;
    let exc_got = excitation_pattern(&levels);
    for (b, (&got, &want)) in exc_got.iter().zip(exc_want.iter()).enumerate() {
        assert_close_abs(got, want, TOL, &format!("excitation[{b}]"));
        max_err = max_err.max((got - want).abs());
    }

    // Bark spectrum averaging + underflow floor (-100 dB, never -inf or NaN).
    let b_avg = bark_spectrum(
        &[950.0, 1000.0, 1050.0, 1020.0],
        &[70.0, 76.0, 80.0, f64::NAN],
    );
    assert_close_abs(b_avg[8], band8_want, TOL, "bark_spectrum band 8");
    max_err = max_err.max((b_avg[8] - band8_want).abs());

    let b_underflow = bark_spectrum(&[1000.0], &[-4000.0]);
    assert_close_abs(b_underflow[8], -100.0, TOL, "bark_spectrum underflow floor");

    // Calibrated specific_loudness must remain invariant to uniform extreme negative SPL offsets.
    let freqs: Vec<f64> = (0..64)
        .map(|i| 20.0 * (20_000.0_f64 / 20.0).powf(i as f64 / 63.0))
        .collect();
    let ref_spl = vec![0.0_f64; freqs.len()];
    let tiny_spl = vec![-4000.0_f64; freqs.len()];
    let l_ref = total_loudness(&specific_loudness(&freqs, &ref_spl, 70.0));
    let l_tiny = total_loudness(&specific_loudness(&freqs, &tiny_spl, 70.0));
    assert_close_abs(
        l_tiny,
        l_ref,
        TOL,
        "specific_loudness invariant under -4000 dB offset",
    );
    max_err = max_err.max((l_tiny - l_ref).abs());

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "unit".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
