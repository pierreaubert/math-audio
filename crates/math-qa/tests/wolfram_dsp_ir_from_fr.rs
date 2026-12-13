//! Wolfram cross-check: impulse response reconstruction from frequency response
//! across extreme dB gains (0 dB, +800 dB, -1000 dB).
//!
//! Oracle: `wolfram/dsp_ir_from_fr.wls` (exact causal integer-sample delay
//! H(f) = 10^(G/20) * exp(-i * 2 * pi * f * tau) with tau = 12 / fs).

use math_audio_dsp::analysis::{compute_impulse_response_from_fr, reconstruct_impulse_response};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "dsp_ir_from_fr";
const CASE_ID: &str = "math-qa.dsp-ir-from-fr.v1";
const TOL: f64 = 1e-4;

#[test]
fn wolfram_dsp_ir_from_fr() {
    let Some(ref_json) = reference(CASE, "dsp_ir_from_fr.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let delay_samples: usize = serde_json::from_value(ref_json["delay_samples"].clone()).unwrap();
    let want_peak: f64 = serde_json::from_value(ref_json["peak_value"].clone()).unwrap();
    let want_off_peak: f64 = serde_json::from_value(ref_json["max_off_peak"].clone()).unwrap();
    let gains_db: Vec<f64> = serde_json::from_value(ref_json["gains_db"].clone()).unwrap();

    let fs = 48_000.0_f64;
    let n_fft = 1024usize;
    let df = fs / n_fft as f64;
    let tau = delay_samples as f64 / fs;
    let frequencies: Vec<f32> = (0..=n_fft / 2).map(|k| (k as f64 * df) as f32).collect();
    let phase_deg: Vec<f32> = frequencies
        .iter()
        .map(|&f| {
            let deg = (-360.0 * f64::from(f) * tau).rem_euclid(360.0);
            (if deg > 180.0 { deg - 360.0 } else { deg }) as f32
        })
        .collect();

    let mut max_err = 0.0_f64;
    for &gain in &gains_db {
        let mag_db = vec![gain as f32; frequencies.len()];
        let (times, impulse) =
            compute_impulse_response_from_fr(&frequencies, &mag_db, &phase_deg, fs as f32);
        assert_eq!(times.len(), n_fft);
        assert_eq!(impulse.len(), n_fft);

        let got_peak = f64::from(impulse[delay_samples]);
        let got_off_peak = impulse
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != delay_samples)
            .map(|(_, &v)| f64::from(v.abs()))
            .fold(0.0_f64, f64::max);

        assert_close_abs(got_peak, want_peak, TOL, &format!("peak at gain={gain} dB"));
        assert_close_abs(
            got_off_peak,
            want_off_peak,
            TOL,
            &format!("off-peak at gain={gain} dB"),
        );
        max_err = max_err
            .max((got_peak - want_peak).abs())
            .max((got_off_peak - want_off_peak).abs());

        // Also check reconstruct_impulse_response on strictly positive frequencies [1..=512].
        let rec = reconstruct_impulse_response(
            &frequencies[1..],
            &mag_db[1..],
            &phase_deg[1..],
            fs as f32,
        )
        .unwrap_or_else(|| panic!("reconstruct_impulse_response returned None at gain={gain} dB"));
        assert!(rec.1[delay_samples] > 0.99);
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
