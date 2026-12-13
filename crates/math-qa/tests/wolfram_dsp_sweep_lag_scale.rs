//! Wolfram cross-check: `estimate_sweep_lag_with_confidence` across amplitude scales.
//!
//! Oracle: `wolfram/dsp_sweep_lag_scale.wls`. Guards against `f32`
//! cross-spectrum underflow/overflow on denormal (`1e-30`), tiny (`1e-20`),
//! and huge (`1e20`) sweep signals.

use math_audio_dsp::analysis::estimate_sweep_lag_with_confidence;
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "dsp_sweep_lag_scale";
const CASE_ID: &str = "math-qa.dsp-sweep-lag-scale.v1";
const TOL: f64 = 1e-4;

#[test]
fn wolfram_dsp_sweep_lag_scale() {
    let Some(ref_json) = reference(CASE, "dsp_sweep_lag_scale.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let fs = ref_json["sample_rate"].as_u64().unwrap() as u32;
    let f0 = ref_json["f0"].as_f64().unwrap();
    let f1 = ref_json["f1"].as_f64().unwrap();
    let dur = ref_json["duration"].as_f64().unwrap();
    let delay = ref_json["delay"].as_u64().unwrap() as usize;
    let n = (f64::from(fs) * dur).round() as usize;

    let ref_unit: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / f64::from(fs);
            (2.0 * std::f64::consts::PI * f0 * dur / (f1 / f0).ln()
                * (((t / dur) * (f1 / f0).ln()).exp() - 1.0))
                .sin()
        })
        .collect();

    let cases = ref_json["cases"].as_array().unwrap();
    let mut max_err = 0.0_f64;

    for entry in cases {
        let id = entry["id"].as_str().unwrap();
        let ref_scale = entry["ref_scale"].as_f64().unwrap();
        let rec_scale = entry["rec_scale"].as_f64().unwrap();
        let want_lag = entry["expected_lag"].as_i64().unwrap() as isize;
        let want_peak = entry["expected_normalized_peak"].as_f64().unwrap();

        let reference_sig: Vec<f32> = ref_unit.iter().map(|&v| (v * ref_scale) as f32).collect();
        let mut recorded_sig = vec![0.0_f32; delay + n + 256];
        for (i, &v) in ref_unit.iter().enumerate() {
            recorded_sig[delay + i] = (v * rec_scale) as f32;
        }

        let est = estimate_sweep_lag_with_confidence(&reference_sig, &recorded_sig, fs)
            .unwrap_or_else(|e| panic!("{id}: sweep lag failed: {e}"));
        assert_eq!(est.lag_samples, want_lag, "{id}: lag mismatch");
        assert_close_abs(
            f64::from(est.normalized_peak),
            want_peak,
            TOL,
            &format!("{id} normalized_peak"),
        );
        max_err = max_err.max((f64::from(est.normalized_peak) - want_peak).abs());
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "correlation".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
