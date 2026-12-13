//! Wolfram cross-check: `HarmonicModel` with `AntiAliasing::Adaa2`.
//!
//! Oracle: `wolfram/analog_harmonics_ad2.wls` evaluates exact continuous-time
//! tent-kernel integrals (`NIntegrate`, WorkingPrecision -> 30) for `tanh`,
//! `2*tanh^2 - 1`, `4*tanh^3 - 3*tanh` plus the 20 Hz `DcBlocker`.
//! The `small_transition` fixture `[1e-13, 1.0001e-4, ...]` catches
//! small-argument `dilog_neg` cancellation in `third_harmonic_ad2`.

use math_audio_analog::{AnalogProcessor, AntiAliasing, HarmonicModel, ProcessSpec};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "analog_harmonics_ad2";
const CASE_ID: &str = "math-qa.analog-harmonics-ad2.v1";
const TOL: f64 = 1.5e-5;

#[test]
fn wolfram_analog_harmonics_ad2() {
    let Some(ref_json) = reference(CASE, "analog_harmonics_ad2.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let fs = ref_json["sample_rate"].as_f64().unwrap() as f32;
    let h2_db = ref_json["h2_db"].as_f64().unwrap() as f32;
    let h3_db = ref_json["h3_db"].as_f64().unwrap() as f32;

    let mut max_err = 0.0_f64;
    for entry in ref_json["cases"].as_array().unwrap() {
        let id = entry["id"].as_str().unwrap();
        let inputs_f64: Vec<f64> = serde_json::from_value(entry["inputs"].clone()).unwrap();
        let expected: Vec<f64> = serde_json::from_value(entry["outputs"].clone()).unwrap();
        let mut samples: Vec<f32> = inputs_f64.iter().map(|&x| x as f32).collect();

        let mut model = HarmonicModel::new();
        model.set_anti_aliasing(AntiAliasing::Adaa2);
        model.set_h2_db(h2_db).unwrap();
        model.set_h3_db(h3_db).unwrap();
        let n = samples.len();
        model.prepare(ProcessSpec::new(fs, 1, n)).unwrap();
        model.process_interleaved(&mut samples, n).unwrap();

        for (i, (&actual, &exp)) in samples.iter().zip(expected.iter()).enumerate() {
            let err = (f64::from(actual) - exp).abs();
            assert_close_abs(f64::from(actual), exp, TOL, &format!("{id}[{i}]"));
            max_err = max_err.max(err);
        }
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
