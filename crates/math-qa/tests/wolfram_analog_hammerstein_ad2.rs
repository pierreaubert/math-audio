//! Wolfram cross-check: `HammersteinModel` (`AntiAliasing::Adaa2`) on
//! sub-`1e-12` -> `1e-4` steps across orders `1..=5`, proving `log_cosh` /
//! `tanh_ad2` / `chebyshev_{1..5}_ad2` small-argument stability.

use math_audio_analog::{
    AnalogProcessor, AntiAliasing, HammersteinBranch, HammersteinModel, ProcessSpec,
};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "analog_hammerstein_ad2";
const CASE_ID: &str = "math-qa.analog-hammerstein-ad2.v1";
const TOL_ABS: f64 = 1e-6;

#[test]
fn wolfram_analog_hammerstein_ad2() {
    let Some(ref_json) = reference(CASE, "analog_hammerstein_ad2.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let sr: f32 = serde_json::from_value(ref_json["sample_rate"].clone()).unwrap();
    let input_f64: Vec<f64> = serde_json::from_value(ref_json["input"].clone()).unwrap();
    let input: Vec<f32> = input_f64.iter().map(|&v| v as f32).collect();

    let mut max_err = 0.0_f64;
    for (order, key) in [
        (1usize, "order1_out"),
        (2, "order2_out"),
        (3, "order3_out"),
        (4, "order4_out"),
        (5, "order5_out"),
    ] {
        let expected: Vec<f64> = serde_json::from_value(ref_json[key].clone()).unwrap();
        let branch = HammersteinBranch::new(order, 1.0, 0.0).unwrap();
        let mut model = HammersteinModel::with_branches(&[branch]).unwrap();
        model.set_anti_aliasing(AntiAliasing::Adaa2);
        model.prepare(ProcessSpec::new(sr, 1, input.len())).unwrap();

        let mut buf = input.clone();
        model.process_interleaved(&mut buf, input.len()).unwrap();

        for (i, (&actual_f32, &exp)) in buf.iter().zip(expected.iter()).enumerate() {
            let actual = f64::from(actual_f32);
            assert_close_abs(actual, exp, TOL_ABS, &format!("order{order}[{i}]"));
            max_err = max_err.max((actual - exp).abs());
        }
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "amplitude".to_string(),
        error: max_err,
        tolerance: TOL_ABS,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
