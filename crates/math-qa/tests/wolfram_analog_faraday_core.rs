//! Wolfram cross-check: `FaradayCoreModel` leaky trapezoidal + nonlinear KCL solve.
//!
//! Oracle: `wolfram/analog_faraday_core.wls` solves the exact leaky
//! trapezoidal flux integration + passive `i_m(Phi)` KCL equation via
//! high-precision `FindRoot` across:
//! - `moderate_50hz`: 50 Hz sine at 48 kHz
//! - `overdrive_step`: large voltage steps up to 1000 V at 48 kHz
//! - `deep_saturation_8k`: 1500 V DC step at 8 kHz (exercises |Phi/Phi0| > 15)

use math_audio_analog::faraday::FaradayCoreModel;
use math_qa::{QaResult, emit_result, provenance, reference, rel_error};

const CASE: &str = "analog_faraday_core";
const CASE_ID: &str = "math-qa.analog-faraday-core.v1";
const TOL: f64 = 1e-9;

#[test]
fn wolfram_analog_faraday_core() {
    let Some(ref_json) = reference(CASE, "analog_faraday_core.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let r_w = ref_json["r_winding"].as_f64().unwrap();
    let r_l = ref_json["r_load"].as_f64().unwrap();
    let l0 = ref_json["l0"].as_f64().unwrap();
    let c_sat = ref_json["c_sat"].as_f64().unwrap();
    let phi0 = ref_json["phi0"].as_f64().unwrap();

    let mut max_err = 0.0_f64;
    for entry in ref_json["cases"].as_array().unwrap() {
        let id = entry["id"].as_str().unwrap();
        let fs = entry["sample_rate"].as_f64().unwrap();
        let v_in: Vec<f64> = serde_json::from_value(entry["v_in"].clone()).unwrap();
        let v_exp: Vec<f64> = serde_json::from_value(entry["v_out"].clone()).unwrap();
        let phi_exp: Vec<f64> = serde_json::from_value(entry["flux"].clone()).unwrap();

        let mut model = FaradayCoreModel::new(r_w, r_l, l0, c_sat, phi0, fs);
        for (i, ((&vin, &ve), &pe)) in v_in
            .iter()
            .zip(v_exp.iter())
            .zip(phi_exp.iter())
            .enumerate()
        {
            let va = model.process_sample(vin);
            let pa = model.flux();
            let err_v = rel_error(va, ve);
            let err_p = rel_error(pa, pe);
            assert!(
                err_v <= TOL,
                "{id}[{i}] v_out mismatch: actual={va:.12e} expected={ve:.12e} rel_err={err_v:.3e} tol={TOL:.1e}"
            );
            assert!(
                err_p <= TOL,
                "{id}[{i}] flux mismatch: actual={pa:.12e} expected={pe:.12e} rel_err={err_p:.3e} tol={TOL:.1e}"
            );
            max_err = max_err.max(err_v).max(err_p);
        }
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_relative_error".to_string(),
        unit: "ratio".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
