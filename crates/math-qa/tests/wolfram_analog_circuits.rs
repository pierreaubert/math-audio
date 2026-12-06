//! Wolfram cross-check: nonlinear analog circuit solvers in `math-analog`.
//!
//! Oracle: `wolfram/analog_circuits.wls` (high-precision `FindRoot` on the
//! trapezoidal-rule RC Shockley diode clipper KCL equation and on the Koren
//! 12AX7A common-cathode plate load line).
//!
//! Cross-checks:
//! 1. `WdfDiodeClipper` and `DkCircuit::<1, 1>::rc_shunt_nonlinear` against
//!    Wolfram `FindRoot` (expected agreement <= 1e-10 V).
//! 2. `TriodeStageModel::plate_curve_table()` against Wolfram `FindRoot`
//!    (expected agreement <= 0.02 V, bounded by f32 Koren + 512-interval LUT).

use math_audio_analog::TriodeStageModel;
use math_audio_analog::dk::DkCircuit;
use math_audio_analog::wdf::WdfDiodeClipper;
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "analog_circuits";
const CASE_ID: &str = "math-qa.analog-circuits.v1";
const TOL_DIODE_V: f64 = 1e-10;
const TOL_TRIODE_V: f64 = 0.02;

#[test]
fn wolfram_analog_circuits() {
    let Some(ref_json) = reference(CASE, "analog_circuits.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    // 1. RC antiparallel Shockley diode clipper: WDF & DK vs Wolfram FindRoot
    let diode = &ref_json["diode"];
    let fs = diode["sample_rate"].as_f64().unwrap();
    let r_ohm = diode["r_ohm"].as_f64().unwrap();
    let c_farad = diode["c_farad"].as_f64().unwrap();
    let i_sat = diode["i_sat"].as_f64().unwrap();
    let eta_vt = diode["eta_vt"].as_f64().unwrap();
    let v_in: Vec<f64> = serde_json::from_value(diode["v_in"].clone()).unwrap();
    let v_exp: Vec<f64> = serde_json::from_value(diode["v_out"].clone()).unwrap();

    let mut wdf = WdfDiodeClipper::new(r_ohm, c_farad, i_sat, eta_vt, fs);
    let mut dk = DkCircuit::<1, 1>::rc_shunt_nonlinear(r_ohm, c_farad, fs);
    let inv_vt = 1.0 / eta_vt;
    let two_is = 2.0 * i_sat;

    let mut max_diode_err: f64 = 0.0;
    for (i, (&vin, &exp)) in v_in.iter().zip(v_exp.iter()).enumerate() {
        let vwdf = wdf.process_sample(vin);
        let vdk = dk.process_sample(vin, |v: &[f64; 1]| {
            let arg = (v[0] * inv_vt).clamp(-40.0, 40.0);
            let e = arg.exp();
            let inv_e = 1.0 / e;
            let curr = two_is * 0.5 * (e - inv_e);
            let deriv = two_is * inv_vt * 0.5 * (e + inv_e);
            ([curr], [[deriv]])
        });
        assert_close_abs(vwdf, exp, TOL_DIODE_V, &format!("wdf diode[{i}]"));
        assert_close_abs(vdk, exp, TOL_DIODE_V, &format!("dk diode[{i}]"));
        max_diode_err = max_diode_err.max((vwdf - exp).abs()).max((vdk - exp).abs());
    }

    // 2. Koren 12AX7A plate load line: Hermite LUT vs Wolfram FindRoot
    let triode = &ref_json["triode"];
    let grid_ac: Vec<f64> = serde_json::from_value(triode["grid_ac"].clone()).unwrap();
    let plate_exp: Vec<f64> = serde_json::from_value(triode["plate_ac"].clone()).unwrap();
    let table = TriodeStageModel::plate_curve_table();

    let mut max_triode_err: f64 = 0.0;
    for (&g, &exp) in grid_ac.iter().zip(plate_exp.iter()) {
        let actual = table.eval(g);
        assert_close_abs(
            actual,
            exp,
            TOL_TRIODE_V,
            &format!("triode plate_ac(grid={g})"),
        );
        max_triode_err = max_triode_err.max((actual - exp).abs());
    }

    let max_ratio = (max_diode_err / TOL_DIODE_V).max(max_triode_err / TOL_TRIODE_V);
    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_error_over_entry_tolerance".to_string(),
        unit: "ratio".to_string(),
        error: max_ratio,
        tolerance: 1.0,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
