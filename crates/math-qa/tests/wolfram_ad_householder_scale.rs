//! Wolfram cross-check: scale-invariant `householder_matrix` and
//! `householder_matrix_vjp` across extreme `f32` and `f64` vector magnitudes.
//!
//! Oracle: `wolfram/ad_householder_scale.wls`.

use math_audio_autodiff::param::{householder_matrix, householder_matrix_vjp};
use math_qa::{QaResult, emit_result, provenance, reference, rel_error};

const CASE: &str = "ad_householder_scale";
const CASE_ID: &str = "math-qa.ad-householder-scale.v1";
const TOL: f64 = 1e-5;
const TOL_F64: f64 = 1e-12;

#[test]
fn wolfram_ad_householder_scale() {
    let Some(ref_json) = reference(CASE, "ad_householder_scale.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let v_base: Vec<f64> = serde_json::from_value(ref_json["v_base"].clone()).unwrap();
    let g_flat: Vec<f64> = serde_json::from_value(ref_json["g_flat"].clone()).unwrap();
    let h_exact: Vec<f64> = serde_json::from_value(ref_json["h_exact_flat"].clone()).unwrap();
    let gv_unit: Vec<f64> = serde_json::from_value(ref_json["gv_unit"].clone()).unwrap();
    let gv_1e10: Vec<f64> = serde_json::from_value(ref_json["gv_1e10"].clone()).unwrap();
    let gv_1e_minus12: Vec<f64> =
        serde_json::from_value(ref_json["gv_1e_minus12"].clone()).unwrap();
    let gv_1e80: Vec<f64> = serde_json::from_value(ref_json["gv_1e80"].clone()).unwrap();

    let v_base_32: Vec<f32> = v_base.iter().map(|&x| x as f32).collect();
    let g_flat_32: Vec<f32> = g_flat.iter().map(|&x| x as f32).collect();

    let mut max_err = 0.0_f64;

    // 1. f32 householder_matrix at 1e20 (naive ||v||^2 overflows f32 -> NaN).
    let v_huge_32: Vec<f32> = v_base_32.iter().map(|&x| x * 1e20_f32).collect();
    let h_huge_32 = householder_matrix(&v_huge_32);
    for (i, (&act, &exp)) in h_huge_32.iter().zip(h_exact.iter()).enumerate() {
        assert!(act.is_finite(), "h_huge_32[{i}] non-finite: {act}");
        let err = rel_error(f64::from(act), exp);
        assert!(err <= TOL, "h_huge_32[{i}]={act} exp={exp} rel={err:.3e}");
        max_err = max_err.max(err);
    }

    // 2. f64 householder_matrix at 1e155 (naive ||v||^2 overflows f64 -> NaN).
    let v_huge_64: Vec<f64> = v_base.iter().map(|&x| x * 1e155).collect();
    let h_huge_64 = householder_matrix(&v_huge_64);
    for (i, (&act, &exp)) in h_huge_64.iter().zip(h_exact.iter()).enumerate() {
        assert!(act.is_finite(), "h_huge_64[{i}] non-finite: {act}");
        let err = rel_error(act, exp);
        assert!(
            err <= TOL_F64,
            "h_huge_64[{i}]={act} exp={exp} rel={err:.3e}"
        );
        max_err = max_err.max(err);
    }

    // 3. f32 householder_matrix_vjp at 1e10 (naive ||v||^4 overflows f32 -> wrong projection).
    let v_1e10_32: Vec<f32> = v_base_32.iter().map(|&x| x * 1e10_f32).collect();
    let got_1e10_32 = householder_matrix_vjp(&v_1e10_32, &g_flat_32);
    for (i, (&act, &exp)) in got_1e10_32.iter().zip(gv_1e10.iter()).enumerate() {
        assert!(act.is_finite(), "gv_1e10_32[{i}] non-finite: {act}");
        let err = rel_error(f64::from(act), exp);
        assert!(err <= TOL, "gv_1e10_32[{i}]={act} exp={exp} rel={err:.3e}");
        max_err = max_err.max(err);
    }

    // 4. f32 householder_matrix_vjp at 1e-12 (naive ||v||^4 underflows to 0.0 -> NaN/Inf).
    let v_1e_minus12_32: Vec<f32> = v_base_32.iter().map(|&x| x * 1e-12_f32).collect();
    let got_1e_minus12_32 = householder_matrix_vjp(&v_1e_minus12_32, &g_flat_32);
    for (i, (&act, &exp)) in got_1e_minus12_32
        .iter()
        .zip(gv_1e_minus12.iter())
        .enumerate()
    {
        assert!(act.is_finite(), "gv_1e_minus12_32[{i}] non-finite: {act}");
        let err = rel_error(f64::from(act), exp);
        assert!(
            err <= TOL,
            "gv_1e_minus12_32[{i}]={act} exp={exp} rel={err:.3e}"
        );
        max_err = max_err.max(err);
    }

    // 5. f64 householder_matrix_vjp at unit and 1e80 (naive ||v||^4 overflows f64).
    let got_unit_64 = householder_matrix_vjp(&v_base, &g_flat);
    for (i, (&act, &exp)) in got_unit_64.iter().zip(gv_unit.iter()).enumerate() {
        let err = rel_error(act, exp);
        assert!(
            err <= TOL_F64,
            "gv_unit_64[{i}]={act} exp={exp} rel={err:.3e}"
        );
        max_err = max_err.max(err);
    }

    let v_1e80_64: Vec<f64> = v_base.iter().map(|&x| x * 1e80).collect();
    let got_1e80_64 = householder_matrix_vjp(&v_1e80_64, &g_flat);
    for (i, (&act, &exp)) in got_1e80_64.iter().zip(gv_1e80.iter()).enumerate() {
        assert!(act.is_finite(), "gv_1e80_64[{i}] non-finite: {act}");
        let err = rel_error(act, exp);
        assert!(
            err <= TOL_F64,
            "gv_1e80_64[{i}]={act} exp={exp} rel={err:.3e}"
        );
        max_err = max_err.max(err);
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
