//! Wolfram cross-check: FDW Morlet analysis on huge-scale (1e20) impulse
//! responses, NaN IR samples, and non-finite config validation.
//!
//! Oracle: `wolfram/dsp_fdw_edge_cases.wls`.

use math_audio_dsp::fdw::{FdwConfig, analyze_impulse_response_fdw};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "dsp_fdw_edge_cases";
const CASE_ID: &str = "math-qa.dsp-fdw-edge-cases.v1";
const TOL: f64 = 1e-3;

#[test]
fn wolfram_dsp_fdw_edge_cases() {
    let Some(ref_json) = reference(CASE, "dsp_fdw_edge_cases.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let sr = ref_json["sample_rate_hz"].as_f64().unwrap() as f32;
    let len = ref_json["ir_len"].as_u64().unwrap() as usize;
    let direct_sample = ref_json["direct_sample"].as_u64().unwrap() as usize;
    let refl_sample = ref_json["refl_sample"].as_u64().unwrap() as usize;
    let freq_hz = ref_json["freq_hz"].as_f64().unwrap() as f32;
    let huge_scale = ref_json["huge_scale"].as_f64().unwrap() as f32;

    let unit_mag_want = ref_json["unit_magnitude_db"].as_f64().unwrap();
    let unit_full_want = ref_json["unit_full_energy_db"].as_f64().unwrap();
    let unit_ratio_want = ref_json["unit_direct_energy_ratio"].as_f64().unwrap();
    let huge_mag_want = ref_json["huge_magnitude_db"].as_f64().unwrap();
    let huge_full_want = ref_json["huge_full_energy_db"].as_f64().unwrap();
    let huge_ratio_want = ref_json["huge_direct_energy_ratio"].as_f64().unwrap();

    let mut ir_unit = vec![0.0_f32; len];
    ir_unit[direct_sample] = 1.0;
    ir_unit[refl_sample] = 0.5;

    let cfg = FdwConfig {
        num_points: 1,
        min_freq_hz: freq_hz,
        max_freq_hz: freq_hz * 2.0,
        smoothing_octaves: 0.0,
        ..Default::default()
    };

    let mut max_err = 0.0_f64;

    // 1. Unit-scale Morlet match against Wolfram.
    let res_unit = analyze_impulse_response_fdw(&ir_unit, sr, Some(direct_sample), &cfg).unwrap();
    for (label, got, want) in [
        (
            "unit_magnitude_db",
            f64::from(res_unit.magnitude_db[0]),
            unit_mag_want,
        ),
        (
            "unit_full_energy_db",
            f64::from(res_unit.full_energy_db[0]),
            unit_full_want,
        ),
        (
            "unit_direct_energy_ratio",
            f64::from(res_unit.direct_energy_ratio[0]),
            unit_ratio_want,
        ),
    ] {
        assert_close_abs(got, want, TOL, label);
        max_err = max_err.max((got - want).abs());
    }

    // 2. Huge-scale (1e20) Morlet match: must not overflow f32 to +inf / NaN.
    let ir_huge: Vec<f32> = ir_unit.iter().map(|&x| x * huge_scale).collect();
    let res_huge = analyze_impulse_response_fdw(&ir_huge, sr, Some(direct_sample), &cfg).unwrap();
    for (label, got, want) in [
        (
            "huge_magnitude_db",
            f64::from(res_huge.magnitude_db[0]),
            huge_mag_want,
        ),
        (
            "huge_full_energy_db",
            f64::from(res_huge.full_energy_db[0]),
            huge_full_want,
        ),
        (
            "huge_direct_energy_ratio",
            f64::from(res_huge.direct_energy_ratio[0]),
            huge_ratio_want,
        ),
    ] {
        assert!(got.is_finite(), "{label} became non-finite: {got}");
        assert_close_abs(got, want, TOL, label);
        max_err = max_err.max((got - want).abs());
    }

    // 3. Non-finite config bounds must be rejected.
    for (name, bad_cfg) in [
        (
            "nan_min_window_ms",
            FdwConfig {
                min_window_ms: f32::NAN,
                ..Default::default()
            },
        ),
        (
            "inf_max_window_ms",
            FdwConfig {
                max_window_ms: f32::INFINITY,
                ..Default::default()
            },
        ),
        (
            "nan_hop_fraction",
            FdwConfig {
                hop_fraction: f32::NAN,
                ..Default::default()
            },
        ),
    ] {
        assert!(
            analyze_impulse_response_fdw(&ir_unit, sr, Some(direct_sample), &bad_cfg).is_err(),
            "{name} must be rejected"
        );
    }

    // 4. NaN sample in IR must not hijack find_direct_sound_sample or poison output.
    let mut ir_nan = ir_unit.clone();
    ir_nan[refl_sample + 50] = f32::NAN;
    let res_nan = analyze_impulse_response_fdw(&ir_nan, sr, None, &cfg).unwrap();
    assert_eq!(res_nan.direct_sound_sample, direct_sample);
    assert!(res_nan.magnitude_db[0].is_finite());
    assert!(res_nan.direct_energy_ratio[0].is_finite());

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "dB".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
