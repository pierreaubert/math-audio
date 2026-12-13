//! Wolfram cross-check: SSIR boundary regimes & Abel & Huang (2006) echo density.
//!
//! Oracle: `wolfram/rir_ssir_edge_cases.wls`.
//! Verifies:
//! 1. Pre-delayed anechoic segment covers `direct_sound_toa` (`toa < end_sample`).
//! 2. LER rising ramp across window boundary does not emit spurious `win_end - 1` peak.
//! 3. `analyze_srir` B-format DOA matches Wolfram unit vector at tiny scale (1e-8).
//! 4. `analyze_rir` auto mixing-time estimation is invariant to tiny scale (1e-13).

use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};
use math_rir::{SsirConfig, analyze_rir, analyze_srir};

const CASE: &str = "rir_ssir_edge_cases";
const CASE_ID: &str = "math-qa.rir-ssir-edge-cases.v1";
const TOL: f64 = 1e-3;

#[test]
fn wolfram_rir_ssir_edge_cases() {
    let Some(ref_json) = reference(CASE, "rir_ssir_edge_cases.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let want_doa: [f64; 3] = serde_json::from_value(ref_json["bformat_unit_doa"].clone()).unwrap();
    let bformat_tiny_scale = ref_json["bformat_tiny_scale"].as_f64().unwrap() as f32;
    let mixing_tiny_scale = ref_json["mixing_tiny_scale"].as_f64().unwrap() as f32;

    let mut max_err = 0.0_f64;

    // 1. Pre-delayed anechoic RIR: direct sound at sample 240 (5 ms), final_segment = 2 ms (96).
    let mut anechoic = vec![0.0_f32; 4800];
    anechoic[240] = 1.0;
    let cfg_anechoic = SsirConfig {
        sample_rate: 48_000.0,
        mixing_time_ms: Some(40.0),
        final_segment_ms: 2.0,
        ..SsirConfig::default()
    };
    let res_anechoic = analyze_rir(&anechoic, &cfg_anechoic);
    assert_eq!(res_anechoic.segments.len(), 1);
    let ds = &res_anechoic.segments[0];
    assert!(
        ds.toa_sample >= ds.onset_sample && ds.toa_sample < ds.end_sample,
        "direct sound TOA {} outside [{}, {})",
        ds.toa_sample,
        ds.onset_sample,
        ds.end_sample
    );

    // 2. Rising ramp across LER window boundary (48 samples/window => boundary at 288).
    let mut ramp_rir = vec![0.0001_f32; 2400];
    ramp_rir[48] = 1.0;
    ramp_rir[286] = 0.2;
    ramp_rir[287] = 0.5;
    ramp_rir[288] = 1.0;
    let cfg_ramp = SsirConfig {
        sample_rate: 48_000.0,
        mixing_time_ms: Some(40.0),
        toa_threshold_ms: 0.0,
        min_segment_ms: 0.0,
        ..SsirConfig::default()
    };
    let res_ramp = analyze_rir(&ramp_rir, &cfg_ramp);
    let refl_toas: Vec<usize> = res_ramp.reflections().map(|s| s.toa_sample).collect();
    assert!(
        !refl_toas.contains(&287),
        "spurious reflection at window boundary 287: {refl_toas:?}"
    );
    assert!(
        refl_toas.contains(&288),
        "missing true reflection peak at 288: {refl_toas:?}"
    );

    // 3. B-format DOA at tiny scale (1e-8): must match Wolfram unit DOA vector.
    let len = 4800;
    let mut w = vec![0.0_f32; len];
    let mut x = vec![0.0_f32; len];
    let mut y = vec![0.0_f32; len];
    let mut z = vec![0.0_f32; len];
    for i in 220..260 {
        let env = (-(i as f32 - 240.0).powi(2) / 16.0).exp();
        let carrier = (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 48_000.0).cos();
        let s = bformat_tiny_scale * env * carrier;
        w[i] = s;
        x[i] = 1.0 * s;
        y[i] = 2.0 * s;
        z[i] = -s;
    }
    let cfg_srir = SsirConfig {
        sample_rate: 48_000.0,
        mixing_time_ms: Some(40.0),
        doa_bandpass_order: 0,
        doa_bandpass_hz: (0.0, 96_000.0),
        ..SsirConfig::default()
    };
    let srir_res = analyze_srir(&[&w, &x, &y, &z], &cfg_srir);
    let got_doa = srir_res
        .direct_sound_doa()
        .expect("tiny-scale SRIR must preserve direct sound DOA");
    for (axis, (&got, &want)) in got_doa.iter().zip(want_doa.iter()).enumerate() {
        let err = (f64::from(got) - want).abs();
        assert_close_abs(f64::from(got), want, TOL, &format!("DOA axis {axis}"));
        max_err = max_err.max(err);
    }

    // 4. Mixing time scale invariance at 1e-13.
    let mt_len = 9600;
    let mut mt_rir = vec![0.0_f32; mt_len];
    mt_rir[48] = 1.0;
    mt_rir[240] = 0.5;
    mt_rir[480] = 0.3;
    let mut amp = 0.1_f32;
    let mut rng: u32 = 42;
    for s in mt_rir.iter_mut().skip(1440) {
        rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
        let noise = ((rng >> 16) as f32 / 32768.0) - 1.0;
        *s = noise * amp;
        amp *= 0.9997;
    }
    let mt_scaled: Vec<f32> = mt_rir.iter().map(|&s| s * mixing_tiny_scale).collect();
    let cfg_mt = SsirConfig::new(48_000.0);
    let r1 = analyze_rir(&mt_rir, &cfg_mt);
    let r2 = analyze_rir(&mt_scaled, &cfg_mt);
    assert_eq!(
        r1.mixing_time_samples, r2.mixing_time_samples,
        "mixing time not scale-invariant at 1e-13"
    );

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "unitless".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
