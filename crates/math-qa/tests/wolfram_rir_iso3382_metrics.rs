//! Wolfram cross-check: ISO 3382 room-acoustics metrics (`EDT`, `T20`, `T30`,
//! `C50`, `C80`, `D50`, `Ts`) on closed-form exponential decays plus Abel-Huang
//! Gaussian echo-density mixing time detection.
//!
//! Oracle: `wolfram/rir_iso3382_metrics.wls`.

use math_qa::{NormalizedErrors, assert_close_abs, assert_finite_close, reference, rel_error};
use math_rir::{SsirConfig, analyze_iso3382, analyze_rir};

const CASE: &str = "rir_iso3382_metrics";
const CASE_ID: &str = "math-qa.rir-iso3382-metrics.v1";

#[test]
fn wolfram_rir_iso3382_metrics() {
    let Some(ref_json) = reference(CASE, "rir_iso3382_metrics.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let sr = ref_json["sample_rate_hz"].as_f64().unwrap();
    let decay_tol = ref_json["decay_tolerance"].as_f64().unwrap();
    let clarity_tol = ref_json["clarity_db_tolerance"].as_f64().unwrap();
    let def_tol = ref_json["definition_tolerance"].as_f64().unwrap();
    let ts_tol = ref_json["ts_tolerance"].as_f64().unwrap();
    let mixing_target_ms = ref_json["mixing_transition_ms"].as_f64().unwrap();
    let mixing_tol_ms = ref_json["mixing_time_ms_tolerance"].as_f64().unwrap();

    let mut errors = NormalizedErrors::try_new(CASE_ID).expect("valid manifest case");

    // 1. Cross-check ISO 3382 metrics on both short (0.6 s) and long (1.2 s) exponential decays.
    for room_key in ["short_room", "long_room"] {
        let room = &ref_json[room_key];
        let t60 = room["t60_s"].as_f64().unwrap();
        let alpha = 3.0 * 10.0_f64.ln() / t60;
        // 3.0 * T60 => -180 dB tail (well past f32 floor, zero truncation bias).
        let n = (3.0 * t60 * sr) as usize;
        let predelay = 48usize;
        let mut rir = vec![0.0_f32; predelay + n];
        for i in 0..n {
            let t = i as f64 / sr;
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            rir[predelay + i] = (sign * (-alpha * t).exp()) as f32;
        }

        let m = analyze_iso3382(&rir, sr);
        assert!(m.fit_is_valid(), "{room_key}: invalid decay fit: {m:?}");

        let edt_ref = room["edt_s"].as_f64().unwrap();
        let t20_ref = room["t20_s"].as_f64().unwrap();
        let t30_ref = room["t30_s"].as_f64().unwrap();
        let d50_ref = room["d50"].as_f64().unwrap();
        let c50_ref = room["c50_db"].as_f64().unwrap();
        let c80_ref = room["c80_db"].as_f64().unwrap();
        let ts_ref = room["ts_s"].as_f64().unwrap();

        assert_finite_close(m.edt_s, edt_ref, decay_tol, &format!("{room_key} EDT"));
        assert_finite_close(m.t20_s, t20_ref, decay_tol, &format!("{room_key} T20"));
        assert_finite_close(m.t30_s, t30_ref, decay_tol, &format!("{room_key} T30"));
        errors.record(
            "decay",
            rel_error(m.edt_s, edt_ref)
                .max(rel_error(m.t20_s, t20_ref))
                .max(rel_error(m.t30_s, t30_ref)),
        );

        assert_close_abs(m.c50_db, c50_ref, clarity_tol, &format!("{room_key} C50"));
        assert_close_abs(m.c80_db, c80_ref, clarity_tol, &format!("{room_key} C80"));
        errors.record(
            "clarity_db",
            (m.c50_db - c50_ref).abs().max((m.c80_db - c80_ref).abs()),
        );

        assert_finite_close(m.d50, d50_ref, def_tol, &format!("{room_key} D50"));
        errors.record("definition", rel_error(m.d50, d50_ref));

        assert_finite_close(m.ts_s, ts_ref, ts_tol, &format!("{room_key} Ts"));
        errors.record("ts", rel_error(m.ts_s, ts_ref));
    }

    // 2. Abel-Huang Gaussian echo-density mixing time on a 20 ms sparse->diffuse transition.
    let n_mix = (0.3 * sr) as usize;
    let mut mix_rir = vec![0.0_f32; n_mix];
    let direct_idx = 100usize;
    mix_rir[direct_idx] = 1.0;
    mix_rir[direct_idx + 200] = 0.25;
    mix_rir[direct_idx + 450] = -0.18;

    let tail_start = direct_idx + (mixing_target_ms * 1e-3 * sr).round() as usize;
    let mut state: u64 = 0x1234_5678_9abc_def0;
    let mut next_u01 = || -> f64 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    };
    for (i, sample) in mix_rir.iter_mut().enumerate().skip(tail_start) {
        let u1 = next_u01().max(1e-12);
        let u2 = next_u01();
        let g = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        let t = (i - tail_start) as f64 / sr;
        let env = (-6.907_755 * t / 0.4).exp();
        *sample = (0.05 * env * g) as f32;
    }

    let ssir = analyze_rir(&mix_rir, &SsirConfig::new(sr));
    let tm_ms = ssir.mixing_time_ms();
    assert_close_abs(tm_ms, mixing_target_ms, mixing_tol_ms, "mixing_time_ms");
    errors.record("mixing_time_ms", (tm_ms - mixing_target_ms).abs());

    errors.emit(CASE_ID, &ref_json);
}
