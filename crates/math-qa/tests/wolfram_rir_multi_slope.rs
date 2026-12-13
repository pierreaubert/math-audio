//! Wolfram cross-check: multi-slope room decay estimation (`estimate_multi_slope_decay`).
//!
//! Oracle: `wolfram/rir_multi_slope.wls` (closed-form truncated Schroeder EDC
//! for double-slope decay + stationary noise floor). Verifies accuracy at unity
//! scale, scale invariance at 1e-15, and short-tail (N=10) non-panicking safety.

use math_qa::{QaResult, assert_close, emit_result, provenance, reference};
use math_rir::{MultiSlopeConfig, estimate_multi_slope_decay};

const CASE: &str = "rir_multi_slope";
const CASE_ID: &str = "math-qa.rir-multi-slope.v1";
const TOL: f64 = 0.15;

struct DoubleSlopeParams {
    fs: f64,
    dur: f64,
    tau1: f64,
    amp1: f64,
    tau2: f64,
    amp2: f64,
    noise_amp: f64,
}

fn build_double_slope_rir(p: &DoubleSlopeParams, scale: f64) -> Vec<f32> {
    let n = (p.fs * p.dur) as usize;
    let ln_1e6 = 6.0 * std::f64::consts::LN_10;
    let r1 = ln_1e6 / p.tau1;
    let r2 = ln_1e6 / p.tau2;
    let mut rir = Vec::with_capacity(n);
    let mut state: u64 = 0x1234_5678_9abc_def0;
    for i in 0..n {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let sign = if (state >> 63) == 0 {
            1.0_f64
        } else {
            -1.0_f64
        };
        let t = i as f64 / p.fs;
        let e_inst =
            p.amp1 * r1 * (-r1 * t).exp() + p.amp2 * r2 * (-r2 * t).exp() + p.noise_amp / p.dur;
        rir.push((scale * sign * (e_inst / p.fs).sqrt()) as f32);
    }
    rir
}

#[test]
fn wolfram_rir_multi_slope() {
    let Some(ref_json) = reference(CASE, "rir_multi_slope.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let fs = ref_json["sample_rate_hz"].as_f64().unwrap();
    let dur = ref_json["duration_s"].as_f64().unwrap();
    let tau1 = ref_json["tau1_s"].as_f64().unwrap();
    let amp1 = ref_json["amp1"].as_f64().unwrap();
    let tau2 = ref_json["tau2_s"].as_f64().unwrap();
    let amp2 = ref_json["amp2"].as_f64().unwrap();
    let noise_amp = ref_json["noise_amp"].as_f64().unwrap();
    let expected_noise_rate = ref_json["noise_floor_rate"].as_f64().unwrap();
    let tiny_scale = ref_json["tiny_scale"].as_f64().unwrap();

    // 1. Short-tail boundary (N=10): must not panic in clamp(16, n).
    let short_rir: Vec<f32> = (0..10_i32).map(|i| 0.5_f32.powi(i)).collect();
    let short_res = estimate_multi_slope_decay(&short_rir, fs, &MultiSlopeConfig::default());
    assert!(short_res.r_squared.is_finite());

    // 2. Unity scale and tiny scale (1e-15) double-slope recovery.
    let cfg = MultiSlopeConfig::default();
    let params = DoubleSlopeParams {
        fs,
        dur,
        tau1,
        amp1,
        tau2,
        amp2,
        noise_amp,
    };
    let rir_unity = build_double_slope_rir(&params, 1.0);
    let rir_tiny = build_double_slope_rir(&params, tiny_scale);

    let mut max_rel_err = 0.0_f64;
    for (label, rir) in [("unity", &rir_unity), ("tiny_1e-15", &rir_tiny)] {
        let res = estimate_multi_slope_decay(rir, fs, &cfg);
        assert!(
            res.r_squared > 0.99,
            "{label}: r_squared = {}",
            res.r_squared
        );
        assert!(
            res.slopes.len() >= 2,
            "{label}: expected >= 2 slopes, got {:?}",
            res.slopes
        );
        let fast = res.slopes[0];
        let slow = res.slopes[res.slopes.len() - 1];
        assert_close(fast.t60_s, tau1, TOL, &format!("{label} fast T60"));
        assert_close(slow.t60_s, tau2, TOL, &format!("{label} slow T60"));
        max_rel_err = max_rel_err.max((fast.t60_s - tau1).abs() / tau1);
        max_rel_err = max_rel_err.max((slow.t60_s - tau2).abs() / tau2);
        assert_close(
            res.noise_floor_rate,
            expected_noise_rate,
            0.25,
            &format!("{label} noise floor rate"),
        );
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "t60_relative_error".to_string(),
        unit: "ratio".to_string(),
        error: max_rel_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
