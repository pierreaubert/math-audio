//! Wolfram cross-check: RTPGHI Cauchy-Riemann gradients & Prusa et al. (2017)
//! Alg. 1 heap frontier propagation across rising impulse, linear chirp ridge,
//! and stationary off-bin tone.
//!
//! Oracle: `wolfram/dsp_rtpghi_heap.wls`.

use math_audio_dsp::rtpghi::RtpghiProcessor;
use math_qa::{QaResult, emit_result, provenance, reference};

const CASE: &str = "dsp_rtpghi_heap";
const CASE_ID: &str = "math-qa.dsp-rtpghi-heap.v1";
const TOL: f64 = 1e-4;

fn wrap_pi(x: f64) -> f64 {
    let two_pi = 2.0 * std::f64::consts::PI;
    (x + std::f64::consts::PI).rem_euclid(two_pi) - std::f64::consts::PI
}

fn circular_dist(a: f64, b: f64) -> f64 {
    wrap_pi(a - b).abs()
}

#[test]
fn wolfram_dsp_rtpghi_heap() {
    let Some(ref_json) = reference(CASE, "dsp_rtpghi_heap.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let fft_size = ref_json["fft_size"].as_u64().unwrap() as usize;
    let hop_size = ref_json["hop_size"].as_u64().unwrap() as usize;

    let mut max_err = 0.0_f64;

    // 1. Rising impulse: frame 2 has log_mag > prev_log_mag; Prusa Alg. 1 sweeps
    // across frequency with exact dPhi/df = -pi*H/M between adjacent bins.
    let imp_frames: Vec<Vec<f64>> =
        serde_json::from_value(ref_json["impulse_frames"].clone()).unwrap();
    let expected_dphi_freq: f64 =
        serde_json::from_value(ref_json["impulse_expected_dphi_freq"].clone()).unwrap();

    let mut proc = RtpghiProcessor::new(fft_size, hop_size);
    let mut last_phases = Vec::new();
    for frame in &imp_frames {
        let f32_frame: Vec<f32> = frame.iter().map(|&v| v as f32).collect();
        last_phases = proc.process_frame(&f32_frame);
    }
    for k in 1..last_phases.len() {
        let dphi = wrap_pi(f64::from(last_phases[k]) - f64::from(last_phases[k - 1]));
        let err = circular_dist(dphi, expected_dphi_freq);
        max_err = max_err.max(err);
        assert!(
            err <= TOL,
            "impulse bin {k}: dphi={dphi:.6e}, expected={expected_dphi_freq:.6e}, err={err:.6e} > {TOL}"
        );
    }

    // 2. Linear chirp ridge k0 = 20.0 -> 20.5: trapezoidal dPhi/dt at bin 20
    let chirp_frames: Vec<Vec<f64>> =
        serde_json::from_value(ref_json["chirp_frames"].clone()).unwrap();
    let expected_chirp_adv: f64 =
        serde_json::from_value(ref_json["chirp_expected_advance_bin20"].clone()).unwrap();

    proc.reset();
    let p0 = proc.process_frame(
        &chirp_frames[0]
            .iter()
            .map(|&v| v as f32)
            .collect::<Vec<_>>(),
    );
    let p1 = proc.process_frame(
        &chirp_frames[1]
            .iter()
            .map(|&v| v as f32)
            .collect::<Vec<_>>(),
    );
    let chirp_adv = wrap_pi(f64::from(p1[20]) - f64::from(p0[20]));
    let chirp_err = circular_dist(chirp_adv, expected_chirp_adv);
    max_err = max_err.max(chirp_err);
    assert!(
        chirp_err <= TOL,
        "chirp bin 20 advance={chirp_adv:.6e}, expected={expected_chirp_adv:.6e}, err={chirp_err:.6e} > {TOL}"
    );

    // 3. Stationary off-bin tone k0 = 20.5: dPhi/dt at bins 20 and 21
    let stat_frames: Vec<Vec<f64>> =
        serde_json::from_value(ref_json["stationary_frames"].clone()).unwrap();
    let expected_stat_adv: f64 =
        serde_json::from_value(ref_json["stationary_expected_advance"].clone()).unwrap();

    proc.reset();
    let s0 = proc.process_frame(&stat_frames[0].iter().map(|&v| v as f32).collect::<Vec<_>>());
    let s1 = proc.process_frame(&stat_frames[1].iter().map(|&v| v as f32).collect::<Vec<_>>());
    for k in [20usize, 21] {
        let adv = wrap_pi(f64::from(s1[k]) - f64::from(s0[k]));
        let err = circular_dist(adv, expected_stat_adv);
        max_err = max_err.max(err);
        assert!(
            err <= TOL,
            "stationary bin {k} advance={adv:.6e}, expected={expected_stat_adv:.6e}, err={err:.6e} > {TOL}"
        );
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "rad".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
