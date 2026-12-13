//! Wolfram cross-check: FDN unitary scattering matrices, Jot RT60 decay,
//! NaN-parameter resilience, and extreme-input saturation invariants.
//!
//! Oracle: `wolfram/dsp_fdn_edge_cases.wls`.

use math_audio_dsp::fdn::{Fdn, FeedbackMatrixKind};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "dsp_fdn_edge_cases";
const CASE_ID: &str = "math-qa.dsp-fdn-edge-cases.v1";
const TOL: f64 = 0.05;

#[test]
fn wolfram_dsp_fdn_edge_cases() {
    let Some(ref_json) = reference(CASE, "dsp_fdn_edge_cases.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let num_lines = ref_json["num_lines"].as_u64().unwrap() as usize;
    let sr = ref_json["sample_rate_hz"].as_f64().unwrap();
    let rt60 = ref_json["rt60_s"].as_f64().unwrap() as f32;
    let clamp_limit = ref_json["clamp_limit"].as_f64().unwrap() as f32;
    let h_err_oracle = ref_json["hadamard_unitary_err"].as_f64().unwrap();
    let hh_err_oracle = ref_json["householder_unitary_err"].as_f64().unwrap();
    assert!(h_err_oracle < 1e-12 && hh_err_oracle < 1e-12);

    // 1. Both Hadamard and Householder matrices must be unitary, and NaN tol must fail.
    let mut fdn = Fdn::new(num_lines, sr);
    assert!(fdn.is_feedback_matrix_unitary(1e-5));
    assert!(
        !fdn.is_feedback_matrix_unitary(f32::NAN),
        "NaN tolerance must not validate unitarity"
    );
    fdn.set_feedback_matrix_kind(FeedbackMatrixKind::Householder);
    assert!(fdn.is_feedback_matrix_unitary(1e-5));
    assert!(!fdn.is_feedback_matrix_unitary(f32::NAN));

    // 2. NaN damping must not poison absorption_coeff into producing NaN outputs.
    fdn.set_feedback_matrix_kind(FeedbackMatrixKind::Hadamard);
    fdn.set_room_params(rt60, f32::NAN, 1.0, sr);
    fdn.process_stereo(1.0, 1.0);
    for step in 0..4800 {
        let (l, r) = fdn.process_stereo(0.0, 0.0);
        assert!(
            l.is_finite() && r.is_finite(),
            "NaN damping poisoned FDN output at step {step}: ({l}, {r})"
        );
    }

    // 3. Infinite size must not OOM / panic; extreme finite input must saturate cleanly without NaN.
    fdn.reset();
    fdn.set_room_params(1.0, 0.0, f32::INFINITY, sr);
    let (l_inf_sz, r_inf_sz) = fdn.process_stereo(0.5, 0.5);
    assert!(l_inf_sz.is_finite() && r_inf_sz.is_finite());

    fdn.reset();
    fdn.set_room_params(1.0, 0.0, 0.05, sr);
    for step in 0..300 {
        let (l, r) = fdn.process_stereo(f32::MAX, f32::MAX);
        assert!(
            l.is_finite() && r.is_finite() && l.abs() <= clamp_limit && r.abs() <= clamp_limit,
            "f32::MAX input broke clamp/finiteness at step {step}: ({l}, {r})"
        );
    }
    assert!(
        fdn.saturated(),
        "f32::MAX drive must latch saturation instead of overflowing mono mix to 0"
    );

    fdn.reset();
    for step in 0..300 {
        let (l, r) = fdn.process_stereo(1e38, 1e38);
        assert!(
            l.is_finite() && r.is_finite() && l.abs() <= clamp_limit && r.abs() <= clamp_limit,
            "1e38 input overflowed FWHT to NaN at step {step}: ({l}, {r})"
        );
    }
    assert!(fdn.saturated());

    // 4. Measure low-frequency RT60 (where 1-pole absorption DC gain = 1.0)
    //    against Wolfram target `rt60_s = 1.5 s`.
    let mut fdn_t60 = Fdn::new(num_lines, sr);
    fdn_t60.set_room_params(rt60, 0.0, 1.0, sr);
    let burst_len = (0.04 * sr) as usize; // 2 cycles of 50 Hz
    for i in 0..burst_len {
        let s = (2.0 * std::f64::consts::PI * 50.0 * i as f64 / sr).sin() as f32;
        fdn_t60.process_stereo(s, s);
    }

    let block = (0.05 * sr) as usize;
    let n_blocks = 30;
    let mut block_db = Vec::with_capacity(n_blocks);
    for _ in 0..n_blocks {
        let mut energy = 0.0_f64;
        for _ in 0..block {
            let (l, r) = fdn_t60.process_stereo(0.0, 0.0);
            energy += f64::from(l) * f64::from(l) + f64::from(r) * f64::from(r);
        }
        block_db.push(10.0 * energy.max(1e-15).log10());
    }
    let fit_start = 2;
    let fit_end = 20;
    let n = (fit_end - fit_start) as f64;
    let xs: Vec<f64> = (fit_start..fit_end)
        .map(|b| (b as f64 + 0.5) * block as f64 / sr)
        .collect();
    let ys = &block_db[fit_start..fit_end];
    let mean_x = xs.iter().sum::<f64>() / n;
    let mean_y = ys.iter().sum::<f64>() / n;
    let mut cov = 0.0;
    let mut var = 0.0;
    for (x, y) in xs.iter().zip(ys) {
        cov += (x - mean_x) * (y - mean_y);
        var += (x - mean_x) * (x - mean_x);
    }
    let t60_est = -60.0 / (cov / var);
    let err = (t60_est - f64::from(rt60)).abs();
    assert_close_abs(t60_est, f64::from(rt60), TOL, "measured FDN T60");

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "s".to_string(),
        error: err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
