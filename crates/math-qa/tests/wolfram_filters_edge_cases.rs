//! Wolfram cross-check: odd-order Butterworth LP/HP complex response + FIR
//! edge-case invariants (`FirPhase::Minimum` flat 0 dB target and 3-way
//! `MultibandFirCrossover` unity sum).
//!
//! Oracle: `wolfram/filters_edge_cases.wls` (exact bilinear-transformed 1st-,
//! 3rd-, and 5th-order Butterworth lowpass and highpass transfer functions).

use math_audio_iir_fir::{
    FirDesignConfig, FirPhase, MultibandFirCrossover, WindowType, generate_fir_from_response,
    peq_butterworth_highpass, peq_butterworth_lowpass,
};
use math_qa::{QaResult, complex_rel_error, emit_result, provenance, reference};
use num_complex::Complex64;

const CASE: &str = "filters_edge_cases";
const CASE_ID: &str = "math-qa.filters-edge-cases.v1";
const TOL_REL: f64 = 1e-9;

#[test]
fn wolfram_filters_edge_cases() {
    let Some(ref_json) = reference(CASE, "filters_edge_cases.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let fs = ref_json["sample_rate"].as_f64().unwrap();
    let fc = ref_json["cutoff_hz"].as_f64().unwrap();
    let entries = ref_json["entries"].as_array().unwrap();

    let mut max_err: f64 = 0.0;
    for entry in entries {
        let kind = entry["kind"].as_str().unwrap();
        let order = entry["order"].as_u64().unwrap() as usize;
        let freq = entry["freq"].as_f64().unwrap();
        let h_pair = entry["h"].as_array().unwrap();
        let expected = Complex64::new(h_pair[0].as_f64().unwrap(), h_pair[1].as_f64().unwrap());

        let peq = match kind {
            "lp" => peq_butterworth_lowpass(order, fc, fs),
            "hp" => peq_butterworth_highpass(order, fc, fs),
            other => panic!("unexpected kind {other}"),
        };
        let actual = peq.iter().fold(Complex64::new(1.0, 0.0), |acc, (w, bq)| {
            acc * bq.complex_response(freq) * *w
        });
        let err = complex_rel_error(actual, expected);
        assert!(
            err <= TOL_REL,
            "Butterworth {kind} order {order} at {freq} Hz: actual={actual} expected={expected} rel_err={err:.3e}"
        );
        max_err = max_err.max(err);
    }

    // Companion edge-case guard 1: FirPhase::Minimum on a flat 0 dB target
    // must preserve unit gain at index 0 (not silence the impulse via symmetric
    // windowing around the center).
    let freqs = [20.0, 100.0, 1000.0, 10000.0, 20000.0];
    let flat_db = [0.0; 5];
    let cfg = FirDesignConfig {
        n_taps: 256,
        sample_rate: fs,
        phase: FirPhase::Minimum,
        window: WindowType::Hann,
        ..FirDesignConfig::default()
    };
    let taps = generate_fir_from_response(&freqs, &flat_db, &cfg);
    assert!(
        (taps[0] - 1.0).abs() < 1e-2,
        "FirPhase::Minimum flat 0 dB target must keep unit impulse at tap 0, got {}",
        taps[0]
    );

    // Companion edge-case guard 2: 3-way MultibandFirCrossover must time-align
    // all bands and sum to an exact unit impulse at total_latency.
    let n_taps = 65;
    let mut xover = MultibandFirCrossover::<f64>::new(&[300.0, 3000.0], fs, 1, n_taps);
    let latency = xover.latency_samples();
    let total_len = latency + n_taps + 16;
    let mut b0 = [0.0_f64; 1];
    let mut b1 = [0.0_f64; 1];
    let mut b2 = [0.0_f64; 1];
    let mut sum_ir = Vec::with_capacity(total_len);
    for n in 0..total_len {
        let x = [if n == 0 { 1.0 } else { 0.0 }];
        let mut bands = [&mut b0[..], &mut b1[..], &mut b2[..]];
        xover.process_frame(&x, &mut bands);
        sum_ir.push(b0[0] + b1[0] + b2[0]);
    }
    assert!(
        (sum_ir[latency] - 1.0).abs() < 1e-6,
        "3-way MultibandFirCrossover peak at latency={latency} must be 1.0, got {}",
        sum_ir[latency]
    );
    let max_off_peak = sum_ir
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != latency)
        .map(|(_, v)| v.abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_off_peak < 1e-6,
        "3-way MultibandFirCrossover off-peak residual must be < 1e-6, got {max_off_peak:.3e}"
    );

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "complex_response_relative_error".to_string(),
        unit: "ratio".to_string(),
        error: max_err,
        tolerance: TOL_REL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
