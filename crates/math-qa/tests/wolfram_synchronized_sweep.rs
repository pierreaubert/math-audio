//! Wolfram cross-check: Novak (2015) synchronized swept-sine even-harmonic phase.
//!
//! Oracle: `wolfram/synchronized_sweep.wls` (exact TrigReduce harmonic & monomial
//! coefficients for y = 0.8 x + 0.5 x^2 - 0.16 x^3). Even harmonics carry Cos(m phi)
//! and require -j positive-frequency rotation so h_2 is a symmetric pulse, not a
//! Hilbert transform.

use math_audio_analog::swept_sine::{SynchronizedSweep, harmonics_to_monomial_branches};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "synchronized_sweep";
const CASE_ID: &str = "math-qa.synchronized-sweep.v1";
const TOL: f64 = 0.05;

#[test]
fn wolfram_synchronized_sweep() {
    let Some(ref_json) = reference(CASE, "synchronized_sweep.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let values = ref_json["values"].clone();

    let fs = 48_000.0;
    let sweep = SynchronizedSweep::new(200.0, 12_000.0, 0.25, fs);
    let x = sweep.generate();
    let y: Vec<f64> = x
        .iter()
        .map(|&v| 0.8 * v + 0.5 * v * v - 0.16 * v * v * v)
        .collect();
    let harmonics = sweep.deconvolve_harmonics(&y, 3, 64);
    let branches = harmonics_to_monomial_branches(&harmonics);
    let bw_frac = (sweep.f2_hz - sweep.f1_hz) / (0.5 * fs);

    let cases = [
        ("h1", harmonics[0][0] / bw_frac),
        ("h2", harmonics[1][0] / bw_frac),
        ("h3", harmonics[2][0] / bw_frac),
        ("g1", branches[0][0] / bw_frac),
        ("g2", branches[1][0] / bw_frac),
        ("g3", branches[2][0] / bw_frac),
    ];

    let mut max_err = 0.0_f64;
    for (key, got) in cases {
        let want: f64 = serde_json::from_value(values[key].clone()).unwrap();
        assert_close_abs(got, want, TOL, key);
        max_err = max_err.max((got - want).abs());
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "amplitude".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
