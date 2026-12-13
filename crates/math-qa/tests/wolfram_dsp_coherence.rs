//! Wolfram cross-check: magnitude-squared coherence across scales & phase spreads.
//!
//! Oracle: `wolfram/dsp_coherence.wls`.
//! Verifies low-level realizations (1e-10, 1e-30) are not zeroed by an f64::EPSILON
//! power gate, huge realizations (1e20) do not overflow, and mixed phase realizations
//! match exact MSC.

use math_audio_dsp::analysis::compute_coherence_from_realizations;
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};
use rustfft::num_complex::Complex;

const CASE: &str = "dsp_coherence";
const CASE_ID: &str = "math-qa.dsp-coherence.v1";
const TOL: f64 = 1e-6;

#[test]
fn wolfram_dsp_coherence() {
    let Some(ref_json) = reference(CASE, "dsp_coherence.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let want_low1: f64 = serde_json::from_value(ref_json["identical_1e_minus_10"].clone()).unwrap();
    let want_low2: f64 = serde_json::from_value(ref_json["identical_1e_minus_30"].clone()).unwrap();
    let want_huge: f64 = serde_json::from_value(ref_json["identical_1e_plus_20"].clone()).unwrap();
    let want_spread: f64 = serde_json::from_value(ref_json["phase_spread_30_10"].clone()).unwrap();
    let want_mixed: f64 = serde_json::from_value(ref_json["mixed_six"].clone()).unwrap();

    let c_low1 = vec![vec![Complex::new(0.6e-10_f32, 0.8e-10_f32)]; 4];
    let c_low2 = vec![vec![Complex::new(1.0e-30_f32, -0.5e-30_f32)]; 4];
    let c_huge = vec![vec![Complex::new(0.3e20_f32, 0.4e20_f32)]; 4];
    let c_spread: Vec<Vec<Complex<f32>>> = [-30.0_f32, -10.0, 10.0, 30.0]
        .iter()
        .map(|deg| {
            let r = deg.to_radians();
            vec![Complex::new(r.cos(), r.sin())]
        })
        .collect();
    let c_mixed = vec![
        vec![Complex::new(1.0_f32, 1.0)],
        vec![Complex::new(1.0, -1.0)],
        vec![Complex::new(2.0, 0.0)],
        vec![Complex::new(0.0, 2.0)],
        vec![Complex::new(-1.0, 1.0)],
        vec![Complex::new(1.0, 2.0)],
    ];

    let mut max_err = 0.0_f64;
    for (label, input, want) in [
        ("identical_1e_minus_10", c_low1, want_low1),
        ("identical_1e_minus_30", c_low2, want_low2),
        ("identical_1e_plus_20", c_huge, want_huge),
        ("phase_spread_30_10", c_spread, want_spread),
        ("mixed_six", c_mixed, want_mixed),
    ] {
        let got = f64::from(compute_coherence_from_realizations(&input).unwrap()[0]);
        assert_close_abs(got, want, TOL, label);
        max_err = max_err.max((got - want).abs());
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "ratio".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
