//! Wolfram cross-check: octave-band filter impulse response at the
//! record edge.
//!
//! Oracle: `wolfram/bands_edge.wls` (Parseval integrals of the
//! bilinear Butterworth magnitude: filtfilt peak h[0] and total
//! energy, plus the zero-extension edge energy share). A delta at
//! sample 0 must give the same peak as an interior delta and retain
//! only its causal half of the energy.

use math_qa::{QaResult, emit_result, provenance, reference};
use math_rir::{BandWidth, bandpass};

const CASE: &str = "bands_edge";
const CASE_ID: &str = "math-qa.bands-edge.v1";
const PEAK_TOL: f64 = 2e-3;
const RATIO_TOL: f64 = 0.02;

#[test]
fn wolfram_bands_edge() {
    let Some(ref_json) = reference(CASE, "bands_edge.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let expected_peak: f64 = serde_json::from_value(ref_json["peak"].clone()).unwrap();
    let expected_energy: f64 = serde_json::from_value(ref_json["total_energy"].clone()).unwrap();
    let expected_ratio: f64 =
        serde_json::from_value(ref_json["edge_energy_ratio"].clone()).unwrap();

    let sr = 48_000.0f64;
    let n = 48_000usize;
    let mut interior = vec![0.0f32; n];
    interior[n / 2] = 1.0;
    let interior_out = bandpass(&interior, 250.0, BandWidth::Octave, sr, 4);
    let mut edge = vec![0.0f32; n];
    edge[0] = 1.0;
    let edge_out = bandpass(&edge, 250.0, BandWidth::Octave, sr, 4);

    let peak = |x: &[f32]| x.iter().map(|v| f64::from(v.abs())).fold(0.0, f64::max);
    let energy = |x: &[f32]| x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
    let interior_peak = peak(&interior_out);
    let interior_energy = energy(&interior_out);
    let edge_peak = peak(&edge_out);
    let edge_ratio = energy(&edge_out) / interior_energy;

    let mut max_err = 0.0f64;
    for (got, want, tol, what) in [
        (interior_peak, expected_peak, PEAK_TOL, "interior peak"),
        (edge_peak, expected_peak, PEAK_TOL, "edge peak"),
        (
            interior_energy,
            expected_energy,
            PEAK_TOL,
            "interior energy",
        ),
    ] {
        let rel = (got - want).abs() / want;
        assert!(rel <= tol, "{what}: got {got} want {want} rel {rel:.3e}");
        max_err = max_err.max(rel);
    }
    let ratio_err = (edge_ratio - expected_ratio).abs();
    assert!(
        ratio_err <= RATIO_TOL,
        "edge energy ratio: got {edge_ratio} want {expected_ratio}"
    );
    max_err = max_err.max(ratio_err);
    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "ratio".to_string(),
        error: max_err,
        tolerance: RATIO_TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
