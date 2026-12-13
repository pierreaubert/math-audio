//! Wolfram cross-check: `smooth_phase_via_group_delay` on degenerate
//! (descending/unsorted, duplicate-frequency, and DC non-finite) grids.
//!
//! Oracle: `wolfram/iir_phase_smooth_degeneracy.wls`.

use math_audio_iir_fir::smooth_phase_via_group_delay;
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "iir_phase_smooth_degeneracy";
const CASE_ID: &str = "math-qa.iir-phase-smooth-degeneracy.v1";
const TOL: f64 = 1e-3;

#[test]
fn wolfram_iir_phase_smooth_degeneracy() {
    let Some(ref_json) = reference(CASE, "iir_phase_smooth_degeneracy.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let desc_freqs: Vec<f64> = serde_json::from_value(ref_json["desc_freqs_hz"].clone()).unwrap();
    let desc_phase: Vec<f64> = serde_json::from_value(ref_json["desc_phase_rad"].clone()).unwrap();
    let expected_desc: Vec<f64> =
        serde_json::from_value(ref_json["expected_desc_rad"].clone()).unwrap();
    let dup_freqs: Vec<f64> = serde_json::from_value(ref_json["dup_freqs_hz"].clone()).unwrap();
    let expected_dup: Vec<f64> =
        serde_json::from_value(ref_json["expected_dup_ideal_rad"].clone()).unwrap();
    let dc_pos_freqs: Vec<f64> =
        serde_json::from_value(ref_json["dc_pos_freqs_hz"].clone()).unwrap();
    let expected_dc_pos: Vec<f64> =
        serde_json::from_value(ref_json["expected_dc_pos_rad"].clone()).unwrap();

    let got_desc = smooth_phase_via_group_delay(&desc_freqs, &desc_phase, 0.5);
    assert_eq!(got_desc.len(), expected_desc.len());
    let mut max_err = 0.0_f64;
    for (i, (&got, &want)) in got_desc.iter().zip(expected_desc.iter()).enumerate() {
        assert_close_abs(got, want, 1e-9, &format!("descending grid index {i}"));
        max_err = max_err.max((got - want).abs());
    }

    // Perturb duplicate bin by 1e-4 rad; pre-fix divides by MIN_DF=1e-9 -> ~1e7 rad error.
    let mut dup_phase = expected_dup.clone();
    dup_phase[1] += 1e-4;
    let got_dup = smooth_phase_via_group_delay(&dup_freqs, &dup_phase, 0.5);
    assert_eq!(got_dup.len(), expected_dup.len());
    for (i, (&got, &want)) in got_dup.iter().zip(expected_dup.iter()).enumerate() {
        assert_close_abs(got, want, TOL, &format!("duplicate grid index {i}"));
        max_err = max_err.max((got - want).abs());
    }

    // DC non-finite phases (NaN and Infinity at freqs[0] == 0.0) must not poison positive bins.
    let mut dc_freqs = vec![0.0];
    dc_freqs.extend_from_slice(&dc_pos_freqs);
    for bad_dc in [f64::NAN, f64::INFINITY] {
        let mut dc_phase = vec![bad_dc];
        dc_phase.extend_from_slice(&expected_dc_pos);
        let got_dc = smooth_phase_via_group_delay(&dc_freqs, &dc_phase, 0.33);
        assert_eq!(got_dc.len(), dc_freqs.len());
        for (i, (&got, &want)) in got_dc[1..].iter().zip(expected_dc_pos.iter()).enumerate() {
            assert_close_abs(got, want, 1e-9, &format!("dc={bad_dc} positive bin {i}"));
            max_err = max_err.max((got - want).abs());
        }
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
