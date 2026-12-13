//! Wolfram cross-check: `compute_album_gain` and `compute_album_gain_pooled`
//! ReplayGain 2.0 (-18 LUFS reference) and ITU-R BS.1770-4 two-pass gating.
//!
//! Oracle: `wolfram/dsp_replaygain_album.wls`. Tolerance `1e-9` dB.

use math_audio_dsp::replaygain::{compute_album_gain, compute_album_gain_pooled};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "dsp_replaygain_album";
const CASE_ID: &str = "math-qa.dsp-replaygain-album.v1";
const TOL: f64 = 1e-9;

#[test]
fn wolfram_dsp_replaygain_album() {
    let Some(ref_json) = reference(CASE, "dsp_replaygain_album.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let e14: f64 = serde_json::from_value(ref_json["e_minus14"].clone()).unwrap();
    let e20: f64 = serde_json::from_value(ref_json["e_minus20"].clone()).unwrap();
    let e28: f64 = serde_json::from_value(ref_json["e_minus28"].clone()).unwrap();
    let e80: f64 = serde_json::from_value(ref_json["e_minus80"].clone()).unwrap();
    let want_a: f64 = serde_json::from_value(ref_json["case_a_gain_db"].clone()).unwrap();
    let want_b: f64 = serde_json::from_value(ref_json["case_b_gain_db"].clone()).unwrap();
    let want_c: f64 = serde_json::from_value(ref_json["case_c_gain_db"].clone()).unwrap();

    let mut max_err = 0.0_f64;

    // Case A: Active blocks mixed with sub-threshold (-80 LUFS and 0.0) blocks.
    // Pass 1 absolute gate (-70 LUFS) must discard -80 LUFS and 0.0 before Pass 2.
    let mut t1 = vec![e14, e14];
    t1.extend(vec![e80; 100]);
    let mut t2 = vec![e20, e20];
    t2.extend(vec![0.0; 50]);
    let (gain_a, peak_a) = compute_album_gain_pooled(&[(0.5, t1), (0.8, t2)])
        .expect("Case A must produce finite album gain");
    assert_close_abs(gain_a, want_a, TOL, "Case A pooled gain");
    assert_close_abs(peak_a, 0.8, TOL, "Case A album peak");
    max_err = max_err.max((gain_a - want_a).abs());

    // Sub-threshold-only tracks (< -70 LUFS) must return None.
    assert!(
        compute_album_gain_pooled(&[(0.1, vec![e80; 10]), (0.2, vec![0.0; 5])]).is_none(),
        "sub-threshold tracks must be gated out to None"
    );

    // Case B: -14 LUFS and -28 LUFS -> -28 LUFS gated out by Pass 2 (-10 LU relative gate).
    let (gain_b, _) = compute_album_gain_pooled(&[(0.4, vec![e14, e14]), (0.3, vec![e28, e28])])
        .expect("Case B must produce finite album gain");
    assert_close_abs(gain_b, want_b, TOL, "Case B pooled gain");
    max_err = max_err.max((gain_b - want_b).abs());

    // Case C: compute_album_gain weighted energy average & zero-energy rejection.
    let (gain_c, peak_c) = compute_album_gain(&[(0.4, 3, 3.0 * e14), (0.9, 5, 5.0 * e20)])
        .expect("Case C must produce finite album gain");
    assert_close_abs(gain_c, want_c, TOL, "Case C compute_album_gain");
    assert_close_abs(peak_c, 0.9, TOL, "Case C album peak");
    max_err = max_err.max((gain_c - want_c).abs());

    assert!(
        compute_album_gain(&[(0.5, 4, 0.0)]).is_none(),
        "zero-energy track with positive block count must return None, not +inf"
    );

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "dB".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
