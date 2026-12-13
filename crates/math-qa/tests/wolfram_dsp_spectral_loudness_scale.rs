//! Wolfram cross-check: `FeatureExtractor::compute_spectral_features` and
//! `compute_loudness` across unity, denormal (`1e-30`), huge (`1e20`), and `sr=0`.
//!
//! Oracle: `wolfram/dsp_spectral_loudness_scale.wls`.

use math_audio_dsp::audio_features::extractor::FeatureExtractor;
use math_audio_dsp::audio_features::loudness::compute_loudness;
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "dsp_spectral_loudness_scale";
const CASE_ID: &str = "math-qa.dsp-spectral-loudness-scale.v1";
const TOL: f64 = 1e-4;

#[test]
fn wolfram_dsp_spectral_loudness_scale() {
    let Some(ref_json) = reference(CASE, "dsp_spectral_loudness_scale.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let want_centroid: f64 = serde_json::from_value(ref_json["centroid_norm"].clone()).unwrap();
    let want_rolloff: f64 = serde_json::from_value(ref_json["rolloff_norm"].clone()).unwrap();
    let want_flatness: f64 = serde_json::from_value(ref_json["flatness_norm"].clone()).unwrap();
    let want_c1_mean: f64 =
        serde_json::from_value(ref_json["loudness_const1_mean"].clone()).unwrap();
    let want_c1_std: f64 = serde_json::from_value(ref_json["loudness_const1_std"].clone()).unwrap();
    let want_2_mean: f64 =
        serde_json::from_value(ref_json["loudness_two_chunk_mean"].clone()).unwrap();
    let want_2_std: f64 =
        serde_json::from_value(ref_json["loudness_two_chunk_std"].clone()).unwrap();

    let mut max_err = 0.0_f64;

    // Bin-centered cosine (k=64, N=512, sr=22050) across unity, denormal 1e-30, huge 1e20
    let sr = 22_050_u32;
    let n = 512_usize;
    let base_cos: Vec<f32> = (0..n)
        .map(|i| (2.0 * std::f32::consts::PI * 64.0 * i as f32 / n as f32).cos())
        .collect();

    let mut extractor = FeatureExtractor::new();
    for scale in [1.0_f32, 1e-30_f32, 1e20_f32] {
        let scaled: Vec<f32> = base_cos.iter().map(|&x| x * scale).collect();
        let got = extractor.compute_spectral_features(&scaled, sr);
        assert!(
            got.iter().all(|v| v.is_finite()),
            "non-finite spectral at scale {scale:e}: {got:?}"
        );
        assert_close_abs(
            f64::from(got[0]),
            want_centroid,
            TOL,
            &format!("centroid@{scale:e}"),
        );
        assert_close_abs(
            f64::from(got[2]),
            want_rolloff,
            TOL,
            &format!("rolloff@{scale:e}"),
        );
        assert_close_abs(
            f64::from(got[4]),
            want_flatness,
            TOL,
            &format!("flatness@{scale:e}"),
        );
        max_err = max_err
            .max((f64::from(got[0]) - want_centroid).abs())
            .max((f64::from(got[2]) - want_rolloff).abs())
            .max((f64::from(got[4]) - want_flatness).abs());
    }

    // sample_rate == 0 must return finite [-1; 6], never NaN
    let sr0 = extractor.compute_spectral_features(&base_cos, 0);
    assert!(
        sr0.iter().all(|v| v.is_finite()),
        "sr=0 produced non-finite: {sr0:?}"
    );

    // Loudness: constant 1.0 and constant 1e20 (both clamped/finite)
    for val in [1.0_f32, 1e20_f32] {
        let buf = vec![val; 2048];
        let l = compute_loudness(&buf);
        assert!(
            l.iter().all(|v| v.is_finite()),
            "non-finite loudness for {val:e}: {l:?}"
        );
        assert_close_abs(
            f64::from(l[1]),
            want_c1_std,
            TOL,
            &format!("loudness std const {val:e}"),
        );
        if val == 1.0 {
            assert_close_abs(
                f64::from(l[0]),
                want_c1_mean,
                TOL,
                "loudness mean const 1.0",
            );
            max_err = max_err
                .max((f64::from(l[0]) - want_c1_mean).abs())
                .max((f64::from(l[1]) - want_c1_std).abs());
        }
    }

    // Two-chunk varying loudness
    let mut two = vec![0.25_f32; 1024];
    two.extend(std::iter::repeat_n(0.75_f32, 1024));
    let l2 = compute_loudness(&two);
    assert_close_abs(f64::from(l2[0]), want_2_mean, TOL, "two-chunk mean");
    assert_close_abs(f64::from(l2[1]), want_2_std, TOL, "two-chunk std");
    max_err = max_err
        .max((f64::from(l2[0]) - want_2_mean).abs())
        .max((f64::from(l2[1]) - want_2_std).abs());

    // Huge varying loudness (1e20 and 2e20) must remain finite
    let mut huge_two = vec![1e20_f32; 1024];
    huge_two.extend(std::iter::repeat_n(2e20_f32, 1024));
    let lh = compute_loudness(&huge_two);
    assert!(
        lh.iter().all(|v| v.is_finite()),
        "non-finite huge varying loudness: {lh:?}"
    );

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "normalized".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
