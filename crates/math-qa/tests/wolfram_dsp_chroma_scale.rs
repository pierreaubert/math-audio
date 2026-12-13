//! Wolfram cross-check: `hz_to_octs_inplace`, low-SR chroma filter wrapping,
//! and scale-invariant chroma features across `[1e-30, 1.0, 1e20]`.
//!
//! Oracle: `wolfram/dsp_chroma_scale.wls`.

use math_audio_dsp::audio_features::chroma::{ChromaFeatureExtractor, compute_chroma_features};
use math_audio_dsp::audio_features::utils::hz_to_octs_inplace;
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};
use ndarray::Array1;

const CASE: &str = "dsp_chroma_scale";
const CASE_ID: &str = "math-qa.dsp-chroma-scale.v1";
const TOL: f64 = 2e-3;

#[test]
fn wolfram_dsp_chroma_scale() {
    let Some(ref_json) = reference(CASE, "dsp_chroma_scale.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let mut max_err = 0.0_f64;

    // 1. hz_to_octs_inplace with tuning = 0.0 and tuning = 0.5
    let want_t0: Vec<f64> = serde_json::from_value(ref_json["octs_t0"].clone()).unwrap();
    let mut freqs_t0 = Array1::from_vec(vec![27.5, 220.0, 261.6255653005986, 440.0, 880.0]);
    hz_to_octs_inplace(&mut freqs_t0, 0.0, 12);
    for (i, (&g, &w)) in freqs_t0.iter().zip(want_t0.iter()).enumerate() {
        assert_close_abs(g, w, 1e-12, &format!("octs_t0[{i}]"));
        max_err = max_err.max((g - w).abs());
    }

    let want_thalf: Vec<f64> = serde_json::from_value(ref_json["octs_t_half"].clone()).unwrap();
    let mut freqs_thalf = Array1::from_vec(vec![440.0, 440.0 * 2.0_f64.powf(0.5 / 12.0)]);
    hz_to_octs_inplace(&mut freqs_thalf, 0.5, 12);
    for (i, (&g, &w)) in freqs_thalf.iter().zip(want_thalf.iter()).enumerate() {
        assert_close_abs(g, w, 1e-12, &format!("octs_t_half[{i}]"));
        max_err = max_err.max((g - w).abs());
    }

    // 2. Low-SR DC chroma (sr = 200 Hz) exercises Euclidean modulo in chroma_filter.
    // Pre-fix `%` error was ~0.235; with rem_euclid, error vs exact f64 DFT is < 1e-3
    // (residual due to f32 FFT sidelobe roundoff under 10^-13 octave weighting at DC).
    let want_dc200: Vec<f64> =
        serde_json::from_value(ref_json["dc_sr200_features"].clone()).unwrap();
    let dc_signal = vec![1.0_f32; 8200];
    let got_dc200 = compute_chroma_features(&dc_signal, 200).expect("dc sr=200");
    let got_dc200_ext = ChromaFeatureExtractor::new()
        .compute(&dc_signal, 200)
        .expect("dc sr=200 extractor");
    for (i, (&g, &w)) in got_dc200.iter().zip(want_dc200.iter()).enumerate() {
        let gf = f64::from(g);
        assert_close_abs(gf, w, TOL, &format!("dc_sr200[{i}]"));
        max_err = max_err.max((gf - w).abs());
        assert_close_abs(
            f64::from(got_dc200_ext[i]),
            w,
            TOL,
            &format!("dc_sr200_ext[{i}]"),
        );
    }

    // 3. Scale invariance across unity (1.0), denormal (1e-30), and huge (1e20) on A4 440 Hz tone
    let sr = 22_050_u32;
    let n = 16_384_usize;
    let base_a4: Vec<f32> = (0..n)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin())
        .collect();
    let ref_feats = compute_chroma_features(&base_a4, sr).expect("base A4");

    for scale in [1e-30_f32, 1e20_f32] {
        let scaled: Vec<f32> = base_a4.iter().map(|&x| x * scale).collect();
        let got_standalone = compute_chroma_features(&scaled, sr).expect("scaled standalone");
        let got_ext = ChromaFeatureExtractor::new()
            .compute(&scaled, sr)
            .expect("scaled extractor");
        for (i, ((&r, &gs), &ge)) in ref_feats
            .iter()
            .zip(got_standalone.iter())
            .zip(got_ext.iter())
            .enumerate()
        {
            assert!(
                gs.is_finite() && ge.is_finite(),
                "non-finite chroma at scale {scale:e}, idx {i}: {gs}, {ge}"
            );
            assert_close_abs(
                f64::from(gs),
                f64::from(r),
                1e-4,
                &format!("standalone scale {scale:e}[{i}]"),
            );
            assert_close_abs(
                f64::from(ge),
                f64::from(r),
                1e-4,
                &format!("extractor scale {scale:e}[{i}]"),
            );
            max_err = max_err.max((f64::from(gs) - f64::from(r)).abs());
            max_err = max_err.max((f64::from(ge) - f64::from(r)).abs());
        }
    }

    // 4. sample_rate == 0 must return Err rather than NaN
    assert!(compute_chroma_features(&base_a4, 0).is_err());
    assert!(ChromaFeatureExtractor::new().compute(&base_a4, 0).is_err());

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "feature".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
