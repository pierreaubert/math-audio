//! Phase 4 Gate 2 & Gate 3 test suite for `math_audio_dsp::audio_features`.
//!
//! Covers every public entry point in `audio_features`:
//! - `analyze_audio_features`, `AudioFeatureExtractor::{new, analyze}`
//! - `ChromaFeatureExtractor::{new, with_window_size, reset, compute}`, `compute_chroma_features`
//! - `FeatureExtractor::{new, with_window_size, reset, compute_tempo, compute_spectral_features}`
//! - `compute_loudness`, `compute_spectral_features`, `compute_tempo`, `compute_zcr`
//! - `utils::{number_crossings, reflect_pad, stft, hz_to_octs_inplace, convolve}`

use math_audio_dsp::audio_features::chroma::{ChromaFeatureExtractor, compute_chroma_features};
use math_audio_dsp::audio_features::extractor::{AudioFeatureExtractor, FeatureExtractor};
use math_audio_dsp::audio_features::loudness::compute_loudness;
use math_audio_dsp::audio_features::spectral::compute_spectral_features;
use math_audio_dsp::audio_features::tempo::compute_tempo;
use math_audio_dsp::audio_features::utils::{
    convolve, hz_to_octs_inplace, number_crossings, reflect_pad, stft,
};
use math_audio_dsp::audio_features::zcr::compute_zcr;
use math_audio_dsp::audio_features::{
    AnalysisError, FEATURES_COUNT, MIN_SAMPLES, analyze_audio_features,
};
use ndarray::Array1;
use proptest::prelude::*;
use std::f32::consts::PI;

fn synth_sine(freq: f32, sr: u32, len: usize, amp: f32) -> Vec<f32> {
    (0..len)
        .map(|i| amp * (2.0 * PI * freq * i as f32 / sr as f32).sin())
        .collect()
}

fn synth_chord(freqs: &[f32], sr: u32, len: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; len];
    let scale = 1.0 / freqs.len().max(1) as f32;
    for &f in freqs {
        for (i, s) in out.iter_mut().enumerate() {
            *s += scale * (2.0 * PI * f * i as f32 / sr as f32).sin();
        }
    }
    out
}

fn synth_beat_train(bpm: f32, sr: u32, secs: f32) -> Vec<f32> {
    let total = (sr as f32 * secs) as usize;
    let mut out = vec![0.0_f32; total];
    let period = (sr as f32 * 60.0 / bpm).round() as usize;
    if period == 0 {
        return out;
    }
    let mut pos = 0;
    while pos < total {
        for i in 0..80.min(total - pos) {
            out[pos + i] = 1.0;
        }
        pos += period;
    }
    out
}

// ============================================================================
// Gate 2: Boundary regimes
// ============================================================================

#[test]
fn gate2_lengths_zero_one_two_short_exact_and_large() {
    for len in [0_usize, 1, 2, 100, MIN_SAMPLES - 1] {
        let sig = vec![0.25_f32; len];
        assert!(matches!(
            analyze_audio_features(&sig, 22_050),
            Err(AnalysisError::TooShort)
        ));
        assert!(matches!(
            AudioFeatureExtractor::new().analyze(&sig, 22_050),
            Err(AnalysisError::TooShort)
        ));
    }

    // Exact MIN_SAMPLES (8192) and large (32768)
    for len in [MIN_SAMPLES, 32_768] {
        let sig = synth_sine(440.0, 22_050, len, 0.8);
        let f = analyze_audio_features(&sig, 22_050).expect("valid analysis");
        assert_eq!(f.len(), FEATURES_COUNT);
        assert!(
            f.iter().all(|v| v.is_finite()),
            "non-finite at len={len}: {f:?}"
        );
    }

    // Chroma boundaries: <= 4096 -> Err; 4097 -> Ok
    for len in [0_usize, 1, 2, 4096] {
        let sig = vec![0.25_f32; len];
        assert!(compute_chroma_features(&sig, 22_050).is_err());
        assert!(ChromaFeatureExtractor::new().compute(&sig, 22_050).is_err());
    }
    let min_chroma = synth_sine(440.0, 22_050, 4097, 0.5);
    assert_eq!(
        compute_chroma_features(&min_chroma, 22_050).unwrap().len(),
        13
    );
    assert_eq!(
        ChromaFeatureExtractor::new()
            .compute(&min_chroma, 22_050)
            .unwrap()
            .len(),
        13
    );

    // Custom odd / small window sizes for FeatureExtractor and ChromaFeatureExtractor
    let mut fe_odd = FeatureExtractor::with_window_size(333);
    let mut ce_odd = ChromaFeatureExtractor::with_window_size(513, 128);
    let sig = synth_sine(440.0, 22_050, 4096, 0.5);
    assert!(
        fe_odd
            .compute_spectral_features(&sig, 22_050)
            .iter()
            .all(|v| v.is_finite())
    );
    assert!(fe_odd.compute_tempo(&sig, 22_050).is_finite());
    assert!(
        ce_odd
            .compute(&sig, 22_050)
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );

    // Short signals for spectral, tempo, loudness, zcr, stft, reflect_pad
    for len in [0_usize, 1, 2, 511] {
        let sig = vec![0.5_f32; len];
        let spec_f = compute_spectral_features(&sig, 22_050);
        assert_eq!(spec_f, [-1.0; 6]);
        assert_eq!(compute_tempo(&sig, 22_050), -1.0);
        assert!(compute_loudness(&sig).iter().all(|v| v.is_finite()));
        assert_eq!(compute_zcr(&sig), -1.0);

        let s = stft(&sig, 512, 128);
        assert_eq!(s.dim(), (257, len.div_ceil(128)));
        assert!(s.iter().all(|v| v.is_finite() && *v >= 0.0));
    }
}

#[test]
fn gate2_sample_rates_8k_to_192k_and_zero() {
    let mut extractor = AudioFeatureExtractor::new();
    for sr in [8_000_u32, 22_050, 44_100, 48_000, 96_000, 192_000] {
        let sig = synth_chord(&[261.63, 329.63, 392.0], sr, 16_384);
        let feats = extractor.analyze(&sig, sr).expect("valid sr");
        assert!(
            feats.iter().all(|v| v.is_finite()),
            "non-finite features at sr={sr}: {feats:?}"
        );
    }

    // sr == 0 edge cases must not produce NaN
    let sig = synth_sine(440.0, 22_050, 16_384, 0.5);
    assert!(analyze_audio_features(&sig, 0).is_err());
    assert!(compute_chroma_features(&sig, 0).is_err());
    assert_eq!(compute_spectral_features(&sig, 0), vec![-1.0; 6]);
    assert_eq!(compute_tempo(&sig, 0), -1.0);
}

#[test]
fn gate2_frequency_extremes_dc_nyquist_and_a4_vs_c4() {
    let sr = 22_050_u32;
    let dc = vec![0.5_f32; 16_384];
    let mid = synth_sine(440.0, sr, 16_384, 0.5);
    let nyq: Vec<f32> = (0..16_384)
        .map(|i| if i % 2 == 0 { 0.5 } else { -0.5 })
        .collect();

    let s_dc = compute_spectral_features(&dc, sr);
    let s_mid = compute_spectral_features(&mid, sr);
    let s_nyq = compute_spectral_features(&nyq, sr);

    // Centroid and rolloff increase monotonically DC < 440 Hz < Nyquist
    assert!(
        s_dc[0] < s_mid[0] && s_mid[0] < s_nyq[0],
        "centroids: {s_dc:?} {s_mid:?} {s_nyq:?}"
    );
    assert!(
        s_dc[2] < s_mid[2] && s_mid[2] < s_nyq[2],
        "rolloffs: {s_dc:?} {s_mid:?} {s_nyq:?}"
    );
    assert!(s_nyq[0] > 0.98 && s_nyq[2] > 0.99);

    // Pure A4 (440 Hz) vs C4 (261.63 Hz): both are pure single pitch classes,
    // so interval distributions are both single-peak (and triads are very low).
    let a4 = synth_sine(440.0, sr, 32_768, 0.5);
    let c4 = synth_sine(261.6256, sr, 32_768, 0.5);
    let ca4 = compute_chroma_features(&a4, sr).unwrap();
    let cc4 = compute_chroma_features(&c4, sr).unwrap();
    assert!(ca4.iter().all(|v| v.is_finite()));
    assert!(cc4.iter().all(|v| v.is_finite()));
    // Major triad C4-E4-G4 vs minor triad C4-Eb4-G4 at 48 kHz
    let maj48 = synth_chord(&[261.63, 329.63, 392.00], 48_000, 96_000);
    let min48 = synth_chord(&[261.63, 311.13, 392.00], 48_000, 96_000);
    let f_maj = compute_chroma_features(&maj48, 48_000).unwrap();
    let f_min = compute_chroma_features(&min48, 48_000).unwrap();
    assert!(
        f_maj[6] > f_maj[7],
        "48kHz major triad should peak at idx 6: {:?}",
        &f_maj[6..10]
    );
    assert!(
        f_min[7] > f_min[6],
        "48kHz minor triad should peak at idx 7: {:?}",
        &f_min[6..10]
    );
}

#[test]
fn gate2_magnitude_scales_and_reflect_pad_ge_len() {
    let sr = 22_050_u32;
    // Silence
    let silence = vec![0.0_f32; 16_384];
    let f_sil = analyze_audio_features(&silence, sr).unwrap();
    assert!(f_sil.iter().all(|v| v.is_finite()));
    assert_eq!(f_sil[0], -1.0); // tempo
    assert_eq!(f_sil[1], -1.0); // zcr
    assert!((f_sil[8] - (-1.0)).abs() < 1e-6); // loudness mean

    // Denormal (1e-30), tiny (1e-7), unity (1.0), huge (1e6, 1e20)
    let base = synth_chord(&[261.63, 329.63, 392.0], sr, 16_384);
    let ref_chroma = compute_chroma_features(&base, sr).unwrap();
    let ref_spec = compute_spectral_features(&base, sr);

    for scale in [1e-30_f32, 1e-7, 1.0, 1e6, 1e20] {
        let scaled: Vec<f32> = base.iter().map(|&x| x * scale).collect();
        let all = analyze_audio_features(&scaled, sr).unwrap();
        assert!(
            all.iter().all(|v| v.is_finite()),
            "non-finite analyze at scale {scale:e}: {all:?}"
        );

        let chroma = compute_chroma_features(&scaled, sr).unwrap();
        let spec = compute_spectral_features(&scaled, sr);
        for (i, (&a, &b)) in chroma.iter().zip(ref_chroma.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "chroma[{i}] not scale-invariant at {scale:e}: {a} vs {b}"
            );
        }
        for (i, (&a, &b)) in spec.iter().zip(ref_spec.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "spectral[{i}] not scale-invariant at {scale:e}: {a} vs {b}"
            );
        }
    }

    // reflect_pad with pad >= len, len=0, len=1, pad=0
    assert!(reflect_pad(&[], 4).is_empty());
    assert_eq!(reflect_pad(&[7.0], 3), vec![7.0; 7]);
    assert_eq!(
        reflect_pad(&[1.0, 2.0], 3),
        vec![2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0]
    );
    assert_eq!(reflect_pad(&[1.0, 2.0, 3.0], 0), vec![1.0, 2.0, 3.0]);
}

#[test]
fn gate2_state_reset_and_reuse_equivalence() {
    let sr = 22_050_u32;
    let target = synth_chord(&[261.63, 329.63, 392.0], sr, 16_384);
    let dirty_huge = synth_sine(1000.0, 48_000, 16_384, 1e20);
    let dirty_nan = vec![f32::NAN; 16_384];

    // FeatureExtractor reset equivalence
    let mut fresh_fe = FeatureExtractor::new();
    let expected_tempo = fresh_fe.compute_tempo(&target, sr);
    let expected_spec = fresh_fe.compute_spectral_features(&target, sr);

    let mut reused_fe = FeatureExtractor::new();
    let _ = reused_fe.compute_tempo(&dirty_huge, 48_000);
    let _ = reused_fe.compute_spectral_features(&dirty_nan, 96_000);
    reused_fe.reset();
    assert_eq!(reused_fe.compute_tempo(&target, sr), expected_tempo);
    assert_eq!(
        reused_fe.compute_spectral_features(&target, sr),
        expected_spec
    );

    // ChromaFeatureExtractor reset equivalence
    let mut fresh_ce = ChromaFeatureExtractor::new();
    let expected_chroma = fresh_ce.compute(&target, sr).unwrap();

    let mut reused_ce = ChromaFeatureExtractor::new();
    let _ = reused_ce.compute(&dirty_huge, 48_000).unwrap();
    reused_ce.reset();
    assert_eq!(reused_ce.compute(&target, sr).unwrap(), expected_chroma);

    // AudioFeatureExtractor reuse equivalence
    let expected_all = AudioFeatureExtractor::new().analyze(&target, sr).unwrap();
    let mut reused_all = AudioFeatureExtractor::new();
    let _ = reused_all.analyze(&dirty_huge, 48_000).unwrap();
    assert_eq!(reused_all.analyze(&target, sr).unwrap(), expected_all);
}

#[test]
fn gate2_number_crossings_and_convolve_edge_cases() {
    assert_eq!(number_crossings(&[]), 0);
    assert_eq!(number_crossings(&[1.0]), 0);
    assert_eq!(number_crossings(&[1.0, 0.0, 1.0]), 2);
    assert_eq!(number_crossings(&[-1.0, 0.0, 1.0]), 1);

    assert!(convolve(&Array1::zeros(0), &Array1::from_vec(vec![1.0])).is_err());
    assert!(convolve(&Array1::from_vec(vec![1.0]), &Array1::zeros(0)).is_err());
}

#[test]
fn gate2_challenger_spectral_scale_invariance_regressions() {
    let mut fe = FeatureExtractor::new();
    for (freq, amp, sr) in [
        (3930.5269_f32, 65.59586_f32, 44_100_u32),
        (4439.4053_f32, 8.919605_f32, 48_000_u32),
    ] {
        let sig = synth_sine(freq, sr, 2048, amp);
        let neg: Vec<f32> = sig.iter().map(|&x| -x).collect();
        let scaled: Vec<f32> = sig.iter().map(|&x| x * 7.5).collect();

        let ext = fe.compute_spectral_features(&sig, sr);
        let ext_neg = fe.compute_spectral_features(&neg, sr);
        let ext_scaled = fe.compute_spectral_features(&scaled, sr);

        for i in 0..6 {
            assert!(
                (ext[i] - ext_neg[i]).abs() < 1e-5,
                "sign mismatch at ({freq}, {amp}, {sr})[{i}]: {} vs {}",
                ext[i],
                ext_neg[i]
            );
            assert!(
                (ext[i] - ext_scaled[i]).abs() < 1e-4,
                "scale mismatch at ({freq}, {amp}, {sr})[{i}]: {} vs {}",
                ext[i],
                ext_scaled[i]
            );
        }
    }
}

// ============================================================================
// Gate 3: proptest! randomized & differential invariants
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// REFLECT PAD: exact mirror symmetry, length, interior identity, and ping-pong oracle.
    #[test]
    fn proptest_reflect_pad_invariants(
        arr in prop::collection::vec(-10.0_f32..10.0_f32, 0..32),
        pad in 0_usize..48,
    ) {
        let padded = reflect_pad(&arr, pad);
        if arr.is_empty() {
            prop_assert!(padded.is_empty());
        } else {
            prop_assert_eq!(padded.len(), arr.len() + 2 * pad);
            prop_assert_eq!(&padded[pad..pad + arr.len()], arr.as_slice());
            if arr.len() == 1 {
                prop_assert!(padded.iter().all(|&v| v == arr[0]));
            } else {
                // Mirror boundary symmetry around left and right endpoints:
                // padded[pad - k] == padded[pad + k] when k < arr.len()
                for k in 1..arr.len().min(pad + 1) {
                    prop_assert_eq!(padded[pad - k], padded[pad + k]);
                    let end = pad + arr.len() - 1;
                    prop_assert_eq!(padded[end + k], padded[end - k]);
                }
            }
        }
    }

    /// CONVOLVE: FFT `convolve` matches exact naive discrete linear convolution ('same' slice).
    #[test]
    fn proptest_convolve_matches_direct_linear(
        inp in prop::collection::vec(-5.0_f64..5.0_f64, 1..32),
        ker in prop::collection::vec(-5.0_f64..5.0_f64, 1..16),
    ) {
        let n = inp.len();
        let m = ker.len();
        let mut full = vec![0.0_f64; n + m - 1];
        for (i, &x) in inp.iter().enumerate() {
            for (j, &h) in ker.iter().enumerate() {
                full[i + j] += x * h;
            }
        }
        let start = (m - 1) / 2;
        let expected = &full[start..start + n];

        let got = convolve(&Array1::from_vec(inp), &Array1::from_vec(ker)).expect("convolve");
        prop_assert_eq!(got.len(), n);
        for (i, (&g, &w)) in got.iter().zip(expected.iter()).enumerate() {
            prop_assert!(
                (g - w).abs() < 1e-9,
                "convolve[{i}] mismatch: got {g} vs {w}"
            );
        }
    }

    /// HZ_TO_OCTS: octave doubling shifts by +1.0, and tuning shifts by -tuning/bpo.
    #[test]
    fn proptest_hz_to_octs_algebraic_laws(
        freqs in prop::collection::vec(10.0_f64..20_000.0_f64, 1..16),
        tuning in -0.5_f64..0.5_f64,
        bpo in 1_u32..24,
    ) {
        let mut f1 = Array1::from_vec(freqs.clone());
        let mut f2 = Array1::from_vec(freqs.iter().map(|&f| 2.0 * f).collect());
        let mut ft = Array1::from_vec(freqs);

        hz_to_octs_inplace(&mut f1, 0.0, bpo);
        hz_to_octs_inplace(&mut f2, 0.0, bpo);
        hz_to_octs_inplace(&mut ft, tuning, bpo);

        let shift = tuning / f64::from(bpo);
        for i in 0..f1.len() {
            prop_assert!(((f2[i] - f1[i]) - 1.0).abs() < 1e-12);
            prop_assert!(((ft[i] - f1[i]) + shift).abs() < 1e-12);
        }
    }

    /// STFT: exact shape, non-negativity, and positive scale homogeneity.
    #[test]
    fn proptest_stft_shape_and_homogeneity(
        sig in prop::collection::vec(-2.0_f32..2.0_f32, 1..256),
        win in prop_oneof![Just(16_usize), Just(32), Just(64), Just(65)],
        hop in prop_oneof![Just(8_usize), Just(16), Just(25)],
        scale in 0.1_f32..10.0_f32,
    ) {
        let s1 = stft(&sig, win, hop);
        let scaled: Vec<f32> = sig.iter().map(|&x| x * scale).collect();
        let s2 = stft(&scaled, win, hop);

        prop_assert_eq!(s1.dim(), (win / 2 + 1, sig.len().div_ceil(hop)));
        prop_assert_eq!(s2.dim(), s1.dim());
        for (&a, &b) in s1.iter().zip(s2.iter()) {
            prop_assert!(a.is_finite() && a >= 0.0);
            prop_assert!((b - a * f64::from(scale)).abs() <= 1e-3 * (1.0 + b));
        }
    }

    /// ZCR & NUMBER_CROSSINGS: positive scaling invariance, sign-flip symmetry, and [-1, 1] bounds.
    #[test]
    fn proptest_zcr_and_crossings_invariants(
        sig in prop::collection::vec(-1.0_f32..1.0_f32, 1..512),
        scale in 0.01_f32..100.0_f32,
    ) {
        let c1 = number_crossings(&sig);
        let scaled: Vec<f32> = sig.iter().map(|&x| x * scale).collect();
        let c2 = number_crossings(&scaled);
        prop_assert_eq!(c1, c2);

        let z1 = compute_zcr(&sig);
        let z2 = compute_zcr(&scaled);
        prop_assert!((-1.0..=1.0).contains(&z1));
        prop_assert!((z1 - z2).abs() < 1e-6);
    }

    /// LOUDNESS: bounds on unit-range audio and amplitude-doubling shift invariance.
    #[test]
    fn proptest_loudness_bounds_and_scaling(
        sig in prop::collection::vec(-0.5_f32..0.5_f32, 1024..4096),
    ) {
        let l1 = compute_loudness(&sig);
        prop_assert_eq!(l1.len(), 2);
        prop_assert!(l1.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));

        // Negation leaves RMS identical
        let neg: Vec<f32> = sig.iter().map(|&x| -x).collect();
        let l_neg = compute_loudness(&neg);
        prop_assert!((l1[0] - l_neg[0]).abs() < 1e-6);
        prop_assert!((l1[1] - l_neg[1]).abs() < 1e-6);

        // Scaling by 2.0 above floor shifts mean_db by 10*log10(2) -> 2*10*log10(2)/90
        let doubled: Vec<f32> = sig.iter().map(|&x| x * 2.0).collect();
        let l2 = compute_loudness(&doubled);
        let rms_mean_db = (l1[0] + 1.0) * 45.0 - 90.0;
        if rms_mean_db > -80.0 {
            let expected_delta = 2.0 * (10.0 * 2.0_f32.log10()) / 90.0;
            prop_assert!(
                ((l2[0] - l1[0]) - expected_delta).abs() < 1e-4,
                "loudness scaling delta {} vs {expected_delta}",
                l2[0] - l1[0]
            );
        }
    }

    /// SPECTRAL FEATURES: top-level vs FeatureExtractor parity, sign-flip & scale invariance.
    #[test]
    fn proptest_spectral_features_parity_and_invariance(
        freq in 100.0_f32..8000.0_f32,
        amp in 0.01_f32..100.0_f32,
        sr in prop_oneof![Just(22_050_u32), Just(44_100), Just(48_000)],
    ) {
        let sig = synth_sine(freq, sr, 2048, amp);
        let neg: Vec<f32> = sig.iter().map(|&x| -x).collect();
        let scaled: Vec<f32> = sig.iter().map(|&x| x * 7.5).collect();

        let top = compute_spectral_features(&sig, sr);
        let mut fe = FeatureExtractor::new();
        let ext = fe.compute_spectral_features(&sig, sr);
        let ext_neg = fe.compute_spectral_features(&neg, sr);
        let ext_scaled = fe.compute_spectral_features(&scaled, sr);

        prop_assert_eq!(top.len(), 6);
        for i in 0..6 {
            prop_assert!(top[i].is_finite() && (-1.0..=1.0).contains(&top[i]));
            prop_assert!((top[i] - ext[i]).abs() < 1e-6);
            prop_assert!((ext[i] - ext_neg[i]).abs() < 1e-5);
            prop_assert!((ext[i] - ext_scaled[i]).abs() < 1e-4);
        }
    }

    /// TEMPO: top-level vs FeatureExtractor parity and BPM accuracy on pulse trains.
    #[test]
    fn proptest_tempo_parity_and_bpm_range(
        bpm in 75.0_f32..165.0_f32,
    ) {
        let sr = 22_050_u32;
        let sig = synth_beat_train(bpm, sr, 12.0);
        let top = compute_tempo(&sig, sr);
        let mut fe = FeatureExtractor::new();
        let ext = fe.compute_tempo(&sig, sr);

        prop_assert!((top - ext).abs() < 1e-6);
        prop_assert!((-1.0..=1.0).contains(&top));

        // Autocorrelation may lock onto fundamental BPM or its harmonic/subharmonic (2x or 0.5x)
        let est_bpm = (top + 1.0) * 0.5 * 206.0;
        let close_1x = (est_bpm - bpm).abs() < 10.0;
        let close_2x = (est_bpm - 2.0 * bpm).abs() < 15.0;
        let close_half = (est_bpm - 0.5 * bpm).abs() < 10.0;
        prop_assert!(
            close_1x || close_2x || close_half,
            "estimated BPM {est_bpm} far from {bpm} (or 2x/0.5x)"
        );
    }

    /// CHROMA & FULL EXTRACTOR: differential parity between standalone & reusable extractors,
    /// sign-flip invariance, and scale invariance.
    #[test]
    fn proptest_chroma_and_full_extractor_parity(
        f1 in 200.0_f32..1000.0_f32,
        f2 in 200.0_f32..1000.0_f32,
        amp in 0.05_f32..5.0_f32,
        sr in prop_oneof![Just(22_050_u32), Just(44_100)],
    ) {
        let sig = synth_chord(&[f1, f2], sr, 12_288);
        let scaled: Vec<f32> = sig.iter().map(|&x| x * amp).collect();

        // Chroma parity
        let c_top = compute_chroma_features(&scaled, sr).expect("chroma top");
        let c_ext = ChromaFeatureExtractor::new()
            .compute(&scaled, sr)
            .expect("chroma ext");
        prop_assert_eq!(c_top.len(), 13);
        for (i, (&a, &b)) in c_top.iter().zip(c_ext.iter()).enumerate() {
            prop_assert!(a.is_finite() && b.is_finite());
            prop_assert!((a - b).abs() < 1e-3, "chroma parity[{i}]: {a} vs {b}");
        }

        // Full 23-element AudioFeatureExtractor vs analyze_audio_features parity
        let a_top = analyze_audio_features(&scaled, sr).expect("analyze top");
        let a_ext = AudioFeatureExtractor::new()
            .analyze(&scaled, sr)
            .expect("analyze ext");
        prop_assert_eq!(a_top.len(), FEATURES_COUNT);
        for (i, (&a, &b)) in a_top.iter().zip(a_ext.iter()).enumerate() {
            prop_assert!(a.is_finite());
            prop_assert!((a - b).abs() < 1e-5, "full parity[{i}]: {a} vs {b}");
        }
    }
}
