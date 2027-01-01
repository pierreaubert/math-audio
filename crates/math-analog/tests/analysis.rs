//! Phase 4 Gate 2 & Gate 3 test suite for `math_audio_analog::analysis`.
//!
//! Covers all public entry points in `analysis`:
//! - `measure_harmonics`, `measure_harmonics_windowed`, `HarmonicReport::{component, distortion}`
//! - `measure_two_tone_imd`, `measure_two_tone_imd_windowed`, `IntermodulationReport::component`
//! - `measure_transient`
//! - `level_match_candidate`
//! - `compare_alias_reference`
//! - `generate_log_chirp`, `deconvolve_log_chirp`

use math_audio_analog::analysis::{
    FftNormalization, LogChirpSpec, SpectralError, WindowKind, compare_alias_reference,
    deconvolve_log_chirp, downsample_reference, generate_log_chirp, level_match_candidate,
    measure_harmonics, measure_harmonics_windowed, measure_transient, measure_two_tone_imd,
    measure_two_tone_imd_windowed,
};
use proptest::prelude::*;
use std::f64::consts::TAU;

fn reference_window_value(window: WindowKind, index: usize, length: usize) -> f64 {
    if matches!(window, WindowKind::Rectangular) || length <= 1 {
        return 1.0;
    }
    let phase = TAU * index as f64 / length as f64;
    match window {
        WindowKind::Rectangular => 1.0,
        WindowKind::Hann => 0.5 - 0.5 * phase.cos(),
        WindowKind::Blackman => 0.42 - 0.5 * phase.cos() + 0.08 * (2.0 * phase).cos(),
        WindowKind::FlatTop => {
            0.215_578_95 - 0.416_631_58 * phase.cos() + 0.277_263_16 * (2.0 * phase).cos()
                - 0.083_578_947 * (3.0 * phase).cos()
                + 0.006_947_368 * (4.0 * phase).cos()
        }
    }
}

fn reference_dft_amplitude(samples: &[f32], window: WindowKind, bin: usize) -> f64 {
    let n = samples.len();
    let mut w_sum = 0.0_f64;
    let mut re = 0.0_f64;
    let mut im = 0.0_f64;
    for (idx, &s) in samples.iter().enumerate() {
        let w = reference_window_value(window, idx, n);
        w_sum += w;
        let angle = TAU * bin as f64 * idx as f64 / n as f64;
        re += f64::from(s) * w * angle.cos();
        im -= f64::from(s) * w * angle.sin();
    }
    let one_sided = if bin == 0 || (n.is_multiple_of(2) && bin == n / 2) {
        1.0
    } else {
        2.0
    };
    one_sided * re.hypot(im) / w_sum
}

#[test]
fn gate2_error_paths_and_length_boundaries() {
    // N = 0 across all analysis entry points.
    assert_eq!(
        measure_harmonics(&[], 48_000.0, 1_000.0, 3),
        Err(SpectralError::EmptyRecord)
    );
    assert_eq!(
        measure_two_tone_imd(&[], 48_000.0, 1_000.0, 1_500.0, 3),
        Err(SpectralError::EmptyRecord)
    );
    assert_eq!(
        measure_transient(&[], 48_000.0),
        Err(SpectralError::EmptyRecord)
    );
    assert_eq!(
        level_match_candidate(&[], &[1.0], 48_000, 1, 0.9),
        Err(SpectralError::EmptyRecord)
    );
    assert_eq!(
        level_match_candidate(&[1.0], &[], 48_000, 1, 0.9),
        Err(SpectralError::EmptyRecord)
    );
    assert_eq!(
        compare_alias_reference(&[], &[0.0, 0.0], 48_000.0, 2),
        Err(SpectralError::EmptyRecord)
    );
    assert_eq!(
        compare_alias_reference(&[0.0], &[], 48_000.0, 2),
        Err(SpectralError::EmptyRecord)
    );
    assert_eq!(
        deconvolve_log_chirp(&[], &[1.0], 48_000),
        Err(SpectralError::EmptyRecord)
    );
    assert_eq!(
        deconvolve_log_chirp(&[1.0], &[], 48_000),
        Err(SpectralError::EmptyRecord)
    );

    // Sample rate, fundamental, test tone, and order validation.
    fn is_bad_sr<T>(res: Result<T, SpectralError>, expected: f32) -> bool {
        matches!(res, Err(SpectralError::InvalidSampleRate(v)) if v.to_bits() == expected.to_bits())
    }
    fn is_bad_f0<T>(res: Result<T, SpectralError>, expected: f32) -> bool {
        matches!(res, Err(SpectralError::InvalidFundamental(v)) if v.to_bits() == expected.to_bits())
    }
    for bad_sr in [0.0_f32, -48_000.0, f32::NAN, f32::INFINITY] {
        assert!(is_bad_sr(
            measure_harmonics(&[0.0; 8], bad_sr, 1_000.0, 2),
            bad_sr
        ));
        assert!(is_bad_sr(
            measure_two_tone_imd(&[0.0; 8], bad_sr, 1_000.0, 1_500.0, 2),
            bad_sr
        ));
        assert!(is_bad_sr(measure_transient(&[0.0; 8], bad_sr), bad_sr));
        assert!(is_bad_sr(
            compare_alias_reference(&[0.0; 4], &[0.0; 8], bad_sr, 2),
            bad_sr
        ));
    }

    for bad_f0 in [0.0_f32, -100.0, f32::NAN, f32::INFINITY] {
        assert!(is_bad_f0(
            measure_harmonics(&[0.0; 8], 48_000.0, bad_f0, 2),
            bad_f0
        ));
        assert!(is_bad_f0(
            measure_two_tone_imd(&[0.0; 8], 48_000.0, bad_f0, 1_500.0, 2),
            bad_f0
        ));
        assert!(is_bad_f0(
            measure_two_tone_imd(&[0.0; 8], 48_000.0, 1_000.0, bad_f0, 2),
            bad_f0
        ));
    }

    assert_eq!(
        measure_harmonics(&[0.0; 8], 48_000.0, 24_000.0, 2),
        Err(SpectralError::FundamentalAtOrAboveNyquist {
            fundamental_hz: 24_000.0,
            nyquist_hz: 24_000.0,
        })
    );
    assert_eq!(
        measure_two_tone_imd(&[0.0; 8], 48_000.0, 1_000.0, 1_000.0, 2),
        Err(SpectralError::EqualTestTones)
    );
    assert_eq!(
        measure_two_tone_imd(&[0.0; 8], 48_000.0, 1_000.0, 24_000.0, 2),
        Err(SpectralError::TestToneAtOrAboveNyquist {
            tone_hz: 24_000.0,
            nyquist_hz: 24_000.0,
        })
    );
    assert_eq!(
        measure_harmonics(&[0.0; 8], 48_000.0, 1_000.0, 0),
        Err(SpectralError::InvalidMaximumOrder)
    );
    assert_eq!(
        measure_two_tone_imd(&[0.0; 8], 48_000.0, 1_000.0, 1_500.0, 0),
        Err(SpectralError::InvalidMaximumOrder)
    );
    assert!(matches!(
        measure_two_tone_imd(&[0.0; 8], 48_000.0, 1_000.0, 1_500.0, 129),
        Err(SpectralError::MaximumOrderTooLarge { .. })
    ));

    // Non-finite samples.
    assert_eq!(
        measure_two_tone_imd(&[0.0, f32::INFINITY], 48_000.0, 1_000.0, 1_500.0, 2),
        Err(SpectralError::NonFiniteSample(1))
    );
    assert_eq!(
        compare_alias_reference(&[0.0, f32::NAN], &[0.0; 4], 48_000.0, 2),
        Err(SpectralError::NonFiniteSample(1))
    );
    assert_eq!(
        deconvolve_log_chirp(&[0.0, 1.0], &[1.0, f32::NEG_INFINITY], 48_000),
        Err(SpectralError::NonFiniteSample(3))
    );
    assert_eq!(
        level_match_candidate(&[0.0, 1.0], &[1.0, f32::NAN], 48_000, 1, 0.9),
        Err(SpectralError::NonFiniteSample(3))
    );

    // Mismatched report length in HarmonicReport::distortion and non-finite input.
    let rep = measure_harmonics(&[0.0; 16], 48_000.0, 1_000.0, 2).unwrap();
    assert_eq!(
        rep.distortion(&[0.0; 15]),
        Err(SpectralError::ReportLengthMismatch {
            report_length: 16,
            record_length: 15,
        })
    );
    assert_eq!(
        rep.distortion(&[0.0; 15].into_iter().chain([f32::NAN]).collect::<Vec<_>>()),
        Err(SpectralError::NonFiniteSample(15))
    );

    // Small N = 1, 2, 3, non-power-of-two N = 15, large N = 16384, odd/even Nyquist handling.
    for n in [1_usize, 2, 3, 4, 7, 15, 4_096, 16_384] {
        let samples = vec![0.75_f32; n];
        for window in [
            WindowKind::Rectangular,
            WindowKind::Hann,
            WindowKind::Blackman,
            WindowKind::FlatTop,
        ] {
            let r = measure_harmonics_windowed(&samples, 48_000.0, 1_000.0, 2, window).unwrap();
            assert_eq!(
                r.convention.fft_normalization,
                FftNormalization::OneSidedAmplitude
            );
            assert!(
                (r.dc_amplitude - 0.75).abs() < 1e-5,
                "n={n} window={window:?} dc={}",
                r.dc_amplitude
            );
            if n % 2 == 1 {
                assert_eq!(r.nyquist_amplitude, 0.0);
            }
            let d = r.distortion(&samples).unwrap();
            assert!(d.thd.is_finite() || d.fundamental_amplitude == 0.0);

            let imd =
                measure_two_tone_imd_windowed(&samples, 48_000.0, 1_000.0, 1_500.0, 2, window)
                    .unwrap();
            assert!(imd.tone_a_amplitude.is_finite());
            assert!(imd.tone_b_amplitude.is_finite());
        }
        let tr = measure_transient(&samples, 48_000.0).unwrap();
        assert_eq!(tr.record_length, n);
        assert!((tr.dc_amplitude - 0.75).abs() < 1e-6);
        assert!((tr.rms_amplitude - 0.75).abs() < 1e-6);
    }

    // max_order = 1 in IMD produces zero products without error.
    let imd1 = measure_two_tone_imd(&[0.0; 64], 48_000.0, 1_000.0, 1_500.0, 1).unwrap();
    assert!(imd1.components.is_empty());
    assert!(imd1.component(1, 1).is_none());
}

#[test]
fn gate2_zero_fundamental_silence_and_chirp_boundaries() {
    // Zero signal (silence): THD = INF, alias_level_db = -INF, transient all-zero.
    let silence = vec![0.0_f32; 256];
    let rep = measure_harmonics(&silence, 48_000.0, 1_000.0, 5).unwrap();
    let dist = rep.distortion(&silence).unwrap();
    assert_eq!(dist.fundamental_amplitude, 0.0);
    assert_eq!(dist.harmonic_rms, 0.0);
    assert_eq!(dist.residual_rms, 0.0);
    assert_eq!(dist.alias_rms, 0.0);
    assert_eq!(dist.thd, f32::INFINITY);
    assert_eq!(dist.thd_plus_n, f32::INFINITY);
    assert_eq!(dist.alias_level_db, f32::NEG_INFINITY);

    let tr = measure_transient(&silence, 48_000.0).unwrap();
    assert_eq!(tr.peak_amplitude, 0.0);
    assert_eq!(tr.rms_amplitude, 0.0);
    assert_eq!(tr.dc_amplitude, 0.0);

    // Denormal / tiny / huge amplitude scales.
    for scale in [1e-30_f32, 1e-7, 1.0, 1e6] {
        let n = 480_usize;
        let samples: Vec<f32> = (0..n)
            .map(|i| {
                let p = TAU * 1_000.0 * i as f64 / 48_000.0;
                (f64::from(scale) * (p.cos() + 0.1 * (2.0 * p).cos())) as f32
            })
            .collect();
        let r = measure_harmonics(&samples, 48_000.0, 1_000.0, 4).unwrap();
        let d = r.distortion(&samples).unwrap();
        assert!((d.thd - 0.1).abs() < 1e-4, "scale={scale}: thd={}", d.thd);
        assert!(
            (d.thd_plus_n - 0.1).abs() < 1e-4,
            "scale={scale}: thd_plus_n={}",
            d.thd_plus_n
        );
    }

    // Chirp parameter validation & deconvolution boundary regimes.
    assert_eq!(
        generate_log_chirp(LogChirpSpec {
            start_hz: 20.0,
            end_hz: 20_000.0,
            amplitude: 0.5,
            sample_rate: 0,
            duration_seconds: 0.1,
        }),
        Err(SpectralError::InvalidChirpParameter("sample rate"))
    );
    assert_eq!(
        generate_log_chirp(LogChirpSpec {
            start_hz: 20.0,
            end_hz: 20_000.0,
            amplitude: 0.5,
            sample_rate: 48_000,
            duration_seconds: 1e-6,
        }),
        Err(SpectralError::InvalidChirpParameter("duration"))
    );
    assert_eq!(
        generate_log_chirp(LogChirpSpec {
            start_hz: 20.0,
            end_hz: 20_000.0,
            amplitude: f32::NAN,
            sample_rate: 48_000,
            duration_seconds: 0.1,
        }),
        Err(SpectralError::InvalidChirpParameter("amplitude"))
    );
    assert_eq!(
        generate_log_chirp(LogChirpSpec {
            start_hz: 1_000.0,
            end_hz: 1_000.0,
            amplitude: 0.5,
            sample_rate: 48_000,
            duration_seconds: 0.1,
        }),
        Err(SpectralError::InvalidChirpParameter("frequency range"))
    );
    assert_eq!(
        deconvolve_log_chirp(&[1.0], &[1.0], 0),
        Err(SpectralError::InvalidSampleRate(0.0))
    );
    assert!(matches!(
        deconvolve_log_chirp(&[1.0], &[1.0, 2.0], 48_000),
        Err(SpectralError::ChirpDeconvolution(_))
    ));
    // N = 1 deconvolution must not panic.
    let deconv1 = deconvolve_log_chirp(&[0.5], &[1.0], 48_000).unwrap();
    assert_eq!(deconv1.fft_size, 1);
    assert!((deconv1.impulse_response[0] - 0.5).abs() < 1e-5);

    // Off-bin frequency accuracy with FlatTop window vs Rectangular.
    let fs = 48_000.0_f32;
    let n = 4_800_usize;
    let off_bin_hz = 1_005.0_f32; // halfway between 1000 Hz and 1010 Hz
    let off_bin: Vec<f32> = (0..n)
        .map(|i| (TAU * f64::from(off_bin_hz) * i as f64 / f64::from(fs)).sin() as f32)
        .collect();
    let ft = measure_harmonics_windowed(&off_bin, fs, off_bin_hz, 3, WindowKind::FlatTop).unwrap();
    let ft_h1 = ft.component(1).unwrap().amplitude;
    assert!(
        (ft_h1 - 1.0).abs() < 0.005,
        "FlatTop off-bin amplitude={ft_h1} expected ~1.0"
    );

    // Level-match boundary regimes: identical signal, peak-exceeded reference, short record, channels=0.
    let long_frames = 48_000_usize;
    let tone: Vec<f32> = (0..long_frames)
        .map(|i| 0.3 * (TAU * 1_000.0 * i as f64 / 48_000.0).sin() as f32)
        .collect();
    let lm_ident = level_match_candidate(&tone, &tone, 48_000, 1, 0.5).unwrap();
    assert!((lm_ident.requested_gain_db).abs() < 1e-6);
    assert!((lm_ident.applied_gain_db).abs() < 1e-6);
    assert!(!lm_ident.peak_limited);

    assert!(matches!(
        level_match_candidate(&tone, &tone, 48_000, 1, 0.2),
        Err(SpectralError::ReferencePeakExceedsCeiling { .. })
    ));
    assert_eq!(
        level_match_candidate(&[0.1; 100], &[0.1; 100], 48_000, 1, 0.9),
        Err(SpectralError::LoudnessUnavailable)
    );
    assert_eq!(
        level_match_candidate(&[0.1; 5], &[0.1; 5], 48_000, 2, 0.9),
        Err(SpectralError::InterleavedRecordLengthMismatch {
            samples: 5,
            channels: 2,
        })
    );
    assert!(matches!(
        level_match_candidate(&[0.1; 4], &[0.1; 4], 0, 1, 0.9),
        Err(SpectralError::LoudnessMeasurement(_))
    ));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// Gate 3: Differential check of `measure_harmonics_windowed` and `HarmonicReport::distortion`
    /// across sample rates, non-power-of-two lengths, windows, and harmonic amplitudes.
    #[test]
    fn proptest_harmonics_windowed_matches_direct_dft_and_parseval(
        sr_idx in 0usize..5,
        n in 120usize..512,
        win_idx in 0usize..4,
        dc in -0.5_f32..0.5_f32,
        a1 in 0.2_f32..2.0_f32,
        a2 in 0.0_f32..0.4_f32,
        a3 in 0.0_f32..0.3_f32,
        bin_k in 2usize..12,
    ) {
        let sample_rates = [8_000.0_f32, 44_100.0, 48_000.0, 96_000.0, 192_000.0];
        let windows = [
            WindowKind::Rectangular,
            WindowKind::Hann,
            WindowKind::Blackman,
            WindowKind::FlatTop,
        ];
        let fs = sample_rates[sr_idx];
        let window = windows[win_idx];
        // Coherent bin frequency such that H3 is strictly below Nyquist.
        let k = bin_k.min(n / 8).max(1);
        let f0 = (k as f64 * f64::from(fs) / n as f64) as f32;
        let samples: Vec<f32> = (0..n)
            .map(|i| {
                let p = TAU * f64::from(f0) * i as f64 / f64::from(fs);
                (f64::from(dc)
                    + f64::from(a1) * p.cos()
                    + f64::from(a2) * (2.0 * p).cos()
                    + f64::from(a3) * (3.0 * p).cos()) as f32
            })
            .collect();

        let report = measure_harmonics_windowed(&samples, fs, f0, 4, window).unwrap();
        let rect_report = measure_harmonics(&samples, fs, f0, 4).unwrap();
        prop_assert_eq!(report.convention.window, window);

        // Differential check against direct f64 DFT formula at H1 and H2 bins.
        for order in 1..=3 {
            let comp = report.component(order).unwrap();
            let direct = reference_dft_amplitude(&samples, window, comp.bin);
            prop_assert!(
                (f64::from(comp.amplitude) - direct).abs() < 1e-4,
                "order={order} win={window:?} got={} direct={direct}",
                comp.amplitude
            );
        }

        // Rectangular window on coherent harmonics recovers exact amplitudes and Parseval distortion.
        prop_assert!((rect_report.dc_amplitude - dc.abs()).abs() < 1e-4);
        prop_assert!((rect_report.component(1).unwrap().amplitude - a1).abs() < 1e-4);
        prop_assert!((rect_report.component(2).unwrap().amplitude - a2).abs() < 1e-4);
        prop_assert!((rect_report.component(3).unwrap().amplitude - a3).abs() < 1e-4);
        let dist = rect_report.distortion(&samples).unwrap();
        let expected_thd = (a2.hypot(a3)) / a1;
        prop_assert!(
            (dist.thd - expected_thd).abs() < 1e-3,
            "thd={} expected={expected_thd}",
            dist.thd
        );
        // Parseval bound: residual_rms >= harmonic_rms (since DC is also in residual).
        prop_assert!(dist.residual_rms + 1e-5 >= dist.harmonic_rms);
    }

    /// Gate 3: Differential check of `measure_two_tone_imd_windowed` and `IntermodulationReport::component`.
    #[test]
    fn proptest_two_tone_imd_recovers_products_and_canonical_lookup(
        n in 256usize..640,
        win_idx in 0usize..4,
        amp_a in 0.3_f32..1.5_f32,
        amp_b in 0.3_f32..1.5_f32,
        amp_imd3 in 0.01_f32..0.2_f32,
        k_a in 10usize..18,
        k_b in 21usize..30,
    ) {
        let windows = [
            WindowKind::Rectangular,
            WindowKind::Hann,
            WindowKind::Blackman,
            WindowKind::FlatTop,
        ];
        let window = windows[win_idx];
        let fs = 48_000.0_f32;
        let fa = (k_a as f64 * f64::from(fs) / n as f64) as f32;
        let fb = (k_b as f64 * f64::from(fs) / n as f64) as f32;
        let f_imd3 = 2.0 * f64::from(fa) - f64::from(fb); // non-zero since 2*k_a != k_b when k_a <= 17, k_b >= 21 unless 2*k_a == k_b
        prop_assume!(2 * k_a != k_b);
        prop_assume!(2 * k_a > k_b); // positive 2*fa - fb distinct from fa, fb
        prop_assume!(2 * k_a - k_b != k_a && 2 * k_a - k_b != k_b);

        let samples: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f64 / f64::from(fs);
                (f64::from(amp_a) * (TAU * f64::from(fa) * t).cos()
                    + f64::from(amp_b) * (TAU * f64::from(fb) * t).cos()
                    + f64::from(amp_imd3) * (TAU * f_imd3 * t).cos()) as f32
            })
            .collect();

        let imd = measure_two_tone_imd_windowed(&samples, fs, fa, fb, 3, window).unwrap();
        let rect_imd = measure_two_tone_imd(&samples, fs, fa, fb, 3).unwrap();

        prop_assert!((rect_imd.tone_a_amplitude - amp_a).abs() < 1e-4);
        prop_assert!((rect_imd.tone_b_amplitude - amp_b).abs() < 1e-4);

        let prod = imd.component(2, -1).expect("(2, -1) product present");
        prop_assert_eq!(prod.order, 3);
        let direct = reference_dft_amplitude(&samples, window, prod.bin);
        prop_assert!((f64::from(prod.amplitude) - direct).abs() < 1e-4);
        prop_assert!((rect_imd.component(2, -1).unwrap().amplitude - amp_imd3).abs() < 1e-4);
        // Sign-canonical duplicate (-2, 1) is intentionally omitted.
        prop_assert!(imd.component(-2, 1).is_none());
    }

    /// Gate 3: `measure_transient` scaling equivariance & Cauchy-Schwarz bound.
    #[test]
    fn proptest_measure_transient_scaling_and_bounds(
        xs in prop::collection::vec(-100.0_f32..100.0_f32, 1..512),
        scale in 0.01_f32..50.0_f32,
        sr in prop_oneof![Just(8_000.0_f32), Just(44_100.0), Just(48_000.0), Just(192_000.0)],
    ) {
        let r = measure_transient(&xs, sr).unwrap();
        let scaled: Vec<f32> = xs.iter().map(|&x| x * scale).collect();
        let rs = measure_transient(&scaled, sr).unwrap();

        prop_assert_eq!(r.record_length, xs.len());
        prop_assert_eq!(r.peak_index, rs.peak_index);
        prop_assert!(r.rms_amplitude + 1e-4 >= r.dc_amplitude.abs());
        prop_assert!(r.peak_amplitude + 1e-4 >= r.rms_amplitude);
        prop_assert!((rs.peak_amplitude - r.peak_amplitude * scale).abs() <= 1e-3 * rs.peak_amplitude + 1e-5);
        prop_assert!((rs.rms_amplitude - r.rms_amplitude * scale).abs() <= 1e-3 * rs.rms_amplitude + 1e-5);
        prop_assert!((rs.dc_amplitude - r.dc_amplitude * scale).abs() <= 1e-3 * rs.dc_amplitude.abs() + 1e-5);
    }

    /// Gate 3: `compare_alias_reference` zero error on decimated reference and triangle bounds.
    #[test]
    fn proptest_compare_alias_reference_invariants(
        factor in prop_oneof![Just(2usize), Just(4usize)],
        n_base in 160usize..512,
        freq_hz in 100.0_f64..3_000.0_f64,
        noise_amp in 0.001_f32..0.1_f32,
    ) {
        let fs = 48_000.0_f32;
        let high_fs = f64::from(fs) * factor as f64;
        let high: Vec<f32> = (0..n_base * factor)
            .map(|i| (0.5 * (TAU * freq_hz * i as f64 / high_fs).sin()) as f32)
            .collect();
        let ref_down = downsample_reference(&high, factor).unwrap();

        // Identical base vs decimated reference gives zero error.
        let exact = compare_alias_reference(&ref_down, &high, fs, factor).unwrap();
        prop_assert_eq!(exact.oversample_factor, factor);
        prop_assert_eq!(exact.high_rate, fs * factor as f32);
        prop_assert_eq!(exact.error_rms, 0.0);
        prop_assert_eq!(exact.error_peak, 0.0);
        prop_assert_eq!(exact.error_level_db, f32::NEG_INFINITY);

        // Adding deterministic perturbation yields error_rms <= error_peak and matches perturbation RMS.
        let perturbed: Vec<f32> = ref_down
            .iter()
            .enumerate()
            .map(|(i, &v)| v + if i % 2 == 0 { noise_amp } else { -noise_amp })
            .collect();
        let diff = compare_alias_reference(&perturbed, &high, fs, factor).unwrap();
        prop_assert!(diff.error_rms <= diff.error_peak + 1e-6);
        prop_assert!((diff.error_rms - noise_amp).abs() < 1e-5);
        prop_assert!((diff.error_peak - noise_amp).abs() < 1e-5);
    }

    /// Gate 3: `level_match_candidate` gain tracking and peak ceiling enforcement.
    #[test]
    fn proptest_level_match_candidate_tracks_gain_and_ceiling(
        gain_db in -12.0_f32..12.0_f32,
        ceiling in 0.35_f32..0.95_f32,
        channels in 1usize..=2,
    ) {
        let sr = 48_000_u32;
        let frames = 24_000_usize; // 0.5 s (> 400 ms BS.1770 window)
        let ref_amp = 0.25_f32;
        let cand_scale = 10.0_f32.powf(gain_db / 20.0);
        let mut reference = Vec::with_capacity(frames * channels);
        let mut candidate = Vec::with_capacity(frames * channels);
        for i in 0..frames {
            let s = ref_amp * (TAU * 1_000.0 * i as f64 / f64::from(sr)).sin() as f32;
            for _ in 0..channels {
                reference.push(s);
                candidate.push(s * cand_scale);
            }
        }

        let report = level_match_candidate(&reference, &candidate, sr, channels, ceiling).unwrap();
        prop_assert!((report.requested_gain_db + gain_db).abs() < 0.05);
        let applied_lin = 10.0_f32.powf(report.applied_gain_db / 20.0);
        prop_assert!(
            report.candidate_peak * applied_lin <= ceiling + 1e-5,
            "exceeded ceiling: {} * {} > {}",
            report.candidate_peak,
            applied_lin,
            ceiling
        );
        if report.candidate_peak * 10.0_f32.powf(report.requested_gain_db / 20.0) <= ceiling - 1e-4 {
            prop_assert!(!report.peak_limited);
            prop_assert!((report.applied_gain_db - report.requested_gain_db).abs() < 1e-4);
        }
    }

    /// Gate 3: `generate_log_chirp` and `deconvolve_log_chirp` roundtrip delay & gain recovery.
    #[test]
    fn proptest_log_chirp_generate_and_deconvolve_roundtrip(
        start_hz in 50.0_f32..200.0_f32,
        end_hz in 2_000.0_f32..12_000.0_f32,
        amp in 0.2_f32..0.9_f32,
        gain in 0.2_f32..1.5_f32,
        delay in 0usize..32,
    ) {
        let sr = 48_000_u32;
        let duration_seconds = 0.05_f32;
        let chirp = generate_log_chirp(LogChirpSpec {
            start_hz,
            end_hz,
            amplitude: amp,
            sample_rate: sr,
            duration_seconds,
        })
        .unwrap();
        let expected_len = (duration_seconds * sr as f32).round() as usize;
        prop_assert_eq!(chirp.len(), expected_len);
        prop_assert!(chirp.iter().all(|&s| s.is_finite() && s.abs() <= amp + 1e-5));

        let mut recording = vec![0.0_f32; chirp.len() + delay];
        for (i, &s) in chirp.iter().enumerate() {
            recording[i + delay] = gain * s;
        }
        let deconv = deconvolve_log_chirp(&recording, &chirp, sr).unwrap();
        prop_assert_eq!(deconv.sample_rate, sr);
        prop_assert_eq!(deconv.impulse_response.len(), deconv.fft_size);
        prop_assert_eq!(deconv.frequency_response.len(), deconv.fft_size / 2 + 1);

        let (peak_idx, _) = deconv
            .impulse_response
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .unwrap();
        prop_assert_eq!(peak_idx, delay);
    }
}

// ============================================================================
// T004: HermiteAdaaTable & SynchronizedSweep edge-case guards (GAP-ANA-07)
// ============================================================================

#[test]
fn hermite_lut_and_synchronized_sweep_reject_non_finite_and_ragged_inputs() {
    use math_audio_analog::hermite_lut::HermiteAdaaTable;
    use math_audio_analog::swept_sine::{SynchronizedSweep, harmonics_to_monomial_branches};

    // 1. HermiteAdaaTable::build must panic on infinite or NaN bounds instead of
    //    building an all-NaN table.
    for &(xmin, xmax) in &[
        (f64::NEG_INFINITY, 1.0),
        (-1.0, f64::INFINITY),
        (f64::NEG_INFINITY, f64::INFINITY),
        (f64::NAN, 1.0),
        (-1.0, f64::NAN),
    ] {
        let res = std::panic::catch_unwind(|| {
            HermiteAdaaTable::build(xmin, xmax, 16, |x| x.tanh(), |x| 1.0 - x.tanh().powi(2))
        });
        assert!(
            res.is_err(),
            "HermiteAdaaTable::build({xmin}, {xmax}) should reject non-finite bounds"
        );
    }

    // 2. HermiteAdaaTable eval* must return finite 0.0 on NaN queries.
    let table = HermiteAdaaTable::build(-4.0, 4.0, 64, |x| x.tanh(), |x| 1.0 - x.tanh().powi(2));
    assert_eq!(table.eval(f64::NAN), 0.0);
    assert_eq!(table.eval_ad1(f64::NAN), 0.0);
    assert_eq!(table.eval_ad2(f64::NAN), 0.0);

    // 3. SynchronizedSweep::new must reject non-finite parameters and excessive
    //    sample counts instead of saturating to usize::MAX and aborting on OOM.
    for &(f1, f2, dur, fs) in &[
        (f64::NAN, 10_000.0, 1.0, 48_000.0),
        (20.0, f64::INFINITY, 1.0, 48_000.0),
        (20.0, 10_000.0, f64::INFINITY, 48_000.0),
        (20.0, 10_000.0, 1.0, f64::INFINITY),
        (20.0, 10_000.0, 1.0e9, 48_000.0),
    ] {
        let res = std::panic::catch_unwind(|| SynchronizedSweep::new(f1, f2, dur, fs));
        assert!(
            res.is_err(),
            "SynchronizedSweep::new({f1}, {f2}, {dur}, {fs}) should reject non-finite/oversized parameters"
        );
    }

    // 4. harmonics_to_monomial_branches must handle ragged inner vector lengths
    //    without panicking (clamping to the shortest harmonic vector length).
    let ragged = vec![
        vec![1.0, 0.5, 0.25, 0.1],
        vec![0.2, 0.1],
        vec![0.05, 0.02, 0.01],
    ];
    let branches = harmonics_to_monomial_branches(&ragged);
    assert_eq!(branches.len(), 3);
    for branch in &branches {
        assert_eq!(branch.len(), 2);
        assert!(branch.iter().all(|v| v.is_finite()));
    }
}
