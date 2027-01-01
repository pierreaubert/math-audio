//! Decay-fit regressions from the October 2026 implementation audit.

// Rust guideline compliant 2026-02-21
use math_rir::metrics::DecayCurve;

fn exponential(sample_rate: f64, duration: f64, t60: f64, gain: f64, noise: f64) -> Vec<f32> {
    (0..(sample_rate * duration) as usize)
        .map(|n| {
            let uniform = ((n as u64 * 1_103_515_245 + 12_345) & 0x7fff) as f64 / 32768.0 - 0.5;
            (gain
                * ((-3.0 * std::f64::consts::LN_10 * n as f64 / (sample_rate * t60)).exp()
                    + noise * uniform)) as f32
        })
        .collect()
}

#[test]
fn audit_t30_rejects_truncated_decay_without_headroom() {
    for sample_rate in [8000.0, 48000.0, 96000.0] {
        for duration in [0.4, 0.6] {
            for gain in [1.0, 1e-12] {
                let input = exponential(sample_rate, duration, 1.0, gain, 0.0);
                let curve = DecayCurve::from_rir(&input, sample_rate, 0, None);
                assert!(
                    curve.fit_db_range(-5.0, -35.0).is_none(),
                    "unsupported T30 accepted at fs={sample_rate}, duration={duration}, gain={gain}"
                );
            }
        }
    }
}

#[test]
fn audit_t30_retains_accurate_supported_fits() {
    for sample_rate in [8000.0, 48000.0, 96000.0] {
        for (duration, noise) in [(1.0, 0.0), (2.0, 1e-5)] {
            let input = exponential(sample_rate, duration, 1.0, 1.0, noise);
            let curve = DecayCurve::from_rir(&input, sample_rate, 0, None);
            let (slope, _, r2) = curve.fit_db_range(-5.0, -35.0).expect("adequate headroom");
            assert!((-60.0 / slope - 1.0).abs() < 0.03);
            assert!(r2 > 0.99);
        }
    }
}

#[test]
fn audit_t30_rejects_double_slope_tail_and_late_reflection() {
    // Fast decay that flattens into an energetically significant slow
    // tail: the Schroeder curve bends inside the -5..-35 dB window, so a
    // single-slope T30 is not supported.
    let sample_rate = 48000.0;
    let mut input = exponential(sample_rate, 2.0, 0.5, 1.0, 0.0);
    let knee = (0.167 * sample_rate) as usize;
    let knee_level = (-3.0 * std::f64::consts::LN_10 * knee as f64 / (sample_rate * 0.5)).exp();
    for (offset, sample) in input[knee..].iter_mut().enumerate() {
        let slow = knee_level
            * (-3.0 * std::f64::consts::LN_10 * offset as f64 / (sample_rate * 4.0)).exp();
        *sample = slow as f32;
    }
    let curve = DecayCurve::from_rir(&input, sample_rate, 0, Some(input.len()));
    assert!(
        curve.fit_db_range(-5.0, -35.0).is_none(),
        "double-slope decay must not yield a single-slope T30"
    );

    // A strong late reflection cluster inside the fitting window breaks
    // the single-slope model even with ample record length.
    let mut reflected = exponential(sample_rate, 2.0, 1.0, 1.0, 0.0);
    let burst_start = (0.45 * sample_rate) as usize;
    for (offset, sample) in reflected[burst_start..].iter_mut().enumerate() {
        *sample += (0.5
            * (-3.0 * std::f64::consts::LN_10 * offset as f64 / (sample_rate * 0.3)).exp())
            as f32;
    }
    let curve = DecayCurve::from_rir(&reflected, sample_rate, 0, Some(reflected.len()));
    assert!(
        curve.fit_db_range(-5.0, -35.0).is_none(),
        "late reflection must not yield a single-slope T30"
    );
}

#[test]
fn audit_t30_rejects_short_noisy_records() {
    for duration in [0.4, 0.6] {
        for noise in [1e-3, 1e-2] {
            let input = exponential(48000.0, duration, 1.0, 1.0, noise);
            let curve = DecayCurve::from_rir(&input, 48000.0, 0, None);
            assert!(
                curve.fit_db_range(-5.0, -35.0).is_none(),
                "short noisy record accepted: duration={duration}, noise={noise}"
            );
        }
    }
}

#[test]
fn audit_t30_rejects_high_noise_despite_long_record() {
    let input = exponential(48000.0, 2.0, 1.0, 1.0, 0.03);
    let curve = DecayCurve::from_rir(&input, 48000.0, 0, None);
    assert!(curve.fit_db_range(-5.0, -35.0).is_none());
}

#[test]
fn bounded_band_pool_preserves_results_and_band_order() {
    use math_rir::bands::{
        BandAnalysisContext, BandWidth, analyze_iso3382_bands, analyze_iso3382_bands_with_pool,
    };
    let input = exponential(48000.0, 1.0, 0.4, 1.0, 1e-6);
    let bands = [125.0, 250.0, 1000.0, 4000.0];
    let expected = analyze_iso3382_bands(&input, 48000.0, &bands, BandWidth::Octave, 4);
    for size in [1, 2, 4] {
        let mut contexts: Vec<_> = (0..size).map(|_| BandAnalysisContext::new()).collect();
        let actual = analyze_iso3382_bands_with_pool(
            &input,
            48000.0,
            &bands,
            BandWidth::Octave,
            4,
            &mut contexts,
        );
        assert_eq!(actual.len(), expected.len());
        for ((fc, metric), (expected_fc, expected_metric)) in actual.iter().zip(&expected) {
            assert_eq!(fc, expected_fc);
            assert_eq!(metric.c80_db.to_bits(), expected_metric.c80_db.to_bits());
            assert_eq!(metric.t30_s.to_bits(), expected_metric.t30_s.to_bits());
        }
    }
}

#[test]
fn borrowed_decay_workspace_clears_invalid_results_without_mutating_owned_curves() {
    use math_rir::metrics::DecayWorkspace;
    let input = exponential(48000.0, 1.0, 0.4, 1.0, 0.0);
    let mut workspace = DecayWorkspace::new();
    let owned =
        DecayCurve::from_rir_with_workspace(&input, 48000.0, 0, Some(input.len()), &mut workspace);
    assert!(!owned.samples.is_empty());
    let snapshot = owned.samples.clone();
    for (signal, rate, start, cutoff) in [
        (input.as_slice(), 0.0, 0, None),
        (input.as_slice(), f64::NAN, 0, None),
        (&[][..], 48000.0, 0, None),
        (input.as_slice(), 48000.0, input.len(), None),
        (input.as_slice(), 48000.0, 0, Some(0)),
    ] {
        let curve = workspace.compute(signal, rate, start, cutoff);
        assert!(
            curve.samples.is_empty(),
            "stale curve returned after invalid input"
        );
        assert!(curve.fit_db_range(-5.0, -35.0).is_none());
        assert_eq!(owned.samples, snapshot);
    }
}

#[test]
fn nonempty_band_request_accepts_empty_and_mismatched_workspace_pools() {
    use math_rir::bands::{
        BandAnalysisContext, BandWidth, analyze_iso3382_bands, analyze_iso3382_bands_with_pool,
    };
    use math_rir::metrics::analyze_iso3382_bands_with_contexts;

    let input = exponential(48000.0, 0.5, 0.4, 1.0, 1e-6);
    let bands = [500.0, 1000.0, 2000.0];
    let expected = analyze_iso3382_bands(&input, 48000.0, &bands, BandWidth::Octave, 4);

    // Empty pool must fall back cleanly instead of panicking.
    let from_empty_pool =
        analyze_iso3382_bands_with_pool(&input, 48000.0, &bands, BandWidth::Octave, 4, &mut []);
    assert_eq!(from_empty_pool.len(), expected.len());
    for ((fc, m), (efc, em)) in from_empty_pool.iter().zip(&expected) {
        assert_eq!(fc, efc);
        assert_eq!(m.c80_db.to_bits(), em.c80_db.to_bits());
        assert_eq!(m.t30_s.to_bits(), em.t30_s.to_bits());
    }

    // Mismatched context slice lengths (0, fewer, more) must not panic.
    for ctx_len in [0, 1, 5] {
        let mut contexts: Vec<_> = (0..ctx_len).map(|_| BandAnalysisContext::new()).collect();
        let actual = analyze_iso3382_bands_with_contexts(
            &input,
            48000.0,
            &bands,
            BandWidth::Octave,
            4,
            &mut contexts,
        );
        assert_eq!(actual.len(), expected.len());
        for ((fc, m), (efc, em)) in actual.iter().zip(&expected) {
            assert_eq!(fc, efc);
            assert_eq!(m.c80_db.to_bits(), em.c80_db.to_bits());
            assert_eq!(m.t30_s.to_bits(), em.t30_s.to_bits());
        }
    }
}

#[test]
fn empty_band_request_accepts_an_empty_pool() {
    use math_rir::bands::{BandWidth, analyze_iso3382_bands_with_pool};
    assert!(
        analyze_iso3382_bands_with_pool(&[], 48000.0, &[], BandWidth::Octave, 4, &mut [])
            .is_empty()
    );
}

#[test]
fn nonfinite_sample_rates_and_waveforms_return_canonical_sentinels() {
    use math_rir::metrics::{Iso3382Metrics, analyze_iso3382, schroeder_curve};
    use math_rir::report::{
        ReflectionTableConfig, T60BatchConfig, analyze_t60_octaves, early_reflection_table,
    };
    use math_rir::{SsirConfig, analyze_rir, analyze_srir};

    fn assert_empty_metrics(m: Iso3382Metrics, label: &str) {
        assert!(m.edt_s.is_nan(), "{label}: edt_s={}", m.edt_s);
        assert!(m.t20_s.is_nan(), "{label}: t20_s={}", m.t20_s);
        assert!(m.t30_s.is_nan(), "{label}: t30_s={}", m.t30_s);
        assert!(m.c50_db.is_nan(), "{label}: c50_db={}", m.c50_db);
        assert!(m.c80_db.is_nan(), "{label}: c80_db={}", m.c80_db);
        assert!(m.d50.is_nan(), "{label}: d50={}", m.d50);
        assert!(m.ts_s.is_nan(), "{label}: ts_s={}", m.ts_s);
        assert_eq!(m.edt_r2, 0.0, "{label}: edt_r2={}", m.edt_r2);
        assert_eq!(m.t20_r2, 0.0, "{label}: t20_r2={}", m.t20_r2);
        assert_eq!(m.t30_r2, 0.0, "{label}: t30_r2={}", m.t30_r2);
    }

    let valid = exponential(48000.0, 0.5, 0.4, 1.0, 1e-5);

    // Non-finite and non-positive sample rates across all entry points.
    for bad_sr in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -48_000.0] {
        let label = format!("sr={bad_sr}");
        assert_empty_metrics(analyze_iso3382(&valid, bad_sr), &label);

        let curve = schroeder_curve(&valid, bad_sr);
        assert!(curve.samples.is_empty(), "{label}: schroeder not empty");
        assert_eq!(curve.noise_cutoff_sample, 0, "{label}: cutoff nonzero");

        let table = early_reflection_table(&valid, bad_sr, &ReflectionTableConfig::default());
        assert!(
            table.reflections.is_empty(),
            "{label}: reflections not empty"
        );
        assert_eq!(table.direct_sample, 0, "{label}: direct_sample nonzero");
        assert_eq!(table.direct_peak, 0.0, "{label}: direct_peak nonzero");

        let t60s = analyze_t60_octaves(&valid, bad_sr, &T60BatchConfig::default());
        assert_eq!(t60s.len(), 9, "{label}: expected 9 t60 entries");
        for band in &t60s {
            assert!(!band.valid, "{label}: band {} valid", band.centre_hz);
            assert!(
                band.t60_s.is_nan(),
                "{label}: band {} not NaN",
                band.centre_hz
            );
            assert_eq!(band.r2, 0.0);
        }

        let cfg = SsirConfig::new(bad_sr);
        let mono = analyze_rir(&valid, &cfg);
        assert!(mono.segments.is_empty(), "{label}: mono segments not empty");
        assert_eq!(
            mono.mixing_time_samples, 0,
            "{label}: mono mixing_time nonzero"
        );

        let srir = analyze_srir(&[&valid, &valid, &valid, &valid], &cfg);
        assert!(srir.segments.is_empty(), "{label}: srir segments not empty");
        assert_eq!(
            srir.mixing_time_samples, 0,
            "{label}: srir mixing_time nonzero"
        );
    }

    // Non-finite samples at direct peak and in late tail.
    let tail_idx = valid.len() - 10;
    for (pos_name, idx) in [("direct", 0usize), ("late_tail", tail_idx)] {
        for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut poisoned = valid.clone();
            poisoned[idx] = bad_val;
            let label = format!("{pos_name}={bad_val}");

            assert_empty_metrics(analyze_iso3382(&poisoned, 48_000.0), &label);

            let curve = schroeder_curve(&poisoned, 48_000.0);
            assert!(curve.samples.is_empty(), "{label}: schroeder not empty");
            assert_eq!(curve.noise_cutoff_sample, 0, "{label}: cutoff nonzero");

            let table =
                early_reflection_table(&poisoned, 48_000.0, &ReflectionTableConfig::default());
            assert!(
                table.reflections.is_empty(),
                "{label}: reflections not empty"
            );
            assert_eq!(table.direct_peak, 0.0, "{label}: direct_peak nonzero");

            let t60s = analyze_t60_octaves(&poisoned, 48_000.0, &T60BatchConfig::default());
            assert_eq!(t60s.len(), 9, "{label}: expected 9 t60 entries");
            for band in &t60s {
                assert!(!band.valid, "{label}: band {} valid", band.centre_hz);
                assert!(
                    band.t60_s.is_nan(),
                    "{label}: band {} not NaN",
                    band.centre_hz
                );
            }

            let cfg = SsirConfig::new(48_000.0);
            let mono = analyze_rir(&poisoned, &cfg);
            assert!(mono.segments.is_empty(), "{label}: mono segments not empty");
            assert_eq!(
                mono.mixing_time_samples, 0,
                "{label}: mixing_time must not run on non-finite RIR"
            );

            let srir = analyze_srir(&[&poisoned, &valid, &valid, &valid], &cfg);
            assert!(srir.segments.is_empty(), "{label}: srir segments not empty");
            assert_eq!(
                srir.mixing_time_samples, 0,
                "{label}: srir mixing_time nonzero"
            );
        }
    }

    // Non-finite ReflectionTableConfig fields must yield an empty table.
    for bad_cfg in [
        ReflectionTableConfig {
            window_ms: f64::NAN,
            ..ReflectionTableConfig::default()
        },
        ReflectionTableConfig {
            window_ms: f64::INFINITY,
            ..ReflectionTableConfig::default()
        },
        ReflectionTableConfig {
            threshold_db: f64::NAN,
            ..ReflectionTableConfig::default()
        },
        ReflectionTableConfig {
            min_separation_ms: f64::NAN,
            ..ReflectionTableConfig::default()
        },
    ] {
        let table = early_reflection_table(&valid, 48_000.0, &bad_cfg);
        assert!(table.reflections.is_empty());
        assert_eq!(table.direct_peak, 0.0);
    }
}

#[test]
fn nyquist_and_nonfinite_band_centers_never_leak_broadband() {
    use math_rir::bands::{BandWidth, analyze_iso3382_bands, bandpass};
    use math_rir::metrics::{AdaptiveRtConfig, compute_adaptive_t20_td_octaves};
    use math_rir::report::reflection_bandpass;

    let sr = 16_000.0;
    let rir = exponential(sr, 1.0, 0.5, 1.0, 1e-6);
    let probe_bands = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -250.0,
        0.0,
        1000.0,
        8000.0,
        16_000.0,
    ];

    // analyze_iso3382_bands drops NaN, Inf, non-positive, and above-Nyquist centers.
    let iso_bands = analyze_iso3382_bands(&rir, sr, &probe_bands, BandWidth::Octave, 4);
    assert_eq!(
        iso_bands.len(),
        1,
        "got bands: {:?}",
        iso_bands.iter().map(|b| b.0).collect::<Vec<_>>()
    );
    assert_eq!(iso_bands[0].0, 1000.0);

    // compute_adaptive_t20_td_octaves drops NaN, Inf, non-positive, and above-Nyquist centers.
    let adaptive_cfg = AdaptiveRtConfig {
        t_hat_override_s: Some(0.5),
        ..AdaptiveRtConfig::default()
    };
    let td_bands = compute_adaptive_t20_td_octaves(&rir, sr, &probe_bands, &adaptive_cfg);
    assert_eq!(
        td_bands.len(),
        1,
        "got td bands: {:?}",
        td_bands.iter().map(|b| b.0).collect::<Vec<_>>()
    );
    assert_eq!(td_bands[0].0, 1000.0);

    // Direct bandpass with order > 0 must zero-fill on above-Nyquist or non-finite inputs,
    // never returning unfiltered broadband signal.
    let signal = [1.0_f32, -0.5, 0.25, 0.75, -0.125];
    let zeros = vec![0.0_f32; signal.len()];
    assert_eq!(bandpass(&signal, 20_000.0, BandWidth::Octave, sr, 4), zeros);
    assert_eq!(bandpass(&signal, f64::NAN, BandWidth::Octave, sr, 4), zeros);
    assert_eq!(
        bandpass(&signal, 1000.0, BandWidth::Octave, f64::NAN, 4),
        zeros
    );
    assert_eq!(bandpass(&signal, 1000.0, BandWidth::Octave, 0.0, 4), zeros);
    assert_eq!(bandpass(&signal, -100.0, BandWidth::Octave, sr, 4), zeros);

    // Explicit order == 0 remains broadband passthrough.
    assert_eq!(
        bandpass(&signal, 0.0, BandWidth::Octave, sr, 0),
        signal.to_vec()
    );

    // reflection_bandpass must zero-fill when Nyquist lies below the 1 kHz passband or rate is invalid.
    assert_eq!(reflection_bandpass(&signal, 1000.0), zeros);
    assert_eq!(reflection_bandpass(&signal, f64::NAN), zeros);
    assert_eq!(reflection_bandpass(&signal, 0.0), zeros);
    assert!(reflection_bandpass(&[], 48_000.0).is_empty());
}
