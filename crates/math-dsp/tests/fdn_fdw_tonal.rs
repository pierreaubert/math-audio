//! Phase 4 property-based & boundary tests for `fdn`, `fdw`, and `tonal_transient`.
//!
//! Covers every public entry point:
//! - `Fdn::{new, set_feedback_matrix_kind, feedback_matrix_kind, set_room_params,
//!   process_stereo, saturated, saturated_count, clear_saturation,
//!   is_feedback_matrix_unitary, reset}`, `FeedbackMatrixKind`
//! - `analyze_impulse_response_fdw`, `FdwConfig`, `FdwAnalysis`
//! - `TonalTransientSeparator::{new, set_mask_power, process, reset}`

use math_audio_dsp::fdn::{Fdn, FeedbackMatrixKind};
use math_audio_dsp::fdw::{FdwAnalysis, FdwConfig, analyze_impulse_response_fdw};
use math_audio_dsp::tonal_transient::TonalTransientSeparator;
use proptest::prelude::*;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// UNITARITY & STABILITY: Both Hadamard and Householder matrices stay unitary
    /// for any `num_lines` and any sample rate in `8k..=192k`, and FDN outputs
    /// stay finite under arbitrary inputs including `reset()` equivalence.
    #[test]
    fn fdn_unitarity_stability_and_reset_equivalence(
        raw_lines in 0usize..=32,
        sr in 8_000.0_f64..=192_000.0_f64,
        rt60 in 0.05_f32..=10.0_f32,
        damping in 0.0_f32..=1.0_f32,
        size in 0.25_f32..=2.5_f32,
        use_householder in any::<bool>(),
        samples in prop::collection::vec((-2.0_f32..2.0_f32, -2.0_f32..2.0_f32), 16..128),
    ) {
        let kind = if use_householder {
            FeedbackMatrixKind::Householder
        } else {
            FeedbackMatrixKind::Hadamard
        };

        let mut fdn = Fdn::new(raw_lines, sr);
        fdn.set_feedback_matrix_kind(kind);
        prop_assert_eq!(fdn.feedback_matrix_kind(), kind);
        prop_assert!(fdn.is_feedback_matrix_unitary(1e-4));
        prop_assert!(!fdn.is_feedback_matrix_unitary(f32::NAN));
        prop_assert!(!fdn.is_feedback_matrix_unitary(-1e-3));

        fdn.set_room_params(rt60, damping, size, sr);
        for &(l, r) in &samples {
            let (ol, or) = fdn.process_stereo(l, r);
            prop_assert!(ol.is_finite() && or.is_finite());
            prop_assert!(ol.abs() <= 4.0 && or.abs() <= 4.0);
        }

        // Reset equivalence: after reset(), processing the same sequence must
        // match a freshly configured Fdn sample-for-sample.
        fdn.reset();
        prop_assert!(!fdn.saturated());
        prop_assert_eq!(fdn.saturated_count(), 0);

        let mut fresh = Fdn::new(raw_lines, sr);
        fresh.set_feedback_matrix_kind(kind);
        fresh.set_room_params(rt60, damping, size, sr);

        for &(l, r) in &samples {
            prop_assert_eq!(fdn.process_stereo(l, r), fresh.process_stereo(l, r));
        }
    }

    /// FDW SCALE INVARIANCE & MONOTONICITY: Scaling a non-zero IR by `c` shifts
    /// `magnitude_db` and `full_energy_db` by `20 log10(c)` while leaving
    /// `direct_energy_ratio` (== `correction_depth`) invariant, frequencies strictly
    /// ascending within `[min_freq, max_freq]`, and `window_ms` non-increasing.
    #[test]
    fn fdw_scale_invariance_and_bounds(
        sr in 8_000.0_f32..=192_000.0_f32,
        scale in 1e-6_f32..1e6_f32,
        direct_idx in 16usize..128,
        refl_offset in 48usize..256,
        refl_gain in 0.0_f32..0.9_f32,
    ) {
        let len = 512usize;
        let mut ir = vec![0.0_f32; len];
        ir[direct_idx] = 1.0;
        let refl_idx = (direct_idx + refl_offset).min(len - 1);
        ir[refl_idx] += refl_gain;

        let scaled: Vec<f32> = ir.iter().map(|&x| x * scale).collect();
        let cfg = FdwConfig {
            num_points: 24,
            min_freq_hz: 50.0,
            max_freq_hz: (sr * 0.45).max(100.0),
            smoothing_octaves: 0.0,
            ..Default::default()
        };

        let base: FdwAnalysis = analyze_impulse_response_fdw(&ir, sr, Some(direct_idx), &cfg).unwrap();
        let sc: FdwAnalysis = analyze_impulse_response_fdw(&scaled, sr, Some(direct_idx), &cfg).unwrap();

        prop_assert_eq!(base.direct_sound_sample, direct_idx);
        prop_assert_eq!(base.frequencies.len(), cfg.num_points);
        prop_assert_eq!(&base.direct_energy_ratio, &base.correction_depth);

        let expected_shift = 20.0 * f64::from(scale).log10();
        for i in 0..cfg.num_points {
            prop_assert!(base.frequencies[i] >= cfg.min_freq_hz - 1e-3);
            prop_assert!(base.frequencies[i] <= cfg.max_freq_hz + 1e-3);
            if i > 0 {
                prop_assert!(base.frequencies[i] > base.frequencies[i - 1]);
                prop_assert!(base.window_ms[i] <= base.window_ms[i - 1] + 0.5);
            }
            let r = base.direct_energy_ratio[i];
            prop_assert!(r.is_finite() && (0.0..=1.0).contains(&r));
            prop_assert!((sc.direct_energy_ratio[i] - r).abs() < 1e-4);

            let dm = f64::from(sc.magnitude_db[i] - base.magnitude_db[i]);
            let df = f64::from(sc.full_energy_db[i] - base.full_energy_db[i]);
            prop_assert!((dm - expected_shift).abs() < 1e-2, "mag shift {dm} vs {expected_shift}");
            prop_assert!((df - expected_shift).abs() < 1e-2, "full shift {df} vs {expected_shift}");
        }
    }

    /// WIENER COMPLEMENTARITY & SCALE INVARIANCE: `TonalTransientSeparator`
    /// masks stay in `[0, 1]`, sum to `1.0`, are scale-invariant over wide
    /// amplitude & exponent regimes, and `reset()` restores fresh state.
    #[test]
    fn tonal_transient_complementarity_scale_and_reset(
        num_bins in 1usize..48,
        time_k in 1usize..9,
        freq_k in 1usize..9,
        mask_power in 0.0_f32..80.0_f32,
        scale in 1e-6_f32..1e4_f32,
        frame in prop::collection::vec(0.01_f32..2.0_f32, 48),
    ) {
        let mags: Vec<f32> = frame[..num_bins].to_vec();
        let scaled: Vec<f32> = mags.iter().map(|&v| v * scale).collect();

        let mut sep1 = TonalTransientSeparator::new(num_bins, time_k, freq_k);
        let mut sep2 = TonalTransientSeparator::new(num_bins, time_k, freq_k);
        sep1.set_mask_power(mask_power);
        sep2.set_mask_power(mask_power);

        let mut mt1 = vec![0.0_f32; num_bins];
        let mut mr1 = vec![0.0_f32; num_bins];
        let mut mt2 = vec![0.0_f32; num_bins];
        let mut mr2 = vec![0.0_f32; num_bins];

        for _ in 0..3 {
            sep1.process(&mags, &mut mt1, &mut mr1);
            sep2.process(&scaled, &mut mt2, &mut mr2);
        }

        for b in 0..num_bins {
            prop_assert!(mt1[b].is_finite() && mr1[b].is_finite());
            prop_assert!((0.0..=1.0).contains(&mt1[b]) && (0.0..=1.0).contains(&mr1[b]));
            prop_assert!((mt1[b] + mr1[b] - 1.0).abs() < 1e-5);
            prop_assert!(
                (mt1[b] - mt2[b]).abs() < 1e-4 && (mr1[b] - mr2[b]).abs() < 1e-4,
                "scale variance at bin {b}: ({}, {}) vs ({}, {})",
                mt1[b], mr1[b], mt2[b], mr2[b]
            );
        }

        // Reset restores initial state.
        sep1.reset();
        let mut fresh = TonalTransientSeparator::new(num_bins, time_k, freq_k);
        fresh.set_mask_power(mask_power);
        sep1.process(&mags, &mut mt1, &mut mr1);
        fresh.process(&mags, &mut mt2, &mut mr2);
        prop_assert_eq!(mt1, mt2);
        prop_assert_eq!(mr1, mr2);
    }
}

#[test]
fn fdn_boundary_regimes_and_saturation() {
    // N = 0, 1, 2, large, extreme sample rates, non-finite inputs, denormals, huge 1e6.
    for n in [0usize, 1, 2, 3, 16, 128] {
        for sr in [8_000.0_f64, 44_100.0, 48_000.0, 192_000.0] {
            let mut fdn = Fdn::new(n, sr);
            assert!(fdn.is_feedback_matrix_unitary(1e-4));
            let (l, r) = fdn.process_stereo(0.0, 0.0);
            assert_eq!((l, r), (0.0, 0.0));
        }
    }

    // Extreme RT60, NaN damping, Inf size, non-positive sample rate must not panic or poison.
    let mut fdn = Fdn::new(8, 48_000);
    fdn.set_room_params(1000.0, f32::NAN, f32::INFINITY, 48_000);
    let (l0, r0) = fdn.process_stereo(1.0, 1.0);
    assert!(l0.is_finite() && r0.is_finite());

    fdn.set_room_params(0.0, 0.5, 0.0, -48_000.0);
    let (l1, r1) = fdn.process_stereo(1e-40, -1e-40);
    assert!(l1.is_finite() && r1.is_finite());

    // 1e6 drive must latch saturation and increment saturated_count.
    let mut hot = Fdn::new(8, 48_000);
    hot.set_room_params(1.0, 0.0, 0.1, 48_000);
    for _ in 0..512 {
        let (l, r) = hot.process_stereo(1e6, 1e6);
        assert!(l.is_finite() && r.is_finite() && l.abs() <= 4.0 && r.abs() <= 4.0);
    }
    assert!(hot.saturated());
    assert!(hot.saturated_count() > 0);
    hot.clear_saturation();
    assert!(!hot.saturated());
    assert_eq!(hot.saturated_count(), 0);
}

#[test]
fn fdw_boundary_regimes() {
    // N = 1, 2, zero IR, huge IR (1e20), extreme sample rates.
    for sr in [8_000.0_f32, 48_000.0, 192_000.0] {
        let cfg = FdwConfig {
            num_points: 8,
            min_freq_hz: 50.0,
            max_freq_hz: 2_000.0,
            smoothing_octaves: 1.0 / 6.0,
            ..Default::default()
        };
        for len in [1usize, 2, 16, 1024] {
            let zero = vec![0.0_f32; len];
            let res_z = analyze_impulse_response_fdw(&zero, sr, None, &cfg).unwrap();
            assert!(res_z.magnitude_db.iter().all(|v| v.is_finite()));
            assert!(res_z.direct_energy_ratio.iter().all(|&v| v == 0.0));

            let mut imp = vec![0.0_f32; len];
            imp[len / 2] = 1e20;
            let res_h = analyze_impulse_response_fdw(&imp, sr, None, &cfg).unwrap();
            assert_eq!(res_h.direct_sound_sample, len / 2);
            assert!(res_h.magnitude_db.iter().all(|v| v.is_finite()));
            assert!(res_h.full_energy_db.iter().all(|v| v.is_finite()));
            assert!(res_h.direct_energy_ratio.iter().all(|v| v.is_finite()));
        }
    }

    // Invalid configs must fail cleanly.
    let ir = vec![1.0_f32; 64];
    assert!(
        analyze_impulse_response_fdw(
            &ir,
            48_000.0,
            None,
            &FdwConfig {
                num_points: 0,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        analyze_impulse_response_fdw(
            &ir,
            48_000.0,
            None,
            &FdwConfig {
                max_window_ms: f32::INFINITY,
                ..Default::default()
            }
        )
        .is_err()
    );
}

#[test]
fn tonal_transient_boundary_regimes() {
    // N = 0, 1, 2, large, silence, denormals, mask_power = 0 / 1 / large / inf / NaN.
    let mut sep0 = TonalTransientSeparator::new(0, 0, 0);
    sep0.process(&[], &mut [], &mut []);
    sep0.reset();

    for n in [1usize, 2, 1025] {
        for power in [0.0_f32, 1.0, 2.0, 100.0, f32::INFINITY, f32::NAN] {
            let mut sep = TonalTransientSeparator::new(n, 4, 6);
            sep.set_mask_power(power);
            let mut mt = vec![0.0_f32; n];
            let mut mr = vec![0.0_f32; n];

            // Silence -> 0.5 / 0.5
            let silence = vec![0.0_f32; n];
            sep.process(&silence, &mut mt, &mut mr);
            assert!(mt.iter().all(|&v| (v - 0.5).abs() < 1e-6));
            assert!(mr.iter().all(|&v| (v - 0.5).abs() < 1e-6));

            // Denormals & negative/non-finite resilience
            let weird: Vec<f32> = (0..n)
                .map(|i| match i % 4 {
                    0 => 1e-40,
                    1 => -1.0,
                    2 => f32::NAN,
                    _ => 1.0,
                })
                .collect();
            sep.process(&weird, &mut mt, &mut mr);
            for b in 0..n {
                assert!(mt[b].is_finite() && mr[b].is_finite());
                assert!((mt[b] + mr[b] - 1.0).abs() < 1e-5);
            }
        }
    }
}
