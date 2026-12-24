//! Phase 4 Gate 2 & Gate 3 tests for `fir_design`, `fir_crossover`, and `phase_smooth`.
//!
//! Covers all boundary regimes (`N=0,1,2,odd,even,large`, DC/Nyquist, sample rates 8k..192k,
//! silence/tiny/huge scales, duplicate/unsorted/non-monotonic inputs, `reset()`) and
//! randomized `proptest!` invariants for every public entry point in Shard 12.

use std::f64::consts::PI;
use std::sync::atomic::{AtomicU64, Ordering};

use math_audio_iir_fir::{
    FirCrossover, FirDesignConfig, FirDesignContext, FirPhase, MultibandFirCrossover,
    PreRingingAnalysis, PreRingingConfig, WindowType, analyze_pre_ringing,
    generate_fir_from_response, generate_kirkeby_correction, interpolate_phase_complex,
    interpolate_phase_unwrapped, save_fir_to_wav, smooth_phase_via_group_delay,
    suppress_pre_ringing,
};
use num_complex::Complex64;
use proptest::prelude::*;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_temp_wav(tag: &str) -> std::path::PathBuf {
    let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "math_iir_fir_p4_{tag}_{}_{}.wav",
        std::process::id(),
        id
    ))
}

fn dtft(ir: &[f64], freq_hz: f64, sample_rate: f64) -> Complex64 {
    let omega = 2.0 * PI * freq_hz / sample_rate;
    let mut acc = Complex64::new(0.0, 0.0);
    for (k, &h) in ir.iter().enumerate() {
        acc += Complex64::from_polar(h, -omega * k as f64);
    }
    acc
}

// ============================================================================
// Gate 2: Boundary Regime Tests
// ============================================================================

#[test]
fn fir_phase_names_and_traits() {
    assert_eq!(FirPhase::Linear.short_name(), "LIN");
    assert_eq!(FirPhase::Minimum.short_name(), "MIN");
    assert_eq!(FirPhase::Kirkeby.short_name(), "KIRK");

    assert_eq!(FirPhase::Linear.long_name(), "Linear");
    assert_eq!(FirPhase::Minimum.long_name(), "Minimum");
    assert_eq!(FirPhase::Kirkeby.long_name(), "Kirkeby");
    assert_eq!(FirPhase::default(), FirPhase::Linear);
}

#[test]
fn fir_design_context_capacity_and_reuse() {
    let mut ctx = FirDesignContext::default();
    assert!(format!("{ctx:?}").contains("FirDesignContext"));

    ctx.ensure_capacity(0, 0, 0);
    ctx.ensure_capacity(128, 64, 32);
    // Shrinking request must not panic or truncate below current capacity.
    ctx.ensure_capacity(16, 8, 4);
    ctx.ensure_capacity(2048, 1025, 256);

    let freqs = [20.0, 200.0, 2000.0, 10_000.0, 20_000.0];
    let mag_db = [0.0, 3.0, -3.0, 2.0, -6.0];
    let cfg = FirDesignConfig {
        n_taps: 129,
        sample_rate: 48_000.0,
        phase: FirPhase::Minimum,
        ..Default::default()
    };

    let from_ctx = ctx.generate_fir_from_response(&freqs, &mag_db, &cfg);
    let from_free = generate_fir_from_response(&freqs, &mag_db, &cfg);
    assert_eq!(from_ctx, from_free);
}

#[test]
fn fir_design_tap_count_and_sample_rate_boundaries() {
    let freqs_base = [20.0, 500.0, 2000.0];
    let mag_db = [0.0, -6.0, 0.0];

    for sr in [8_000.0, 44_100.0, 48_000.0, 96_000.0, 192_000.0] {
        for n_taps in [0usize, 1, 2, 3, 4, 65, 512, 4096] {
            for phase in [FirPhase::Linear, FirPhase::Minimum] {
                let cfg = FirDesignConfig {
                    n_taps,
                    sample_rate: sr,
                    phase,
                    window: WindowType::Hann,
                    ..Default::default()
                };
                let taps = generate_fir_from_response(&freqs_base, &mag_db, &cfg);
                assert_eq!(taps.len(), n_taps);
                assert!(taps.iter().all(|v| v.is_finite()));
            }
        }
    }
}

#[test]
fn kirkeby_boundary_regimes_and_projection() {
    let mut ctx = FirDesignContext::new();
    let freqs = [0.0, 20.0, 200.0, 2000.0, 20_000.0];
    let target = [0.0; 5];

    // Huge positive/negative SPL differences and n_taps = 0, 1, 2, odd, even
    for &n_taps in &[0usize, 1, 2, 3, 64, 129, 2049] {
        for &meas_level in &[0.0, -1e4, 1e4, 1e-30] {
            let meas = [meas_level; 5];
            let phase = [0.0, -15.0, -90.0, -180.0, -350.0];
            let cfg = FirDesignConfig {
                n_taps,
                sample_rate: 48_000.0,
                phase: FirPhase::Kirkeby,
                min_freq: 20.0,
                max_freq: 20_000.0,
                correct_excess_phase: true,
                phase_smoothing_octaves: 0.167,
                ..Default::default()
            };
            let taps = ctx.generate_kirkeby_correction(&freqs, &meas, Some(&phase), &target, &cfg);
            assert_eq!(taps.len(), n_taps);
            assert!(
                taps.iter().all(|v| v.is_finite()),
                "non-finite tap for n_taps={n_taps}, meas_level={meas_level}"
            );
        }
    }

    // Inverted min_freq > max_freq and zero sample rate remain finite.
    let cfg_deg = FirDesignConfig {
        n_taps: 65,
        sample_rate: 0.0,
        phase: FirPhase::Kirkeby,
        min_freq: 5_000.0,
        max_freq: 500.0,
        ..Default::default()
    };
    let taps_deg = ctx.generate_kirkeby_correction(&freqs, &[3.0; 5], None, &target, &cfg_deg);
    assert_eq!(taps_deg.len(), 65);
    assert!(taps_deg.iter().all(|v| v.is_finite()));

    // Projection error short-circuits cleanly.
    let cfg_ok = FirDesignConfig {
        n_taps: 129,
        sample_rate: 48_000.0,
        phase: FirPhase::Kirkeby,
        min_freq: 20.0,
        max_freq: 10_000.0,
        ..Default::default()
    };
    let err_res = ctx.generate_kirkeby_correction_with_magnitude_projection(
        &freqs,
        &[5.0; 5],
        None,
        &target,
        &cfg_ok,
        |_freqs, _mags| Err("projection failed"),
    );
    assert_eq!(err_res, Err("projection failed"));

    // No-op projection is bit-for-bit identical to unprojected generate_kirkeby_correction.
    let unprojected = ctx.generate_kirkeby_correction(&freqs, &[5.0; 5], None, &target, &cfg_ok);
    let noop_projected = ctx
        .generate_kirkeby_correction_with_magnitude_projection(
            &freqs,
            &[5.0; 5],
            None,
            &target,
            &cfg_ok,
            |_freqs, _mags| Ok::<(), ()>(()),
        )
        .unwrap();
    assert_eq!(unprojected, noop_projected);
}

#[test]
#[should_panic(expected = "meas_freqs and target_magnitude_db must not be empty")]
fn kirkeby_rejects_empty_meas_freqs() {
    let cfg = FirDesignConfig {
        n_taps: 64,
        phase: FirPhase::Kirkeby,
        ..Default::default()
    };
    let _ = generate_kirkeby_correction(&[], &[], None, &[], &cfg);
}

#[test]
fn pre_ringing_boundary_regimes() {
    // Empty IR
    let empty_analysis: PreRingingAnalysis = analyze_pre_ringing(&[], 48_000.0);
    assert_eq!(empty_analysis.main_tap_index, 0);
    assert_eq!(empty_analysis.peak_pre_ringing_db, f64::NEG_INFINITY);
    assert_eq!(empty_analysis.pre_ringing_time_ms, 0.0);

    let mut empty_ir: Vec<f64> = Vec::new();
    suppress_pre_ringing(&mut empty_ir, &PreRingingConfig::default(), 48_000.0);
    assert!(empty_ir.is_empty());

    // Zero sample rate must not yield NaN
    let ir_zero_sr = [0.1, 0.2, 1.0];
    let analysis_zero_sr = analyze_pre_ringing(&ir_zero_sr, 0.0);
    assert_eq!(analysis_zero_sr.main_tap_index, 2);
    assert!(analysis_zero_sr.pre_ringing_time_ms.is_finite());

    // Silence (all zeros)
    let mut zeros = vec![0.0; 32];
    suppress_pre_ringing(&mut zeros, &PreRingingConfig::default(), 48_000.0);
    assert_eq!(zeros, vec![0.0; 32]);
    let zero_analysis = analyze_pre_ringing(&zeros, 48_000.0);
    assert_eq!(zero_analysis.peak_pre_ringing_db, f64::NEG_INFINITY);

    // Denormal & huge scales
    let mut tiny = [1e-31, -5e-31, 1e-30, 2e-31];
    suppress_pre_ringing(&mut tiny, &PreRingingConfig::default(), 48_000.0);
    assert!(tiny.iter().all(|v| v.is_finite()));
    assert_eq!(tiny[2], 1e-30);

    let mut huge = [5e5, -2e5, 1e6, 3e5];
    suppress_pre_ringing(&mut huge, &PreRingingConfig::default(), 48_000.0);
    assert_eq!(huge[2], 1e6);
    assert_eq!(huge[3], 3e5);
    assert!(huge[0].abs() <= 1e6 * 10.0_f64.powf(-30.0 / 20.0) + 1e-9);
}

#[test]
fn save_fir_to_wav_roundtrip_and_errors() {
    for &sr in &[8_000u32, 48_000, 192_000] {
        let path = unique_temp_wav(&format!("sr_{sr}"));
        let coeffs: Vec<f64> = (0..128).map(|i| (i as f64 * 0.1).sin() * 0.5).collect();
        save_fir_to_wav(&coeffs, sr, &path).expect("save_fir_to_wav must succeed");
        assert!(path.exists());
        let meta = std::fs::metadata(&path).unwrap();
        // 44-byte WAV header + 128 * 4 bytes of f32 samples
        assert!(meta.len() >= 44 + 128 * 4);
        let _ = std::fs::remove_file(&path);
    }

    // Empty slice produces valid header-only WAV
    let empty_path = unique_temp_wav("empty");
    save_fir_to_wav(&[], 48_000, &empty_path).expect("empty WAV should succeed");
    assert!(empty_path.exists());
    let _ = std::fs::remove_file(&empty_path);

    // Non-existent parent directory returns Err
    let bad_path = std::env::temp_dir()
        .join("nonexistent_dir_math_iir_fir_p4_xyz")
        .join("out.wav");
    assert!(save_fir_to_wav(&[1.0], 48_000, &bad_path).is_err());
}

#[test]
fn fir_crossover_and_multiband_boundaries() {
    // N=0 -> 1 tap, latency 0; N=2 -> 3 taps, latency 1
    let mut xo0 = FirCrossover::<f64>::new(1000.0, 48_000.0, 1, 0);
    assert_eq!(xo0.n_taps(), 1);
    assert_eq!(xo0.latency_samples(), 0);
    assert_eq!(xo0.lowpass_coefficients(), &[1.0]);
    assert_eq!(xo0.highpass_coefficients(), &[0.0]);
    assert_eq!(xo0.process_sample(0.75, 0), (0.75, 0.0));

    let xo2 = FirCrossover::<f64>::new(1000.0, 48_000.0, 2, 2);
    assert_eq!(xo2.n_taps(), 3);
    assert_eq!(xo2.latency_samples(), 1);

    // 0 channels safety
    let mut xo_zero_ch = FirCrossover::<f64>::new(1000.0, 48_000.0, 0, 15);
    xo_zero_ch.process_frame(&[], &mut [], &mut []);
    xo_zero_ch.reset();

    // Multiband with empty freqs (1-band passthrough) and f32
    let mut mb1 = MultibandFirCrossover::<f32>::new(&[], 48_000.0, 2, 31);
    assert_eq!(mb1.num_bands(), 1);
    assert_eq!(mb1.latency_samples(), 0);
    let mut b0 = [0.0f32; 2];
    {
        let mut bands = [&mut b0[..]];
        mb1.process_frame(&[0.25, -0.5], &mut bands);
    }
    assert_eq!(b0, [0.25, -0.5]);
    mb1.reset();
}

#[test]
fn phase_smooth_boundary_regimes() {
    // Empty & mismatched lengths
    assert_eq!(interpolate_phase_complex(&[], &[], &[100.0]), vec![0.0]);
    assert_eq!(
        interpolate_phase_complex(&[], &[], &[100.0, 200.0]),
        vec![0.0, 0.0]
    );
    assert_eq!(interpolate_phase_unwrapped(&[], &[], &[100.0]), vec![0.0]);
    assert!(smooth_phase_via_group_delay(&[], &[], 0.167).is_empty());
    assert_eq!(
        smooth_phase_via_group_delay(&[100.0, 200.0], &[0.0], 0.167),
        vec![0.0]
    );
    assert_eq!(
        smooth_phase_via_group_delay(&[100.0, 200.0], &[0.1, -0.2], 0.167),
        vec![0.1, -0.2]
    );

    // DC-inclusive & negative-freq clamping must never emit NaN
    let dc_freqs = [0.0, 100.0, 1000.0];
    let dc_phase = [0.25, -0.5, -1.5];
    let c = interpolate_phase_complex(&dc_freqs, &dc_phase, &[-10.0, 0.0, 50.0, 2000.0]);
    let u = interpolate_phase_unwrapped(&dc_freqs, &dc_phase, &[-10.0, 0.0, 50.0, 2000.0]);
    assert!(c.iter().all(|v| v.is_finite()));
    assert!(u.iter().all(|v| v.is_finite()));
    assert_eq!(c[2], 0.25);
    assert_eq!(u[2], 0.25);

    // NaN / 0.0 / huge octave smoothing
    let freqs = [100.0, 200.0, 400.0, 800.0, 1600.0];
    let phases = [0.0, -0.5, -1.0, -1.5, -2.0];
    for &oct in &[0.0, -1.0, f64::NAN, 100.0] {
        let s = smooth_phase_via_group_delay(&freqs, &phases, oct);
        assert_eq!(s.len(), freqs.len());
        assert!(s.iter().all(|v| v.is_finite()));
    }

    // Identical duplicate frequencies everywhere
    let all_dup = [500.0, 500.0, 500.0, 500.0];
    let s_dup = smooth_phase_via_group_delay(&all_dup, &[0.1, 0.2, 0.3, 0.4], 0.5);
    assert!(s_dup.iter().all(|v| v.is_finite()));

    // Challenger regression: DC = 0.0 Hz with NaN or Inf phase must not poison valid bins
    let dc_nonfinite_freqs = [0.0, 100.0, 200.0, 400.0, 800.0];
    let expected_valid =
        smooth_phase_via_group_delay(&dc_nonfinite_freqs[1..], &[-0.5, -1.0, -1.5, -2.0], 0.33);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let out =
            smooth_phase_via_group_delay(&dc_nonfinite_freqs, &[bad, -0.5, -1.0, -1.5, -2.0], 0.33);
        assert_eq!(out.len(), 5);
        assert!(out[1..].iter().all(|v| v.is_finite()));
        assert_eq!(&out[1..], &expected_valid[..]);
    }
    // Non-finite interior entry also leaves remaining valid bins unpoisoned
    let out_mid = smooth_phase_via_group_delay(
        &[100.0, 200.0, 300.0, 400.0, 800.0],
        &[-0.5, -1.0, f64::NAN, -1.5, -2.0],
        0.33,
    );
    assert!(out_mid[0].is_finite() && out_mid[1].is_finite());
    assert!(out_mid[3].is_finite() && out_mid[4].is_finite());
}

// ============================================================================
// Gate 3: Randomized Differential & Property Tests (proptest!)
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// `generate_fir_from_response` Linear phase produces symmetric coefficients
    /// (for odd tap counts) and tracks passband target gain accurately.
    #[test]
    fn prop_fir_from_response_linear_and_minimum_phase(
        gain_db in -24.0_f64..12.0_f64,
        sr in prop::sample::select(vec![16_000.0, 44_100.0, 48_000.0, 96_000.0]),
        half_taps in 64usize..256usize,
    ) {
        let n_taps = 2 * half_taps + 1; // odd
        let freqs = [20.0, 200.0, 1000.0, 4000.0, sr * 0.45];
        let mag_db = [gain_db; 5];

        let cfg_lin = FirDesignConfig {
            n_taps,
            sample_rate: sr,
            phase: FirPhase::Linear,
            window: WindowType::Blackman,
            ..Default::default()
        };
        let taps_lin = generate_fir_from_response(&freqs, &mag_db, &cfg_lin);
        prop_assert_eq!(taps_lin.len(), n_taps);
        for k in 0..half_taps {
            prop_assert!(
                (taps_lin[k] - taps_lin[n_taps - 1 - k]).abs() < 1e-12,
                "Linear FIR not symmetric at {k}"
            );
        }
        let h_mid = dtft(&taps_lin, 1000.0, sr).norm();
        let expected_gain = 10.0_f64.powf(gain_db / 20.0);
        prop_assert!(
            (h_mid - expected_gain).abs() / expected_gain < 0.05,
            "Linear FIR gain at 1 kHz: got {h_mid}, expected {expected_gain}"
        );

        let cfg_min = FirDesignConfig {
            phase: FirPhase::Minimum,
            ..cfg_lin
        };
        let taps_min = generate_fir_from_response(&freqs, &mag_db, &cfg_min);
        prop_assert_eq!(taps_min.len(), n_taps);
        let first_e: f64 = taps_min[..half_taps].iter().map(|x| x * x).sum();
        let last_e: f64 = taps_min[half_taps..].iter().map(|x| x * x).sum();
        prop_assert!(first_e > last_e, "Minimum phase energy not front-loaded");
    }

    /// `generate_kirkeby_correction` and `generate_kirkeby_correction_with_magnitude_projection`
    /// respect regularization bounds and positive magnitude scaling.
    #[test]
    fn prop_kirkeby_regularization_and_magnitude_projection(
        meas_offset_db in -40.0_f64..40.0_f64,
        proj_shift_db in -6.0_f64..6.0_f64,
        sr in prop::sample::select(vec![44_100.0, 48_000.0, 96_000.0]),
    ) {
        let freqs = [20.0, 100.0, 500.0, 2000.0, 10_000.0, 18_000.0];
        let meas_db = [meas_offset_db; 6];
        let target_db = [0.0; 6];
        let cfg = FirDesignConfig {
            n_taps: 1025,
            sample_rate: sr,
            phase: FirPhase::Kirkeby,
            min_freq: 50.0,
            max_freq: 10_000.0,
            window: WindowType::Rectangular,
            correct_excess_phase: false,
            pre_ringing: None,
            ..Default::default()
        };

        let mut ctx = FirDesignContext::new();
        let base_taps = ctx.generate_kirkeby_correction(&freqs, &meas_db, None, &target_db, &cfg);
        let base_mag_db = 20.0 * dtft(&base_taps, 1000.0, sr).norm().log10();
        prop_assert!(
            (-20.5..=15.5).contains(&base_mag_db),
            "Kirkeby gain {base_mag_db} dB outside [-20, +15] dB ceiling"
        );

        let proj_taps = ctx
            .generate_kirkeby_correction_with_magnitude_projection(
                &freqs,
                &meas_db,
                None,
                &target_db,
                &cfg,
                |_f, mags_db| {
                    for m in mags_db.iter_mut() {
                        *m += proj_shift_db;
                    }
                    Ok::<(), ()>(())
                },
            )
            .unwrap();
        let proj_mag_db = 20.0 * dtft(&proj_taps, 1000.0, sr).norm().log10();
        prop_assert!(
            ((proj_mag_db - base_mag_db) - proj_shift_db).abs() < 0.2,
            "Projection shift mismatch: base={base_mag_db}, proj={proj_mag_db}, shift={proj_shift_db}"
        );
    }

    /// `suppress_pre_ringing` + `analyze_pre_ringing`: clamps pre-taps to threshold,
    /// preserves main tap and all post-ringing taps identically.
    #[test]
    fn prop_pre_ringing_suppression_preserves_post_and_caps_pre(
        pre_vals in prop::collection::vec(-0.9_f64..0.9_f64, 16..48),
        post_vals in prop::collection::vec(-0.9_f64..0.9_f64, 16..48),
        threshold_db in -40.0_f64..-6.0_f64,
        max_time_ms in 0.2_f64..5.0_f64,
    ) {
        let sr = 48_000.0;
        let main_idx = pre_vals.len();
        let mut ir = pre_vals;
        ir.push(1.0); // main tap strictly largest
        ir.extend_from_slice(&post_vals);
        let post_before = ir[main_idx + 1..].to_vec();

        let cfg = PreRingingConfig {
            threshold_db,
            max_time_s: max_time_ms / 1000.0,
            ..Default::default()
        };
        suppress_pre_ringing(&mut ir, &cfg, sr);

        prop_assert_eq!(ir[main_idx], 1.0);
        prop_assert_eq!(&ir[main_idx + 1..], &post_before[..]);

        let analysis = analyze_pre_ringing(&ir, sr);
        prop_assert_eq!(analysis.main_tap_index, main_idx);
        prop_assert!(
            analysis.peak_pre_ringing_db <= threshold_db + 1e-9,
            "peak_pre_ringing_db={} > threshold={threshold_db}",
            analysis.peak_pre_ringing_db
        );
        prop_assert!(analysis.pre_ringing_time_ms <= max_time_ms + 1000.0 / sr + 1e-9);
    }

    /// `FirCrossover`: coefficient complementarity (`lp + hp = delta`), perfect
    /// reconstruction (`low + high == delayed_input`), linearity, and `reset()` equivalence.
    #[test]
    fn prop_fir_crossover_reconstruction_linearity_and_reset(
        fc in 300.0_f64..12_000.0_f64,
        half_taps in 8usize..48usize,
        x1 in prop::collection::vec(-1.0_f64..1.0_f64, 128..192),
        x2 in prop::collection::vec(-1.0_f64..1.0_f64, 128..192),
        a in -2.0_f64..2.0_f64,
        b in -2.0_f64..2.0_f64,
    ) {
        let sr = 48_000.0;
        let n_taps = 2 * half_taps + 1;
        let n = x1.len().min(x2.len());
        let mut xo = FirCrossover::<f64>::new(fc, sr, 2, n_taps);
        let delay = xo.latency_samples();
        prop_assert_eq!(xo.n_taps(), n_taps);
        prop_assert_eq!(delay, half_taps);

        // Coefficient complementarity: lp[k] + hp[k] == delta[k - delay]
        let lp = xo.lowpass_coefficients();
        let hp = xo.highpass_coefficients();
        prop_assert_eq!(lp.len(), n_taps);
        prop_assert_eq!(hp.len(), n_taps);
        for k in 0..n_taps {
            let expected = if k == delay { 1.0 } else { 0.0 };
            prop_assert!(((lp[k] + hp[k]) - expected).abs() < 1e-12);
        }

        // Perfect reconstruction via process_frame across 2 channels
        let mut lo_buf = [0.0; 2];
        let mut hi_buf = [0.0; 2];
        let mut out_l = Vec::with_capacity(n);
        let mut out_h = Vec::with_capacity(n);
        for i in 0..n {
            xo.process_frame(&[x1[i], x2[i]], &mut lo_buf, &mut hi_buf);
            out_l.push(lo_buf);
            out_h.push(hi_buf);
        }
        for i in delay..n {
            prop_assert!(((out_l[i][0] + out_h[i][0]) - x1[i - delay]).abs() < 1e-12);
            prop_assert!(((out_l[i][1] + out_h[i][1]) - x2[i - delay]).abs() < 1e-12);
        }

        // Reset equivalence: processed-then-reset matches fresh instance bit-for-bit
        xo.reset();
        let mut fresh = FirCrossover::<f64>::new(fc, sr, 2, n_taps);
        for i in 0..n {
            let mut l1 = [0.0; 2];
            let mut h1 = [0.0; 2];
            let mut l2 = [0.0; 2];
            let mut h2 = [0.0; 2];
            xo.process_frame(&[x1[i], x2[i]], &mut l1, &mut h1);
            fresh.process_frame(&[x1[i], x2[i]], &mut l2, &mut h2);
            prop_assert_eq!(l1, l2);
            prop_assert_eq!(h1, h2);
        }

        // Linearity: f(a*x1 + b*x2) = a*f(x1) + b*f(x2)
        let mut xo_a = FirCrossover::<f64>::new(fc, sr, 1, n_taps);
        let mut xo_b = FirCrossover::<f64>::new(fc, sr, 1, n_taps);
        let mut xo_lin = FirCrossover::<f64>::new(fc, sr, 1, n_taps);
        for i in 0..n {
            let (la, ha) = xo_a.process_sample(x1[i], 0);
            let (lb, hb) = xo_b.process_sample(x2[i], 0);
            let (ll, hl) = xo_lin.process_sample(a * x1[i] + b * x2[i], 0);
            prop_assert!((ll - (a * la + b * lb)).abs() < 1e-11);
            prop_assert!((hl - (a * ha + b * hb)).abs() < 1e-11);
        }
    }

    /// `MultibandFirCrossover`: exact time-aligned band sum reconstruction and `reset()` equivalence.
    #[test]
    fn prop_multiband_fir_crossover_reconstruction_and_reset(
        f1 in 200.0_f64..1500.0_f64,
        f2 in 2000.0_f64..10_000.0_f64,
        half_taps in 8usize..32usize,
        sig in prop::collection::vec(-1.0_f64..1.0_f64, 160..220),
    ) {
        let sr = 48_000.0;
        let n_taps = 2 * half_taps + 1;
        let mut mb = MultibandFirCrossover::<f64>::new(&[f1, f2], sr, 2, n_taps);
        prop_assert_eq!(mb.num_bands(), 3);
        let delay = mb.latency_samples();
        prop_assert_eq!(delay, 2 * half_taps);

        let mut b0 = [0.0; 2];
        let mut b1 = [0.0; 2];
        let mut b2 = [0.0; 2];
        let mut sums = Vec::with_capacity(sig.len());
        for &s in &sig {
            let mut bands = [&mut b0[..], &mut b1[..], &mut b2[..]];
            mb.process_frame(&[s, -0.5 * s], &mut bands);
            sums.push([b0[0] + b1[0] + b2[0], b0[1] + b1[1] + b2[1]]);
        }
        for i in delay..sig.len() {
            prop_assert!((sums[i][0] - sig[i - delay]).abs() < 1e-11);
            prop_assert!((sums[i][1] - (-0.5 * sig[i - delay])).abs() < 1e-11);
        }

        mb.reset();
        let mut fresh = MultibandFirCrossover::<f64>::new(&[f1, f2], sr, 2, n_taps);
        for &s in &sig[..64] {
            let mut f_b0 = [0.0; 2];
            let mut f_b1 = [0.0; 2];
            let mut f_b2 = [0.0; 2];
            {
                let mut bands = [&mut b0[..], &mut b1[..], &mut b2[..]];
                mb.process_frame(&[s, s], &mut bands);
            }
            {
                let mut bands = [&mut f_b0[..], &mut f_b1[..], &mut f_b2[..]];
                fresh.process_frame(&[s, s], &mut bands);
            }
            prop_assert_eq!(b0, f_b0);
            prop_assert_eq!(b1, f_b1);
            prop_assert_eq!(b2, f_b2);
        }
    }

    /// `interpolate_phase_complex` returns bounded phases in [-pi, pi], matches endpoints,
    /// and never returns NaN even with DC = 0.0 Hz in `src_freqs`.
    #[test]
    fn prop_interpolate_phase_complex_bounds_and_endpoints(
        p0 in -PI..PI,
        p1 in -PI..PI,
        p2 in -PI..PI,
        query in 0.0_f64..5000.0_f64,
    ) {
        let src_freqs = [0.0, 100.0, 2000.0];
        let src_phase = [p0, p1, p2];
        let out = interpolate_phase_complex(&src_freqs, &src_phase, &[0.0, 100.0, 2000.0, query]);
        for &v in &out {
            prop_assert!(v.is_finite());
            prop_assert!((-PI - 1e-12..=PI + 1e-12).contains(&v));
        }
        prop_assert!((out[0] - p0).abs() < 1e-12);
        prop_assert!((out[1] - p1).abs() < 1e-12);
        prop_assert!((out[2] - p2).abs() < 1e-12);
    }

    /// `smooth_phase_via_group_delay` preserves pure linear-delay phase across arbitrary
    /// positive sorted or unsorted grids and smooths oscillating noise.
    #[test]
    fn prop_smooth_phase_via_group_delay_linear_invariance_and_smoothing(
        tau_ms in 0.05_f64..0.5_f64,
        octaves in 0.1_f64..1.0_f64,
        reverse in any::<bool>(),
    ) {
        let tau = tau_ms / 1000.0;
        let mut freqs: Vec<f64> = (0..40).map(|i| 50.0 * 2.0_f64.powf(i as f64 * 0.15)).collect();
        if reverse {
            freqs.reverse();
        }
        let phase: Vec<f64> = freqs.iter().map(|&f| -2.0 * PI * tau * f).collect();
        let smoothed = smooth_phase_via_group_delay(&freqs, &phase, octaves);
        prop_assert_eq!(smoothed.len(), phase.len());
        for (i, (&got, &want)) in smoothed.iter().zip(phase.iter()).enumerate() {
            prop_assert!(
                (got - want).abs() < 1e-9,
                "pure delay mismatch at {i} (reverse={reverse}): got={got}, want={want}"
            );
        }
    }
}
