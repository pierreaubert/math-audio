//! Phase 4 Gate 2 & Gate 3 tests for `math-dsp` Shard 3 (`dsp_analysis_measurement`).
//!
//! Covers all 20 public entry points:
//! - `analyze_ess_recording`, `analyze_ess_recording_with_lag`, `analyze_log_sweep_recording`
//! - `assess_measurement_quality`, `assess_measurement_quality_from_silence`
//! - `average_complex_responses`, `average_deconvolved_sweeps`,
//!   `average_ess_recordings`, `average_ess_recordings_with_lags`
//! - `deconvolve_mls`, `deconvolve_mls_to_ir`
//! - `effective_sweep_duration_seconds`, `extract_log_sweep_harmonic_impulse_responses`,
//!   `compute_h1_transfer_response`, `detect_clipping`, `fit_linear_phase_delay_seconds`,
//!   `estimate_clock_drift`, `correct_clock_drift`
//! - `estimate_sweep_lag_with_confidence`
//! - `capture_band_snr`

use math_audio_dsp::analysis::{
    ClockDriftEstimate, LagEstimate, MeasurementQualityConfig, analyze_ess_recording,
    analyze_ess_recording_with_lag, analyze_log_sweep_recording, assess_measurement_quality,
    assess_measurement_quality_from_silence, average_complex_responses, average_deconvolved_sweeps,
    average_ess_recordings, average_ess_recordings_with_lags, capture_band_snr,
    compute_h1_transfer_response, correct_clock_drift, deconvolve_mls, deconvolve_mls_to_ir,
    detect_clipping, effective_sweep_duration_seconds, estimate_clock_drift,
    estimate_sweep_lag_with_confidence, extract_log_sweep_harmonic_impulse_responses,
    fit_linear_phase_delay_seconds,
};
use math_audio_dsp::signals::{
    apply_fade_in, apply_fade_out, gen_log_sweep, gen_mls, prepare_signal_for_playback,
    try_gen_log_sweep,
};
use proptest::prelude::*;
use rustfft::num_complex::Complex;
use std::f32::consts::PI;

fn valid_lag(lag_samples: isize) -> LagEstimate {
    LagEstimate {
        lag_samples,
        normalized_peak: 1.0,
        peak_to_sidelobe_db: f32::INFINITY,
        confidence: 1.0,
    }
}

fn make_ess(rate: u32, low: f32, high: f32, dur: f32) -> Vec<f32> {
    prepare_signal_for_playback(gen_log_sweep(low, high, 0.5, rate, dur), rate, 5.0, 50.0)
}

fn timing_chirp(rate: u32) -> Vec<f32> {
    let mut chirp = try_gen_log_sweep(2000.0, 8000.0, 0.5, rate, 0.08).unwrap();
    let fade = (f64::from(rate) * 0.005).round() as usize;
    apply_fade_in(&mut chirp, fade);
    apply_fade_out(&mut chirp, fade);
    chirp
}

fn linear_resample(input: &[f32], scale: f64, out_len: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; out_len];
    let max_idx = (input.len().saturating_sub(1)) as f64;
    for (i, dst) in out.iter_mut().enumerate() {
        let src = i as f64 * scale;
        if (0.0..=max_idx).contains(&src) {
            let left = src.floor() as usize;
            let right = (left + 1).min(input.len() - 1);
            let frac = (src - left as f64) as f32;
            *dst = input[left] + frac * (input[right] - input[left]);
        }
    }
    out
}

// ============================================================================
// Gate 2: Boundary Regimes
// ============================================================================

#[test]
fn gate2_ess_analysis_and_sweep_lag_boundaries() {
    let lag0 = valid_lag(0);

    // N=0, N=1, N=2, sr=0, recording shorter than reference, NaN/Inf
    assert!(analyze_ess_recording(&[], &[1.0], 48_000, (20.0, 20_000.0)).is_err());
    assert!(analyze_ess_recording(&[1.0], &[], 48_000, (20.0, 20_000.0)).is_err());
    assert!(analyze_ess_recording(&[1.0], &[1.0], 0, (20.0, 20_000.0)).is_err());
    assert!(
        analyze_ess_recording_with_lag(&[1.0], &[1.0], 48_000, (20.0, 20_000.0), lag0).is_err()
    );
    assert!(
        analyze_ess_recording_with_lag(&[1.0], &[1.0, 2.0], 48_000, (20.0, 20_000.0), lag0)
            .is_err()
    );
    assert!(
        analyze_ess_recording_with_lag(
            &[1.0, 0.5],
            &[1.0, 0.5],
            48_000,
            (20.0, 20_000.0),
            valid_lag(-1),
        )
        .is_err()
    );
    assert!(
        analyze_ess_recording_with_lag(
            &[1.0, 0.5, 0.1],
            &[1.0, 0.5],
            48_000,
            (20.0, 20_000.0),
            valid_lag(3),
        )
        .is_err()
    );
    assert!(
        analyze_ess_recording_with_lag(
            &[1.0, 0.5, 0.1],
            &[1.0, 0.5],
            48_000,
            (20.0, 20_000.0),
            valid_lag(2),
        )
        .is_err()
    );
    assert!(
        analyze_ess_recording_with_lag(
            &[1.0, f32::NAN],
            &[1.0, 0.5],
            48_000,
            (20.0, 20_000.0),
            lag0,
        )
        .is_err()
    );
    assert!(
        analyze_ess_recording_with_lag(
            &[1.0, 0.5],
            &[1.0, 0.5],
            48_000,
            (20.0, 20_000.0),
            LagEstimate {
                lag_samples: 0,
                normalized_peak: 1.0,
                peak_to_sidelobe_db: f32::NEG_INFINITY,
                confidence: 1.0,
            },
        )
        .is_err()
    );

    // N=2 valid minimal path
    let n2 =
        analyze_ess_recording_with_lag(&[1.0, -1.0], &[1.0, -1.0], 48_000, (20.0, 20_000.0), lag0)
            .unwrap();
    assert_eq!(n2.impulse_response.len(), 2);
    assert!(n2.impulse_response.iter().all(|v| v.is_finite()));
    assert!(n2.thd_percent.iter().all(|v| v.is_finite()));

    // Invalid sweep_range
    let sweep = make_ess(48_000, 20.0, 20_000.0, 0.1);
    assert!(analyze_ess_recording(&sweep, &sweep, 48_000, (0.0, 20_000.0)).is_err());
    assert!(analyze_ess_recording(&sweep, &sweep, 48_000, (1000.0, 500.0)).is_err());
    assert!(analyze_ess_recording(&sweep, &sweep, 48_000, (f32::NAN, 20_000.0)).is_err());

    // Silence rejected
    let silence = vec![0.0_f32; sweep.len()];
    assert!(analyze_ess_recording(&silence, &sweep, 48_000, (20.0, 20_000.0)).is_err());
    assert!(estimate_sweep_lag_with_confidence(&sweep, &silence, 48_000).is_err());
    assert!(estimate_sweep_lag_with_confidence(&silence, &sweep, 48_000).is_err());
    assert!(estimate_sweep_lag_with_confidence(&[1.0], &[1.0], 48_000).is_err());
    let lag_n2 = estimate_sweep_lag_with_confidence(&[1.0, -1.0], &[1.0, -1.0], 48_000).unwrap();
    assert_eq!(lag_n2.lag_samples, 0);

    // Sample rates 8k..192k + zero lag + large positive lag + denormal/tiny/huge scales
    for sr in [8_000_u32, 44_100, 48_000, 96_000, 192_000] {
        let hi = (sr as f32 * 0.4).min(20_000.0);
        let reference = make_ess(sr, 20.0, hi, 0.1);
        let res0 = analyze_log_sweep_recording(&reference, &reference, sr, (20.0, hi)).unwrap();
        assert_eq!(res0.lag.lag_samples, 0, "sr={sr}");

        let large_lag = (sr as usize) / 2;
        let mut delayed = vec![0.0_f32; large_lag + reference.len() + 256];
        delayed[large_lag..large_lag + reference.len()].copy_from_slice(&reference);
        let res_lag = analyze_ess_recording(&delayed, &reference, sr, (20.0, hi)).unwrap();
        assert!((res_lag.lag.lag_samples - large_lag as isize).abs() <= 1);
    }

    // Denormal (1e-30), tiny (1e-7), huge (1e6) scales
    let ref_base = make_ess(48_000, 100.0, 10_000.0, 0.1);
    let delay = 250_usize;
    for scale in [1e-30_f32, 1e-7, 1.0, 1e6] {
        let r_scaled: Vec<f32> = ref_base.iter().map(|&v| v * scale).collect();
        let mut rec_scaled = vec![0.0_f32; delay + ref_base.len() + 256];
        for (i, &v) in r_scaled.iter().enumerate() {
            rec_scaled[delay + i] = v * 0.5;
        }
        let lag = estimate_sweep_lag_with_confidence(&r_scaled, &rec_scaled, 48_000).unwrap();
        assert_eq!(lag.lag_samples, delay as isize, "scale={scale}");
        let ess = analyze_ess_recording(&rec_scaled, &r_scaled, 48_000, (100.0, 10_000.0)).unwrap();
        assert_eq!(ess.lag.lag_samples, delay as isize, "scale={scale}");
        assert!(ess.impulse_response.iter().all(|v| v.is_finite()));
    }

    // Negative lag in estimate_sweep_lag_with_confidence when reference has leading silence
    let mut padded_ref = vec![0.0_f32; 2000];
    padded_ref.extend_from_slice(&ref_base);
    let mut shifted_rec = vec![0.0_f32; ref_base.len() + 2500];
    shifted_rec[1200..1200 + ref_base.len()].copy_from_slice(&ref_base);
    let neg_lag = estimate_sweep_lag_with_confidence(&padded_ref, &shifted_rec, 48_000).unwrap();
    assert_eq!(neg_lag.lag_samples, -800);
    // analyze_ess_recording_with_lag refuses negative lag honestly
    assert!(
        analyze_ess_recording_with_lag(
            &shifted_rec,
            &padded_ref,
            48_000,
            (100.0, 10_000.0),
            neg_lag,
        )
        .is_err()
    );
}

#[test]
fn gate2_averaging_and_mls_boundaries() {
    // average_complex_responses boundaries
    assert!(average_complex_responses(&[]).is_err());
    assert!(average_complex_responses(&[vec![Complex::new(1.0, 0.0)], vec![]]).is_err());
    assert!(average_complex_responses(&[vec![Complex::new(f32::NAN, 0.0)]]).is_err());
    assert_eq!(
        average_complex_responses(&[vec![], vec![]]).unwrap(),
        vec![]
    );

    // Huge 1e38 scale must not overflow intermediate sum in average_complex_responses
    let huge = vec![Complex::new(1e38_f32, -1e38_f32); 4];
    let avg_huge =
        average_complex_responses(&[huge.clone(), huge.clone(), huge.clone(), huge]).unwrap();
    assert!(
        avg_huge
            .iter()
            .all(|c| c.re.is_finite() && c.im.is_finite())
    );
    assert!((avg_huge[0].re - 1e38).abs() / 1e38 < 1e-5);

    // average_deconvolved_sweeps boundaries: N=1, N=2, bins=0, tiny/huge outliers
    assert!(average_deconvolved_sweeps(&[]).is_err());
    let single = vec![Complex::new(1.0_f32, -0.5); 8];
    let r1 = average_deconvolved_sweeps(std::slice::from_ref(&single)).unwrap();
    assert_eq!(r1.accepted_indices, vec![0]);
    assert!(r1.rejected_indices.is_empty());
    assert!(r1.coherence.is_empty());

    let r0 = average_deconvolved_sweeps(&[vec![], vec![], vec![], vec![]]).unwrap();
    assert_eq!(r0.accepted_indices, vec![0, 1, 2, 3]);
    assert!(r0.response.is_empty());

    for scale in [1e-20_f32, 1.0, 1e20] {
        let good = vec![Complex::new(scale, 0.0); 4];
        let bad = vec![Complex::new(scale * 20.0, 0.0); 4];
        let avg = average_deconvolved_sweeps(&[
            good.clone(),
            good.clone(),
            good.clone(),
            good.clone(),
            bad,
        ])
        .unwrap();
        assert_eq!(avg.accepted_indices, vec![0, 1, 2, 3], "scale={scale}");
        assert_eq!(avg.rejected_indices, vec![4], "scale={scale}");
        assert_eq!(avg.coherence.len(), 4);
    }

    // average_ess_recordings / average_ess_recordings_with_lags boundaries
    let reference = make_ess(48_000, 100.0, 8_000.0, 0.08);
    assert!(average_ess_recordings(&[], &reference, 48_000).is_err());
    assert!(average_ess_recordings(std::slice::from_ref(&reference), &[], 48_000).is_err());
    assert!(average_ess_recordings(std::slice::from_ref(&reference), &reference, 0).is_err());
    assert!(
        average_ess_recordings_with_lags(
            std::slice::from_ref(&reference),
            &reference,
            48_000,
            &[],
        )
        .is_err()
    );
    assert!(
        average_ess_recordings_with_lags(
            std::slice::from_ref(&reference),
            &reference,
            48_000,
            &[valid_lag(-1)],
        )
        .is_err()
    );
    assert!(
        average_ess_recordings_with_lags(
            std::slice::from_ref(&reference),
            &reference,
            48_000,
            &[valid_lag(reference.len() as isize)],
        )
        .is_err()
    );

    // 1 sweep vs multiple sweeps with unequal tail lengths
    let single_ess =
        average_ess_recordings(std::slice::from_ref(&reference), &reference, 48_000).unwrap();
    assert_eq!(single_ess.averaged.accepted_indices, vec![0]);
    assert!(single_ess.averaged.coherence.is_empty());

    let mut rec_long = vec![0.0_f32; 50 + reference.len() + 500];
    rec_long[50..50 + reference.len()].copy_from_slice(&reference);
    let mut rec_short = vec![0.0_f32; 10 + reference.len() + 100];
    rec_short[10..10 + reference.len()].copy_from_slice(&reference);
    let multi = average_ess_recordings(
        &[
            rec_long.clone(),
            rec_short.clone(),
            rec_long.clone(),
            rec_short,
        ],
        &reference,
        48_000,
    )
    .unwrap();
    assert_eq!(multi.averaged.accepted_indices, vec![0, 1, 2, 3]);
    assert_eq!(
        multi.averaged.coherence.len(),
        multi.averaged.response.len()
    );

    // deconvolve_mls / deconvolve_mls_to_ir boundaries
    assert!(deconvolve_mls(&[], &[]).is_err());
    assert!(deconvolve_mls(&[1.0], &[1.0, -1.0]).is_err());
    assert!(deconvolve_mls(&[f32::NAN], &[1.0]).is_err());
    assert!(deconvolve_mls(&[1.0], &[f32::INFINITY]).is_err());
    // N=1 degenerate MLS
    let ir1 = deconvolve_mls_to_ir(&[0.5, 99.0], &[0.5]).unwrap();
    assert_eq!(ir1.len(), 1);
    assert!((ir1[0] - 1.0).abs() < 1e-6);
    // All-zero MLS must yield finite zero IR without NaN
    let ir_zero = deconvolve_mls_to_ir(&[1.0, 2.0, 3.0], &[0.0, 0.0, 0.0]).unwrap();
    assert_eq!(ir_zero, vec![0.0, 0.0, 0.0]);
    // Order edges: m=2 (len 3) and m=16 (len 65535)
    for order in [2_u8, 16] {
        let mls = gen_mls(order, 0.5);
        let n = mls.len();
        let ir = deconvolve_mls(&mls, &mls).unwrap();
        assert_eq!(ir.len(), n);
        assert!((ir[0] - 1.0).abs() < 1e-4, "order={order}: {}", ir[0]);
        let dc_sum: f64 = ir.iter().map(|&v| f64::from(v)).sum();
        assert!((dc_sum - 1.0).abs() < 1e-4, "order={order}: dc={dc_sum}");
    }
}

#[test]
fn gate2_quality_clipping_and_band_snr_boundaries() {
    // detect_clipping boundaries
    let empty_clip = detect_clipping(&[]);
    assert_eq!(empty_clip.total_samples, 0);
    assert_eq!(empty_clip.fraction, 0.0);

    let edge_clip = detect_clipping(&[0.9989, 0.999, -0.999, f32::NAN, f32::INFINITY]);
    assert_eq!(edge_clip.total_samples, 5);
    assert_eq!(edge_clip.non_finite_samples, 2);
    assert_eq!(edge_clip.clipped_samples, 4);

    // assess_measurement_quality boundaries
    let lag_ok = valid_lag(0);
    let empty_report = assess_measurement_quality(
        &[],
        &lag_ok,
        None,
        None,
        None,
        MeasurementQualityConfig::default(),
    );
    assert!(!empty_report.trustworthy);
    assert_eq!(empty_report.score, 0.0);

    let bad_cfg = MeasurementQualityConfig {
        minimum_median_snr_db: 0.0,
        ..MeasurementQualityConfig::default()
    };
    let cfg_report = assess_measurement_quality(&[0.1, 0.2], &lag_ok, None, None, None, bad_cfg);
    assert!(!cfg_report.trustworthy);
    assert_eq!(cfg_report.score, 0.0);

    let bad_lag = LagEstimate {
        lag_samples: 0,
        normalized_peak: 1.0,
        peak_to_sidelobe_db: f32::NEG_INFINITY,
        confidence: 1.0,
    };
    let lag_report = assess_measurement_quality(
        &[0.1, 0.2],
        &bad_lag,
        None,
        None,
        None,
        MeasurementQualityConfig::default(),
    );
    assert!(!lag_report.trustworthy);
    assert_eq!(lag_report.score, 0.0);

    let edge_metrics = assess_measurement_quality(
        &[0.1, 0.2],
        &lag_ok,
        Some(&[0.9, f32::NAN, 1.5]),
        Some(&[-10.0, -10.0]),
        Some(&[-30.0]),
        MeasurementQualityConfig::default(),
    );
    assert!(!edge_metrics.trustworthy);

    // assess_measurement_quality_from_silence with short (<2) silence vs valid silence
    let short_silence = assess_measurement_quality_from_silence(
        &[0.1, 0.2],
        &lag_ok,
        Some(&[0.9]),
        Some(&[-10.0]),
        &[0.0],
        48_000,
        MeasurementQualityConfig::default(),
    );
    assert!(!short_silence.trustworthy);

    let silence = vec![1e-4_f32; 512];
    let spec_len = 512 / 2 + 1;
    let good_from_silence = assess_measurement_quality_from_silence(
        &[0.1; 512],
        &lag_ok,
        Some(&vec![0.95_f32; spec_len]),
        Some(&vec![0.0_f32; spec_len]),
        &silence,
        48_000,
        MeasurementQualityConfig::default(),
    );
    assert!(good_from_silence.trustworthy);
    assert!(good_from_silence.quality_data_complete);

    // capture_band_snr boundaries
    let sig512: Vec<f32> = (0..512)
        .map(|i| 0.1 * (2.0 * PI * 1000.0 * i as f32 / 48_000.0).sin())
        .collect();
    let quiet512 = vec![0.001_f32; 512];
    assert!(capture_band_snr(&sig512[..511], &quiet512, 48_000, &[]).is_err());
    assert!(capture_band_snr(&sig512, &quiet512[..511], 48_000, &[]).is_err());
    assert!(capture_band_snr(&sig512, &quiet512, 0, &[]).is_err());
    assert!(capture_band_snr(&sig512, &quiet512, 48_000, &[(-1.0, 100.0)]).is_err());
    assert!(capture_band_snr(&sig512, &quiet512, 48_000, &[(100.0, 100.0)]).is_err());
    assert!(capture_band_snr(&sig512, &quiet512, 48_000, &[(100.0, 24_001.0)]).is_err());
    assert!(capture_band_snr(&sig512, &quiet512, 48_000, &[(f64::NAN, 100.0)]).is_err());

    // Exact N=512 across sample rates 8k..192k + denormal/huge scales
    for sr in [8_000_u32, 44_100, 48_000, 96_000, 192_000] {
        let nyq = f64::from(sr) / 2.0;
        let tone_f = (sr as f32) / 16.0;
        let s: Vec<f32> = (0..1024)
            .map(|i| 0.2 * (2.0 * PI * tone_f * i as f32 / sr as f32).sin())
            .collect();
        let q: Vec<f32> = (0..1024)
            .map(|i| 0.02 * (2.0 * PI * tone_f * i as f32 / sr as f32).sin())
            .collect();
        let res = capture_band_snr(&s, &q, sr, &[(0.0, nyq)]).unwrap();
        let snr = res[0].snr_db.unwrap();
        assert!(
            (snr - 10.0 * 99.0_f64.log10()).abs() < 0.05,
            "sr={sr}: {snr}"
        );
    }
    for scale in [1e-30_f32, 1e6] {
        let s: Vec<f32> = sig512.iter().map(|&v| v * scale).collect();
        let q: Vec<f32> = sig512.iter().map(|&v| v * scale * 0.1).collect();
        let res = capture_band_snr(&s, &q, 48_000, &[(500.0, 2000.0)]).unwrap();
        let snr = res[0].snr_db.unwrap();
        assert!(
            (snr - 10.0 * 99.0_f64.log10()).abs() < 0.05,
            "scale={scale}"
        );
    }
}

#[test]
fn gate2_misc_harmonics_h1_phase_and_clock_drift_boundaries() {
    // effective_sweep_duration_seconds
    assert_eq!(effective_sweep_duration_seconds(&[], 48_000), None);
    assert_eq!(effective_sweep_duration_seconds(&[1.0], 0), None);
    assert_eq!(effective_sweep_duration_seconds(&[0.0; 16], 48_000), None);
    assert_eq!(
        effective_sweep_duration_seconds(&[1.0, f32::INFINITY], 48_000),
        None
    );
    assert_eq!(
        effective_sweep_duration_seconds(&[0.0, 1e-30, 1e-30, 0.0], 48_000),
        Some(2.0 / 48_000.0)
    );

    // extract_log_sweep_harmonic_impulse_responses
    assert!(
        extract_log_sweep_harmonic_impulse_responses(&[], 48_000.0, 20.0, 20_000.0, 1.0).is_err()
    );
    assert!(
        extract_log_sweep_harmonic_impulse_responses(
            &[1.0, f32::NAN],
            48_000.0,
            20.0,
            20_000.0,
            1.0
        )
        .is_err()
    );
    assert!(
        extract_log_sweep_harmonic_impulse_responses(&[1.0, 0.0], 0.0, 20.0, 20_000.0, 1.0)
            .is_err()
    );
    assert!(
        extract_log_sweep_harmonic_impulse_responses(&[1.0, 0.0], 48_000.0, 100.0, 50.0, 1.0)
            .is_err()
    );
    assert!(
        extract_log_sweep_harmonic_impulse_responses(&[1.0, 0.0], 48_000.0, 20.0, 20_000.0, 0.0)
            .is_err()
    );
    for n in [1_usize, 2, 16] {
        let mut ir = vec![0.0_f32; n];
        ir[0] = 1.0;
        let hs = extract_log_sweep_harmonic_impulse_responses(&ir, 48_000.0, 20.0, 20_000.0, 1.0)
            .unwrap();
        assert_eq!(hs.len(), 4);
        assert!(
            hs.iter()
                .all(|h| h.len() == n && h.iter().all(|v| v.is_finite()))
        );
    }

    // compute_h1_transfer_response
    assert!(compute_h1_transfer_response(&[], &[]).is_err());
    assert!(compute_h1_transfer_response(&[vec![Complex::new(1.0, 0.0)]], &[]).is_err());
    assert!(
        compute_h1_transfer_response(
            &[vec![Complex::new(1.0, 0.0)]],
            &[vec![Complex::new(1.0, 0.0), Complex::new(2.0, 0.0)]],
        )
        .is_err()
    );
    assert!(
        compute_h1_transfer_response(
            &[vec![Complex::new(f32::NAN, 0.0)]],
            &[vec![Complex::new(1.0, 0.0)]],
        )
        .is_err()
    );
    assert_eq!(
        compute_h1_transfer_response(&[vec![]], &[vec![]]).unwrap(),
        vec![]
    );
    let h1_zero = compute_h1_transfer_response(
        &[vec![Complex::new(0.0, 0.0)]],
        &[vec![Complex::new(1.0, 0.0)]],
    )
    .unwrap();
    assert_eq!(h1_zero, vec![Complex::new(0.0, 0.0)]);

    // fit_linear_phase_delay_seconds
    assert!(fit_linear_phase_delay_seconds(&[100.0], &[0.0]).is_err());
    assert!(fit_linear_phase_delay_seconds(&[100.0, 200.0], &[0.0]).is_err());
    assert!(fit_linear_phase_delay_seconds(&[-10.0, 100.0], &[0.0, 0.0]).is_err());
    assert!(fit_linear_phase_delay_seconds(&[100.0, f32::NAN], &[0.0, 0.0]).is_err());
    assert!(fit_linear_phase_delay_seconds(&[100.0, 100.0], &[0.0, 10.0]).is_err());
    // High-offset tight grid conditioning check
    let tau = 0.00125_f64;
    let hi_freqs = [10_000.0_f32, 10_000.5, 10_001.0, 10_001.5];
    let hi_phases: Vec<f32> = hi_freqs
        .iter()
        .map(|&f| (-2.0 * std::f64::consts::PI * f64::from(f) * tau).to_degrees() as f32)
        .collect();
    let fitted = fit_linear_phase_delay_seconds(&hi_freqs, &hi_phases).unwrap();
    assert!((fitted - tau).abs() < 1e-6, "got {fitted}, expected {tau}");

    // estimate_clock_drift & correct_clock_drift boundaries
    let chirp = timing_chirp(48_000);
    let rec = vec![0.0_f32; 60_000];
    assert!(estimate_clock_drift(&[], &rec, 100, 1000, 900.0, 48_000).is_err());
    assert!(estimate_clock_drift(&chirp, &[], 100, 1000, 900.0, 48_000).is_err());
    assert!(estimate_clock_drift(&chirp, &rec, 100, 1000, 900.0, 0).is_err());
    assert!(estimate_clock_drift(&chirp, &rec, 100, 1000, 0.0, 48_000).is_err());
    assert!(estimate_clock_drift(&chirp, &rec, 100, 1000, f64::NAN, 48_000).is_err());
    assert!(estimate_clock_drift(&chirp, &rec, 1000, 1000, 900.0, 48_000).is_err());
    assert!(estimate_clock_drift(&chirp, &rec, 100, 60_000, 900.0, 48_000).is_err());
    assert!(estimate_clock_drift(&chirp, &rec, 100, 1000, 1e20, 48_000).is_err());
    assert!(estimate_clock_drift(&chirp, &rec, 100, 50_000, 49_900.0, 8_000).is_err());

    assert!(
        correct_clock_drift(
            &[],
            &ClockDriftEstimate {
                ppm: 0.0,
                start_lag_samples: 0,
                end_lag_samples: 0,
                confidence: 1.0,
            },
        )
        .is_err()
    );
    assert!(
        correct_clock_drift(
            &[1.0],
            &ClockDriftEstimate {
                ppm: -1_000_000.0,
                start_lag_samples: 0,
                end_lag_samples: 0,
                confidence: 1.0,
            },
        )
        .is_err()
    );
    assert!(
        correct_clock_drift(
            &[1.0],
            &ClockDriftEstimate {
                ppm: 0.0,
                start_lag_samples: 0,
                end_lag_samples: 0,
                confidence: 1.5,
            },
        )
        .is_err()
    );
    assert!(
        correct_clock_drift(
            &[f32::NAN],
            &ClockDriftEstimate {
                ppm: 0.0,
                start_lag_samples: 0,
                end_lag_samples: 0,
                confidence: 1.0,
            },
        )
        .is_err()
    );
    let c1 = correct_clock_drift(
        &[0.42],
        &ClockDriftEstimate {
            ppm: 100.0,
            start_lag_samples: 0,
            end_lag_samples: 0,
            confidence: 1.0,
        },
    )
    .unwrap();
    assert_eq!(c1, vec![0.42]);
}

// ============================================================================
// Gate 3: proptest! Differential & Algebraic Invariants
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn prop_ess_analysis_and_log_sweep_parity_and_scaling(
        rate in prop::sample::select(vec![24_000_u32, 48_000, 96_000]),
        gain in 0.05_f32..2.0_f32,
        delay in 0_usize..800_usize,
        tail in 0_usize..400_usize,
    ) {
        let f_lo = 100.0_f32;
        let f_hi = 8_000.0_f32;
        let reference = make_ess(rate, f_lo, f_hi, 0.06);
        let mut recording = vec![0.0_f32; delay + reference.len() + tail];
        for (i, &s) in reference.iter().enumerate() {
            recording[delay + i] = s * gain;
        }
        let ess = analyze_ess_recording(&recording, &reference, rate, (f_lo, f_hi)).unwrap();
        let log_ess = analyze_log_sweep_recording(&recording, &reference, rate, (f_lo, f_hi)).unwrap();
        let with_lag = analyze_ess_recording_with_lag(&recording, &reference, rate, (f_lo, f_hi), ess.lag).unwrap();

        prop_assert!((ess.lag.lag_samples - delay as isize).abs() <= 1);
        prop_assert_eq!(ess.lag.lag_samples, log_ess.lag.lag_samples);
        prop_assert_eq!(&ess.frequency_response, &log_ess.frequency_response);
        prop_assert_eq!(&ess.frequency_response, &with_lag.frequency_response);
        prop_assert_eq!(&ess.impulse_response, &with_lag.impulse_response);
        prop_assert_eq!(ess.harmonic_impulse_responses.len(), 4);
        prop_assert!(ess.harmonic_impulse_responses.iter().all(|h| h.len() == ess.impulse_response.len()));
        prop_assert!(ess.impulse_response.iter().all(|v| v.is_finite()));
        prop_assert!(ess.thd_percent.iter().all(|v| v.is_finite()));

        // Passband gain check around 1 kHz
        let df = rate as f32 / ess.impulse_response.len() as f32;
        let bin_1k = (1000.0 / df).round() as usize;
        let mag = ess.frequency_response[bin_1k].norm();
        prop_assert!((mag - gain).abs() / gain < 0.05, "mag={mag} vs gain={gain}");
    }

    #[test]
    fn prop_average_complex_and_deconvolved_sweeps_invariants(
        base_re in -5.0_f32..5.0_f32,
        base_im in -5.0_f32..5.0_f32,
        scale in prop::sample::select(vec![1e-8_f32, 1.0, 1e8]),
        n_good in 4_usize..7_usize,
        outlier_pos in 0_usize..4_usize,
    ) {
        let base = Complex::new(base_re * scale, base_im * scale);
        prop_assume!(base.norm() > 1e-3 * scale);
        let good = vec![base; 8];
        let outlier = vec![base * 10.0; 8];
        let pos = outlier_pos % (n_good + 1);
        let mut all: Vec<Vec<Complex<f32>>> = vec![good.clone(); n_good];
        all.insert(pos, outlier);

        let mean_all = average_complex_responses(&all).unwrap();
        let expected_mean = (base * n_good as f32 + base * 10.0) / (n_good + 1) as f32;
        for c in &mean_all {
            prop_assert!((c - expected_mean).norm() / expected_mean.norm() < 1e-4);
        }

        let robust = average_deconvolved_sweeps(&all).unwrap();
        prop_assert_eq!(robust.rejected_indices, vec![pos]);
        prop_assert_eq!(robust.accepted_indices.len(), n_good);
        for c in &robust.response {
            prop_assert!((c - base).norm() / base.norm() < 1e-4);
        }
        prop_assert_eq!(robust.coherence.len(), 8);
        prop_assert!(robust.coherence.iter().all(|&g| (0.0..=1.0).contains(&g) && g > 0.99));
    }

    #[test]
    fn prop_average_ess_recordings_alignment_and_outlier(
        delay0 in 5_usize..40_usize,
        delay1 in 5_usize..40_usize,
        delay2 in 5_usize..40_usize,
        delay3 in 5_usize..40_usize,
        extra_tail in 10_usize..100_usize,
    ) {
        let reference = make_ess(48_000, 100.0, 8_000.0, 0.05);
        let delays = [delay0, delay1, delay2, delay3];
        let mut recordings: Vec<Vec<f32>> = delays
            .iter()
            .enumerate()
            .map(|(idx, &d)| {
                let tail = if idx == 0 { extra_tail + 64 } else { 64 };
                let mut rec = vec![0.0_f32; d + reference.len() + tail];
                rec[d..d + reference.len()].copy_from_slice(&reference);
                rec
            })
            .collect();
        // Add a 5th outlier capture (10x louder)
        let mut bad = vec![0.0_f32; delay0 + reference.len() + 64];
        for (i, &s) in reference.iter().enumerate() {
            bad[delay0 + i] = s * 10.0;
        }
        recordings.push(bad);

        let res = average_ess_recordings(&recordings, &reference, 48_000).unwrap();
        prop_assert_eq!(res.averaged.accepted_indices, vec![0, 1, 2, 3]);
        prop_assert_eq!(res.averaged.rejected_indices, vec![4]);
        let res_manual = average_ess_recordings_with_lags(&recordings, &reference, 48_000, &res.lag_estimates).unwrap();
        prop_assert_eq!(&res.averaged.response, &res_manual.averaged.response);
    }

    #[test]
    fn prop_mls_deconvolution_recovers_fir(
        order in 4_u8..=9_u8,
        amp in 1e-3_f32..10.0_f32,
        t0 in -1.0_f32..1.0_f32,
        t1 in -1.0_f32..1.0_f32,
        t2 in -1.0_f32..1.0_f32,
    ) {
        let mls = gen_mls(order, amp);
        let n = mls.len();
        let fir = [t0, t1, t2];
        let mut recording = vec![0.0_f32; n];
        for (i, out) in recording.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for (k, &c) in fir.iter().enumerate() {
                acc += f64::from(c) * f64::from(mls[(i + n - k) % n]);
            }
            *out = acc as f32;
        }
        let rec_a = deconvolve_mls_to_ir(&recording, &mls).unwrap();
        let rec_b = deconvolve_mls(&recording, &mls).unwrap();
        prop_assert_eq!(&rec_a, &rec_b);
        for (k, &expected) in fir.iter().enumerate() {
            prop_assert!((rec_a[k] - expected).abs() < 1e-3, "tap {k}: {} vs {expected}", rec_a[k]);
        }
        let dc: f64 = rec_a.iter().map(|&v| f64::from(v)).sum();
        let expected_dc: f64 = fir.iter().map(|&v| f64::from(v)).sum();
        prop_assert!((dc - expected_dc).abs() < 1e-3, "dc {dc} vs {expected_dc}");
    }

    #[test]
    fn prop_h1_and_linear_phase_delay(
        h_re in -3.0_f32..3.0_f32,
        h_im in -3.0_f32..3.0_f32,
        scale in prop::sample::select(vec![1e-7_f32, 1.0, 1e7]),
        tau in -0.01_f64..0.01_f64,
        wrap_offset in -1000.0_f64..1000.0_f64,
    ) {
        let h = Complex::new(h_re, h_im);
        let xs = vec![
            vec![Complex::new(1.0 * scale, 0.5 * scale), Complex::new(-0.3 * scale, 0.8 * scale)],
            vec![Complex::new(-0.4 * scale, 0.9 * scale), Complex::new(0.7 * scale, -0.2 * scale)],
        ];
        let ys: Vec<Vec<Complex<f32>>> = xs
            .iter()
            .map(|spec| spec.iter().map(|&x| x * h).collect())
            .collect();
        let est = compute_h1_transfer_response(&xs, &ys).unwrap();
        for c in &est {
            prop_assert!((c - h).norm() <= 1e-4 * (h.norm() + 1.0));
        }

        // Phase step |2π * df * tau| <= 0.8π for df = 25 Hz
        let freqs: Vec<f32> = (0..16).map(|i| 100.0 + i as f32 * 25.0).collect();
        let phases: Vec<f32> = freqs
            .iter()
            .map(|&f| {
                ((-2.0 * std::f64::consts::PI * f64::from(f) * tau).to_degrees() + wrap_offset)
                    .rem_euclid(360.0) as f32
            })
            .collect();
        let fitted = fit_linear_phase_delay_seconds(&freqs, &phases).unwrap();
        prop_assert!((fitted - tau).abs() < 1e-5, "fitted={fitted} vs tau={tau}");
    }

    #[test]
    fn prop_clock_drift_estimate_and_correct(
        ppm in -400.0_f64..400.0_f64,
        rate in prop::sample::select(vec![44_100_u32, 48_000, 96_000]),
    ) {
        let chirp = timing_chirp(rate);
        let start_at = (rate as usize) / 10;
        let spacing = (rate as usize) / 2;
        let end_at = start_at + spacing;
        let mut take = vec![0.0_f32; end_at + chirp.len() + (rate as usize) / 10];
        take[start_at..start_at + chirp.len()].copy_from_slice(&chirp);
        take[end_at..end_at + chirp.len()].copy_from_slice(&chirp);

        let scale = 1.0 / (1.0 + ppm / 1e6);
        let drifted_len = ((take.len() as f64) / scale).ceil() as usize + 64;
        let drifted = linear_resample(&take, scale, drifted_len);

        let exp_start = (start_at as f64 / scale).round() as usize;
        let exp_end = (end_at as f64 / scale).round() as usize;
        let est = estimate_clock_drift(&chirp, &drifted, exp_start, exp_end, spacing as f64, rate).unwrap();
        prop_assert!((est.ppm - ppm).abs() < 10.0, "est={} vs ppm={ppm}", est.ppm);

        let corrected = correct_clock_drift(&drifted, &est).unwrap();
        let est_after = estimate_clock_drift(&chirp, &corrected, start_at, end_at, spacing as f64, rate).unwrap();
        prop_assert!(est_after.ppm.abs() < 15.0, "residual drift {} ppm", est_after.ppm);
    }

    #[test]
    fn prop_clipping_quality_and_band_snr_invariants(
        gain in 0.1_f32..0.9_f32,
        scale in prop::sample::select(vec![1e-8_f32, 1.0, 1e4]),
        snr_boost in 2.0_f32..10.0_f32,
    ) {
        let mut sig = vec![0.0_f32; 1024];
        let mut quiet = vec![0.0_f32; 1024];
        for i in 0..1024 {
            let tone = (2.0 * PI * 1000.0 * i as f32 / 48_000.0).sin();
            sig[i] = tone * scale * snr_boost;
            quiet[i] = tone * scale;
        }
        let clip_info = detect_clipping(&sig.iter().map(|&v| v / (scale * snr_boost) * gain).collect::<Vec<_>>());
        prop_assert_eq!(clip_info.clipped_samples, 0);
        prop_assert!(clip_info.fraction == 0.0);

        // capture_band_snr scale invariance
        let snr_a = capture_band_snr(&sig, &quiet, 48_000, &[(500.0, 2000.0)]).unwrap()[0].snr_db.unwrap();
        let sig_s: Vec<f32> = sig.iter().map(|&v| v * 7.5).collect();
        let quiet_s: Vec<f32> = quiet.iter().map(|&v| v * 7.5).collect();
        let snr_b = capture_band_snr(&sig_s, &quiet_s, 48_000, &[(500.0, 2000.0)]).unwrap()[0].snr_db.unwrap();
        prop_assert!((snr_a - snr_b).abs() < 1e-4);

        // assess_measurement_quality bounds & monotonicity with coherence
        let lag = valid_lag(0);
        let low_coh = assess_measurement_quality(&[0.1; 16], &lag, Some(&[0.6; 8]), None, None, MeasurementQualityConfig::default());
        let high_coh = assess_measurement_quality(&[0.1; 16], &lag, Some(&[0.95; 8]), None, None, MeasurementQualityConfig::default());
        prop_assert!((0.0..=1.0).contains(&low_coh.score));
        prop_assert!((0.0..=1.0).contains(&high_coh.score));
        prop_assert!(high_coh.score >= low_coh.score);

        let sil_report = assess_measurement_quality_from_silence(
            &[0.1; 64],
            &lag,
            Some(&[0.9; 33]),
            Some(&[0.0; 33]),
            &vec![1e-4_f32; 64],
            48_000,
            MeasurementQualityConfig::default(),
        );
        prop_assert!((0.0..=1.0).contains(&sil_report.score));
    }

    #[test]
    fn prop_effective_duration_harmonics_and_sweep_lag_scale_invariance(
        lead in 0_usize..500_usize,
        trail in 0_usize..500_usize,
        amp in prop::sample::select(vec![1e-10_f32, 1e-4, 1.0, 1e4]),
        delay in 0_usize..500_usize,
        polarity in prop::sample::select(vec![-1.0_f32, 1.0]),
    ) {
        let base = make_ess(48_000, 100.0, 8_000.0, 0.05);
        let mut padded = vec![0.0_f32; lead];
        padded.extend(base.iter().map(|&v| v * amp));
        padded.extend(vec![0.0_f32; trail]);

        let dur_base = effective_sweep_duration_seconds(&base, 48_000).unwrap();
        let dur_pad = effective_sweep_duration_seconds(&padded, 48_000).unwrap();
        prop_assert!((dur_base - dur_pad).abs() < 1e-5);

        let mut rec = vec![0.0_f32; delay + base.len() + 256];
        for (i, &v) in base.iter().enumerate() {
            rec[delay + i] = v * amp * polarity;
        }
        let lag = estimate_sweep_lag_with_confidence(&base, &rec, 48_000).unwrap();
        prop_assert_eq!(lag.lag_samples, delay as isize);

        // Harmonic IR linearity
        let mut ir = vec![0.0_f32; 4096];
        ir[2000] = 1.0;
        let h_unit = extract_log_sweep_harmonic_impulse_responses(&ir, 48_000.0, 20.0, 20_000.0, 0.5).unwrap();
        let ir_scaled: Vec<f32> = ir.iter().map(|&v| v * 2.5).collect();
        let h_scaled = extract_log_sweep_harmonic_impulse_responses(&ir_scaled, 48_000.0, 20.0, 20_000.0, 0.5).unwrap();
        for (hu, hs) in h_unit.iter().zip(h_scaled.iter()) {
            for (&a, &b) in hu.iter().zip(hs.iter()) {
                prop_assert!((b - a * 2.5).abs() < 1e-6);
            }
        }
    }
}
