//! Phase 4 Gates 2 & 3 verification for `math_audio_dsp::analysis::compute`:
//! - `compute_impulse_response_from_fr`
//! - `reconstruct_impulse_response`
//! - `compute_rt60_broadband`
//! - `compute_rt60_spectrum`
//! - `compute_clarity_broadband`
//! - `compute_clarity_broadband_at`
//! - `compute_spectrogram`
//! - `display_spectrogram`
//! - `compute_coherence_from_realizations`

use math_audio_dsp::analysis::{
    compute_clarity_broadband, compute_clarity_broadband_at, compute_coherence_from_realizations,
    compute_impulse_response_from_fr, compute_rt60_broadband, compute_rt60_spectrum,
    compute_spectrogram, display_spectrogram, reconstruct_impulse_response,
};
use proptest::prelude::*;
use rustfft::num_complex::Complex;
use std::f64::consts::PI;

const SAMPLE_RATES: [f32; 5] = [8_000.0, 44_100.0, 48_000.0, 96_000.0, 192_000.0];

fn make_delay_fr(
    n_fft: usize,
    delay_samples: usize,
    gain_db: f32,
    sample_rate: f32,
    include_dc: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let df = f64::from(sample_rate) / n_fft as f64;
    let tau = delay_samples as f64 / f64::from(sample_rate);
    let start_k = if include_dc { 0 } else { 1 };
    let freqs: Vec<f32> = (start_k..=n_fft / 2)
        .map(|k| (k as f64 * df) as f32)
        .collect();
    let mag_db = vec![gain_db; freqs.len()];
    let phase_deg: Vec<f32> = freqs
        .iter()
        .map(|&f| {
            let deg = (-360.0 * f64::from(f) * tau).rem_euclid(360.0);
            (if deg > 180.0 { deg - 360.0 } else { deg }) as f32
        })
        .collect();
    (freqs, mag_db, phase_deg)
}

fn make_exp_decay(len: usize, sr: f32, t60: f32, scale: f64) -> Vec<f32> {
    let alpha = 3.0 * 10.0_f64.ln() / f64::from(t60);
    (0..len)
        .map(|i| {
            let t = i as f64 / f64::from(sr);
            (scale * (-alpha * t).exp()) as f32
        })
        .collect()
}

// ============================================================================
// Gate 2: Boundary regimes
// ============================================================================

#[test]
fn gate2_ir_from_fr_and_reconstruct_boundaries() {
    // Empty, mismatched, invalid sample rate
    assert_eq!(
        compute_impulse_response_from_fr(&[], &[], &[], 48_000.0),
        (Vec::new(), Vec::new())
    );
    assert_eq!(
        compute_impulse_response_from_fr(&[100.0, 200.0], &[0.0], &[0.0, 0.0], 48_000.0),
        (Vec::new(), Vec::new())
    );
    assert_eq!(
        compute_impulse_response_from_fr(&[100.0], &[0.0], &[0.0], 0.0),
        (Vec::new(), Vec::new())
    );
    assert_eq!(
        compute_impulse_response_from_fr(&[100.0], &[0.0], &[0.0], f32::NAN),
        (Vec::new(), Vec::new())
    );

    // N = 1 and N = 2 valid grids
    let (t1, h1) = compute_impulse_response_from_fr(&[1000.0], &[0.0], &[0.0], 48_000.0);
    assert_eq!(t1.len(), 1024);
    assert!((h1[0] - 1.0).abs() < 1e-6);

    let (t2, h2) =
        compute_impulse_response_from_fr(&[0.0, 24_000.0], &[0.0, 0.0], &[0.0, 0.0], 48_000.0);
    assert_eq!(t2.len(), 1024);
    assert!((h2[0] - 1.0).abs() < 1e-6);

    // Extreme dB gains (+800 dB and -1000 dB) reconstruct exact delay impulse
    for gain_db in [-1000.0_f32, 0.0, 800.0] {
        let (freqs, mag, phase) = make_delay_fr(1024, 10, gain_db, 48_000.0, true);
        let (_, ir) = compute_impulse_response_from_fr(&freqs, &mag, &phase, 48_000.0);
        assert!(
            (ir[10] - 1.0).abs() < 1e-4,
            "gain={gain_db}: ir[10]={}",
            ir[10]
        );
    }

    // Large grid (N = 2049 -> fft_size = 4096)
    let (freqs, mag, phase) = make_delay_fr(4096, 25, 0.0, 96_000.0, false);
    let (times, ir) = reconstruct_impulse_response(&freqs, &mag, &phase, 96_000.0).unwrap();
    assert_eq!(times.len(), 4096);
    assert!(ir[25] > 0.99);

    // reconstruct_impulse_response edge rejections
    assert!(
        reconstruct_impulse_response(&freqs[..15], &mag[..15], &phase[..15], 96_000.0).is_none()
    );
    // first == 0.0 rejected
    let (f_dc, m_dc, p_dc) = make_delay_fr(1024, 5, 0.0, 48_000.0, true);
    assert!(reconstruct_impulse_response(&f_dc, &m_dc, &p_dc, 48_000.0).is_none());
    // duplicate frequencies rejected
    let mut f_dup = freqs[..32].to_vec();
    f_dup[5] = f_dup[4];
    assert!(reconstruct_impulse_response(&f_dup, &mag[..32], &phase[..32], 48_000.0).is_none());
    // silent (-inf dB) rejected
    let silent_mag = vec![f32::NEG_INFINITY; freqs.len()];
    assert!(reconstruct_impulse_response(&freqs, &silent_mag, &phase, 96_000.0).is_none());
    // sign-flipped phase causing peak in last quarter rejected
    let (f_wrap, m_wrap, p_wrap) = make_delay_fr(1024, 100, 0.0, 48_000.0, false);
    let flipped_phase: Vec<f32> = p_wrap.iter().map(|p| -p).collect();
    assert!(reconstruct_impulse_response(&f_wrap, &m_wrap, &flipped_phase, 48_000.0).is_none());

    // Across sample rates 8k..192k
    for &sr in &SAMPLE_RATES {
        let (f, m, p) = make_delay_fr(1024, 8, -6.0, sr, false);
        let (_, ir) = reconstruct_impulse_response(&f, &m, &p, sr).unwrap();
        assert!(ir[8] > 0.99, "sr={sr}: ir[8]={}", ir[8]);
    }
}

#[test]
fn gate2_rt60_broadband_and_spectrum_boundaries() {
    // N = 0, 1, 2, pure impulse, silence, non-finite, invalid sr
    for sr in SAMPLE_RATES {
        assert_eq!(compute_rt60_broadband(&[], sr), 0.0);
        assert_eq!(compute_rt60_broadband(&[1.0], sr), 0.0);
        assert_eq!(compute_rt60_broadband(&[1.0, 0.5], sr), 0.0);
        assert_eq!(compute_rt60_broadband(&vec![0.0; 4096], sr), 0.0);
        let mut dirac = vec![0.0_f32; 4096];
        dirac[0] = 1.0;
        assert_eq!(compute_rt60_broadband(&dirac, sr), 0.0);

        assert_eq!(
            compute_rt60_spectrum(&[], sr, &[100.0, 1000.0]),
            vec![0.0, 0.0]
        );
        assert_eq!(compute_rt60_spectrum(&[1.0], sr, &[100.0]), vec![0.0]);
        assert_eq!(compute_rt60_spectrum(&[1.0, 0.5], sr, &[100.0]), vec![0.0]);
        assert_eq!(
            compute_rt60_spectrum(&vec![0.0; 4096], sr, &[100.0]),
            vec![0.0]
        );
        assert_eq!(compute_rt60_spectrum(&dirac, sr, &[]), Vec::<f32>::new());
    }

    for bad_sr in [0.0_f32, -48_000.0, f32::NAN, f32::INFINITY] {
        let ir = make_exp_decay(48_000, 48_000.0, 0.5, 1.0);
        assert_eq!(compute_rt60_broadband(&ir, bad_sr), 0.0);
        assert_eq!(compute_rt60_spectrum(&ir, bad_sr, &[1000.0]), vec![0.0]);
    }

    let mut nan_ir = make_exp_decay(48_000, 48_000.0, 0.5, 1.0);
    nan_ir[100] = f32::NAN;
    assert_eq!(compute_rt60_broadband(&nan_ir, 48_000.0), 0.0);
    assert_eq!(
        compute_rt60_spectrum(&nan_ir, 48_000.0, &[1000.0]),
        vec![0.0]
    );

    // Extreme scales (denormals 1e-30, tiny 1e-24, unity, huge 1e20)
    for scale in [1e-30_f64, 1e-24, 1.0, 1e20] {
        let ir = make_exp_decay(96_000, 48_000.0, 0.5, scale);
        let rt60 = compute_rt60_broadband(&ir, 48_000.0);
        assert!(
            (rt60 - 0.5).abs() < 0.03,
            "scale={scale:.1e}: expected ~0.5s, got {rt60}"
        );
    }

    // Zero-energy high band at 8 kHz sample rate (16 kHz / 8 kHz / 4 kHz skipped, 125 Hz tone active)
    let sr = 8_000.0_f32;
    let alpha = 3.0 * 10.0_f64.ln() / 0.5;
    let ir_125: Vec<f32> = (0..16_000)
        .map(|i| {
            let t = i as f64 / f64::from(sr);
            ((-alpha * t).exp() * (2.0 * PI * 125.0 * t).sin()) as f32
        })
        .collect();
    let spec = compute_rt60_spectrum(&ir_125, sr, &[125.0, 1000.0, 2000.0]);
    assert!((spec[0] - 500.0).abs() < 80.0, "125Hz RT60={}", spec[0]);
    assert!(spec.iter().all(|v| v.is_finite() && *v >= 0.0));
}

#[test]
fn gate2_clarity_broadband_boundaries() {
    assert_eq!(compute_clarity_broadband(&[], 48_000.0), (-60.0, -60.0));
    assert_eq!(compute_clarity_broadband(&[0.0], 48_000.0), (-60.0, -60.0));
    assert_eq!(compute_clarity_broadband(&[1.0], 48_000.0), (60.0, 60.0));
    assert_eq!(
        compute_clarity_broadband(&[1.0, 0.5], 48_000.0),
        (60.0, 60.0)
    );
    assert_eq!(
        compute_clarity_broadband_at(&[1.0, 2.0], 48_000.0, 2),
        (-60.0, -60.0)
    );

    // Invalid sr / non-finite sample -> NaN
    let (c50, c80) = compute_clarity_broadband(&[1.0, f32::NAN], 48_000.0);
    assert!(c50.is_nan() && c80.is_nan());
    let (c50, c80) = compute_clarity_broadband_at(&[1.0, 0.5], 0.0, 0);
    assert!(c50.is_nan() && c80.is_nan());

    // Exact 50ms and 80ms boundaries at 48 kHz (2400 and 3840 samples)
    let mut ir_at_50ms = vec![0.0_f32; 4800];
    ir_at_50ms[2400] = 1.0;
    assert_eq!(
        compute_clarity_broadband_at(&ir_at_50ms, 48_000.0, 0),
        (-60.0, 60.0)
    );

    let mut ir_at_80ms = vec![0.0_f32; 4800];
    ir_at_80ms[3840] = 1.0;
    assert_eq!(
        compute_clarity_broadband_at(&ir_at_80ms, 48_000.0, 0),
        (-60.0, -60.0)
    );

    // Equal early/late energy -> 0.0 dB
    let mut ir_equal = vec![0.0_f32; 4800];
    ir_equal[0] = 1.0;
    ir_equal[2400] = 1.0;
    let (c50, c80) = compute_clarity_broadband_at(&ir_equal, 48_000.0, 0);
    assert!(c50.abs() < 1e-6);
    assert_eq!(c80, 60.0);

    // Denormal & huge scales
    for scale in [1e-30_f32, 1e20] {
        let mut ir = vec![0.0_f32; 4800];
        ir[0] = scale;
        ir[2400] = scale * 0.5;
        let (c50, _) = compute_clarity_broadband(&ir, 48_000.0);
        let expected = 10.0 * 4.0_f32.log10();
        assert!((c50 - expected).abs() < 1e-4, "scale={scale}: c50={c50}");
    }
}

#[test]
fn gate2_spectrogram_and_display_boundaries() {
    // Empty / invalid window_size / hop_size / sample_rate / non-finite
    assert_eq!(
        compute_spectrogram(&[], 48_000.0, 64, 16),
        (vec![], vec![], vec![])
    );
    assert_eq!(
        compute_spectrogram(&[1.0], 48_000.0, 64, 16),
        (vec![], vec![], vec![])
    );
    assert_eq!(
        compute_spectrogram(&[1.0, 2.0], 48_000.0, 2, 1),
        (vec![], vec![], vec![])
    );
    assert_eq!(
        compute_spectrogram(&[1.0; 128], 48_000.0, 64, 0),
        (vec![], vec![], vec![])
    );
    assert_eq!(
        compute_spectrogram(&[1.0; 128], 0.0, 64, 16),
        (vec![], vec![], vec![])
    );
    assert_eq!(
        compute_spectrogram(&[1.0; 128], f32::NAN, 64, 16),
        (vec![], vec![], vec![])
    );
    let mut bad_sig = vec![1.0_f32; 128];
    bad_sig[10] = f32::INFINITY;
    assert_eq!(
        compute_spectrogram(&bad_sig, 48_000.0, 64, 16),
        (vec![], vec![], vec![])
    );

    // Odd window_size = 63, DC signal at amplitude 0.5 -> bin 0 == -6.02 dBFS
    let dc_sig = vec![0.5_f32; 128];
    let (mat, freqs, times) = compute_spectrogram(&dc_sig, 48_000.0, 63, 16);
    assert_eq!(mat[0].len(), 31);
    assert_eq!(freqs.len(), 31);
    assert!(!times.is_empty());
    assert!((mat[0][0] - (20.0 * 0.5_f32.log10())).abs() < 0.05);

    // Silence -> -180.0 dBFS everywhere
    let (mat_sil, _, _) = compute_spectrogram(&vec![0.0_f32; 128], 48_000.0, 64, 32);
    assert!(mat_sil.iter().flatten().all(|&v| v == -180.0));

    // display_spectrogram boundaries
    assert!(display_spectrogram(&[], 4, 4, 80.0).is_none());
    assert!(display_spectrogram(&[vec![]], 4, 4, 80.0).is_none());
    assert!(display_spectrogram(&[vec![0.0]], 0, 4, 80.0).is_none());
    assert!(display_spectrogram(&[vec![0.0]], 4, 0, 80.0).is_none());
    assert!(display_spectrogram(&[vec![0.0]], 4, 4, -1.0).is_none());
    assert!(display_spectrogram(&[vec![0.0]], 4, 4, f32::INFINITY).is_none());
    assert!(display_spectrogram(&[vec![f32::NEG_INFINITY]], 4, 4, 80.0).is_none());
    let d1 = display_spectrogram(&[vec![-42.0]], 4, 4, 80.0).unwrap();
    assert_eq!(d1.cols, 1);
    assert_eq!(d1.rows, 1);
    assert!((d1.cells[0] - 1.0).abs() < 1e-6);
}

#[test]
fn gate2_coherence_boundaries() {
    assert!(compute_coherence_from_realizations(&[]).is_err());
    for m in 1..=3 {
        let r = vec![vec![Complex::new(1.0_f32, 0.0); 4]; m];
        assert!(compute_coherence_from_realizations(&r).is_err());
    }
    // M = 4, 0 bins
    assert_eq!(
        compute_coherence_from_realizations(&vec![Vec::new(); 4]).unwrap(),
        Vec::<f32>::new()
    );
    // Non-finite rejected
    let mut bad = vec![vec![Complex::new(1.0_f32, 0.0); 2]; 4];
    bad[2][1] = Complex::new(f32::NAN, 0.0);
    assert!(compute_coherence_from_realizations(&bad).is_err());
    bad[2][1] = Complex::new(0.0, f32::INFINITY);
    assert!(compute_coherence_from_realizations(&bad).is_err());

    // Identical across denormal, tiny, unity, huge
    for scale in [1e-30_f32, 1e-12, 1.0, 1e20] {
        let r = vec![vec![Complex::new(0.6 * scale, -0.8 * scale); 3]; 4];
        let coh = compute_coherence_from_realizations(&r).unwrap();
        assert!(
            coh.iter().all(|&c| (c - 1.0).abs() < 1e-6),
            "scale={scale}: {coh:?}"
        );
    }
}

// ============================================================================
// Gate 3: Randomized proptest invariants for every Shard 2 public entry point
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// DIFFERENTIAL + SCALE INVARIANCE: `compute_impulse_response_from_fr` and
    /// `reconstruct_impulse_response` recover causal integer delays across dB offsets
    /// and sample rates, bounded in [-1, 1].
    #[test]
    fn prop_ir_from_fr_and_reconstruct_delay_and_normalization(
        delay in 1usize..96,
        gain_db in -300.0_f32..300.0_f32,
        sr_idx in 0usize..5,
    ) {
        let sr = SAMPLE_RATES[sr_idx];
        let (f_dc, m_dc, p_dc) = make_delay_fr(1024, delay, gain_db, sr, true);
        let (times, ir) = compute_impulse_response_from_fr(&f_dc, &m_dc, &p_dc, sr);
        prop_assert_eq!(times.len(), 1024);
        prop_assert_eq!(ir.len(), 1024);
        let max_abs = ir.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        prop_assert!((max_abs - 1.0).abs() < 1e-5, "peak-normalized max={max_abs}");
        prop_assert!((ir[delay] - 1.0).abs() < 2e-3, "delay={delay} gain={gain_db}: ir[delay]={}", ir[delay]);

        let (f_pos, m_pos, p_pos) = make_delay_fr(1024, delay, gain_db, sr, false);
        let rec = reconstruct_impulse_response(&f_pos, &m_pos, &p_pos, sr);
        prop_assert!(rec.is_some());
        let (_, ir_rec) = rec.unwrap();
        let (peak_idx, _) = ir_rec
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap();
        prop_assert_eq!(peak_idx, delay);
    }

    /// INVARIANCE + ORACLE: `compute_rt60_broadband` and `compute_rt60_spectrum`
    /// are invariant to amplitude scaling, sign flip, and leading silence, and
    /// recover synthetic exponential decay T60.
    #[test]
    fn prop_rt60_broadband_and_spectrum_invariances(
        t60 in 0.25_f32..1.0_f32,
        log_scale in -20.0_f64..18.0_f64,
        pre_delay_samples in 0usize..2400,
        sign in prop_oneof![Just(1.0_f64), Just(-1.0_f64)],
    ) {
        let sr = 48_000.0_f32;
        let len = (2.0 * sr) as usize;
        let scale = sign * 10.0_f64.powf(log_scale);
        let mut ir = vec![0.0_f32; pre_delay_samples];
        ir.extend(make_exp_decay(len, sr, t60, scale));

        let rt60_bb = compute_rt60_broadband(&ir, sr);
        prop_assert!(
            (rt60_bb - t60).abs() < 0.05,
            "broadband rt60={rt60_bb} vs t60={t60} (scale={scale:.1e})"
        );

        let ir_unit = make_exp_decay(len, sr, t60, 1.0);
        let rt60_unit = compute_rt60_broadband(&ir_unit, sr);
        prop_assert!(
            (rt60_bb - rt60_unit).abs() < 0.02,
            "scale/delay invariance failed: {rt60_bb} vs {rt60_unit}"
        );

        // 1 kHz modulated exponential decay for octave-band RT60 spectrum
        let alpha = 3.0 * 10.0_f64.ln() / f64::from(t60);
        let ir_1k: Vec<f32> = (0..len)
            .map(|i| {
                let t = i as f64 / f64::from(sr);
                (scale * (-alpha * t).exp() * (2.0 * PI * 1000.0 * t).sin()) as f32
            })
            .collect();
        let ir_1k_unit: Vec<f32> = (0..len)
            .map(|i| {
                let t = i as f64 / f64::from(sr);
                ((-alpha * t).exp() * (2.0 * PI * 1000.0 * t).sin()) as f32
            })
            .collect();
        let spec_scaled = compute_rt60_spectrum(&ir_1k, sr, &[500.0, 1000.0, 2000.0]);
        let spec_unit = compute_rt60_spectrum(&ir_1k_unit, sr, &[500.0, 1000.0, 2000.0]);
        prop_assert_eq!(spec_scaled.len(), 3);
        prop_assert!(spec_scaled.iter().all(|v| v.is_finite() && *v >= 0.0));
        prop_assert!(
            (spec_scaled[1] - t60 * 1000.0).abs() < 80.0,
            "1kHz rt60_ms={} vs {}ms",
            spec_scaled[1],
            t60 * 1000.0
        );
        prop_assert!(
            (spec_scaled[1] - spec_unit[1]).abs() < 5.0,
            "rt60_spectrum scale mismatch: {} vs {}",
            spec_scaled[1],
            spec_unit[1]
        );
    }

    /// DIFFERENTIAL + INVARIANCE: `compute_clarity_broadband` and
    /// `compute_clarity_broadband_at` satisfy C80 >= C50, gain/sign/delay
    /// invariance, and match independent f64 energy ratio.
    #[test]
    fn prop_clarity_broadband_differential_and_invariance(
        samples in prop::collection::vec(-2.0_f32..2.0_f32, 4000..6000),
        log_gain in -12.0_f32..12.0_f32,
        leading_zeros in 0usize..1000,
        sr_idx in 0usize..5,
    ) {
        let sr = SAMPLE_RATES[sr_idx];
        let mut ir = samples.clone();
        // Ensure non-silent peak at index 0 for arrival test.
        ir[0] = 1.5;

        let (c50, c80) = compute_clarity_broadband(&ir, sr);
        prop_assert!(c50.is_finite() && c80.is_finite());
        prop_assert!(c80 >= c50 - 1e-6, "C80 ({c80}) must be >= C50 ({c50})");

        let gain = 10.0_f32.powf(log_gain);
        let mut delayed_scaled = vec![0.0_f32; leading_zeros];
        delayed_scaled.extend(ir.iter().map(|&s| -gain * s));
        let (c50_ds, c80_ds) = compute_clarity_broadband(&delayed_scaled, sr);
        prop_assert!((c50 - c50_ds).abs() < 1e-4, "C50 invariance: {c50} vs {c50_ds}");
        prop_assert!((c80 - c80_ds).abs() < 1e-4, "C80 invariance: {c80} vs {c80_ds}");

        // Differential check of compute_clarity_broadband_at against direct f64 sums
        let (at_c50, at_c80) = compute_clarity_broadband_at(&delayed_scaled, sr, leading_zeros);
        let b50 = (0.050 * f64::from(sr)) as usize;
        let b80 = (0.080 * f64::from(sr)) as usize;
        let slice = &delayed_scaled[leading_zeros..];
        let e50: f64 = slice.iter().take(b50).map(|&s| f64::from(s).powi(2)).sum();
        let l50: f64 = slice.iter().skip(b50).map(|&s| f64::from(s).powi(2)).sum();
        let e80: f64 = slice.iter().take(b80).map(|&s| f64::from(s).powi(2)).sum();
        let l80: f64 = slice.iter().skip(b80).map(|&s| f64::from(s).powi(2)).sum();
        let oracle = |e: f64, l: f64| -> f32 {
            if e > 0.0 && l > 0.0 {
                (10.0 * (e / l).log10()).clamp(-60.0, 60.0) as f32
            } else if e > l {
                60.0
            } else {
                -60.0
            }
        };
        prop_assert!((at_c50 - oracle(e50, l50)).abs() < 1e-5);
        prop_assert!((at_c80 - oracle(e80, l80)).abs() < 1e-5);
    }

    /// ACCURACY + SCALING: `compute_spectrogram` matches exact dBFS on bin-centered
    /// tones, obeys `20 log10(c)` scaling, and `display_spectrogram` normalizes to [0, 1]
    /// with peak == 1.0 and shift invariance.
    #[test]
    fn prop_spectrogram_and_display_invariants(
        bin in 2usize..64,
        amp in 0.01_f32..10.0_f32,
        gain_db in -40.0_f32..40.0_f32,
        max_cols in 1usize..8,
        max_rows in 1usize..16,
        dyn_range in 10.0_f32..120.0_f32,
    ) {
        let w = 256usize;
        let hop = 64usize;
        let len = 512usize;
        let sr = 48_000.0_f32;
        let sig: Vec<f32> = (0..len)
            .map(|n| amp * (2.0 * PI * bin as f64 * n as f64 / w as f64).sin() as f32)
            .collect();
        let (mat, freqs, times) = compute_spectrogram(&sig, sr, w, hop);
        let expected_frames = 1 + (len - w) / hop;
        prop_assert_eq!(mat.len(), expected_frames);
        prop_assert_eq!(times.len(), expected_frames);
        prop_assert_eq!(freqs.len(), w / 2);

        let expected_db = 20.0 * amp.log10();
        for frame in &mat {
            prop_assert!(
                (frame[bin] - expected_db).abs() < 0.05,
                "bin={bin}: got {} vs {expected_db}",
                frame[bin]
            );
        }

        // display_spectrogram shift invariance and [0, 1] bounds
        let disp1 = display_spectrogram(&mat, max_cols, max_rows, dyn_range).unwrap();
        let shifted: Vec<Vec<f32>> = mat
            .iter()
            .map(|row| row.iter().map(|&v| v + gain_db).collect())
            .collect();
        let disp2 = display_spectrogram(&shifted, max_cols, max_rows, dyn_range).unwrap();
        prop_assert_eq!(disp1.cols, expected_frames.min(max_cols));
        prop_assert_eq!(disp1.rows, (w / 2).min(max_rows));
        prop_assert_eq!(disp1.cells.len(), disp1.cols * disp1.rows);

        let max_cell = disp1.cells.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        prop_assert!((max_cell - 1.0).abs() < 1e-6);
        for (&a, &b) in disp1.cells.iter().zip(disp2.cells.iter()) {
            prop_assert!((0.0..=1.0).contains(&a));
            prop_assert!((a - b).abs() < 1e-4, "shift invariance: {a} vs {b}");
        }
    }

    /// DIFFERENTIAL + INVARIANCE: `compute_coherence_from_realizations` lies in [0, 1],
    /// is invariant to realization permutation and nonzero complex scaling, and matches
    /// independent f64 MSC formula.
    #[test]
    fn prop_coherence_bounds_and_differential(
        m in 4usize..10,
        bins in 1usize..16,
        scale_re in -5.0_f32..5.0_f32,
        scale_im in -5.0_f32..5.0_f32,
        seed in any::<u64>(),
    ) {
        // Deterministic LCG complex realizations
        let mut s = seed.wrapping_add(1);
        let mut next_f32 = || -> f32 {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (((s >> 32) as f32) / (u32::MAX as f32)) * 2.0 - 1.0
        };
        let realizations: Vec<Vec<Complex<f32>>> = (0..m)
            .map(|_| {
                (0..bins)
                    .map(|_| Complex::new(next_f32(), next_f32()))
                    .collect()
            })
            .collect();

        let coh = compute_coherence_from_realizations(&realizations).unwrap();
        prop_assert_eq!(coh.len(), bins);

        // Differential check
        for (k, &got) in coh.iter().enumerate() {
            prop_assert!(got.is_finite() && (0.0..=1.0).contains(&got));
            let mut sum = Complex::new(0.0_f64, 0.0_f64);
            let mut sum_sq = 0.0_f64;
            for r in &realizations {
                let z = Complex::new(f64::from(r[k].re), f64::from(r[k].im));
                sum += z;
                sum_sq += z.norm_sqr();
            }
            let mean = sum / m as f64;
            let expected = if sum_sq == 0.0 {
                0.0
            } else {
                (mean.norm_sqr() / (sum_sq / m as f64)).clamp(0.0, 1.0)
            };
            prop_assert!((f64::from(got) - expected).abs() < 1e-6);
        }

        // Permutation invariance (reversed order)
        let mut rev = realizations.clone();
        rev.reverse();
        let coh_rev = compute_coherence_from_realizations(&rev).unwrap();
        for (&a, &b) in coh.iter().zip(coh_rev.iter()) {
            prop_assert!((a - b).abs() < 1e-6);
        }

        // Complex scaling invariance
        let c = Complex::new(scale_re, scale_im);
        if c.norm() > 1e-3 {
            let scaled: Vec<Vec<Complex<f32>>> = realizations
                .iter()
                .map(|r| r.iter().map(|&z| z * c).collect())
                .collect();
            let coh_scaled = compute_coherence_from_realizations(&scaled).unwrap();
            for (&a, &b) in coh.iter().zip(coh_scaled.iter()) {
                prop_assert!((a - b).abs() < 1e-5);
            }
        }
    }
}
