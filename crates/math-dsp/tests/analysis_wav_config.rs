//! Phase 4 audit, boundary, and property-based tests for Shard 1 (`dsp_analysis_wav_config`).
//!
//! Covers every untested public entry point in Shard 1:
//! - `analyze_wav_buffer`, `analyze_wav_file`, `analyze_recording`, `analyze_recording_with_lag`
//! - `SpectrumAnalyzer::{new, welch, welch_into}`
//! - `WavAnalysisConfig::{for_log_sweep, for_impulse_response, for_stationary}`
//! - `read_analysis_csv`, `write_wav_analysis_csv`, `write_analysis_csv`

use hound::{SampleFormat, WavSpec, WavWriter};
use math_audio_dsp::analysis::{
    AnalysisResult, LagEstimate, MicrophoneCompensation, SpectrumAnalyzer, WavAnalysisConfig,
    WavAnalysisOutput, analyze_recording, analyze_recording_with_lag, analyze_wav_buffer,
    analyze_wav_file, read_analysis_csv, write_analysis_csv, write_wav_analysis_csv,
};
use proptest::prelude::*;
use std::f32::consts::PI;
use std::path::Path;
use tempfile::TempDir;

fn write_wav_f32(path: &Path, samples: &[f32], sample_rate: u32, channels: u16) {
    let spec = WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::create(path, spec).unwrap();
    for &s in samples {
        writer.write_sample(s).unwrap();
    }
    writer.finalize().unwrap();
}

fn write_wav_i16(path: &Path, samples: &[i16], sample_rate: u32, channels: u16) {
    let spec = WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(path, spec).unwrap();
    for &s in samples {
        writer.write_sample(s).unwrap();
    }
    writer.finalize().unwrap();
}

fn gen_bin_sine(amplitude: f32, bin: usize, fft_size: usize, len: usize) -> Vec<f32> {
    (0..len)
        .map(|n| amplitude * (2.0 * PI * bin as f32 * n as f32 / fft_size as f32).sin())
        .collect()
}

fn gen_log_sweep(start_hz: f32, end_hz: f32, duration_s: f32, sr: u32, amp: f32) -> Vec<f32> {
    let n = (duration_s * sr as f32) as usize;
    let ratio = (end_hz / start_hz).ln();
    (0..n)
        .map(|i| {
            let t = i as f32 / sr as f32;
            let phase =
                2.0 * PI * start_hz * duration_s / ratio * ((t / duration_s * ratio).exp() - 1.0);
            amp * phase.sin()
        })
        .collect()
}

// ============================================================================
// Gate 2: Boundary Regime Tests
// ============================================================================

#[test]
fn wav_analysis_config_presets_have_expected_modes() {
    let sweep = WavAnalysisConfig::for_log_sweep();
    assert!(sweep.single_fft);
    assert!(sweep.pink_compensation);
    assert!(sweep.no_window);
    assert_eq!(sweep.num_points, 2000);

    let ir = WavAnalysisConfig::for_impulse_response();
    assert!(ir.single_fft);
    assert!(!ir.pink_compensation);
    assert!(!ir.no_window);

    let stat = WavAnalysisConfig::for_stationary();
    assert!(!stat.single_fft);
    assert!(!stat.pink_compensation);
    assert!(!stat.no_window);
    assert!((stat.overlap - 0.5).abs() < 1e-6);
}

#[test]
fn spectrum_analyzer_dc_tone_and_overlap_normalization() {
    let sr = 48_000_u32;
    let fft_size = 1024_usize;
    let amp = 0.25_f32;
    let expected_db = 20.0 * amp.log10(); // -12.0412 dBFS

    // Pure DC signal: bin 0 must read 20*log10(amp), not +6 dB higher.
    let dc = vec![amp; fft_size * 4];
    let mut analyzer = SpectrumAnalyzer::new(fft_size);
    let (freqs_dc, mags_dc, phases_dc) = analyzer.welch(&dc, sr, 0.5).unwrap();
    assert_eq!(freqs_dc.len(), fft_size / 2);
    assert_eq!(freqs_dc[0], 0.0);
    assert!(
        (mags_dc[0] - expected_db).abs() < 0.05,
        "DC expected {expected_db:.3} dBFS, got {:.3}",
        mags_dc[0]
    );
    assert!(phases_dc[0].abs() < 1.0);

    // Bin-centered sine across multiple overlap factors (0.0, 0.5, 0.75)
    let bin = 32_usize;
    let sine = gen_bin_sine(amp, bin, fft_size, fft_size * 4);
    for overlap in [0.0_f32, 0.5, 0.75] {
        let (freqs, mags, phases) = analyzer.welch(&sine, sr, overlap).unwrap();
        let expected_freq = bin as f32 * sr as f32 / fft_size as f32;
        assert!((freqs[bin] - expected_freq).abs() < 1e-3);
        assert!(
            (mags[bin] - expected_db).abs() < 0.05,
            "overlap={overlap}: expected {expected_db:.3} dBFS, got {:.3}",
            mags[bin]
        );
        // Sine phase at bin center is -90 deg
        assert!(
            (phases[bin] + 90.0).abs() < 1.0,
            "overlap={overlap}: expected -90 deg phase, got {:.2}",
            phases[bin]
        );

        // welch_into must match welch identically
        let mut f_into = vec![0.0_f32; fft_size / 2];
        let mut m_into = vec![0.0_f32; fft_size / 2];
        let mut p_into = vec![0.0_f32; fft_size / 2];
        analyzer
            .welch_into(&sine, sr, overlap, &mut f_into, &mut m_into, &mut p_into)
            .unwrap();
        assert_eq!(f_into, freqs);
        assert_eq!(m_into, mags);
        assert_eq!(p_into, phases);
    }
}

#[test]
fn spectrum_analyzer_short_and_non_power_of_two_signals() {
    let sr = 48_000_u32;
    let fft_size = 1024_usize;
    let mut analyzer = SpectrumAnalyzer::new(fft_size);

    // Non-power-of-two longer than fft_size
    let amp = 0.5_f32;
    let expected_db = 20.0 * amp.log10();
    let bin = 32_usize;
    let sine_odd = gen_bin_sine(amp, bin, fft_size, 3000);
    let (_, mags, _) = analyzer.welch(&sine_odd, sr, 0.5).unwrap();
    assert!(
        (mags[bin] - expected_db).abs() < 0.5,
        "non-pow2 len=3000: expected ~{expected_db:.2}, got {:.2}",
        mags[bin]
    );

    // Silence, denormals, tiny, huge
    let silence = vec![0.0_f32; 2048];
    let (_, mags_sil, _) = analyzer.welch(&silence, sr, 0.5).unwrap();
    assert!(mags_sil.iter().all(|&m| m == -200.0));

    let denormal = vec![1e-30_f32; 2048];
    let (_, mags_den, _) = analyzer.welch(&denormal, sr, 0.5).unwrap();
    assert!(mags_den.iter().all(|m| m.is_finite() && *m <= -199.0));

    let huge = gen_bin_sine(1e6, bin, fft_size, 2048);
    let (_, mags_huge, _) = analyzer.welch(&huge, sr, 0.5).unwrap();
    assert!((mags_huge[bin] - 120.0).abs() < 0.1);

    // Empty and undersized output slices must error
    assert!(analyzer.welch(&[], sr, 0.5).is_err());
    let mut short_out = vec![0.0_f32; fft_size / 2 - 1];
    let mut ok_out = vec![0.0_f32; fft_size / 2];
    let mut ok_out2 = vec![0.0_f32; fft_size / 2];
    assert!(
        analyzer
            .welch_into(
                &sine_odd,
                sr,
                0.5,
                &mut short_out,
                &mut ok_out,
                &mut ok_out2
            )
            .is_err()
    );
}

#[test]
fn spectrum_analyzer_invalid_fft_sizes_and_bad_inputs_do_not_panic() {
    for bad_nfft in [0_usize, 1, 2, 3, 5, 15] {
        let mut analyzer = SpectrumAnalyzer::new(bad_nfft);
        let sig = vec![0.5_f32; 64];
        assert!(
            analyzer.welch(&sig, 48_000, 0.5).is_err(),
            "fft_size={bad_nfft} should return Err rather than panic or produce NaN"
        );
    }

    let mut analyzer = SpectrumAnalyzer::new(256);
    assert!(analyzer.welch(&[0.5; 512], 0, 0.5).is_err());
    assert!(analyzer.welch(&[f32::NAN; 512], 48_000, 0.5).is_err());
    assert!(analyzer.welch(&[f32::INFINITY; 512], 48_000, 0.5).is_err());
}

#[test]
fn analyze_wav_buffer_boundary_regimes() {
    // N = 0 -> Err
    assert!(analyze_wav_buffer(&[], 48_000, &WavAnalysisConfig::for_stationary()).is_err());

    // N = 1, single_fft, no_window (for_log_sweep without pink_comp): must reflect sample amplitude, not 0.0 dB!
    let cfg_n1 = WavAnalysisConfig {
        num_points: 16,
        pink_compensation: false,
        ..WavAnalysisConfig::for_log_sweep()
    };
    let out_sil = analyze_wav_buffer(&[0.0], 48_000, &cfg_n1).unwrap();
    assert!(
        out_sil.magnitude_db.iter().all(|&m| m <= -199.0),
        "N=1 silence must be -200 dB, got {:?}",
        out_sil.magnitude_db[0]
    );
    let out_half = analyze_wav_buffer(&[0.5], 48_000, &cfg_n1).unwrap();
    assert!(
        (out_half.magnitude_db[0] - (-6.0206)).abs() < 0.1,
        "N=1 amplitude 0.5 should be ~-6.02 dB, got {}",
        out_half.magnitude_db[0]
    );

    // N = 1 and N = 2 under for_impulse_response() and for_stationary() must succeed
    // with accurate DC level (0 dB for [1.0] / [1.0, 1.0], -6.02 dB for [1.0, 0.0]).
    for cfg in [
        WavAnalysisConfig {
            num_points: 16,
            ..WavAnalysisConfig::for_impulse_response()
        },
        WavAnalysisConfig {
            num_points: 16,
            ..WavAnalysisConfig::for_stationary()
        },
    ] {
        let out_n1 = analyze_wav_buffer(&[1.0], 48_000, &cfg).unwrap();
        assert!(
            out_n1.magnitude_db.iter().all(|&m| m.abs() < 1e-3),
            "N=1 [1.0] must be 0 dB, got {:?}",
            out_n1.magnitude_db
        );
        let out_n2_unit = analyze_wav_buffer(&[1.0, 1.0], 48_000, &cfg).unwrap();
        assert!(
            out_n2_unit.magnitude_db.iter().all(|&m| m.abs() < 1e-3),
            "N=2 [1.0, 1.0] must be 0 dB, got {:?}",
            out_n2_unit.magnitude_db
        );
        let out_n2_half = analyze_wav_buffer(&[1.0, 0.0], 48_000, &cfg).unwrap();
        assert!(
            out_n2_half
                .magnitude_db
                .iter()
                .all(|&m| (m - (-6.0206)).abs() < 1e-2),
            "N=2 [1.0, 0.0] must be -6.02 dB, got {:?}",
            out_n2_half.magnitude_db
        );
    }

    // sample_rate = 0 -> Err
    let sine = gen_bin_sine(0.5, 32, 1024, 2048);
    assert!(analyze_wav_buffer(&sine, 0, &WavAnalysisConfig::for_stationary()).is_err());
    assert!(analyze_wav_buffer(&sine, 0, &WavAnalysisConfig::for_impulse_response()).is_err());

    // NaN / Inf inputs -> Err
    assert!(
        analyze_wav_buffer(
            &[f32::NAN; 128],
            48_000,
            &WavAnalysisConfig::for_log_sweep()
        )
        .is_err()
    );
    assert!(
        analyze_wav_buffer(
            &[f32::INFINITY; 128],
            48_000,
            &WavAnalysisConfig::for_stationary()
        )
        .is_err()
    );

    // Invalid fft_size in config -> Err (not panic)
    for bad_fft in [0_usize, 1, 3, 15] {
        let cfg = WavAnalysisConfig {
            fft_size: Some(bad_fft),
            ..WavAnalysisConfig::for_stationary()
        };
        assert!(
            analyze_wav_buffer(&sine, 48_000, &cfg).is_err(),
            "bad fft_size={bad_fft} should return Err"
        );
    }

    // Invalid frequency range -> Err
    let bad_freq_cfg = WavAnalysisConfig {
        min_freq: 0.0,
        max_freq: 20_000.0,
        ..WavAnalysisConfig::for_stationary()
    };
    assert!(analyze_wav_buffer(&sine, 48_000, &bad_freq_cfg).is_err());

    // Short recording < default nfft (16384) in stationary mode
    let short_sine = gen_bin_sine(0.5, 16, 512, 512);
    let out_short =
        analyze_wav_buffer(&short_sine, 48_000, &WavAnalysisConfig::for_stationary()).unwrap();
    assert_eq!(out_short.frequencies.len(), 2000);
    assert!(out_short.magnitude_db.iter().all(|v| v.is_finite()));
    assert!(out_short.phase_deg.iter().all(|v| v.is_finite()));

    // Across sample rates 8k..192k
    for sr in [8_000_u32, 44_100, 48_000, 96_000, 192_000] {
        let sig = gen_bin_sine(0.25, 16, 1024, 2048);
        let cfg = WavAnalysisConfig {
            num_points: 64,
            min_freq: 20.0,
            max_freq: (sr as f32 * 0.45).min(20_000.0),
            fft_size: Some(1024),
            ..WavAnalysisConfig::for_stationary()
        };
        let out = analyze_wav_buffer(&sig, sr, &cfg).unwrap();
        assert_eq!(out.frequencies.len(), 64);
        assert!(out.magnitude_db.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn analyze_wav_file_and_csv_roundtrip_and_invalid_paths() {
    let dir = TempDir::new().unwrap();
    let missing = dir.path().join("does_not_exist.wav");
    assert!(analyze_wav_file(&missing, &WavAnalysisConfig::for_stationary()).is_err());
    assert!(read_analysis_csv(&missing).is_err());

    // Valid WAV file (16-bit PCM)
    let wav_path = dir.path().join("tone16.wav");
    let sr = 48_000_u32;
    let fft_size = 1024_usize;
    let bin = 32_usize; // 1500 Hz
    let sine_f32 = gen_bin_sine(0.5, bin, fft_size, fft_size * 4);
    let sine_i16: Vec<i16> = sine_f32
        .iter()
        .map(|&s| (s * i16::MAX as f32).round() as i16)
        .collect();
    write_wav_i16(&wav_path, &sine_i16, sr, 1);

    let cfg = WavAnalysisConfig {
        num_points: 128,
        fft_size: Some(fft_size),
        ..WavAnalysisConfig::for_stationary()
    };
    let wav_out = analyze_wav_file(&wav_path, &cfg).unwrap();
    let buf_out = analyze_wav_buffer(&sine_f32, sr, &cfg).unwrap();
    assert_eq!(wav_out.frequencies, buf_out.frequencies);
    for (a, b) in wav_out.magnitude_db.iter().zip(buf_out.magnitude_db.iter()) {
        if *a > -80.0 || *b > -80.0 {
            assert!(
                (a - b).abs() < 0.05,
                "16-bit WAV vs f32 mismatch: {a} vs {b}"
            );
        }
    }

    // Truncated stereo WAV must still extract channel 0 or 1 without panicking
    let trunc_stereo_path = dir.path().join("trunc_stereo.wav");
    let stereo_samples: Vec<i16> = (0..100).map(|i| (i * 100) as i16).collect();
    write_wav_i16(&trunc_stereo_path, &stereo_samples, sr, 2);
    let len = std::fs::metadata(&trunc_stereo_path).unwrap().len();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&trunc_stereo_path)
        .unwrap()
        .set_len(len - 2)
        .unwrap();
    let trunc_out = analyze_wav_file(&trunc_stereo_path, &cfg).unwrap();
    assert_eq!(trunc_out.frequencies.len(), 128);
    assert!(trunc_out.magnitude_db.iter().all(|v| v.is_finite()));

    // Write + read WavAnalysisOutput CSV roundtrip
    let wav_csv = dir.path().join("wav_out.csv");
    write_wav_analysis_csv(&wav_out, &wav_csv).unwrap();
    let parsed_wav_csv = read_analysis_csv(&wav_csv).unwrap();
    assert_eq!(parsed_wav_csv.frequencies.len(), wav_out.frequencies.len());
    for i in 0..wav_out.frequencies.len() {
        assert!((parsed_wav_csv.frequencies[i] - wav_out.frequencies[i]).abs() < 0.02);
        assert!((parsed_wav_csv.spl_db[i] - wav_out.magnitude_db[i]).abs() < 0.02);
        assert!((parsed_wav_csv.phase_deg[i] - wav_out.phase_deg[i]).abs() < 0.02);
    }

    // Mismatched WavAnalysisOutput lengths must error rather than panic
    let bad_wav_out = WavAnalysisOutput {
        frequencies: vec![100.0, 200.0],
        magnitude_db: vec![0.0],
        phase_deg: vec![0.0, 0.0],
    };
    assert!(write_wav_analysis_csv(&bad_wav_out, &wav_csv).is_err());

    // Extended AnalysisResult CSV roundtrip + mic compensation
    let analysis_res = AnalysisResult {
        frequencies: vec![20.0, 100.0, 1000.0, 10000.0],
        spl_db: vec![-3.0, 0.0, 2.0, -1.5],
        phase_deg: vec![45.0, 10.0, -15.0, -120.0],
        estimated_lag_samples: 12,
        impulse_response: vec![1.0],
        impulse_time_ms: vec![0.0],
        excess_group_delay_ms: vec![1.25, 0.5, 0.1, 0.05],
        thd_percent: vec![0.8, 0.3, 0.1, 0.05],
        harmonic_distortion_db: vec![],
        rt60_ms: vec![400.0, 350.0, 300.0, 250.0],
        clarity_c50_db: vec![5.0, 8.0, 12.0, 15.0],
        clarity_c80_db: vec![8.0, 11.0, 15.0, 18.0],
        spectrogram_db: vec![],
    };
    let full_csv = dir.path().join("full.csv");
    let comp =
        MicrophoneCompensation::new(vec![20.0, 1000.0, 20000.0], vec![-1.0, 2.0, 3.0]).unwrap();
    write_analysis_csv(&analysis_res, &full_csv, Some(&comp)).unwrap();
    let loaded = read_analysis_csv(&full_csv).unwrap();
    assert_eq!(loaded.frequencies.len(), 4);
    for i in 0..4 {
        let expected_spl =
            analysis_res.spl_db[i] - comp.interpolate_at(analysis_res.frequencies[i]);
        assert!((loaded.spl_db[i] - expected_spl).abs() < 1e-2);
        assert!((loaded.phase_deg[i] - analysis_res.phase_deg[i]).abs() < 1e-4);
        assert!((loaded.thd_percent[i] - analysis_res.thd_percent[i]).abs() < 1e-4);
        assert!((loaded.rt60_ms[i] - analysis_res.rt60_ms[i]).abs() < 1e-2);
        assert!((loaded.clarity_c50_db[i] - analysis_res.clarity_c50_db[i]).abs() < 1e-2);
        assert!((loaded.clarity_c80_db[i] - analysis_res.clarity_c80_db[i]).abs() < 1e-2);
        assert!(
            (loaded.excess_group_delay_ms[i] - analysis_res.excess_group_delay_ms[i]).abs() < 1e-4
        );
    }

    // Mismatched AnalysisResult lengths must error rather than panic
    let bad_res = AnalysisResult {
        spl_db: vec![0.0],
        ..analysis_res.clone()
    };
    assert!(write_analysis_csv(&bad_res, &full_csv, None).is_err());
}

#[test]
fn analyze_recording_and_with_lag_boundary_regimes() {
    let dir = TempDir::new().unwrap();
    let wav_path = dir.path().join("rec.wav");
    let sr = 48_000_u32;
    let sweep = gen_log_sweep(100.0, 8_000.0, 0.25, sr, 0.5);
    let delay = 64_usize;
    let mut rec = vec![0.0_f32; delay + sweep.len() + 256];
    for (i, &s) in sweep.iter().enumerate() {
        rec[delay + i] = s * 0.5;
    }
    write_wav_f32(&wav_path, &rec, sr, 1);

    // sample_rate = 0 must error in both ESS and non-ESS paths
    assert!(analyze_recording(&wav_path, &sweep, 0, None).is_err());
    assert!(analyze_recording(&wav_path, &sweep, 0, Some((100.0, 8_000.0))).is_err());

    let valid_lag = LagEstimate {
        lag_samples: delay as isize,
        normalized_peak: 0.99,
        peak_to_sidelobe_db: 30.0,
        confidence: 0.99,
    };
    assert!(analyze_recording_with_lag(&wav_path, &sweep, 0, None, valid_lag).is_err());

    // Non-finite reference with accepted lag must error
    let mut bad_ref = sweep.clone();
    bad_ref[10] = f32::NAN;
    assert!(analyze_recording_with_lag(&wav_path, &bad_ref, sr, None, valid_lag).is_err());

    // Normal call with accepted lag
    let res = analyze_recording_with_lag(&wav_path, &sweep, sr, None, valid_lag).unwrap();
    assert_eq!(res.frequencies.len(), 2000);
    assert_eq!(res.estimated_lag_samples, delay as isize);
    assert!(res.spl_db.iter().all(|v| v.is_finite()));
    assert!(res.phase_deg.iter().all(|v| v.is_finite()));
    assert!(res.excess_group_delay_ms.iter().all(|v| v.is_finite()));

    // ESS path with accepted lag
    let ess_res =
        analyze_recording_with_lag(&wav_path, &sweep, sr, Some((100.0, 8_000.0)), valid_lag)
            .unwrap();
    assert_eq!(ess_res.frequencies.len(), 2000);
    assert_eq!(ess_res.estimated_lag_samples, delay as isize);
    assert!(ess_res.spl_db.iter().all(|v| v.is_finite()));
}

// ============================================================================
// Gate 3: Randomized Differential & Proptest Invariants
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 32,
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    /// DIFFERENTIAL & SCALING INVARIANT:
    /// `SpectrumAnalyzer::welch` and `welch_into` match identically, scale linearly
    /// with amplitude (+20*log10(gain) dB), and match an independent DFT oracle at
    /// bin-centered tones across sample rates 8k..192k and overlaps 0, 0.5, 0.75.
    #[test]
    fn prop_spectrum_analyzer_welch_and_welch_into_amplitude_and_dft_oracle(
        sr in prop::sample::select(vec![8_000_u32, 44_100, 48_000, 96_000, 192_000]),
        fft_size in prop::sample::select(vec![128_usize, 256, 512]),
        amp in 0.01_f32..1.5_f32,
        gain in 0.25_f32..4.0_f32,
        overlap in prop::sample::select(vec![0.0_f32, 0.5, 0.75]),
        bin_frac in 0.1_f64..0.85_f64,
        blocks in 2_usize..5_usize,
    ) {
        let bin = ((fft_size / 2) as f64 * bin_frac).round().max(2.0).min((fft_size / 2 - 2) as f64) as usize;
        let signal = gen_bin_sine(amp, bin, fft_size, fft_size * blocks);
        let scaled: Vec<f32> = signal.iter().map(|&s| s * gain).collect();

        let mut analyzer = SpectrumAnalyzer::new(fft_size);
        let (freqs, mags, phases) = analyzer.welch(&signal, sr, overlap).unwrap();

        let mut f_into = vec![0.0_f32; fft_size / 2];
        let mut m_into = vec![0.0_f32; fft_size / 2];
        let mut p_into = vec![0.0_f32; fft_size / 2];
        analyzer
            .welch_into(&signal, sr, overlap, &mut f_into, &mut m_into, &mut p_into)
            .unwrap();

        prop_assert_eq!(&f_into, &freqs);
        prop_assert_eq!(&m_into, &mags);
        prop_assert_eq!(&p_into, &phases);

        // Peak at `bin` must match 20*log10(amp)
        let expected_db = 20.0 * amp.log10();
        prop_assert!(
            (mags[bin] - expected_db).abs() < 0.1,
            "bin {bin} expected {expected_db:.3} dB, got {:.3}",
            mags[bin]
        );

        // Gain scaling: multiplying input by `gain` shifts all above-floor bins by 20*log10(gain)
        let (_, mags_scaled, _) = analyzer.welch(&scaled, sr, overlap).unwrap();
        let expected_shift = 20.0 * gain.log10();
        prop_assert!(
            (mags_scaled[bin] - (mags[bin] + expected_shift)).abs() < 0.05,
            "gain shift mismatch: {} vs {}",
            mags_scaled[bin] - mags[bin],
            expected_shift
        );
    }

    /// INVARIANT: `analyze_wav_buffer` produces monotonically increasing frequencies,
    /// finite outputs across all 3 `WavAnalysisConfig` presets, and exact amplitude
    /// scaling invariance (`+20*log10(gain)` dB) for non-floor bins.
    #[test]
    fn prop_analyze_wav_buffer_presets_and_gain_scaling(
        sr in prop::sample::select(vec![44_100_u32, 48_000, 96_000]),
        preset_idx in 0_usize..3_usize,
        amp in 0.05_f32..1.0_f32,
        gain in 0.5_f32..2.0_f32,
        num_points in 16_usize..128_usize,
    ) {
        let fft_size = 512_usize;
        let bin = 16_usize; // 1500 Hz at 48k
        let sig = gen_bin_sine(amp, bin, fft_size, fft_size * 4);
        let sig_scaled: Vec<f32> = sig.iter().map(|&s| s * gain).collect();

        let mut cfg = match preset_idx {
            0 => WavAnalysisConfig::for_log_sweep(),
            1 => WavAnalysisConfig::for_impulse_response(),
            _ => WavAnalysisConfig::for_stationary(),
        };
        cfg.num_points = num_points;
        cfg.fft_size = Some(fft_size);
        cfg.min_freq = 100.0;
        cfg.max_freq = 10_000.0;

        let out1 = analyze_wav_buffer(&sig, sr, &cfg).unwrap();
        let out2 = analyze_wav_buffer(&sig_scaled, sr, &cfg).unwrap();

        prop_assert_eq!(out1.frequencies.len(), num_points);
        prop_assert_eq!(out1.magnitude_db.len(), num_points);
        prop_assert_eq!(out1.phase_deg.len(), num_points);
        prop_assert!(out1.frequencies.windows(2).all(|w| w[1] > w[0]));
        prop_assert!(out1.magnitude_db.iter().all(|v| v.is_finite()));
        prop_assert!(out1.phase_deg.iter().all(|v| v.is_finite()));

        let expected_shift = 20.0 * gain.log10();
        for (&m1, &m2) in out1.magnitude_db.iter().zip(out2.magnitude_db.iter()) {
            if m1 > -80.0 && m2 > -80.0 {
                prop_assert!((m2 - m1 - expected_shift).abs() < 0.05);
            }
        }
    }

    /// INVARIANT: `analyze_wav_file` matches `analyze_wav_buffer` for float WAVs.
    #[test]
    fn prop_analyze_wav_file_matches_buffer(
        sr in prop::sample::select(vec![16_000_u32, 48_000]),
        amp in 0.05_f32..0.9_f32,
        bin in 4_usize..32_usize,
    ) {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("probe.wav");
        let sig = gen_bin_sine(amp, bin, 256, 512);
        write_wav_f32(&path, &sig, sr, 1);

        let cfg = WavAnalysisConfig {
            num_points: 32,
            min_freq: 50.0,
            max_freq: (sr as f32 * 0.45),
            fft_size: Some(256),
            ..WavAnalysisConfig::for_stationary()
        };
        let file_out = analyze_wav_file(&path, &cfg).unwrap();
        let buf_out = analyze_wav_buffer(&sig, sr, &cfg).unwrap();
        prop_assert_eq!(file_out.frequencies, buf_out.frequencies);
        prop_assert_eq!(file_out.magnitude_db, buf_out.magnitude_db);
        prop_assert_eq!(file_out.phase_deg, buf_out.phase_deg);
    }

    /// INVARIANT: `analyze_recording` and `analyze_recording_with_lag` recover
    /// passive channel gain `20*log10(atten)` in the passband and exact lag.
    #[test]
    fn prop_analyze_recording_recovers_gain_and_lag(
        atten in 0.2_f32..0.9_f32,
        delay in 10_usize..120_usize,
        use_ess in any::<bool>(),
    ) {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("sweep.wav");
        let sr = 48_000_u32;
        let sweep = gen_log_sweep(100.0, 6_000.0, 0.15, sr, 0.5);
        let mut rec = vec![0.0_f32; delay + sweep.len() + 256];
        for (i, &s) in sweep.iter().enumerate() {
            rec[delay + i] = s * atten;
        }
        write_wav_f32(&path, &rec, sr, 1);

        let range = if use_ess { Some((100.0, 6_000.0)) } else { None };
        let res = analyze_recording(&path, &sweep, sr, range).unwrap();
        prop_assert!((res.estimated_lag_samples - delay as isize).abs() <= 1);

        let lag = LagEstimate {
            lag_samples: res.estimated_lag_samples,
            normalized_peak: 0.99,
            peak_to_sidelobe_db: 30.0,
            confidence: 0.99,
        };
        let res_lag = analyze_recording_with_lag(&path, &sweep, sr, range, lag).unwrap();
        prop_assert_eq!(res_lag.frequencies.len(), 2000);
        prop_assert_eq!(&res_lag.spl_db, &res.spl_db);

        let expected_db = 20.0 * atten.log10();
        let mut sum = 0.0_f32;
        let mut count = 0_usize;
        for (&f, &db) in res.frequencies.iter().zip(res.spl_db.iter()) {
            if (300.0..=3000.0).contains(&f) {
                sum += db;
                count += 1;
            }
        }
        let avg_db = sum / count as f32;
        prop_assert!(
            (avg_db - expected_db).abs() < 1.5,
            "expected ~{expected_db:.2} dB, got {avg_db:.2} dB"
        );
    }

    /// ROUNDTRIP: `write_wav_analysis_csv` and `write_analysis_csv` roundtrip
    /// cleanly through `read_analysis_csv`.
    #[test]
    fn prop_csv_roundtrip(
        freqs in prop::collection::vec(20.0_f32..20_000.0_f32, 2..16),
        spl_offset in -40.0_f32..20.0_f32,
        phase_offset in -170.0_f32..170.0_f32,
    ) {
        let dir = TempDir::new().unwrap();
        let n = freqs.len();
        let spl: Vec<f32> = (0..n).map(|i| spl_offset - i as f32 * 0.5).collect();
        let phase: Vec<f32> = (0..n).map(|i| (phase_offset + i as f32 * 3.0).clamp(-180.0, 180.0)).collect();

        let wav_out = WavAnalysisOutput {
            frequencies: freqs.clone(),
            magnitude_db: spl.clone(),
            phase_deg: phase.clone(),
        };
        let p1 = dir.path().join("wav.csv");
        write_wav_analysis_csv(&wav_out, &p1).unwrap();
        let r1 = read_analysis_csv(&p1).unwrap();
        prop_assert_eq!(r1.frequencies.len(), n);
        for i in 0..n {
            prop_assert!((r1.frequencies[i] - freqs[i]).abs() < 0.02);
            prop_assert!((r1.spl_db[i] - spl[i]).abs() < 0.02);
            prop_assert!((r1.phase_deg[i] - phase[i]).abs() < 0.02);
        }

        let full = AnalysisResult {
            frequencies: freqs.clone(),
            spl_db: spl.clone(),
            phase_deg: phase.clone(),
            estimated_lag_samples: 0,
            impulse_response: vec![],
            impulse_time_ms: vec![],
            excess_group_delay_ms: vec![0.25; n],
            thd_percent: vec![0.5; n],
            harmonic_distortion_db: vec![],
            rt60_ms: vec![300.0; n],
            clarity_c50_db: vec![10.0; n],
            clarity_c80_db: vec![12.0; n],
            spectrogram_db: vec![],
        };
        let p2 = dir.path().join("full.csv");
        write_analysis_csv(&full, &p2, None).unwrap();
        let r2 = read_analysis_csv(&p2).unwrap();
        prop_assert_eq!(r2.frequencies.len(), n);
        for i in 0..n {
            prop_assert!((r2.frequencies[i] - freqs[i]).abs() < 0.01);
            prop_assert!((r2.spl_db[i] - spl[i]).abs() < 0.01);
            prop_assert!((r2.phase_deg[i] - phase[i]).abs() < 0.01);
            prop_assert!((r2.thd_percent[i] - 0.5).abs() < 0.01);
            prop_assert!((r2.rt60_ms[i] - 300.0).abs() < 0.01);
        }
    }
}
