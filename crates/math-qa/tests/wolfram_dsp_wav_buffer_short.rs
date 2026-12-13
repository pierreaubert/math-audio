//! Wolfram cross-check: `analyze_wav_buffer` on single-sample (N=1) and short
//! stationary (N=512 < 16384) buffers.
//!
//! Oracle: `wolfram/dsp_wav_buffer_short.wls`.

use math_audio_dsp::analysis::{WavAnalysisConfig, analyze_wav_buffer};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "dsp_wav_buffer_short";
const CASE_ID: &str = "math-qa.dsp-wav-buffer-short.v1";
const TOL_DB: f64 = 1e-2;

#[test]
fn wolfram_dsp_wav_buffer_short() {
    let Some(ref_json) = reference(CASE, "dsp_wav_buffer_short.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let n1_amp: f64 = serde_json::from_value(ref_json["n1_amp"].clone()).unwrap();
    let n1_dc_db: f64 = serde_json::from_value(ref_json["n1_dc_db"].clone()).unwrap();
    let n1_silence_db: f64 = serde_json::from_value(ref_json["n1_silence_db"].clone()).unwrap();
    let pink_freqs: Vec<f64> = serde_json::from_value(ref_json["n1_pink_freqs"].clone()).unwrap();
    let pink_db: Vec<f64> = serde_json::from_value(ref_json["n1_pink_db"].clone()).unwrap();
    let n1_unit_db: f64 = serde_json::from_value(ref_json["n1_unit_db"].clone()).unwrap();
    let n2_unit_db: f64 = serde_json::from_value(ref_json["n2_unit_db"].clone()).unwrap();
    let n2_half_db: f64 = serde_json::from_value(ref_json["n2_half_db"].clone()).unwrap();
    let short_sr_f64: f64 = serde_json::from_value(ref_json["short_sr"].clone()).unwrap();
    let short_sr = short_sr_f64 as u32;
    let short_n: usize = serde_json::from_value(ref_json["short_n"].clone()).unwrap();
    let short_mag_db: Vec<f64> = serde_json::from_value(ref_json["short_mag_db"].clone()).unwrap();

    // 1. N = 1 single-FFT without pink compensation
    let cfg_n1 = WavAnalysisConfig {
        num_points: 3,
        min_freq: 100.0,
        max_freq: 10_000.0,
        pink_compensation: false,
        ..WavAnalysisConfig::for_log_sweep()
    };
    let out_amp = analyze_wav_buffer(&[n1_amp as f32], 48_000, &cfg_n1).unwrap();
    let out_sil = analyze_wav_buffer(&[0.0_f32], 48_000, &cfg_n1).unwrap();

    let mut max_err = 0.0_f64;
    for (i, &m) in out_amp.magnitude_db.iter().enumerate() {
        let got = f64::from(m);
        assert_close_abs(got, n1_dc_db, TOL_DB, &format!("n1_amp[{i}]"));
        max_err = max_err.max((got - n1_dc_db).abs());
    }
    for (i, &m) in out_sil.magnitude_db.iter().enumerate() {
        let got = f64::from(m);
        assert_close_abs(got, n1_silence_db, TOL_DB, &format!("n1_sil[{i}]"));
        max_err = max_err.max((got - n1_silence_db).abs());
    }

    // 2. N = 1 single-FFT with pink compensation (+10 log10(f / 1000))
    let cfg_pink = WavAnalysisConfig {
        num_points: pink_freqs.len(),
        min_freq: pink_freqs[0] as f32,
        max_freq: pink_freqs[pink_freqs.len() - 1] as f32,
        ..WavAnalysisConfig::for_log_sweep()
    };
    let out_pink = analyze_wav_buffer(&[n1_amp as f32], 48_000, &cfg_pink).unwrap();
    for (i, (&got_f32, &want)) in out_pink.magnitude_db.iter().zip(&pink_db).enumerate() {
        let got = f64::from(got_f32);
        assert_close_abs(got, want, TOL_DB, &format!("n1_pink[{i}]"));
        max_err = max_err.max((got - want).abs());
    }

    // 2b. N = 1, 2 degenerate impulse-response and stationary presets
    let cfg_ir = WavAnalysisConfig {
        num_points: 4,
        min_freq: 100.0,
        max_freq: 10_000.0,
        ..WavAnalysisConfig::for_impulse_response()
    };
    let cfg_stat_short = WavAnalysisConfig {
        num_points: 4,
        min_freq: 100.0,
        max_freq: 10_000.0,
        ..WavAnalysisConfig::for_stationary()
    };
    for (label, samples, cfg, want) in [
        ("ir_n1_unit", [1.0_f32].as_slice(), &cfg_ir, n1_unit_db),
        ("ir_n2_unit", [1.0_f32, 1.0].as_slice(), &cfg_ir, n2_unit_db),
        ("ir_n2_half", [1.0_f32, 0.0].as_slice(), &cfg_ir, n2_half_db),
        (
            "stat_n1_unit",
            [1.0_f32].as_slice(),
            &cfg_stat_short,
            n1_unit_db,
        ),
        (
            "stat_n2_unit",
            [1.0_f32, 1.0].as_slice(),
            &cfg_stat_short,
            n2_unit_db,
        ),
        (
            "stat_n2_half",
            [1.0_f32, 0.0].as_slice(),
            &cfg_stat_short,
            n2_half_db,
        ),
    ] {
        let out = analyze_wav_buffer(samples, 48_000, cfg)
            .unwrap_or_else(|e| panic!("{label} failed: {e}"));
        for (i, &m) in out.magnitude_db.iter().enumerate() {
            let got = f64::from(m);
            assert_close_abs(got, want, TOL_DB, &format!("{label}[{i}]"));
            max_err = max_err.max((got - want).abs());
        }
    }

    // 3. Short stationary (N = 512 < 16384) two-tone with default fft_size = None
    let signal: Vec<f32> = (0..short_n)
        .map(|i| {
            let t = i as f64 / f64::from(short_sr);
            (0.5 * (2.0 * std::f64::consts::PI * 1500.0 * t).sin()
                + 0.25 * (2.0 * std::f64::consts::PI * 6000.0 * t).sin()) as f32
        })
        .collect();
    let cfg_short = WavAnalysisConfig {
        num_points: 3,
        min_freq: 1500.0,
        max_freq: 6000.0,
        ..WavAnalysisConfig::for_stationary()
    };
    let out_short = analyze_wav_buffer(&signal, short_sr, &cfg_short).unwrap();
    // Peak tones at 1500 Hz and 6000 Hz
    for idx in [0_usize, 2] {
        let got = f64::from(out_short.magnitude_db[idx]);
        let want = short_mag_db[idx];
        assert_close_abs(got, want, TOL_DB, &format!("short_tone[{idx}]"));
        max_err = max_err.max((got - want).abs());
    }
    // Mid-band bin 3000 Hz: Hann sidelobes are suppressed below -80 dB (oracle ~-108 dB)
    let got_mid = f64::from(out_short.magnitude_db[1]);
    assert!(
        got_mid <= -80.0,
        "3000 Hz mid-band sidelobe leaked at {got_mid:.2} dB (oracle {:.2} dB)",
        short_mag_db[1]
    );

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "dB".to_string(),
        error: max_err,
        tolerance: TOL_DB,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
