//! ECMA-418-2 Sottek Hearing Model and FA2026 000235 JND verification tests.

use super::*;
use crate::signals::gen_pink_noise_seeded;
use std::f64::consts::PI;

fn gen_am_tone(fc_hz: f64, fmod_hz: f64, mod_depth: f64, duration_s: f64, fs_hz: f64) -> Vec<f64> {
    let n = (duration_s * fs_hz).round() as usize;
    (0..n)
        .map(|i| {
            let t = i as f64 / fs_hz;
            let env = 1.0 + mod_depth * (2.0 * PI * fmod_hz * t).cos();
            let ramp = if i < (0.01 * fs_hz) as usize {
                let x = i as f64 / (0.01 * fs_hz);
                0.5 * (1.0 - (PI * x).cos())
            } else if i > n.saturating_sub((0.01 * fs_hz) as usize) {
                let x = (n - 1 - i) as f64 / (0.01 * fs_hz);
                0.5 * (1.0 - (PI * x).cos())
            } else {
                1.0
            };
            ramp * env * (2.0 * PI * fc_hz * t).sin()
        })
        .collect()
}

fn gen_bandlimited_pink_noise(duration_s: f64, fs_hz: f64, seed: u64) -> Vec<f64> {
    let raw_f32 = gen_pink_noise_seeded(1.0, fs_hz.round() as u32, duration_s as f32, seed);
    let n = raw_f32.len();
    let raw: Vec<f64> = raw_f32.into_iter().map(f64::from).collect();
    // 2nd-order Butterworth bandpass 100 Hz .. 10 kHz (forward-backward zero-phase style).
    let hp = biquad_hpf(100.0, fs_hz);
    let lp = biquad_lpf(10_000.0_f64.min(0.45 * fs_hz), fs_hz);
    let mut y = vec![0.0_f64; n];
    apply_biquad(&raw, &mut y, &hp);
    let mut y2 = vec![0.0_f64; n];
    apply_biquad(&y, &mut y2, &lp);
    y2
}

fn biquad_hpf(fc: f64, fs: f64) -> [f64; 5] {
    let w0 = 2.0 * PI * fc / fs;
    let c = w0.cos();
    let a = w0.sin() / std::f64::consts::SQRT_2;
    let a0 = 1.0 + a;
    [
        0.5 * (1.0 + c) / a0,
        -(1.0 + c) / a0,
        0.5 * (1.0 + c) / a0,
        (-2.0 * c) / a0,
        (1.0 - a) / a0,
    ]
}

fn biquad_lpf(fc: f64, fs: f64) -> [f64; 5] {
    let w0 = 2.0 * PI * fc / fs;
    let c = w0.cos();
    let a = w0.sin() / std::f64::consts::SQRT_2;
    let a0 = 1.0 + a;
    [
        0.5 * (1.0 - c) / a0,
        (1.0 - c) / a0,
        0.5 * (1.0 - c) / a0,
        (-2.0 * c) / a0,
        (1.0 - a) / a0,
    ]
}

fn apply_biquad(inp: &[f64], out: &mut [f64], c: &[f64; 5]) {
    let (mut z1, mut z2) = (0.0, 0.0);
    for (&x, dst) in inp.iter().zip(out.iter_mut()) {
        let y = c[0] * x + z1;
        z1 = c[1] * x - c[3] * y + z2;
        z2 = c[2] * x - c[4] * y;
        *dst = y;
    }
}

#[test]
fn ecma418_roughness_calibration_1khz_60db_70hz_am_and_mthres() {
    let fs = 48_000.0;
    let sig_m1 = gen_am_tone(1_000.0, 70.0, 1.0, 2.0, fs);
    let res_m1 = analyze_ecma418(&sig_m1, fs, CalibrationRef::NormalizeSignalToSplDb(60.0))
        .expect("ecma418 m=1.0");
    assert!(
        (res_m1.roughness_r90_asper - 1.00).abs() <= 0.05,
        "1 kHz 60 dB 70 Hz AM (m=1.0) must calibrate to 1.00 +- 0.05 asper, got {:.4}",
        res_m1.roughness_r90_asper
    );

    let sig_m01 = gen_am_tone(1_000.0, 70.0, 0.100, 2.0, fs);
    let res_m01 = analyze_ecma418(&sig_m01, fs, CalibrationRef::NormalizeSignalToSplDb(60.0))
        .expect("ecma418 m=0.100");
    assert!(
        (0.035..=0.055).contains(&res_m01.roughness_r90_asper),
        "1 kHz 60 dB 70 Hz AM (m_thres=0.100) must lie in [0.035, 0.055] asper, got {:.4}",
        res_m01.roughness_r90_asper
    );
}

#[test]
fn ecma418_pink_noise_60db_baseline_and_inaudible_verdict() {
    let fs = 48_000.0;
    for &seed in &[42_u64, 7, 1337] {
        let pink = gen_bandlimited_pink_noise(2.0, fs, seed);
        let res = analyze_ecma418(&pink, fs, CalibrationRef::NormalizeSignalToSplDb(60.0))
            .expect("ecma418 pink noise");
        assert!(
            (0.015..=0.035).contains(&res.roughness_r90_asper),
            "seed={seed}: unmodulated 100 Hz-10 kHz pink noise at 60 dB SPL must yield R_90 in [0.015, 0.035] asper, got {:.4}",
            res.roughness_r90_asper
        );
        let verdict = evaluate_roughness_audibility(
            res.roughness_r90_asper,
            0.030,
            RoughnessStimulusClass::BroadbandPink,
        );
        assert_eq!(verdict.verdict, RoughnessVerdict::Inaudible);
        assert!(
            res.tonality_tuhms < 0.10,
            "seed={seed}: pink noise tonality={:.4}",
            res.tonality_tuhms
        );
    }

    // 100 Hz AM pink noise at m=0.40 should clearly exceed unmodulated baseline.
    let pink = gen_bandlimited_pink_noise(2.0, fs, 42);
    let mod_pink: Vec<f64> = pink
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let t = i as f64 / fs;
            x * (1.0 + 0.40 * (2.0 * PI * 100.0 * t).cos())
        })
        .collect();
    let res_mod = analyze_ecma418(&mod_pink, fs, CalibrationRef::NormalizeSignalToSplDb(60.0))
        .expect("modulated pink noise");
    assert!(
        res_mod.roughness_r90_asper > 0.20,
        "100 Hz AM pink noise m=0.40 should be clearly rough (>0.20), got {:.4}",
        res_mod.roughness_r90_asper
    );
}

#[test]
fn ecma418_tonality_40db_1khz_and_level_dependence_000242() {
    let fs = 48_000.0;
    let tone = gen_am_tone(1_000.0, 70.0, 0.0, 1.5, fs);
    let res40 = analyze_ecma418(&tone, fs, CalibrationRef::NormalizeSignalToSplDb(40.0))
        .expect("1 kHz 40 dB tone");
    assert!(
        (res40.loudness_sone - 1.0).abs() <= 0.15,
        "1 kHz 40 dB tone loudness={:.4}",
        res40.loudness_sone
    );
    assert!(
        (res40.tonality_tuhms - 1.0).abs() <= 0.10,
        "1 kHz 40 dB tone must yield 1.0 +- 0.1 tu_HMS, got {:.4}",
        res40.tonality_tuhms
    );

    // 000242: tone + pink noise at constant tone-to-noise ratio increases tu_HMS with overall SPL.
    let pink = gen_bandlimited_pink_noise(1.5, fs, 99);
    let pink_rms = (pink.iter().map(|&x| x * x).sum::<f64>() / pink.len() as f64).sqrt();
    let mix: Vec<f64> = tone
        .iter()
        .zip(pink.iter())
        .map(|(&t, &n)| t + 0.5 * (n / pink_rms))
        .collect();
    let r_40 = analyze_ecma418(&mix, fs, CalibrationRef::NormalizeSignalToSplDb(40.0)).unwrap();
    let r_60 = analyze_ecma418(&mix, fs, CalibrationRef::NormalizeSignalToSplDb(60.0)).unwrap();
    let r_80 = analyze_ecma418(&mix, fs, CalibrationRef::NormalizeSignalToSplDb(80.0)).unwrap();
    assert!(
        r_60.tonality_tuhms > r_40.tonality_tuhms && r_80.tonality_tuhms > r_60.tonality_tuhms,
        "000242 level dependence failed: 40dB={:.3}, 60dB={:.3}, 80dB={:.3}",
        r_40.tonality_tuhms,
        r_60.tonality_tuhms,
        r_80.tonality_tuhms
    );
}

#[test]
fn ecma418_sample_rate_invariance_16_to_384khz_and_sharpness_split() {
    for &fs in &[16_000.0, 44_100.0, 48_000.0, 96_000.0, 192_000.0, 384_000.0] {
        let sig = gen_am_tone(1_000.0, 70.0, 1.0, 1.5, fs);
        let res = analyze_ecma418(&sig, fs, CalibrationRef::NormalizeSignalToSplDb(60.0))
            .expect("analyze across sample rates");
        assert!(
            (res.roughness_r90_asper - 1.00).abs() <= 0.05,
            "fs={fs}: expected R_90 ~ 1.00 +- 0.05, got {:.4}",
            res.roughness_r90_asper
        );
        assert!(res.tonal_sharpness_acum.is_finite() && res.tonal_sharpness_acum > 0.0);
        assert!(res.noise_sharpness_acum.is_finite());
        assert!(res.total_sharpness_acum.is_finite() && res.total_sharpness_acum > 0.0);
    }

    // High-frequency tone vs low-frequency noise sharpness (000754).
    let fs = 48_000.0;
    let hi_tone = gen_am_tone(4_500.0, 70.0, 0.0, 1.0, fs);
    let r_hi = analyze_ecma418(&hi_tone, fs, CalibrationRef::NormalizeSignalToSplDb(60.0)).unwrap();
    let lo_pink = gen_bandlimited_pink_noise(1.0, fs, 7);
    let r_lo = analyze_ecma418(&lo_pink, fs, CalibrationRef::NormalizeSignalToSplDb(60.0)).unwrap();
    assert!(
        r_hi.tonal_sharpness_acum > r_lo.noise_sharpness_acum,
        "4.5 kHz tonal sharpness ({:.3}) should exceed broadband pink noise sharpness ({:.3})",
        r_hi.tonal_sharpness_acum,
        r_lo.noise_sharpness_acum
    );
    assert_eq!(tonal_sharpness_acum(&[0.0; ECMA_BAND_COUNT]), 0.0);
    assert_eq!(noise_sharpness_acum(&[0.0; ECMA_BAND_COUNT]), 0.0);
}

#[test]
fn jnd_table1_000235_and_verdict_states() {
    assert!(
        (roughness_jnd_ecma_asper(0.000, RoughnessStimulusClass::TonalOrDecay) - 0.045).abs()
            < 1e-12
    );
    assert!(
        (roughness_jnd_ecma_asper(0.359, RoughnessStimulusClass::TonalOrDecay) - 0.096).abs()
            < 1e-12
    );
    assert!(
        (roughness_jnd_ecma_asper(0.809, RoughnessStimulusClass::TonalOrDecay) - 0.108).abs()
            < 1e-12
    );

    assert!(
        (roughness_jnd_ecma_asper(0.024, RoughnessStimulusClass::BroadbandPink) - 0.049).abs()
            < 1e-12
    );
    assert!(
        (roughness_jnd_ecma_asper(0.534, RoughnessStimulusClass::BroadbandPink) - 0.107).abs()
            < 1e-12
    );
    assert!(
        (roughness_jnd_ecma_asper(0.997, RoughnessStimulusClass::BroadbandPink) - 0.211).abs()
            < 1e-12
    );

    assert!(
        (roughness_jnd_ecma_asper(0.002, RoughnessStimulusClass::ComplexTonalMasking) - 0.026)
            .abs()
            < 1e-12
    );
    assert!(
        (roughness_jnd_ecma_asper(0.383, RoughnessStimulusClass::ComplexTonalMasking) - 0.138)
            .abs()
            < 1e-12
    );
    assert!(
        (roughness_jnd_ecma_asper(0.570, RoughnessStimulusClass::ComplexTonalMasking) - 0.056)
            .abs()
            < 1e-12
    );

    let v_inaud = evaluate_roughness_audibility(0.03, 0.04, RoughnessStimulusClass::TonalOrDecay);
    assert_eq!(v_inaud.verdict, RoughnessVerdict::Inaudible);

    let v_imp = evaluate_roughness_audibility(0.359, 0.300, RoughnessStimulusClass::TonalOrDecay);
    assert_eq!(v_imp.verdict, RoughnessVerdict::ImperceptibleDelta);

    let v_just = evaluate_roughness_audibility(0.359, 0.220, RoughnessStimulusClass::TonalOrDecay);
    assert_eq!(v_just.verdict, RoughnessVerdict::JustAudibleDelta);

    let v_good = evaluate_roughness_audibility(0.359, 0.100, RoughnessStimulusClass::TonalOrDecay);
    assert_eq!(v_good.verdict, RoughnessVerdict::ClearlyAudibleImprovement);

    let v_bad = evaluate_roughness_audibility(0.359, 0.600, RoughnessStimulusClass::TonalOrDecay);
    assert_eq!(v_bad.verdict, RoughnessVerdict::ClearlyAudibleRegression);
}

#[test]
fn ecma418_prepared_workspace_reuses_buffers() {
    let fs = 48_000.0;
    let sig = gen_am_tone(1_000.0, 70.0, 1.0, 1.5, fs);
    let mut analyzer = Ecma418Analyzer::new(fs, EarFieldMode::FreeField).unwrap();
    analyzer.prepare(sig.len());
    let r1 = analyzer
        .analyze(&sig, CalibrationRef::NormalizeSignalToSplDb(60.0))
        .unwrap();
    let r2 = analyzer
        .analyze(&sig, CalibrationRef::NormalizeSignalToSplDb(60.0))
        .unwrap();
    assert!((r1.roughness_r90_asper - r2.roughness_r90_asper).abs() < 1e-12);
    assert!((r1.tonality_tuhms - r2.tonality_tuhms).abs() < 1e-12);
}
