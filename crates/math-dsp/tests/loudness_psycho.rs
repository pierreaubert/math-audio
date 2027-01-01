//! Phase 4 property-based, differential, and boundary tests for Shard 11:
//! `replaygain`, `binaural_loudness`, and `psychoacoustics`.
//!
//! Covers every untested public entry point in SPEC.md Shard 11:
//! - `ReplayGainAnalyzer::{new, add_frames_f32, finalize, finalize_extended,
//!   gating_blocks_above_absolute_gate}`, `compute_album_gain`, `compute_album_gain_pooled`
//! - `BinauralDownmix::{from_matrix, bs775, channels, coeffs}`,
//!   `BinauralLoudness::{new, with_mode, sample_rate, add_interleaved_f32,
//!   add_separate_f32, add_surround_f32, momentary_lufs, shortterm_lufs,
//!   integrated_lufs, sample_peak, true_peak, finish_true_peak, snapshot, reset}`,
//!   `measure_binaural`, `measure_binaural_from_surround`
//! - `psychoacoustics::{iso226_hearing_threshold_db, ltass_program_weight_db,
//!   PsychoacousticFeatures::from_response, critical_bandwidth, bark_spectrum,
//!   excitation_pattern, specific_loudness, specific_loudness_ltass, total_loudness,
//!   spectral_roughness, roughness_from_spectrum, convolve_time_domain,
//!   convolve_stereo_hrtf}`

use math_audio_dsp::binaural_loudness::{
    BinauralChannel, BinauralDownmix, BinauralLoudness, SurroundLayout, measure_binaural,
    measure_binaural_from_surround,
};
use math_audio_dsp::ebur128::Mode;
#[allow(
    deprecated,
    reason = "verify legacy spectral_roughness parity against roughness_from_spectrum"
)]
use math_audio_dsp::psychoacoustics::spectral_roughness;
use math_audio_dsp::psychoacoustics::{
    BARK_CENTER_FREQUENCIES, PsychoacousticFeatures, bark_spectrum, convolve_stereo_hrtf,
    convolve_time_domain, critical_bandwidth, excitation_pattern, iso226_hearing_threshold_db,
    ltass_program_weight_db, roughness_from_spectrum, specific_loudness, specific_loudness_ltass,
    total_loudness,
};
use math_audio_dsp::replaygain::{
    ReplayGainAnalyzer, compute_album_gain, compute_album_gain_pooled,
};
use proptest::prelude::*;
use std::f64::consts::PI;

fn gen_sine_interleaved(
    channels: usize,
    freq_hz: f64,
    amp: f32,
    sr: u32,
    frames: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; frames * channels];
    for i in 0..frames {
        let s = (2.0 * PI * freq_hz * i as f64 / f64::from(sr)).sin() as f32 * amp;
        for ch in 0..channels {
            out[i * channels + ch] = s;
        }
    }
    out
}

fn naive_conv(signal: &[f64], impulse: &[f64]) -> Vec<f64> {
    if signal.is_empty() || impulse.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0.0_f64; signal.len() + impulse.len() - 1];
    for (i, &x) in signal.iter().enumerate() {
        for (j, &h) in impulse.iter().enumerate() {
            out[i + j] += x * h;
        }
    }
    out
}

fn sum_aligned_ref(a: &[f64], b: &[f64]) -> Vec<f64> {
    let n = a.len().max(b.len());
    (0..n)
        .map(|i| a.get(i).copied().unwrap_or(0.0) + b.get(i).copied().unwrap_or(0.0))
        .collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// REPLAYGAIN SCALING & ALBUM POOLING:
    /// Scaling input amplitude by `scale` shifts track gain and both album gains
    /// by `-20 * log10(scale)` and scales `peak` by `scale`. For a single-track
    /// album, `compute_album_gain` and `compute_album_gain_pooled` match `finalize`.
    #[test]
    fn replaygain_scaling_and_album_pooling(
        sr in prop::sample::select(vec![8_000u32, 16_000, 44_100, 48_000, 96_000, 192_000]),
        channels in prop::sample::select(vec![1u32, 2, 6]),
        freq_hz in 250.0_f64..3_000.0_f64,
        scale in 0.25_f32..2.5_f32,
    ) {
        let frames = (sr as usize) / 2; // 500 ms (> 400 ms gating block)
        let base_amp = 0.25_f32;
        let base = gen_sine_interleaved(channels as usize, freq_hz, base_amp, sr, frames);
        let scaled: Vec<f32> = base.iter().map(|&x| x * scale).collect();

        let mut rg1 = ReplayGainAnalyzer::new(channels, sr).unwrap();
        rg1.add_frames_f32(&base).unwrap();
        let info1 = rg1.finalize().unwrap();
        let ext1 = rg1.finalize_extended().unwrap();
        let blocks1 = rg1.gating_blocks_above_absolute_gate();

        let mut rg2 = ReplayGainAnalyzer::new(channels, sr).unwrap();
        rg2.add_frames_f32(&scaled).unwrap();
        let info2 = rg2.finalize().unwrap();
        let ext2 = rg2.finalize_extended().unwrap();
        let blocks2 = rg2.gating_blocks_above_absolute_gate();

        prop_assert!((info1.gain - ext1.gain).abs() < 1e-12);
        prop_assert!((info1.peak - ext1.peak).abs() < 1e-12);
        prop_assert!(!blocks1.is_empty());

        let expected_gain_delta = -20.0 * f64::from(scale).log10();
        prop_assert!(
            ((info2.gain - info1.gain) - expected_gain_delta).abs() < 0.05,
            "gain shift {} vs {}",
            info2.gain - info1.gain,
            expected_gain_delta
        );
        prop_assert!(
            (info2.peak - info1.peak * f64::from(scale)).abs() <= 1e-5 * info2.peak.max(1e-6),
            "peak scaling mismatch: {} vs {}",
            info2.peak,
            info1.peak * f64::from(scale)
        );

        let (alb1, pk1) = compute_album_gain(&[(ext1.peak, ext1.gating_block_count, ext1.energy)]).unwrap();
        let (pool1, pool_pk1) = compute_album_gain_pooled(&[(ext1.peak, blocks1.clone())]).unwrap();
        prop_assert!((alb1 - info1.gain).abs() < 1e-9);
        prop_assert!((pool1 - info1.gain).abs() < 1e-9);
        prop_assert!((pk1 - info1.peak).abs() < 1e-12);
        prop_assert!((pool_pk1 - info1.peak).abs() < 1e-12);

        let (alb2, _) = compute_album_gain(&[
            (ext1.peak, ext1.gating_block_count, ext1.energy),
            (ext2.peak, ext2.gating_block_count, ext2.energy),
        ]).unwrap();
        let (pool2, _) = compute_album_gain_pooled(&[
            (ext1.peak, blocks1),
            (ext2.peak, blocks2),
        ]).unwrap();
        prop_assert!(alb2.is_finite() && pool2.is_finite());
        let _ = ext2;
    }

    /// BINAURAL LOUDNESS & SURROUND DOWNMIX INVARIANTS:
    /// - `add_interleaved_f32`, `add_separate_f32`, and `measure_binaural` agree.
    /// - Custom `BinauralDownmix::from_matrix` scaling by `g` shifts M/S/I by `20*log10(g)`.
    /// - `BinauralDownmix::bs775` & `measure_binaural_from_surround` match streaming `add_surround_f32`.
    /// - `reset()` produces bit-identical output to a freshly constructed meter.
    #[test]
    fn binaural_loudness_paths_downmix_and_reset(
        sr in prop::sample::select(vec![8_000u32, 44_100, 48_000, 96_000, 192_000]),
        gain in 0.3_f64..1.8_f64,
        layout_idx in 0usize..3,
    ) {
        let layout = match layout_idx {
            0 => SurroundLayout::FiveZero,
            1 => SurroundLayout::FiveOne,
            _ => SurroundLayout::SevenOne,
        };
        let frames = (sr as usize) / 2; // 500 ms -> full momentary window

        let stereo = gen_sine_interleaved(2, 1000.0, 0.4, sr, frames);
        let left: Vec<f32> = stereo.iter().step_by(2).copied().collect();
        let right: Vec<f32> = stereo.iter().skip(1).step_by(2).copied().collect();

        let mut m_inter = BinauralLoudness::new(sr).unwrap();
        prop_assert_eq!(m_inter.sample_rate(), sr);
        m_inter.add_interleaved_f32(&stereo).unwrap();
        m_inter.finish_true_peak();
        let mom_inter = m_inter.momentary_lufs().unwrap();
        let short_inter = m_inter.shortterm_lufs().unwrap();
        let int_inter = m_inter.integrated_lufs().unwrap();
        let snap_inter = m_inter.snapshot().unwrap();
        prop_assert_eq!(mom_inter.to_bits(), snap_inter.momentary_lufs.to_bits());
        prop_assert_eq!(short_inter.to_bits(), snap_inter.shortterm_lufs.to_bits());
        prop_assert_eq!(int_inter.to_bits(), snap_inter.integrated_lufs.to_bits());

        let mut m_sep = BinauralLoudness::with_mode(sr, Mode::all()).unwrap();
        m_sep.add_separate_f32(&left, &right).unwrap();
        m_sep.finish_true_peak();
        let snap_sep = m_sep.snapshot().unwrap();

        let snap_oneshot = measure_binaural(&stereo, sr).unwrap();

        prop_assert!((int_inter - m_sep.integrated_lufs().unwrap()).abs() < 1e-9);
        prop_assert!((mom_inter - m_sep.momentary_lufs().unwrap()).abs() < 1e-9);
        prop_assert!((short_inter - m_sep.shortterm_lufs().unwrap()).abs() < 1e-9);
        prop_assert!((snap_inter.integrated_lufs - snap_sep.integrated_lufs).abs() < 1e-9);
        prop_assert!((snap_inter.integrated_lufs - snap_oneshot.integrated_lufs).abs() < 1e-9);
        prop_assert!((snap_inter.momentary_lufs - snap_oneshot.momentary_lufs).abs() < 1e-9);
        prop_assert!((snap_inter.shortterm_lufs - snap_oneshot.shortterm_lufs).abs() < 1e-9);
        prop_assert!((snap_inter.sample_peak_left - snap_oneshot.sample_peak_left).abs() < 1e-12);
        prop_assert!((snap_inter.true_peak_left - snap_oneshot.true_peak_left).abs() < 1e-12);
        prop_assert_eq!(
            m_inter.sample_peak(BinauralChannel::Right).unwrap(),
            snap_inter.sample_peak_right
        );
        prop_assert_eq!(
            m_inter.true_peak(BinauralChannel::Right),
            snap_inter.true_peak_right
        );

        // Surround BS.775 downmix streaming vs one-shot
        let dm = BinauralDownmix::bs775(layout);
        let nc = dm.channels();
        prop_assert_eq!(dm.coeffs().len(), nc);
        let surround = gen_sine_interleaved(nc, 1000.0, 0.25, sr, frames);
        let mut m_sur = BinauralLoudness::new(sr).unwrap();
        m_sur.add_surround_f32(&surround, &dm).unwrap();
        m_sur.finish_true_peak();
        let sur_stream = m_sur.snapshot().unwrap();
        let sur_oneshot = measure_binaural_from_surround(&surround, sr, &dm).unwrap();
        prop_assert!((sur_stream.integrated_lufs - sur_oneshot.integrated_lufs).abs() < 1e-9);

        // Custom matrix gain scaling shifts integrated, momentary, and short-term loudness
        let scaled_coeffs: Vec<[f64; 2]> = dm
            .coeffs()
            .iter()
            .map(|&[l, r]| [l * gain, r * gain])
            .collect();
        let dm_scaled = BinauralDownmix::from_matrix(scaled_coeffs).unwrap();
        let mut m_scaled = BinauralLoudness::new(sr).unwrap();
        m_scaled.add_surround_f32(&surround, &dm_scaled).unwrap();
        let want_delta = 20.0 * gain.log10();
        prop_assert!((m_scaled.integrated_lufs().unwrap() - m_sur.integrated_lufs().unwrap() - want_delta).abs() < 0.05);
        prop_assert!((m_scaled.momentary_lufs().unwrap() - m_sur.momentary_lufs().unwrap() - want_delta).abs() < 0.05);
        prop_assert!((m_scaled.shortterm_lufs().unwrap() - m_sur.shortterm_lufs().unwrap() - want_delta).abs() < 0.05);
        let sur_scaled = measure_binaural_from_surround(&surround, sr, &dm_scaled).unwrap();
        prop_assert!((sur_scaled.integrated_lufs - sur_oneshot.integrated_lufs - want_delta).abs() < 0.05);
        prop_assert!((sur_scaled.momentary_lufs - sur_oneshot.momentary_lufs - want_delta).abs() < 0.05);
        prop_assert!((sur_scaled.shortterm_lufs - sur_oneshot.shortterm_lufs - want_delta).abs() < 0.05);

        // reset() equivalence across direct M/S/I getters and peaks
        m_inter.reset();
        prop_assert_eq!(m_inter.integrated_lufs().unwrap(), f64::NEG_INFINITY);
        prop_assert_eq!(m_inter.momentary_lufs().unwrap(), f64::NEG_INFINITY);
        prop_assert_eq!(m_inter.shortterm_lufs().unwrap(), f64::NEG_INFINITY);
        prop_assert_eq!(m_inter.sample_peak(BinauralChannel::Left).unwrap(), 0.0);
        prop_assert_eq!(m_inter.true_peak(BinauralChannel::Left), 0.0);
        m_inter.add_interleaved_f32(&stereo).unwrap();
        m_inter.finish_true_peak();
        prop_assert_eq!(m_inter.integrated_lufs().unwrap().to_bits(), int_inter.to_bits());
        prop_assert_eq!(m_inter.momentary_lufs().unwrap().to_bits(), mom_inter.to_bits());
        prop_assert_eq!(m_inter.shortterm_lufs().unwrap().to_bits(), short_inter.to_bits());
        let after_reset = m_inter.snapshot().unwrap();
        prop_assert_eq!(after_reset.integrated_lufs.to_bits(), snap_inter.integrated_lufs.to_bits());
        prop_assert_eq!(after_reset.true_peak_left.to_bits(), snap_inter.true_peak_left.to_bits());
    }

    /// PSYCHOACOUSTICS METRICS:
    /// Tests `iso226_hearing_threshold_db`, `ltass_program_weight_db`, `critical_bandwidth`,
    /// `bark_spectrum`, `excitation_pattern`, `specific_loudness`, `specific_loudness_ltass`,
    /// `total_loudness`, `PsychoacousticFeatures::from_response`, `spectral_roughness`,
    /// `roughness_from_spectrum`.
    #[test]
    fn psychoacoustics_monotonicity_invariance_and_consistency(
        freq in 20.0_f64..20_000.0_f64,
        df in 1.0_f64..500.0_f64,
        level_db in 10.0_f64..90.0_f64,
        shift_db in -30.0_f64..30.0_f64,
        phon1 in 30.0_f64..70.0_f64,
        dphon in 5.0_f64..20.0_f64,
    ) {
        let thr = iso226_hearing_threshold_db(freq);
        prop_assert!(thr.is_finite() && (-15.0..=95.0).contains(&thr));

        let ltass = ltass_program_weight_db(freq);
        prop_assert!(ltass.is_finite() && ltass <= 0.0 + 1e-12);
        if (60.0..=500.0).contains(&freq) {
            prop_assert_eq!(ltass, 0.0);
        }

        let cbw1 = critical_bandwidth(freq);
        let cbw2 = critical_bandwidth(freq + df);
        prop_assert!(cbw1 >= 100.0 && cbw2 > cbw1);

        // Bark spectrum shift invariance
        let freqs: Vec<f64> = (0..128)
            .map(|i| 25.0 * (15_000.0_f64 / 25.0).powf(i as f64 / 127.0))
            .collect();
        let spl: Vec<f64> = freqs
            .iter()
            .enumerate()
            .map(|(i, _)| level_db + if i % 7 == 0 { 12.0 } else { 0.0 })
            .collect();
        let spl_shifted: Vec<f64> = spl.iter().map(|&v| v + shift_db).collect();

        let b1 = bark_spectrum(&freqs, &spl);
        let b2 = bark_spectrum(&freqs, &spl_shifted);
        for band in 0..24 {
            if b1[band] > -99.0 {
                prop_assert!((b2[band] - b1[band] - shift_db).abs() < 1e-9);
            }
        }

        // Excitation pattern dominates active band levels
        let exc = excitation_pattern(&b1);
        for band in 0..24 {
            prop_assert!(exc[band].is_finite());
            if b1[band] > -90.0 {
                prop_assert!(exc[band] >= b1[band] - 1e-12);
            }
        }

        // Loudness & PsychoacousticFeatures consistency + monotonicity in phon
        let feat1 = PsychoacousticFeatures::from_response(&freqs, &spl, phon1);
        let feat2 = PsychoacousticFeatures::from_response(&freqs, &spl_shifted, phon1);
        let spec1 = specific_loudness(&freqs, &spl, phon1);
        let spec_hi = specific_loudness(&freqs, &spl, phon1 + dphon);
        let spec_ltass = specific_loudness_ltass(&freqs, &spl, phon1);

        for b in 0..24 {
            prop_assert_eq!(feat1.specific_loudness[b].to_bits(), spec1[b].to_bits());
            prop_assert!(spec_ltass[b].is_finite() && spec_ltass[b] >= 0.0);
        }
        let tot1 = total_loudness(&spec1);
        let tot_hi = total_loudness(&spec_hi);
        prop_assert!((feat1.total_loudness_sone - tot1).abs() < 1e-12);
        // Uniform offset invariance after calibration
        prop_assert!((feat1.total_loudness_sone - feat2.total_loudness_sone).abs() < 1e-9);
        prop_assert!(tot_hi > tot1);

        // Roughness consistency & uniform dB shift invariance
        let r1 = roughness_from_spectrum(&freqs, &spl);
        #[allow(
            deprecated,
            reason = "verify legacy spectral_roughness parity against roughness_from_spectrum"
        )]
        let r1_spec = spectral_roughness(&freqs, &spl);
        let r2 = roughness_from_spectrum(&freqs, &spl_shifted);
        prop_assert_eq!(r1.to_bits(), r1_spec.to_bits());
        prop_assert!((0.0..=2.0).contains(&r1));
        prop_assert!((r1 - r2).abs() < 1e-9);
        prop_assert!((feat1.roughness - r1).abs() < 1e-9);
    }

    /// LINEAR CONVOLUTION & 2x2 STEREO HRTF CONVOLUTION:
    /// Differential check of `convolve_time_domain` against naive direct sum,
    /// commutativity, and `convolve_stereo_hrtf` against explicit cross-channel sums.
    #[test]
    fn convolve_time_domain_and_stereo_hrtf_differential(
        left in prop::collection::vec(-5.0_f64..5.0_f64, 1..40),
        right in prop::collection::vec(-5.0_f64..5.0_f64, 1..40),
        h_ll in prop::collection::vec(-2.0_f64..2.0_f64, 1..20),
        h_lr in prop::collection::vec(-2.0_f64..2.0_f64, 1..20),
        h_rl in prop::collection::vec(-2.0_f64..2.0_f64, 1..20),
        h_rr in prop::collection::vec(-2.0_f64..2.0_f64, 1..20),
    ) {
        let conv_got = convolve_time_domain(&left, &h_ll);
        let conv_comm = convolve_time_domain(&h_ll, &left);
        let conv_ref = naive_conv(&left, &h_ll);
        prop_assert_eq!(conv_got.len(), conv_ref.len());
        prop_assert_eq!(conv_comm.len(), conv_ref.len());
        for i in 0..conv_ref.len() {
            prop_assert!((conv_got[i] - conv_ref[i]).abs() < 1e-9);
            prop_assert!((conv_comm[i] - conv_ref[i]).abs() < 1e-9);
        }

        // DC / sum conservation: sum(x * h) == sum(x) * sum(h)
        let sum_conv: f64 = conv_got.iter().sum();
        let sum_prod: f64 = left.iter().sum::<f64>() * h_ll.iter().sum::<f64>();
        prop_assert!((sum_conv - sum_prod).abs() < 1e-8);

        let (ear_l, ear_r) = convolve_stereo_hrtf(&left, &right, &h_ll, &h_lr, &h_rl, &h_rr);
        let want_l = sum_aligned_ref(&naive_conv(&left, &h_ll), &naive_conv(&right, &h_rl));
        let want_r = sum_aligned_ref(&naive_conv(&left, &h_lr), &naive_conv(&right, &h_rr));
        prop_assert_eq!(ear_l.len(), want_l.len());
        prop_assert_eq!(ear_r.len(), want_r.len());
        for (a, b) in ear_l.iter().zip(want_l.iter()) {
            prop_assert!((a - b).abs() < 1e-9);
        }
        for (a, b) in ear_r.iter().zip(want_r.iter()) {
            prop_assert!((a - b).abs() < 1e-9);
        }
    }
}

#[test]
fn gate2_replaygain_boundaries() {
    // Invalid analyzer parameters
    assert!(ReplayGainAnalyzer::new(0, 48_000).is_err());
    assert!(ReplayGainAnalyzer::new(2, 0).is_err());

    for sr in [8_000u32, 44_100, 48_000, 96_000, 192_000] {
        // N = 0, N = 1, N = 2, short < 400 ms -> finalize errors (no full block)
        for frames in [0usize, 1, 2, (sr as usize) / 4] {
            let mut rg = ReplayGainAnalyzer::new(2, sr).unwrap();
            let buf = gen_sine_interleaved(2, 1000.0, 0.5, sr, frames);
            rg.add_frames_f32(&buf).unwrap();
            assert!(
                rg.finalize().is_err(),
                "sr={sr} frames={frames} < 400ms must error"
            );
            assert!(rg.finalize_extended().is_err());
            assert!(rg.gating_blocks_above_absolute_gate().is_empty());
        }

        // Denormals (1e-30) -> below -70 LUFS gate -> error
        let mut rg_denorm = ReplayGainAnalyzer::new(1, sr).unwrap();
        rg_denorm
            .add_frames_f32(&vec![1e-30_f32; sr as usize])
            .unwrap();
        assert!(rg_denorm.finalize().is_err());

        // Huge (1e6) -> finite gain & huge peak
        let mut rg_huge = ReplayGainAnalyzer::new(1, sr).unwrap();
        let huge = gen_sine_interleaved(1, 1000.0, 1e6, sr, sr as usize);
        rg_huge.add_frames_f32(&huge).unwrap();
        let info = rg_huge.finalize().unwrap();
        assert!(info.gain.is_finite() && info.peak > 9e5);
    }

    // Mismatched interleaved length & NaN rejection
    let mut rg = ReplayGainAnalyzer::new(2, 48_000).unwrap();
    assert!(rg.add_frames_f32(&[0.1, 0.2, 0.3]).is_err());
    rg.add_frames_f32(&vec![f32::NAN; 48_000 * 2]).unwrap();
    assert!(rg.finalize().is_err());

    // Empty / zero-block / sub-threshold / negative-energy album calls
    assert!(compute_album_gain(&[]).is_none());
    assert!(compute_album_gain(&[(0.5, 0, 1.0)]).is_none());
    assert!(compute_album_gain(&[(0.5, 4, 0.0)]).is_none());
    assert!(compute_album_gain(&[(0.5, 4, -1.0)]).is_none());
    assert!(compute_album_gain(&[(0.5, 4, f64::NAN)]).is_none());

    assert!(compute_album_gain_pooled(&[]).is_none());
    assert!(compute_album_gain_pooled(&[(0.5, vec![])]).is_none());
    assert!(compute_album_gain_pooled(&[(0.5, vec![0.0, -1.0, 1e-12, f64::NAN])]).is_none());
}

#[test]
fn gate2_binaural_boundaries() {
    assert!(BinauralLoudness::new(0).is_err());
    assert!(BinauralDownmix::from_matrix(vec![]).is_err());
    assert!(BinauralDownmix::from_matrix(vec![[f64::INFINITY, 0.0]]).is_err());
    assert!(BinauralDownmix::from_matrix(vec![[0.0, f64::NAN]]).is_err());

    for sr in [8_000u32, 44_100, 48_000, 96_000, 192_000] {
        // N = 0, N = 1, N = 2, short < 400 ms
        for frames in [0usize, 1, 2, (sr as usize) / 5] {
            let buf = gen_sine_interleaved(2, 1000.0, 0.5, sr, frames);
            let res = measure_binaural(&buf, sr).unwrap();
            assert_eq!(res.integrated_lufs, f64::NEG_INFINITY);
            assert!(res.sample_peak_left >= 0.0 && res.true_peak_left >= 0.0);
        }

        // Denormals & huge 1e6
        let denorm = vec![1e-30_f32; (sr as usize) * 2];
        let res_d = measure_binaural(&denorm, sr).unwrap();
        assert_eq!(res_d.integrated_lufs, f64::NEG_INFINITY);

        let huge = gen_sine_interleaved(2, 1000.0, 1e6, sr, sr as usize);
        let res_h = measure_binaural(&huge, sr).unwrap();
        assert!(res_h.integrated_lufs.is_finite() && res_h.sample_peak_left > 9e5);
    }

    // 1-channel custom downmix, 5.0, 5.1, 7.1
    let mono_dm = BinauralDownmix::from_matrix(vec![[0.5, 0.5]]).unwrap();
    let mono_sig = gen_sine_interleaved(1, 1000.0, 0.5, 48_000, 48_000);
    let r_mono = measure_binaural_from_surround(&mono_sig, 48_000, &mono_dm).unwrap();
    assert!(r_mono.integrated_lufs.is_finite());

    for layout in [
        SurroundLayout::FiveZero,
        SurroundLayout::FiveOne,
        SurroundLayout::SevenOne,
    ] {
        let dm = BinauralDownmix::bs775(layout);
        let sig = gen_sine_interleaved(dm.channels(), 1000.0, 0.2, 48_000, 48_000);
        let r = measure_binaural_from_surround(&sig, 48_000, &dm).unwrap();
        assert!(r.integrated_lufs.is_finite());
    }

    // Mode::I only disables sample_peak query via snapshot(), while M/S/I getters work.
    let mut m_i = BinauralLoudness::with_mode(48_000, Mode::I).unwrap();
    assert_eq!(m_i.momentary_lufs().unwrap(), f64::NEG_INFINITY);
    assert_eq!(m_i.shortterm_lufs().unwrap(), f64::NEG_INFINITY);
    assert_eq!(m_i.integrated_lufs().unwrap(), f64::NEG_INFINITY);
    m_i.add_interleaved_f32(&gen_sine_interleaved(2, 1000.0, 0.5, 48_000, 48_000))
        .unwrap();
    assert!(m_i.momentary_lufs().unwrap().is_finite());
    assert!(m_i.shortterm_lufs().unwrap().is_finite());
    assert!(m_i.integrated_lufs().unwrap().is_finite());
    assert!(m_i.sample_peak(BinauralChannel::Left).is_err());
    assert!(m_i.snapshot().is_err());
}

#[test]
fn gate2_psychoacoustics_boundaries() {
    // N = 0, N = 1, N = 2, 0 Hz, Nyquist, duplicate/unsorted freqs, NaN/Inf
    for (freqs, spl) in [
        (vec![], vec![]),
        (vec![0.0], vec![70.0]),
        (vec![1000.0], vec![70.0]),
        (vec![24_000.0], vec![70.0]),
        (vec![96_000.0], vec![70.0]),
        (vec![0.0, 24_000.0], vec![70.0, 70.0]),
        (vec![1000.0, 1000.0], vec![80.0, 80.0]),
        (
            vec![f64::NAN, 1000.0, 2000.0],
            vec![f64::NAN, 60.0, f64::INFINITY],
        ),
    ] {
        let b = bark_spectrum(&freqs, &spl);
        assert!(b.iter().all(|v| v.is_finite()));
        let exc = excitation_pattern(&b);
        assert!(exc.iter().all(|v| v.is_finite()));
        let sl = specific_loudness(&freqs, &spl, 70.0);
        assert!(sl.iter().all(|v| v.is_finite() && *v >= 0.0));
        let sl_l = specific_loudness_ltass(&freqs, &spl, 70.0);
        assert!(sl_l.iter().all(|v| v.is_finite() && *v >= 0.0));
        let feat = PsychoacousticFeatures::from_response(&freqs, &spl, 70.0);
        assert!(feat.total_loudness_sone.is_finite());
        assert!(feat.sharpness_acum.is_finite());
        assert!(feat.roughness.is_finite());
        assert!(roughness_from_spectrum(&freqs, &spl).is_finite());
    }

    // NaN listening level & extreme negative SPL (-4000 dB) must stay finite
    let f64_grid: Vec<f64> = BARK_CENTER_FREQUENCIES.to_vec();
    let neg_spl = vec![-4000.0_f64; f64_grid.len()];
    let sl_nan_phon = specific_loudness(&f64_grid, &neg_spl, f64::NAN);
    assert!(sl_nan_phon.iter().all(|v| v.is_finite()));
    let sl_70_phon = specific_loudness(&f64_grid, &neg_spl, 70.0);
    assert!(total_loudness(&sl_70_phon) > 0.0);

    // 0 Hz, negative, NaN, and extreme frequencies on scalar helpers
    assert_eq!(
        iso226_hearing_threshold_db(0.0),
        iso226_hearing_threshold_db(-5.0)
    );
    assert_eq!(
        iso226_hearing_threshold_db(f64::NAN),
        iso226_hearing_threshold_db(20.0)
    );
    assert!(iso226_hearing_threshold_db(96_000.0).is_finite());
    assert_eq!(ltass_program_weight_db(0.0), -40.0);
    assert_eq!(ltass_program_weight_db(f64::NAN), -40.0);
    assert!(ltass_program_weight_db(96_000.0).is_finite());
    assert_eq!(critical_bandwidth(0.0), 100.0);

    // Identical tones & 0 Hz / Nyquist tones in roughness_from_spectrum
    let r_identical = roughness_from_spectrum(
        &[0.0, 500.0, 1000.0, 1000.0, 1500.0, 24_000.0],
        &[40.0, 40.0, 80.0, 80.0, 40.0, 40.0],
    );
    assert_eq!(r_identical, 0.0);

    // Convolution edge cases: N = 0, 1, 2, large
    assert!(convolve_time_domain(&[], &[1.0]).is_empty());
    assert!(convolve_time_domain(&[1.0], &[]).is_empty());
    assert_eq!(convolve_time_domain(&[2.0], &[3.0]), vec![6.0]);
    let big_sig = vec![1.0_f64; 4096];
    let big_ir = vec![0.5_f64; 17];
    let big_out = convolve_time_domain(&big_sig, &big_ir);
    assert_eq!(big_out.len(), 4096 + 17 - 1);
    assert!((big_out[2000] - 8.5).abs() < 1e-9);

    let (el, er) = convolve_stereo_hrtf(&[], &[1.0, 2.0], &[1.0], &[0.5], &[0.25], &[1.0]);
    assert_eq!(el, vec![0.25, 0.5]);
    assert_eq!(er, vec![1.0, 2.0]);
}

// ============================================================================
// Spec 004 — T002: GAP-004-02, GAP-004-04, GAP-004-06 regressions
// ============================================================================

#[test]
fn gap_004_02_true_peak_continuous_floor_and_non_finite_sanitization() {
    use math_audio_dsp::true_peak::TruePeakDetector;

    // Monotone, continuous dB floor at -120.0 dB (linear threshold 1e-6).
    let amps = [1e-5_f32, 2e-6, 1e-6, 5e-7, 1e-9, 2e-12, 5e-13, 0.0];
    let mut prev_db = f32::INFINITY;
    for &amp in &amps {
        let mut tp = TruePeakDetector::new();
        let db = tp.process(amp);
        let peak_db = tp.peak_db();
        assert!(
            db >= -120.0 && peak_db >= -120.0,
            "amp={amp:e}: db={db}, peak_db={peak_db} must not drop below -120 dB"
        );
        assert!(
            db <= prev_db + 1e-5,
            "non-monotone dB jump at amp={amp:e}: prev_db={prev_db}, db={db}"
        );
        prev_db = db;
    }

    // Non-finite samples must be sanitized and never latch history or peak.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut tp = TruePeakDetector::new();
        let lin_bad = tp.process_linear(bad);
        assert!(
            lin_bad.is_finite() && lin_bad == 0.0,
            "bad={bad}: process_linear returned {lin_bad}"
        );
        let db_bad = tp.process(bad);
        assert!(
            db_bad.is_finite() && (db_bad - (-120.0)).abs() < 1e-5,
            "bad={bad}: process returned {db_bad}"
        );
        let after = tp.process_linear(0.5);
        assert!(
            after.is_finite() && (0.5..1.0).contains(&after),
            "bad={bad}: corrupted subsequent sample output {after}"
        );
        assert!(
            tp.peak_linear().is_finite() && tp.peak_linear() < 1.0,
            "bad={bad}: latched running peak to {}",
            tp.peak_linear()
        );
        assert!(tp.peak_db().is_finite());
    }
}

#[test]
fn gap_004_02_ebur128_nan_consistency_across_gating_and_peaks() {
    use math_audio_dsp::ebur128::EbuR128;

    let sr = 48_000u32;
    let mut meter = EbuR128::new(1, sr, Mode::I | Mode::SAMPLE_PEAK | Mode::TRUE_PEAK).unwrap();
    let mut sig = gen_sine_interleaved(1, 1000.0, 0.5, sr, sr as usize);
    meter.add_frames_f32(&sig).unwrap();
    // Inject a single NaN sample mid-stream, followed by valid audio.
    meter.add_frames_f32(&[f32::NAN]).unwrap();
    sig.truncate(sr as usize);
    meter.add_frames_f32(&sig).unwrap();

    assert!(
        meter.loudness_global().unwrap().is_nan(),
        "loudness_global must surface NaN"
    );
    assert!(
        meter.gating_block_count_and_energy().is_none(),
        "gating_block_count_and_energy must return None when NaN-contaminated"
    );
    let above_abs = meter.gating_blocks_above_absolute_gate();
    assert!(
        above_abs.iter().any(|v| v.is_nan()),
        "gating_blocks_above_absolute_gate must retain NaN sentinels"
    );
    assert!(
        compute_album_gain_pooled(&[(0.5, above_abs)]).is_none(),
        "compute_album_gain_pooled must reject NaN-contaminated block lists"
    );
    assert!(
        meter.sample_peak(0).unwrap().is_nan(),
        "sample_peak must propagate NaN contamination"
    );
    assert!(
        meter.prev_sample_peak(0).unwrap().is_nan(),
        "prev_sample_peak must propagate NaN contamination"
    );
    assert!(
        meter.prev_true_peak(0).unwrap().is_nan(),
        "prev_true_peak must propagate NaN contamination"
    );
}

#[test]
fn gap_004_04_iso226_and_ecma_non_finite_guards() {
    use math_audio_dsp::psychoacoustics::{ecma_critical_bandwidth_hz, iso226_spl_for_phon};

    assert!(
        iso226_spl_for_phon(1000.0, f64::NAN).is_nan(),
        "iso226_spl_for_phon(1000.0, NaN) must return NaN, not 0 phon"
    );
    assert!(
        iso226_spl_for_phon(f64::NAN, 60.0).is_nan(),
        "iso226_spl_for_phon(NaN, 60.0) must return NaN"
    );
    let bw_inf = ecma_critical_bandwidth_hz(f64::INFINITY);
    assert!(
        bw_inf.is_finite() && bw_inf > 0.0,
        "ecma_critical_bandwidth_hz(+Inf) must be finite positive, got {bw_inf}"
    );
    let bw_nan = ecma_critical_bandwidth_hz(f64::NAN);
    assert!(
        bw_nan.is_finite() && bw_nan > 0.0,
        "ecma_critical_bandwidth_hz(NaN) must be finite positive, got {bw_nan}"
    );
}

#[test]
fn gap_004_06_gammatone_compute_analytic_size_matched_fft_after_large_prepare() {
    use math_audio_dsp::psychoacoustics::GammatoneBankState;

    // Boundary impulse at the end of a 256-sample frame makes discrete Hilbert
    // FFT length observable: 4096-point vs 524288-point FFT differs by ~3e-5.
    let mut short = vec![0.0_f64; 256];
    short[0] = 1.0;

    let mut fresh = GammatoneBankState::new();
    let expected: Vec<_> = fresh.compute_analytic(&short).to_vec();

    let mut prepared = GammatoneBankState::new();
    prepared.prepare(1 << 18); // 262_144 samples -> 524_288 max FFT capacity
    let actual = prepared.compute_analytic(&short);

    assert_eq!(actual.len(), expected.len());
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).norm() < 1e-12,
            "sample {i}: prepared(262144) ran oversized FFT instead of size-matched 4096 FFT: got {a}, expected {e}"
        );
    }
}
