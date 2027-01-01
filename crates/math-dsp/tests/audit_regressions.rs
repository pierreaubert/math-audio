//! Regression cases from the October 2026 implementation audit.

// Rust guideline compliant 2026-02-21
use math_audio_dsp::analysis::compute_clarity_broadband;
use math_audio_dsp::ebur128::{EbuR128, Mode};
use math_audio_dsp::stft::DualWindowStft;
use math_audio_dsp::true_peak::TruePeakDetector;

fn tone(sample_rate: usize, amplitude: f32) -> Vec<f32> {
    (0..sample_rate)
        .map(|n| {
            amplitude
                * (std::f64::consts::TAU * 1000.0 * n as f64 / sample_rate as f64).sin() as f32
        })
        .collect()
}

#[test]
fn audit_integrated_loudness_retains_audio_after_an_hour_of_silence() {
    let mut meter = EbuR128::new(1, 8000, Mode::I).unwrap();
    meter.add_frames_f32(&tone(8000, 0.1)).unwrap();
    let silence = vec![0.0; 8000];
    // Settle the transition before recording the accepted program blocks.
    meter.add_frames_f32(&silence).unwrap();
    let before = meter.loudness_global().unwrap();
    let accepted = meter.gating_blocks_above_absolute_gate();
    for _ in 0..3602 {
        meter.add_frames_f32(&silence).unwrap();
    }
    assert_eq!(meter.gating_blocks_above_absolute_gate(), accepted);
    assert_eq!(meter.loudness_global().unwrap(), before);
    assert!(before.is_finite());
    meter.add_frames_f32(&tone(8000, 0.05)).unwrap();
    assert!(meter.gating_blocks_above_absolute_gate().len() > accepted.len());
}

#[test]
fn audit_relative_gate_never_readmits_below_absolute_gate() {
    let mut meter = EbuR128::new(1, 48000, Mode::I).unwrap();
    for amplitude in [0.0008, 0.00030] {
        let signal = tone(48000, amplitude);
        for _ in 0..10 {
            meter.add_frames_f32(&signal).unwrap();
        }
    }
    let above_absolute = meter.gating_blocks_above_absolute_gate();
    let mean = above_absolute.iter().sum::<f64>() / above_absolute.len() as f64;
    let accepted: Vec<_> = above_absolute
        .into_iter()
        .filter(|&energy| energy > mean * 0.1)
        .collect();
    let energy = accepted.iter().sum::<f64>();
    let expected = -0.691 + 10.0 * (energy / accepted.len() as f64).log10();
    assert!((meter.loudness_global().unwrap() - expected).abs() < 1e-10);
    let (count, actual_energy) = meter.gating_block_count_and_energy().unwrap();
    assert_eq!(count, accepted.len() as u64);
    assert!((actual_energy - energy).abs() < energy * 1e-12);
}

#[test]
fn audit_true_peak_matches_known_bandlimited_sines_across_frequency_and_phase() {
    for frequency in [0.03125_f64, 0.125, 0.25, 0.375] {
        for phase in [0.0_f64, 0.25, 0.5, 0.75] {
            let mut detector = TruePeakDetector::new();
            let mut peak = 0.0_f32;
            for n in 0..4096 {
                let sample = (std::f64::consts::TAU * frequency * n as f64
                    + std::f64::consts::PI * phase)
                    .sin() as f32;
                let window = detector.process_linear(sample);
                // Exclude the finite record's turn-on transient from the sine oracle.
                if n > 256 {
                    peak = peak.max(window);
                }
            }
            let error_db = 20.0 * peak.log10();
            assert!(
                error_db.abs() < 0.25,
                "frequency={frequency}, phase={phase}: {error_db} dB"
            );
        }
    }
}

#[test]
fn audit_clarity_is_invariant_to_gain_and_leading_silence() {
    let expected = 10.0 * 4.0_f32.log10();
    for gain in [1.0_f32, 1e-8, 1e-25, 1e20] {
        for delay in [0, 4800] {
            let mut impulse = vec![0.0; 48000 + delay];
            impulse[delay] = gain;
            impulse[delay + 4800] = gain * 0.5;
            let (c50, c80) = compute_clarity_broadband(&impulse, 48000.0);
            assert!(
                (c50 - expected).abs() < 1e-5,
                "gain={gain} delay={delay}: {c50}"
            );
            assert!(
                (c80 - expected).abs() < 1e-5,
                "gain={gain} delay={delay}: {c80}"
            );
        }
    }
}

#[test]
fn clarity_arrival_threshold_survives_subnormal_amplitudes() {
    let mut input = vec![0.0; 48000];
    input[0] = 1e-44;
    input[4800] = 5e-45;
    // Independent oracle from the stored (subnormal-quantized) samples:
    // the first impulse is early for both windows, the 100 ms impulse is
    // late for both, so C50 = C80 = 10*log10(e_first / e_second).
    let early = f64::from(input[0]) * f64::from(input[0]);
    let late = f64::from(input[4800]) * f64::from(input[4800]);
    let oracle = 10.0 * (early / late).log10();
    let (c50, c80) = compute_clarity_broadband(&input, 48000.0);
    assert!(
        (f64::from(c50) - oracle).abs() < 1e-5,
        "c50={c50}, oracle={oracle}"
    );
    assert!(
        (f64::from(c80) - oracle).abs() < 1e-5,
        "c80={c80}, oracle={oracle}"
    );
    let mut delayed = vec![0.0; 4800];
    delayed.extend(input);
    assert_eq!(compute_clarity_broadband(&delayed, 48000.0), (c50, c80));
}

#[test]
fn audit_stft_identity_preserves_all_startup_and_tail_phases_after_reset() {
    for (analysis, synthesis, hop) in [(128, 32, 16), (512, 128, 64)] {
        let mut stft = DualWindowStft::new(analysis, synthesis, hop);
        for position in (0..analysis).chain(1024..1024 + hop) {
            stft.reset();
            let mut input = vec![0.0; 1024 + hop + analysis];
            input[position] = 1.0;
            let mut output = vec![0.0; input.len()];
            // Deliberately split at boundaries unrelated to the STFT hop.
            for (source, destination) in input.chunks(37).zip(output.chunks_mut(37)) {
                stft.process_block(source, destination, |_| {});
            }
            for (index, &sample) in output.iter().enumerate() {
                let expected = if index == position + stft.latency_samples() {
                    1.0
                } else {
                    0.0
                };
                assert!(
                    (sample - expected).abs() < 2e-5,
                    "N={analysis}, position={position}, index={index}: {sample}"
                );
            }
        }
    }
}

#[test]
fn finite_stream_finish_recovers_short_records_and_is_resettable() {
    for length in [1, 17, 129, 513] {
        let input: Vec<_> = (0..length).map(|n| (n as f32 * 0.173).cos()).collect();
        let mut stft = DualWindowStft::new(512, 128, 64);
        let mut output = vec![0.0; length + stft.latency_samples()];
        stft.process_block(&input, &mut output[..length], |_| {});
        stft.finish_into(&mut output[length..], |_| {});
        for (&actual, &expected) in output[stft.latency_samples()..].iter().zip(&input) {
            assert!((actual - expected).abs() < 2e-5);
        }
        let mut drain = vec![1.0; stft.latency_samples()];
        stft.finish_into(&mut drain, |_| {});
        assert!(drain.iter().all(|sample| sample.abs() < 1e-6));
    }
    let input = [0.7, -0.9, 0.8, -0.75];
    let mut finished = TruePeakDetector::new();
    let mut explicit = TruePeakDetector::new();
    for sample in input {
        finished.process_linear(sample);
        explicit.process_linear(sample);
    }
    finished.finish();
    for _ in 0..11 {
        explicit.process_linear(0.0);
    }
    assert_eq!(finished.peak_linear(), explicit.peak_linear());
    let peak = finished.peak_linear();
    finished.finish();
    assert_eq!(finished.peak_linear(), peak);
}

#[test]
fn integrated_loudness_retains_every_accepted_block_beyond_one_hour() {
    let signal = tone(8000, 0.1);
    let mut meter = EbuR128::new(1, 8000, Mode::I).unwrap();
    meter.reserve_gating_blocks(36020);
    for _ in 0..3602 {
        meter.add_frames_f32(&signal).unwrap();
    }
    assert_eq!(meter.gating_blocks_above_absolute_gate().len(), 36020 - 3);
}

// ============================================================================
// Spec 003 — Real-time dynamics, ADAA, smoothers, FTZ, and fast_math regressions
// ============================================================================

#[test]
fn gap_003_01_envelope_follower_and_smoothers_reject_non_finite_params() {
    use math_audio_dsp::envelope_follower::EnvelopeFollower;
    use math_audio_dsp::smoothing::{LinearSmoother, LogSmoother, Smoother};

    // EnvelopeFollower: NaN / +Inf time constants must snap (coeff = 0.0), not poison or freeze
    for bad_time in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -5.0] {
        let mut ef = EnvelopeFollower::new(bad_time, bad_time, 48_000.0);
        let out = ef.process(0.75);
        assert!(
            out.is_finite() && (out - 0.75).abs() < 1e-6,
            "EnvelopeFollower::new({bad_time}) failed to snap to 0.75: got {out}"
        );

        let mut ef2 = EnvelopeFollower::new(10.0, 100.0, 48_000.0);
        ef2.set_times(bad_time, bad_time, 48_000.0);
        let out2 = ef2.process(0.5);
        assert!(
            out2.is_finite() && (out2 - 0.5).abs() < 1e-6,
            "EnvelopeFollower::set_times({bad_time}) failed to snap to 0.5: got {out2}"
        );
    }

    // EnvelopeFollower::process must clamp negative inputs to >= 0.0
    let mut ef_neg = EnvelopeFollower::new(0.0, 0.0, 48_000.0);
    assert_eq!(ef_neg.process(-0.5), 0.0);

    // Smoother: NaN / +Inf time constants must snap (coeff = 0.0)
    for bad_time in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut s = Smoother::new(0.0, bad_time, 48_000.0);
        s.set_target(1.0);
        let v = s.advance();
        assert!(
            v.is_finite() && (v - 1.0).abs() < 1e-6,
            "Smoother with time_ms={bad_time} failed to snap to 1.0: got {v}"
        );
    }

    // Smoother: non-finite targets must not poison state
    let mut s = Smoother::new(0.25, 10.0, 48_000.0);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        s.set_target(bad);
        assert!(s.current().is_finite() && s.target().is_finite());
        assert!(s.advance().is_finite());
    }

    // Smoother::next_n with n > i32::MAX must not wrap exponent negative and explode to +Inf
    let mut s_big = Smoother::new(0.0, 10.0, 48_000.0);
    s_big.set_target(1.0);
    let big_val = s_big.next_n((i32::MAX as usize).saturating_add(10));
    assert!(
        big_val.is_finite() && (big_val - 1.0).abs() < 1e-5,
        "Smoother::next_n overflowed i32 cast: got {big_val}"
    );

    // LinearSmoother: non-finite time_ms / targets and wide f32::MAX span
    for bad_time in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut ls = LinearSmoother::new(0.0, bad_time, 48_000.0);
        ls.set_target(1.0);
        let v = ls.advance();
        assert!(
            v.is_finite() && (v - 1.0).abs() < 1e-6,
            "LinearSmoother with time_ms={bad_time} failed: got {v}"
        );
    }
    let mut ls = LinearSmoother::new(0.5, 10.0, 48_000.0);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        ls.set_target(bad);
        assert!(ls.current().is_finite() && ls.target().is_finite());
        assert!(ls.advance().is_finite());
    }
    let mut ls_wide = LinearSmoother::new(-f32::MAX * 0.75, 10.0, 48_000.0);
    ls_wide.set_target(f32::MAX * 0.75);
    let wide_step = ls_wide.advance();
    assert!(
        wide_step.is_finite(),
        "LinearSmoother overflowed f32 subtraction on wide span: got {wide_step}"
    );

    // LogSmoother: non-finite time_ms / targets and wide ratio span
    for bad_time in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut lg = LogSmoother::new(100.0, bad_time, 48_000.0);
        lg.set_target(1000.0);
        let v = lg.advance();
        assert!(
            v.is_finite() && (v - 1000.0).abs() < 1e-3,
            "LogSmoother with time_ms={bad_time} failed: got {v}"
        );
    }
    let mut lg = LogSmoother::new(100.0, 10.0, 48_000.0);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        lg.set_target(bad);
        assert!(lg.current().is_finite() && lg.target().is_finite());
        assert!(lg.advance().is_finite());
    }
    let mut lg_wide = LogSmoother::new(1e-7, 10.0, 48_000.0);
    lg_wide.set_target(1e35);
    let lg_step = lg_wide.advance();
    assert!(
        lg_step.is_finite() && lg_step > 1e-7,
        "LogSmoother overflowed f32 division on wide span: got {lg_step}"
    );
}

#[test]
fn gap_003_02_adaa_recovers_in_single_sample_after_non_finite() {
    use math_audio_dsp::adaa::{
        adaa1_hardclip, adaa1_softclip, adaa1_tanh, adaa2_hardclip, adaa2_softclip, adaa2_tanh,
    };

    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for mut proc1 in [adaa1_tanh(), adaa1_softclip(), adaa1_hardclip()] {
            assert!(proc1.process(0.5).is_finite());
            let on_bad = proc1.process(bad);
            assert!(
                on_bad.is_finite(),
                "Adaa1 emitted non-finite on bad={bad}: {on_bad}"
            );
            let next1 = proc1.process(0.25);
            assert!(
                next1.is_finite(),
                "Adaa1 persisted non-finite 1 sample after bad={bad}: {next1}"
            );
            let next2 = proc1.process(-0.25);
            assert!(
                next2.is_finite(),
                "Adaa1 persisted non-finite 2 samples after bad={bad}: {next2}"
            );
        }

        for mut proc2 in [adaa2_tanh(), adaa2_softclip(), adaa2_hardclip()] {
            assert!(proc2.process(0.5).is_finite());
            let on_bad = proc2.process(bad);
            assert!(
                on_bad.is_finite(),
                "Adaa2 emitted non-finite on bad={bad}: {on_bad}"
            );
            for step in 1..=4 {
                let next = proc2.process(0.25 * step as f32);
                assert!(
                    next.is_finite(),
                    "Adaa2 persisted non-finite {step} sample(s) after bad={bad}: {next}"
                );
            }
        }
    }
}

#[test]
fn rule_ma_2_scoped_ftz_is_statically_not_send_and_not_sync() {
    trait AmbiguousIfSend<A> {
        fn ok() -> bool {
            true
        }
    }
    impl<T: ?Sized> AmbiguousIfSend<()> for T {}
    impl<T: ?Sized + Send> AmbiguousIfSend<u8> for T {}

    trait AmbiguousIfSync<A> {
        fn ok() -> bool {
            true
        }
    }
    impl<T: ?Sized> AmbiguousIfSync<()> for T {}
    impl<T: ?Sized + Sync> AmbiguousIfSync<u8> for T {}

    // If ScopedFtz ever becomes Send or Sync, type inference for `_` fails to compile.
    assert!(<math_audio_dsp::simd::ScopedFtz as AmbiguousIfSend<_>>::ok());
    assert!(<math_audio_dsp::simd::ScopedFtz as AmbiguousIfSync<_>>::ok());
}

#[test]
fn gap_003_07_fast_log2_handles_subnormals_negatives_and_non_finite() {
    use math_audio_dsp::fast_math::fast_log2;

    // Negative inputs and zero must return -inf (never positive garbage from sign bit)
    for x in [-1e10_f32, -1.0, -1e-30, -f32::MIN_POSITIVE, -0.0, 0.0] {
        assert_eq!(
            fast_log2(x),
            f32::NEG_INFINITY,
            "fast_log2({x}) must return -inf"
        );
    }
    assert!(fast_log2(f32::NAN).is_nan(), "fast_log2(NaN) must be NaN");
    assert_eq!(
        fast_log2(f32::INFINITY),
        f32::INFINITY,
        "fast_log2(+inf) must be +inf"
    );

    // Positive subnormals down to smallest f32 subnormal (2^-149) must be accurate within 0.002
    for bits in [
        1_u32,
        2,
        7,
        0x0000_0100,
        0x0001_0000,
        0x0040_0000,
        0x007F_FFFF,
    ] {
        let x = f32::from_bits(bits);
        assert!(x > 0.0 && x < f32::MIN_POSITIVE);
        let expected = x.log2();
        let actual = fast_log2(x);
        let err = (actual - expected).abs();
        assert!(
            err < 0.002,
            "fast_log2(subnormal bits={bits:#x}, x={x:e}): actual={actual}, expected={expected}, err={err}"
        );
    }
}

// ============================================================================
// Spec 004 — T003: GAP-004-03 & GAP-004-04 non-finite & overflow regressions
// ============================================================================

#[test]
fn gap_004_03_waterfall_inf_sample_rate_and_nan_ir() {
    use math_audio_dsp::rir_waterfall::{WaterfallConfig, waterfall_grid, waterfall_grid_at};

    let cfg = WaterfallConfig::default();
    let valid_ir = vec![1.0_f32; 512];

    for bad_sr in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 0.0, -48_000.0] {
        let grid = waterfall_grid_at(&valid_ir, bad_sr, 0, &cfg);
        assert!(
            grid.times_ms.is_empty() && grid.freqs_hz.is_empty() && grid.mags_db.is_empty(),
            "waterfall_grid_at(sr={bad_sr}) must return empty grid"
        );
    }

    let mut ir_with_nan = vec![0.0_f32; 1024];
    ir_with_nan[100] = 1.0;
    ir_with_nan[500] = f32::NAN;
    let grid_nan = waterfall_grid(&ir_with_nan, 48_000.0, &cfg);
    assert!(
        grid_nan.times_ms.is_empty() && grid_nan.mags_db.is_empty(),
        "waterfall_grid must reject NaN IR instead of picking NaN via total_cmp"
    );
}

#[test]
fn gap_004_03_wavelet_nan_ir_rejected() {
    use math_audio_dsp::rir_wavelet::{
        WaveletConfig, wavelet_heatmap, wavelet_heatmap_at, wavelet_heatmap_detailed,
    };

    let cfg = WaveletConfig::default();
    let mut ir_with_nan = vec![0.0_f32; 1024];
    ir_with_nan[100] = 1.0;
    ir_with_nan[500] = f32::NAN;

    assert!(
        wavelet_heatmap(&ir_with_nan, 48_000.0, &cfg)
            .times_ms
            .is_empty(),
        "wavelet_heatmap must reject NaN IR"
    );
    assert!(
        wavelet_heatmap_at(&ir_with_nan, 48_000.0, 100, &cfg)
            .times_ms
            .is_empty(),
        "wavelet_heatmap_at must reject NaN IR"
    );
    assert!(
        wavelet_heatmap_detailed(&ir_with_nan, 48_000.0, &cfg)
            .times_ms
            .is_empty(),
        "wavelet_heatmap_detailed must reject NaN IR"
    );
}

#[test]
fn gap_004_03_esprit_and_instantaneous_frequency_non_finite_guards() {
    use math_audio_dsp::esprit::{ModelOrderCriterion, esprit, estimate_model_order};
    use math_audio_dsp::instantaneous_frequency::{
        analytic_signal, instantaneous_frequency, subband_instantaneous_frequency,
    };

    let mut sig = vec![0.0_f32; 128];
    for (i, s) in sig.iter_mut().enumerate() {
        *s = (std::f32::consts::TAU * 1000.0 * i as f32 / 48_000.0).sin();
    }
    let mut sig_nan = sig.clone();
    sig_nan[10] = f32::NAN;

    assert!(
        esprit(&sig_nan, 48_000.0, Some(1), None).is_empty(),
        "esprit must reject NaN signal"
    );
    for bad_sr in [f32::NAN, f32::INFINITY, 0.0, -48_000.0] {
        assert!(
            esprit(&sig, bad_sr, Some(1), None).is_empty(),
            "esprit must reject sample_rate={bad_sr}"
        );
    }
    assert_eq!(
        estimate_model_order(&[10.0, 5.0, 0.1, 0.1], 0, ModelOrderCriterion::Mdl),
        0,
        "estimate_model_order(num_snapshots=0) must return 0 without ln(0)"
    );

    let analytic_nan = analytic_signal(&sig_nan);
    assert!(
        analytic_nan
            .iter()
            .all(|c| c.re.is_finite() && c.im.is_finite()),
        "analytic_signal on NaN input must stay finite"
    );
    let if_bad_sr = instantaneous_frequency(&sig, f32::NAN);
    assert!(
        if_bad_sr.frequencies.iter().all(|v| v.is_finite())
            && if_bad_sr.amplitudes.iter().all(|v| v.is_finite()),
        "instantaneous_frequency on NaN sample_rate must stay finite"
    );
    let sub_bad_sr = subband_instantaneous_frequency(&sig, f32::NAN, Some(4));
    assert!(
        sub_bad_sr.iter().all(|v| v.is_finite()),
        "subband_instantaneous_frequency on NaN sample_rate must stay finite"
    );
    let sub_nan_sig = subband_instantaneous_frequency(&sig_nan, 48_000.0, Some(4));
    assert!(
        sub_nan_sig.iter().all(|v| v.is_finite()),
        "subband_instantaneous_frequency on NaN signal must stay finite"
    );
}

#[test]
fn gap_004_03_compute_waveform_large_amplitude_no_f32_overflow() {
    use math_audio_dsp::waveform::{WAVEFORM_SAMPLES, compute_waveform};

    let huge = vec![1e20_f32; WAVEFORM_SAMPLES * 4];
    let wf = compute_waveform(&huge);
    assert_eq!(wf.len(), WAVEFORM_SAMPLES);
    assert!(
        wf.iter().all(|&b| b == 255),
        "1e20 constant signal must normalize to 255 instead of overflowing f32 square to 0: {:?}",
        &wf[..8]
    );
}

#[test]
fn gap_004_04_fir_complex_response_invalid_sample_rate() {
    use math_audio_dsp::response::fir_complex_response;

    let taps = [0.25, 0.5, 0.25];
    for bad_sr in [0.0, -48_000.0, f64::NAN, f64::INFINITY] {
        let resp = fir_complex_response(&taps, 1000.0, bad_sr);
        assert!(
            resp.re.is_nan() && resp.im.is_nan(),
            "fir_complex_response(sr={bad_sr}) must return NaN, got {resp}"
        );
    }
}
