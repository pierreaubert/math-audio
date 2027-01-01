//! Representative reusable analysis and small-block spectral workloads.

// Rust guideline compliant 2026-02-21
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use math_audio_dsp::adaa::adaa2_tanh;
use math_audio_dsp::analysis::SpectrumAnalyzer;
use math_audio_dsp::capture_resample::{CommonClockResampler, resample_to_common_clock};
use math_audio_dsp::capture_tdoa::ClockSkew;
use math_audio_dsp::dynamics_core::{DynamicsCore, DynamicsMode, SidechainFilterMode};
use math_audio_dsp::fdn::Fdn;
use math_audio_dsp::simd;
use math_audio_dsp::stft::DualWindowStft;
use math_audio_dsp::tonal_transient::TonalTransientSeparator;
use rustfft::num_complex::Complex;
use std::hint::black_box;

fn benchmarks(c: &mut Criterion) {
    let signal: Vec<_> = (0..48000).map(|n| (n as f32 * 0.137).sin()).collect();
    let mut analyzer = SpectrumAnalyzer::new(4096);
    let (mut f, mut m, mut p) = (vec![0.0; 2048], vec![0.0; 2048], vec![0.0; 2048]);
    c.bench_function("welch_into_48k_4096", |b| {
        b.iter(|| {
            analyzer
                .welch_into(black_box(&signal), 48000, 0.5, &mut f, &mut m, &mut p)
                .unwrap()
        })
    });
    let skew = ClockSkew {
        offset_samples: 0.25,
        skew_ppm: 5.0,
        valid: true,
        low_confidence: false,
        inconsistent_spacing: false,
    };
    let resampler = CommonClockResampler::new(&skew).unwrap();
    let mut group = c.benchmark_group("capture_resampling");
    for size in [1, 256, 48000] {
        let mut output = vec![0.0; size];
        group.bench_with_input(BenchmarkId::new("prepared", size), &size, |b, _| {
            b.iter(|| {
                resampler
                    .process_into(black_box(&signal), 0.25, black_box(&mut output))
                    .unwrap()
            })
        });
        group.bench_with_input(BenchmarkId::new("with_setup", size), &size, |b, &size| {
            b.iter(|| black_box(resample_to_common_clock(black_box(&signal), &skew, size).unwrap()))
        });
    }
    group.finish();
    let mut group = c.benchmark_group("stft_identity");
    for size in [32, 64, 128, 256] {
        let mut stft = DualWindowStft::new(1024, 256, 128);
        let mut output = vec![0.0; size];
        group.bench_with_input(BenchmarkId::from_parameter(size), &size, |b, &size| {
            b.iter(|| {
                stft.process_block(black_box(&signal[..size]), black_box(&mut output), |_| {});
                black_box(&output);
            })
        });
    }
    group.finish();
    let magnitudes: Vec<_> = (0..1025).map(|n| (n as f32 * 1.31).sin() + 1.1).collect();
    let (mut tonal, mut transient) = (vec![0.0; 1025], vec![0.0; 1025]);
    let mut group = c.benchmark_group("tonal_separation");
    for kernel in [5, 15, 31] {
        let mut separator = TonalTransientSeparator::new(1025, kernel, kernel);
        group.bench_with_input(BenchmarkId::from_parameter(kernel), &kernel, |b, _| {
            b.iter(|| {
                separator.process(black_box(&magnitudes), &mut tonal, &mut transient);
                black_box(&tonal);
            })
        });
    }
    group.finish();

    // Real-time dynamics, ADAA2, FDN, and SIMD hot-path workloads (Spec 003)
    let mut rt_group = c.benchmark_group("realtime_dynamics_fdn_simd");
    {
        let mut core = DynamicsCore::new(DynamicsMode::Compress, 2, 48_000.0);
        core.set_sidechain_filter(SidechainFilterMode::Hpf {
            freq_hz: 120.0,
            order_index: 1,
        });
        core.set_detection_mode(1);
        core.set_lookahead_ms(5.0);
        core.set_program_dependent_release(true);
        let mut la_out = [0.0_f32; 2];
        rt_group.bench_function("dynamics_core_stereo_256f", |b| {
            b.iter(|| {
                for frame in 0..256 {
                    let s0 = signal[frame * 2];
                    let s1 = signal[frame * 2 + 1];
                    for (ch, s) in [(0, s0), (1, s1)] {
                        let sc = core.apply_sidechain_filter(ch, black_box(s));
                        let lvl = core.detect_level(ch, sc);
                        let db = if lvl <= 1e-6 {
                            -120.0
                        } else {
                            20.0 * lvl.log10()
                        };
                        let gr = core.calculate_gain_reduction(db, -18.0, 4.0, 6.0);
                        let env = core.apply_envelope(ch, gr);
                        core.update_measured_makeup(env);
                    }
                    core.lookahead_process_frame(&[s0, s1], &mut la_out);
                }
                black_box(la_out)
            })
        });
        rt_group.bench_function("dynamics_core_reset", |b| {
            b.iter(|| {
                core.reset();
                black_box(core.measured_makeup_db())
            })
        });
    }
    {
        let mut adaa2 = adaa2_tanh();
        let mut buf = signal[..256].to_vec();
        rt_group.bench_function("adaa2_tanh_256", |b| {
            b.iter(|| {
                buf.copy_from_slice(&signal[..256]);
                adaa2.process_block(black_box(&mut buf));
                black_box(buf[255])
            })
        });
    }
    {
        let mut fdn = Fdn::new(16, 48_000.0);
        fdn.set_room_params(1.5, 0.3, 1.0, 48_000.0);
        rt_group.bench_function("fdn_16_lines_stereo_256f", |b| {
            b.iter(|| {
                let mut acc = 0.0_f32;
                for frame in 0..256 {
                    let (l, r) =
                        fdn.process_stereo(black_box(signal[frame]), black_box(signal[frame + 1]));
                    acc += l + r;
                }
                black_box(acc)
            })
        });
    }
    {
        let left_c: Vec<Complex<f32>> = (0..513)
            .map(|i| Complex::new((i as f32 * 0.1).sin(), (i as f32 * 0.2).cos()))
            .collect();
        let right_c: Vec<Complex<f32>> = (0..513)
            .map(|i| Complex::new((i as f32 * 0.3).cos(), (i as f32 * 0.4).sin()))
            .collect();
        rt_group.bench_function("simd_covariance_513", |b| {
            b.iter(|| {
                black_box(simd::compute_covariance_simd(
                    black_box(&left_c),
                    black_box(&right_c),
                    0,
                    513,
                ))
            })
        });

        let mut interleaved = vec![0.0_f32; 514];
        let mut de_l = vec![0.0_f32; 257];
        let mut de_r = vec![0.0_f32; 257];
        rt_group.bench_function("simd_interleave_deinterleave_257", |b| {
            b.iter(|| {
                simd::interleave_stereo(
                    black_box(&signal[..257]),
                    black_box(&signal[257..514]),
                    black_box(&mut interleaved),
                );
                simd::deinterleave_stereo(
                    black_box(&interleaved),
                    black_box(&mut de_l),
                    black_box(&mut de_r),
                );
                black_box(de_l[256] + de_r[256])
            })
        });

        let mut oct_buf = signal[..257 * 8].to_vec();
        let gains8 = [0.8_f32, 0.9, 1.0, 1.1, 0.7, 0.6, 1.2, 0.95];
        rt_group.bench_function("simd_per_channel_gain_8ch_257f", |b| {
            b.iter(|| {
                simd::apply_per_channel_gain_simd(black_box(&mut oct_buf), 8, black_box(&gains8));
                black_box(oct_buf[0])
            })
        });
    }
    rt_group.finish();
}

criterion_group!(benches, benchmarks);
criterion_main!(benches);
