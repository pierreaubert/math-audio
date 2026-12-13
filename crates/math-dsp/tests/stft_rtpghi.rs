#![allow(
    clippy::needless_range_loop,
    reason = "indexed loops clarify FFT bin and window sample arithmetic"
)]

use math_audio_dsp::rtpghi::{RtpghiProcessor, stretch_with_rtpghi};
use math_audio_dsp::stft::{
    BatchedRealFftProcessor, DualWindowStft, RealFftProcessor, RingAccumulator,
    design_dual_windows, generate_hann_window, generate_hann_window_symmetric,
    generate_sqrt_hann_window,
};
use proptest::prelude::*;

// ============================================================================
// Gate 2: Boundary Regimes & Guard Tests
// ============================================================================

#[test]
fn window_generators_handle_n_0_1_2_odd_and_large() {
    for &n in &[0usize, 1, 2, 3, 7, 15, 64, 4096, 16384] {
        let h = generate_hann_window(n);
        let hs = generate_hann_window_symmetric(n);
        let sh = generate_sqrt_hann_window(n);
        assert_eq!(h.len(), n);
        assert_eq!(hs.len(), n);
        assert_eq!(sh.len(), n);

        for i in 0..n {
            assert!(h[i].is_finite() && (0.0..=1.0 + 1e-6).contains(&h[i]));
            assert!(hs[i].is_finite() && (0.0..=1.0 + 1e-6).contains(&hs[i]));
            assert!(sh[i].is_finite() && (0.0..=1.0 + 1e-6).contains(&sh[i]));
        }

        if n >= 2 {
            // Symmetric Hann endpoints are zero and values are symmetric
            assert!(hs[0].abs() < 1e-6, "n={n}: hs[0]={}", hs[0]);
            assert!(hs[n - 1].abs() < 1e-6, "n={n}: hs[n-1]={}", hs[n - 1]);
            for i in 0..n {
                assert!(
                    (hs[i] - hs[n - 1 - i]).abs() < 1e-5,
                    "n={n}: hs[{i}]={} vs hs[{}]={}",
                    hs[i],
                    n - 1 - i,
                    hs[n - 1 - i]
                );
            }
        }
        if n == 1 {
            assert_eq!(h, vec![0.0]);
            assert_eq!(hs, vec![1.0]);
            assert_eq!(sh, vec![0.0]);
        }
    }
}

#[test]
fn design_dual_windows_covers_hop_ratios_and_odd_sizes() {
    let configs = [
        (64, 32, 16),   // 1/2 synth overlap
        (256, 128, 32), // 1/4 synth overlap
        (512, 128, 16), // 1/8 synth overlap
        (256, 256, 64), // equal analysis/synthesis
        (257, 129, 32), // odd analysis & synthesis
        (512, 65, 17),  // odd synthesis & prime hop
        (4096, 512, 64),
    ];

    for (ana, syn, hop) in configs {
        let (w_a, w_s) = design_dual_windows(ana, syn, hop);
        assert_eq!(w_a.len(), ana);
        assert_eq!(w_s.len(), ana);

        for residue in 0..hop {
            let sum: f32 = (residue..ana).step_by(hop).map(|i| w_a[i] * w_s[i]).sum();
            assert!(
                (sum - 1.0).abs() < 1e-4,
                "COLA failed for ({ana}, {syn}, {hop}) residue {residue}: {sum}"
            );
        }
    }
}

#[test]
#[should_panic(expected = "fft_size must be positive")]
fn real_fft_rejects_zero_forward() {
    let _ = RealFftProcessor::new_forward_only(0);
}

#[test]
#[should_panic(expected = "fft_size must be positive")]
fn real_fft_rejects_zero_bidirectional() {
    let _ = RealFftProcessor::new_bidirectional(0);
}

#[test]
#[should_panic(expected = "Inverse FFT not available")]
fn real_fft_forward_only_panics_on_inverse() {
    let mut fft = RealFftProcessor::new_forward_only(8);
    fft.inverse();
}

#[test]
#[should_panic(expected = "at least one channel")]
fn batched_fft_rejects_zero_channels() {
    let _ = BatchedRealFftProcessor::new_forward_only(0, 8);
}

#[test]
#[should_panic(expected = "fft_size must be positive")]
fn batched_fft_rejects_zero_fft_size() {
    let _ = BatchedRealFftProcessor::new_bidirectional(2, 0);
}

#[test]
#[should_panic(expected = "Inverse FFT not available")]
fn batched_fft_forward_only_panics_on_inverse() {
    let mut batched = BatchedRealFftProcessor::new_forward_only(2, 8);
    batched.inverse_all();
}

#[test]
#[should_panic(expected = "fft_size must be positive")]
fn rtpghi_rejects_zero_fft_size() {
    let _ = RtpghiProcessor::new(0, 4);
}

#[test]
#[should_panic(expected = "hop_size must be positive")]
fn rtpghi_rejects_zero_hop_size() {
    let _ = RtpghiProcessor::new(16, 0);
}

#[test]
fn real_and_batched_fft_handle_sizes_1_2_odd_and_large_and_dc_nyquist() {
    for &n in &[1usize, 2, 3, 5, 17, 64, 4096] {
        let mut fft = RealFftProcessor::new_bidirectional(n);
        assert_eq!(fft.fft_size, n);
        assert_eq!(fft.spectrum_size, n / 2 + 1);

        // DC tone
        fft.time_buffer.fill(1.5);
        fft.forward();
        assert!(
            (fft.freq_buffer[0].re - 1.5 * n as f32).abs() < 1e-3 * n as f32,
            "n={n}: DC bin mismatch {}",
            fft.freq_buffer[0]
        );
        assert!(fft.freq_buffer[0].im.abs() < 1e-4);
        fft.inverse();
        for &v in &fft.time_buffer {
            assert!((v / n as f32 - 1.5).abs() < 1e-4);
        }

        // Nyquist alternating tone for even n >= 2
        if n >= 2 && n.is_multiple_of(2) {
            for (i, s) in fft.time_buffer.iter_mut().enumerate() {
                *s = if i % 2 == 0 { 1.0 } else { -1.0 };
            }
            fft.forward();
            let nyq = n / 2;
            assert!(
                (fft.freq_buffer[nyq].re - n as f32).abs() < 1e-3 * n as f32,
                "n={n}: Nyquist bin mismatch {}",
                fft.freq_buffer[nyq]
            );
            fft.inverse();
            for (i, &v) in fft.time_buffer.iter().enumerate() {
                let want = if i % 2 == 0 { 1.0 } else { -1.0 };
                assert!((v / n as f32 - want).abs() < 1e-4);
            }
        }
    }

    // BatchedRealFftProcessor getters/mutators & multi-channel parity
    let channels = 4;
    let fft_size = 128;
    let mut batched = BatchedRealFftProcessor::new_bidirectional(channels, fft_size);
    assert_eq!(batched.channels(), channels);
    assert_eq!(batched.fft_size(), fft_size);
    assert_eq!(batched.spectrum_size(), fft_size / 2 + 1);

    for (idx, v) in batched.time_buffers_mut().iter_mut().enumerate() {
        *v = ((idx as f32) * 0.123).sin();
    }
    let orig_flat = batched.time_buffers().to_vec();
    batched.forward_all();
    let freq_copy = batched.freq_buffers().to_vec();
    for (dst, &src) in batched.freq_buffers_mut().iter_mut().zip(&freq_copy) {
        *dst = src * 0.5;
    }
    batched.inverse_all();
    for (idx, (&got, &want)) in batched.time_buffers().iter().zip(&orig_flat).enumerate() {
        assert!(
            (got / fft_size as f32 - 0.5 * want).abs() < 1e-4,
            "batched flat roundtrip mismatch at {idx}"
        );
    }

    // Exercise freq_channel_mut with per-channel scaling isolation
    batched.time_buffers_mut().copy_from_slice(&orig_flat);
    batched.forward_all();
    for ch in 0..channels {
        let ch_gain = (ch + 1) as f32 * 0.25;
        for bin in batched.freq_channel_mut(ch) {
            *bin *= ch_gain;
        }
    }
    batched.inverse_all();
    for ch in 0..channels {
        let ch_gain = (ch + 1) as f32 * 0.25;
        let orig_ch = &orig_flat[ch * fft_size..(ch + 1) * fft_size];
        for (i, (&got, &want)) in batched.time_channel(ch).iter().zip(orig_ch).enumerate() {
            assert!(
                (got / fft_size as f32 - ch_gain * want).abs() < 1e-4,
                "freq_channel_mut mismatch ch={ch} i={i}"
            );
        }
    }
}

#[test]
fn ring_accumulator_boundaries_and_reset_equivalence() {
    // window_size=1, hop_size=1
    let mut r1 = RingAccumulator::new(1, 1);
    assert!(r1.push(42.0));
    let mut w = [0.0f32; 1];
    r1.read_window(&mut w);
    assert_eq!(w, [42.0]);

    // hop_size > window_size
    let mut r_sparse = RingAccumulator::new(3, 5);
    let mut triggers = Vec::new();
    let mut w3 = [0.0f32; 3];
    for i in 0..12 {
        if r_sparse.push(i as f32) {
            triggers.push(i);
            r_sparse.read_window(&mut w3);
        }
    }
    assert_eq!(triggers, vec![4, 9]);
    assert_eq!(w3, [7.0, 8.0, 9.0]);

    // reset() equivalence with fresh instance
    let mut r_fresh = RingAccumulator::new(4, 2);
    r_sparse.reset();
    let mut r_dirty = RingAccumulator::new(4, 2);
    for i in 0..7 {
        r_dirty.push(i as f32 * 3.0);
    }
    r_dirty.reset();
    for i in 0..10 {
        let s = (i as f32) * 0.5 - 2.0;
        assert_eq!(r_fresh.push(s), r_dirty.push(s));
        let mut wf = [0.0f32; 4];
        let mut wd = [0.0f32; 4];
        r_fresh.read_window(&mut wf);
        r_dirty.read_window(&mut wd);
        assert_eq!(wf, wd);
    }
}

#[test]
fn dual_window_stft_manual_api_empty_n1_n2_dc_nyquist_and_reset() {
    for &(ana, syn, hop) in &[(64, 16, 8), (128, 64, 16), (256, 32, 4)] {
        let mut stft = DualWindowStft::new(ana, syn, hop);
        assert_eq!(stft.latency_samples(), ana - 1);

        // Empty block + finish_into produces zeros
        let mut empty_out = [];
        stft.process_block(&[], &mut empty_out, |_| {});
        let mut drain = vec![0.0f32; stft.latency_samples()];
        stft.finish_into(&mut drain, |_| {});
        assert!(drain.iter().all(|&x| x == 0.0));

        // N = 1, 2, odd, DC, Nyquist via manual analyze/freq_buffer_mut/synthesize_in_place/read_output
        for &len in &[1usize, 2, 7, 255] {
            let signal: Vec<f32> = (0..len)
                .map(|i| if i % 2 == 0 { 0.75 } else { -0.75 })
                .collect();
            let mut out = Vec::with_capacity(len + stft.latency_samples());
            for &s in &signal {
                if stft.analyze(s) {
                    let fb = stft.freq_buffer_mut();
                    // Verify spectrum size matches ana / 2 + 1 and scale by 2.0
                    assert_eq!(fb.len(), ana / 2 + 1);
                    for c in fb.iter_mut() {
                        *c *= 2.0;
                    }
                    stft.synthesize_in_place();
                }
                out.push(stft.read_output());
            }
            let mut tail = vec![0.0f32; stft.latency_samples()];
            stft.finish_into(&mut tail, |fb| {
                for c in fb.iter_mut() {
                    *c *= 2.0;
                }
            });
            out.extend_from_slice(&tail);

            let lat = stft.latency_samples();
            for (i, &want) in signal.iter().enumerate() {
                assert!(
                    (out[lat + i] - 2.0 * want).abs() < 1e-4,
                    "({ana},{syn},{hop}) len={len} i={i}: got={}, want={}",
                    out[lat + i],
                    2.0 * want
                );
            }
        }

        // Direct mid-stream DualWindowStft::reset() equivalence against a fresh instance
        let mut stft_fresh = DualWindowStft::new(ana, syn, hop);
        let mut stft_dirty = DualWindowStft::new(ana, syn, hop);
        let dirty_input: Vec<f32> = (0..(ana + 13))
            .map(|i| (i as f32 * 0.31).sin() * 2.5)
            .collect();
        let mut dirty_out = vec![0.0f32; dirty_input.len()];
        stft_dirty.process_block(&dirty_input, &mut dirty_out, |_| {});
        stft_dirty.reset();

        let probe: Vec<f32> = (0..(ana + 29)).map(|i| (i as f32 * 0.17).cos()).collect();
        let mut out_fresh = vec![0.0f32; probe.len() + stft_fresh.latency_samples()];
        let mut out_dirty = vec![0.0f32; probe.len() + stft_dirty.latency_samples()];
        stft_fresh.process_block(&probe, &mut out_fresh[..probe.len()], |_| {});
        stft_dirty.process_block(&probe, &mut out_dirty[..probe.len()], |_| {});
        stft_fresh.finish_into(&mut out_fresh[probe.len()..], |_| {});
        stft_dirty.finish_into(&mut out_dirty[probe.len()..], |_| {});
        assert_eq!(
            out_fresh, out_dirty,
            "mid-stream reset() must match fresh state"
        );
    }
}

#[test]
fn rtpghi_boundary_regimes_scales_silence_dc_nyquist_stretch() {
    // 1. Small/odd/large fft_size, latency_samples, reset equivalence
    for &(fft_size, hop_size) in &[(2usize, 1usize), (15, 4), (64, 16), (512, 64)] {
        let mut proc1 = RtpghiProcessor::new(fft_size, hop_size);
        let mut proc2 = RtpghiProcessor::new(fft_size, hop_size);
        assert_eq!(proc1.latency_samples(), fft_size);
        let spec_len = fft_size / 2 + 1;

        // Dirty proc1 with silence, tiny, huge, NaN/Inf, then reset
        let mut out = vec![0.0f32; spec_len];
        proc1.process_frame_into(&vec![0.0; spec_len], &mut out);
        proc1.process_frame_into(&vec![1e-30; spec_len], &mut out);
        proc1.process_frame_into(&vec![1e6; spec_len], &mut out);
        proc1.process_frame_into(&vec![f32::NAN; spec_len], &mut out);
        proc1.process_frame_into(&vec![f32::INFINITY; spec_len], &mut out);
        proc1.reset();

        // After reset, proc1 must match fresh proc2 bit-for-bit
        for f in 0..5 {
            let mags: Vec<f32> = (0..spec_len)
                .map(|k| ((k + f) as f32 * 0.25 + 0.1).abs())
                .collect();
            let p1 = proc1.process_frame(&mags);
            let p2 = proc2.process_frame(&mags);
            assert_eq!(p1, p2);
            assert!(p1.iter().all(|p| p.is_finite()));
        }
    }

    // 2. DC-only and Nyquist-only spectra
    let fft_size = 64;
    let hop_size = 16;
    let spec_len = fft_size / 2 + 1;
    let mut proc = RtpghiProcessor::new(fft_size, hop_size);

    let mut dc = vec![0.0f32; spec_len];
    dc[0] = 1.0;
    let _ = proc.process_frame(&dc);
    let p_dc = proc.process_frame(&dc);
    assert!(
        p_dc[0].abs() < 1e-6,
        "DC advance should be 0, got {}",
        p_dc[0]
    );

    proc.reset();
    let mut nyq = vec![0.0f32; spec_len];
    nyq[spec_len - 1] = 1.0;
    let _ = proc.process_frame(&nyq);
    let p_nyq = proc.process_frame(&nyq);
    // Nyquist advance for hop=16, M=64: 2*pi*(32)*16/64 = 16*pi == 0 mod 2*pi
    assert!(p_nyq[spec_len - 1].is_finite());

    // 3. stretch_with_rtpghi: <1, =1, >1, <=0, NaN, Inf
    let frames = vec![vec![1.0f32; spec_len]; 6];
    assert!(stretch_with_rtpghi(&frames, 0.0, fft_size, hop_size).is_empty());
    assert!(stretch_with_rtpghi(&frames, -1.5, fft_size, hop_size).is_empty());
    assert!(stretch_with_rtpghi(&frames, f64::NAN, fft_size, hop_size).is_empty());
    assert!(stretch_with_rtpghi(&frames, f64::INFINITY, fft_size, hop_size).is_empty());

    let compressed = stretch_with_rtpghi(&frames, 0.5, fft_size, hop_size);
    assert_eq!(compressed.len(), 3);
    let same = stretch_with_rtpghi(&frames, 1.0, fft_size, hop_size);
    assert_eq!(same.len(), 6);
    let stretched = stretch_with_rtpghi(&frames, 2.25, fft_size, hop_size);
    assert_eq!(stretched.len(), 14);
    for frame in compressed.iter().chain(&same).chain(&stretched) {
        assert_eq!(frame.len(), spec_len);
        assert!(frame.iter().all(|p| p.is_finite()));
    }
}

// ============================================================================
// Gate 3: proptest! Invariants Across All Public Entry Points
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// INVARIANT: Periodic Hann and sqrt-Hann satisfy 50% overlap COLA for even N >= 2,
    /// and symmetric Hann is symmetric with zero endpoints.
    #[test]
    fn prop_hann_windows_symmetry_and_cola(half_n in 1usize..256) {
        let n = half_n * 2;
        let hann = generate_hann_window(n);
        let hann_sym = generate_hann_window_symmetric(n);
        let sqrt_hann = generate_sqrt_hann_window(n);

        for i in 0..half_n {
            let sum_hann = hann[i] + hann[i + half_n];
            let sum_sqrt = sqrt_hann[i] * sqrt_hann[i] + sqrt_hann[i + half_n] * sqrt_hann[i + half_n];
            prop_assert!((sum_hann - 1.0).abs() < 1e-5);
            prop_assert!((sum_sqrt - 1.0).abs() < 1e-5);
        }

        if n >= 2 {
            prop_assert!(hann_sym[0].abs() < 1e-6);
            prop_assert!(hann_sym[n - 1].abs() < 1e-6);
            for i in 0..n {
                prop_assert!((hann_sym[i] - hann_sym[n - 1 - i]).abs() < 1e-5);
            }
        }
    }

    /// INVARIANT: design_dual_windows satisfies exact pointwise COLA on every hop residue.
    #[test]
    fn prop_design_dual_windows_cola(
        hop_exp in 2u32..5,
        syn_mult in 2usize..6,
        ana_extra in 0usize..4,
    ) {
        let hop = 1usize << hop_exp; // 4, 8, 16
        let syn = syn_mult * hop;
        let ana = syn + ana_extra * hop;
        let (w_a, w_s) = design_dual_windows(ana, syn, hop);

        prop_assert_eq!(w_a.len(), ana);
        prop_assert_eq!(w_s.len(), ana);

        for r in 0..hop {
            let sum: f32 = (r..ana).step_by(hop).map(|i| w_a[i] * w_s[i]).sum();
            prop_assert!((sum - 1.0).abs() < 1e-4, "residue {r} sum={sum}");
        }
    }

    /// INVARIANT: RealFftProcessor satisfies linearity, Parseval's theorem, and forward-inverse roundtrip.
    #[test]
    fn prop_real_fft_linearity_parseval_roundtrip(
        fft_size in 2usize..130,
        a in -3.0f32..3.0f32,
        b in -3.0f32..3.0f32,
        seed_x in any::<u64>(),
        seed_y in any::<u64>(),
    ) {
        let gen_vec = |seed: u64| -> Vec<f32> {
            let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
            (0..fft_size)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((s >> 40) as f32) / (1u32 << 24) as f32 * 2.0 - 1.0
                })
                .collect()
        };
        let x = gen_vec(seed_x);
        let y = gen_vec(seed_y);

        let mut fx = RealFftProcessor::new_forward_only(fft_size);
        let mut fy = RealFftProcessor::new_forward_only(fft_size);
        let mut fxy = RealFftProcessor::new_bidirectional(fft_size);

        fx.time_buffer.copy_from_slice(&x);
        fy.time_buffer.copy_from_slice(&y);
        for i in 0..fft_size {
            fxy.time_buffer[i] = a * x[i] + b * y[i];
        }
        let expected_xy = fxy.time_buffer.clone();

        fx.forward();
        fy.forward();
        fxy.forward();

        // Linearity
        for k in 0..fxy.spectrum_size {
            let expected = fx.freq_buffer[k] * a + fy.freq_buffer[k] * b;
            let diff = (fxy.freq_buffer[k] - expected).norm();
            prop_assert!(diff < 1e-2, "linearity diff {diff} at bin {k}, N={fft_size}");
        }

        // Parseval's identity on x
        let time_energy: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let mut freq_energy = f64::from(fx.freq_buffer[0].norm_sqr());
        let last_double = if fft_size.is_multiple_of(2) {
            freq_energy += f64::from(fx.freq_buffer[fft_size / 2].norm_sqr());
            fft_size / 2
        } else {
            fx.spectrum_size
        };
        for k in 1..last_double {
            freq_energy += 2.0 * f64::from(fx.freq_buffer[k].norm_sqr());
        }
        freq_energy /= fft_size as f64;
        prop_assert!(
            (time_energy - freq_energy).abs() < 1e-3 * time_energy.max(1.0),
            "Parseval mismatch: time={time_energy}, freq={freq_energy}, N={fft_size}"
        );

        // Inverse roundtrip
        fxy.inverse();
        let inv_scale = 1.0 / fft_size as f32;
        for i in 0..fft_size {
            prop_assert!((fxy.time_buffer[i] * inv_scale - expected_xy[i]).abs() < 1e-3);
        }
    }

    /// INVARIANT: BatchedRealFftProcessor matches independent RealFftProcessor per channel.
    #[test]
    fn prop_batched_fft_matches_independent(
        channels in 1usize..6,
        fft_size in 2usize..66,
        seed in any::<u64>(),
    ) {
        let mut batched = BatchedRealFftProcessor::new_bidirectional(channels, fft_size);
        let mut s = seed ^ 0xa076_1d64_78bd_642f;
        for ch in 0..channels {
            for sample in batched.time_channel_mut(ch).iter_mut() {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *sample = ((s >> 40) as f32) / (1u32 << 24) as f32 * 2.0 - 1.0;
            }
        }
        let inputs: Vec<Vec<f32>> = (0..channels).map(|c| batched.time_channel(c).to_vec()).collect();
        batched.forward_all();

        for (ch, input) in inputs.iter().enumerate() {
            let mut single = RealFftProcessor::new_forward_only(fft_size);
            single.time_buffer.copy_from_slice(input);
            single.forward();
            for (a, b) in batched.freq_channel(ch).iter().zip(&single.freq_buffer) {
                prop_assert!((a - b).norm() < 1e-4);
            }
        }

        for ch in 0..channels {
            let ch_gain = (ch + 1) as f32 * 0.5;
            for bin in batched.freq_channel_mut(ch) {
                *bin *= ch_gain;
            }
        }

        batched.inverse_all();
        let inv_scale = 1.0 / fft_size as f32;
        for (ch, input) in inputs.iter().enumerate() {
            let ch_gain = (ch + 1) as f32 * 0.5;
            for (&got, &want) in batched.time_channel(ch).iter().zip(input) {
                prop_assert!((got * inv_scale - ch_gain * want).abs() < 1e-4);
            }
        }
    }

    /// INVARIANT: RingAccumulator triggers at exact hop intervals once filled and reads oldest-first.
    #[test]
    fn prop_ring_accumulator_exact_schedule_and_window(
        window_size in 1usize..32,
        hop_size in 1usize..32,
        extra in 0usize..64,
    ) {
        let total = window_size + hop_size + extra;
        let mut ring = RingAccumulator::new(window_size, hop_size);
        let mut win = vec![0.0f32; window_size];
        let mut since = 0usize;
        let mut filled = false;

        for i in 0..total {
            let val = (i + 1) as f32;
            let got = ring.push(val);
            since += 1;
            if !filled && since >= window_size {
                filled = true;
            }
            let expected_trigger = if filled && since >= hop_size {
                since = 0;
                true
            } else {
                false
            };
            prop_assert_eq!(got, expected_trigger);

            if got {
                ring.read_window(&mut win);
                for (j, &v) in win.iter().enumerate() {
                    let expected_sample = (i + 1 - window_size + j + 1) as f32;
                    prop_assert_eq!(v, expected_sample);
                }
            }
        }
    }

    /// INVARIANT: DualWindowStft identity passthrough + finish_into recovers arbitrary finite signals
    /// at exact latency_samples(), and linearity + reset() hold.
    #[test]
    fn prop_dual_window_stft_reconstruction_and_linearity(
        hop_exp in 2u32..4, // 4, 8
        syn_mult in 2usize..5,
        ana_mult in 1usize..3,
        gain in -3.0f32..3.0f32,
        chunk_size in 1usize..37,
        signal in prop::collection::vec(-1.0f32..1.0f32, 0..160),
    ) {
        let hop = 1usize << hop_exp;
        let syn = syn_mult * hop;
        let ana = syn * ana_mult;
        let mut stft = DualWindowStft::new(ana, syn, hop);
        let lat = stft.latency_samples();
        prop_assert_eq!(lat, ana - 1);

        let mut out = vec![0.0f32; signal.len() + lat];
        for (in_chunk, out_chunk) in signal.chunks(chunk_size).zip(out[..signal.len()].chunks_mut(chunk_size)) {
            stft.process_block(in_chunk, out_chunk, |spec| {
                for c in spec.iter_mut() {
                    *c *= gain;
                }
            });
        }
        stft.finish_into(&mut out[signal.len()..], |spec| {
            for c in spec.iter_mut() {
                *c *= gain;
            }
        });

        for i in 0..lat.min(out.len()) {
            prop_assert!(out[i].abs() < 1e-4, "startup sample {i} non-zero: {}", out[i]);
        }
        for (i, &want) in signal.iter().enumerate() {
            prop_assert!(
                (out[lat + i] - gain * want).abs() < 2e-4,
                "reconstruction mismatch at {i}: got={}, want={}",
                out[lat + i],
                gain * want
            );
        }

        // Direct mid-stream reset() equivalence against fresh instance
        let mut fresh = DualWindowStft::new(ana, syn, hop);
        let mut dirty = DualWindowStft::new(ana, syn, hop);
        let mut scratch = vec![0.0f32; signal.len()];
        dirty.process_block(&signal, &mut scratch, |_| {});
        dirty.reset();
        let mut fresh_out = vec![0.0f32; signal.len() + lat];
        let mut dirty_out = vec![0.0f32; signal.len() + lat];
        fresh.process_block(&signal, &mut fresh_out[..signal.len()], |_| {});
        dirty.process_block(&signal, &mut dirty_out[..signal.len()], |_| {});
        fresh.finish_into(&mut fresh_out[signal.len()..], |_| {});
        dirty.finish_into(&mut dirty_out[signal.len()..], |_| {});
        prop_assert_eq!(fresh_out, dirty_out);
    }

    /// INVARIANT: RtpghiProcessor and stretch_with_rtpghi are bounded in (-pi, pi], finite,
    /// allocation-parity-consistent, and invariant to positive global amplitude scaling.
    #[test]
    fn prop_rtpghi_bounded_and_scale_invariant(
        fft_exp in 4u32..8, // 16..128
        hop_div in 2usize..5,
        scale in 1e-4f32..1e4f32,
        stretch in 0.4f64..2.5f64,
        n_frames in 1usize..8,
        seed in any::<u64>(),
    ) {
        let fft_size = 1usize << fft_exp;
        let hop_size = (fft_size / hop_div).max(1);
        let spec_len = fft_size / 2 + 1;

        let mut s = seed ^ 0x517c_c1b7_2722_0a95;
        let frames: Vec<Vec<f32>> = (0..n_frames)
            .map(|_| {
                (0..spec_len)
                    .map(|_| {
                        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        let u = ((s >> 40) as f32) / (1u32 << 24) as f32;
                        if u < 0.1 { 0.0 } else { u }
                    })
                    .collect()
            })
            .collect();
        let scaled_frames: Vec<Vec<f32>> = frames
            .iter()
            .map(|f| f.iter().map(|&v| v * scale).collect())
            .collect();

        let mut p_orig = RtpghiProcessor::new(fft_size, hop_size);
        let mut p_scaled = RtpghiProcessor::new(fft_size, hop_size);
        let mut p_into = RtpghiProcessor::new(fft_size, hop_size);
        let mut buf_into = vec![0.0f32; spec_len];

        for (f_orig, f_scaled) in frames.iter().zip(&scaled_frames) {
            let ph_orig = p_orig.process_frame(f_orig);
            let ph_scaled = p_scaled.process_frame(f_scaled);
            p_into.process_frame_into(f_orig, &mut buf_into);
            prop_assert_eq!(&ph_orig, &buf_into);

            for (&a, &b) in ph_orig.iter().zip(&ph_scaled) {
                prop_assert!(a.is_finite());
                prop_assert!(a.abs() <= std::f32::consts::PI + 1e-4);
                prop_assert!((a - b).abs() < 1e-3, "scale invariance diff: {a} vs {b}");
            }
        }

        let stretched = stretch_with_rtpghi(&frames, stretch, fft_size, hop_size);
        let expected_len = (n_frames as f64 * stretch).ceil() as usize;
        prop_assert_eq!(stretched.len(), expected_len);
        for frame in &stretched {
            prop_assert_eq!(frame.len(), spec_len);
            for &p in frame {
                prop_assert!(p.is_finite());
                prop_assert!(p.abs() <= std::f32::consts::PI + 1e-4);
            }
        }
    }
}
