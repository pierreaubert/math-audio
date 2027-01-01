//! Phase 4 property-based & boundary tests for `fdn`, `fdw`, and `tonal_transient`.
//!
//! Covers every public entry point:
//! - `Fdn::{new, set_feedback_matrix_kind, feedback_matrix_kind, set_room_params,
//!   process_stereo, saturated, saturated_count, clear_saturation,
//!   is_feedback_matrix_unitary, reset}`, `FeedbackMatrixKind`
//! - `analyze_impulse_response_fdw`, `FdwConfig`, `FdwAnalysis`
//! - `TonalTransientSeparator::{new, set_mask_power, process, reset}`

use math_audio_dsp::fdn::{Fdn, FeedbackMatrixKind};
use math_audio_dsp::fdw::{FdwAnalysis, FdwConfig, analyze_impulse_response_fdw};
use math_audio_dsp::tonal_transient::TonalTransientSeparator;
use proptest::prelude::*;
use stats_alloc::{Region, StatsAlloc};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Mutex;

static MEASURED_ALLOC: StatsAlloc<System> = StatsAlloc::system();
static ALLOC_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    static MEASURE_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}

struct ThreadScopedStatsAlloc;

unsafe impl GlobalAlloc for ThreadScopedStatsAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if MEASURE_THIS_THREAD.try_with(Cell::get).unwrap_or(false) {
            unsafe { MEASURED_ALLOC.alloc(layout) }
        } else {
            unsafe { System.alloc(layout) }
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if MEASURE_THIS_THREAD.try_with(Cell::get).unwrap_or(false) {
            unsafe { MEASURED_ALLOC.dealloc(ptr, layout) }
        } else {
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if MEASURE_THIS_THREAD.try_with(Cell::get).unwrap_or(false) {
            unsafe { MEASURED_ALLOC.alloc_zeroed(layout) }
        } else {
            unsafe { System.alloc_zeroed(layout) }
        }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if MEASURE_THIS_THREAD.try_with(Cell::get).unwrap_or(false) {
            unsafe { MEASURED_ALLOC.realloc(ptr, layout, new_size) }
        } else {
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }
}

#[global_allocator]
static GLOBAL: ThreadScopedStatsAlloc = ThreadScopedStatsAlloc;

struct MeasureGuard;

impl MeasureGuard {
    fn enter() -> Self {
        MEASURE_THIS_THREAD.with(|c| c.set(true));
        Self
    }
}

impl Drop for MeasureGuard {
    fn drop(&mut self) {
        MEASURE_THIS_THREAD.with(|c| c.set(false));
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// UNITARITY & STABILITY: Both Hadamard and Householder matrices stay unitary
    /// for any `num_lines` and any sample rate in `8k..=192k`, and FDN outputs
    /// stay finite under arbitrary inputs including `reset()` equivalence.
    #[test]
    fn fdn_unitarity_stability_and_reset_equivalence(
        raw_lines in 0usize..=32,
        sr in 8_000.0_f64..=192_000.0_f64,
        rt60 in 0.05_f32..=10.0_f32,
        damping in 0.0_f32..=1.0_f32,
        size in 0.25_f32..=2.5_f32,
        use_householder in any::<bool>(),
        samples in prop::collection::vec((-2.0_f32..2.0_f32, -2.0_f32..2.0_f32), 16..128),
    ) {
        let kind = if use_householder {
            FeedbackMatrixKind::Householder
        } else {
            FeedbackMatrixKind::Hadamard
        };

        let mut fdn = Fdn::new(raw_lines, sr);
        fdn.set_feedback_matrix_kind(kind);
        prop_assert_eq!(fdn.feedback_matrix_kind(), kind);
        prop_assert!(fdn.is_feedback_matrix_unitary(1e-4));
        prop_assert!(!fdn.is_feedback_matrix_unitary(f32::NAN));
        prop_assert!(!fdn.is_feedback_matrix_unitary(-1e-3));

        fdn.set_room_params(rt60, damping, size, sr);
        for &(l, r) in &samples {
            let (ol, or) = fdn.process_stereo(l, r);
            prop_assert!(ol.is_finite() && or.is_finite());
            prop_assert!(ol.abs() <= 4.0 && or.abs() <= 4.0);
        }

        // Reset equivalence: after reset(), processing the same sequence must
        // match a freshly configured Fdn sample-for-sample.
        fdn.reset();
        prop_assert!(!fdn.saturated());
        prop_assert_eq!(fdn.saturated_count(), 0);

        let mut fresh = Fdn::new(raw_lines, sr);
        fresh.set_feedback_matrix_kind(kind);
        fresh.set_room_params(rt60, damping, size, sr);

        for &(l, r) in &samples {
            prop_assert_eq!(fdn.process_stereo(l, r), fresh.process_stereo(l, r));
        }
    }

    /// FDW SCALE INVARIANCE & MONOTONICITY: Scaling a non-zero IR by `c` shifts
    /// `magnitude_db` and `full_energy_db` by `20 log10(c)` while leaving
    /// `direct_energy_ratio` (== `correction_depth`) invariant, frequencies strictly
    /// ascending within `[min_freq, max_freq]`, and `window_ms` non-increasing.
    #[test]
    fn fdw_scale_invariance_and_bounds(
        sr in 8_000.0_f32..=192_000.0_f32,
        scale in 1e-6_f32..1e6_f32,
        direct_idx in 16usize..128,
        refl_offset in 48usize..256,
        refl_gain in 0.0_f32..0.9_f32,
    ) {
        let len = 512usize;
        let mut ir = vec![0.0_f32; len];
        ir[direct_idx] = 1.0;
        let refl_idx = (direct_idx + refl_offset).min(len - 1);
        ir[refl_idx] += refl_gain;

        let scaled: Vec<f32> = ir.iter().map(|&x| x * scale).collect();
        let cfg = FdwConfig {
            num_points: 24,
            min_freq_hz: 50.0,
            max_freq_hz: (sr * 0.45).max(100.0),
            smoothing_octaves: 0.0,
            ..Default::default()
        };

        let base: FdwAnalysis = analyze_impulse_response_fdw(&ir, sr, Some(direct_idx), &cfg).unwrap();
        let sc: FdwAnalysis = analyze_impulse_response_fdw(&scaled, sr, Some(direct_idx), &cfg).unwrap();

        prop_assert_eq!(base.direct_sound_sample, direct_idx);
        prop_assert_eq!(base.frequencies.len(), cfg.num_points);
        prop_assert_eq!(&base.direct_energy_ratio, &base.correction_depth);

        let expected_shift = 20.0 * f64::from(scale).log10();
        for i in 0..cfg.num_points {
            prop_assert!(base.frequencies[i] >= cfg.min_freq_hz - 1e-3);
            prop_assert!(base.frequencies[i] <= cfg.max_freq_hz + 1e-3);
            if i > 0 {
                prop_assert!(base.frequencies[i] > base.frequencies[i - 1]);
                prop_assert!(base.window_ms[i] <= base.window_ms[i - 1] + 0.5);
            }
            let r = base.direct_energy_ratio[i];
            prop_assert!(r.is_finite() && (0.0..=1.0).contains(&r));
            prop_assert!((sc.direct_energy_ratio[i] - r).abs() < 1e-4);

            let dm = f64::from(sc.magnitude_db[i] - base.magnitude_db[i]);
            let df = f64::from(sc.full_energy_db[i] - base.full_energy_db[i]);
            prop_assert!((dm - expected_shift).abs() < 1e-2, "mag shift {dm} vs {expected_shift}");
            prop_assert!((df - expected_shift).abs() < 1e-2, "full shift {df} vs {expected_shift}");
        }
    }

    /// WIENER COMPLEMENTARITY & SCALE INVARIANCE: `TonalTransientSeparator`
    /// masks stay in `[0, 1]`, sum to `1.0`, are scale-invariant over wide
    /// amplitude & exponent regimes, and `reset()` restores fresh state.
    #[test]
    fn tonal_transient_complementarity_scale_and_reset(
        num_bins in 1usize..48,
        time_k in 1usize..9,
        freq_k in 1usize..9,
        mask_power in 0.0_f32..80.0_f32,
        scale in 1e-6_f32..1e4_f32,
        frame in prop::collection::vec(0.01_f32..2.0_f32, 48),
    ) {
        let mags: Vec<f32> = frame[..num_bins].to_vec();
        let scaled: Vec<f32> = mags.iter().map(|&v| v * scale).collect();

        let mut sep1 = TonalTransientSeparator::new(num_bins, time_k, freq_k);
        let mut sep2 = TonalTransientSeparator::new(num_bins, time_k, freq_k);
        sep1.set_mask_power(mask_power);
        sep2.set_mask_power(mask_power);

        let mut mt1 = vec![0.0_f32; num_bins];
        let mut mr1 = vec![0.0_f32; num_bins];
        let mut mt2 = vec![0.0_f32; num_bins];
        let mut mr2 = vec![0.0_f32; num_bins];

        for _ in 0..3 {
            sep1.process(&mags, &mut mt1, &mut mr1);
            sep2.process(&scaled, &mut mt2, &mut mr2);
        }

        for b in 0..num_bins {
            prop_assert!(mt1[b].is_finite() && mr1[b].is_finite());
            prop_assert!((0.0..=1.0).contains(&mt1[b]) && (0.0..=1.0).contains(&mr1[b]));
            prop_assert!((mt1[b] + mr1[b] - 1.0).abs() < 1e-5);
            prop_assert!(
                (mt1[b] - mt2[b]).abs() < 1e-4 && (mr1[b] - mr2[b]).abs() < 1e-4,
                "scale variance at bin {b}: ({}, {}) vs ({}, {})",
                mt1[b], mr1[b], mt2[b], mr2[b]
            );
        }

        // Reset restores initial state.
        sep1.reset();
        let mut fresh = TonalTransientSeparator::new(num_bins, time_k, freq_k);
        fresh.set_mask_power(mask_power);
        sep1.process(&mags, &mut mt1, &mut mr1);
        fresh.process(&mags, &mut mt2, &mut mr2);
        prop_assert_eq!(mt1, mt2);
        prop_assert_eq!(mr1, mr2);
    }
}

#[test]
fn fdn_boundary_regimes_and_saturation() {
    // N = 0, 1, 2, large, extreme sample rates, non-finite inputs, denormals, huge 1e6.
    for n in [0usize, 1, 2, 3, 16, 128] {
        for sr in [8_000.0_f64, 44_100.0, 48_000.0, 192_000.0] {
            let mut fdn = Fdn::new(n, sr);
            assert!(fdn.is_feedback_matrix_unitary(1e-4));
            let (l, r) = fdn.process_stereo(0.0, 0.0);
            assert_eq!((l, r), (0.0, 0.0));
        }
    }

    // Extreme RT60, NaN damping, Inf size, non-positive sample rate must not panic or poison.
    let mut fdn = Fdn::new(8, 48_000);
    fdn.set_room_params(1000.0, f32::NAN, f32::INFINITY, 48_000);
    let (l0, r0) = fdn.process_stereo(1.0, 1.0);
    assert!(l0.is_finite() && r0.is_finite());

    fdn.set_room_params(0.0, 0.5, 0.0, -48_000.0);
    let (l1, r1) = fdn.process_stereo(1e-40, -1e-40);
    assert!(l1.is_finite() && r1.is_finite());

    // 1e6 drive must latch saturation and increment saturated_count.
    let mut hot = Fdn::new(8, 48_000);
    hot.set_room_params(1.0, 0.0, 0.1, 48_000);
    for _ in 0..512 {
        let (l, r) = hot.process_stereo(1e6, 1e6);
        assert!(l.is_finite() && r.is_finite() && l.abs() <= 4.0 && r.abs() <= 4.0);
    }
    assert!(hot.saturated());
    assert!(hot.saturated_count() > 0);
    hot.clear_saturation();
    assert!(!hot.saturated());
    assert_eq!(hot.saturated_count(), 0);
}

#[test]
fn fdw_boundary_regimes() {
    // N = 1, 2, zero IR, huge IR (1e20), extreme sample rates.
    for sr in [8_000.0_f32, 48_000.0, 192_000.0] {
        let cfg = FdwConfig {
            num_points: 8,
            min_freq_hz: 50.0,
            max_freq_hz: 2_000.0,
            smoothing_octaves: 1.0 / 6.0,
            ..Default::default()
        };
        for len in [1usize, 2, 16, 1024] {
            let zero = vec![0.0_f32; len];
            let res_z = analyze_impulse_response_fdw(&zero, sr, None, &cfg).unwrap();
            assert!(res_z.magnitude_db.iter().all(|v| v.is_finite()));
            assert!(res_z.direct_energy_ratio.iter().all(|&v| v == 0.0));

            let mut imp = vec![0.0_f32; len];
            imp[len / 2] = 1e20;
            let res_h = analyze_impulse_response_fdw(&imp, sr, None, &cfg).unwrap();
            assert_eq!(res_h.direct_sound_sample, len / 2);
            assert!(res_h.magnitude_db.iter().all(|v| v.is_finite()));
            assert!(res_h.full_energy_db.iter().all(|v| v.is_finite()));
            assert!(res_h.direct_energy_ratio.iter().all(|v| v.is_finite()));
        }
    }

    // Invalid configs must fail cleanly.
    let ir = vec![1.0_f32; 64];
    assert!(
        analyze_impulse_response_fdw(
            &ir,
            48_000.0,
            None,
            &FdwConfig {
                num_points: 0,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        analyze_impulse_response_fdw(
            &ir,
            48_000.0,
            None,
            &FdwConfig {
                max_window_ms: f32::INFINITY,
                ..Default::default()
            }
        )
        .is_err()
    );
}

#[test]
fn tonal_transient_boundary_regimes() {
    // N = 0, 1, 2, large, silence, denormals, mask_power = 0 / 1 / large / inf / NaN.
    let mut sep0 = TonalTransientSeparator::new(0, 0, 0);
    sep0.process(&[], &mut [], &mut []);
    sep0.reset();

    for n in [1usize, 2, 1025] {
        for power in [0.0_f32, 1.0, 2.0, 100.0, f32::INFINITY, f32::NAN] {
            let mut sep = TonalTransientSeparator::new(n, 4, 6);
            sep.set_mask_power(power);
            let mut mt = vec![0.0_f32; n];
            let mut mr = vec![0.0_f32; n];

            // Silence -> 0.5 / 0.5
            let silence = vec![0.0_f32; n];
            sep.process(&silence, &mut mt, &mut mr);
            assert!(mt.iter().all(|&v| (v - 0.5).abs() < 1e-6));
            assert!(mr.iter().all(|&v| (v - 0.5).abs() < 1e-6));

            // Denormals & negative/non-finite resilience
            let weird: Vec<f32> = (0..n)
                .map(|i| match i % 4 {
                    0 => 1e-40,
                    1 => -1.0,
                    2 => f32::NAN,
                    _ => 1.0,
                })
                .collect();
            sep.process(&weird, &mut mt, &mut mr);
            for b in 0..n {
                assert!(mt[b].is_finite() && mr[b].is_finite());
                assert!((mt[b] + mr[b] - 1.0).abs() < 1e-5);
            }
        }
    }
}

// ============================================================================
// Spec 003 — GAP-003-04 FDN zero-allocation hot path, bounded lines, +Inf params
// ============================================================================

#[test]
fn gap_003_04_fdn_zero_alloc_hot_path_and_matrix_switch() {
    let _lock = ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _measure = MeasureGuard::enter();

    for use_velvet in [false, true] {
        let mut fdn = Fdn::new(16, 48_000.0).with_spatialized_velvet(use_velvet);
        fdn.set_room_params(1.5, 0.3, 1.0, 48_000.0);

        let region = Region::new(&MEASURED_ALLOC);
        fdn.set_feedback_matrix_kind(FeedbackMatrixKind::Householder);
        fdn.set_feedback_matrix_kind(FeedbackMatrixKind::Hadamard);
        for i in 0..10_000 {
            let x = if i == 0 { 1.0 } else { 0.0 };
            let (l, r) = fdn.process_stereo(x, x);
            assert!(l.is_finite() && r.is_finite());
        }
        fdn.reset();
        let stats = region.change();
        assert_eq!(
            stats.allocations + stats.reallocations,
            0,
            "Fdn(velvet={use_velvet}) allocated during matrix switch / process_stereo / reset: {stats:?}"
        );
    }
}

#[test]
fn gap_003_04_fdn_infinite_room_params_and_line_count_cap() {
    let _lock = ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _measure = MeasureGuard::enter();

    // 1. +Inf rt60 must NOT latch feedback gains to 0.999 (must decay / silence immediately)
    let mut fdn = Fdn::new(8, 48_000.0);
    fdn.set_room_params(f32::INFINITY, 0.0, 1.0, 48_000.0);
    let _ = fdn.process_stereo(1.0, 1.0);
    let mut late_energy = 0.0_f64;
    for step in 0..12_000 {
        let (l, r) = fdn.process_stereo(0.0, 0.0);
        assert!(l.is_finite() && r.is_finite());
        // After one full delay cycle (~4000 samples), feedback gain 0 means zero tail
        if step > 5_000 {
            late_energy += f64::from(l) * f64::from(l) + f64::from(r) * f64::from(r);
        }
    }
    assert!(
        late_energy < 1e-9,
        "Fdn::set_room_params(rt60=+Inf) sustained energy instead of zeroing feedback: {late_energy}"
    );

    // 2. +Inf size must NOT allocate 100x delay buffers
    let mut fdn_sz = Fdn::new(8, 48_000.0);
    let region_sz = Region::new(&MEASURED_ALLOC);
    fdn_sz.set_room_params(1.0, 0.3, f32::INFINITY, 48_000.0);
    let stats_sz = region_sz.change();
    assert!(
        stats_sz.bytes_allocated < 2 * 1024 * 1024,
        "Fdn::set_room_params(size=+Inf) over-allocated: {} bytes",
        stats_sz.bytes_allocated
    );

    // 3. Extreme num_lines (including usize::MAX) must be capped to <= 256 without N^2 OOM
    let region_cap = Region::new(&MEASURED_ALLOC);
    let fdn_big = Fdn::new(100_000, 48_000.0);
    let fdn_max = Fdn::new(usize::MAX, 48_000.0);
    let stats_cap = region_cap.change();
    assert!(fdn_big.is_feedback_matrix_unitary(1e-4));
    assert!(fdn_max.is_feedback_matrix_unitary(1e-4));
    assert!(
        stats_cap.bytes_allocated < 16 * 1024 * 1024,
        "Fdn::new(100_000 / usize::MAX) allocated too much memory: {} bytes",
        stats_cap.bytes_allocated
    );
}

// ============================================================================
// Spec 004 — T001: GAP-004-01 & GAP-004-05 STFT/Welch/RTPGHI/Tonal zero-alloc
// ============================================================================

#[test]
fn gap_004_05_tonal_transient_mask_power_inf_clamped_finite() {
    let n = 64;
    let mut sep_inf = TonalTransientSeparator::new(n, 5, 5);
    sep_inf.set_mask_power(f32::INFINITY);

    let mut sep_clamped = TonalTransientSeparator::new(n, 5, 5);
    sep_clamped.set_mask_power(64.0);

    let mut mt_inf = vec![0.0_f32; n];
    let mut mr_inf = vec![0.0_f32; n];
    let mut mt_c = vec![0.0_f32; n];
    let mut mr_c = vec![0.0_f32; n];

    // Slightly tonal bin (1.0 vs 0.99 neighbors) differentiates finite power 64.0
    // from +Inf (which collapses 0.99^inf -> 0.0 hard mask).
    let mut mags = vec![0.99_f32; n];
    mags[32] = 1.0;

    for _ in 0..6 {
        sep_inf.process(&mags, &mut mt_inf, &mut mr_inf);
        sep_clamped.process(&mags, &mut mt_c, &mut mr_c);
    }

    assert!(mt_inf[32].is_finite() && mr_inf[32].is_finite());
    assert!(
        mr_inf[32] > 0.1,
        "set_mask_power(+Inf) must clamp to finite max power (<= 64.0), got mask_transient={}",
        mr_inf[32]
    );
    assert!(
        (mt_inf[32] - mt_c[32]).abs() < 1e-6,
        "set_mask_power(+Inf) should match 64.0 clamp: got {} vs {}",
        mt_inf[32],
        mt_c[32]
    );
}

#[test]
fn gap_004_01_05_streaming_processors_zero_alloc() {
    use math_audio_dsp::analysis::SpectrumAnalyzer;
    use math_audio_dsp::capture_resample::CommonClockResampler;
    use math_audio_dsp::capture_tdoa::ClockSkew;
    use math_audio_dsp::rtpghi::RtpghiProcessor;
    use math_audio_dsp::stft::DualWindowStft;

    let _lock = ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _measure = MeasureGuard::enter();

    // 1. SpectrumAnalyzer::welch_into
    let signal: Vec<f32> = (0..8192).map(|i| (i as f32 * 0.05).sin()).collect();
    let mut analyzer = SpectrumAnalyzer::new(1024);
    let mut freqs = vec![0.0_f32; 512];
    let mut mags = vec![0.0_f32; 512];
    let mut phases = vec![0.0_f32; 512];
    let region = Region::new(&MEASURED_ALLOC);
    analyzer
        .welch_into(&signal, 48_000, 0.5, &mut freqs, &mut mags, &mut phases)
        .unwrap();
    let stats = region.change();
    assert_eq!(
        stats.allocations + stats.reallocations,
        0,
        "SpectrumAnalyzer::welch_into allocated: {stats:?}"
    );

    // 2. DualWindowStft::process_block & finish_into
    let mut stft = DualWindowStft::new(256, 128, 64);
    let mut stft_out = vec![0.0_f32; 512];
    let mut stft_tail = vec![0.0_f32; stft.latency_samples()];
    let region = Region::new(&MEASURED_ALLOC);
    stft.process_block(&signal[..512], &mut stft_out, |bins| {
        bins[0].im = 1e-5;
        let last = bins.len() - 1;
        bins[last].im = -1e-5;
    });
    stft.finish_into(&mut stft_tail, |_bins| {});
    let stats = region.change();
    assert_eq!(
        stats.allocations + stats.reallocations,
        0,
        "DualWindowStft allocated: {stats:?}"
    );

    // 3. RtpghiProcessor::process_frame_into
    let mut rtpghi = RtpghiProcessor::new(512, 128);
    let mag_frame = vec![0.5_f32; 257];
    let mut phase_out = vec![0.0_f32; 257];
    let region = Region::new(&MEASURED_ALLOC);
    for _ in 0..4 {
        rtpghi.process_frame_into(&mag_frame, &mut phase_out);
    }
    let stats = region.change();
    assert_eq!(
        stats.allocations + stats.reallocations,
        0,
        "RtpghiProcessor::process_frame_into allocated: {stats:?}"
    );

    // 4. TonalTransientSeparator::process
    let mut sep = TonalTransientSeparator::new(257, 7, 7);
    let mut mt = vec![0.0_f32; 257];
    let mut mr = vec![0.0_f32; 257];
    let region = Region::new(&MEASURED_ALLOC);
    for _ in 0..8 {
        sep.process(&mag_frame, &mut mt, &mut mr);
    }
    let stats = region.change();
    assert_eq!(
        stats.allocations + stats.reallocations,
        0,
        "TonalTransientSeparator::process allocated: {stats:?}"
    );

    // 5. CommonClockResampler::process_into
    let skew = ClockSkew {
        offset_samples: 0.25,
        skew_ppm: 12.0,
        valid: true,
        low_confidence: false,
        inconsistent_spacing: false,
    };
    let resampler = CommonClockResampler::new(&skew).unwrap();
    let mut resampled = vec![0.0_f32; 512];
    let region = Region::new(&MEASURED_ALLOC);
    resampler
        .process_into(&signal[..1024], skew.offset_samples, &mut resampled)
        .unwrap();
    let stats = region.change();
    assert_eq!(
        stats.allocations + stats.reallocations,
        0,
        "CommonClockResampler::process_into allocated: {stats:?}"
    );

    // 6. TruePeakDetector::process
    let mut tp = math_audio_dsp::true_peak::TruePeakDetector::new();
    let region = Region::new(&MEASURED_ALLOC);
    for &s in &signal[..1024] {
        let _ = tp.process(s);
    }
    let stats = region.change();
    assert_eq!(
        stats.allocations + stats.reallocations,
        0,
        "TruePeakDetector::process allocated: {stats:?}"
    );

    // 7. GammatoneBankState::compute_analytic + process_band_from_analytic after prepare()
    let mut gt = math_audio_dsp::psychoacoustics::GammatoneBankState::new();
    gt.prepare(16_384);
    let ear_short: Vec<f64> = signal[..1024].iter().map(|&s| f64::from(s)).collect();
    let mut out_re = vec![0.0_f64; 1024];
    let mut out_env = vec![0.0_f64; 1024];
    let region = Region::new(&MEASURED_ALLOC);
    let _ = gt.compute_analytic(&ear_short);
    gt.process_band_from_analytic(10, ear_short.len(), &mut out_re, &mut out_env);
    let stats = region.change();
    assert_eq!(
        stats.allocations + stats.reallocations,
        0,
        "GammatoneBankState::compute_analytic/process_band allocated after prepare: {stats:?}"
    );
}
