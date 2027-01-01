//! Phase 4 Shard 7 (`dsp_dynamics`) comprehensive boundary & proptest suite.
//!
//! Covers every public entry point in:
//! - `dynamics_core` (`DynamicsCore`, `DynamicsMode`, `GateState`, `SidechainFilterMode`)
//! - `envelope` (`DualRelease`)
//! - `detector` (`LevelDetector`, `DetectionMode`)
//! - `auto_makeup` (`MeasuredMakeup`)
//! - `channel_linking` (`compute_linked_levels`, `link_stereo`)
//! - `lookahead` (`LookaheadBuffer`)
//! - `dc_blocker` (`DcBlocker`)

use math_audio_dsp::adaa::{adaa1_tanh, adaa2_tanh};
use math_audio_dsp::auto_makeup::MeasuredMakeup;
use math_audio_dsp::channel_linking::{compute_linked_levels, link_stereo};
use math_audio_dsp::dc_blocker::DcBlocker;
use math_audio_dsp::detector::{DetectionMode, LevelDetector};
use math_audio_dsp::dynamics_core::{DynamicsCore, DynamicsMode, GateState, SidechainFilterMode};
use math_audio_dsp::envelope::DualRelease;
use math_audio_dsp::envelope_follower::EnvelopeFollower;
use math_audio_dsp::lookahead::LookaheadBuffer;
use math_audio_dsp::smoothing::Smoother;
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

const SAMPLE_RATES: [f64; 5] = [8_000.0, 44_100.0, 48_000.0, 96_000.0, 192_000.0];

// ============================================================================
// Gate 2 — Boundary Regimes (channels, N, sr, scales, NaN/Inf, lifecycle)
// ============================================================================

#[test]
fn gate2_dynamics_core_channels_and_rates_lifecycle() {
    for &channels in &[0usize, 1, 2, 8] {
        for &sr in &[
            0.0,
            -48_000.0,
            f64::NAN,
            f64::INFINITY,
            8_000.0,
            48_000.0,
            192_000.0,
        ] {
            for mode in [DynamicsMode::Compress, DynamicsMode::Expand] {
                let mut core = DynamicsCore::new(mode, channels, sr);
                assert_eq!(core.mode(), mode);
                assert_eq!(core.channels(), channels);
                assert_eq!(core.lookahead_frame_buf().len(), channels);
                assert!(core.lookahead_delay_samples() >= 1);

                core.set_sidechain_hpf(120.0, 1);
                core.set_sidechain_tilt(3.0);
                core.set_sidechain_filter(SidechainFilterMode::Off);
                core.set_detection_mode(1);
                core.set_lookahead_ms(5.0);
                core.set_lookahead_ms(0.0);
                core.set_lookahead_ms(f32::NAN);
                core.set_program_dependent_release(true);
                core.set_attack_release(0.0, 0.0);
                core.set_expand_params(3.0, 0.0, 40.0);
                assert_eq!(core.range_db(), 40.0);

                // Even with 0 channels, lookahead_process_frame and apply_sidechain_filter must not panic
                let in_frame = vec![0.5_f32; channels];
                let mut out_frame = vec![0.0_f32; channels];
                core.lookahead_process_frame(&in_frame, &mut out_frame);
                assert_eq!(core.apply_sidechain_filter(0, 0.25), 0.25);

                for ch in 0..channels {
                    let f = core.apply_sidechain_filter(ch, 0.5);
                    let lvl = core.detect_level(ch, f);
                    let env = core.apply_envelope(ch, lvl * 10.0);
                    assert!(env.is_finite());
                    core.update_measured_makeup(env);
                    let _ = core.process_gate_state(ch, -30.0, -20.0, 4.0, 6.0);
                    assert!(core.envelope_db(ch).is_finite());
                }
                assert!(core.measured_makeup_db().is_finite());
                assert!(core.measured_makeup_linear().is_finite());

                // Repeated initialize() across rates must remain finite and valid
                core.initialize(44_100.0);
                core.initialize(96_000.0);
                core.reset();
                for ch in 0..channels {
                    assert_eq!(core.envelope_db(ch), 0.0);
                    assert_eq!(core.gate_state(ch), GateState::Open);
                }
                assert_eq!(core.measured_makeup_db(), 0.0);
                assert_eq!(core.measured_makeup_linear(), 1.0);
            }
        }
    }
}

#[test]
fn gate2_dynamics_core_scales_and_nan_inf_recovery() {
    for &scale in &[0.0_f32, 1e-30, 1e-7, 1.0, 1e6, -1e6] {
        let mut core = DynamicsCore::new(DynamicsMode::Compress, 2, 48_000.0);
        core.set_sidechain_hpf(100.0, 0);
        core.set_detection_mode(1);
        core.set_program_dependent_release(true);
        for _ in 0..64 {
            for ch in 0..2 {
                let s = core.apply_sidechain_filter(ch, scale);
                let l = core.detect_level(ch, s);
                let db = if l <= 1e-6 { -120.0 } else { 20.0 * l.log10() };
                let gr = core.calculate_gain_reduction(db, -20.0, 4.0, 6.0);
                let env = core.apply_envelope(ch, gr);
                core.update_measured_makeup(env);
                assert!(env.is_finite(), "non-finite env at scale={scale}: {env}");
            }
        }
    }

    // NaN / Inf injection recovery across all stateful hot-path methods
    let mut core = DynamicsCore::new(DynamicsMode::Expand, 1, 48_000.0);
    core.set_sidechain_tilt(6.0);
    core.set_detection_mode(1);
    core.set_program_dependent_release(true);
    core.set_expand_params(3.0, 0.0, 40.0);

    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let f = core.apply_sidechain_filter(0, bad);
        assert!(f.is_finite(), "sidechain filter emitted {f}");
        let l = core.detect_level(0, bad);
        assert!(l.is_finite(), "detect_level emitted {l}");
        let env = core.apply_envelope(0, bad);
        assert!(env.is_finite(), "apply_envelope emitted {env}");
        core.update_measured_makeup(bad);
        assert!(core.measured_makeup_db().is_finite());
        assert!(core.measured_makeup_linear().is_finite());
        let gate_atten = core.process_gate_state(0, bad, -20.0, 4.0, 6.0);
        assert!(
            gate_atten.is_finite(),
            "process_gate_state emitted {gate_atten}"
        );
    }
    // Subsequent finite processing recovers cleanly
    for _ in 0..512 {
        let f = core.apply_sidechain_filter(0, 0.5);
        let l = core.detect_level(0, f);
        let env = core.apply_envelope(0, l);
        assert!(env.is_finite());
    }

    // Default mode (SidechainFilterMode::Off + Peak detection) must also sanitize NaN/Inf to 0.0
    for mode in [DynamicsMode::Compress, DynamicsMode::Expand] {
        let mut default_core = DynamicsCore::new(mode, 2, 48_000.0);
        for ch in 0..2 {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let sc = default_core.apply_sidechain_filter(ch, bad);
                assert_eq!(sc, 0.0, "default Off filter leaked non-finite {bad}: {sc}");
                let lvl = default_core.detect_level(ch, bad);
                assert_eq!(
                    lvl, 0.0,
                    "default Peak detect leaked non-finite {bad}: {lvl}"
                );

                let db = if lvl <= 1e-6 {
                    -120.0
                } else {
                    20.0 * lvl.log10()
                };
                let gr = default_core.calculate_gain_reduction(db, -20.0, 4.0, 6.0);
                let env = default_core.apply_envelope(ch, gr);
                assert!(env.is_finite(), "default mode env non-finite: {env}");
            }
            // Finite signal immediately recovers
            assert_eq!(default_core.apply_sidechain_filter(ch, -0.5), -0.5);
            assert_eq!(default_core.detect_level(ch, -0.5), 0.5);
        }
    }
}

#[test]
fn gate2_detector_boundary_regimes_and_scales() {
    for &sr in &[0.0, -48_000.0, f64::NAN, f64::INFINITY, 8_000.0, 192_000.0] {
        for mode in [
            DetectionMode::Peak,
            DetectionMode::Rms { window_ms: 0.0 },
            DetectionMode::Rms { window_ms: -5.0 },
            DetectionMode::Rms { window_ms: 10.0 },
            DetectionMode::Rms {
                window_ms: f32::NAN,
            },
            DetectionMode::Rms {
                window_ms: f32::INFINITY,
            },
        ] {
            let mut det = LevelDetector::new(mode, sr);
            match (det.mode(), mode) {
                (DetectionMode::Rms { window_ms: a }, DetectionMode::Rms { window_ms: b })
                    if b.is_nan() =>
                {
                    assert!(a.is_nan())
                }
                (a, b) => assert_eq!(a, b),
            }
            if sr.is_finite() {
                assert_eq!(det.sample_rate(), sr);
            }
            for &x in &[
                0.0_f32,
                1e-30,
                1e-7,
                1e-6,
                1.0,
                -1.0,
                1e6,
                f32::NAN,
                f32::INFINITY,
            ] {
                let db = det.process(x);
                assert!(
                    db.is_finite() && db >= -120.0,
                    "mode={mode:?} x={x}: db={db}"
                );
            }
            det.reset();
            assert_eq!(det.process(0.0), -120.0);
        }
    }
}

#[test]
fn gate2_dc_blocker_boundary_regimes() {
    // 0 channels, 0 frames, invalid rates/cutoffs
    let mut blk0 = DcBlocker::new(0, 0.0, f32::NAN);
    blk0.process_block_interleaved(&mut [], 0, 0);
    blk0.set_channels(2);
    blk0.set_sample_rate(48_000.0, 5.0);
    let mut blk_empty: [f32; 0] = [];
    blk0.process_block_interleaved(&mut blk_empty, 2, 0);

    // N = 1, 2, large; DC vs Nyquist; tiny/huge scales; NaN/Inf recovery
    for &sr in &SAMPLE_RATES {
        let mut blk = DcBlocker::new_default(1, sr);
        for &scale in &[0.0_f32, 1e-30, 1e-7, 1.0, 1e6] {
            blk.reset();
            let mut last = 0.0_f32;
            for _ in 0..16_384 {
                last = blk.process_sample(scale, 0);
            }
            assert!(last.is_finite());
            if scale > 0.0 {
                // At 192 kHz / 5 Hz, R ≈ 0.999836 so 16384 samples ≈ 2.7 tau -> <= 0.07 * scale
                assert!(
                    last.abs() <= scale * 0.1 + 1e-6,
                    "DC not attenuated at sr={sr}, scale={scale}: last={last}"
                );
            }
        }
        // NaN/Inf recovery
        let _ = blk.process_sample(f32::NAN, 0);
        assert!(blk.process_sample(0.5, 0).is_finite());
        let _ = blk.process_sample(f32::INFINITY, 0);
        assert!(blk.process_sample(-0.5, 0).is_finite());
    }
}

#[test]
fn gate2_lookahead_and_linking_edge_cases() {
    // LookaheadBuffer: 0 channels, 0 delay_ms, huge/NaN/Inf delay_ms, repeated resize
    let mut la0 = LookaheadBuffer::from_ms(0.0, 48_000.0, 0);
    assert_eq!(la0.delay(), 1);
    assert_eq!(la0.max_delay(), 1);
    la0.process_frame(&[], &mut []);
    la0.resize(10, 1);
    la0.set_delay_ms(f32::NAN, 48_000.0);
    assert_eq!(la0.delay(), 1);
    la0.set_delay_ms(f32::INFINITY, 48_000.0);
    assert_eq!(la0.delay(), 1);
    let la_inf = LookaheadBuffer::from_ms(f32::INFINITY, 48_000.0, 2);
    assert_eq!(la_inf.max_delay(), 1);

    // channel_linking: N=0, 1, 2, 8, NaN link
    let mut out0: [f32; 0] = [];
    compute_linked_levels(&[], 0.5, &mut out0);

    let mut out1 = [0.0_f32; 1];
    compute_linked_levels(&[-12.0], 0.75, &mut out1);
    assert!((out1[0] - (-12.0)).abs() < 1e-6);

    let mut out8 = [0.0_f32; 8];
    let in8 = [-10.0, -20.0, -30.0, -40.0, -5.0, -15.0, -25.0, -35.0];
    compute_linked_levels(&in8, f32::NAN, &mut out8);
    assert_eq!(out8, in8);
    assert_eq!(link_stereo(-6.0, -12.0, f32::NAN), (-6.0, -12.0));
}

// ============================================================================
// Gate 3 — Randomized Differential Tests & Proptest Invariants
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// DIFFERENTIAL + RESET: `DynamicsCore` envelope step response matches closed-form
    /// `target * (1 - alpha^n)` and `reset()` reproduces fresh-instance state across
    /// all sample rates, channels, and detection/filter modes.
    #[test]
    fn prop_dynamics_core_envelope_hpf_tilt_lookahead_and_reset(
        sr_idx in 0usize..5,
        channels in prop::sample::select(vec![1usize, 2, 8]),
        attack_ms in 0.0_f32..50.0_f32,
        release_ms in 0.0_f32..200.0_f32,
        lookahead_ms in 0.0_f32..20.0_f32,
        target_gr in 0.5_f32..24.0_f32,
        n_steps in 1usize..64,
    ) {
        let sr = SAMPLE_RATES[sr_idx];
        let mut core = DynamicsCore::new(DynamicsMode::Compress, channels, sr);
        core.set_attack_release(attack_ms, release_ms);
        core.set_lookahead_ms(lookahead_ms);
        core.set_program_dependent_release(false);

        let expected_alpha = if attack_ms <= 0.0 {
            0.0_f64
        } else {
            (-1.0_f64 / (f64::from(attack_ms) * 0.001 * sr)).exp()
        };
        let expected_env = f64::from(target_gr) * (1.0 - expected_alpha.powi(n_steps as i32));

        for _ in 0..n_steps {
            for ch in 0..channels {
                core.apply_envelope(ch, target_gr);
            }
        }
        for ch in 0..channels {
            let env = f64::from(core.envelope_db(ch));
            prop_assert!(
                (env - expected_env).abs() < 1e-4,
                "envelope mismatch at sr={sr}, attack={attack_ms}, n={n_steps}: {env} vs {expected_env}"
            );
        }

        // Lookahead delay matches actual frame latency
        let delay = core.lookahead_delay_samples();
        let expected_delay = if lookahead_ms > 0.0 {
            (f64::from(lookahead_ms) * 0.001 * sr).round().clamp(1.0, (20.0 * 0.001 * sr).round().max(1.0)) as usize
        } else {
            1
        };
        prop_assert_eq!(delay, expected_delay);

        core.reset();
        let mut out = vec![0.0_f32; channels];
        let impulse: Vec<f32> = (0..channels).map(|c| (c + 1) as f32).collect();
        let zeros = vec![0.0_f32; channels];
        for frame in 0..=delay {
            let inp = if frame == 0 { &impulse } else { &zeros };
            core.lookahead_process_frame(inp, &mut out);
            if frame < delay {
                prop_assert_eq!(&out, &zeros);
            } else {
                prop_assert_eq!(&out, &impulse);
            }
        }

        // Reset matches fresh core
        core.reset();
        let mut fresh = DynamicsCore::new(DynamicsMode::Compress, channels, sr);
        fresh.set_attack_release(attack_ms, release_ms);
        fresh.set_lookahead_ms(lookahead_ms);
        for ch in 0..channels {
            prop_assert_eq!(core.envelope_db(ch), fresh.envelope_db(ch));
            prop_assert_eq!(core.gate_state(ch), fresh.gate_state(ch));
        }
        prop_assert_eq!(core.measured_makeup_db(), fresh.measured_makeup_db());
    }

    /// SIDECHAIN + GATE + MAKEUP: verifies `set_sidechain_hpf`, `set_sidechain_tilt`,
    /// `set_sidechain_filter`, `process_gate_state`, `update_measured_makeup`, and `initialize`.
    #[test]
    fn prop_dynamics_core_sidechain_tilt_hpf_gate_and_makeup(
        sr_idx in 0usize..5,
        tilt_db in 2.0_f32..12.0_f32,
        hpf_order in 0usize..2,
        hysteresis_db in 1.0_f32..6.0_f32,
        hold_ms in 1.0_f32..10.0_f32,
        range_db in 10.0_f32..60.0_f32,
    ) {
        let sr = SAMPLE_RATES[sr_idx];

        // 1. Sidechain HPF suppresses low freq (40 Hz) relative to high freq (0.35 * sr)
        let mut hpf_core = DynamicsCore::new(DynamicsMode::Compress, 1, sr);
        hpf_core.set_sidechain_hpf(300.0, hpf_order);
        let hf = (sr * 0.35) as f32;
        let lf = 40.0_f32;
        let n_cyc = (sr * 0.1) as usize;
        let mut lf_e = 0.0_f64;
        for i in 0..n_cyc {
            let x = (2.0 * std::f32::consts::PI * lf * i as f32 / sr as f32).sin();
            let y = hpf_core.apply_sidechain_filter(0, x);
            if i > n_cyc / 2 {
                lf_e += f64::from(y) * f64::from(y);
            }
        }
        hpf_core.reset();
        let mut hf_e = 0.0_f64;
        for i in 0..n_cyc {
            let x = (2.0 * std::f32::consts::PI * hf * i as f32 / sr as f32).sin();
            let y = hpf_core.apply_sidechain_filter(0, x);
            if i > n_cyc / 2 {
                hf_e += f64::from(y) * f64::from(y);
            }
        }
        prop_assert!(hf_e > lf_e * 5.0, "HPF order={hpf_order} failed: hf={hf_e}, lf={lf_e}");

        // 2. Sidechain Tilt (+tilt_db) boosts HF relative to LF; Off is exact identity
        hpf_core.set_sidechain_tilt(tilt_db);
        let mut tilt_hf_e = 0.0_f64;
        for i in 0..n_cyc {
            let x = (2.0 * std::f32::consts::PI * hf * i as f32 / sr as f32).sin();
            let y = hpf_core.apply_sidechain_filter(0, x);
            if i > n_cyc / 2 {
                tilt_hf_e += f64::from(y) * f64::from(y);
            }
        }
        hpf_core.set_sidechain_tilt(-tilt_db);
        let mut neg_tilt_hf_e = 0.0_f64;
        for i in 0..n_cyc {
            let x = (2.0 * std::f32::consts::PI * hf * i as f32 / sr as f32).sin();
            let y = hpf_core.apply_sidechain_filter(0, x);
            if i > n_cyc / 2 {
                neg_tilt_hf_e += f64::from(y) * f64::from(y);
            }
        }
        prop_assert!(tilt_hf_e > neg_tilt_hf_e, "positive tilt should boost HF vs negative tilt");

        hpf_core.set_sidechain_filter(SidechainFilterMode::Off);
        prop_assert_eq!(hpf_core.apply_sidechain_filter(0, 0.42), 0.42);
        hpf_core.set_sidechain_filter(SidechainFilterMode::Hpf { freq_hz: 200.0, order_index: 0 });
        hpf_core.set_sidechain_filter(SidechainFilterMode::Tilt { tilt_db });
        hpf_core.initialize(48_000.0);

        // 3. Expand gate state machine & measured makeup
        let mut exp = DynamicsCore::new(DynamicsMode::Expand, 1, sr);
        exp.set_expand_params(hysteresis_db, hold_ms, range_db);
        prop_assert_eq!(exp.range_db(), range_db);
        let threshold = -20.0_f32;
        let hold_samples = (f64::from(hold_ms) * 0.001 * sr).round() as usize;

        // Above threshold stays Open
        prop_assert_eq!(exp.process_gate_state(0, -10.0, threshold, 4.0, 0.0), 0.0);
        prop_assert_eq!(exp.gate_state(0), GateState::Open);

        // Drop below threshold enters Hold
        prop_assert_eq!(exp.process_gate_state(0, threshold - hysteresis_db - 5.0, threshold, 4.0, 0.0), 0.0);
        prop_assert_eq!(exp.gate_state(0), GateState::Hold);

        // Inside hysteresis band does not exhaust hold
        let mid_hyst = threshold - 0.5 * hysteresis_db;
        for _ in 0..(hold_samples + 10) {
            prop_assert_eq!(exp.process_gate_state(0, mid_hyst, threshold, 4.0, 0.0), 0.0);
            prop_assert_eq!(exp.gate_state(0), GateState::Hold);
        }

        // Below close threshold drains hold_samples then enters Closing
        for _ in 0..hold_samples {
            prop_assert_eq!(exp.process_gate_state(0, -80.0, threshold, 4.0, 0.0), 0.0);
        }
        let atten = exp.process_gate_state(0, -80.0, threshold, 4.0, 0.0);
        prop_assert_eq!(exp.gate_state(0), GateState::Closing);
        prop_assert!(atten > 0.0 && atten <= range_db + 1e-5);

        exp.update_measured_makeup(6.0);
        prop_assert!(exp.measured_makeup_db() > 0.0);
        let lin = exp.measured_makeup_linear();
        let expected_lin = 10.0_f32.powf(exp.measured_makeup_db() / 20.0);
        prop_assert!((lin - expected_lin).abs() < 1e-5);
    }

    /// DUAL RELEASE: coeff stays bounded in `[min(fast, slow), max(fast, slow)]`,
    /// sustained GR moves coeff toward slow, `set_times` and `reset` maintain invariants.
    #[test]
    fn prop_dual_release_bounds_and_sustain(
        fast_ms in 1.0_f32..80.0_f32,
        slow_ms in 80.0_f32..600.0_f32,
        sr_idx in 0usize..5,
        gr_seq in prop::collection::vec(0.0_f32..30.0_f32, 10..64),
    ) {
        let sr = SAMPLE_RATES[sr_idx];
        let mut dr = DualRelease::new(fast_ms, slow_ms, sr);
        let fast_c = (-1.0_f64 / (f64::from(fast_ms) * 0.001 * sr)).exp() as f32;
        let slow_c = (-1.0_f64 / (f64::from(slow_ms) * 0.001 * sr)).exp() as f32;
        let lo = fast_c.min(slow_c) - 1e-6;
        let hi = fast_c.max(slow_c) + 1e-6;

        for &gr in &gr_seq {
            let c = dr.process(gr);
            prop_assert!((lo..=hi).contains(&c), "coeff {c} out of [{lo}, {hi}]");
            prop_assert_eq!(c, dr.coeff());
        }

        dr.reset();
        prop_assert!((dr.coeff() - fast_c).abs() < 1e-6);

        let new_fast = fast_ms * 0.5;
        let new_slow = slow_ms * 1.5;
        dr.set_times(new_fast, new_slow, sr);
        let new_fast_c = (-1.0_f64 / (f64::from(new_fast) * 0.001 * sr)).exp() as f32;
        prop_assert!((dr.coeff() - new_fast_c).abs() < 1e-6);
    }

    /// LEVEL DETECTOR: `process` is monotonically non-decreasing in |x| with -120 dB floor;
    /// RMS matches direct `f64` sliding window oracle; `set_mode` & `reset` match fresh.
    #[test]
    fn prop_level_detector_monotonicity_and_rms_oracle(
        a1 in 0.0_f32..10.0_f32,
        delta in 0.0_f32..10.0_f32,
        window_ms in 0.5_f32..15.0_f32,
        sr_idx in 0usize..3,
        signal in prop::collection::vec(-2.0_f32..2.0_f32, 1..128),
    ) {
        let sr = SAMPLE_RATES[sr_idx];
        let mut p1 = LevelDetector::new(DetectionMode::Peak, sr);
        let mut p2 = LevelDetector::new(DetectionMode::Peak, sr);
        let d1 = p1.process(a1);
        let d2 = p2.process(a1 + delta);
        prop_assert!(d1 >= -120.0 && d2 >= d1 - 1e-5, "Peak non-monotone: {d1} > {d2}");

        // Differential check of RMS against direct f64 window sum
        let mode = DetectionMode::Rms { window_ms };
        let mut det = LevelDetector::new(mode, sr);
        let win_len = (f64::from(window_ms) * 0.001 * sr).round().max(1.0) as usize;
        for (idx, &x) in signal.iter().enumerate() {
            let got = det.process_linear(x);
            let start = (idx + 1).saturating_sub(win_len);
            let energy: f64 = signal[start..=idx].iter().map(|&v| f64::from(v).powi(2)).sum();
            let expected = (energy / win_len as f64).sqrt() as f32;
            prop_assert!(
                (got - expected).abs() <= 1e-5 * expected.max(1.0),
                "RMS mismatch at {idx}: {got} vs {expected}"
            );
        }

        det.set_mode(DetectionMode::Peak);
        prop_assert_eq!(det.mode(), DetectionMode::Peak);
        prop_assert_eq!(det.process_linear(-0.75), 0.75);
        det.set_mode(mode);
        det.reset();
        prop_assert_eq!(det.process(0.0), -120.0);
    }

    /// MEASURED MAKEUP: matches exact EMA recurrence and `10^(db/20)` conversion.
    #[test]
    fn prop_measured_makeup_differential(
        smoothing_ms in 0.0_f32..500.0_f32,
        sr_idx in 0usize..5,
        gr_seq in prop::collection::vec(-5.0_f32..24.0_f32, 1..64),
    ) {
        let sr = SAMPLE_RATES[sr_idx];
        let mut makeup = MeasuredMakeup::new(smoothing_ms, sr);
        let alpha = if smoothing_ms <= 0.0 {
            0.0_f64
        } else {
            (-1.0_f64 / (f64::from(smoothing_ms) * 0.001 * sr)).exp()
        };
        let mut ref_db = 0.0_f64;

        for &gr in &gr_seq {
            makeup.update(gr);
            let clamped = f64::from(gr.max(0.0));
            ref_db = clamped + alpha * (ref_db - clamped);
            prop_assert!((f64::from(makeup.makeup_db()) - ref_db).abs() < 1e-4);
            let ref_lin = 10.0_f64.powf(ref_db / 20.0);
            prop_assert!(
                (f64::from(makeup.makeup_linear()) - ref_lin).abs() <= 1e-4 * ref_lin.max(1.0)
            );
        }

        makeup.set_smoothing(0.0, sr);
        makeup.update(12.0);
        prop_assert!((makeup.makeup_db() - 12.0).abs() < 1e-5);
        makeup.reset();
        prop_assert_eq!(makeup.makeup_db(), 0.0);
        prop_assert_eq!(makeup.makeup_linear(), 1.0);
    }

    /// CHANNEL LINKING: `compute_linked_levels` matches `link_stereo`, respects convex bounds,
    /// and is monotonically non-decreasing in `link`.
    #[test]
    fn prop_channel_linking_invariants(
        levels in prop::collection::vec(-120.0_f32..12.0_f32, 1..=8),
        link1 in 0.0_f32..=1.0_f32,
        dlink in 0.0_f32..=1.0_f32,
    ) {
        let link2 = (link1 + dlink).min(1.0);
        let mut out0 = vec![0.0_f32; levels.len()];
        let mut out1 = vec![0.0_f32; levels.len()];
        let mut out2 = vec![0.0_f32; levels.len()];
        let mut out_full = vec![0.0_f32; levels.len()];

        compute_linked_levels(&levels, 0.0, &mut out0);
        compute_linked_levels(&levels, link1, &mut out1);
        compute_linked_levels(&levels, link2, &mut out2);
        compute_linked_levels(&levels, 1.0, &mut out_full);

        prop_assert_eq!(&out0, &levels);
        let max_v = levels.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let min_v = levels.iter().copied().fold(f32::INFINITY, f32::min);
        for &v in &out_full {
            prop_assert_eq!(v, max_v);
        }
        for i in 0..levels.len() {
            prop_assert!(out1[i] >= min_v - 1e-5 && out1[i] <= max_v + 1e-5);
            prop_assert!(out2[i] >= out1[i] - 1e-5, "not monotone in link at ch {i}");
        }

        if levels.len() == 2 {
            let (l, r) = link_stereo(levels[0], levels[1], link1);
            prop_assert!((l - out1[0]).abs() < 1e-5);
            prop_assert!((r - out1[1]).abs() < 1e-5);
        }
    }

    /// LOOKAHEAD BUFFER: exact frame-delay correspondence across `channels` and `delay`.
    #[test]
    fn prop_lookahead_exact_delay(
        channels in prop::sample::select(vec![1usize, 2, 8]),
        max_delay in 1usize..64,
        delay in 1usize..64,
        n_frames in 1usize..128,
    ) {
        let mut buf = LookaheadBuffer::new(max_delay, channels);
        buf.set_delay(delay);
        let actual_delay = buf.delay();
        prop_assert_eq!(actual_delay, delay.min(max_delay));

        let total = n_frames + actual_delay;
        let mut in_history = Vec::with_capacity(total);
        let mut out_frame = vec![0.0_f32; channels];
        for f in 0..total {
            let inp: Vec<f32> = (0..channels).map(|c| (f * channels + c + 1) as f32).collect();
            buf.process_frame(&inp, &mut out_frame);
            in_history.push(inp);
            if f < actual_delay {
                prop_assert!(out_frame.iter().all(|&v| v == 0.0));
            } else {
                prop_assert_eq!(&out_frame, &in_history[f - actual_delay]);
            }
        }

        if channels == 1 {
            buf.reset();
            for f in 0..actual_delay {
                prop_assert_eq!(buf.push((f + 1) as f32), 0.0);
            }
            prop_assert_eq!(buf.push(999.0), 1.0);
        }
    }

    /// DC BLOCKER: linearity `f(ax + by) = a f(x) + b f(y)` and block-interleaved equivalence.
    #[test]
    fn prop_dc_blocker_linearity_and_interleaved_equivalence(
        channels in prop::sample::select(vec![1usize, 2, 8]),
        cutoff_hz in 1.0_f32..50.0_f32,
        sr_idx in 0usize..5,
        a in -3.0_f32..3.0_f32,
        b in -3.0_f32..3.0_f32,
        x_seq in prop::collection::vec(-1.0_f32..1.0_f32, 8..64),
        y_seq in prop::collection::vec(-1.0_f32..1.0_f32, 8..64),
    ) {
        let sr = SAMPLE_RATES[sr_idx];
        let n = x_seq.len().min(y_seq.len());

        // Linearity on channel 0
        let mut fx = DcBlocker::new(1, sr, cutoff_hz);
        let mut fy = DcBlocker::new(1, sr, cutoff_hz);
        let mut fxy = DcBlocker::new(1, sr, cutoff_hz);
        for i in 0..n {
            let ox = fx.process_sample(x_seq[i], 0);
            let oy = fy.process_sample(y_seq[i], 0);
            let oxy = fxy.process_sample(a * x_seq[i] + b * y_seq[i], 0);
            prop_assert!(
                (oxy - (a * ox + b * oy)).abs() < 1e-4,
                "linearity failed at {i}: {oxy} vs {}", a * ox + b * oy
            );
        }

        // Interleaved block vs per-sample equivalence
        let frames = n;
        let mut blk_sample = DcBlocker::new(channels, sr, cutoff_hz);
        let mut blk_block = DcBlocker::new(channels, sr, cutoff_hz);
        let mut interleaved = vec![0.0_f32; frames * channels];
        let mut expected = vec![0.0_f32; frames * channels];
        for f in 0..frames {
            for ch in 0..channels {
                let val = if ch % 2 == 0 { x_seq[f] } else { y_seq[f] };
                interleaved[f * channels + ch] = val;
                expected[f * channels + ch] = blk_sample.process_sample(val, ch);
            }
        }
        blk_block.process_block_interleaved(&mut interleaved, channels, frames);
        for (got, exp) in interleaved.iter().zip(expected.iter()) {
            prop_assert!((got - exp).abs() < 1e-6);
        }
    }
}

// ============================================================================
// Spec 003 — GAP-003-03 zero-allocation reset, parameter bounds, and SC-001
// ============================================================================

#[test]
fn gap_003_03_dynamics_core_reset_and_hot_path_zero_allocations() {
    let _lock = ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _measure = MeasureGuard::enter();

    // 1. DynamicsCore::reset() with active sidechain HPF (2nd and 4th order) and tilt
    for mode in [
        SidechainFilterMode::Hpf {
            freq_hz: 120.0,
            order_index: 0,
        },
        SidechainFilterMode::Hpf {
            freq_hz: 120.0,
            order_index: 1,
        },
        SidechainFilterMode::Tilt { tilt_db: 3.0 },
    ] {
        let mut core = DynamicsCore::new(DynamicsMode::Compress, 2, 48_000.0);
        core.set_sidechain_filter(mode);
        core.set_detection_mode(1);
        core.set_lookahead_ms(5.0);
        core.set_program_dependent_release(true);

        // Prime state
        let mut out = [0.0_f32; 2];
        for _ in 0..64 {
            for ch in 0..2 {
                let s = core.apply_sidechain_filter(ch, 0.5);
                let l = core.detect_level(ch, s);
                let gr = core.calculate_gain_reduction(20.0 * l.max(1e-6).log10(), -20.0, 4.0, 6.0);
                let env = core.apply_envelope(ch, gr);
                core.update_measured_makeup(env);
            }
            core.lookahead_process_frame(&[0.5, -0.5], &mut out);
        }

        // Reset + 10,000 frames of steady-state processing must allocate 0 bytes
        let region = Region::new(&MEASURED_ALLOC);
        core.reset();
        for _ in 0..10_000 {
            for ch in 0..2 {
                let s = core.apply_sidechain_filter(ch, 0.25);
                let l = core.detect_level(ch, s);
                let gr = core.calculate_gain_reduction(20.0 * l.max(1e-6).log10(), -20.0, 4.0, 6.0);
                let env = core.apply_envelope(ch, gr);
                core.update_measured_makeup(env);
            }
            core.lookahead_process_frame(&[0.25, -0.25], &mut out);
        }
        core.reset();
        let stats = region.change();
        assert_eq!(
            stats.allocations + stats.reallocations,
            0,
            "DynamicsCore({mode:?}) allocated during reset/process: {stats:?}"
        );
    }

    // 2. Remaining SC-001 real-time processors: 10,000 frames + reset -> 0 allocations
    let mut adaa1 = adaa1_tanh();
    let mut adaa2 = adaa2_tanh();
    let mut det = LevelDetector::new(DetectionMode::Rms { window_ms: 10.0 }, 48_000.0);
    let mut ef = EnvelopeFollower::new(10.0, 100.0, 48_000.0);
    let mut dr = DualRelease::new(50.0, 500.0, 48_000.0);
    let mut sm = Smoother::new(0.0, 10.0, 48_000.0);
    sm.set_target(1.0);
    let mut dc = DcBlocker::new_default(2, 48_000.0);
    let mut la = LookaheadBuffer::from_ms(5.0, 48_000.0, 2);
    let mut frame_out = [0.0_f32; 2];

    let region = Region::new(&MEASURED_ALLOC);
    for i in 0..10_000 {
        let x = ((i as f32) * 0.01).sin();
        let _ = adaa1.process(x);
        let _ = adaa2.process(x);
        let _ = det.process(x);
        let _ = ef.process(x.abs());
        let _ = dr.process(6.0);
        let _ = sm.advance();
        let _ = dc.process_sample(x, 0);
        la.process_frame(&[x, -x], &mut frame_out);
    }
    adaa1.reset();
    adaa2.reset();
    det.reset();
    ef.reset();
    dr.reset();
    sm.reset(0.0);
    dc.reset();
    la.reset();
    let stats = region.change();
    assert_eq!(
        stats.allocations + stats.reallocations,
        0,
        "SC-001 real-time primitives allocated during steady-state/reset: {stats:?}"
    );
}

#[test]
fn gap_003_03_sidechain_expand_and_capacity_bounds() {
    let _lock = ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _measure = MeasureGuard::enter();

    // Sidechain HPF with +Inf, NaN, and >= Nyquist must stay finite and stable
    let mut core = DynamicsCore::new(DynamicsMode::Expand, 2, 48_000.0);
    for bad_hz in [
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        24_000.0,
        100_000.0,
    ] {
        core.set_sidechain_hpf(bad_hz, 1);
        for _ in 0..64 {
            let y = core.apply_sidechain_filter(0, 0.5);
            assert!(
                y.is_finite(),
                "sidechain HPF with freq_hz={bad_hz} produced non-finite {y}"
            );
        }
    }

    // Expand params with NaN / +Inf / negative values must be sanitized to finite non-negative
    for (hyst, hold, range) in [
        (f32::NAN, f32::NAN, f32::NAN),
        (f32::INFINITY, f32::INFINITY, f32::INFINITY),
        (-5.0, -10.0, -20.0),
    ] {
        core.set_expand_params(hyst, hold, range);
        assert!(
            core.range_db().is_finite() && core.range_db() >= 0.0,
            "set_expand_params({hyst}, {hold}, {range}) left invalid range_db={}",
            core.range_db()
        );
        let atten = core.process_gate_state(0, -60.0, -20.0, 4.0, 0.0);
        assert!(
            atten.is_finite() && atten >= 0.0,
            "gate state with sanitized expand params produced {atten}"
        );
    }

    // Extreme finite window_ms / delay_ms must be capped (bounded memory, no OOM/overflow)
    let region = Region::new(&MEASURED_ALLOC);
    let mut det = LevelDetector::new(DetectionMode::Rms { window_ms: 1e15 }, 48_000.0);
    assert!(det.process(0.5).is_finite());
    let la = LookaheadBuffer::from_ms(1e15, 48_000.0, 2);
    assert!(la.max_delay() <= (1 << 22));
    let stats = region.change();
    assert!(
        stats.bytes_allocated <= 48 * 1024 * 1024,
        "extreme LevelDetector/LookaheadBuffer allocated too much memory: {} bytes",
        stats.bytes_allocated
    );
}
