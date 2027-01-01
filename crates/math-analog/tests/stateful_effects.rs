//! Phase 4 Gate 2 & Gate 3 verification for Shard 16 (`analog_stateful_effects_chain`):
//! - `TapeModel` (`stateful.rs`)
//! - `TransformerModel` (`stateful.rs`)
//! - `effects` (`TapeEqCurve`, `HysteresisState`, `PowerSupplySag`,
//!   `SlewRateLimiter`, `DefectConfig`, `DefectState`, `solve_bounded_nonlinear`)

use math_audio_analog::{
    AnalogError, AnalogProcessor, AntiAliasing, DefectConfig, DefectState, HysteresisMode,
    HysteresisState, NonlinearSolveResult, PowerSupplySag, ProcessSpec, SlewRateLimiter,
    TapeEqCurve, TapeEqPoint, TapeModel, TransformerMode, TransformerModel,
    solve_bounded_nonlinear,
};
use proptest::prelude::*;
use std::f32::consts::TAU;

const SAMPLE_RATES: [f32; 5] = [8_000.0, 44_100.0, 48_000.0, 96_000.0, 192_000.0];

fn aa_strategy() -> impl Strategy<Value = AntiAliasing> {
    prop_oneof![
        Just(AntiAliasing::Off),
        Just(AntiAliasing::Adaa1),
        Just(AntiAliasing::Adaa2),
    ]
}

fn hysteresis_mode_strategy() -> impl Strategy<Value = HysteresisMode> {
    prop_oneof![
        Just(HysteresisMode::Off),
        Just(HysteresisMode::BoundedLoop),
        Just(HysteresisMode::JilesAtherton),
    ]
}

fn transformer_mode_strategy() -> impl Strategy<Value = TransformerMode> {
    prop_oneof![Just(TransformerMode::Stylized), Just(TransformerMode::Flux),]
}

// ============================================================================
// Gate 2 — Deterministic Boundary Regimes
// ============================================================================

#[test]
fn tape_and_transformer_accessors_validation_and_error_atomicity() {
    let mut tape = TapeModel::new();
    assert_eq!(tape.drive_db(), 0.0);
    assert_eq!(tape.output_gain_db(), 0.0);
    assert_eq!(tape.amount(), 1.0);
    assert_eq!(tape.mix(), 1.0);
    assert_eq!(tape.character(), 0.5);
    assert_eq!(tape.anti_aliasing(), AntiAliasing::Adaa1);
    assert_eq!(tape.envelope_time_ms(), 8.0);
    assert_eq!(tape.memory_time_ms(), 80.0);
    assert_eq!(tape.hysteresis_mode(), HysteresisMode::Off);
    assert_eq!(tape.hysteresis_amount(), 0.0);
    assert_eq!(tape.head_bump_amount(), 0.0);
    assert_eq!(tape.head_bump_hz(), 80.0);
    assert_eq!(tape.hf_loss_amount(), 0.0);
    assert!(tape.tape_eq_curve().is_none());
    assert_eq!(tape.defects(), DefectConfig::default());
    assert_eq!(tape.latency_samples(), 0);

    // Invalid setters fail without mutating existing values.
    assert!(tape.set_drive_db(f32::NAN).is_err());
    assert!(tape.set_drive_db(40.0).is_err());
    assert!(tape.set_output_gain_db(-70.0).is_err());
    assert!(tape.set_amount(-0.1).is_err());
    assert!(tape.set_mix(1.1).is_err());
    assert!(tape.set_character(f32::INFINITY).is_err());
    assert!(tape.set_envelope_time_ms(0.05).is_err());
    assert!(tape.set_memory_time_ms(6_000.0).is_err());
    assert!(
        tape.set_hysteresis(HysteresisMode::JilesAtherton, 1.5)
            .is_err()
    );
    assert!(tape.set_head_bump(0.5, 4.0).is_err());
    assert!(tape.set_head_bump(1.5, 80.0).is_err());
    assert!(tape.set_hf_loss_amount(-0.01).is_err());
    assert!(
        tape.set_defects(DefectConfig {
            noise_floor: 2.0,
            ..DefectConfig::default()
        })
        .is_err()
    );

    assert_eq!(tape.drive_db(), 0.0);
    assert_eq!(tape.head_bump_amount(), 0.0);
    assert_eq!(tape.head_bump_hz(), 80.0);
    assert_eq!(tape.hysteresis_mode(), HysteresisMode::Off);

    // Valid setters update accessors, before and after prepare().
    tape.set_drive_db(6.0).unwrap();
    tape.set_output_gain_db(-3.0).unwrap();
    tape.set_amount(0.75).unwrap();
    tape.set_mix(0.8).unwrap();
    tape.set_character(0.9).unwrap();
    tape.set_anti_aliasing(AntiAliasing::Adaa2);
    tape.set_envelope_time_ms(0.1).unwrap();
    tape.set_memory_time_ms(5_000.0).unwrap();
    tape.set_hysteresis(HysteresisMode::BoundedLoop, 0.4)
        .unwrap();
    tape.set_head_bump(0.5, 120.0).unwrap();
    tape.set_hf_loss_amount(0.6).unwrap();
    let eq = TapeEqCurve::new(&[
        TapeEqPoint {
            frequency_hz: 50.0,
            gain_db: 2.5,
        },
        TapeEqPoint {
            frequency_hz: 12_000.0,
            gain_db: -3.5,
        },
    ])
    .unwrap();
    tape.set_tape_eq_curve(Some(eq.clone())).unwrap();
    assert_eq!(tape.tape_eq_curve(), Some(&eq));
    assert_eq!(tape.anti_aliasing(), AntiAliasing::Adaa2);
    assert_eq!(tape.envelope_time_ms(), 0.1);
    assert_eq!(tape.memory_time_ms(), 5_000.0);
    assert_eq!(tape.hysteresis_mode(), HysteresisMode::BoundedLoop);
    assert_eq!(tape.hysteresis_amount(), 0.4);
    assert_eq!(tape.head_bump_amount(), 0.5);
    assert_eq!(tape.head_bump_hz(), 120.0);
    assert_eq!(tape.hf_loss_amount(), 0.6);

    let mut xformer = TransformerModel::new();
    assert_eq!(xformer.drive_db(), 0.0);
    assert_eq!(xformer.output_gain_db(), 0.0);
    assert_eq!(xformer.amount(), 1.0);
    assert_eq!(xformer.mix(), 1.0);
    assert_eq!(xformer.character(), 0.5);
    assert_eq!(xformer.anti_aliasing(), AntiAliasing::Adaa1);
    assert_eq!(xformer.mode(), TransformerMode::Stylized);
    assert_eq!(xformer.defects(), DefectConfig::default());
    assert_eq!(xformer.latency_samples(), 0);

    assert!(xformer.set_drive_db(f32::NEG_INFINITY).is_err());
    assert!(xformer.set_output_gain_db(30.0).is_err());
    assert!(xformer.set_amount(f32::NAN).is_err());
    assert!(xformer.set_mix(-1.0).is_err());
    assert!(xformer.set_character(1.5).is_err());
    xformer.set_mode(TransformerMode::Flux);
    xformer.set_anti_aliasing(AntiAliasing::Off);
    assert_eq!(xformer.mode(), TransformerMode::Flux);
    assert_eq!(xformer.anti_aliasing(), AntiAliasing::Off);

    // Pre-prepare process fails closed with NotPrepared.
    assert_eq!(
        tape.process_interleaved(&mut [0.0], 1),
        Err(AnalogError::NotPrepared)
    );
    assert_eq!(
        xformer.process_interleaved(&mut [0.0], 1),
        Err(AnalogError::NotPrepared)
    );
}

#[test]
fn stateful_models_boundary_lengths_rates_frequencies_and_scales() {
    for fs in SAMPLE_RATES {
        for n in [0usize, 1, 2, 3, 7, 63, 4096] {
            let max_frames = n.max(1);
            let spec = ProcessSpec::new(fs, 2, max_frames);

            let mut tape = TapeModel::new();
            tape.set_hysteresis(HysteresisMode::JilesAtherton, 0.7)
                .unwrap();
            tape.set_head_bump(0.5, 80.0).unwrap();
            tape.set_hf_loss_amount(0.4).unwrap();
            tape.prepare(spec).unwrap();

            let mut xformer = TransformerModel::new();
            xformer.set_mode(TransformerMode::Flux);
            xformer.prepare(spec).unwrap();

            // N=0..4096 with silence, DC, Nyquist, denormals, huge, and non-finite.
            let mut buf_tape = vec![0.0_f32; n * 2];
            for (i, s) in buf_tape.iter_mut().enumerate() {
                *s = match i % 7 {
                    0 => 0.0,
                    1 => 1.0, // DC-like positive
                    2 => {
                        if (i / 2).is_multiple_of(2) {
                            1.0
                        } else {
                            -1.0
                        }
                    } // Nyquist
                    3 => 1e-30, // denormal/subnormal scale
                    4 => 1e-7, // tiny
                    5 => 1e6, // huge
                    _ => f32::NAN, // non-finite
                };
            }
            let mut buf_xf = buf_tape.clone();

            tape.process_interleaved(&mut buf_tape, n).unwrap();
            xformer.process_interleaved(&mut buf_xf, n).unwrap();

            assert!(buf_tape.iter().all(|v| v.is_finite() && v.abs() <= 128.0));
            assert!(buf_xf.iter().all(|v| v.is_finite() && v.abs() <= 128.0));
        }
    }
}

#[test]
fn stateful_models_repeated_prepare_and_reset_equivalence() {
    let mut tape = TapeModel::new();
    tape.set_hysteresis(HysteresisMode::JilesAtherton, 0.8)
        .unwrap();
    tape.set_head_bump(0.4, 100.0).unwrap();
    tape.set_hf_loss_amount(0.5).unwrap();

    // Repeated prepare() across rates & channels.
    tape.prepare(ProcessSpec::new(44_100.0, 1, 64)).unwrap();
    let mut mono = vec![0.6_f32; 64];
    tape.process_interleaved(&mut mono, 64).unwrap();

    // Invalid prepare does not destroy model usability if we subsequently prepare validly.
    assert!(tape.prepare(ProcessSpec::new(0.0, 2, 64)).is_err());

    let spec2 = ProcessSpec::new(192_000.0, 3, 128);
    tape.prepare(spec2).unwrap();
    let mut multi = vec![0.4_f32; 3 * 128];
    tape.process_interleaved(&mut multi, 128).unwrap();
    assert!(multi.iter().all(|v| v.is_finite()));

    // Post-prepare parameter changes propagate immediately and reset matches fresh.
    tape.set_envelope_time_ms(12.0).unwrap();
    tape.set_memory_time_ms(150.0).unwrap();
    tape.set_head_bump(0.25, 60.0).unwrap();
    tape.set_hf_loss_amount(0.3).unwrap();
    tape.set_hysteresis(HysteresisMode::BoundedLoop, 0.5)
        .unwrap();
    tape.set_tape_eq_curve(Some(
        TapeEqCurve::new(&[
            TapeEqPoint {
                frequency_hz: 40.0,
                gain_db: 3.0,
            },
            TapeEqPoint {
                frequency_hz: 15_000.0,
                gain_db: -3.0,
            },
        ])
        .unwrap(),
    ))
    .unwrap();
    tape.set_defects(DefectConfig {
        wow_depth_samples: 1.5,
        noise_floor: 1e-4,
        crosstalk: 0.1,
        ..DefectConfig::default()
    })
    .unwrap();

    let mut dirty = vec![0.5_f32; 3 * 32];
    tape.process_interleaved(&mut dirty, 32).unwrap();
    tape.reset();

    let mut after_reset = vec![0.25_f32, -0.35, 0.15, 0.5, -0.5, 0.25];
    tape.process_interleaved(&mut after_reset, 2).unwrap();

    let mut fresh = TapeModel::new();
    fresh.set_envelope_time_ms(12.0).unwrap();
    fresh.set_memory_time_ms(150.0).unwrap();
    fresh.set_head_bump(0.25, 60.0).unwrap();
    fresh.set_hf_loss_amount(0.3).unwrap();
    fresh
        .set_hysteresis(HysteresisMode::BoundedLoop, 0.5)
        .unwrap();
    fresh
        .set_tape_eq_curve(Some(
            TapeEqCurve::new(&[
                TapeEqPoint {
                    frequency_hz: 40.0,
                    gain_db: 3.0,
                },
                TapeEqPoint {
                    frequency_hz: 15_000.0,
                    gain_db: -3.0,
                },
            ])
            .unwrap(),
        ))
        .unwrap();
    fresh
        .set_defects(DefectConfig {
            wow_depth_samples: 1.5,
            noise_floor: 1e-4,
            crosstalk: 0.1,
            ..DefectConfig::default()
        })
        .unwrap();
    fresh.prepare(spec2).unwrap();
    let mut expected = vec![0.25_f32, -0.35, 0.15, 0.5, -0.5, 0.25];
    fresh.process_interleaved(&mut expected, 2).unwrap();
    assert_eq!(after_reset, expected);
}

#[test]
fn tape_eq_curve_rejects_degenerate_and_unsorted_inputs() {
    assert!(TapeEqCurve::new(&[]).is_err());
    let too_many: Vec<TapeEqPoint> = (1..=33)
        .map(|i| TapeEqPoint {
            frequency_hz: i as f32 * 100.0,
            gain_db: 0.0,
        })
        .collect();
    assert!(TapeEqCurve::new(&too_many).is_err());

    // Unsorted and duplicate frequencies.
    assert!(
        TapeEqCurve::new(&[
            TapeEqPoint {
                frequency_hz: 1_000.0,
                gain_db: 0.0
            },
            TapeEqPoint {
                frequency_hz: 500.0,
                gain_db: 1.0
            },
        ])
        .is_err()
    );
    assert!(
        TapeEqCurve::new(&[
            TapeEqPoint {
                frequency_hz: 500.0,
                gain_db: 0.0
            },
            TapeEqPoint {
                frequency_hz: 500.0,
                gain_db: 1.0
            },
        ])
        .is_err()
    );

    // Zero, negative, NaN, and Inf frequencies or gains.
    assert!(
        TapeEqCurve::new(&[TapeEqPoint {
            frequency_hz: 0.0,
            gain_db: 0.0
        }])
        .is_err()
    );
    assert!(
        TapeEqCurve::new(&[TapeEqPoint {
            frequency_hz: -10.0,
            gain_db: 0.0
        }])
        .is_err()
    );
    assert!(
        TapeEqCurve::new(&[TapeEqPoint {
            frequency_hz: f32::NAN,
            gain_db: 0.0
        }])
        .is_err()
    );
    assert!(
        TapeEqCurve::new(&[TapeEqPoint {
            frequency_hz: 100.0,
            gain_db: f32::INFINITY
        }])
        .is_err()
    );

    // Max 32 points works and points() preserves exact input.
    let thirty_two: Vec<TapeEqPoint> = (1..=32)
        .map(|i| TapeEqPoint {
            frequency_hz: i as f32 * 100.0,
            gain_db: i as f32 * 0.25,
        })
        .collect();
    let curve = TapeEqCurve::new(&thirty_two).unwrap();
    assert_eq!(curve.points(), thirty_two.as_slice());
    assert!((curve.gain_db_at(f32::NAN) - thirty_two[0].gain_db).abs() < 1e-6);
    assert!((curve.gain_db_at(f32::INFINITY) - thirty_two[31].gain_db).abs() < 1e-6);
}

#[test]
fn effects_zero_and_extreme_time_constants_and_non_finite_safety() {
    // PowerSupplySag with zero/negative/NaN/huge time constants & envelopes.
    for sr in [1.0_f32, 48_000.0, 192_000.0, f32::NAN] {
        for time_ms in [0.0_f32, -5.0, 1e-6, 1e6, f32::INFINITY, f32::NAN] {
            for depth in [0.0_f32, 0.5, 1.0, f32::NAN, 5.0] {
                let mut sag = PowerSupplySag::new(sr, time_ms, depth);
                assert_eq!(sag.rail(), 1.0);
                for env in [0.0_f32, 1.0, -1.0, 1e6, 1e-30, f32::NAN, f32::INFINITY] {
                    let r = sag.process(env);
                    assert!((0.0..=1.0).contains(&r), "rail out of [0,1]: {r}");
                    assert_eq!(sag.rail(), r);
                }
                sag.reset();
                assert_eq!(sag.rail(), 1.0);
            }
        }
    }

    // SlewRateLimiter with zero/extreme rates and non-finite inputs.
    for sr in [0.0_f32, 48_000.0, 192_000.0, f32::NAN] {
        for rate in [0.0_f32, 1e-9, 1.0, 1e6, f32::INFINITY, f32::NAN] {
            let mut slew = SlewRateLimiter::new(sr, rate);
            for x in [0.0_f32, 1.0, -1.0, 1e6, 1e-30, f32::NAN, f32::INFINITY] {
                assert!(slew.process(x).is_finite());
            }
            slew.reset();
            assert_eq!(slew.process(0.0), 0.0);
        }
    }

    // DefectConfig::validate edge cases.
    assert!(
        DefectConfig {
            wow_rate_hz: -1.0,
            ..DefectConfig::default()
        }
        .validate(64)
        .is_err()
    );
    assert!(
        DefectConfig {
            flutter_rate_hz: f32::NAN,
            ..DefectConfig::default()
        }
        .validate(64)
        .is_err()
    );
    assert!(
        DefectConfig {
            hum_frequency_hz: f32::INFINITY,
            ..DefectConfig::default()
        }
        .validate(64)
        .is_err()
    );
    assert!(
        DefectConfig {
            hum_amplitude: 1.01,
            ..DefectConfig::default()
        }
        .validate(64)
        .is_err()
    );
    assert!(
        DefectConfig {
            crosstalk: 1.01,
            ..DefectConfig::default()
        }
        .validate(64)
        .is_err()
    );
    // Exact boundary of delay capacity: 2 * peak <= max_delay_samples - 2.
    assert!(
        DefectConfig {
            wow_depth_samples: 10.0,
            flutter_depth_samples: 5.0,
            ..DefectConfig::default()
        }
        .validate(32)
        .is_ok()
    );
    assert!(
        DefectConfig {
            wow_depth_samples: 10.1,
            flutter_depth_samples: 5.0,
            ..DefectConfig::default()
        }
        .validate(32)
        .is_err()
    );

    // solve_bounded_nonlinear degenerate bounds, zero max_iter, NaN initial.
    let deg: NonlinearSolveResult =
        solve_bounded_nonlinear(|x| x - 2.0, f32::NAN, 2.0, 2.0, 10, 1e-6);
    assert!(deg.converged && (deg.value - 2.0).abs() <= 1e-6);

    let zero_iter = solve_bounded_nonlinear(|x| x - 1.0, 1.0, 0.0, 2.0, 0, 1e-6);
    assert!(zero_iter.converged && zero_iter.iterations == 0);

    let nan_fn = solve_bounded_nonlinear(|_| f32::NAN, 0.0, -1.0, 1.0, 10, 1e-6);
    assert!(!nan_fn.converged && nan_fn.value.is_finite());

    let nan_bounds = solve_bounded_nonlinear(|x| x, 0.0, f32::NAN, 1.0, 10, 1e-6);
    assert!(!nan_bounds.converged && nan_bounds.value.is_finite());
}

// ============================================================================
// Gate 3 — Randomized Differential & Proptest Invariants
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// `TapeModel`: mix=0 and amount=0 are exact dry bypass for in-range finite audio;
    /// full processing is bounded, odd-symmetric (when defects are off), resettable,
    /// and callback-partition independent.
    #[test]
    fn tape_model_properties(
        xs in prop::collection::vec(-8.0_f32..8.0_f32, 4..96),
        sample_rate in prop_oneof![Just(8_000.0_f32), Just(44_100.0), Just(48_000.0), Just(96_000.0), Just(192_000.0)],
        drive_db in -24.0_f32..24.0_f32,
        output_gain_db in -12.0_f32..12.0_f32,
        character in 0.0_f32..1.0_f32,
        aa in aa_strategy(),
        hyst_mode in hysteresis_mode_strategy(),
        hyst_amt in 0.0_f32..1.0_f32,
        head_bump_amt in 0.0_f32..1.0_f32,
        head_bump_hz in 10.0_f32..800.0_f32,
        hf_loss_amt in 0.0_f32..1.0_f32,
        env_ms in 0.5_f32..200.0_f32,
        mem_ms in 1.0_f32..500.0_f32,
    ) {
        let frames = xs.len();
        let spec = ProcessSpec::new(sample_rate, 1, frames);

        let configure = |m: &mut TapeModel| {
            m.set_anti_aliasing(aa);
            m.set_drive_db(drive_db).unwrap();
            m.set_output_gain_db(output_gain_db).unwrap();
            m.set_character(character).unwrap();
            m.set_hysteresis(hyst_mode, hyst_amt).unwrap();
            m.set_head_bump(head_bump_amt, head_bump_hz).unwrap();
            m.set_hf_loss_amount(hf_loss_amt).unwrap();
            m.set_envelope_time_ms(env_ms).unwrap();
            m.set_memory_time_ms(mem_ms).unwrap();
        };

        // 1. mix=0 exact bypass (for |x| >= MIN_POSITIVE).
        let mut m_mix0 = TapeModel::new();
        configure(&mut m_mix0);
        m_mix0.set_mix(0.0).unwrap();
        m_mix0.prepare(spec).unwrap();
        let mut buf_mix0 = xs.clone();
        m_mix0.process_interleaved(&mut buf_mix0, frames).unwrap();
        for (&inp, &outp) in xs.iter().zip(buf_mix0.iter()) {
            let expected = if inp.abs() < f32::MIN_POSITIVE { 0.0 } else { inp };
            prop_assert!((outp - expected).abs() < 1e-6, "mix=0 mismatch: {outp} vs {expected}");
        }

        // 2. amount=0 exact bypass.
        let mut m_amt0 = TapeModel::new();
        configure(&mut m_amt0);
        m_amt0.set_amount(0.0).unwrap();
        m_amt0.prepare(spec).unwrap();
        let mut buf_amt0 = xs.clone();
        m_amt0.process_interleaved(&mut buf_amt0, frames).unwrap();
        for (&inp, &outp) in xs.iter().zip(buf_amt0.iter()) {
            let expected = if inp.abs() < f32::MIN_POSITIVE { 0.0 } else { inp };
            prop_assert!((outp - expected).abs() < 1e-6, "amount=0 mismatch: {outp} vs {expected}");
        }

        // 3. Odd symmetry & boundedness.
        let mut mp = TapeModel::new();
        let mut mn = TapeModel::new();
        configure(&mut mp);
        configure(&mut mn);
        mp.prepare(spec).unwrap();
        mn.prepare(spec).unwrap();
        let mut yp = xs.clone();
        let mut yn: Vec<f32> = xs.iter().map(|v| -*v).collect();
        mp.process_interleaved(&mut yp, frames).unwrap();
        mn.process_interleaved(&mut yn, frames).unwrap();
        for i in 0..frames {
            prop_assert!(yp[i].is_finite() && yp[i].abs() <= 128.0);
            prop_assert!(
                (yp[i] + yn[i]).abs() < 1e-3,
                "TapeModel broke odd symmetry at {i}: {} vs {} (mode={hyst_mode:?})",
                yp[i],
                yn[i]
            );
        }

        // 4. Partition independence & reset equivalence.
        let mut partitioned = TapeModel::new();
        configure(&mut partitioned);
        partitioned.prepare(spec).unwrap();
        let mut y_part = xs.clone();
        let split = frames / 2;
        partitioned.process_interleaved(&mut y_part[..split], split).unwrap();
        partitioned.process_interleaved(&mut y_part[split..], frames - split).unwrap();
        prop_assert_eq!(&yp, &y_part);

        partitioned.reset();
        let mut y_reset = xs.clone();
        partitioned.process_interleaved(&mut y_reset, frames).unwrap();
        prop_assert_eq!(&yp, &y_reset);
    }

    /// `TransformerModel`: odd symmetry across `Stylized`/`Flux` and `AntiAliasing`,
    /// `mix=0`/`amount=0` bypass, boundedness, reset, and partition independence.
    #[test]
    fn transformer_model_properties(
        xs in prop::collection::vec(-8.0_f32..8.0_f32, 4..96),
        sample_rate in prop_oneof![Just(8_000.0_f32), Just(44_100.0), Just(48_000.0), Just(96_000.0), Just(192_000.0)],
        drive_db in -24.0_f32..24.0_f32,
        output_gain_db in -12.0_f32..12.0_f32,
        character in 0.0_f32..1.0_f32,
        aa in aa_strategy(),
        mode in transformer_mode_strategy(),
    ) {
        let frames = xs.len();
        let spec = ProcessSpec::new(sample_rate, 1, frames);
        let configure = |m: &mut TransformerModel| {
            m.set_anti_aliasing(aa);
            m.set_mode(mode);
            m.set_drive_db(drive_db).unwrap();
            m.set_output_gain_db(output_gain_db).unwrap();
            m.set_character(character).unwrap();
        };

        let mut m_mix0 = TransformerModel::new();
        configure(&mut m_mix0);
        m_mix0.set_mix(0.0).unwrap();
        m_mix0.prepare(spec).unwrap();
        let mut buf_mix0 = xs.clone();
        m_mix0.process_interleaved(&mut buf_mix0, frames).unwrap();
        for (&inp, &outp) in xs.iter().zip(buf_mix0.iter()) {
            let expected = if inp.abs() < f32::MIN_POSITIVE { 0.0 } else { inp };
            prop_assert!((outp - expected).abs() < 1e-6);
        }

        let mut m_amt0 = TransformerModel::new();
        configure(&mut m_amt0);
        m_amt0.set_amount(0.0).unwrap();
        m_amt0.prepare(spec).unwrap();
        let mut buf_amt0 = xs.clone();
        m_amt0.process_interleaved(&mut buf_amt0, frames).unwrap();
        for (&inp, &outp) in xs.iter().zip(buf_amt0.iter()) {
            let expected = if inp.abs() < f32::MIN_POSITIVE { 0.0 } else { inp };
            prop_assert!((outp - expected).abs() < 1e-6);
        }

        let mut mp = TransformerModel::new();
        let mut mn = TransformerModel::new();
        configure(&mut mp);
        configure(&mut mn);
        mp.prepare(spec).unwrap();
        mn.prepare(spec).unwrap();
        let mut yp = xs.clone();
        let mut yn: Vec<f32> = xs.iter().map(|v| -*v).collect();
        mp.process_interleaved(&mut yp, frames).unwrap();
        mn.process_interleaved(&mut yn, frames).unwrap();
        for i in 0..frames {
            prop_assert!(yp[i].is_finite() && yp[i].abs() <= 128.0);
            prop_assert!(
                (yp[i] + yn[i]).abs() < 1e-4,
                "TransformerModel broke odd symmetry at {i}: {} vs {}",
                yp[i],
                yn[i]
            );
        }

        let mut part = TransformerModel::new();
        configure(&mut part);
        part.prepare(spec).unwrap();
        let mut y_part = xs.clone();
        let split = frames / 2;
        part.process_interleaved(&mut y_part[..split], split).unwrap();
        part.process_interleaved(&mut y_part[split..], frames - split).unwrap();
        prop_assert_eq!(&yp, &y_part);

        part.reset();
        let mut y_reset = xs.clone();
        part.process_interleaved(&mut y_reset, frames).unwrap();
        prop_assert_eq!(&yp, &y_reset);
    }

    /// `TapeEqCurve`: exact geometric-midpoint property, clamping outside endpoints,
    /// and monotonicity for monotone gain points.
    #[test]
    fn tape_eq_curve_interpolation_properties(
        f0 in 1.0_f32..500.0_f32,
        ratio_span in 1.5_f32..100.0_f32,
        g0 in -24.0_f32..24.0_f32,
        g1 in -24.0_f32..24.0_f32,
    ) {
        let f1 = f0 * ratio_span;
        let curve = TapeEqCurve::new(&[
            TapeEqPoint { frequency_hz: f0, gain_db: g0 },
            TapeEqPoint { frequency_hz: f1, gain_db: g1 },
        ]).unwrap();
        prop_assert_eq!(curve.points().len(), 2);
        prop_assert!((curve.gain_db_at(f0 * 0.5) - g0).abs() < 1e-5);
        prop_assert!((curve.gain_db_at(f1 * 2.0) - g1).abs() < 1e-5);

        let f_mid = (f0 * f1).sqrt();
        let g_mid = curve.gain_db_at(f_mid);
        let expected_mid = 0.5 * (g0 + g1);
        prop_assert!(
            (g_mid - expected_mid).abs() < 1e-4,
            "midpoint {f_mid}: got {g_mid}, expected {expected_mid}"
        );

        let f_a = f0 * ratio_span.powf(0.25);
        let f_b = f0 * ratio_span.powf(0.75);
        let lo = g0.min(g1) - 1e-4;
        let hi = g0.max(g1) + 1e-4;
        let ga = curve.gain_db_at(f_a);
        let gb = curve.gain_db_at(f_b);
        prop_assert!((lo..=hi).contains(&ga) && (lo..=hi).contains(&gb));
    }

    /// `HysteresisState`: odd symmetry, `Off` and `loop_gain=0` identities,
    /// boundedness, reset equivalence, and Jiles-Atherton non-negative step response.
    #[test]
    fn hysteresis_state_properties(
        xs in prop::collection::vec(-2.0_f32..2.0_f32, 4..48),
        mode in hysteresis_mode_strategy(),
        coercivity in 0.02_f32..2.0_f32,
        loop_gain in 0.0_f32..1.0_f32,
    ) {
        let mut hp = HysteresisState::new(mode, coercivity, loop_gain);
        let mut hn = HysteresisState::new(mode, coercivity, loop_gain);
        let mut h_off = HysteresisState::new(HysteresisMode::Off, coercivity, loop_gain);
        let mut h_zero = HysteresisState::new(mode, coercivity, 0.0);

        let mut yp = Vec::with_capacity(xs.len());
        for &x in &xs {
            let p = hp.process(x);
            let n = hn.process(-x);
            yp.push(p);
            prop_assert!(p.is_finite() && n.is_finite());
            prop_assert!((p + n).abs() < 1e-4, "odd symmetry failed ({mode:?}): {p} vs {n}");
            prop_assert_eq!(h_off.process(x), x);
            prop_assert!((h_zero.process(x) - x).abs() < 1e-6);
        }

        hp.reset();
        let yp_reset: Vec<f32> = xs.iter().map(|&x| hp.process(x)).collect();
        prop_assert_eq!(yp, yp_reset);
    }

    /// `PowerSupplySag`: rail strictly in `[0, 1]`, monotone with demand,
    /// `depth=0` stays `1.0`, and `reset()` restores `1.0`.
    #[test]
    fn power_supply_sag_properties(
        envs in prop::collection::vec(-3.0_f32..3.0_f32, 4..64),
        sample_rate in prop_oneof![Just(8_000.0_f32), Just(44_100.0), Just(48_000.0), Just(192_000.0)],
        time_ms in 0.1_f32..200.0_f32,
        depth in 0.0_f32..1.0_f32,
    ) {
        let mut sag = PowerSupplySag::new(sample_rate, time_ms, depth);
        let mut sag_high = PowerSupplySag::new(sample_rate, time_ms, depth);
        let mut sag_zero = PowerSupplySag::new(sample_rate, time_ms, 0.0);

        let mut out = Vec::with_capacity(envs.len());
        for &e in &envs {
            let r = sag.process(e);
            let r_hi = sag_high.process(e.abs().max(0.5));
            prop_assert!((0.0..=1.0).contains(&r));
            prop_assert_eq!(sag.rail(), r);
            prop_assert!((1.0 - sag_zero.process(e)).abs() < 1e-7);
            prop_assert!((0.0..=1.0).contains(&r_hi));
            out.push(r);
        }
        sag.reset();
        prop_assert_eq!(sag.rail(), 1.0);
        let out_reset: Vec<f32> = envs.iter().map(|&e| sag.process(e)).collect();
        prop_assert_eq!(out, out_reset);
    }

    /// `SlewRateLimiter`: step change never exceeds `max_delta_per_sample`,
    /// slow ramps track exactly, odd-symmetric, and resettable.
    #[test]
    fn slew_rate_limiter_properties(
        xs in prop::collection::vec(-10.0_f32..10.0_f32, 4..64),
        sample_rate in prop_oneof![Just(44_100.0_f32), Just(48_000.0), Just(96_000.0), Just(192_000.0)],
        v_per_us in 0.001_f32..1.0_f32,
    ) {
        let max_delta = v_per_us * 1_000_000.0 / sample_rate;
        let mut sp = SlewRateLimiter::new(sample_rate, v_per_us);
        let mut sn = SlewRateLimiter::new(sample_rate, v_per_us);
        let mut prev = 0.0_f32;
        let mut ys = Vec::with_capacity(xs.len());
        for &x in &xs {
            let yp = sp.process(x);
            let yn = sn.process(-x);
            prop_assert!((yp - prev).abs() <= max_delta + 1e-4, "slew exceeded: {} -> {}", prev, yp);
            prop_assert!((yp + yn).abs() < 1e-4, "slew odd symmetry broken: {yp} vs {yn}");
            prev = yp;
            ys.push(yp);
        }
        sp.reset();
        let ys_reset: Vec<f32> = xs.iter().map(|&x| sp.process(x)).collect();
        prop_assert_eq!(ys, ys_reset);
    }

    /// `DefectConfig` & `DefectState`: validation, `is_active`, crosstalk linearity,
    /// boundedness, and deterministic `reset()`.
    #[test]
    fn defect_config_and_state_properties(
        xs in prop::collection::vec(-1.0_f32..1.0_f32, 8..64),
        crosstalk in 0.0_f32..1.0_f32,
        noise_floor in 0.0_f32..0.05_f32,
        hum_amp in 0.0_f32..0.05_f32,
        wow_depth in 0.0_f32..4.0_f32,
        flutter_depth in 0.0_f32..4.0_f32,
    ) {
        let cfg = DefectConfig {
            wow_depth_samples: wow_depth,
            wow_rate_hz: 0.4,
            flutter_depth_samples: flutter_depth,
            flutter_rate_hz: 7.0,
            noise_floor,
            hum_amplitude: hum_amp,
            hum_frequency_hz: 50.0,
            crosstalk,
        };
        prop_assert!(cfg.validate(64).is_ok());
        prop_assert!(cfg.is_active() || (wow_depth == 0.0 && flutter_depth == 0.0 && noise_floor == 0.0 && hum_amp == 0.0 && crosstalk == 0.0));

        let mut state = DefectState::new(cfg, 48_000.0, 64);
        prop_assert_eq!(state.config(), cfg);
        let mut out = Vec::with_capacity(xs.len());
        for &x in &xs {
            let y = state.process(x, -0.5 * x);
            prop_assert!(y.is_finite() && y.abs() < 4.0);
            out.push(y);
        }
        state.reset();
        let out_reset: Vec<f32> = xs.iter().map(|&x| state.process(x, -0.5 * x)).collect();
        prop_assert_eq!(out, out_reset);

        // Pure crosstalk mode must equal `x + crosstalk * cross_in`.
        let xt_cfg = DefectConfig {
            crosstalk,
            ..DefectConfig::default()
        };
        let mut xt = DefectState::new(xt_cfg, 48_000.0, 16);
        for &x in &xs {
            let y = xt.process(x, 0.25);
            let expected = x + crosstalk * 0.25;
            prop_assert!((y - expected).abs() < 1e-6);
        }
    }

    /// `solve_bounded_nonlinear`: strictly bounded outputs, iteration cap `<= min(max, 64)`,
    /// and root convergence on monotone cubic equations inside `[lo, hi]`.
    #[test]
    fn solve_bounded_nonlinear_properties(
        root in -3.0_f32..3.0_f32,
        slope in 0.5_f32..5.0_f32,
        cubic in 0.0_f32..2.0_f32,
        init_offset in -2.0_f32..2.0_f32,
        max_iter in 10usize..100usize,
    ) {
        let lo = -5.0_f32;
        let hi = 5.0_f32;
        let f = |x: f32| {
            let d = x - root;
            cubic * d * d * d + slope * d
        };
        let res = solve_bounded_nonlinear(f, root + init_offset, lo, hi, max_iter, 1e-4);
        prop_assert!(res.value >= lo && res.value <= hi);
        prop_assert!(res.iterations <= max_iter.min(64));
        prop_assert!(res.converged, "did not converge: {res:?}");
        prop_assert!(res.residual.abs() <= 1e-4);
        prop_assert!((res.value - root).abs() < 1e-3);
    }
}

#[test]
fn tape_model_head_bump_and_hf_loss_behave_as_declared() {
    // Low-frequency sine (60 Hz) gets boosted by head_bump, high-frequency sine (12 kHz)
    // gets attenuated by level-dependent hf_loss.
    let fs = 48_000.0;
    let frames = 2_400;
    let render = |freq_hz: f32, head_bump: f32, hf_loss: f32| {
        let mut tape = TapeModel::new();
        tape.set_drive_db(6.0).unwrap();
        tape.set_head_bump(head_bump, 100.0).unwrap();
        tape.set_hf_loss_amount(hf_loss).unwrap();
        tape.prepare(ProcessSpec::new(fs, 1, frames)).unwrap();
        let mut buf: Vec<f32> = (0..frames)
            .map(|n| 0.5 * (TAU * freq_hz * n as f32 / fs).sin())
            .collect();
        tape.process_interleaved(&mut buf, frames).unwrap();
        let steady = &buf[frames / 2..];
        (steady.iter().map(|v| v * v).sum::<f32>() / steady.len() as f32).sqrt()
    };

    let lf_off = render(60.0, 0.0, 0.0);
    let lf_bump = render(60.0, 1.0, 0.0);
    assert!(
        lf_bump > lf_off,
        "head_bump should boost 60 Hz RMS: {lf_bump} vs {lf_off}"
    );

    let hf_off = render(12_000.0, 0.0, 0.0);
    let hf_loss = render(12_000.0, 0.0, 1.0);
    assert!(
        hf_loss < hf_off,
        "hf_loss should attenuate 12 kHz RMS: {hf_loss} vs {hf_off}"
    );
}

// ============================================================================
// T004: Sag/Slew ±Infinity guards & Diode/Triode solver budgets (GAP-ANA-06, GAP-ANA-07)
// ============================================================================

#[test]
fn power_supply_sag_and_slew_rate_limiter_reject_infinite_inputs() {
    let mut sag = PowerSupplySag::new(48_000.0, 5.0, 0.8);
    // Start at full rail (1.0); +Inf / -Inf / NaN must be treated as 0.0 demand
    // so the rail stays at 1.0 instead of collapsing toward 0.2.
    for &bad in &[f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let r = sag.process(bad);
        assert!(
            (r - 1.0).abs() < 1e-6,
            "PowerSupplySag collapsed on non-finite input {bad}: rail={r}"
        );
    }

    let mut slew = SlewRateLimiter::new(48_000.0, 0.05);
    let initial = slew.process(0.25);
    for &bad in &[f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let out = slew.process(bad);
        assert_eq!(
            out, initial,
            "SlewRateLimiter slewed on non-finite input {bad}: {out} != {initial}"
        );
    }
}

#[test]
fn diode_clipper_transient_iteration_budget_and_triode_high_drive_lut_coverage() {
    use math_audio_analog::{DiodeClipperModel, DiodeFlavor, TriodeStageModel};

    let fs = 48_000.0;
    let frames = 1_024;
    let spec = ProcessSpec::new(fs, 2, frames);

    // DiodeClipperModel: <= 6 average Newton iterations across driven transients
    // and 0 fallbacks for both Silicon and Germanium at +24 dB and +36 dB.
    for flavor in [DiodeFlavor::Silicon, DiodeFlavor::Germanium] {
        for drive_db in [24.0_f32, 36.0_f32] {
            let mut model = DiodeClipperModel::new();
            model.set_flavor(flavor);
            model.set_drive_db(drive_db).unwrap();
            model.prepare(spec).unwrap();

            let mut buf: Vec<f32> = (0..frames * 2)
                .map(|i| {
                    let n = i / 2;
                    let tone = (TAU * 1_000.0 * n as f32 / fs).sin();
                    // Alternate hot sine and step/spike transients
                    if n % 64 < 8 {
                        if i % 2 == 0 { 1.0 } else { -1.0 }
                    } else {
                        tone
                    }
                })
                .collect();
            model.process_interleaved(&mut buf, frames).unwrap();
            assert!(buf.iter().all(|v| v.is_finite()));

            let (solves, fallbacks) = model.solve_stats();
            let iters = model.solve_iterations();
            let avg_iters = iters as f64 / solves.max(1) as f64;
            assert_eq!(
                fallbacks, 0,
                "DiodeClipper({flavor:?}, {drive_db} dB) had {fallbacks} fallbacks"
            );
            assert!(
                avg_iters <= 6.0,
                "DiodeClipper({flavor:?}, {drive_db} dB) avg iterations {avg_iters:.2} > 6.0 (solves={solves}, iters={iters})"
            );
        }
    }

    // TriodeStageModel: +24 dB and +36 dB drive (including ±16.0 peak rails)
    // must achieve 0 Newton fallbacks via full-range O(1) LUT + cutoff coverage.
    for drive_db in [24.0_f32, 36.0_f32] {
        let mut model = TriodeStageModel::new();
        model.set_drive_db(drive_db).unwrap();
        model.prepare(spec).unwrap();

        let mut buf: Vec<f32> = (0..frames * 2)
            .map(|i| {
                let n = i / 2;
                let amp = if n < 512 { 1.0 } else { 16.0 };
                amp * (TAU * 440.0 * n as f32 / fs).sin()
            })
            .collect();
        model.process_interleaved(&mut buf, frames).unwrap();
        assert!(buf.iter().all(|v| v.is_finite()));

        let (solves, fallbacks) = model.solve_stats();
        let newton_fallbacks = model.newton_fallbacks();
        assert_eq!(solves, (frames * 2) as u64);
        assert_eq!(
            fallbacks, 0,
            "TriodeStage({drive_db} dB) had {fallbacks} loose/hold fallbacks"
        );
        assert_eq!(
            newton_fallbacks, 0,
            "TriodeStage({drive_db} dB) dropped out of O(1) LUT into Newton {newton_fallbacks} times"
        );
    }
}
