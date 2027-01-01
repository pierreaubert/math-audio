//! Phase 4 Gate 2 & Gate 3 audit tests for Shard 14 (`analog_nonlinear_models`):
//! `DiodeFlavor`, `DiodeClipperModel`, `ConsolePreampModel`, `HarmonicModel`, `FaradayCoreModel`.

use math_audio_analog::analysis::measure_harmonics;
use math_audio_analog::faraday::FaradayCoreModel;
use math_audio_analog::{
    AnalogError, AnalogProcessor, AntiAliasing, ConsolePreampModel, DefectConfig,
    DiodeClipperModel, DiodeFlavor, HarmonicModel, ProcessSpec, db_to_gain,
};
use proptest::prelude::*;
use std::f32::consts::TAU;

const SAMPLE_RATES: [f32; 5] = [8_000.0, 44_100.0, 48_000.0, 96_000.0, 192_000.0];

fn make_sine(frames: usize, channels: usize, freq_hz: f32, sample_rate: f32, amp: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(frames * channels);
    for n in 0..frames {
        let s = amp * (TAU * freq_hz * n as f32 / sample_rate).sin();
        for ch in 0..channels {
            let phase_shift = if ch % 2 == 0 { 1.0 } else { 0.85 };
            out.push(s * phase_shift);
        }
    }
    out
}

fn assert_all_finite(buf: &[f32], ctx: &str) {
    for (i, &s) in buf.iter().enumerate() {
        assert!(s.is_finite(), "{ctx}: non-finite sample at {i}: {s}");
    }
}

// ============================================================================
// Gate 2: Boundary regimes across all 4 models
// ============================================================================

#[test]
fn diode_clipper_boundary_regimes_and_lifecycle() {
    assert_eq!(DiodeFlavor::Silicon.params(), (2.0e-9, 1.8));
    assert_eq!(DiodeFlavor::Germanium.params(), (0.2e-6, 1.0));

    for &sr in &SAMPLE_RATES {
        for &channels in &[1usize, 2, 6] {
            for flavor in [DiodeFlavor::Silicon, DiodeFlavor::Germanium] {
                let mut model = DiodeClipperModel::new();
                assert_eq!(model.latency_samples(), 0);
                model.set_flavor(flavor);
                model.set_corner_hz(20.0).unwrap();
                model.set_drive_db(36.0).unwrap();
                model.set_output_gain_db(0.0).unwrap();
                model.prepare(ProcessSpec::new(sr, channels, 4096)).unwrap();

                // N = 0, 1, 2, 17, 4096
                for &n in &[0usize, 1, 2, 17, 4096] {
                    // Silence, denormal, tiny, unity, huge
                    for &amp in &[0.0_f32, 1e-30, 1e-7, 1.0, 1e6, -1e6] {
                        let mut buf = vec![amp; n * channels];
                        model.process_interleaved(&mut buf, n).unwrap();
                        assert_all_finite(
                            &buf,
                            &format!("diode sr={sr} ch={channels} n={n} amp={amp}"),
                        );
                    }
                    // Nyquist alternating signal
                    let mut nyq: Vec<f32> = (0..n * channels)
                        .map(|i| if (i / channels) % 2 == 0 { 0.8 } else { -0.8 })
                        .collect();
                    model.process_interleaved(&mut nyq, n).unwrap();
                    assert_all_finite(&nyq, &format!("diode nyquist sr={sr} n={n}"));
                }

                // Corner extremes and repeated prepare
                model.set_corner_hz(20_000.0).unwrap();
                assert_eq!(model.corner_hz(), 20_000.0);
                model.prepare(ProcessSpec::new(sr, channels, 64)).unwrap();
                assert_eq!(model.solve_stats(), (0, 0));
                let mut blk = vec![0.5_f32; 64 * channels];
                model.process_interleaved(&mut blk, 64).unwrap();
                let (solves, _fallbacks) = model.solve_stats();
                assert_eq!(solves, (64 * channels) as u64);

                // Reset equivalence
                model.reset();
                assert_eq!(model.solve_stats(), (0, 0));
                let mut a = make_sine(32, channels, 1_000.0, sr, 0.5);
                let mut b = a.clone();
                let mut fresh = DiodeClipperModel::new();
                fresh.set_flavor(flavor);
                fresh.set_corner_hz(20_000.0).unwrap();
                fresh.set_drive_db(36.0).unwrap();
                fresh.set_output_gain_db(0.0).unwrap();
                fresh.prepare(ProcessSpec::new(sr, channels, 64)).unwrap();

                model.process_interleaved(&mut a, 32).unwrap();
                fresh.process_interleaved(&mut b, 32).unwrap();
                assert_eq!(a, b);
            }
        }
    }
}

#[test]
fn diode_clipper_setters_getters_and_validation() {
    let mut m = DiodeClipperModel::new();
    assert_eq!(m.drive_db(), 0.0);
    assert_eq!(m.output_gain_db(), 0.0);
    assert_eq!(m.amount(), 1.0);
    assert_eq!(m.mix(), 1.0);
    assert_eq!(m.corner_hz(), 10_000.0);
    assert_eq!(m.flavor(), DiodeFlavor::Silicon);
    assert_eq!(m.defects(), DefectConfig::default());

    assert!(matches!(
        m.set_drive_db(f32::NAN),
        Err(AnalogError::NonFiniteParameter { .. })
    ));
    assert!(matches!(
        m.set_drive_db(37.0),
        Err(AnalogError::ParameterOutOfRange { .. })
    ));
    assert!(matches!(
        m.set_drive_db(-61.0),
        Err(AnalogError::ParameterOutOfRange { .. })
    ));
    assert_eq!(m.drive_db(), 0.0);

    assert!(m.set_output_gain_db(25.0).is_err());
    assert!(m.set_output_gain_db(-61.0).is_err());
    assert!(m.set_amount(-0.1).is_err());
    assert!(m.set_amount(1.1).is_err());
    assert!(m.set_mix(f32::INFINITY).is_err());
    assert!(m.set_corner_hz(19.9).is_err());
    assert!(m.set_corner_hz(20_000.1).is_err());

    let bad_defect = DefectConfig {
        noise_floor: 2.0,
        ..DefectConfig::default()
    };
    assert!(matches!(
        m.set_defects(bad_defect),
        Err(AnalogError::InvalidDefectConfig(_))
    ));
    assert_eq!(m.defects(), DefectConfig::default());

    let good_defect = DefectConfig {
        crosstalk: 0.1,
        hum_amplitude: 0.001,
        ..DefectConfig::default()
    };
    m.set_defects(good_defect).unwrap();
    assert_eq!(m.defects(), good_defect);
    m.prepare(ProcessSpec::new(48_000.0, 2, 16)).unwrap();
    m.set_defects(DefectConfig::default()).unwrap();
    assert_eq!(m.defects(), DefectConfig::default());
}

#[test]
fn console_preamp_boundary_regimes_and_lifecycle() {
    for &sr in &SAMPLE_RATES {
        for &channels in &[1usize, 2, 6] {
            for mode in [AntiAliasing::Off, AntiAliasing::Adaa1, AntiAliasing::Adaa2] {
                let mut model = ConsolePreampModel::new();
                assert_eq!(model.latency_samples(), 0);
                model.set_anti_aliasing(mode);
                model.set_input_gain_db(36.0).unwrap();
                model.set_output_gain_db(12.0).unwrap();
                model.set_output_trim_db(-3.0).unwrap();
                model.set_compression(1.0).unwrap();
                model.set_asymmetry(1.0).unwrap();
                model.prepare(ProcessSpec::new(sr, channels, 4096)).unwrap();

                for &n in &[0usize, 1, 2, 17, 4096] {
                    for &amp in &[0.0_f32, 1e-30, 1e-7, 1.0, 1e6, -1e6] {
                        let mut buf = vec![amp; n * channels];
                        model.process_interleaved(&mut buf, n).unwrap();
                        assert_all_finite(
                            &buf,
                            &format!("console {mode:?} sr={sr} n={n} amp={amp}"),
                        );
                    }
                    let mut nyq: Vec<f32> = (0..n * channels)
                        .map(|i| if (i / channels) % 2 == 0 { 0.9 } else { -0.9 })
                        .collect();
                    model.process_interleaved(&mut nyq, n).unwrap();
                    assert_all_finite(&nyq, &format!("console nyquist {mode:?} sr={sr} n={n}"));
                }

                // Reset & re-prepare equivalence
                model.reset();
                let mut a = make_sine(64, channels, 1_000.0, sr, 0.5);
                let mut b = a.clone();
                let mut fresh = ConsolePreampModel::new();
                fresh.set_anti_aliasing(mode);
                fresh.set_input_gain_db(36.0).unwrap();
                fresh.set_output_gain_db(12.0).unwrap();
                fresh.set_output_trim_db(-3.0).unwrap();
                fresh.set_compression(1.0).unwrap();
                fresh.set_asymmetry(1.0).unwrap();
                fresh.prepare(ProcessSpec::new(sr, channels, 4096)).unwrap();

                model.process_interleaved(&mut a, 64).unwrap();
                fresh.process_interleaved(&mut b, 64).unwrap();
                assert_eq!(a, b);
            }
        }
    }
}

#[test]
fn console_preamp_setters_getters_and_validation() {
    let mut m = ConsolePreampModel::new();
    assert_eq!(m.input_gain_db(), 0.0);
    assert_eq!(m.output_gain_db(), 0.0);
    assert_eq!(m.output_trim_db(), -1.5);
    assert_eq!(m.compression(), 0.35);
    assert_eq!(m.asymmetry(), 0.5);
    assert_eq!(m.amount(), 1.0);
    assert_eq!(m.mix(), 1.0);
    assert_eq!(m.anti_aliasing(), AntiAliasing::Adaa1);
    assert_eq!(m.defects(), DefectConfig::default());

    assert!(m.set_input_gain_db(37.0).is_err());
    assert!(m.set_output_gain_db(-61.0).is_err());
    assert!(m.set_output_trim_db(25.0).is_err());
    assert!(m.set_output_trim_db(-25.0).is_err());
    assert!(m.set_compression(-0.01).is_err());
    assert!(m.set_compression(1.01).is_err());
    assert!(m.set_asymmetry(f32::NAN).is_err());
    assert!(m.set_amount(1.5).is_err());
    assert!(m.set_mix(-0.1).is_err());
    assert!(
        m.set_defects(DefectConfig {
            wow_depth_samples: 100.0,
            ..DefectConfig::default()
        })
        .is_err()
    );

    let defects = DefectConfig {
        crosstalk: 0.25,
        ..DefectConfig::default()
    };
    m.set_defects(defects).unwrap();
    assert_eq!(m.defects(), defects);
    m.prepare(ProcessSpec::new(48_000.0, 2, 32)).unwrap();
    m.set_defects(DefectConfig::default()).unwrap();
    assert_eq!(m.defects(), DefectConfig::default());
}

#[test]
fn harmonic_model_boundary_regimes_and_lifecycle() {
    for &sr in &SAMPLE_RATES {
        for &channels in &[1usize, 2, 6] {
            for mode in [AntiAliasing::Off, AntiAliasing::Adaa1, AntiAliasing::Adaa2] {
                let mut model = HarmonicModel::new();
                assert_eq!(model.latency_samples(), 0);
                model.set_anti_aliasing(mode);
                model.set_drive_db(36.0).unwrap();
                model.set_h2_db(12.0).unwrap();
                model.set_h3_db(12.0).unwrap();
                model.set_output_gain_db(12.0).unwrap();
                model.set_character(0.9).unwrap();
                model.prepare(ProcessSpec::new(sr, channels, 4096)).unwrap();

                for &n in &[0usize, 1, 2, 17, 4096] {
                    for &amp in &[0.0_f32, 1e-30, 1e-7, 1.0, 1e6, -1e6] {
                        let mut buf = vec![amp; n * channels];
                        model.process_interleaved(&mut buf, n).unwrap();
                        assert_all_finite(
                            &buf,
                            &format!("harmonics {mode:?} sr={sr} n={n} amp={amp}"),
                        );
                    }
                    let mut nyq: Vec<f32> = (0..n * channels)
                        .map(|i| if (i / channels) % 2 == 0 { 0.8 } else { -0.8 })
                        .collect();
                    model.process_interleaved(&mut nyq, n).unwrap();
                    assert_all_finite(&nyq, &format!("harmonics nyquist {mode:?} sr={sr} n={n}"));
                }

                // Reset & repeated prepare equivalence
                model.reset();
                let mut a = make_sine(64, channels, 1_000.0, sr, 0.5);
                let mut b = a.clone();
                let mut fresh = HarmonicModel::new();
                fresh.set_anti_aliasing(mode);
                fresh.set_drive_db(36.0).unwrap();
                fresh.set_h2_db(12.0).unwrap();
                fresh.set_h3_db(12.0).unwrap();
                fresh.set_output_gain_db(12.0).unwrap();
                fresh.set_character(0.9).unwrap();
                fresh.prepare(ProcessSpec::new(sr, channels, 4096)).unwrap();

                model.process_interleaved(&mut a, 64).unwrap();
                fresh.process_interleaved(&mut b, 64).unwrap();
                assert_eq!(a, b);
            }
        }
    }
}

#[test]
fn harmonic_model_setters_getters_and_validation() {
    let mut m = HarmonicModel::new();
    assert_eq!(m.drive_db(), 0.0);
    assert_eq!(m.h2_db(), -120.0);
    assert_eq!(m.h3_db(), -120.0);
    assert_eq!(m.output_gain_db(), 0.0);
    assert_eq!(m.character(), 0.5);
    assert_eq!(m.amount(), 1.0);
    assert_eq!(m.mix(), 1.0);
    assert_eq!(m.anti_aliasing(), AntiAliasing::Adaa1);

    assert!(m.set_drive_db(f32::NEG_INFINITY).is_err());
    assert!(m.set_drive_db(37.0).is_err());
    assert!(m.set_h2_db(-121.0).is_err());
    assert!(m.set_h2_db(13.0).is_err());
    assert!(m.set_h3_db(-121.0).is_err());
    assert!(m.set_h3_db(13.0).is_err());
    assert!(m.set_output_gain_db(-61.0).is_err());
    assert!(m.set_output_gain_db(25.0).is_err());
    assert!(m.set_character(-0.1).is_err());
    assert!(m.set_character(1.1).is_err());
    assert!(m.set_amount(-0.1).is_err());
    assert!(m.set_mix(1.1).is_err());
}

#[test]
fn faraday_core_boundary_regimes_and_kcl_accuracy() {
    for &sr in &[8_000.0_f64, 44_100.0, 48_000.0, 96_000.0, 192_000.0] {
        let mut model = FaradayCoreModel::line_transformer(sr);
        assert_eq!(model.flux(), 0.0);

        // Silence stays zero
        for _ in 0..32 {
            assert_eq!(model.process_sample(0.0), 0.0);
        }

        // Denormal, tiny, unity, large, huge overdrive
        for &v_in in &[1e-30_f64, 1e-7, 1.0, 100.0, -100.0, 1e6, -1e6] {
            model.reset();
            assert_eq!(model.flux(), 0.0);
            let y = model.process_sample(v_in);
            assert!(y.is_finite(), "faraday sr={sr} v_in={v_in} non-finite {y}");
            assert!(model.flux().is_finite());

            // Independently verify KCL residual after sample 0!
            // With r_winding=80, r_load=600, l0=2.5, c_sat=40, phi0=2.5e-3:
            let v_core = y * 600.0 / (80.0 + 600.0);
            let phi = model.flux();
            let u = (phi / 2.5e-3).clamp(-15.0, 15.0);
            let i_m = phi / 2.5 + 40.0 * phi * u.sinh().powi(2);
            let kcl_res = (v_core - v_in) / 80.0 + v_core / 600.0 + i_m;
            let scale = 1.0 + v_in.abs() / 80.0;
            assert!(
                kcl_res.abs() <= 1e-9 * scale,
                "faraday KCL residual failed at sr={sr}, v_in={v_in}: v_core={v_core}, phi={phi}, res={kcl_res}"
            );
        }

        // Non-finite inputs must not poison state
        model.reset();
        let _ = model.process_sample(1.0);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let y = model.process_sample(bad);
            assert!(y.is_finite(), "faraday bad={bad} -> {y}");
        }
        let recovery = model.process_sample(0.5);
        assert!(
            recovery.is_finite(),
            "faraday failed to recover: {recovery}"
        );
    }

    // Degenerate constructor parameters must remain finite
    let mut deg = FaradayCoreModel::new(0.0, 0.0, 0.0, -10.0, 0.0, 0.0);
    assert!(deg.process_sample(1.0).is_finite());
    let mut inf_ctor = FaradayCoreModel::new(
        f64::INFINITY,
        f64::NAN,
        f64::INFINITY,
        f64::INFINITY,
        f64::NAN,
        f64::INFINITY,
    );
    assert!(inf_ctor.process_sample(1.0).is_finite());
}

// ============================================================================
// Gate 3: Proptests / Randomized Differential Tests
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn diode_clipper_odd_symmetry_bypass_and_passivity(
        sample_rate in prop::sample::select(vec![44_100.0_f32, 48_000.0, 96_000.0, 192_000.0]),
        drive_db in -24.0_f32..24.0_f32,
        output_gain_db in -24.0_f32..0.0_f32,
        corner_hz in 100.0_f32..18_000.0_f32,
        use_ge in any::<bool>(),
        xs in prop::collection::vec(-2.0_f32..2.0_f32, 8..32),
    ) {
        let flavor = if use_ge { DiodeFlavor::Germanium } else { DiodeFlavor::Silicon };
        let spec = ProcessSpec::new(sample_rate, 1, xs.len());
        let mut mp = DiodeClipperModel::new();
        let mut mn = DiodeClipperModel::new();
        for m in [&mut mp, &mut mn] {
            m.set_flavor(flavor);
            m.set_drive_db(drive_db).unwrap();
            m.set_output_gain_db(output_gain_db).unwrap();
            m.set_corner_hz(corner_hz).unwrap();
            m.prepare(spec).unwrap();
        }
        let mut bp = xs.clone();
        let mut bn: Vec<f32> = xs.iter().map(|&v| -v).collect();
        mp.process_interleaved(&mut bp, xs.len()).unwrap();
        mn.process_interleaved(&mut bn, xs.len()).unwrap();
        for (i, (&yp, &yn)) in bp.iter().zip(bn.iter()).enumerate() {
            prop_assert!(yp.is_finite() && yn.is_finite());
            prop_assert!(
                (yp + yn).abs() < 1e-3,
                "diode odd symmetry failed at [{i}]: {yp} vs {yn}"
            );
        }

        // Bypass at mix=0 and amount=0
        let mut mb = DiodeClipperModel::new();
        mb.set_drive_db(drive_db).unwrap();
        mb.set_mix(0.0).unwrap();
        mb.prepare(spec).unwrap();
        let mut bypass_buf = xs.clone();
        mb.process_interleaved(&mut bypass_buf, xs.len()).unwrap();
        for (&orig, &out) in xs.iter().zip(bypass_buf.iter()) {
            let expected = if orig.abs() < f32::MIN_POSITIVE { 0.0 } else { orig };
            prop_assert!((out - expected).abs() < 1e-6);
        }

        mb.set_mix(1.0).unwrap();
        mb.set_amount(0.0).unwrap();
        mb.prepare(spec).unwrap();
        let mut amt_buf = xs.clone();
        mb.process_interleaved(&mut amt_buf, xs.len()).unwrap();
        for (&orig, &out) in xs.iter().zip(amt_buf.iter()) {
            let expected = if orig.abs() < f32::MIN_POSITIVE { 0.0 } else { orig };
            prop_assert!((out - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn console_preamp_symmetry_compression_and_adaa_convergence(
        sample_rate in prop::sample::select(vec![44_100.0_f32, 48_000.0, 96_000.0, 192_000.0]),
        input_gain_db in -12.0_f32..18.0_f32,
        output_gain_db in -12.0_f32..6.0_f32,
        output_trim_db in -6.0_f32..6.0_f32,
        compression in 0.0_f32..1.0_f32,
        xs in prop::collection::vec(-1.5_f32..1.5_f32, 8..32),
    ) {
        let spec = ProcessSpec::new(sample_rate, 1, xs.len());
        // Neutral asymmetry (0.5) must remain odd-symmetric in all AA modes.
        for mode in [AntiAliasing::Off, AntiAliasing::Adaa1, AntiAliasing::Adaa2] {
            let mut mp = ConsolePreampModel::new();
            let mut mn = ConsolePreampModel::new();
            for m in [&mut mp, &mut mn] {
                m.set_anti_aliasing(mode);
                m.set_input_gain_db(input_gain_db).unwrap();
                m.set_output_gain_db(output_gain_db).unwrap();
                m.set_output_trim_db(output_trim_db).unwrap();
                m.set_compression(compression).unwrap();
                m.set_asymmetry(0.5).unwrap();
                m.prepare(spec).unwrap();
            }
            let mut bp = xs.clone();
            let mut bn: Vec<f32> = xs.iter().map(|&v| -v).collect();
            mp.process_interleaved(&mut bp, xs.len()).unwrap();
            mn.process_interleaved(&mut bn, xs.len()).unwrap();
            for (&yp, &yn) in bp.iter().zip(bn.iter()) {
                prop_assert!(yp.is_finite() && yn.is_finite());
                prop_assert!((yp + yn).abs() < 1e-4, "{mode:?} broke symmetry: {yp} vs {yn}");
            }
        }

        // Bypass when amount=0 or mix=0
        let mut mb = ConsolePreampModel::new();
        mb.set_input_gain_db(input_gain_db).unwrap();
        mb.set_amount(0.0).unwrap();
        mb.prepare(spec).unwrap();
        let mut buf = xs.clone();
        mb.process_interleaved(&mut buf, xs.len()).unwrap();
        for (&orig, &out) in xs.iter().zip(buf.iter()) {
            let expected = if orig.abs() < f32::MIN_POSITIVE { 0.0 } else { orig };
            prop_assert!((out - expected).abs() < 1e-6);
        }

        mb.set_amount(1.0).unwrap();
        mb.set_mix(0.0).unwrap();
        mb.prepare(spec).unwrap();
        let mut buf2 = xs.clone();
        mb.process_interleaved(&mut buf2, xs.len()).unwrap();
        for (&orig, &out) in xs.iter().zip(buf2.iter()) {
            let expected = if orig.abs() < f32::MIN_POSITIVE { 0.0 } else { orig };
            prop_assert!((out - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn harmonic_model_differential_and_adaa_convergence(
        drive_db in -12.0_f32..18.0_f32,
        h2_db in -60.0_f32..0.0_f32,
        h3_db in -60.0_f32..0.0_f32,
        output_gain_db in -12.0_f32..6.0_f32,
        character in 0.0_f32..1.0_f32,
    ) {
        // Low-frequency 100 Hz sine at 48 kHz over 100 ms (4800 frames > 12x DcBlocker tau):
        // Off must match an independent f64 reference formula on every sample,
        // and once settled, Adaa1 (0.5-sample delay) and Adaa2 (1.0-sample delay)
        // must closely match the delay-aligned Off output.
        let sr = 48_000.0_f32;
        let frames = 4_800;
        let input = make_sine(frames, 1, 100.0, sr, 0.5);
        let spec = ProcessSpec::new(sr, 1, frames);

        let mut outputs = Vec::new();
        for mode in [AntiAliasing::Off, AntiAliasing::Adaa1, AntiAliasing::Adaa2] {
            let mut m = HarmonicModel::new();
            m.set_anti_aliasing(mode);
            m.set_drive_db(drive_db).unwrap();
            m.set_h2_db(h2_db).unwrap();
            m.set_h3_db(h3_db).unwrap();
            m.set_output_gain_db(output_gain_db).unwrap();
            m.set_character(character).unwrap();
            m.prepare(spec).unwrap();
            let mut buf = input.clone();
            m.process_interleaved(&mut buf, frames).unwrap();
            outputs.push(buf);
        }

        // Independent f64 reference for AntiAliasing::Off
        let drive = f64::from(db_to_gain(drive_db));
        let h2 = f64::from(db_to_gain(h2_db));
        let h3 = f64::from(db_to_gain(h3_db));
        let out_g = f64::from(db_to_gain(output_gain_db));
        let bias = (f64::from(character) - 0.5) * 0.8;
        let pole = (-std::f64::consts::TAU * 20.0 / f64::from(sr)).exp();
        let (mut px, mut py) = (0.0_f64, 0.0_f64);
        for (i, &x) in input.iter().enumerate() {
            let d = f64::from(x) * drive + bias;
            let u = d.tanh();
            let s = u + h2 * (2.0 * u * u - 1.0) + h3 * (4.0 * u * u * u - 3.0 * u);
            let dc = s - px + pole * py;
            px = s;
            py = dc;
            let expected = dc * out_g;
            prop_assert!(
                (f64::from(outputs[0][i]) - expected).abs() < 2e-4,
                "Harmonic Off mismatch at {i}: got {} vs {expected}",
                outputs[0][i]
            );
        }
        // Compare settled region with group-delay alignment (Adaa1: 0.5 samples, Adaa2: 1.0 sample).
        for i in 3_800..frames {
            let off_half = 0.5 * (outputs[0][i - 1] + outputs[0][i]);
            let off_one = outputs[0][i - 1];
            prop_assert!(
                (outputs[1][i] - off_half).abs() < 2e-3,
                "Harmonic Adaa1 vs Off diverged at {i}: {} vs {}",
                outputs[1][i],
                off_half
            );
            prop_assert!(
                (outputs[2][i] - off_one).abs() < 2e-3,
                "Harmonic Adaa2 vs Off diverged at {i}: {} vs {}",
                outputs[2][i],
                off_one
            );
        }
    }

    #[test]
    fn faraday_core_odd_symmetry_and_kcl_invariant(
        r_w in 10.0_f64..500.0_f64,
        r_l in 100.0_f64..2_000.0_f64,
        l0 in 0.5_f64..10.0_f64,
        c_sat in 0.0_f64..100.0_f64,
        phi0 in 1e-3_f64..1e-2_f64,
        sr in prop::sample::select(vec![44_100.0_f64, 48_000.0, 96_000.0, 192_000.0]),
        xs in prop::collection::vec(-50.0_f64..50.0_f64, 8..32),
    ) {
        let mut mp = FaradayCoreModel::new(r_w, r_l, l0, c_sat, phi0, sr);
        let mut mn = FaradayCoreModel::new(r_w, r_l, l0, c_sat, phi0, sr);
        let mut prev_phi = 0.0_f64;
        let mut prev_vc = 0.0_f64;
        let r_leak = (-2.0 * std::f64::consts::PI / sr).exp();
        let half_dt = 0.5 / sr;

        for (i, &x) in xs.iter().enumerate() {
            let yp = mp.process_sample(x);
            let yn = mn.process_sample(-x);
            prop_assert!(yp.is_finite() && yn.is_finite());
            prop_assert!(
                (yp + yn).abs() < 1e-7 * (1.0 + yp.abs()),
                "faraday odd symmetry failed at [{i}]: {yp} vs {yn}"
            );
            // Verify KCL equation directly against returned output and flux()
            let vc = yp * r_l / (r_w + r_l);
            let phi = mp.flux();
            let expected_phi = r_leak * prev_phi + half_dt * (vc + prev_vc);
            prop_assert!(
                (phi - expected_phi).abs() < 1e-12 * (1.0 + phi.abs()),
                "faraday trapezoidal flux mismatch at [{i}]: {phi} vs {expected_phi}"
            );
            let u = (phi / phi0).clamp(-15.0, 15.0);
            let i_m = phi / l0 + c_sat * phi * u.sinh().powi(2);
            let kcl = (vc - x) / r_w + vc / r_l + i_m;
            prop_assert!(
                kcl.abs() < 1e-9 * (1.0 + x.abs() / r_w),
                "faraday KCL residual too large at [{i}] (v_in={x}): {kcl}"
            );
            prev_phi = phi;
            prev_vc = vc;
        }

        // Reset equivalence
        mp.reset();
        prop_assert_eq!(mp.flux(), 0.0);
        let mut fresh = FaradayCoreModel::new(r_w, r_l, l0, c_sat, phi0, sr);
        prop_assert_eq!(mp.process_sample(xs[0]), fresh.process_sample(xs[0]));
    }
}

#[test]
fn console_preamp_compression_and_asymmetry_behavior() {
    let sr = 48_000.0;
    let frames = 4_800;
    let input = make_sine(frames, 1, 1_000.0, sr, 0.9);
    let spec = ProcessSpec::new(sr, 1, frames);

    let mut uncompressed = ConsolePreampModel::new();
    uncompressed.set_input_gain_db(12.0).unwrap();
    uncompressed.set_compression(0.0).unwrap();
    uncompressed.set_asymmetry(0.5).unwrap();
    uncompressed.prepare(spec).unwrap();
    let mut y_uncomp = input.clone();
    uncompressed
        .process_interleaved(&mut y_uncomp, frames)
        .unwrap();

    let mut compressed = ConsolePreampModel::new();
    compressed.set_input_gain_db(12.0).unwrap();
    compressed.set_compression(1.0).unwrap();
    compressed.set_asymmetry(0.5).unwrap();
    compressed.prepare(spec).unwrap();
    let mut y_comp = input.clone();
    compressed.process_interleaved(&mut y_comp, frames).unwrap();

    let rms = |buf: &[f32]| {
        (buf[1000..].iter().map(|&v| v * v).sum::<f32>() / (buf.len() - 1000) as f32).sqrt()
    };
    assert!(
        rms(&y_comp) < rms(&y_uncomp),
        "compression=1.0 should reduce RMS: {} vs {}",
        rms(&y_comp),
        rms(&y_uncomp)
    );

    // Asymmetry generates H2 whereas neutral asymmetry (0.5) has negligible H2
    let mut asym = ConsolePreampModel::new();
    asym.set_input_gain_db(12.0).unwrap();
    asym.set_asymmetry(1.0).unwrap();
    asym.prepare(spec).unwrap();
    let mut y_asym = input;
    asym.process_interleaved(&mut y_asym, frames).unwrap();

    let rep_sym = measure_harmonics(&y_uncomp[2400..], sr, 1_000.0, 4).unwrap();
    let rep_asym = measure_harmonics(&y_asym[2400..], sr, 1_000.0, 4).unwrap();
    let h2_sym = rep_sym.component(2).unwrap().amplitude;
    let h2_asym = rep_asym.component(2).unwrap().amplitude;
    assert!(
        h2_asym > h2_sym * 10.0 + 1e-4,
        "asymmetry=1.0 should generate H2: {h2_asym} vs {h2_sym}"
    );
}

#[test]
fn harmonic_model_selectivity_and_mix_amount() {
    let sr = 48_000.0;
    let frames = 4_800;
    let input = make_sine(frames, 1, 1_000.0, sr, 0.5);
    let spec = ProcessSpec::new(sr, 1, frames);

    let mut m_h2 = HarmonicModel::new();
    m_h2.set_h2_db(0.0).unwrap();
    m_h2.prepare(spec).unwrap();
    let mut y_h2 = input.clone();
    m_h2.process_interleaved(&mut y_h2, frames).unwrap();
    let rep_h2 = measure_harmonics(&y_h2[2400..], sr, 1_000.0, 4).unwrap();
    assert!(rep_h2.component(2).unwrap().amplitude > 1e-2);

    let mut m_h3 = HarmonicModel::new();
    m_h3.set_h3_db(0.0).unwrap();
    m_h3.prepare(spec).unwrap();
    let mut y_h3 = input.clone();
    m_h3.process_interleaved(&mut y_h3, frames).unwrap();
    let rep_h3 = measure_harmonics(&y_h3[2400..], sr, 1_000.0, 4).unwrap();
    assert!(rep_h3.component(3).unwrap().amplitude > 1e-2);

    // mix=0 and amount=0 bypass
    let mut m_mix = HarmonicModel::new();
    m_mix.set_h2_db(6.0).unwrap();
    m_mix.set_mix(0.0).unwrap();
    m_mix.prepare(spec).unwrap();
    let mut y_mix = input.clone();
    m_mix.process_interleaved(&mut y_mix, frames).unwrap();
    assert_eq!(y_mix, input);

    m_mix.set_mix(1.0).unwrap();
    m_mix.set_amount(0.0).unwrap();
    m_mix.prepare(spec).unwrap();
    let mut y_amt = input.clone();
    m_mix.process_interleaved(&mut y_amt, frames).unwrap();
    assert_eq!(y_amt, input);
}

#[test]
fn diode_extreme_germanium_and_harmonics_small_ad2_stay_accurate() {
    let mut diode = DiodeClipperModel::new();
    diode.set_flavor(DiodeFlavor::Germanium);
    diode.set_drive_db(36.0).unwrap();
    diode.prepare(ProcessSpec::new(48_000.0, 1, 4)).unwrap();
    let mut d_buf = [16.0_f32, 16.0, 16.0, 16.0];
    diode.process_interleaved(&mut d_buf, 4).unwrap();
    assert_all_finite(&d_buf, "diode extreme ge +36dB");
    assert!(d_buf[0] > 0.30 && d_buf[0] < 0.40);

    let mut harm = HarmonicModel::new();
    harm.set_anti_aliasing(AntiAliasing::Adaa2);
    harm.set_h3_db(12.0).unwrap();
    harm.prepare(ProcessSpec::new(48_000.0, 1, 2)).unwrap();
    let mut h_buf = [1e-13_f32, 1.0001e-4_f32];
    harm.process_interleaved(&mut h_buf, 2).unwrap();
    assert_all_finite(&h_buf, "harmonics adaa2 small transition");
}

// ============================================================================
// T001: Non-finite sample recovery & infinite/negative component bounds
//       (GAP-ANA-01, GAP-ANA-02)
// ============================================================================

#[test]
fn dk_circuit_recovers_from_non_finite_samples_closures_and_infinite_params() {
    use math_audio_analog::dk::DkCircuit;

    let i_sat = 2.52e-9_f64;
    let eta_vt = 1.752 * 0.02585_f64;
    let diode_law = |v: &[f64; 1]| {
        let arg = (v[0] / eta_vt).clamp(-40.0, 40.0);
        (
            [2.0 * i_sat * arg.sinh()],
            [[2.0 * i_sat / eta_vt * arg.cosh()]],
        )
    };

    // 1. Non-finite sample injection must never permanently poison state.
    let mut dk = DkCircuit::<1, 1>::rc_shunt_nonlinear(2_200.0, 47e-9, 48_000.0);
    for _ in 0..8 {
        let y = dk.process_sample(0.8, diode_law);
        assert!(y.is_finite());
    }
    for &spike in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let y_spike = dk.process_sample(spike, diode_law);
        assert!(
            y_spike.is_finite(),
            "DkCircuit produced non-finite output on {spike}: {y_spike}"
        );
        assert!(
            dk.state().iter().all(|s| s.is_finite()),
            "DkCircuit state poisoned by {spike}: {:?}",
            dk.state()
        );
        for k in 0..8 {
            let y_rec = dk.process_sample(0.5, diode_law);
            assert!(
                y_rec.is_finite(),
                "DkCircuit failed to recover at sample {k} after {spike}: {y_rec}"
            );
        }
    }

    // 2. Nonlinear closure returning NaN must not fake-converge or poison state.
    let y_nan_law = dk.process_sample(0.5, |_| ([f64::NAN], [[f64::NAN]]));
    assert!(
        y_nan_law.is_finite(),
        "DkCircuit produced non-finite output on NaN closure: {y_nan_law}"
    );
    assert!(
        dk.state().iter().all(|s| s.is_finite()),
        "DkCircuit state poisoned by NaN closure: {:?}",
        dk.state()
    );
    let y_after = dk.process_sample(0.5, diode_law);
    assert!(
        y_after.is_finite(),
        "DkCircuit did not recover after NaN closure"
    );

    // 3. Infinite / negative / NaN component parameters in rc_shunt_nonlinear.
    for &(r, c, fs) in &[
        (f64::INFINITY, 47e-9, 48_000.0),
        (2_200.0, f64::INFINITY, 48_000.0),
        (2_200.0, 47e-9, f64::INFINITY),
        (f64::NAN, f64::NAN, f64::NAN),
        (-100.0, -1e-9, -48_000.0),
        (0.0, 0.0, 0.0),
    ] {
        let mut ckt = DkCircuit::<1, 1>::rc_shunt_nonlinear(r, c, fs);
        assert!(
            ckt.a[0][0].is_finite()
                && ckt.b[0].is_finite()
                && ckt.c[0][0].is_finite()
                && ckt.d[0][0].is_finite()
                && ckt.e[0].is_finite()
                && ckt.k[0][0].is_finite()
                && ckt.l[0].is_finite()
                && ckt.m.is_finite()
                && ckt.n_out[0].is_finite(),
            "rc_shunt_nonlinear({r}, {c}, {fs}) produced non-finite matrix: {ckt:?}"
        );
        let y = ckt.process_sample(0.5, diode_law);
        assert!(
            y.is_finite(),
            "rc_shunt_nonlinear({r}, {c}, {fs}) output={y}"
        );
    }
}

#[test]
fn wdf_stateful_adaa_oversamplers_and_aligner_recover_from_non_finite_and_bounds() {
    use math_audio_analog::hermite_lut::DryDelayAligner;
    use math_audio_analog::oversample::{HalfBand2x, Oversampler4x};
    use math_audio_analog::stateful_adaa::StatefulAdaaDiodeClipper;
    use math_audio_analog::wdf::{
        WdfCapacitor, WdfDiodeClipper, WdfInductor, WdfParallel, WdfPort,
        WdfResistiveVoltageSource, WdfResistor,
    };

    // 1. WDF port parameter bounds against +Inf / NaN / negative values.
    for &bad in &[f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -10.0, 0.0] {
        let r = WdfResistor::new(bad);
        assert!(r.port_resistance().is_finite() && r.port_resistance() > 0.0);
        let mut r2 = WdfResistor::new(1_000.0);
        r2.set_resistance(bad);
        assert!(r2.port_resistance().is_finite() && r2.port_resistance() > 0.0);

        let c = WdfCapacitor::new(bad, bad);
        assert!(c.port_resistance().is_finite() && c.port_resistance() > 0.0);
        let mut c2 = WdfCapacitor::new(47e-9, 48_000.0);
        c2.set_capacitance(bad, bad);
        assert!(c2.port_resistance().is_finite() && c2.port_resistance() > 0.0);

        let l = WdfInductor::new(bad, bad);
        assert!(l.port_resistance().is_finite() && l.port_resistance() > 0.0);
        let mut l2 = WdfInductor::new(1e-3, 48_000.0);
        l2.set_inductance(bad, bad);
        assert!(l2.port_resistance().is_finite() && l2.port_resistance() > 0.0);

        let mut src = WdfResistiveVoltageSource::new(bad);
        src.set_voltage(bad);
        assert!(src.port_resistance().is_finite() && src.port_resistance() > 0.0);
        assert!(src.reflected().is_finite());

        let par = WdfParallel::new(WdfResistor::new(bad), WdfCapacitor::new(bad, bad));
        assert!(par.port_resistance().is_finite() && par.port_resistance() > 0.0);

        let mut wdf_bad = WdfDiodeClipper::new(bad, bad, bad, bad, bad);
        assert!(wdf_bad.process_sample(0.5).is_finite());

        let mut adaa_bad = StatefulAdaaDiodeClipper::new(bad, bad, bad, bad, bad);
        assert!(adaa_bad.process_sample(0.5).is_finite());
    }

    // 2. WdfDiodeClipper non-finite sample recovery.
    let mut wdf = WdfDiodeClipper::new(2_200.0, 47e-9, 2.52e-9, 0.045, 48_000.0);
    for _ in 0..8 {
        assert!(wdf.process_sample(0.8).is_finite());
    }
    for &spike in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            wdf.process_sample(spike).is_finite(),
            "WdfDiodeClipper non-finite on {spike}"
        );
        for k in 0..8 {
            assert!(
                wdf.process_sample(0.5).is_finite(),
                "WdfDiodeClipper failed recovery at {k} after {spike}"
            );
        }
    }

    // 3. StatefulAdaaDiodeClipper non-finite sample recovery (with and without HF comp).
    for hf_comp in [false, true] {
        let mut adaa = StatefulAdaaDiodeClipper::new(2_200.0, 47e-9, 2.52e-9, 0.045, 48_000.0)
            .with_hf_compensation(hf_comp);
        for _ in 0..8 {
            assert!(adaa.process_sample(0.8).is_finite());
        }
        for &spike in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                adaa.process_sample(spike).is_finite(),
                "StatefulAdaaDiodeClipper(hf={hf_comp}) non-finite on {spike}"
            );
            for k in 0..8 {
                assert!(
                    adaa.process_sample(0.5).is_finite(),
                    "StatefulAdaaDiodeClipper(hf={hf_comp}) failed recovery at {k} after {spike}"
                );
            }
        }
    }

    // 4. HalfBand2x and Oversampler4x non-finite input and closure recovery.
    let mut os2 = HalfBand2x::new();
    let mut os4 = Oversampler4x::new();
    for &spike in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let up = os2.upsample(spike);
        assert!(
            up[0].is_finite() && up[1].is_finite(),
            "HalfBand2x::upsample({spike})"
        );
        assert!(
            os2.downsample([spike, 0.5]).is_finite(),
            "HalfBand2x::downsample({spike})"
        );
        assert!(os2.process_sample(spike, |v| v.tanh()).is_finite());
        assert!(
            os2.process_sample(0.5, |_| spike).is_finite(),
            "HalfBand2x closure={spike}"
        );
        assert!(os4.process_sample(spike, |v| v.tanh()).is_finite());
        assert!(
            os4.process_sample(0.5, |_| spike).is_finite(),
            "Oversampler4x closure={spike}"
        );
        for k in 0..8 {
            assert!(
                os2.process_sample(0.5, |v| v.tanh()).is_finite(),
                "HalfBand2x recovery {k}"
            );
            assert!(
                os4.process_sample(0.5, |v| v.tanh()).is_finite(),
                "Oversampler4x recovery {k}"
            );
        }
    }

    // 5. DryDelayAligner non-finite input recovery (especially HalfSample recursive allpass).
    for mut aligner in [
        DryDelayAligner::none(),
        DryDelayAligner::half_sample(),
        DryDelayAligner::one_sample(),
    ] {
        for _ in 0..4 {
            assert!(aligner.process(0.5).is_finite());
        }
        for &spike in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                aligner.process(spike).is_finite(),
                "DryDelayAligner({aligner:?}) non-finite on {spike}"
            );
            for k in 0..8 {
                assert!(
                    aligner.process(0.5).is_finite(),
                    "DryDelayAligner({aligner:?}) failed recovery at {k} after {spike}"
                );
            }
        }
    }
}
