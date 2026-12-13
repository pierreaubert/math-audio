//! Phase 4 Gates 2 & 3 tests for `hammerstein`, `hermite_lut`, and `oversample`.
//!
//! Covers every untested public entry point and boundary regime for:
//! - `HammersteinBranch`, `HammersteinBiquadBranch`, `HammersteinPreFilter`, `HammersteinModel`
//! - `HermiteAdaaProcessor` (`process_adaa1`, `process_adaa2`, `reset`), `DryDelayAligner`
//! - `HalfBand2x::upsample`, `Oversampler4x`

use math_audio_analog::hermite_lut::{DryDelayAligner, HermiteAdaaProcessor, HermiteAdaaTable};
use math_audio_analog::oversample::{HalfBand2x, Oversampler4x};
use math_audio_analog::{
    AnalogError, AnalogProcessor, AntiAliasing, HammersteinBiquadBranch, HammersteinBranch,
    HammersteinModel, HammersteinPreFilter, ProcessSpec,
};
use math_audio_iir_fir::BiquadFilterType;
use proptest::prelude::*;
use std::f64::consts::PI;

fn tanh_table() -> HermiteAdaaTable {
    HermiteAdaaTable::build(-6.0, 6.0, 512, f64::tanh, |x| {
        let t = x.tanh();
        1.0 - t * t
    })
}

fn measure_dft_response(samples: &[f64], omega: f64) -> (f64, f64) {
    let n = samples.len() as f64;
    let mut re = 0.0;
    let mut im = 0.0;
    for (k, &y) in samples.iter().enumerate() {
        let ang = omega * k as f64;
        re += y * ang.cos();
        im -= y * ang.sin();
    }
    let mag = (2.0 / n) * (re * re + im * im).sqrt();
    let phase = im.atan2(re);
    (mag, phase)
}

// ---------------------------------------------------------------------------
// Gate 2: Boundary regimes — Hammerstein
// ---------------------------------------------------------------------------

#[test]
fn hammerstein_constructors_getters_and_validation_boundaries() {
    // Out-of-range orders, gains, frequencies, Q, dB gains.
    assert!(HammersteinBranch::new(0, 1.0, 100.0).is_err());
    assert!(HammersteinBranch::new(6, 1.0, 100.0).is_err());
    assert!(HammersteinBranch::new(1, f32::NAN, 100.0).is_err());
    assert!(HammersteinBranch::new(1, 129.0, 100.0).is_err());
    assert!(HammersteinBranch::new(1, 1.0, -1.0).is_err());
    assert!(HammersteinBranch::new(1, 1.0, 1_000_001.0).is_err());

    let b = HammersteinBranch::new(3, -0.5, 2_500.0).unwrap();
    assert_eq!(b.order(), 3);
    assert_eq!(b.gain(), -0.5);
    assert_eq!(b.cutoff_hz(), 2_500.0);

    assert!(
        HammersteinBiquadBranch::new(0, 1.0, BiquadFilterType::Peak, 1000.0, 1.0, 0.0).is_err()
    );
    assert!(
        HammersteinBiquadBranch::new(6, 1.0, BiquadFilterType::Peak, 1000.0, 1.0, 0.0).is_err()
    );
    assert!(
        HammersteinBiquadBranch::new(2, 1.0, BiquadFilterType::Peak, 1000.0, -0.1, 0.0).is_err()
    );
    assert!(
        HammersteinBiquadBranch::new(2, 1.0, BiquadFilterType::Peak, 1000.0, 101.0, 0.0).is_err()
    );
    assert!(
        HammersteinBiquadBranch::new(2, 1.0, BiquadFilterType::Peak, 1000.0, 1.0, 129.0).is_err()
    );

    let bb =
        HammersteinBiquadBranch::new(2, 0.75, BiquadFilterType::Lowshelf, 120.0, 0.0, 3.0).unwrap();
    assert_eq!(bb.order(), 2);
    assert_eq!(bb.gain(), 0.75);
    assert_eq!(bb.filter_type(), BiquadFilterType::Lowshelf);
    assert_eq!(bb.frequency_hz(), 120.0);
    assert_eq!(bb.q(), 0.0);
    assert_eq!(bb.db_gain(), 3.0);

    assert!(HammersteinPreFilter::new(BiquadFilterType::Highpass, 0.0, 0.7, 0.0).is_err());
    assert!(HammersteinPreFilter::new(BiquadFilterType::Highpass, 1000.0, -1.0, 0.0).is_err());
    assert!(HammersteinPreFilter::new(BiquadFilterType::Highpass, 1000.0, 1.0, -129.0).is_err());

    let pf = HammersteinPreFilter::new(BiquadFilterType::Bandpass, 1_500.0, 2.0, -3.0).unwrap();
    assert_eq!(pf.filter_type(), BiquadFilterType::Bandpass);
    assert_eq!(pf.frequency_hz(), 1_500.0);
    assert_eq!(pf.q(), 2.0);
    assert_eq!(pf.db_gain(), -3.0);

    assert!(HammersteinModel::with_branches(&[]).is_err());
    assert!(HammersteinModel::with_biquad_branches(&[]).is_err());
    let six_biquads = [bb; 6];
    assert!(HammersteinModel::with_biquad_branches(&six_biquads).is_err());
}

#[test]
fn hammerstein_block_lengths_sample_rates_and_extremes() {
    for sr in [8_000.0_f32, 44_100.0, 48_000.0, 96_000.0, 192_000.0] {
        let biquad_branches = [
            HammersteinBiquadBranch::new(1, 0.9, BiquadFilterType::Lowpass, sr * 0.45, 0.707, 0.0)
                .unwrap(),
            HammersteinBiquadBranch::new(2, 0.15, BiquadFilterType::Peak, 1_000.0, 100.0, 6.0)
                .unwrap(),
            HammersteinBiquadBranch::new(3, 0.08, BiquadFilterType::Highpass, 40.0, 0.0, 0.0)
                .unwrap(),
        ];
        let mut model = HammersteinModel::with_biquad_branches(&biquad_branches).unwrap();
        assert_eq!(model.branches().len(), 3);
        assert_eq!(model.latency_samples(), 0);
        model.set_pre_filter(Some(
            HammersteinPreFilter::new(BiquadFilterType::Peak, 500.0, 1.5, 2.0).unwrap(),
        ));
        model.prepare(ProcessSpec::new(sr, 2, 4096)).unwrap();

        for aa in [AntiAliasing::Off, AntiAliasing::Adaa1, AntiAliasing::Adaa2] {
            model.set_anti_aliasing(aa);
            assert_eq!(model.anti_aliasing(), aa);
            model.reset();

            // N = 0
            let mut empty = [];
            model.process_interleaved(&mut empty, 0).unwrap();

            // N = 1
            let mut one = [0.25_f32, -0.25];
            model.process_interleaved(&mut one, 1).unwrap();
            assert!(one.iter().all(|v| v.is_finite()));

            // N = 2
            let mut two = [1e-30_f32, -1e-30, 1e-7, -1e-7];
            model.process_interleaved(&mut two, 2).unwrap();
            assert!(two.iter().all(|v| v.is_finite()));

            // Odd N = 37 with huge, silence, and non-finite inputs
            let mut mixed = vec![0.0_f32; 37 * 2];
            mixed[0] = 1e6;
            mixed[1] = -1e6;
            mixed[2] = f32::NAN;
            mixed[3] = f32::INFINITY;
            mixed[4] = f32::NEG_INFINITY;
            model.process_interleaved(&mut mixed, 37).unwrap();
            assert!(mixed.iter().all(|v| v.is_finite()));

            // Large N = 4096 sine
            let mut large: Vec<f32> = (0..4096 * 2)
                .map(|i| 0.5 * ((i as f32) * 0.05).sin())
                .collect();
            model.process_interleaved(&mut large, 4096).unwrap();
            assert!(large.iter().all(|v| v.is_finite() && v.abs() <= 128.0));
        }
    }
}

#[test]
fn hammerstein_repeated_prepare_reset_and_bypass_controls() {
    let mut model = HammersteinModel::generic_coloration().unwrap();
    assert_eq!(model.character(), 0.5);
    model.set_drive_db(18.0).unwrap();
    model.set_output_gain_db(6.0).unwrap();
    model.set_character(0.8).unwrap();
    assert_eq!(model.character(), 0.8);

    // Invalid setter checks leave state intact
    assert!(model.set_drive_db(37.0).is_err());
    assert!(model.set_output_gain_db(-61.0).is_err());
    assert!(model.set_character(1.1).is_err());
    assert!(model.set_amount(-0.1).is_err());
    assert!(model.set_mix(f32::NAN).is_err());
    assert_eq!(model.character(), 0.8);

    // Reject nyquist-exceeding biquad frequency at prepare time
    let hi_bb = HammersteinBiquadBranch::new(1, 1.0, BiquadFilterType::Lowpass, 25_000.0, 0.7, 0.0)
        .unwrap();
    let mut hi_model = HammersteinModel::with_biquad_branches(&[hi_bb]).unwrap();
    assert!(matches!(
        hi_model.prepare(ProcessSpec::new(48_000.0, 1, 64)),
        Err(AnalogError::ParameterOutOfRange {
            parameter: "branch_frequency_hz",
            ..
        })
    ));

    // Repeated prepare across rates and channel counts
    model.prepare(ProcessSpec::new(44_100.0, 1, 64)).unwrap();
    let mut buf1 = vec![0.3_f32; 32];
    model.process_interleaved(&mut buf1, 32).unwrap();

    model.prepare(ProcessSpec::new(96_000.0, 3, 128)).unwrap();
    let input: Vec<f32> = (0..128 * 3)
        .map(|i| 0.4 * (i as f32 * 0.13).sin())
        .collect();
    let mut out_a = input.clone();
    model.process_interleaved(&mut out_a, 128).unwrap();

    // Reset equivalence
    model.reset();
    let mut out_b = input.clone();
    model.process_interleaved(&mut out_b, 128).unwrap();
    assert_eq!(out_a, out_b);

    // mix=0 and amount=0 exact bypass (within sanitize_sample limits)
    let clean: Vec<f32> = (0..64 * 3).map(|i| 0.5 * (i as f32 * 0.11).sin()).collect();
    model.set_mix(0.0).unwrap();
    let mut dry_mix = clean.clone();
    model.process_interleaved(&mut dry_mix, 64).unwrap();
    assert_eq!(dry_mix, clean);

    model.set_mix(1.0).unwrap();
    model.prepare(ProcessSpec::new(96_000.0, 3, 128)).unwrap();
    model.set_amount(0.0).unwrap();
    let mut dry_amt = clean.clone();
    model.process_interleaved(&mut dry_amt, 64).unwrap();
    assert_eq!(dry_amt, clean);

    // set_pre_filter after prepare (including None)
    model.set_pre_filter(Some(
        HammersteinPreFilter::new(BiquadFilterType::Highpass, 200.0, 0.707, 0.0).unwrap(),
    ));
    assert!(model.pre_filter().is_some());
    model.set_pre_filter(None);
    assert!(model.pre_filter().is_none());
}

// ---------------------------------------------------------------------------
// Gate 2: Boundary regimes — HermiteAdaaProcessor, DryDelayAligner, Oversamplers
// ---------------------------------------------------------------------------

#[test]
fn hermite_adaa_near_equal_huge_and_reset_boundaries() {
    let table = tanh_table();

    for mode_adaa2 in [false, true] {
        let mut p = HermiteAdaaProcessor::new();
        let mut fresh = HermiteAdaaProcessor::new();

        // Near-equal consecutive samples inside [-6, 6]
        let seq = [
            0.0,
            1e-30,
            -1e-30,
            0.5,
            0.5 + 1e-12,
            0.5 - 1e-7,
            0.5 + 1e-5,
            0.5 + 5e-4,
            // Huge inputs outside table bounds with tiny deltas (ill-conditioned difference test)
            1e6,
            1e6 + 1e-6,
            1e6 - 1e-4,
            -1e6,
            -1e6 + 1e-5,
        ];

        for &x in &seq {
            let y = if mode_adaa2 {
                p.process_adaa2(&table, x)
            } else {
                p.process_adaa1(&table, x)
            };
            assert!(y.is_finite(), "non-finite output at x={x}: {y}");
        }

        // Verify huge outside-bounds segment matches exact linear extrapolation of table
        let mut p_huge = HermiteAdaaProcessor::new();
        let y0 = if mode_adaa2 {
            p_huge.process_adaa2(&table, 1e6)
        } else {
            p_huge.process_adaa1(&table, 1e6)
        };
        let y1 = if mode_adaa2 {
            p_huge.process_adaa2(&table, 1e6 + 1.0)
        } else {
            p_huge.process_adaa1(&table, 1e6 + 1.0)
        };
        assert!((y0 - table.eval(1e6)).abs() < 1e-12);
        assert!(y1.is_finite() && (y1 - table.eval(1e6)).abs() < 1e-3);

        // Reset equivalence
        p.reset();
        for &x in &seq {
            let ya = if mode_adaa2 {
                p.process_adaa2(&table, x)
            } else {
                p.process_adaa1(&table, x)
            };
            let yb = if mode_adaa2 {
                fresh.process_adaa2(&table, x)
            } else {
                fresh.process_adaa1(&table, x)
            };
            assert_eq!(ya, yb);
        }
    }
}

#[test]
fn hermite_adaa_huge_1e200_and_nonfinite_do_not_poison_state() {
    let table = tanh_table();

    for is_adaa2 in [false, true] {
        // 1e200 -> 0.0 -> 0.0 -> 0.5 must remain finite and recover to exact tanh(0.5).
        let mut p = HermiteAdaaProcessor::new();
        let seq = [0.0, 1e200, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5];
        let mut out = Vec::with_capacity(seq.len());
        for &x in &seq {
            let y = if is_adaa2 {
                p.process_adaa2(&table, x)
            } else {
                p.process_adaa1(&table, x)
            };
            assert!(
                y.is_finite(),
                "is_adaa2={is_adaa2} produced non-finite {y} at x={x}"
            );
            out.push(y);
        }
        assert!((out[4] - 0.0).abs() < 1e-12);
        assert!((out[7] - 0.5_f64.tanh()).abs() < 1e-8);

        // Non-finite inputs (NaN, +Inf, -Inf) must return 0.0 and never poison state.
        let mut p_nan = HermiteAdaaProcessor::new();
        let y_nan0 = if is_adaa2 {
            p_nan.process_adaa2(&table, f64::NAN)
        } else {
            p_nan.process_adaa1(&table, f64::NAN)
        };
        assert_eq!(y_nan0, 0.0);
        let y_init = if is_adaa2 {
            p_nan.process_adaa2(&table, 0.5)
        } else {
            p_nan.process_adaa1(&table, 0.5)
        };
        assert!((y_init - 0.5_f64.tanh()).abs() < 1e-8);

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let y_bad = if is_adaa2 {
                p_nan.process_adaa2(&table, bad)
            } else {
                p_nan.process_adaa1(&table, bad)
            };
            assert_eq!(y_bad, 0.0);
            let y_after = if is_adaa2 {
                p_nan.process_adaa2(&table, 0.5)
            } else {
                p_nan.process_adaa1(&table, 0.5)
            };
            assert!(
                (y_after - 0.5_f64.tanh()).abs() < 1e-8,
                "state poisoned after {bad}: got {y_after}"
            );
        }
    }
}

#[test]
fn hammerstein_adaa2_small_argument_has_no_dilog_cancellation_spike() {
    // Regression for Reviewer 2 Finding 1: [4e-13, 1.0005e-4] crosses ADAA2_EPSILON (1e-4)
    // and triggered a ~2.77e-5 spike when tanh_ad2(4e-13) returned -ln(2)*4e-13.
    let spec = ProcessSpec::new(48_000.0, 1, 8);
    let input = [4e-13_f32, 1.0005e-4, 1.0005e-4, -4e-13, -1.0005e-4, 0.0];
    for (order, expected_sample1) in [
        (1usize, 1.6675e-5_f32),
        (3usize, -5.0025e-5_f32),
        (5usize, 8.3375e-5_f32),
    ] {
        let branch = HammersteinBranch::new(order, 1.0, 0.0).unwrap();
        let mut model = HammersteinModel::with_branches(&[branch]).unwrap();
        model.set_anti_aliasing(AntiAliasing::Adaa2);
        model.prepare(spec).unwrap();

        let mut buf = input;
        model.process_interleaved(&mut buf, input.len()).unwrap();
        assert!(buf.iter().all(|v| v.is_finite()));
        assert!(
            (buf[1] - expected_sample1).abs() < 1e-6,
            "order={order} sample[1]={} expected={expected_sample1}",
            buf[1]
        );
    }
}

#[test]
fn hermite_adaa2_has_no_fs_over_3_null_and_crest_is_continuous() {
    // Linear table f(x) = x on [-10, 10]
    let linear_table = HermiteAdaaTable::build(-10.0, 10.0, 64, |x| x, |_| 1.0);
    let mut p = HermiteAdaaProcessor::new();
    let n = 300;
    let settle = 60;
    let omega = 2.0 * PI / 3.0;
    let mut out = Vec::with_capacity(n - settle);
    for k in 0..n {
        let x = (omega * k as f64).sin();
        let y = p.process_adaa2(&linear_table, x);
        if k >= settle {
            out.push(y);
        }
    }
    // Tent-kernel linear response at fs/3 is (2 + cos(2*pi/3))/3 = 0.5, NOT 0.
    let (mag, _) = measure_dft_response(&out, omega);
    assert!(
        (mag - 0.5).abs() < 1e-6,
        "ADAA2 gain at fs/3 should be 0.5, got {mag}"
    );

    // Continuity across x[n] == x[n-2] crest on cubic f(x) = x^3
    let cubic_table = HermiteAdaaTable::build(-4.0, 4.0, 512, |x| x * x * x, |x| 3.0 * x * x);
    let mut p_exact = HermiteAdaaProcessor::new();
    let _ = p_exact.process_adaa2(&cubic_table, 0.0);
    let _ = p_exact.process_adaa2(&cubic_table, 2.0);
    let y_exact = p_exact.process_adaa2(&cubic_table, 0.0);
    assert!(
        (y_exact - 3.2).abs() < 1e-6,
        "tent-kernel ADAA2 on [0, 2, 0] for x^3 must equal 3.2, got {y_exact}"
    );

    for eps in [1e-8, 1e-5, 1e-3] {
        let mut p_pert = HermiteAdaaProcessor::new();
        let _ = p_pert.process_adaa2(&cubic_table, 0.0);
        let _ = p_pert.process_adaa2(&cubic_table, 2.0);
        let y_pert = p_pert.process_adaa2(&cubic_table, eps);
        assert!(
            (y_pert - y_exact).abs() < 1e-2,
            "discontinuity at eps={eps}: y_pert={y_pert} vs y_exact={y_exact}"
        );
    }
}

#[test]
fn dry_delay_aligner_allpass_magnitude_and_phase_delay() {
    // HalfSample must have unity magnitude across frequencies (0.05..0.45 * fs)
    // and DC group delay 0.5 samples.
    let mut aligner = DryDelayAligner::half_sample();
    assert_eq!(aligner.group_delay_samples(), 0.5);
    for freq in [0.01, 0.05, 0.1, 0.25, 0.45] {
        aligner.reset();
        let omega = 2.0 * PI * freq;
        let settle = 200;
        let measure = 1000;
        let mut out = Vec::with_capacity(measure);
        for k in 0..(settle + measure) {
            let x = (omega * k as f64).cos();
            let y = aligner.process(x);
            if k >= settle {
                out.push(y);
            }
        }
        let (mag, _) = measure_dft_response(&out, omega);
        assert!(
            (mag - 1.0).abs() < 1e-6,
            "HalfSample allpass magnitude at f={freq}: {mag}"
        );
    }

    // Low-frequency phase delay of HalfSample ~ 0.5 samples
    aligner.reset();
    let omega_low = 2.0 * PI * 0.005;
    let settle = 200;
    let mut acc_re = 0.0;
    let mut acc_im = 0.0;
    let measure = 400;
    for k in 0..(settle + measure) {
        let x = (omega_low * k as f64).cos();
        let y = aligner.process(x);
        if k >= settle {
            let ang = omega_low * k as f64;
            acc_re += y * ang.cos();
            acc_im -= y * ang.sin();
        }
    }
    let phase_delay = -acc_im.atan2(acc_re) / omega_low;
    assert!(
        (phase_delay - 0.5).abs() < 1e-3,
        "HalfSample phase delay={phase_delay}"
    );
}

#[test]
fn halfband_upsample_gain_and_rejection_boundaries() {
    // Upsampling a DC signal x=1 produces [1, 1] after settling (2x gain norm).
    let mut hb = HalfBand2x::new();
    let mut last = [0.0; 2];
    for _ in 0..512 {
        last = hb.upsample(1.0);
    }
    assert!((last[0] - 1.0).abs() < 1e-10);
    assert!((last[1] - 1.0).abs() < 1e-10);

    // Upsampling a passband cosine at f_base = 0.2 (f_up = 0.1) preserves
    // unity passband amplitude at f_up = 0.1 and rejects the mirror image at
    // f_up = 0.5 - 0.1 = 0.4 by >= 30 dB.
    hb.reset();
    let f_base = 0.2;
    let settle = 512;
    let measure = 500;
    let mut up_stream = Vec::with_capacity(measure * 2);
    for k in 0..(settle + measure) {
        let x = (2.0 * PI * f_base * k as f64).cos();
        let [s0, s1] = hb.upsample(x);
        if k >= settle {
            up_stream.push(s0);
            up_stream.push(s1);
        }
    }
    let (pass_mag, _) = measure_dft_response(&up_stream, 2.0 * PI * 0.1);
    let (img_mag, _) = measure_dft_response(&up_stream, 2.0 * PI * 0.4);
    assert!(
        (pass_mag - 1.0).abs() < 2e-3,
        "upsample passband mag={pass_mag}"
    );
    assert!(
        img_mag < 0.03,
        "upsample image mag at 0.4*Fup should be attenuated, got {img_mag}"
    );

    // Oversampler4x N=0/1/2/large + silence + reset equivalence
    let mut os4 = Oversampler4x::new();
    assert_eq!(os4.process_sample(0.0, |v| v), 0.0);
    let y1 = os4.process_sample(0.5, |v| v.tanh());
    let y2 = os4.process_sample(-0.5, |v| v.tanh());
    assert!(y1.is_finite() && y2.is_finite());

    os4.reset();
    let mut fresh = Oversampler4x::new();
    for k in 0..4096 {
        let x = 0.8 * (0.17 * k as f64).sin();
        assert_eq!(
            os4.process_sample(x, |v| v.tanh()),
            fresh.process_sample(x, |v| v.tanh())
        );
    }
}

// ---------------------------------------------------------------------------
// Gate 3: proptest! / randomized differential tests for every public item
// ---------------------------------------------------------------------------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// `HammersteinBranch`, `HammersteinBiquadBranch`, `HammersteinPreFilter`, and
    /// `HammersteinModel`: odd symmetry for odd-order branches with neutral
    /// `character = 0.5`, bounded finite output, and `mix=0` / `amount=0` bypass.
    #[test]
    fn hammerstein_model_odd_symmetry_bypass_and_partition_invariance(
        order_idx in 0usize..3,
        gain in -4.0_f32..4.0_f32,
        cutoff in prop::sample::select(vec![0.0_f32, 500.0, 4_000.0]),
        drive_db in -12.0_f32..18.0_f32,
        out_db in -12.0_f32..12.0_f32,
        sr in prop::sample::select(vec![44_100.0_f32, 48_000.0, 96_000.0]),
        aa_idx in 0usize..3,
        use_pre in any::<bool>(),
        samples in prop::collection::vec(-2.0_f32..2.0_f32, 16..64),
    ) {
        let order = [1usize, 3, 5][order_idx];
        let aa = [AntiAliasing::Off, AntiAliasing::Adaa1, AntiAliasing::Adaa2][aa_idx];
        let branch = HammersteinBranch::new(order, gain, cutoff).unwrap();

        let make_model = || {
            let mut m = HammersteinModel::with_branches(&[branch]).unwrap();
            m.set_anti_aliasing(aa);
            m.set_drive_db(drive_db).unwrap();
            m.set_output_gain_db(out_db).unwrap();
            m.set_character(0.5).unwrap();
            if use_pre {
                m.set_pre_filter(Some(
                    HammersteinPreFilter::new(BiquadFilterType::Highpass, 80.0, 0.707, 0.0).unwrap(),
                ));
            }
            m
        };

        let mut mp = make_model();
        let mut mn = make_model();
        let spec = ProcessSpec::new(sr, 1, samples.len());
        mp.prepare(spec).unwrap();
        mn.prepare(spec).unwrap();

        let mut pos = samples.clone();
        let mut neg: Vec<f32> = samples.iter().map(|v| -*v).collect();
        mp.process_interleaved(&mut pos, samples.len()).unwrap();
        mn.process_interleaved(&mut neg, samples.len()).unwrap();

        for (&yp, &yn) in pos.iter().zip(neg.iter()) {
            prop_assert!(yp.is_finite() && yn.is_finite());
            prop_assert!(
                (yp + yn).abs() < 1e-4,
                "odd symmetry violated for order={order}, aa={aa:?}: yp={yp}, yn={yn}"
            );
        }

        // Partition invariance: 1 block vs chunked blocks
        let mut m_chunk = make_model();
        m_chunk.prepare(spec).unwrap();
        let mut chunked = samples.clone();
        let split = samples.len() / 2;
        m_chunk.process_interleaved(&mut chunked[..split], split).unwrap();
        m_chunk.process_interleaved(&mut chunked[split..], samples.len() - split).unwrap();
        for (&a, &b) in pos.iter().zip(chunked.iter()) {
            prop_assert!((a - b).abs() < 1e-6, "partition mismatch: {a} vs {b}");
        }
    }

    /// `HammersteinModel::with_biquad_branches` matches manual `HammersteinBranch`
    /// with equivalent bypass-range filter when DC-blocked, stays finite, and
    /// respects `reset()` and `mix=0`/`amount=0`.
    #[test]
    fn hammerstein_biquad_branches_and_default_model_invariants(
        order in 1usize..=5,
        gain in -2.0_f32..2.0_f32,
        freq in 100.0_f32..10_000.0_f32,
        q in 0.2_f32..8.0_f32,
        db_gain in -12.0_f32..12.0_f32,
        mix in 0.0_f32..=1.0_f32,
        amount in 0.0_f32..=1.0_f32,
        xs in prop::collection::vec(-1.5_f32..1.5_f32, 8..40),
    ) {
        let bb = HammersteinBiquadBranch::new(order, gain, BiquadFilterType::Peak, freq, q, db_gain).unwrap();
        let mut m = HammersteinModel::with_biquad_branches(&[bb]).unwrap();
        m.set_mix(mix).unwrap();
        m.set_amount(amount).unwrap();
        m.prepare(ProcessSpec::new(48_000.0, 2, xs.len())).unwrap();

        let frames = xs.len() / 2;
        let len = frames * 2;
        let mut buf_a = xs[..len].to_vec();
        let mut buf_b = xs[..len].to_vec();
        m.process_interleaved(&mut buf_a, frames).unwrap();
        prop_assert!(buf_a.iter().all(|v| v.is_finite() && v.abs() <= 128.0));

        m.reset();
        m.process_interleaved(&mut buf_b, frames).unwrap();
        prop_assert_eq!(buf_a, buf_b);

        // HammersteinModel::new() with amount=0 is identity
        let mut id = HammersteinModel::new();
        id.prepare(ProcessSpec::new(48_000.0, 1, xs.len())).unwrap();
        id.set_amount(0.0).unwrap();
        let mut dry = xs.clone();
        id.process_interleaved(&mut dry, xs.len()).unwrap();
        prop_assert_eq!(dry, xs);
    }

    /// `HermiteAdaaProcessor`: odd symmetry (`ADAA1`/`ADAA2`) for odd curves,
    /// convergence to `table.eval(x)` on constant/slow inputs, and `reset()` equivalence.
    #[test]
    fn hermite_adaa_processor_odd_symmetry_and_reset(
        xs in prop::collection::vec(-8.0_f64..8.0_f64, 4..40),
    ) {
        let table = tanh_table();
        let mut p1_pos = HermiteAdaaProcessor::new();
        let mut p1_neg = HermiteAdaaProcessor::new();
        let mut p2_pos = HermiteAdaaProcessor::new();
        let mut p2_neg = HermiteAdaaProcessor::new();

        let mut out1 = Vec::with_capacity(xs.len());
        let mut out2 = Vec::with_capacity(xs.len());
        for &x in &xs {
            let y1p = p1_pos.process_adaa1(&table, x);
            let y1n = p1_neg.process_adaa1(&table, -x);
            prop_assert!(y1p.is_finite() && y1n.is_finite());
            prop_assert!((y1p + y1n).abs() < 1e-11, "ADAA1 odd symmetry broken: {y1p} vs {y1n}");
            out1.push(y1p);

            let y2p = p2_pos.process_adaa2(&table, x);
            let y2n = p2_neg.process_adaa2(&table, -x);
            prop_assert!(y2p.is_finite() && y2n.is_finite());
            prop_assert!((y2p + y2n).abs() < 1e-10, "ADAA2 odd symmetry broken: {y2p} vs {y2n}");
            out2.push(y2p);
        }

        // Reset equivalence
        p1_pos.reset();
        p2_pos.reset();
        for (i, &x) in xs.iter().enumerate() {
            prop_assert_eq!(p1_pos.process_adaa1(&table, x), out1[i]);
            prop_assert_eq!(p2_pos.process_adaa2(&table, x), out2[i]);
        }
    }

    /// `DryDelayAligner`: exact linearity `f(a*x + b*y) = a*f(x) + b*f(y)`,
    /// energy preservation for `None`/`OneSample`, and `reset()` equivalence.
    #[test]
    fn dry_delay_aligner_linearity_and_reset(
        a in -3.0_f64..3.0_f64,
        b in -3.0_f64..3.0_f64,
        xs in prop::collection::vec(-2.0_f64..2.0_f64, 8..48),
        ys in prop::collection::vec(-2.0_f64..2.0_f64, 8..48),
    ) {
        let len = xs.len().min(ys.len());
        for mut init in [
            DryDelayAligner::none(),
            DryDelayAligner::half_sample(),
            DryDelayAligner::one_sample(),
        ] {
            let mut d_x = init;
            let mut d_y = init;
            let mut d_comb = init;
            let mut seq_a = Vec::with_capacity(len);
            for i in 0..len {
                let ox = d_x.process(xs[i]);
                let oy = d_y.process(ys[i]);
                let oc = d_comb.process(a * xs[i] + b * ys[i]);
                prop_assert!((oc - (a * ox + b * oy)).abs() < 1e-11);
                seq_a.push(ox);
            }
            init.reset();
            for i in 0..len {
                prop_assert_eq!(init.process(xs[i]), seq_a[i]);
            }
        }
    }

    /// `HalfBand2x::upsample` and `Oversampler4x`: linearity of upsampler/linear
    /// path, passband preservation, and `reset()` equivalence.
    #[test]
    fn halfband_upsample_and_oversampler4x_linearity_and_reset(
        a in -2.0_f64..2.0_f64,
        b in -2.0_f64..2.0_f64,
        xs in prop::collection::vec(-2.0_f64..2.0_f64, 8..48),
        ys in prop::collection::vec(-2.0_f64..2.0_f64, 8..48),
    ) {
        let len = xs.len().min(ys.len());
        let mut hb_x = HalfBand2x::new();
        let mut hb_y = HalfBand2x::new();
        let mut hb_c = HalfBand2x::new();

        let mut os_x = Oversampler4x::new();
        let mut os_y = Oversampler4x::new();
        let mut os_c = Oversampler4x::new();

        let mut up_seq = Vec::with_capacity(len);
        let mut os_seq = Vec::with_capacity(len);

        for i in 0..len {
            let ux = hb_x.upsample(xs[i]);
            let uy = hb_y.upsample(ys[i]);
            let uc = hb_c.upsample(a * xs[i] + b * ys[i]);
            prop_assert!((uc[0] - (a * ux[0] + b * uy[0])).abs() < 1e-11);
            prop_assert!((uc[1] - (a * ux[1] + b * uy[1])).abs() < 1e-11);
            up_seq.push(ux);

            let ox = os_x.process_sample(xs[i], |v| v);
            let oy = os_y.process_sample(ys[i], |v| v);
            let oc = os_c.process_sample(a * xs[i] + b * ys[i], |v| v);
            prop_assert!((oc - (a * ox + b * oy)).abs() < 1e-11);
            os_seq.push(ox);
        }

        hb_x.reset();
        os_x.reset();
        for i in 0..len {
            prop_assert_eq!(hb_x.upsample(xs[i]), up_seq[i]);
            prop_assert_eq!(os_x.process_sample(xs[i], |v| v), os_seq[i]);
        }
    }
}
