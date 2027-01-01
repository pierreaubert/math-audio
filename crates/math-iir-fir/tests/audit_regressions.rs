//! Regression cases from the October 2026 implementation audit and numerical hardening.

// Rust guideline compliant 2026-02-21
use math_audio_iir_fir::denormals::ScopedFlushToZero;
use math_audio_iir_fir::{
    Biquad, BiquadBank, BiquadFilterType, Fir, FirCrossover, KautzCorrection, KautzFilter,
    SvfFilter, SvfFilterType, WarpedBiquad, WindowType,
};

#[test]
fn audit_small_asymmetric_f32_taps_survive_sample_and_mixed_block_processing() {
    for scale in [1.0_f32, 1e-7, 1e-15, 1e-25] {
        let coefficients = vec![0.0, scale, -scale * 0.25, scale * 0.5];
        let mut filter = Fir::new_custom(coefficients.clone(), 48000.0);
        let mut output = vec![filter.process(1.0)];
        let mut block = [0.0; 2];
        filter.process_block(&mut block);
        output.extend(block);
        output.push(filter.process(0.0));
        for (&actual, &expected) in output.iter().zip(&coefficients) {
            assert!((actual - expected).abs() <= scale * 1e-6, "{output:?}");
        }
        filter.reset();
        let repeated: Vec<_> = [1.0, 0.0, 0.0, 0.0]
            .into_iter()
            .map(|sample| filter.process(sample))
            .collect();
        for (&actual, &expected) in repeated.iter().zip(&coefficients) {
            assert!((actual - expected).abs() <= scale * 1e-6, "{repeated:?}");
        }
    }
}

#[test]
fn audit_small_asymmetric_f64_taps_match_direct_convolution() {
    for scale in [1.0_f64, 1e-17, 1e-100] {
        let mut filter = Fir::new_custom(vec![0.0, scale], 48000.0);
        assert_eq!(filter.process(1.0), 0.0);
        assert_eq!(filter.process(0.0), scale);
    }
}

#[test]
fn svf_recovers_from_nonfinite_samples() {
    for ft in [
        SvfFilterType::Lowpass,
        SvfFilterType::Highpass,
        SvfFilterType::Bandpass,
        SvfFilterType::Notch,
        SvfFilterType::Peak,
        SvfFilterType::Lowshelf,
        SvfFilterType::Highshelf,
        SvfFilterType::Allpass,
    ] {
        let mut f = SvfFilter::<f64>::new(ft, 1000.0, 48000.0, 2.0, 6.0);
        for _ in 0..8 {
            assert!(f.process(0.25).is_finite());
        }
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(f.process(bad).is_finite(), "{ft:?}: non-finite on {bad}");
            assert!(
                f.process(0.5).is_finite(),
                "{ft:?}: poisoned state after {bad}"
            );
        }

        let mut fb = SvfFilter::<f32>::new(ft, 1000.0, 48000.0, 2.0, 6.0);
        let mut buf = [
            0.25_f32,
            f32::NAN,
            0.5,
            f32::INFINITY,
            -0.5,
            f32::NEG_INFINITY,
            0.1,
            0.2,
        ];
        fb.process_block(&mut buf);
        assert!(
            buf.iter().all(|s| s.is_finite()),
            "{ft:?}: block poisoned: {buf:?}"
        );
    }
}

#[test]
fn biquad_bank_recovers_from_nonfinite_samples() {
    for use_tdf2 in [false, true] {
        for num_channels in [1usize, 3, 4] {
            let mut template = Biquad::new(BiquadFilterType::Peak, 1000.0, 48000.0, 2.0, 6.0);
            template.use_tdf2 = use_tdf2;
            let mut bank = BiquadBank::new(&template, num_channels);

            let mut frame = vec![0.25_f64; num_channels];
            bank.process_interleaved_frame(&mut frame);
            assert!(frame.iter().all(|s| s.is_finite()));

            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut bad_frame = vec![bad; num_channels];
                bank.process_interleaved_frame(&mut bad_frame);
                assert!(
                    bad_frame.iter().all(|s| s.is_finite()),
                    "use_tdf2={use_tdf2} ch={num_channels}: bad_frame={bad_frame:?}"
                );
                let mut next = vec![0.5_f64; num_channels];
                bank.process_interleaved_frame(&mut next);
                assert!(
                    next.iter().all(|s| s.is_finite()),
                    "use_tdf2={use_tdf2} ch={num_channels}: poisoned after {bad}: {next:?}"
                );
            }

            let mut block = vec![0.25_f64; num_channels * 6];
            block[num_channels] = f64::NAN;
            block[num_channels * 2 + num_channels - 1] = f64::INFINITY;
            block[num_channels * 3] = f64::NEG_INFINITY;
            bank.process_interleaved_block(&mut block, 6);
            assert!(
                block.iter().all(|s| s.is_finite()),
                "use_tdf2={use_tdf2} ch={num_channels}: block poisoned"
            );
        }
    }
}

#[test]
fn warped_biquad_recovers_from_nonfinite_samples() {
    for ft in [BiquadFilterType::Peak, BiquadFilterType::PeakMatched] {
        let mut f = WarpedBiquad::<f64>::new(ft, 500.0, 48000.0, 2.0, 6.0, 0.766);
        assert!(f.process(0.25).is_finite());
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(f.process(bad).is_finite(), "{ft:?}: non-finite on {bad}");
            assert!(
                f.process(0.5).is_finite(),
                "{ft:?}: poisoned state after {bad}"
            );
        }
        let mut buf = [
            0.25_f64,
            f64::NAN,
            0.5,
            f64::INFINITY,
            -0.5,
            f64::NEG_INFINITY,
            0.1,
        ];
        f.process_block(&mut buf);
        assert!(buf.iter().all(|s| s.is_finite()), "{ft:?}: block poisoned");
    }
}

#[test]
fn kautz_filter_and_correction_recover_from_nonfinite_samples_including_bypass() {
    let mut kf = KautzFilter::from_room_modes(&[(80.0, 6.0), (160.0, 4.0)], 48000.0);
    kf.sections[0].gain = 0.5;
    kf.sections[1].gain = -0.3;
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(kf.process(bad).is_finite());
        assert!(kf.process(0.5).is_finite());
    }
    let mut buf = [
        0.2_f64,
        f64::NAN,
        0.3,
        f64::INFINITY,
        0.4,
        f64::NEG_INFINITY,
        0.5,
    ];
    kf.process_block(&mut buf);
    assert!(buf.iter().all(|s| s.is_finite()));

    for bypass in [false, true] {
        let mut kc =
            KautzCorrection::<f64>::new(&[(80.0, 6.0), (160.0, 4.0)], 48000.0).expect("valid");
        kc.set_gains(&[0.5, -0.3]).expect("valid gains");
        kc.set_bypass(bypass);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(kc.process(bad).is_finite(), "bypass={bypass} bad={bad}");
            assert!(kc.process(0.5).is_finite(), "bypass={bypass} after {bad}");
        }
        // Unbypass and verify tracked states were NOT poisoned during bypass
        kc.set_bypass(false);
        for _ in 0..8 {
            assert!(
                kc.process(0.5).is_finite(),
                "bypass={bypass}: tracked states poisoned after unbypass"
            );
        }
        kc.set_bypass(bypass);
        let mut blk = [
            0.1_f64,
            f64::NAN,
            0.2,
            f64::INFINITY,
            0.3,
            f64::NEG_INFINITY,
            0.4,
        ];
        kc.process_block(&mut blk);
        assert!(
            blk.iter().all(|s| s.is_finite()),
            "bypass={bypass}: block poisoned"
        );
        kc.set_bypass(false);
        assert!(kc.process(0.25).is_finite());
    }
}

#[test]
fn fir_and_fir_crossover_recover_from_nonfinite_samples() {
    for symmetric in [true, false] {
        let mut coeffs = vec![0.1_f64, 0.2, 0.4, 0.2, 0.1];
        if !symmetric {
            coeffs[0] = 0.05;
        }
        let mut fir = Fir::new_custom(coeffs, 48000.0);
        fir.prepare(16);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(fir.process(bad).is_finite(), "sym={symmetric} bad={bad}");
            assert!(fir.process(0.5).is_finite(), "sym={symmetric} after {bad}");
        }
        let mut blk = [
            0.1_f64,
            f64::NAN,
            0.2,
            f64::INFINITY,
            0.3,
            f64::NEG_INFINITY,
            0.4,
            0.5,
        ];
        fir.process_block(&mut blk);
        assert!(
            blk.iter().all(|s| s.is_finite()),
            "sym={symmetric} block poisoned"
        );
    }

    let mut fir32 = Fir::<f32>::lowpass(31, 1000.0, 48000.0, WindowType::Hann, 0.0);
    fir32.prepare(16);
    let mut blk32 = [
        0.1_f32,
        f32::NAN,
        0.2,
        f32::INFINITY,
        0.3,
        f32::NEG_INFINITY,
        0.4,
        0.5,
    ];
    fir32.process_block(&mut blk32);
    assert!(blk32.iter().all(|s| s.is_finite()));

    let mut xo = FirCrossover::<f64>::new(1000.0, 48000.0, 2, 31);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let (l, h) = xo.process_sample(bad, 0);
        assert!(l.is_finite() && h.is_finite(), "xo bad={bad}: ({l}, {h})");
        let (l2, h2) = xo.process_sample(0.5, 0);
        assert!(
            l2.is_finite() && h2.is_finite(),
            "xo after {bad}: ({l2}, {h2})"
        );
    }
    let mut low = [0.0_f64; 2];
    let mut high = [0.0_f64; 2];
    xo.process_frame(&[f64::NAN, f64::INFINITY], &mut low, &mut high);
    assert!(low.iter().all(|s| s.is_finite()) && high.iter().all(|s| s.is_finite()));
    xo.process_frame(&[0.5, -0.5], &mut low, &mut high);
    assert!(low.iter().all(|s| s.is_finite()) && high.iter().all(|s| s.is_finite()));
}

#[test]
fn scoped_ftz_is_not_send_not_sync_and_restores_fp_register() {
    // Compile-time static verification of !Send and !Sync via trait-const
    // ambiguity: if ScopedFlushToZero ever implements Send or Sync, both traits
    // apply and the associated constant lookup fails to compile (E0034).
    struct Wrapper<T: ?Sized>(std::marker::PhantomData<T>);
    trait FallbackNotSend {
        const NOT_SEND: () = ();
    }
    impl<T: ?Sized> FallbackNotSend for Wrapper<T> {}
    #[allow(dead_code)]
    trait ConflictIfSend {
        const NOT_SEND: () = ();
    }
    impl<T: Send + ?Sized> ConflictIfSend for Wrapper<T> {}
    let () = Wrapper::<ScopedFlushToZero>::NOT_SEND;

    trait FallbackNotSync {
        const NOT_SYNC: () = ();
    }
    impl<T: ?Sized> FallbackNotSync for Wrapper<T> {}
    #[allow(dead_code)]
    trait ConflictIfSync {
        const NOT_SYNC: () = ();
    }
    impl<T: Sync + ?Sized> ConflictIfSync for Wrapper<T> {}
    let () = Wrapper::<ScopedFlushToZero>::NOT_SYNC;

    // Verify hardware register round-trip on supported architectures.
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    unsafe {
        let mut before: u32 = 0;
        std::arch::asm!("stmxcsr [{}]", in(reg) &mut before, options(nostack, preserves_flags));
        let during: u32;
        {
            let _guard = ScopedFlushToZero::new();
            let mut val: u32 = 0;
            std::arch::asm!("stmxcsr [{}]", in(reg) &mut val, options(nostack, preserves_flags));
            during = val;
        }
        let mut after: u32 = 0;
        std::arch::asm!("stmxcsr [{}]", in(reg) &mut after, options(nostack, preserves_flags));
        assert_eq!(
            during & 0x8040,
            0x8040,
            "FTZ and DAZ must be armed in MXCSR"
        );
        assert_eq!(after, before, "MXCSR must be restored on drop");
    }

    #[cfg(target_arch = "aarch64")]
    unsafe {
        let before: u64;
        std::arch::asm!("mrs {}, fpcr", out(reg) before);
        let during: u64;
        {
            let _guard = ScopedFlushToZero::new();
            std::arch::asm!("mrs {}, fpcr", out(reg) during);
        }
        let after: u64;
        std::arch::asm!("mrs {}, fpcr", out(reg) after);
        assert_ne!(during & (1 << 24), 0, "FPCR.FZ must be armed");
        assert_eq!(after, before, "FPCR must be restored on drop");
    }
}
