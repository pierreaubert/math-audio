//! Preparation must cover first, changing-size, oversized, and reset callbacks.

// Rust guideline compliant 2026-02-21
use math_audio_iir_fir::filtfilt::{
    FiltfiltWorkspace, filtfilt, filtfilt_into, peq_to_coefficients,
};
use math_audio_iir_fir::{
    Biquad, BiquadBank, BiquadFilterType, Crossover, CrossoverFamily, CrossoverOrder, FilterFloat,
    Fir, FirCrossover, FirDesignConfig, FirDesignContext, FirPhase, KautzCorrection, Lr4Crossover,
    Lr8Crossover, MultibandFirCrossover, MultibandLr4Crossover, MultibandLr8Crossover, SvfFilter,
    SvfFilterType, WarpedBiquad, WindowType,
};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region};

#[global_allocator]
static GLOBAL: &stats_alloc::StatsAlloc<std::alloc::System> = &INSTRUMENTED_SYSTEM;

fn fir_contract<T: FilterFloat>() {
    for symmetric in [true, false] {
        for taps in [31, 128, 512] {
            let weights: Vec<f64> = (0..taps)
                .map(|i| (i.min(taps - 1 - i) + 1) as f64)
                .collect();
            let sum: f64 = weights.iter().sum();
            let mut coefficients: Vec<T> = weights
                .iter()
                .map(|weight| T::from_f64(weight / sum).unwrap())
                .collect();
            if !symmetric {
                coefficients[0] *= T::from_f64(0.9).unwrap();
            }
            let mut filter = Fir::new_custom(coefficients.clone(), T::from_f64(48000.0).unwrap());
            filter.prepare(256);
            let source: Vec<T> = (0..2048)
                .map(|n| T::from_f64((n as f64 * 0.137).sin()).unwrap())
                .collect();
            let expected: Vec<f64> = (0..source.len())
                .map(|n| {
                    coefficients
                        .iter()
                        .enumerate()
                        .take(n + 1)
                        .map(|(tap, coefficient)| {
                            coefficient.to_f64().unwrap() * source[n - tap].to_f64().unwrap()
                        })
                        .sum()
                })
                .collect();
            let mut output = source.clone();
            for reset in [false, true] {
                if reset {
                    filter.reset();
                }
                output.copy_from_slice(&source);
                let region = Region::new(GLOBAL);
                let mut offset = 0;
                for length in [32, 64, 128, 256, 1024, 544] {
                    filter.process_block(&mut output[offset..offset + length]);
                    offset += length;
                }
                let stats = region.change();
                assert_eq!(stats.allocations + stats.reallocations, 0, "{stats:?}");
                let tolerance = 100.0 * T::epsilon().to_f64().unwrap();
                for (&actual, &expected) in output.iter().zip(&expected) {
                    assert!((actual.to_f64().unwrap() - expected).abs() < tolerance);
                }
            }
        }
    }
}

#[test]
fn prepared_fir_and_filtfilt_contracts() {
    fir_contract::<f32>();
    fir_contract::<f64>();
    let sections = peq_to_coefficients(&math_audio_iir_fir::peq_butterworth_lowpass(
        4, 4000.0, 48000.0,
    ));
    let input: Vec<_> = (0..48000).map(|n| (n as f64 * 0.123).sin()).collect();
    let expected = filtfilt(&input, &sections);
    let mut output = vec![0.0; input.len()];
    let mut workspace = FiltfiltWorkspace::new();
    workspace.prepare(input.len(), sections.len());
    let region = Region::new(GLOBAL);
    filtfilt_into(&input, &sections, &mut output, &mut workspace);
    let stats = region.change();
    assert_eq!(stats.allocations + stats.reallocations, 0, "{stats:?}");
    assert_eq!(output, expected);
    steady_state_processors_and_design_context_zero_alloc();
}

fn steady_state_processors_and_design_context_zero_alloc() {
    // 1. SvfFilter::process_block
    let mut svf = SvfFilter::<f64>::new(SvfFilterType::Peak, 1000.0, 48_000.0, 2.0, 4.0);
    let mut buf = vec![0.25_f64; 256];
    let region = Region::new(GLOBAL);
    svf.process_block(&mut buf);
    let stats = region.change();
    assert_eq!(stats.allocations + stats.reallocations, 0, "SVF: {stats:?}");

    // 2. BiquadBank::process_interleaved_block (DF-I and TDF-II)
    for use_tdf2 in [false, true] {
        let mut tpl = Biquad::new(BiquadFilterType::Peak, 1000.0, 48_000.0, 2.0, 3.0);
        tpl.use_tdf2 = use_tdf2;
        let mut bank = BiquadBank::new(&tpl, 6);
        let mut interleaved = vec![0.1_f64; 6 * 128];
        let region = Region::new(GLOBAL);
        bank.process_interleaved_block(&mut interleaved, 128);
        let stats = region.change();
        assert_eq!(
            stats.allocations + stats.reallocations,
            0,
            "BiquadBank(tdf2={use_tdf2}): {stats:?}"
        );
    }

    // 3. WarpedBiquad::process_block
    for ft in [BiquadFilterType::Peak, BiquadFilterType::PeakMatched] {
        let mut wb = WarpedBiquad::<f64>::new(ft, 500.0, 48_000.0, 2.0, 4.0, 0.766);
        let mut wbuf = vec![0.2_f64; 256];
        let region = Region::new(GLOBAL);
        wb.process_block(&mut wbuf);
        let stats = region.change();
        assert_eq!(
            stats.allocations + stats.reallocations,
            0,
            "WarpedBiquad({ft:?}): {stats:?}"
        );
    }

    // 4. KautzCorrection::process_block
    let mut kc =
        KautzCorrection::<f64>::new(&[(80.0, 6.0), (160.0, 4.0)], 48_000.0).expect("valid");
    kc.set_gains(&[0.5, -0.3]).expect("valid gains");
    let mut kbuf = vec![0.15_f64; 256];
    let region = Region::new(GLOBAL);
    kc.process_block(&mut kbuf);
    let stats = region.change();
    assert_eq!(
        stats.allocations + stats.reallocations,
        0,
        "KautzCorrection: {stats:?}"
    );

    // 5. Crossovers::process_frame
    let input_frame = [0.25_f64, -0.25_f64];
    let mut low = [0.0_f64; 2];
    let mut high = [0.0_f64; 2];
    let mut xo = Crossover::<f64>::new(
        CrossoverFamily::LinkwitzRiley,
        CrossoverOrder::Fourth,
        1000.0,
        48_000.0,
        2,
    );
    let mut lr4 = Lr4Crossover::<f64>::new(1000.0, 48_000.0, 2);
    let mut lr8 = Lr8Crossover::<f64>::new(1000.0, 48_000.0, 2);
    let mut fir_xo = FirCrossover::<f64>::new(1000.0, 48_000.0, 2, 127);
    let mut mb_lr4 = MultibandLr4Crossover::<f64>::new(&[500.0, 4000.0], 48_000.0, 2);
    let mut mb_lr8 = MultibandLr8Crossover::<f64>::new(&[500.0, 4000.0], 48_000.0, 2);
    let mut mb_fir = MultibandFirCrossover::<f64>::new(&[500.0, 4000.0], 48_000.0, 2, 63);
    let mut b0 = [0.0_f64; 2];
    let mut b1 = [0.0_f64; 2];
    let mut b2 = [0.0_f64; 2];

    let region = Region::new(GLOBAL);
    for _ in 0..64 {
        xo.process_frame(&input_frame, &mut low, &mut high);
        lr4.process_frame(&input_frame, &mut low, &mut high);
        lr8.process_frame(&input_frame, &mut low, &mut high);
        fir_xo.process_frame(&input_frame, &mut low, &mut high);
        mb_lr4.process_frame(&input_frame, &mut [&mut b0[..], &mut b1[..], &mut b2[..]]);
        mb_lr8.process_frame(&input_frame, &mut [&mut b0[..], &mut b1[..], &mut b2[..]]);
        mb_fir.process_frame(&input_frame, &mut [&mut b0[..], &mut b1[..], &mut b2[..]]);
    }
    let stats = region.change();
    assert_eq!(
        stats.allocations + stats.reallocations,
        0,
        "Crossovers: {stats:?}"
    );

    // 6. Warmed FirDesignContext reuses internal scratch buffers (only the returned Vec<f64> allocates)
    let freqs: Vec<f64> = (0..64)
        .map(|i| 20.0 * (20_000.0_f64 / 20.0).powf(i as f64 / 63.0))
        .collect();
    let mag_db: Vec<f64> = freqs
        .iter()
        .map(|&f| if f < 200.0 { 3.0 } else { -1.5 })
        .collect();
    let target_db = vec![0.0_f64; freqs.len()];

    let mut ctx = FirDesignContext::new();
    for phase in [FirPhase::Linear, FirPhase::Minimum] {
        let cfg = FirDesignConfig {
            n_taps: 255,
            sample_rate: 48_000.0,
            min_freq: 20.0,
            max_freq: 20_000.0,
            phase,
            window: WindowType::Hann,
            ..FirDesignConfig::default()
        };
        let _warmup = ctx.generate_fir_from_response(&freqs, &mag_db, &cfg);
        let region = Region::new(GLOBAL);
        let taps = ctx.generate_fir_from_response(&freqs, &mag_db, &cfg);
        let stats = region.change();
        assert_eq!(taps.len(), 255);
        assert!(
            stats.allocations <= 1 && stats.reallocations == 0,
            "Warmed FirDesignContext ({phase:?}) allocated scratch buffers: {stats:?}"
        );
    }

    let kirkeby_cfg = FirDesignConfig {
        n_taps: 255,
        sample_rate: 48_000.0,
        min_freq: 20.0,
        max_freq: 20_000.0,
        phase: FirPhase::Kirkeby,
        window: WindowType::Hann,
        correct_excess_phase: false,
        ..FirDesignConfig::default()
    };
    let _warmup = ctx.generate_kirkeby_correction(&freqs, &mag_db, None, &target_db, &kirkeby_cfg);
    let region = Region::new(GLOBAL);
    let taps = ctx.generate_kirkeby_correction(&freqs, &mag_db, None, &target_db, &kirkeby_cfg);
    let stats = region.change();
    assert_eq!(taps.len(), 255);
    assert!(
        stats.allocations <= 1 && stats.reallocations == 0,
        "Warmed FirDesignContext (Kirkeby) allocated scratch buffers: {stats:?}"
    );
}
