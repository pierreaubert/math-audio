//! Long-record band and decay workspaces retain their output allocations.

// Rust guideline compliant 2026-02-21
use math_rir::bands::{BandWidth, BandpassWorkspace};
use math_rir::metrics::{DecayCurve, DecayWorkspace};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region};

#[global_allocator]
static GLOBAL: &stats_alloc::StatsAlloc<std::alloc::System> = &INSTRUMENTED_SYSTEM;

// Allocation regions observe the whole process, so measured tests must
// not run concurrently with each other.
static MEASURED: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn long_record_band_and_decay_outputs_are_reused() {
    let _measured = MEASURED.lock().unwrap();
    let input: Vec<f32> = (0..480000)
        .map(|n| (n as f32 * 0.13).sin() * (-(n as f32) / 48000.0).exp())
        .collect();
    let mut band = BandpassWorkspace::new();
    let mut decay = DecayWorkspace::new();
    let cold = Region::new(GLOBAL);
    let output = band.process(&input, 1000.0, BandWidth::Octave, 48000.0, 4);
    // Allocation reuse is independent of automatic measurement acceptance.
    // Integrate the full record explicitly to exercise maximum buffer sizes.
    decay.compute(output, 48000.0, 0, Some(output.len()));
    let cold = cold.change();
    // Two bandpass f64 buffers, f32 output, and two decay f64 buffers:
    // 36 bytes/sample, plus small coefficient/padding/allocator overhead.
    // Bound total requests too, catching geometric scratch growth during setup.
    assert!(
        cold.bytes_allocated <= input.len() * 36 + 1_048_576,
        "{cold:?}"
    );
    println!(
        "480k-sample retained workspace bytes={}, total allocation requests={} bytes",
        cold.bytes_allocated - cold.bytes_deallocated,
        cold.bytes_allocated
    );
    // The retained figure is asserted, not only printed: two bandpass f64
    // buffers (including the 250 ms zero-pad on each end used to prevent
    // filtfilt edge-reflection ringing), f32 output, and two decay f64
    // buffers, plus coefficient-cache slack.
    let pad = (0.25 * 48_000.0_f64).ceil() as usize;
    let model_bytes = (input.len() + 2 * pad) * 16 + input.len() * 20;
    assert!(
        cold.bytes_allocated - cold.bytes_deallocated <= model_bytes + 65_536,
        "retained workspace exceeds the 36 B/sample + pad model: {cold:?}"
    );
    for length in [480000, 24000, 480000] {
        let region = Region::new(GLOBAL);
        let output = band.process(&input[..length], 1000.0, BandWidth::Octave, 48000.0, 4);
        let curve = decay.compute(output, 48000.0, 0, Some(output.len()));
        assert!(!curve.samples.is_empty());
        let stats = region.change();
        assert_eq!(stats.allocations + stats.reallocations, 0, "{stats:?}");
    }
    // The owning compatibility API needs integrals and one output, not an
    // additional retained-and-cloned output vector.
    let mut owned_workspace = DecayWorkspace::new();
    let region = Region::new(GLOBAL);
    let owned = DecayCurve::from_rir_with_workspace(
        &input,
        48000.0,
        0,
        Some(input.len()),
        &mut owned_workspace,
    );
    let stats = region.change();
    assert!(
        stats.bytes_allocated <= input.len() * 16 + 1024,
        "{stats:?}"
    );
    assert_eq!(owned.samples.len(), input.len());
}

#[test]
fn default_band_analysis_bounds_contexts_by_parallelism() {
    let _measured = MEASURED.lock().unwrap();
    use math_rir::bands::{BandWidth, ISO_THIRD_OCTAVE_CENTERS_HZ, analyze_iso3382_bands};
    let input: Vec<f32> = (0..24000)
        .map(|n| (n as f32 * 0.11).sin() * (-(n as f32) / 12000.0).exp())
        .collect();
    let region = Region::new(GLOBAL);
    let results = analyze_iso3382_bands(
        &input,
        48000.0,
        &ISO_THIRD_OCTAVE_CENTERS_HZ,
        BandWidth::ThirdOctave,
        4,
    );
    let stats = region.change();
    assert!(!results.is_empty());
    // One context retains ~36 bytes/sample. The default entry point must
    // bound live contexts by worker parallelism, not by the 21 bands.
    let bound = rayon::current_num_threads() * input.len() * 36 + 1_048_576;
    assert!(
        stats.bytes_allocated - stats.bytes_deallocated <= bound,
        "default band analysis retained {} bytes, bound {bound}: {stats:?}",
        stats.bytes_allocated - stats.bytes_deallocated
    );
}

#[test]
fn warm_iso3382_with_workspace_performs_zero_allocations_at_480k() {
    let _measured = MEASURED.lock().unwrap();
    use math_rir::bands::BandAnalysisContext;
    use math_rir::metrics::analyze_iso3382_with_workspace;

    let input: Vec<f32> = (0..480_000)
        .map(|n| (n as f32 * 0.13).sin() * (-(n as f32) / 48_000.0).exp())
        .collect();
    let mut ctx = BandAnalysisContext::new();
    // Warm up at maximum record length.
    let warm = analyze_iso3382_with_workspace(&input, 48_000.0, &mut ctx);
    assert!(warm.c80_db.is_finite());

    for length in [480_000, 24_000, 480_000] {
        let region = Region::new(GLOBAL);
        let metrics = analyze_iso3382_with_workspace(&input[..length], 48_000.0, &mut ctx);
        assert!(metrics.c80_db.is_finite());
        let stats = region.change();
        assert_eq!(
            stats.allocations + stats.reallocations,
            0,
            "warm analyze_iso3382_with_workspace allocated at len={length}: {stats:?}"
        );
    }
}

#[test]
fn warm_early_reflection_table_with_workspace_performs_zero_allocations_at_480k() {
    let _measured = MEASURED.lock().unwrap();
    use math_rir::report::{ReflectionTableConfig, early_reflection_table_with_workspace};

    // Smooth single-pulse damped sinusoid with no discrete early reflections:
    // returned `reflections` Vec is empty, so warm calls must do zero heap allocations.
    let input: Vec<f32> = (0..480_000)
        .map(|n| (n as f32 * 0.13).sin() * (-(n as f32) / 48_000.0).exp())
        .collect();
    let cfg = ReflectionTableConfig::default();
    let mut ws = BandpassWorkspace::new();
    let warm = early_reflection_table_with_workspace(&input, 48_000.0, &cfg, &mut ws);
    assert!(warm.direct_peak > 0.0);
    assert!(warm.reflections.is_empty());

    for length in [480_000, 24_000, 480_000] {
        let region = Region::new(GLOBAL);
        let table =
            early_reflection_table_with_workspace(&input[..length], 48_000.0, &cfg, &mut ws);
        assert!(table.direct_peak > 0.0);
        assert!(table.reflections.is_empty());
        let stats = region.change();
        assert_eq!(
            stats.allocations + stats.reallocations,
            0,
            "warm early_reflection_table_with_workspace allocated at len={length}: {stats:?}"
        );
    }
}

#[test]
fn adaptive_t20_td_octaves_bounds_contexts_by_parallelism() {
    let _measured = MEASURED.lock().unwrap();
    use math_rir::bands::ISO_OCTAVE_CENTERS_HZ;
    use math_rir::metrics::{AdaptiveRtConfig, compute_adaptive_t20_td_octaves};

    let input: Vec<f32> = (0..24_000)
        .map(|n| (n as f32 * 0.11).sin() * (-(n as f32) / 12_000.0).exp())
        .collect();
    let cfg = AdaptiveRtConfig {
        t_hat_override_s: Some(0.5),
        ..AdaptiveRtConfig::default()
    };
    let region = Region::new(GLOBAL);
    let results = compute_adaptive_t20_td_octaves(&input, 48_000.0, &ISO_OCTAVE_CENTERS_HZ, &cfg);
    let stats = region.change();
    assert!(!results.is_empty());
    let bound = rayon::current_num_threads() * input.len() * 36 + 1_048_576;
    assert!(
        stats.bytes_allocated - stats.bytes_deallocated <= bound,
        "adaptive td octaves retained {} bytes, bound {bound}: {stats:?}",
        stats.bytes_allocated - stats.bytes_deallocated
    );
}
