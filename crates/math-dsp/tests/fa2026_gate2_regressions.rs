//! Gate 2 empirical boundary & allocation regression tests for FA2026 / ECMA-418-2 kernels.

use std::f64::consts::PI;

use math_audio_dsp::psychoacoustics::{CalibrationRef, EarFieldMode, Ecma418Analyzer};
use math_audio_dsp::velvet::{
    DEFAULT_VELVET_PULSES, MAX_NVN_SPECTRAL_DEVIATION_DB, MAX_PAIRWISE_CORRELATION,
    SpatializedVelvetNoise,
};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region};

#[global_allocator]
static GLOBAL: &stats_alloc::StatsAlloc<std::alloc::System> = &INSTRUMENTED_SYSTEM;

static ALLOC_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn am_tone(fc_hz: f64, fmod_hz: f64, mod_depth: f64, n_samples: usize, fs_hz: f64) -> Vec<f64> {
    (0..n_samples)
        .map(|i| {
            let t = i as f64 / fs_hz;
            let env = 1.0 + mod_depth * (2.0 * PI * fmod_hz * t).cos();
            env * (2.0 * PI * fc_hz * t).sin()
        })
        .collect()
}

#[test]
fn ecma418_prepared_analyzer_performs_zero_inner_loop_allocations() {
    let _guard = ALLOC_LOCK.lock().expect("alloc lock");

    for &(fs, long_len, short_len) in &[
        (48_000.0_f64, 72_000_usize, 24_000_usize),
        (96_000.0_f64, 144_000_usize, 48_000_usize),
        (44_100.0_f64, 66_150_usize, 22_050_usize),
    ] {
        let long_sig = am_tone(1_000.0, 70.0, 1.0, long_len, fs);
        let short_sig = am_tone(1_000.0, 70.0, 1.0, short_len, fs);

        let mut analyzer =
            Ecma418Analyzer::new(fs, EarFieldMode::FreeField).expect("valid sample rate");
        analyzer.prepare(long_sig.len());

        // Warm up once at full prepared size so any lazy FFT plan state is populated.
        let _ = analyzer
            .analyze(&long_sig, CalibrationRef::NormalizeSignalToSplDb(60.0))
            .expect("warmup analyze");

        // Same-length call must perform zero heap allocations.
        let region_same = Region::new(GLOBAL);
        let res_same = analyzer
            .analyze(&long_sig, CalibrationRef::NormalizeSignalToSplDb(60.0))
            .expect("same-len analyze");
        let stats_same = region_same.change();
        assert!(res_same.roughness_r90_asper.is_finite());
        assert_eq!(
            stats_same.allocations + stats_same.reallocations,
            0,
            "fs={fs}: Ecma418Analyzer::analyze(same_len) allocated after prepare(): {stats_same:?}"
        );

        // Shorter buffer (<= prepared capacity) must also perform zero heap allocations.
        let region_short = Region::new(GLOBAL);
        let res_short = analyzer
            .analyze(&short_sig, CalibrationRef::NormalizeSignalToSplDb(60.0))
            .expect("short-len analyze");
        let stats_short = region_short.change();
        assert!(res_short.roughness_r90_asper.is_finite());
        assert_eq!(
            stats_short.allocations + stats_short.reallocations,
            0,
            "fs={fs}: Ecma418Analyzer::analyze(shorter_len) allocated after prepare(): {stats_short:?}"
        );
    }
}

#[test]
fn velvet_nvn_bank_eight_channel_meets_correlation_and_flatness_across_seeds() {
    // Hold ALLOC_LOCK because stats_alloc instruments the whole process.
    let _guard = ALLOC_LOCK.lock().expect("alloc lock");

    for seed in [0_u64, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 42, 95, 123] {
        let bank =
            SpatializedVelvetNoise::design_nvn_bank(8, DEFAULT_VELVET_PULSES, 48_000.0, seed);
        let l_db = bank.spectral_deviation_db();
        let max_rho = bank.max_pairwise_cross_correlation();
        assert!(
            l_db <= MAX_NVN_SPECTRAL_DEVIATION_DB,
            "seed={seed}: NVN bank spectral deviation {l_db:.4} dB > {MAX_NVN_SPECTRAL_DEVIATION_DB} dB"
        );
        assert!(
            max_rho <= MAX_PAIRWISE_CORRELATION,
            "seed={seed}: NVN bank max |rho(tau)| = {max_rho:.4} > {MAX_PAIRWISE_CORRELATION}"
        );
    }
}
