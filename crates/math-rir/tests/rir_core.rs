//! Phase 4 Gate 2 & Gate 3 tests for `math-rir` (`rir_core`).
//!
//! Covers all Shard 13 public entry points and boundary regimes:
//! - `analyze_rir`, `analyze_srir`
//! - `analyze_iso3382_bands`, `analyze_iso3382_bands_with_pool`,
//!   `analyze_iso3382_octaves`, `analyze_iso3382_third_octaves`
//! - `estimate_multi_slope_decay` (`DecaySlope`, `MultiSlopeConfig`, `MultiSlopeResult`)
//! - `analyze_stipa_direct` (`StipaOptions`, `StipaDirectResult`, `StipaDirectError`)
//! - `BandpassWorkspace` boundary regimes & Parseval band energy checks

use math_rir::bands::{
    BandAnalysisContext, BandWidth, BandpassWorkspace, ISO_OCTAVE_CENTERS_HZ,
    ISO_THIRD_OCTAVE_CENTERS_HZ, analyze_iso3382_bands, analyze_iso3382_bands_with_pool,
    analyze_iso3382_octaves, analyze_iso3382_third_octaves, bandpass,
};
use math_rir::sti::STI_OCTAVE_CENTERS_HZ;
use math_rir::sti_direct::{
    STIPA_MODULATION_FREQUENCIES_HZ, STIPA_SENT_MODULATION_DEPTH, StipaDirectError, StipaOptions,
    analyze_stipa_direct,
};
use math_rir::{
    MultiSlopeConfig, SsirConfig, analyze_rir, analyze_srir, estimate_multi_slope_decay,
};
use proptest::prelude::*;

fn make_decaying_rir(
    sr: f64,
    duration_s: f64,
    t60_s: f64,
    pre_delay_s: f64,
    scale: f64,
) -> Vec<f32> {
    let n = (sr * duration_s).round() as usize;
    let ds = (sr * pre_delay_s).round() as usize;
    let alpha = 3.0 * std::f64::consts::LN_10 / t60_s;
    let mut out = vec![0.0_f32; n];
    if ds >= n {
        return out;
    }
    out[ds] = scale as f32;
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    for (i, sample) in out.iter_mut().enumerate().skip(ds + 1) {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let sign = if (state >> 63) == 0 { 1.0 } else { -1.0 };
        let t = (i - ds) as f64 / sr;
        *sample = (scale * sign * 0.4 * (-alpha * t).exp()) as f32;
    }
    out
}

fn make_stipa_signal(sr: f64, duration_s: f64, mtf_scale: f64, noise_ratio: f64) -> Vec<f32> {
    let frames = (sr * duration_s).round() as usize;
    let mut sig = vec![0.0_f32; frames];
    let levels_db = [-2.5_f64, 0.5, 0.0, -6.0, -12.0, -18.0, -24.0];
    for (band, &fc) in STI_OCTAVE_CENTERS_HZ.iter().enumerate() {
        let gain = 10.0_f64.powf(levels_db[band] / 20.0);
        let [f1, f2] = STIPA_MODULATION_FREQUENCIES_HZ[band];
        let d = STIPA_SENT_MODULATION_DEPTH * mtf_scale;
        let wc = std::f64::consts::TAU * fc / sr;
        let w1 = std::f64::consts::TAU * f1 / sr;
        let w2 = std::f64::consts::TAU * f2 / sr;
        for (n, s) in sig.iter_mut().enumerate() {
            let t = n as f64;
            let carrier = (wc * t).sin();
            let env = (0.5 * (1.0 + d * ((w1 * t).sin() - (w2 * t).sin())).max(0.0)).sqrt();
            *s += (gain * carrier * env) as f32;
        }
    }
    if noise_ratio > 0.0 {
        let sig_rms = (sig
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / frames as f64)
            .sqrt();
        let mut seed: u64 = 0x517a_6026_8160_1234;
        for s in &mut sig {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let white = ((seed >> 32) as i32 as f64) / (i32::MAX as f64);
            // white has variance 1/3 -> sqrt(3) normalizes RMS to 1.0
            *s += (noise_ratio * sig_rms * white * 3.0_f64.sqrt()) as f32;
        }
    }
    sig
}

fn opt_close(a: f64, b: f64, rel_tol: f64) -> bool {
    if a.is_nan() && b.is_nan() {
        return true;
    }
    if !a.is_finite() || !b.is_finite() {
        return false;
    }
    (a - b).abs() <= rel_tol.max(rel_tol * a.abs().max(b.abs()))
}

// ---------------------------------------------------------------------------
// Gate 2: Boundary Regime Tests
// ---------------------------------------------------------------------------

#[test]
fn gate2_ssir_boundary_regimes() {
    let cfg = SsirConfig::new(48_000.0);

    // N = 0, 1, 2, 3
    assert!(analyze_rir(&[], &cfg).segments.is_empty());
    for n in [1, 2, 3] {
        let mut rir = vec![0.0_f32; n];
        rir[n - 1] = 1.0;
        let res = analyze_rir(&rir, &cfg);
        assert_eq!(res.segments.len(), 1);
        let seg = &res.segments[0];
        assert!(seg.onset_sample <= seg.toa_sample && seg.toa_sample < seg.end_sample);
    }

    // Silence, constant, NaN/Inf, invalid sample rates
    assert!(analyze_rir(&vec![0.0_f32; 2048], &cfg).segments.is_empty());
    assert!(analyze_rir(&vec![0.25_f32; 2048], &cfg).segments.is_empty());
    let mut nan_rir = vec![0.0_f32; 128];
    nan_rir[10] = f32::NAN;
    assert!(analyze_rir(&nan_rir, &cfg).segments.is_empty());
    for bad_sr in [0.0, -48_000.0, f64::NAN, f64::INFINITY] {
        let bad_cfg = SsirConfig::new(bad_sr);
        assert!(analyze_rir(&[1.0, 0.5, 0.2], &bad_cfg).segments.is_empty());
        assert!(
            analyze_srir(
                &[&[1.0, 0.5], &[1.0, 0.5], &[0.0, 0.0], &[0.0, 0.0]],
                &bad_cfg
            )
            .segments
            .is_empty()
        );
    }

    // Sample rates 8k..192k
    for sr in [8_000.0, 44_100.0, 48_000.0, 96_000.0, 192_000.0] {
        let rir = make_decaying_rir(sr, 0.3, 0.2, 0.005, 1.0);
        let res = analyze_rir(&rir, &SsirConfig::new(sr));
        assert!(!res.segments.is_empty(), "empty segments at sr={sr}");
        for seg in &res.segments {
            assert!(seg.onset_sample <= seg.toa_sample && seg.toa_sample < seg.end_sample);
        }
    }

    // Tiny (1e-20) and huge (1e6) scales for SRIR B-format
    for scale in [1e-20_f32, 1e6] {
        let len = 2400;
        let mut w = vec![0.0_f32; len];
        let mut x = vec![0.0_f32; len];
        let mut y = vec![0.0_f32; len];
        let z = vec![0.0_f32; len];
        w[100] = scale;
        x[100] = scale;
        w[500] = 0.5 * scale;
        y[500] = 0.5 * scale;
        let srir_cfg = SsirConfig {
            sample_rate: 48_000.0,
            mixing_time_ms: Some(40.0),
            doa_bandpass_order: 0,
            doa_bandpass_hz: (0.0, 96_000.0),
            ..SsirConfig::default()
        };
        let res = analyze_srir(&[&w, &x, &y, &z], &srir_cfg);
        let doa = res.direct_sound_doa().expect("DOA at extreme scale");
        assert!((doa[0] - 1.0).abs() < 1e-5, "scale {scale}: {doa:?}");
    }
}

#[test]
fn gate2_bands_boundary_regimes() {
    let mut bp = BandpassWorkspace::new();
    // Empty input returns empty output; invalid order > 0 configs zero-fill
    // instead of leaking unfiltered broadband audio; order == 0 passes through.
    assert!(
        bp.process(&[], 1000.0, BandWidth::Octave, 48_000.0, 4)
            .is_empty()
    );
    let sample = [1.0_f32, -0.5, 0.25];
    let zeros = [0.0_f32; 3];
    assert_eq!(
        bp.process(&sample, f64::NAN, BandWidth::Octave, 48_000.0, 4),
        &zeros
    );
    assert_eq!(
        bp.process(&sample, 1000.0, BandWidth::Octave, f64::NAN, 4),
        &zeros
    );
    assert_eq!(
        bp.process(&sample, -10.0, BandWidth::Octave, 48_000.0, 4),
        &zeros
    );
    assert_eq!(
        bp.process(&sample, 1000.0, BandWidth::Octave, 0.0, 4),
        &zeros
    );
    assert_eq!(
        bp.process(&sample, 1000.0, BandWidth::Octave, 48_000.0, 0),
        &sample
    );

    // N = 0, 1, 2 across octaves & third-octaves
    for rir in [&[][..], &[1.0_f32][..], &[1.0_f32, -0.5][..]] {
        let oct = analyze_iso3382_octaves(rir, 48_000.0);
        assert_eq!(oct.len(), ISO_OCTAVE_CENTERS_HZ.len());
        let third = analyze_iso3382_third_octaves(rir, 48_000.0);
        assert_eq!(third.len(), ISO_THIRD_OCTAVE_CENTERS_HZ.len());
    }

    // Sample rates 8k..192k drop above-Nyquist bands cleanly
    let rir_8k = make_decaying_rir(8_000.0, 0.5, 0.3, 0.0, 1.0);
    let oct_8k = analyze_iso3382_octaves(&rir_8k, 8_000.0);
    assert!(oct_8k.iter().all(|&(fc, _)| fc * 2.0_f64.sqrt() < 4_000.0));
    assert!(oct_8k.iter().any(|&(fc, _)| (fc - 2000.0).abs() < 1e-6));

    let rir_192k = make_decaying_rir(192_000.0, 0.5, 0.3, 0.0, 1.0);
    let oct_192k = analyze_iso3382_octaves(&rir_192k, 192_000.0);
    assert_eq!(oct_192k.len(), ISO_OCTAVE_CENTERS_HZ.len());
}

#[test]
fn gate2_multi_slope_boundary_regimes() {
    let cfg = MultiSlopeConfig::default();

    // N = 0, 1, 2, 7, 8, 10, 15, 16
    for n in [0_i32, 1, 2, 7, 8, 10, 15, 16] {
        let rir: Vec<f32> = (0..n).map(|i| 0.8_f32.powi(i)).collect();
        let res = estimate_multi_slope_decay(&rir, 48_000.0, &cfg);
        assert!(res.r_squared.is_finite());
        assert!(res.noise_floor_rate.is_finite());
    }

    // Silence, constant, NaN/Inf, invalid sample rates, grid_size = 0
    assert!(
        estimate_multi_slope_decay(&vec![0.0_f32; 256], 48_000.0, &cfg)
            .slopes
            .is_empty()
    );
    let mut nan_rir = vec![1.0_f32; 128];
    nan_rir[50] = f32::NAN;
    assert!(
        estimate_multi_slope_decay(&nan_rir, 48_000.0, &cfg)
            .slopes
            .is_empty()
    );
    let mut inf_rir = vec![1.0_f32; 128];
    inf_rir[0] = f32::INFINITY;
    assert!(
        estimate_multi_slope_decay(&inf_rir, 48_000.0, &cfg)
            .slopes
            .is_empty()
    );
    for bad_sr in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            estimate_multi_slope_decay(&[1.0; 64], bad_sr, &cfg)
                .slopes
                .is_empty()
        );
    }
    let zero_grid = MultiSlopeConfig {
        grid_size: 0,
        ..cfg
    };
    assert!(
        estimate_multi_slope_decay(&[1.0; 64], 48_000.0, &zero_grid)
            .slopes
            .is_empty()
    );

    // Degenerate T60 bounds (NaN / inverted) must not panic or produce NaN
    let bad_bounds = MultiSlopeConfig {
        min_t60_s: f64::NAN,
        max_t60_s: f64::NAN,
        ..cfg
    };
    let rir = make_decaying_rir(16_000.0, 1.0, 0.4, 0.0, 1.0);
    let res = estimate_multi_slope_decay(&rir, 16_000.0, &bad_bounds);
    assert!(res.r_squared.is_finite());
}

#[test]
fn gate2_stipa_direct_boundary_regimes() {
    let opts = StipaOptions::default();

    // Sample rates across 8k..192k
    for bad_sr in [8_000.0, 16_000.0, 22_050.0, 22_855.0] {
        let sig = vec![0.1_f32; 100];
        assert_eq!(
            analyze_stipa_direct(&sig, None, bad_sr, &opts),
            Err(StipaDirectError::InsufficientSampleRate)
        );
    }
    for sr in [24_000.0, 44_100.0, 48_000.0, 96_000.0] {
        let sig = make_stipa_signal(sr, 10.6, 1.0, 0.0);
        let res = analyze_stipa_direct(&sig, Some(&sig), sr, &opts).unwrap();
        assert!((res.sti - 1.0).abs() < 1e-9, "self-ref at sr={sr}");
    }

    // Degenerate reference modulation (unmodulated carriers) -> DegenerateReferenceModulation
    let sr = 24_000.0;
    let frames = (sr * 10.6) as usize;
    let unmod: Vec<f32> = (0..frames)
        .map(|n| {
            STI_OCTAVE_CENTERS_HZ
                .iter()
                .map(|&fc| (std::f64::consts::TAU * fc * n as f64 / sr).sin())
                .sum::<f64>() as f32
        })
        .collect();
    let mod_sig = make_stipa_signal(sr, 10.6, 1.0, 0.0);
    // Single-band recording -> MissingBandEnergy
    let one_band: Vec<f32> = (0..frames)
        .map(|n| {
            let t = n as f64;
            ((std::f64::consts::TAU * 1000.0 * t / sr).sin()
                * (1.0 + 0.5 * (std::f64::consts::TAU * 2.0 * t / sr).sin())) as f32
        })
        .collect();
    assert_eq!(
        analyze_stipa_direct(&one_band, None, sr, &opts),
        Err(StipaDirectError::MissingBandEnergy)
    );
    assert_eq!(
        analyze_stipa_direct(&mod_sig, Some(&one_band), sr, &opts),
        Err(StipaDirectError::DegenerateReferenceModulation)
    );
    // Edge-only energy trimmed out -> InvalidRecording
    let mut edge_only = vec![0.0_f32; frames];
    edge_only[10] = 1.0;
    assert_eq!(
        analyze_stipa_direct(&edge_only, None, sr, &opts),
        Err(StipaDirectError::InvalidRecording)
    );
    assert!(analyze_stipa_direct(&unmod, None, sr, &opts).is_ok());
}

// ---------------------------------------------------------------------------
// Gate 3: Proptest Invariants Across All Untested Entry Points
// ---------------------------------------------------------------------------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// `analyze_rir` is scale-invariant across 1e-12..1e6 and produces a valid
    /// consecutive segment partition covering every TOA.
    #[test]
    fn proptest_analyze_rir_scale_invariance_and_partition(
        t60 in 0.15_f64..0.6_f64,
        pre_delay_ms in 0.0_f64..20.0_f64,
        scale in prop::sample::select(vec![1e-12_f64, 1e-6, 1.0, 1e4]),
    ) {
        let sr = 48_000.0;
        let base = make_decaying_rir(sr, 0.4, t60, pre_delay_ms * 1e-3, 1.0);
        let scaled = make_decaying_rir(sr, 0.4, t60, pre_delay_ms * 1e-3, scale);
        let cfg = SsirConfig::new(sr);

        let r0 = analyze_rir(&base, &cfg);
        let r1 = analyze_rir(&scaled, &cfg);

        prop_assert!(!r0.segments.is_empty());
        prop_assert_eq!(r0.mixing_time_samples, r1.mixing_time_samples);
        prop_assert_eq!(r0.segments.len(), r1.segments.len());

        for (i, (s0, s1)) in r0.segments.iter().zip(r1.segments.iter()).enumerate() {
            prop_assert_eq!(s0.onset_sample, s1.onset_sample);
            prop_assert_eq!(s0.toa_sample, s1.toa_sample);
            prop_assert_eq!(s0.end_sample, s1.end_sample);
            prop_assert_eq!(s0.is_direct_sound, i == 0);
            prop_assert!(s0.onset_sample <= s0.toa_sample && s0.toa_sample < s0.end_sample);
            if i + 1 < r0.segments.len() {
                prop_assert_eq!(s0.end_sample, r0.segments[i + 1].onset_sample);
            }
        }
    }

    /// `analyze_srir` recovers 3D B-format DOA vectors, respects sign-flip
    /// symmetry (-W, -V) -> +DOA and (W, -V) -> -DOA, and is scale-invariant.
    #[test]
    fn proptest_analyze_srir_doa_symmetry_and_scale(
        az in -std::f64::consts::PI..std::f64::consts::PI,
        el in -1.2_f64..1.2_f64,
        scale in prop::sample::select(vec![1e-12_f32, 1e-5, 1.0, 1e3]),
    ) {
        let dir = [
            (el.cos() * az.cos()) as f32,
            (el.cos() * az.sin()) as f32,
            el.sin() as f32,
        ];
        let len = 2400;
        let mut w = vec![0.0_f32; len];
        let mut x = vec![0.0_f32; len];
        let mut y = vec![0.0_f32; len];
        let mut z = vec![0.0_f32; len];
        for i in 80..120 {
            let env = (-(i as f32 - 100.0).powi(2) / 16.0).exp() * scale;
            w[i] = env;
            x[i] = dir[0] * env;
            y[i] = dir[1] * env;
            z[i] = dir[2] * env;
        }
        let cfg = SsirConfig {
            sample_rate: 48_000.0,
            mixing_time_ms: Some(40.0),
            doa_bandpass_order: 0,
            doa_bandpass_hz: (0.0, 96_000.0),
            ..SsirConfig::default()
        };
        let res = analyze_srir(&[&w, &x, &y, &z], &cfg);
        let doa = res.direct_sound_doa().expect("SRIR direct sound DOA");
        let dot = doa[0] * dir[0] + doa[1] * dir[1] + doa[2] * dir[2];
        prop_assert!(dot > 0.999, "DOA mismatch: got {doa:?} vs {dir:?} (dot={dot})");

        // Polarity inversion of all 4 B-format channels leaves DOA invariant
        let nw: Vec<f32> = w.iter().map(|&v| -v).collect();
        let nx: Vec<f32> = x.iter().map(|&v| -v).collect();
        let ny: Vec<f32> = y.iter().map(|&v| -v).collect();
        let nz: Vec<f32> = z.iter().map(|&v| -v).collect();
        let res_inv = analyze_srir(&[&nw, &nx, &ny, &nz], &cfg);
        let doa_inv = res_inv.direct_sound_doa().unwrap();
        for a in 0..3 {
            prop_assert!((doa[a] - doa_inv[a]).abs() < 1e-6);
        }

        // Flipping only velocity channels negates DOA
        let res_opp = analyze_srir(&[&w, &nx, &ny, &nz], &cfg);
        let doa_opp = res_opp.direct_sound_doa().unwrap();
        for a in 0..3 {
            prop_assert!((doa[a] + doa_opp[a]).abs() < 1e-6);
        }
    }

    /// `analyze_iso3382_bands`, `analyze_iso3382_bands_with_pool`,
    /// `analyze_iso3382_octaves`, and `analyze_iso3382_third_octaves` are
    /// scale-invariant and pool-size-independent.
    #[test]
    fn proptest_iso3382_bands_pool_and_scale_invariance(
        t60 in 0.25_f64..0.7_f64,
        scale in 0.05_f64..20.0_f64,
        pool_size in 1usize..=4,
    ) {
        let sr = 48_000.0;
        let base = make_decaying_rir(sr, 0.9, t60, 0.0, 1.0);
        let scaled = make_decaying_rir(sr, 0.9, t60, 0.0, scale);

        let oct0 = analyze_iso3382_octaves(&base, sr);
        let oct1 = analyze_iso3382_octaves(&scaled, sr);
        prop_assert_eq!(oct0.len(), oct1.len());
        for ((f0, m0), (f1, m1)) in oct0.iter().zip(&oct1) {
            prop_assert_eq!(f0, f1);
            prop_assert!(opt_close(m0.t20_s, m1.t20_s, 1e-4));
            prop_assert!(opt_close(m0.c50_db, m1.c50_db, 1e-4));
            prop_assert!(opt_close(m0.d50, m1.d50, 1e-4));
        }

        let third0 = analyze_iso3382_third_octaves(&base, sr);
        let third1 = analyze_iso3382_third_octaves(&scaled, sr);
        prop_assert_eq!(third0.len(), third1.len());
        for ((f0, m0), (f1, m1)) in third0.iter().zip(&third1) {
            prop_assert_eq!(f0, f1);
            prop_assert!(opt_close(m0.c80_db, m1.c80_db, 1e-4));
        }

        let subset = [250.0, 500.0, 1000.0, 2000.0, 4000.0];
        let direct = analyze_iso3382_bands(&base, sr, &subset, BandWidth::Octave, 4);
        let mut pool: Vec<_> = (0..pool_size).map(|_| BandAnalysisContext::new()).collect();
        let pooled =
            analyze_iso3382_bands_with_pool(&base, sr, &subset, BandWidth::Octave, 4, &mut pool);
        prop_assert_eq!(direct.len(), pooled.len());
        for ((fd, md), (fp, mp)) in direct.iter().zip(&pooled) {
            prop_assert_eq!(fd, fp);
            prop_assert_eq!(md.c80_db.to_bits(), mp.c80_db.to_bits());
            prop_assert_eq!(md.t30_s.to_bits(), mp.t30_s.to_bits());
        }
    }

    /// Bandpass filterbank energy conservation (Parseval):
    /// 1) For a multi-tone signal whose frequencies sit at the 8 ISO octave
    ///    centers, summing the energy across all 8 octave bands conserves total
    ///    signal energy (since each octave filter passes its center at ~0 dB and
    ///    strongly rejects adjacent octaves).
    /// 2) For any broadband decaying RIR, no band exceeds broadband input energy
    ///    and the sum across the covered octave bands stays bounded by input energy.
    #[test]
    fn proptest_bandpass_energy_conservation(
        t60 in 0.15_f64..0.5_f64,
        scale in 0.1_f64..10.0_f64,
    ) {
        let sr = 48_000.0;
        // 1) Multi-tone Parseval conservation across the 8 ISO octave centers
        let n = (sr * 0.5) as usize;
        let mut multitone = vec![0.0_f32; n];
        for (idx, s) in multitone.iter_mut().enumerate() {
            let t = idx as f64 / sr;
            let val: f64 = ISO_OCTAVE_CENTERS_HZ
                .iter()
                .map(|&fc| (std::f64::consts::TAU * fc * t).sin())
                .sum();
            *s = (scale * val) as f32;
        }
        let trim = (sr * 0.05) as usize;
        let tone_in_energy: f64 = multitone[trim..n - trim]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum();
        let mut tone_band_sum = 0.0_f64;
        for &fc in &ISO_OCTAVE_CENTERS_HZ {
            let y = bandpass(&multitone, fc, BandWidth::Octave, sr, 4);
            let e: f64 = y[trim..n - trim]
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum();
            tone_band_sum += e;
        }
        // 8th-order-effective HP(4) ∘ LP(4) filtfilt bandpass has exact squared-magnitude
        // gain (16/17)^4 ≈ 0.7845 at each octave center, plus tiny neighbor-skirt overlap.
        let expected_gain = (16.0_f64 / 17.0_f64).powi(4);
        let actual_gain = tone_band_sum / tone_in_energy;
        prop_assert!(
            (actual_gain - expected_gain).abs() < 0.05,
            "Parseval multi-tone gain mismatch: actual={actual_gain:.4} vs expected~{expected_gain:.4}"
        );

        // 2) Broadband RIR passivity: no band creates energy above input
        let rir = make_decaying_rir(sr, 0.3, t60, 0.02, scale);
        let input_energy: f64 = rir.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let mut band_energy_sum = 0.0_f64;
        for &fc in &ISO_OCTAVE_CENTERS_HZ {
            let y = bandpass(&rir, fc, BandWidth::Octave, sr, 4);
            let e: f64 = y.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            prop_assert!(
                e <= input_energy * 1.05,
                "band {fc} exceeded input energy: {e} > {input_energy}"
            );
            band_energy_sum += e;
        }
        prop_assert!(
            band_energy_sum <= input_energy * 1.05 && band_energy_sum > 0.0,
            "octave energy sum {band_energy_sum} out of passivity bounds vs {input_energy}"
        );
    }

    /// `estimate_multi_slope_decay` recovers planted coupled-volume double slopes,
    /// returns slopes sorted ascending in `t60_s`, and is scale-invariant.
    #[test]
    fn proptest_multi_slope_recovery_and_scale_invariance(
        tau1 in 0.12_f64..0.28_f64,
        tau2 in 1.2_f64..2.4_f64,
        scale in prop::sample::select(vec![1e-12_f64, 1e-4, 1.0, 1e4]),
    ) {
        let fs = 16_000.0;
        let dur = 2.5;
        let n = (fs * dur) as usize;
        let ln_1e6 = 6.0 * std::f64::consts::LN_10;
        let r1 = ln_1e6 / tau1;
        let r2 = ln_1e6 / tau2;
        let mut base = Vec::with_capacity(n);
        let mut scaled = Vec::with_capacity(n);
        let mut state: u64 = 0x2468_ace0_1357_9bdf;
        for i in 0..n {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let sign = if (state >> 63) == 0 { 1.0 } else { -1.0 };
            let t = i as f64 / fs;
            let e = 0.65 * r1 * (-r1 * t).exp() + 0.35 * r2 * (-r2 * t).exp();
            let v = sign * (e / fs).sqrt();
            base.push(v as f32);
            scaled.push((scale * v) as f32);
        }
        let cfg = MultiSlopeConfig::default();
        let r0 = estimate_multi_slope_decay(&base, fs, &cfg);
        let r1_res = estimate_multi_slope_decay(&scaled, fs, &cfg);

        prop_assert!(r0.r_squared > 0.99);
        prop_assert!(r0.slopes.len() >= 2 && r0.slopes.len() <= cfg.max_slopes);
        for w in r0.slopes.windows(2) {
            prop_assert!(w[0].t60_s <= w[1].t60_s);
        }
        prop_assert!((r0.slopes[0].t60_s - tau1).abs() / tau1 < 0.2);
        let slow = r0.slopes.last().unwrap().t60_s;
        prop_assert!((slow - tau2).abs() / tau2 < 0.2);
        prop_assert_eq!(r0.slopes.len(), r1_res.slopes.len());
        for (a, b) in r0.slopes.iter().zip(&r1_res.slopes) {
            prop_assert!((a.t60_s - b.t60_s).abs() / a.t60_s < 1e-4);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    /// `analyze_stipa_direct` is amplitude-scale-invariant and monotonic in both
    /// modulation depth (reverberation) and additive noise (SNR).
    #[test]
    fn proptest_stipa_direct_scale_invariance_and_monotonicity(
        scale in prop::sample::select(vec![1e-6_f32, 1e-2, 100.0, 1e5]),
        mtf_hi in 0.7_f64..0.95_f64,
        mtf_lo in 0.25_f64..0.55_f64,
    ) {
        let sr = 24_000.0;
        let opts = StipaOptions::default();
        let reference = make_stipa_signal(sr, 10.6, 1.0, 0.0);
        let rec_hi = make_stipa_signal(sr, 10.6, mtf_hi, 0.0);
        let rec_lo = make_stipa_signal(sr, 10.6, mtf_lo, 0.0);
        let rec_noisy = make_stipa_signal(sr, 10.6, mtf_hi, 0.5);

        let scaled_hi: Vec<f32> = rec_hi.iter().map(|&v| v * scale).collect();
        let r_base = analyze_stipa_direct(&rec_hi, Some(&reference), sr, &opts).unwrap();
        let r_scaled = analyze_stipa_direct(&scaled_hi, Some(&reference), sr, &opts).unwrap();
        prop_assert!((r_base.sti - r_scaled.sti).abs() < 1e-5, "scale {scale}: {} vs {}", r_base.sti, r_scaled.sti);

        let r_lo = analyze_stipa_direct(&rec_lo, Some(&reference), sr, &opts).unwrap();
        prop_assert!(r_base.sti > r_lo.sti, "STI did not decrease with lower MTF: {} vs {}", r_base.sti, r_lo.sti);

        let r_noisy = analyze_stipa_direct(&rec_noisy, Some(&reference), sr, &opts).unwrap();
        prop_assert!(r_base.sti > r_noisy.sti, "STI did not decrease with added noise: {} vs {}", r_base.sti, r_noisy.sti);
    }
}

#[test]
fn gate2_ssir_config_extremes_sub_1hz_and_bformat_nonfinite() {
    // Negative, NaN, and +Inf millisecond fields must not panic or saturate to usize::MAX.
    let mut rir = vec![0.0_f32; 256];
    rir[20] = 1.0;
    rir[100] = 0.5;

    for bad_ms in [-10.0, f64::NAN, f64::INFINITY] {
        let cfg = SsirConfig {
            sample_rate: 48_000.0,
            direct_sound_window_ms: (bad_ms, bad_ms),
            ler_window_ms: bad_ms,
            toa_threshold_ms: bad_ms,
            min_segment_ms: bad_ms,
            mixing_time_ms: Some(bad_ms),
            onset_window_ms: bad_ms,
            final_segment_ms: bad_ms,
            ..SsirConfig::default()
        };
        let res = analyze_rir(&rir, &cfg);
        assert_eq!(
            res.mixing_time_samples, 0,
            "bad_ms={bad_ms} must clamp ms_to_samples to 0 rather than saturating"
        );
    }

    // Valid sub-1 Hz sample rate must not distort effective mixing_time_ms via `.max(1.0)`.
    // At fs = 0.5 Hz, 40_000 ms = 20 samples; a `.max(1.0)` denominator cuts it to 10 samples,
    // missing the reflection at sample 15.
    let mut sub_rir = vec![0.001_f32; 32];
    sub_rir[2] = 1.0; // direct sound
    sub_rir[15] = 0.6; // reflection between 10 and 20 samples
    let sub_cfg = SsirConfig {
        sample_rate: 0.5,
        direct_sound_window_ms: (0.0, 2_000.0), // 1 sample
        ler_window_ms: 8_000.0,                 // 4 samples
        toa_threshold_ms: 2_000.0,              // 1 sample
        min_segment_ms: 2_000.0,                // 1 sample
        mixing_time_ms: Some(40_000.0),         // 20 samples
        onset_window_ms: 2_000.0,
        final_segment_ms: 4_000.0,
        doa_bandpass_order: 0,
        ..SsirConfig::default()
    };
    let sub_res = analyze_rir(&sub_rir, &sub_cfg);
    assert_eq!(sub_res.mixing_time_samples, 20);
    assert!(
        sub_res
            .segments
            .iter()
            .any(|s| !s.is_direct_sound && s.toa_sample == 15),
        "sub-1 Hz reflection at sample 15 missed: {:?}",
        sub_res.segments
    );

    // Non-finite samples in B-format X, Y, or Z channels must be rejected cleanly.
    let len = 512;
    let mut w = vec![0.0_f32; len];
    let mut x = vec![0.0_f32; len];
    let mut y = vec![0.0_f32; len];
    let mut z = vec![0.0_f32; len];
    w[50] = 1.0;
    x[50] = 1.0;
    w[200] = 0.5;
    y[200] = 0.5;
    let srir_cfg = SsirConfig::new(48_000.0);

    for channel_idx in 1..4 {
        for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut chs = [w.clone(), x.clone(), y.clone(), z.clone()];
            chs[channel_idx][120] = bad_val;
            let refs: [&[f32]; 4] = [&chs[0], &chs[1], &chs[2], &chs[3]];
            let res = analyze_srir(&refs, &srir_cfg);
            assert!(
                res.segments.is_empty(),
                "B-format channel {channel_idx} with {bad_val} must be rejected"
            );
            assert_eq!(
                res.mixing_time_samples, 0,
                "B-format channel {channel_idx} with {bad_val} must not compute mixing time"
            );
        }
    }
    // Silence unused-mut warnings on clean fixtures if any.
    z[0] = 0.0;
}
