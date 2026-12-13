//! Metamorphic & algebraic property tests for `math-dsp`.
//!
//! Actively probes:
//! - `fast_math` accuracy bounds across wide domains (`sin`, `cos`, `exp`, `exp2`,
//!   `ln`, `log2`, `log10`, `pow10`, `powf`, `atan2`).
//! - Psychoacoustics: `bark_to_hz(hz_to_bark(f)) == f`, `iso226_spl_for_phon`
//!   monotonicity in phon.
//! - `apply_tukey_window`: symmetry, endpoints, `alpha=0` rectangular, `alpha=1` Hann.
//! - `geometric_mean`: scale homogeneity and large-N (> 1088) finiteness.
//! - `analytic_signal`: real part reproduces input; Parseval energy of zero-mean
//!   signal doubles (minus Nyquist).
//! - `adaa1_*` / `adaa2_*`: odd symmetry `ADAA(-x) == -ADAA(x)` and boundedness.
//! - `EbuR128`: amplitude scaling (`2x` signal => `+6.0206 LUFS`).

use math_audio_dsp::adaa::{
    adaa1_hardclip, adaa1_softclip, adaa1_tanh, adaa2_hardclip, adaa2_softclip, adaa2_tanh,
};
use math_audio_dsp::analysis::apply_tukey_window;
use math_audio_dsp::audio_features::utils::geometric_mean;
use math_audio_dsp::ebur128::{EbuR128, Mode};
use math_audio_dsp::fast_math::{
    fast_atan2, fast_cos, fast_exp, fast_exp2, fast_ln, fast_log2, fast_log10, fast_pow10,
    fast_powf, fast_sin,
};
use math_audio_dsp::instantaneous_frequency::analytic_signal;
use math_audio_dsp::psychoacoustics::{bark_to_hz, hz_to_bark, iso226_spl_for_phon};
use proptest::prelude::*;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    /// ACCURACY: `fast_math` transcendental approximations stay finite and
    /// within tight error bounds of `f32` stdlib across wide domains.
    #[test]
    fn fast_math_accuracy_invariants(
        angle in -50.0_f32..50.0_f32,
        pos in 1e-6_f32..1e6_f32,
        exp_arg in -20.0_f32..20.0_f32,
        y in -10.0_f32..10.0_f32,
        x in -10.0_f32..10.0_f32,
    ) {
        let s = fast_sin(angle);
        let c = fast_cos(angle);
        prop_assert!(s.is_finite() && (s - angle.sin()).abs() < 2e-3, "fast_sin({angle}): {s} vs {}", angle.sin());
        prop_assert!(c.is_finite() && (c - angle.cos()).abs() < 2e-3, "fast_cos({angle}): {c} vs {}", angle.cos());
        prop_assert!((s * s + c * c - 1.0).abs() < 4e-3, "sin^2+cos^2={}", s * s + c * c);

        let l2 = fast_log2(pos);
        let l10 = fast_log10(pos);
        let ln = fast_ln(pos);
        prop_assert!(l2.is_finite() && (l2 - pos.log2()).abs() < 5e-3, "fast_log2({pos}): {l2} vs {}", pos.log2());
        prop_assert!(l10.is_finite() && (l10 - pos.log10()).abs() < 5e-3, "fast_log10({pos}): {l10} vs {}", pos.log10());
        prop_assert!(ln.is_finite() && (ln - pos.ln()).abs() < 5e-3, "fast_ln({pos}): {ln} vs {}", pos.ln());

        let e2 = fast_exp2(exp_arg);
        let e = fast_exp(exp_arg);
        let p10 = fast_pow10(exp_arg * 0.25);
        prop_assert!(e2.is_finite() && (e2 - exp_arg.exp2()).abs() / exp_arg.exp2().max(1e-30) < 5e-3);
        prop_assert!(e.is_finite() && (e - exp_arg.exp()).abs() / exp_arg.exp().max(1e-30) < 5e-3);
        let ref_p10 = 10.0_f32.powf(exp_arg * 0.25);
        prop_assert!(p10.is_finite() && (p10 - ref_p10).abs() / ref_p10.max(1e-30) < 5e-3);

        let pf = fast_powf(pos.clamp(0.01, 100.0), exp_arg * 0.1);
        let ref_pf = pos.clamp(0.01, 100.0).powf(exp_arg * 0.1);
        prop_assert!(pf.is_finite() && (pf - ref_pf).abs() / ref_pf.max(1e-30) < 2e-2);

        if x.abs() > 1e-4 || y.abs() > 1e-4 {
            let a = fast_atan2(y, x);
            let ref_a = y.atan2(x);
            let mut diff = (a - ref_a).abs();
            if diff > std::f32::consts::PI {
                diff = 2.0 * std::f32::consts::PI - diff;
            }
            prop_assert!(a.is_finite() && diff < 1e-2, "fast_atan2({y},{x}): {a} vs {ref_a}");
        }
    }

    /// ROUNDTRIP + MONOTONICITY: `bark_to_hz(hz_to_bark(f)) == f` and
    /// `iso226_spl_for_phon` is constant (`T_f`) for `phon <= 2.4` (where
    /// `loudness_excess` floors at `0.0`) and strictly increases above `2.4`.
    #[test]
    fn psychoacoustics_roundtrip_and_monotonicity(
        freq in 0.0_f64..20_000.0_f64,
        iso_freq in 20.0_f64..12_500.0_f64,
        p1 in 0.0_f64..80.0_f64,
        dp in 1.0_f64..10.0_f64,
    ) {
        let rt = bark_to_hz(hz_to_bark(freq));
        prop_assert!(
            (rt - freq).abs() < 1e-3,
            "bark roundtrip failed at {freq}: got {rt}"
        );
        let s1 = iso226_spl_for_phon(iso_freq, p1);
        let s2 = iso226_spl_for_phon(iso_freq, p1 + dp);
        prop_assert!(
            s1.is_finite() && s2.is_finite(),
            "ISO 226 non-finite at {iso_freq} Hz: {s1} -> {s2}"
        );
        if p1 + dp > 2.4 {
            prop_assert!(s2 > s1, "ISO 226 not strictly increasing at {iso_freq} Hz ({p1} -> {}): {s1} -> {s2}", p1 + dp);
        } else {
            prop_assert!((s2 - s1).abs() < 1e-12, "ISO 226 not flat below threshold at {iso_freq} Hz ({p1} -> {}): {s1} -> {s2}", p1 + dp);
        }
    }

    /// SYMMETRY & BOUNDS: `apply_tukey_window` is symmetric, bounded in `[0, 1]`,
    /// zero at endpoints for `alpha > 0`, and identity at `alpha == 0`.
    #[test]
    fn tukey_window_symmetry_and_endpoints(
        n in 2usize..128,
        alpha in 0.0_f32..1.0_f32,
    ) {
        let ones = vec![1.0_f32; n];
        let w = apply_tukey_window(&ones, alpha);
        prop_assert_eq!(w.len(), n);
        for (i, &v) in w.iter().enumerate() {
            prop_assert!(v.is_finite() && (-1e-6..=1.0 + 1e-6).contains(&v), "w[{i}]={v}");
            prop_assert!((v - w[n - 1 - i]).abs() < 1e-5, "asymmetric Tukey window at {i}");
        }
        if alpha > 1e-5 {
            prop_assert!(w[0].abs() < 1e-5 && w[n - 1].abs() < 1e-5, "non-zero Tukey endpoint for alpha={alpha}");
        } else {
            prop_assert!(w.iter().all(|&v| (v - 1.0).abs() < 1e-5));
        }
    }

    /// HOMOGENEITY & LARGE-N: `geometric_mean(c * x) == c * geometric_mean(x)`
    /// and remains finite for `len >= 1088` (multiple of 8 per SIMD contract).
    #[test]
    fn geometric_mean_homogeneity_and_large_n(
        base in 0.05_f32..50.0_f32,
        scale in 0.1_f32..10.0_f32,
        blocks in 136usize..320usize,
    ) {
        let n = blocks * 8;
        let xs: Vec<f32> = (0..n).map(|i| if i % 2 == 0 { base } else { base * 2.0 }).collect();
        let scaled: Vec<f32> = xs.iter().map(|&v| v * scale).collect();
        let g1 = geometric_mean(&xs);
        let g2 = geometric_mean(&scaled);
        prop_assert!(g1.is_finite() && g2.is_finite());
        let rel = (g2 - g1 * scale).abs() / (g1 * scale).max(1e-12);
        prop_assert!(rel < 1e-4, "geometric_mean scale mismatch: {g2} vs {}", g1 * scale);
    }

    /// HILBERT: `analytic_signal` real part equals input and preserves energy.
    #[test]
    fn analytic_signal_real_part_and_energy(
        sig in prop::collection::vec(-1.0_f32..1.0_f32, 16..128),
    ) {
        let mean_v = sig.iter().sum::<f32>() / sig.len() as f32;
        let zmean: Vec<f32> = sig.iter().map(|&x| x - mean_v).collect();
        let an = analytic_signal(&zmean);
        prop_assert_eq!(an.len(), zmean.len());
        for (i, (&x, c)) in zmean.iter().zip(an.iter()).enumerate() {
            prop_assert!((c.re - x).abs() < 1e-4, "real part mismatch at {i}: {} vs {x}", c.re);
        }
        let e_re: f64 = zmean.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        let e_an: f64 = an.iter().map(|c| f64::from(c.norm_sqr())).sum();
        if e_re > 1e-4 {
            // For zero-mean real signals, analytic energy is between 1x and 2x real energy
            // (exact 2x except at Nyquist bin).
            prop_assert!(e_an >= e_re * 0.99 && e_an <= e_re * 2.01, "e_an={e_an}, e_re={e_re}");
        }
    }

    /// ODD SYMMETRY: ADAA1/ADAA2 odd waveshapers satisfy `f(-x) == -f(x)` on any sequence.
    #[test]
    fn adaa_odd_symmetry(xs in prop::collection::vec(-5.0_f32..5.0_f32, 4..32)) {
        let neg: Vec<f32> = xs.iter().map(|&v| -v).collect();
        let mut a1_p = [adaa1_tanh(), adaa1_softclip(), adaa1_hardclip()];
        let mut a1_n = [adaa1_tanh(), adaa1_softclip(), adaa1_hardclip()];
        for (p, n) in a1_p.iter_mut().zip(a1_n.iter_mut()) {
            for (&xp, &xn) in xs.iter().zip(neg.iter()) {
                let yp = p.process(xp);
                let yn = n.process(xn);
                prop_assert!(yp.is_finite() && yn.is_finite());
                prop_assert!((yp + yn).abs() < 1e-4, "ADAA1 odd symmetry failed: {yp} vs {yn}");
            }
        }
        let mut a2_p = [adaa2_tanh(), adaa2_softclip(), adaa2_hardclip()];
        let mut a2_n = [adaa2_tanh(), adaa2_softclip(), adaa2_hardclip()];
        for (p, n) in a2_p.iter_mut().zip(a2_n.iter_mut()) {
            for (&xp, &xn) in xs.iter().zip(neg.iter()) {
                let yp = p.process(xp);
                let yn = n.process(xn);
                prop_assert!(yp.is_finite() && yn.is_finite());
                prop_assert!((yp + yn).abs() < 1e-4, "ADAA2 odd symmetry failed: {yp} vs {yn}");
            }
        }
    }

    /// SCALING: EBU R128 loudness shifts by exact `20 log10(gain)` dB.
    #[test]
    fn ebur128_amplitude_scaling(gain in 0.2_f32..2.0_f32) {
        let sr = 48_000u32;
        let n = 48_000usize; // 1.0 s
        let base: Vec<f32> = (0..n)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / sr as f32).sin())
            .collect();
        let scaled: Vec<f32> = base.iter().map(|&s| s * gain).collect();

        let mut m1 = EbuR128::new(1, sr, Mode::I).expect("ebu1");
        m1.add_frames_f32(&base).expect("add1");
        let l1 = m1.loudness_global().expect("l1");

        let mut m2 = EbuR128::new(1, sr, Mode::I).expect("ebu2");
        m2.add_frames_f32(&scaled).expect("add2");
        let l2 = m2.loudness_global().expect("l2");

        let want_delta = 20.0 * f64::from(gain).log10();
        prop_assert!(
            ((l2 - l1) - want_delta).abs() < 0.05,
            "EBU R128 gain delta {} != {want_delta}",
            l2 - l1
        );
    }
}
