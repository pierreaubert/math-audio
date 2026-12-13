//! Metamorphic & algebraic property tests for `math-iir-fir`.
//!
//! Actively probes:
//! - `Lr4Crossover` and `Lr8Crossover` sum-to-allpass unity magnitude (`|H_lp + H_hp| == 1`).
//! - `filtfilt` time-reversal symmetry: `filtfilt(rev(x)) == rev(filtfilt(x))`.
//! - `peq_loudness_gain` exact flat broadband gain inversion (`-G`).
//! - `bw2q(q2bw(q)) == q` exact roundtrip.
//! - `unwrap_phase` continuity (`|delta| <= pi`) and mod-2pi equivalence.
//! - `Biquad` streamed impulse DTFT matches `complex_response` across all types.

use math_audio_iir_fir::filtfilt::{filtfilt, peq_to_coefficients};
use math_audio_iir_fir::{
    Biquad, BiquadFilterType, Lr4Crossover, Lr8Crossover, bw2q, peq_loudness_gain, q2bw,
    unwrap_phase,
};
use num_complex::Complex64;
use proptest::prelude::*;

fn dtft(h: &[f64], freq_hz: f64, sr: f64) -> Complex64 {
    let omega = 2.0 * std::f64::consts::PI * freq_hz / sr;
    let mut acc = Complex64::new(0.0, 0.0);
    for (k, &x) in h.iter().enumerate() {
        acc += Complex64::from_polar(x, -omega * k as f64);
    }
    acc
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// CROSSOVER SUM-TO-UNITY: LR4 and LR8 lowpass + highpass impulse responses
    /// sum to a unit-magnitude allpass (`|H_lp(f) + H_hp(f)| == 1.0`) everywhere.
    #[test]
    fn lr4_and_lr8_crossover_sum_to_unity_magnitude(
        fc in 150.0_f64..8_000.0_f64,
        probe_freq in 50.0_f64..18_000.0_f64,
    ) {
        let sr = 48_000.0;
        let n = 4096usize;

        let mut lr4 = Lr4Crossover::<f64>::new(fc, sr, 1);
        let mut sum4 = vec![0.0_f64; n];
        for (i, slot) in sum4.iter_mut().enumerate() {
            let (lo, hi) = lr4.process(if i == 0 { 1.0 } else { 0.0 }, 0);
            *slot = lo + hi;
        }
        let mag4 = dtft(&sum4, probe_freq, sr).norm();
        prop_assert!(
            (mag4 - 1.0).abs() < 2e-3,
            "LR4 fc={fc} Hz at {probe_freq} Hz: |H_lp + H_hp| = {mag4} != 1"
        );

        let mut lr8 = Lr8Crossover::<f64>::new(fc, sr, 1);
        let mut sum8 = vec![0.0_f64; n];
        for (i, slot) in sum8.iter_mut().enumerate() {
            let (lo, hi) = lr8.process(if i == 0 { 1.0 } else { 0.0 }, 0);
            *slot = lo + hi;
        }
        let mag8 = dtft(&sum8, probe_freq, sr).norm();
        prop_assert!(
            (mag8 - 1.0).abs() < 5e-3,
            "LR8 fc={fc} Hz at {probe_freq} Hz: |H_lp + H_hp| = {mag8} != 1"
        );
    }

    /// ZERO-PHASE SYMMETRY: `filtfilt(reverse(x)) == reverse(filtfilt(x))`
    /// in the interior once the filter impulse response decays inside the buffer.
    #[test]
    fn filtfilt_time_reversal_symmetry(
        core in prop::collection::vec(-1.0_f64..1.0_f64, 64..128),
        fc in 3_000.0_f64..12_000.0_f64,
    ) {
        let mut sig = vec![0.0_f64; 128];
        sig.extend_from_slice(&core);
        sig.extend(std::iter::repeat_n(0.0_f64, 128));
        let peq = math_audio_iir_fir::peq_butterworth_lowpass(2, fc, 48_000.0);
        let coeffs = peq_to_coefficients(&peq);
        let fwd = filtfilt(&sig, &coeffs);
        let mut rev_in = sig.clone();
        rev_in.reverse();
        let mut rev_out = filtfilt(&rev_in, &coeffs);
        rev_out.reverse();
        for (i, (&a, &b)) in fwd.iter().zip(rev_out.iter()).enumerate() {
            prop_assert!(
                (a - b).abs() < 1e-6,
                "filtfilt broke time-reversal symmetry at {i}: {a} vs {b}"
            );
        }
    }

    /// ROUNDTRIP: `bw2q(q2bw(q)) == q` across wide Q range.
    #[test]
    fn bw_q_roundtrip(q in 0.1_f64..50.0_f64) {
        let rt = bw2q(q2bw(q));
        prop_assert!((rt - q).abs() / q < 1e-10, "bw2q(q2bw({q})) = {rt}");
    }

    /// CONTINUITY: `unwrap_phase` produces adjacent differences <= pi and
    /// preserves values modulo 2*pi.
    #[test]
    fn unwrap_phase_continuity_and_modulo(
        raw in prop::collection::vec(-10.0_f64..10.0_f64, 2..64),
    ) {
        let unwrapped = unwrap_phase(&raw);
        prop_assert_eq!(unwrapped.len(), raw.len());
        let two_pi = 2.0 * std::f64::consts::PI;
        for i in 1..unwrapped.len() {
            let diff = (unwrapped[i] - unwrapped[i - 1]).abs();
            prop_assert!(
                diff <= std::f64::consts::PI + 1e-9,
                "unwrap_phase jump {diff} > pi at {i}"
            );
        }
        for (i, (&r, &u)) in raw.iter().zip(unwrapped.iter()).enumerate() {
            let k = ((u - r) / two_pi).round();
            prop_assert!(
                ((u - r) - k * two_pi).abs() < 1e-9,
                "unwrap_phase not congruent mod 2pi at {i}: raw={r}, unwrapped={u}"
            );
        }
    }

    /// LOUDNESS GAIN: Flat gain `g` dB PEQ has exact loudness compensation `-g` dB.
    #[test]
    fn peq_loudness_gain_flat_inversion(
        gain_db in -18.0_f64..18.0_f64,
        weighting in prop::sample::select(vec!["k", "a"]),
    ) {
        // Peak with 0 dB + Highshelf/Lowshelf combo: two complementary shelves
        // (LowShelf +g + HighShelf +g at same fc with Q=sqrt(2)/2) give flat +g dB!
        let sr = 48_000.0;
        let q = std::f64::consts::FRAC_1_SQRT_2;
        let peq = vec![
            (1.0, Biquad::new(BiquadFilterType::Lowshelf, 1000.0, sr, q, gain_db)),
            (1.0, Biquad::new(BiquadFilterType::Highshelf, 1000.0, sr, q, gain_db)),
        ];
        let comp = peq_loudness_gain(&peq, weighting);
        prop_assert!(
            (comp - (-gain_db)).abs() < 0.05,
            "flat {gain_db} dB PEQ ({weighting}) compensation = {comp}, expected {}",
            -gain_db
        );
    }

    /// DTFT CONSISTENCY: Biquad streamed impulse DTFT matches `complex_response`.
    #[test]
    fn biquad_impulse_dtft_matches_complex_response(
        filter_type in prop::sample::select(vec![
            BiquadFilterType::Lowpass,
            BiquadFilterType::Highpass,
            BiquadFilterType::Bandpass,
            BiquadFilterType::Peak,
            BiquadFilterType::Notch,
            BiquadFilterType::Lowshelf,
            BiquadFilterType::Highshelf,
            BiquadFilterType::AllPass,
            BiquadFilterType::PeakMatched,
            BiquadFilterType::LowshelfOrf,
            BiquadFilterType::HighshelfOrf,
        ]),
        fc in 300.0_f64..10_000.0_f64,
        q in 0.5_f64..4.0_f64,
        gain_db in -12.0_f64..12.0_f64,
        probe in 100.0_f64..16_000.0_f64,
    ) {
        let sr = 48_000.0;
        let mut bq = Biquad::<f64>::new(filter_type, fc, sr, q, gain_db);
        let h_ana = bq.complex_response(probe);
        let n = 4096usize;
        let mut ir = vec![0.0_f64; n];
        for (i, slot) in ir.iter_mut().enumerate() {
            *slot = bq.process(if i == 0 { 1.0 } else { 0.0 });
        }
        let h_dtft = dtft(&ir, probe, sr);
        let err = (h_dtft - h_ana).norm() / h_ana.norm().max(1e-6);
        prop_assert!(
            err < 1e-3,
            "{filter_type:?} fc={fc} q={q} g={gain_db} @ {probe} Hz: DTFT={h_dtft:?} vs ana={h_ana:?} (err={err})"
        );
    }
}
