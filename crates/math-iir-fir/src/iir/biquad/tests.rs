use super::Biquad;
use super::biquad_filter_type::BiquadFilterType;

use ndarray::array;
use num_traits::Float;

mod misc;

#[test]
fn test_biquad_np_log_result_is_finite() {
    let bq = Biquad::new(BiquadFilterType::Peak, 1_000.0, 48_000.0, 1.0, 6.0);
    let freqs = array![20.0, 100.0, 1_000.0, 10_000.0, 20_000.0];
    let resp = bq.np_log_result(&freqs);
    for (i, v) in resp.iter().enumerate() {
        assert!(v.is_finite(), "response at idx {} not finite: {}", i, v);
    }
}

#[test]
fn peak_with_zero_q_is_safely_clamped() {
    let bq = Biquad::new(BiquadFilterType::Peak, 1_000.0, 48_000.0, 0.0, 3.0);
    let freqs = array![20.0, 100.0, 1_000.0, 10_000.0, 20_000.0];
    let resp = bq.np_log_result(&freqs);
    for (i, v) in resp.iter().enumerate() {
        assert!(v.is_finite(), "response at idx {} not finite: {}", i, v);
    }
}

#[test]
fn test_bandpass_filter_response() {
    let center = 1000.0;
    let bp = Biquad::new(BiquadFilterType::Bandpass, center, 48000.0, 1.0, 0.0);
    let center_response = bp.log_result(center);
    let low_response = bp.log_result(100.0);
    assert!(
        low_response < center_response - 10.0,
        "Bandpass below center should be attenuated"
    );
    let high_response = bp.log_result(10000.0);
    assert!(
        high_response < center_response - 10.0,
        "Bandpass above center should be attenuated"
    );
}

#[test]
fn test_notch_with_explicit_q_wider_notch() {
    let narrow = Biquad::new(BiquadFilterType::Notch, 1000.0, 48000.0, 0.0, 0.0); // Q=30
    let wide = Biquad::new(BiquadFilterType::Notch, 1000.0, 48000.0, 2.0, 0.0); // Q=2
    let narrow_off = narrow.log_result(900.0);
    let wide_off = wide.log_result(900.0);
    assert!(
        wide_off < narrow_off,
        "Wider notch (Q=2) should attenuate more at 900Hz: wide={}, narrow={}",
        wide_off,
        narrow_off
    );
}

#[test]
fn test_try_new_valid_parameters() {
    let result = Biquad::try_new(BiquadFilterType::Peak, 1000.0, 48000.0, 2.0, 3.0);
    assert!(result.is_ok());
    let bq = result.unwrap();
    assert_eq!(bq.filter_type, BiquadFilterType::Peak);
    assert_eq!(bq.freq, 1000.0);
    assert_eq!(bq.srate, 48000.0);
    assert_eq!(bq.q, 2.0);
    assert_eq!(bq.db_gain, 3.0);
}

#[test]
fn test_try_new_invalid_sample_rate_zero() {
    let result = Biquad::try_new(BiquadFilterType::Peak, 1000.0, 0.0, 2.0, 3.0);
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(
        err,
        crate::error::IirError::InvalidSampleRate { .. }
    ));
}

#[test]
fn test_try_new_invalid_sample_rate_negative() {
    let result = Biquad::try_new(BiquadFilterType::Peak, 1000.0, -48000.0, 2.0, 3.0);
    assert!(result.is_err());
}

#[test]
fn test_try_new_invalid_frequency_zero() {
    let result = Biquad::try_new(BiquadFilterType::Peak, 0.0, 48000.0, 2.0, 3.0);
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(
        err,
        crate::error::IirError::InvalidFrequency { .. }
    ));
}

#[test]
fn test_try_new_invalid_frequency_above_nyquist() {
    let result = Biquad::try_new(BiquadFilterType::Peak, 30000.0, 48000.0, 2.0, 3.0);
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(
        err,
        crate::error::IirError::InvalidFrequency { .. }
    ));
}

#[test]
fn test_new_clamps_frequency_into_open_nyquist_interval() {
    for frequency in [0.0, -100.0, 24_000.0, 30_000.0, f64::NAN] {
        let biquad = Biquad::new(BiquadFilterType::Lowpass, frequency, 48_000.0, 0.707, 0.0);
        assert!(
            biquad.freq > 0.0 && biquad.freq < 24_000.0,
            "frequency {frequency} was stored as {}",
            biquad.freq
        );
        let coefficients = biquad.coefficients();
        assert!(
            [
                coefficients.b0,
                coefficients.b1,
                coefficients.b2,
                coefficients.a1,
                coefficients.a2,
            ]
            .iter()
            .all(|coefficient| coefficient.is_finite())
        );
        if !frequency.is_finite() || frequency <= 0.0 {
            assert!(
                coefficients.b0 > 0.0,
                "clamping {frequency} must avoid a degenerate zero-frequency lowpass"
            );
        }
    }
}

#[test]
fn test_update_params_clamps_frequency_into_open_nyquist_interval() {
    let mut biquad = Biquad::new(BiquadFilterType::Lowpass, 1000.0, 48_000.0, 0.707, 0.0);
    biquad.update_params(BiquadFilterType::Highpass, 48_000.0, 48_000.0, 0.707, 0.0);
    assert!(biquad.freq > 0.0 && biquad.freq < 24_000.0);
}

#[test]
fn test_try_new_invalid_q_negative() {
    let result = Biquad::try_new(BiquadFilterType::Peak, 1000.0, 48000.0, -1.0, 3.0);
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(err, crate::error::IirError::InvalidQ { .. }));
}

#[test]
fn test_try_new_invalid_gain_infinite() {
    let result = Biquad::try_new(BiquadFilterType::Peak, 1000.0, 48000.0, 2.0, f64::INFINITY);
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(err, crate::error::IirError::InvalidGain { .. }));
}

#[test]
fn test_try_new_invalid_gain_nan() {
    let result = Biquad::try_new(BiquadFilterType::Peak, 1000.0, 48000.0, 2.0, f64::NAN);
    assert!(result.is_err());
}

#[test]
fn test_biquad_process_dc_highpass() {
    let mut hp = Biquad::new(BiquadFilterType::Highpass, 1000.0_f64, 48000.0, 0.0, 0.0);
    let mut output = 0.0_f64;
    for _ in 0..1000 {
        output = hp.process(1.0);
    }
    assert!(
        output.abs() < 0.01,
        "Highpass should block DC, got {}",
        output
    );
}

#[test]
fn test_biquad_process_impulse_response() {
    let mut peak = Biquad::new(BiquadFilterType::Peak, 1000.0_f64, 48000.0, 2.0, 6.0);
    let first: f64 = peak.process(1.0);
    let second: f64 = peak.process(0.0);
    let third: f64 = peak.process(0.0);
    assert!(first.abs() > 0.0, "Impulse response should be non-zero");
    assert!(
        second.abs() > 0.0 || third.abs() > 0.0,
        "Peak filter should ring after impulse"
    );
}

#[test]
fn test_biquad_constants() {
    let bq = Biquad::new(BiquadFilterType::Peak, 1000.0_f64, 48000.0, 2.0, 6.0);
    let (a1, a2, b0, b1, b2): (f64, f64, f64, f64, f64) = bq.constants();
    assert!(a1.is_finite());
    assert!(a2.is_finite());
    assert!(b0.is_finite());
    assert!(b1.is_finite());
    assert!(b2.is_finite());
    assert!(b0.abs() > 0.0);
}

#[test]
fn test_biquad_display() {
    let bq = Biquad::new(BiquadFilterType::Peak, 1000.0, 48000.0, 2.0, 6.0);
    let display = format!("{}", bq);
    assert!(display.contains("PK"));
    assert!(display.contains("1000"));
    assert!(display.contains("48000"));
    assert!(display.contains("2.0"));
    assert!(display.contains("6.0"));
}

#[test]
fn test_filter_type_short_names() {
    assert_eq!(BiquadFilterType::Lowpass.short_name(), "LP");
    assert_eq!(BiquadFilterType::Highpass.short_name(), "HP");
    assert_eq!(BiquadFilterType::HighpassVariableQ.short_name(), "HPQ");
    assert_eq!(BiquadFilterType::Bandpass.short_name(), "BP");
    assert_eq!(BiquadFilterType::Peak.short_name(), "PK");
    assert_eq!(BiquadFilterType::Notch.short_name(), "NO");
    assert_eq!(BiquadFilterType::Lowshelf.short_name(), "LS");
    assert_eq!(BiquadFilterType::Highshelf.short_name(), "HS");
}

#[test]
fn test_filter_type_long_names() {
    assert_eq!(BiquadFilterType::Lowpass.long_name(), "Lowpass");
    assert_eq!(BiquadFilterType::Highpass.long_name(), "Highpass");
    assert_eq!(
        BiquadFilterType::HighpassVariableQ.long_name(),
        "HighpassVariableQ"
    );
    assert_eq!(BiquadFilterType::Bandpass.long_name(), "Bandpass");
    assert_eq!(BiquadFilterType::Peak.long_name(), "Peak");
    assert_eq!(BiquadFilterType::Notch.long_name(), "Notch");
    assert_eq!(BiquadFilterType::Lowshelf.long_name(), "Lowshelf");
    assert_eq!(BiquadFilterType::Highshelf.long_name(), "Highshelf");
}

#[test]
fn test_biquad_f32_instantiation() {
    let bq = Biquad::<f32>::new(BiquadFilterType::Peak, 1000.0, 48000.0, 2.0, 3.0);
    let resp = bq.log_result(1000.0);
    assert!((resp - 3.0).abs() < 0.5); // f32 has less precision
}

#[test]
fn test_filter_type_long_names_complete() {
    assert_eq!(BiquadFilterType::Lowpass.long_name(), "Lowpass");
    assert_eq!(BiquadFilterType::Highpass.long_name(), "Highpass");
    assert_eq!(
        BiquadFilterType::HighpassVariableQ.long_name(),
        "HighpassVariableQ"
    );
    assert_eq!(BiquadFilterType::Bandpass.long_name(), "Bandpass");
    assert_eq!(BiquadFilterType::Peak.long_name(), "Peak");
    assert_eq!(BiquadFilterType::Notch.long_name(), "Notch");
    assert_eq!(BiquadFilterType::Lowshelf.long_name(), "Lowshelf");
    assert_eq!(BiquadFilterType::Highshelf.long_name(), "Highshelf");
    assert_eq!(BiquadFilterType::AllPass.long_name(), "AllPass");
    assert_eq!(BiquadFilterType::LowshelfOrf.long_name(), "LowshelfOrf");
    assert_eq!(BiquadFilterType::HighshelfOrf.long_name(), "HighshelfOrf");
    assert_eq!(BiquadFilterType::PeakMatched.long_name(), "PeakMatched");
}

#[test]
fn test_compute_coeffs_all_filter_types_finite() {
    // Verify compute_coeffs produces finite coefficients for all filter types
    let types = [
        BiquadFilterType::Lowpass,
        BiquadFilterType::Highpass,
        BiquadFilterType::HighpassVariableQ,
        BiquadFilterType::Bandpass,
        BiquadFilterType::Notch,
        BiquadFilterType::Peak,
        BiquadFilterType::Lowshelf,
        BiquadFilterType::Highshelf,
        BiquadFilterType::AllPass,
        BiquadFilterType::LowshelfOrf,
        BiquadFilterType::HighshelfOrf,
        BiquadFilterType::PeakMatched,
    ];
    for &ft in &types {
        let mut bq = Biquad::<f64>::new(ft, 1000.0, 48000.0, 1.0, 0.0);
        bq.compute_coeffs();
        let (a1, a2, b0, b1, b2) = bq.constants();
        assert!(
            a1.is_finite(),
            "{}: a1 should be finite after compute_coeffs",
            ft.short_name()
        );
        assert!(a2.is_finite(), "{}: a2 should be finite", ft.short_name());
        assert!(b0.is_finite(), "{}: b0 should be finite", ft.short_name());
        assert!(b1.is_finite(), "{}: b1 should be finite", ft.short_name());
        assert!(b2.is_finite(), "{}: b2 should be finite", ft.short_name());
    }
}

#[test]
fn test_compute_coeffs_a0_guard_path() {
    // Extreme parameters can drive a0 to near-zero; verify fallback identity coeffs.
    // A valid but extremely small in-band LowshelfOrf frequency with extreme
    // negative gain produces a0 < 1e-15. (Exactly zero is now sanitized by
    // Biquad::new before coefficient generation.)
    let mut bq = Biquad::<f64>::new(BiquadFilterType::LowshelfOrf, 1.0e-10, 48000.0, 0.7, -640.0);
    bq.compute_coeffs();
    let (a1, a2, b0, b1, b2) = bq.constants();
    // When a0 guard triggers, coefficients become identity (pass-through)
    assert_eq!(b0, 1.0, "a0 guard should set b0=1, got {b0}");
    assert_eq!(b1, 0.0, "a0 guard should set b1=0, got {b1}");
    assert_eq!(b2, 0.0, "a0 guard should set b2=0, got {b2}");
    assert_eq!(a1, 0.0, "a0 guard should set a1=0, got {a1}");
    assert_eq!(a2, 0.0, "a0 guard should set a2=0, got {a2}");
}

#[test]
fn test_compute_coeffs_recomputes_after_update() {
    let mut bq = Biquad::<f64>::new(BiquadFilterType::Peak, 1000.0, 48000.0, 1.0, 0.0);
    let (_, _, b0_before, _, _) = bq.constants();

    bq.update_params(BiquadFilterType::Peak, 1000.0, 48000.0, 1.0, 12.0);
    let (_, _, b0_after, _, _) = bq.constants();

    assert_ne!(
        b0_before, b0_after,
        "compute_coeffs should update b0 when gain changes"
    );
}

#[test]
fn test_compute_coeffs_normalization() {
    // Coefficients should be normalized (a0 absorbed into b0,b1,b2,a1,a2)
    let bq = Biquad::<f64>::new(BiquadFilterType::Peak, 1000.0, 48000.0, 2.0, 6.0);
    let (a1, a2, b0, b1, b2) = bq.constants();
    // The effective denominator at DC is 1 + a1 + a2
    // For a peak filter, DC gain should be close to 0 dB
    let dc_gain = (b0 + b1 + b2) / (1.0 + a1 + a2);
    assert!(
        dc_gain.abs() < 10.0,
        "DC gain should be reasonable, got {dc_gain}"
    );
}

// ---------------------------------------------------------------------------
// H17: non-finite Q handling in the infallible constructors/updaters.
// `try_new` rejects non-finite Q; `new`/`update_params` must clamp NaN and
// +/-infinity to the same finite fallback already used for `q <= 0`
// (1.0e-2), because NaN comparisons are false and would otherwise poison
// every coefficient via `alpha = sin(omega) / (2*q)`.
// ---------------------------------------------------------------------------

#[test]
fn test_new_nonfinite_q_clamped_to_finite_fallback() {
    let types = [
        BiquadFilterType::Lowpass,
        BiquadFilterType::Highpass,
        BiquadFilterType::Bandpass,
        BiquadFilterType::Notch,
        BiquadFilterType::Peak,
        BiquadFilterType::Lowshelf,
        BiquadFilterType::Highshelf,
        BiquadFilterType::AllPass,
        BiquadFilterType::LowshelfOrf,
        BiquadFilterType::HighshelfOrf,
        BiquadFilterType::PeakMatched,
    ];
    for q in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for &ft in &types {
            let mut bq = Biquad::<f64>::new(ft, 1000.0, 48_000.0, q, 3.0);
            assert_eq!(
                bq.q, 1.0e-2,
                "{ft:?} with q={q} must clamp to the q<=0 fallback 1.0e-2, got {}",
                bq.q
            );
            let (a1, a2, b0, b1, b2) = bq.constants();
            assert!(
                [a1, a2, b0, b1, b2].iter().all(|c| c.is_finite()),
                "{ft:?} with q={q} produced non-finite coefficients"
            );
            assert!(
                bq.process(0.5).is_finite(),
                "{ft:?} with q={q} produced non-finite output"
            );
        }
        // f32 path must enforce the same contract.
        let bq32 = Biquad::<f32>::new(BiquadFilterType::Peak, 1000.0, 48_000.0, q as f32, 3.0);
        assert_eq!(bq32.q, 1.0e-2f32);
        assert!(bq32.coefficients().b0.is_finite());
    }
}

#[test]
fn test_update_params_nonfinite_q_clamped_to_finite_fallback() {
    for q in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bq = Biquad::<f64>::new(BiquadFilterType::Peak, 1000.0, 48_000.0, 2.0, 3.0);
        bq.update_params(BiquadFilterType::Peak, 1000.0, 48_000.0, q, 3.0);
        assert_eq!(
            bq.q, 1.0e-2,
            "update_params with q={q} must clamp to 1.0e-2"
        );
        let (a1, a2, b0, b1, b2) = bq.constants();
        assert!([a1, a2, b0, b1, b2].iter().all(|c| c.is_finite()));
        assert!(bq.process(0.25).is_finite());
    }
}

#[test]
fn test_try_new_nonfinite_q_rejected() {
    for q in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let result = Biquad::try_new(BiquadFilterType::Peak, 1000.0, 48_000.0, q, 3.0);
        let err = result.expect_err("non-finite q must be rejected by try_new");
        assert!(matches!(err, crate::error::IirError::InvalidQ { .. }));
    }
}

// ---------------------------------------------------------------------------
// H17 (per-sample): one non-finite input sample must act as 0.0 so it cannot
// poison the feedback state (x1/x2/y1/y2 or s1/s2) forever. The twin-filter
// comparison is exact: a sanitized sample runs identical arithmetic to an
// explicit 0.0 sample.
// ---------------------------------------------------------------------------

fn deterministic_signal(n: usize) -> Vec<f64> {
    // Cheap LCG: deterministic, bounded in [-1, 1], no external crates.
    let mut state: u64 = 0x853c_49e6_748f_ea9b;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

#[test]
fn test_nan_sample_does_not_poison_process_df1_or_tdf2() {
    for use_tdf2 in [false, true] {
        let mut poisoned = Biquad::<f64>::new(BiquadFilterType::Peak, 1000.0, 48_000.0, 2.0, 6.0);
        poisoned.use_tdf2 = use_tdf2;
        let mut twin = Biquad::<f64>::new(BiquadFilterType::Peak, 1000.0, 48_000.0, 2.0, 6.0);
        twin.use_tdf2 = use_tdf2;

        let warm = deterministic_signal(16);
        for &x in &warm {
            assert_eq!(poisoned.process(x), twin.process(x));
        }
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let out_bad = poisoned.process(bad);
            let out_zero = twin.process(0.0);
            assert_eq!(
                out_bad, out_zero,
                "use_tdf2={use_tdf2}: non-finite sample {bad} must behave as 0.0"
            );
            assert!(out_bad.is_finite());
        }
        for &x in &warm {
            let a = poisoned.process(x);
            let b = twin.process(x);
            assert_eq!(a, b, "use_tdf2={use_tdf2}: state poisoned after bad sample");
            assert!(a.is_finite());
        }
    }
}

#[test]
fn test_nan_sample_does_not_poison_process_block() {
    for use_tdf2 in [false, true] {
        // Odd length hits the pair loop and the scalar tail of the DF1 block
        // path, and the quad/pair/tail split of the AVX2 path on x86_64.
        let mut block = deterministic_signal(1031);
        block[0] = f64::NAN;
        block[5] = f64::INFINITY;
        block[1029] = f64::NEG_INFINITY;
        block[1030] = f64::NAN;
        let mut twin_block = block.clone();
        for v in twin_block.iter_mut() {
            if !v.is_finite() {
                *v = 0.0;
            }
        }

        let mut poisoned = Biquad::<f64>::new(BiquadFilterType::Lowpass, 800.0, 48_000.0, 0.9, 0.0);
        poisoned.use_tdf2 = use_tdf2;
        let mut twin = Biquad::<f64>::new(BiquadFilterType::Lowpass, 800.0, 48_000.0, 0.9, 0.0);
        twin.use_tdf2 = use_tdf2;

        poisoned.process_block(&mut block);
        twin.process_block(&mut twin_block);
        assert_eq!(
            block, twin_block,
            "use_tdf2={use_tdf2}: process_block must treat non-finite samples as 0.0"
        );
        assert!(block.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn test_nan_sample_does_not_poison_process_with_coefficients() {
    let coeffs =
        Biquad::<f64>::new(BiquadFilterType::Peak, 1000.0, 48_000.0, 2.0, 6.0).coefficients();
    for use_tdf2 in [false, true] {
        let mut poisoned = Biquad::<f64>::new(BiquadFilterType::Peak, 1000.0, 48_000.0, 2.0, 6.0);
        poisoned.use_tdf2 = use_tdf2;
        let mut twin = Biquad::<f64>::new(BiquadFilterType::Peak, 1000.0, 48_000.0, 2.0, 6.0);
        twin.use_tdf2 = use_tdf2;
        assert_eq!(
            poisoned.process_with_coefficients(f64::NAN, &coeffs),
            twin.process_with_coefficients(0.0, &coeffs)
        );
        assert_eq!(
            poisoned.process_with_coefficients(0.5, &coeffs),
            twin.process_with_coefficients(0.5, &coeffs),
            "use_tdf2={use_tdf2}: state poisoned after NaN sample"
        );
    }
}

// ---------------------------------------------------------------------------
// H19x: cross-path agreement. `process` (plain mul/add), the scalar block
// path (`mul_add` grouping), and the AVX2/FMA block path (where compiled)
// evaluate the same DF1 difference equation with different rounding: FMA
// rounds once per multiply-add, plain ops round twice, and the AVX2 path
// reassociates the sum. Coefficients come from one `compute_coeffs`, so
// they must agree exactly; outputs may differ only by accumulated rounding.
//
// Tolerance derivation (f64): eps = 2.22e-16. Signals and coefficients in
// this test are O(1), so one sample differs by at most a few ulp (~1e-15).
// The filters used are stable with moderate Q, so feedback neither sustains
// nor amplifies that error by more than roughly 1e3x over 1031 samples;
// 1e-9 absolute therefore leaves orders of magnitude of margin over the
// rounding floor while still catching any structural divergence (wrong
// coefficient, poisoned state, dropped sample). The f32 bound scales by
// eps_f32/eps_f64 (~5.4e8, i.e. 1e-9 * 5.4e8 ~ 0.5 would be too loose), so
// it is set independently at 1e-4: a few hundred ulp of an O(1) f32 signal.
// ---------------------------------------------------------------------------

const CROSS_PATH_TOL_F64: f64 = 1.0e-9;
const CROSS_PATH_TOL_F32: f32 = 1.0e-4;

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .fold(0.0f64, |acc, (x, y)| acc.max((x - y).abs()))
}

#[test]
fn test_cross_path_scalar_muladd_output_agreement_f64() {
    let signal = deterministic_signal(1031);
    for &ft in &[
        BiquadFilterType::Lowpass,
        BiquadFilterType::Peak,
        BiquadFilterType::Highpass,
    ] {
        let mut by_sample = Biquad::<f64>::new(ft, 1000.0, 48_000.0, 1.7, 4.0);
        let sample_out: Vec<f64> = signal.iter().map(|&x| by_sample.process(x)).collect();

        let mut by_block = Biquad::<f64>::new(ft, 1000.0, 48_000.0, 1.7, 4.0);
        let mut block_out = signal.clone();
        by_block.process_block(&mut block_out);

        let mut by_scalar_block = Biquad::<f64>::new(ft, 1000.0, 48_000.0, 1.7, 4.0);
        let mut scalar_block_out = signal.clone();
        by_scalar_block.process_block_df1_scalar(&mut scalar_block_out);

        let diff_block = max_abs_diff(&sample_out, &block_out);
        let diff_scalar = max_abs_diff(&sample_out, &scalar_block_out);
        assert!(
            diff_scalar <= CROSS_PATH_TOL_F64,
            "{ft:?}: scalar mul_add block path diverged by {diff_scalar:e} > {CROSS_PATH_TOL_F64:e}"
        );
        assert!(
            diff_block <= CROSS_PATH_TOL_F64,
            "{ft:?}: process_block path diverged by {diff_block:e} > {CROSS_PATH_TOL_F64:e}"
        );

        #[cfg(target_arch = "x86_64")]
        if crate::cpu::has_avx2_fma() {
            let mut by_avx2 = Biquad::<f64>::new(ft, 1000.0, 48_000.0, 1.7, 4.0);
            let mut avx2_out = signal.clone();
            unsafe {
                Biquad::<f64>::process_block_df1_avx2(&mut by_avx2, &mut avx2_out);
            }
            let diff_avx2 = max_abs_diff(&sample_out, &avx2_out);
            assert!(
                diff_avx2 <= CROSS_PATH_TOL_F64,
                "{ft:?}: AVX2 path diverged by {diff_avx2:e} > {CROSS_PATH_TOL_F64:e}"
            );
        }
    }
}

#[test]
fn test_cross_path_tdf2_block_matches_sample_exactly() {
    // TDF2 sample and block paths share one `process_sample` body, so the
    // arithmetic (and rounding) is identical sample for sample.
    let signal = deterministic_signal(257);
    let mut by_sample = Biquad::<f64>::new(BiquadFilterType::Peak, 1000.0, 48_000.0, 4.0, 6.0);
    by_sample.use_tdf2 = true;
    let sample_out: Vec<f64> = signal.iter().map(|&x| by_sample.process(x)).collect();

    let mut by_block = Biquad::<f64>::new(BiquadFilterType::Peak, 1000.0, 48_000.0, 4.0, 6.0);
    by_block.use_tdf2 = true;
    let mut block_out = signal.clone();
    by_block.process_block(&mut block_out);
    assert_eq!(sample_out, block_out);
}

#[test]
fn test_cross_path_output_agreement_f32() {
    let signal_f64 = deterministic_signal(513);
    let signal: Vec<f32> = signal_f64.iter().map(|&x| x as f32).collect();
    let mut by_sample = Biquad::<f32>::new(BiquadFilterType::Lowpass, 1000.0, 48_000.0, 0.9, 0.0);
    let sample_out: Vec<f32> = signal.iter().map(|&x| by_sample.process(x)).collect();
    let mut by_block = Biquad::<f32>::new(BiquadFilterType::Lowpass, 1000.0, 48_000.0, 0.9, 0.0);
    let mut block_out = signal.clone();
    by_block.process_block(&mut block_out);
    let diff = sample_out
        .iter()
        .zip(block_out.iter())
        .fold(0.0f32, |acc, (x, y)| acc.max((x - y).abs()));
    assert!(
        diff <= CROSS_PATH_TOL_F32,
        "f32 paths diverged by {diff:e} > {CROSS_PATH_TOL_F32:e}"
    );
}

#[test]
fn test_coefficients_new_matches_try_new_exactly() {
    for &ft in &[
        BiquadFilterType::Lowpass,
        BiquadFilterType::Peak,
        BiquadFilterType::LowshelfOrf,
        BiquadFilterType::PeakMatched,
    ] {
        let a = Biquad::<f64>::new(ft, 1000.0, 48_000.0, 1.3, -5.0);
        let b = Biquad::try_new(ft, 1000.0, 48_000.0, 1.3, -5.0).expect("valid parameters");
        assert_eq!(a.constants(), b.constants(), "{ft:?} coefficient mismatch");
    }
}

#[test]
fn test_biquad_process_block_parity_unaligned_lengths() {
    let block_lengths = [1usize, 3, 7, 15, 31, 33, 63, 129, 544];
    let total_len: usize = block_lengths.iter().sum();
    let sig64 = deterministic_signal(total_len);
    let sig32: Vec<f32> = sig64.iter().map(|&x| x as f32).collect();

    for &ft in &[
        BiquadFilterType::Lowpass,
        BiquadFilterType::Peak,
        BiquadFilterType::Highpass,
        BiquadFilterType::LowshelfOrf,
    ] {
        let mut ref64 = Biquad::<f64>::new(ft, 1200.0, 48_000.0, 1.4, 4.5);
        let mut blk64 = Biquad::<f64>::new(ft, 1200.0, 48_000.0, 1.4, 4.5);
        let mut ref_out64 = sig64.clone();
        let mut blk_out64 = sig64.clone();
        let mut offset = 0;
        for &len in &block_lengths {
            ref64.process_block_df1_scalar(&mut ref_out64[offset..offset + len]);
            blk64.process_block(&mut blk_out64[offset..offset + len]);
            offset += len;
        }
        let diff64 = max_abs_diff(&ref_out64, &blk_out64);
        assert!(
            diff64 <= 100.0 * f64::EPSILON,
            "{ft:?} f64 unaligned parity diff={diff64:e}"
        );

        let mut ref32 = Biquad::<f32>::new(ft, 1200.0, 48_000.0, 1.4, 4.5);
        let mut blk32 = Biquad::<f32>::new(ft, 1200.0, 48_000.0, 1.4, 4.5);
        let mut ref_out32 = sig32.clone();
        let mut blk_out32 = sig32.clone();
        let mut offset = 0;
        for &len in &block_lengths {
            ref32.process_block_df1_scalar(&mut ref_out32[offset..offset + len]);
            blk32.process_block(&mut blk_out32[offset..offset + len]);
            offset += len;
        }
        let diff32 = ref_out32
            .iter()
            .zip(blk_out32.iter())
            .fold(0.0_f32, |acc, (a, b)| acc.max((a - b).abs()));
        assert!(
            diff32 <= 100.0 * f32::EPSILON,
            "{ft:?} f32 unaligned parity diff={diff32:e}"
        );
    }
}
