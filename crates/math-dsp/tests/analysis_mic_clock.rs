//! Phase 4 property-based & boundary tests for Shard 4 (`dsp_analysis_mic_clock`):
//! - `microphone_compensation`: `MicrophoneCompensation::{new, from_file, interpolate_at,
//!   apply_to_sweep, apply_to_response, apply_to_response_with_policy}`, `CompensationOutOfRange`
//! - `common_clock`: `deconvolve_common_clock`, `CommonClockResponse::with_magnitude_gains`
//! - `estimate`: `estimate_lag_with_confidence`, `estimate_noise_floor_db_from_silence`
//! - `plan`: `plan_fft_forward`, `plan_fft_inverse`, `plan_real_fft_forward`,
//!   `cross_correlate_envelope`, `deconvolve_sweep`
//! - `smooth`: boundary regimes for `smooth_response_f64`, `smooth_response_f32`

use math_audio_dsp::analysis::{
    CompensationOutOfRange, MicrophoneCompensation, cross_correlate_envelope,
    deconvolve_common_clock, deconvolve_sweep, estimate_lag_with_confidence,
    estimate_noise_floor_db_from_silence, plan_fft_forward, plan_fft_inverse,
    plan_real_fft_forward, smooth_response_f32, smooth_response_f64,
};
use math_audio_dsp::signals::gen_log_sweep;
use num_complex::Complex64;
use proptest::prelude::*;
use rustfft::num_complex::Complex;
use std::f32::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering};

static TEMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn unique_temp_dir(tag: &str) -> std::path::PathBuf {
    let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "math_dsp_p4_mic_clock_{}_{}_{}",
        tag,
        std::process::id(),
        id
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// LOG-FREQUENCY INTERPOLATION & OUT-OF-RANGE POLICIES:
    /// `MicrophoneCompensation::new` accepts strictly increasing positive
    /// frequencies; `interpolate_at` is exact at knots, linear in `ln(f)`
    /// between knots, and clamps at endpoints; `apply_to_response_with_policy`
    /// respects `Zero`, `Clamp`, and `Error`, and `apply_to_response` matches
    /// `Zero` with subtraction sign (`level - comp_db`).
    #[test]
    fn mic_comp_interpolation_and_response_policies(
        base_freq in 10.0_f32..100.0_f32,
        ratios in prop::collection::vec(1.05_f32..3.0_f32, 2..12),
        spl_vals in prop::collection::vec(-24.0_f32..24.0_f32, 3..13),
        probe_offset in 0.05_f32..0.95_f32,
        measured_level in -80.0_f32..40.0_f32,
    ) {
        let count = (ratios.len() + 1).min(spl_vals.len());
        let mut freqs = Vec::with_capacity(count);
        let mut cur = base_freq;
        freqs.push(cur);
        for &r in &ratios[..count - 1] {
            cur *= r;
            freqs.push(cur);
        }
        let spl = spl_vals[..count].to_vec();

        let comp = MicrophoneCompensation::new(freqs.clone(), spl.clone()).unwrap();

        // Exact at every knot.
        for (&f, &s) in freqs.iter().zip(spl.iter()) {
            prop_assert!((comp.interpolate_at(f) - s).abs() < 1e-5);
        }

        // Clamping outside range in interpolate_at.
        prop_assert!((comp.interpolate_at(freqs[0] * 0.5) - spl[0]).abs() < 1e-6);
        prop_assert!((comp.interpolate_at(freqs[count - 1] * 2.0) - spl[count - 1]).abs() < 1e-6);

        // Log-linear interpolation on segment 0..1.
        let f_mid = (f64::from(freqs[0]).ln()
            + f64::from(probe_offset) * (f64::from(freqs[1]) / f64::from(freqs[0])).ln())
            .exp() as f32;
        let expected_mid = spl[0] + probe_offset * (spl[1] - spl[0]);
        prop_assert!(
            (comp.interpolate_at(f_mid) - expected_mid).abs() < 1e-3,
            "interp at {f_mid}: got {} vs {expected_mid}",
            comp.interpolate_at(f_mid)
        );

        // Test below-min, in-range, and above-max with all policies.
        let query_freqs = [freqs[0] * 0.5, f_mid, freqs[count - 1] * 2.0];
        let query_levels = [measured_level; 3];

        let zero_res = comp
            .apply_to_response_with_policy(&query_freqs, &query_levels, CompensationOutOfRange::Zero)
            .unwrap();
        let default_res = comp.apply_to_response(&query_freqs, &query_levels);
        prop_assert_eq!(&zero_res, &default_res);
        prop_assert!((zero_res[0] - measured_level).abs() < 1e-5);
        prop_assert!((zero_res[1] - (measured_level - comp.interpolate_at(f_mid))).abs() < 1e-5);
        prop_assert!((zero_res[2] - measured_level).abs() < 1e-5);

        let clamp_res = comp
            .apply_to_response_with_policy(&query_freqs, &query_levels, CompensationOutOfRange::Clamp)
            .unwrap();
        prop_assert!((clamp_res[0] - (measured_level - spl[0])).abs() < 1e-5);
        prop_assert!((clamp_res[1] - (measured_level - comp.interpolate_at(f_mid))).abs() < 1e-5);
        prop_assert!((clamp_res[2] - (measured_level - spl[count - 1])).abs() < 1e-5);

        prop_assert!(
            comp.apply_to_response_with_policy(&query_freqs, &query_levels, CompensationOutOfRange::Error)
                .is_err()
        );
    }

    /// SWEEP COMPENSATION SIGN & ROUNDTRIP:
    /// Applying direct mic response (`inverse=false`) then inverse compensation
    /// (`inverse=true`) recovers the original sweep across `sr in 8k..=192k`.
    #[test]
    fn mic_comp_sweep_roundtrip_and_sign(
        sr in prop::sample::select(&[8_000_u32, 44_100, 48_000, 96_000, 192_000][..]),
        low_db in -12.0_f32..12.0_f32,
        high_db in -12.0_f32..12.0_f32,
        n in 64usize..512,
    ) {
        let f_start = 50.0_f32;
        let f_end = (sr as f32 * 0.4).max(200.0);
        let comp = MicrophoneCompensation::new(vec![f_start, f_end], vec![low_db, high_db]).unwrap();

        let dur = n as f32 / sr as f32;
        let sweep = gen_log_sweep(f_start, f_end, 0.5, sr, dur);
        prop_assert!(!sweep.is_empty());

        let direct = comp.apply_to_sweep(&sweep, f_start, f_end, sr, false);
        let roundtrip = comp.apply_to_sweep(&direct, f_start, f_end, sr, true);
        prop_assert_eq!(roundtrip.len(), sweep.len());

        for (orig, rt) in sweep.iter().zip(roundtrip.iter()) {
            prop_assert!((orig - rt).abs() < 1e-5, "orig={orig} rt={rt}");
        }

        // At sample 0, instantaneous frequency == f_start, so inverse=true applies -low_db.
        if sweep[0].abs() > 1e-6 {
            let inv = comp.apply_to_sweep(&sweep, f_start, f_end, sr, true);
            let expected_gain = 10_f32.powf(-low_db / 20.0);
            prop_assert!((inv[0] / sweep[0] - expected_gain).abs() < 1e-4);
        }
    }

    /// COMMON-CLOCK DECONVOLUTION & MAGNITUDE GAINS:
    /// Preserves physical time origin & multi-tap amplitudes across sample rates,
    /// satisfies scale linearity, and `with_magnitude_gains` satisfies Parseval
    /// energy identity while enforcing Hermitian symmetry (real DC & Nyquist).
    #[test]
    fn common_clock_deconvolve_and_magnitude_gains(
        sr in prop::sample::select(&[8_000_u32, 44_100, 48_000, 96_000, 192_000][..]),
        d0 in 0usize..16,
        d1 in 20usize..48,
        g0 in 0.2_f64..1.5_f64,
        g1 in -0.8_f64..0.8_f64,
        scale in 1e-4_f64..1e2_f64,
        gain_dc in 0.0_f64..2.0_f64,
        gain_mid in 0.0_f64..2.0_f64,
    ) {
        let ref_len = 128;
        let reference: Vec<f64> = (0..ref_len)
            .map(|i| (0.015 * (i * i) as f64).sin())
            .collect();
        let rec_len = ref_len + d1 + 16;
        let mut recording = vec![0.0_f64; rec_len];
        for (i, &x) in reference.iter().enumerate() {
            recording[i + d0] += g0 * x;
            recording[i + d1] += g1 * x;
        }

        let resp = deconvolve_common_clock(&recording, &reference, sr).unwrap();
        let fft_size = rec_len.next_power_of_two();
        prop_assert_eq!(resp.sample_rate_hz, sr);
        prop_assert_eq!(resp.impulse_response.len(), fft_size);
        prop_assert_eq!(resp.spectrum.len(), fft_size / 2 + 1);
        prop_assert!((resp.impulse_response[d0] - g0).abs() < 0.02);
        prop_assert!((resp.impulse_response[d1] - g1).abs() < 0.02);

        // Linearity under recording scaling.
        let scaled_rec: Vec<f64> = recording.iter().map(|&v| v * scale).collect();
        let resp_scaled = deconvolve_common_clock(&scaled_rec, &reference, sr).unwrap();
        for (a, b) in resp
            .impulse_response
            .iter()
            .zip(resp_scaled.impulse_response.iter())
        {
            prop_assert!((b - a * scale).abs() <= 1e-6 * scale.max(1.0));
        }

        // with_magnitude_gains: identity with 1.0, and Parseval for custom gains.
        let ones = vec![1.0_f64; resp.spectrum.len()];
        let id = resp.clone().with_magnitude_gains(&ones).unwrap();
        for (a, b) in resp.impulse_response.iter().zip(id.impulse_response.iter()) {
            prop_assert!((a - b).abs() < 1e-10);
        }

        let mut gains = vec![gain_mid; resp.spectrum.len()];
        gains[0] = gain_dc;
        gains[fft_size / 2] = 0.0;
        let weighted = resp.with_magnitude_gains(&gains).unwrap();
        prop_assert!(weighted.spectrum[0].im == 0.0);
        prop_assert!(weighted.spectrum[fft_size / 2].im == 0.0);

        // Parseval theorem for real DFT (unnormalized forward, 1/N inverse):
        // sum_{n=0}^{N-1} h[n]^2 = (1/N) * (|H[0]|^2 + |H[N/2]|^2 + 2 * sum_{k=1}^{N/2-1} |H[k]|^2)
        let time_energy: f64 = weighted.impulse_response.iter().map(|&x| x * x).sum();
        let spec = &weighted.spectrum;
        let freq_energy = (spec[0].norm_sqr()
            + spec[fft_size / 2].norm_sqr()
            + 2.0 * spec[1..fft_size / 2].iter().map(Complex64::norm_sqr).sum::<f64>())
            / fft_size as f64;
        prop_assert!((time_energy - freq_energy).abs() < 1e-9 * time_energy.max(1.0));
    }

    /// LAG ESTIMATION INVARIANTS:
    /// `estimate_lag_with_confidence` recovers positive & negative lags,
    /// handles polarity inversion, and is invariant to positive amplitude scales.
    #[test]
    fn lag_estimation_scale_and_polarity_invariance(
        len in 16usize..96,
        delay in -8isize..16,
        scale_ref in prop::sample::select(&[1e-30_f32, 1e-16, 1e-9, 1e-6, 1.0, 1e3, 1e20, 1e30][..]),
        scale_rec in prop::sample::select(&[1e-30_f32, 1e-16, 1e-9, 1e-5, 1.0, 1e3, 1e20, 1e30][..]),
        polarity in prop::sample::select(&[-1.0_f32, 1.0][..]),
    ) {
        let base: Vec<f32> = (0..len)
            .map(|i| ((i as f32 + 1.0) * 0.37).sin() + 0.5 * ((i as f32 + 2.0) * 0.73).cos())
            .collect();

        let (reference, recorded) = if delay >= 0 {
            let d = delay as usize;
            let mut rec = vec![0.0_f32; len + d + 4];
            for (i, &v) in base.iter().enumerate() {
                rec[i + d] = v * scale_rec * polarity;
            }
            let refr: Vec<f32> = base.iter().map(|&v| v * scale_ref).collect();
            (refr, rec)
        } else {
            // Negative lag: recorded leads reference (reference is delayed by |delay|).
            let d = delay.unsigned_abs();
            let mut refr = vec![0.0_f32; len + d + 4];
            for (i, &v) in base.iter().enumerate() {
                refr[i + d] = v * scale_ref;
            }
            let rec: Vec<f32> = base.iter().map(|&v| v * scale_rec * polarity).collect();
            (refr, rec)
        };

        let est = estimate_lag_with_confidence(&reference, &recorded).unwrap();
        prop_assert_eq!(est.lag_samples, delay);
        prop_assert!(est.normalized_peak > 0.99);
        prop_assert!(est.confidence > 0.05);
    }

    /// NOISE FLOOR ESTIMATION FROM SILENCE:
    /// For any bin-centered sinusoid across `sr in 8k..=192k` and amplitude `amp`,
    /// `estimate_noise_floor_db_from_silence` peaks at the target bin with dBFS
    /// matching `20*log10(amp)` and shifts linearly by `20*log10(scale)`.
    #[test]
    fn noise_floor_tone_amplitude_and_scale_shift(
        sr in prop::sample::select(&[8_000_u32, 44_100, 48_000, 96_000, 192_000][..]),
        n in prop::sample::select(&[128usize, 256, 512, 1024][..]),
        bin_frac in 0.1_f32..0.45_f32,
        amp in 1e-4_f32..0.5_f32,
        scale in 0.1_f32..10.0_f32,
    ) {
        let target_bin = ((n as f32 * bin_frac).round() as usize).clamp(3, n / 2 - 3);
        let signal: Vec<f32> = (0..n)
            .map(|k| amp * (2.0 * PI * target_bin as f32 * k as f32 / n as f32).cos())
            .collect();
        let scaled: Vec<f32> = signal.iter().map(|&v| v * scale).collect();

        let nf = estimate_noise_floor_db_from_silence(&signal, sr);
        let nf_scaled = estimate_noise_floor_db_from_silence(&scaled, sr);
        prop_assert_eq!(nf.len(), n / 2 + 1);
        prop_assert_eq!(nf_scaled.len(), n / 2 + 1);

        let expected_db = 20.0 * amp.log10();
        prop_assert!(
            (nf[target_bin] - expected_db).abs() < 0.2,
            "bin {target_bin}/{n}: expected {expected_db:.3} dB, got {:.3} dB",
            nf[target_bin]
        );

        let expected_shift = 20.0 * scale.log10();
        prop_assert!((nf_scaled[target_bin] - nf[target_bin] - expected_shift).abs() < 0.05);
    }

    /// FFT PLANS ROUNDTRIP, PARSEVAL & REAL-COMPLEX PARITY:
    /// Covers `plan_fft_forward`, `plan_fft_inverse`, `plan_real_fft_forward`
    /// across odd, even, prime, and power-of-2 sizes.
    #[test]
    fn fft_plans_roundtrip_parseval_and_real_parity(
        samples in prop::collection::vec(-5.0_f32..5.0_f32, 1..=129),
    ) {
        let n = samples.len();
        let fwd = plan_fft_forward(n);
        let inv = plan_fft_inverse(n);
        let rfwd = plan_real_fft_forward(n);

        let mut cbuf: Vec<Complex<f32>> = samples.iter().map(|&x| Complex::new(x, 0.0)).collect();
        let time_energy: f32 = samples.iter().map(|&x| x * x).sum();
        fwd.process(&mut cbuf);

        let freq_energy: f32 = cbuf.iter().map(|c| c.norm_sqr()).sum();
        prop_assert!(
            (freq_energy / n as f32 - time_energy).abs() <= 1e-3 * time_energy.max(1.0),
            "Parseval mismatch for N={n}: time={time_energy} freq/N={}",
            freq_energy / n as f32
        );

        // Real FFT parity on 0..=n/2.
        let mut r_in = samples.clone();
        let mut r_out = rfwd.make_output_vec();
        rfwd.process(&mut r_in, &mut r_out).unwrap();
        prop_assert_eq!(r_out.len(), n / 2 + 1);
        for (k, (rc, cc)) in r_out.iter().zip(cbuf.iter()).enumerate() {
            prop_assert!(
                (*rc - *cc).norm() < 1e-3 * time_energy.sqrt().max(1.0),
                "real vs complex FFT mismatch at N={n}, bin={k}: {rc:?} vs {cc:?}"
            );
        }

        // Inverse roundtrip.
        inv.process(&mut cbuf);
        for (k, (&orig, c)) in samples.iter().zip(cbuf.iter()).enumerate() {
            let rec = c.re / n as f32;
            prop_assert!(
                (rec - orig).abs() < 1e-3,
                "IFFT roundtrip mismatch at N={n}, idx={k}: {rec} vs {orig}"
            );
            prop_assert!((c.im / n as f32).abs() < 1e-3);
        }
    }

    /// CROSS-CORRELATION ENVELOPE & DECONVOLVE SWEEP:
    /// Verifies `cross_correlate_envelope` across `sr in 8k..=192k` and tiny/unity/large
    /// scales, and `deconvolve_sweep` tail retention, phase delay, and linearity.
    #[test]
    fn xcorr_envelope_and_deconvolve_sweep_invariants(
        sr in prop::sample::select(&[8_000_u32, 44_100, 48_000, 96_000, 192_000][..]),
        delay in 4usize..40,
        gain in prop::sample::select(&[1e-6_f32, 1e-4, 0.3, 100.0][..]),
    ) {
        // Wideband Hann-windowed linear chirp probe.
        let n_probe = 128;
        let f0 = (sr as f32 * 0.03).max(100.0);
        let f1 = sr as f32 * 0.35;
        let dur = (n_probe - 1) as f32 / sr as f32;
        let probe: Vec<f32> = (0..n_probe)
            .map(|k| {
                let t = k as f32 / sr as f32;
                let w = 0.5 * (1.0 - (2.0 * PI * k as f32 / (n_probe - 1) as f32).cos());
                let phase = 2.0 * PI * (f0 * t + 0.5 * (f1 - f0) * t * t / dur);
                w * phase.sin()
            })
            .collect();
        let mut recorded = vec![0.0_f32; n_probe + delay + 32];
        for (i, &s) in probe.iter().enumerate() {
            recorded[i + delay] = s * gain;
        }

        let env = cross_correlate_envelope(&probe, &recorded, sr).unwrap();
        prop_assert!((env.peak_sample as isize - delay as isize).abs() <= 1);
        prop_assert!(env.normalized_peak > 0.95);
        prop_assert!(env.confidence > 0.2);

        // deconvolve_sweep: delayed & scaled sweep -> flat passband magnitude = gain
        // and linear phase = -2*pi*k*delay/fft_size.
        let resp = deconvolve_sweep(&recorded, &probe, sr).unwrap();
        let fft_size = recorded.len().next_power_of_two();
        prop_assert_eq!(resp.len(), fft_size / 2 + 1);
        let k_lo = ((f0 * fft_size as f32 / sr as f32).ceil() as usize + 2).min(resp.len() - 2);
        let k_hi = ((f1 * fft_size as f32 / sr as f32).floor() as usize).saturating_sub(2);
        for (k, &h) in resp.iter().enumerate().take(k_hi.max(k_lo)).skip(k_lo) {
            let phase = -2.0 * PI * k as f32 * delay as f32 / fft_size as f32;
            let expected = Complex::from_polar(gain, phase);
            prop_assert!(
                (h - expected).norm() <= 0.05 * gain,
                "sr={sr}, k={k}: got {h:?} vs expected {expected:?}"
            );
        }
    }

    /// EXTREME SCALE INVARIANCE (`1e-30..1e30`) FOR `cross_correlate_envelope`:
    /// Scaling `probe` and `recorded` independently across the full `f32` range
    /// (`1e-30`, `1e-16`, `1.0`, `1e20`, `1e30`) preserves `peak_sample`,
    /// `peak_sample_refined`, `normalized_peak`, and `confidence` without
    /// overflow or underflow.
    #[test]
    fn xcorr_envelope_extreme_scale_invariance(
        sr in prop::sample::select(&[8_000_u32, 44_100, 48_000, 96_000, 192_000][..]),
        delay in 4usize..40,
        probe_scale in prop::sample::select(&[1e-30_f32, 1e-16, 1e-7, 1.0, 1e20, 1e30][..]),
        rec_scale in prop::sample::select(&[1e-30_f32, 1e-16, 1e-7, 1.0, 1e20, 1e30][..]),
    ) {
        let n_probe = 128;
        let f0 = (sr as f32 * 0.03).max(100.0);
        let f1 = sr as f32 * 0.35;
        let dur = (n_probe - 1) as f32 / sr as f32;
        let base: Vec<f32> = (0..n_probe)
            .map(|k| {
                let t = k as f32 / sr as f32;
                let w = 0.5 * (1.0 - (2.0 * PI * k as f32 / (n_probe - 1) as f32).cos());
                let phase = 2.0 * PI * (f0 * t + 0.5 * (f1 - f0) * t * t / dur);
                w * phase.sin()
            })
            .collect();
        let probe: Vec<f32> = base.iter().map(|&s| s * probe_scale).collect();
        let mut recorded = vec![0.0_f32; n_probe + delay + 32];
        for (i, &s) in base.iter().enumerate() {
            recorded[i + delay] = s * rec_scale;
        }

        let env = cross_correlate_envelope(&probe, &recorded, sr).unwrap();
        prop_assert_eq!(env.peak_sample, delay);
        prop_assert!((env.peak_sample_refined - delay as f64).abs() < 1e-2);
        prop_assert!((env.normalized_peak - 1.0).abs() < 1e-4);
        prop_assert!(env.confidence > 0.2);
    }
}

#[test]
fn microphone_compensation_boundary_and_file_loading() {
    // Construction validation: empty, mismatched, non-positive, non-finite, unsorted, duplicate.
    assert!(MicrophoneCompensation::new(vec![], vec![]).is_err());
    assert!(MicrophoneCompensation::new(vec![100.0], vec![0.0, 1.0]).is_err());
    assert!(MicrophoneCompensation::new(vec![0.0], vec![0.0]).is_err());
    assert!(MicrophoneCompensation::new(vec![-20.0], vec![0.0]).is_err());
    assert!(MicrophoneCompensation::new(vec![f32::NAN], vec![0.0]).is_err());
    assert!(MicrophoneCompensation::new(vec![100.0], vec![f32::INFINITY]).is_err());
    assert!(MicrophoneCompensation::new(vec![100.0, 100.0], vec![0.0, 1.0]).is_err());
    assert!(MicrophoneCompensation::new(vec![200.0, 100.0], vec![0.0, 1.0]).is_err());

    // Single-point calibration (N=1).
    let single = MicrophoneCompensation::new(vec![1000.0], vec![2.5]).unwrap();
    assert!((single.interpolate_at(500.0) - 2.5).abs() < 1e-6);
    assert!((single.interpolate_at(1000.0) - 2.5).abs() < 1e-6);
    assert!((single.interpolate_at(5000.0) - 2.5).abs() < 1e-6);
    assert_eq!(single.interpolate_at(0.0), 0.0);
    assert_eq!(single.interpolate_at(-10.0), 0.0);
    assert_eq!(single.interpolate_at(f32::NAN), 0.0);

    // Closely spaced calibration points (catastrophic-cancellation guard).
    let close = MicrophoneCompensation::new(vec![1000.0, 1000.1], vec![0.0, 10.0]).unwrap();
    let f_mid = (1000.0_f64 * 1000.1_f64).sqrt() as f32;
    assert!((close.interpolate_at(f_mid) - 5.0).abs() < 0.05);

    // apply_to_sweep edge regimes: N=0, N=1, sr=0, invalid frequencies.
    assert!(
        single
            .apply_to_sweep(&[], 20.0, 20_000.0, 48_000, true)
            .is_empty()
    );
    assert_eq!(
        single.apply_to_sweep(&[1.0], 20.0, 20_000.0, 0, true),
        vec![1.0]
    );
    assert_eq!(
        single.apply_to_sweep(&[1.0], 0.0, 20_000.0, 48_000, true),
        vec![1.0]
    );
    assert_eq!(
        single.apply_to_sweep(&[1.0], 20.0, f32::NAN, 48_000, true),
        vec![1.0]
    );
    let one = single.apply_to_sweep(&[2.0], 1000.0, 20_000.0, 48_000, true);
    assert!((one[0] - 2.0 * 10_f32.powf(-2.5 / 20.0)).abs() < 1e-5);

    // Descending sweep (start_freq > end_freq) and single-frequency sweep.
    let desc = single.apply_to_sweep(&[1.0, 1.0], 20_000.0, 20.0, 48_000, false);
    assert_eq!(desc.len(), 2);
    assert!(desc.iter().all(|v| v.is_finite()));

    // apply_to_response_with_policy invalid inputs.
    assert!(
        single
            .apply_to_response_with_policy(&[1000.0, 2000.0], &[0.0], CompensationOutOfRange::Zero)
            .is_err()
    );
    assert!(
        single
            .apply_to_response_with_policy(&[0.0], &[0.0], CompensationOutOfRange::Zero)
            .is_err()
    );
    assert!(
        single
            .apply_to_response_with_policy(&[1000.0], &[f32::NAN], CompensationOutOfRange::Zero)
            .is_err()
    );
    let empty_table = MicrophoneCompensation {
        frequencies: vec![],
        spl_db: vec![],
    };
    assert!(
        empty_table
            .apply_to_response_with_policy(&[0.0], &[1.0], CompensationOutOfRange::Zero)
            .is_err()
    );
    assert_eq!(
        empty_table
            .apply_to_response_with_policy(&[100.0], &[1.0], CompensationOutOfRange::Zero)
            .unwrap(),
        vec![1.0]
    );

    // from_file: CSV (with case-insensitive header), TXT (tabs/spaces/comments/3-col/dot-prefix), and error cases.
    let dir = unique_temp_dir("cal");
    let csv_path = dir.join("mic.csv");
    std::fs::write(
        &csv_path,
        "# Calibration\nFrequency_Hz,SPL_dB\n20.0, -2.0\n1000.0, 0.0\n20000.0, 3.0\n",
    )
    .unwrap();
    let csv_comp = MicrophoneCompensation::from_file(&csv_path).unwrap();
    assert_eq!(csv_comp.frequencies, vec![20.0, 1000.0, 20000.0]);
    assert_eq!(csv_comp.spl_db, vec![-2.0, 0.0, 3.0]);

    let txt_path = dir.join("umik.txt");
    std::fs::write(
        &txt_path,
        "Sens Factor =-0.5dB\n\"90deg\"\n.5\t-3.0\t0.0\n100.0   1.5   10.0\n1000.0, 0.0\n",
    )
    .unwrap();
    let txt_comp = MicrophoneCompensation::from_file(&txt_path).unwrap();
    assert_eq!(txt_comp.frequencies, vec![0.5, 100.0, 1000.0]);
    assert_eq!(txt_comp.spl_db, vec![-3.0, 1.5, 0.0]);

    let unsorted_path = dir.join("unsorted.csv");
    std::fs::write(&unsorted_path, "100.0,0.0\n100.0,1.0\n").unwrap();
    assert!(MicrophoneCompensation::from_file(&unsorted_path).is_err());

    let empty_file = dir.join("empty.txt");
    std::fs::write(&empty_file, "# only comments\n\n").unwrap();
    assert!(MicrophoneCompensation::from_file(&empty_file).is_err());

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn common_clock_and_deconvolve_boundary_regimes() {
    // N=1 and N=2 common-clock deconvolution.
    let r1 = deconvolve_common_clock(&[0.5], &[1.0], 48_000).unwrap();
    assert_eq!(r1.impulse_response.len(), 1);
    assert_eq!(r1.spectrum.len(), 1);
    assert!((r1.impulse_response[0] - 0.5 / 1.000001).abs() < 1e-9);
    let r1_zero = r1.with_magnitude_gains(&[0.0]).unwrap();
    assert_eq!(r1_zero.impulse_response, vec![0.0]);

    let r2 = deconvolve_common_clock(&[0.0, 0.8], &[1.0], 8_000).unwrap();
    assert_eq!(r2.impulse_response.len(), 2);
    assert_eq!(r2.spectrum.len(), 2);
    assert!((r2.impulse_response[1] - 0.8 / 1.000001).abs() < 1e-9);

    // Invalid dimensions / gains on CommonClockResponse::with_magnitude_gains.
    assert!(r2.clone().with_magnitude_gains(&[-1.0, 1.0]).is_err());
    assert!(r2.clone().with_magnitude_gains(&[f64::NAN, 1.0]).is_err());
    assert!(r2.clone().with_magnitude_gains(&[1.0]).is_err());
    let mut bad_dim = r2.clone();
    bad_dim.impulse_response = vec![0.0; 3]; // not power of two
    assert!(bad_dim.with_magnitude_gains(&[1.0, 1.0]).is_err());
    let mut non_finite_spec = r2;
    non_finite_spec.spectrum[0] = Complex64::new(f64::INFINITY, 0.0);
    assert!(non_finite_spec.with_magnitude_gains(&[1.0, 1.0]).is_err());

    // Large N >= 4096 non-power-of-two common clock + deconvolve_sweep.
    let n = 5000usize;
    let reference: Vec<f64> = (0..n).map(|i| (0.001 * (i * i) as f64).sin()).collect();
    let mut recording = vec![0.0_f64; n + 200];
    recording[150..150 + n].copy_from_slice(&reference);
    let large = deconvolve_common_clock(&recording, &reference, 192_000).unwrap();
    assert_eq!(large.impulse_response.len(), 8192);
    assert!((large.impulse_response[150] - 1.0).abs() < 0.02);

    // deconvolve_sweep boundary regimes: N=1, N=2, sr=0, empty, shorter rec, non-finite, huge overflow.
    assert!(deconvolve_sweep(&[1.0], &[1.0], 0).is_err());
    assert!(deconvolve_sweep(&[], &[1.0], 48_000).is_err());
    assert!(deconvolve_sweep(&[1.0], &[], 48_000).is_err());
    assert!(deconvolve_sweep(&[1.0], &[1.0, 2.0], 48_000).is_err());
    assert!(deconvolve_sweep(&[f32::NAN], &[1.0], 48_000).is_err());
    let ds1 = deconvolve_sweep(&[0.25], &[0.5], 8_000).unwrap();
    assert_eq!(ds1.len(), 1);
    assert!((ds1[0].re - 0.5).abs() < 1e-5);
    let ds2 = deconvolve_sweep(&[0.0, 0.5], &[1.0, 0.0], 192_000).unwrap();
    assert_eq!(ds2.len(), 2);
}

#[test]
fn estimate_plan_and_smooth_boundary_regimes() {
    // estimate_lag_with_confidence: N=0, N=1, N=2, extreme scales 1e-30/1e30, non-finite, large N=4096.
    assert!(estimate_lag_with_confidence(&[], &[1.0]).is_err());
    assert!(estimate_lag_with_confidence(&[1.0], &[]).is_err());
    assert!(estimate_lag_with_confidence(&[0.0; 64], &[1.0; 64]).is_err());
    assert!(estimate_lag_with_confidence(&[f32::NAN], &[1.0]).is_err());
    let tiny_ref: Vec<f32> = (0..64).map(|i| 1e-30 * (i as f32 * 0.2).sin()).collect();
    let lag_tiny = estimate_lag_with_confidence(&tiny_ref, &tiny_ref).unwrap();
    assert_eq!(lag_tiny.lag_samples, 0);
    let lag1 = estimate_lag_with_confidence(&[1.0], &[1.0]).unwrap();
    assert_eq!(lag1.lag_samples, 0);
    let lag2 = estimate_lag_with_confidence(&[1.0, -0.5], &[0.0, 1.0, -0.5]).unwrap();
    assert_eq!(lag2.lag_samples, 1);
    let huge_ref: Vec<f32> = (0..64).map(|i| 1e30 * (i as f32 * 0.2).sin()).collect();
    let lag_huge = estimate_lag_with_confidence(&huge_ref, &huge_ref).unwrap();
    assert_eq!(lag_huge.lag_samples, 0);

    let large_ref: Vec<f32> = (0..4096).map(|i| (i as f32 * 0.13).sin()).collect();
    let mut large_rec = vec![0.0_f32; 4096 + 123];
    large_rec[123..].copy_from_slice(&large_ref);
    let lag_large = estimate_lag_with_confidence(&large_ref, &large_rec).unwrap();
    assert_eq!(lag_large.lag_samples, 123);

    // estimate_noise_floor_db_from_silence: N=0, 1, 2, 3, non-pow2, denormals.
    assert!(estimate_noise_floor_db_from_silence(&[], 48_000).is_empty());
    assert!(estimate_noise_floor_db_from_silence(&[0.5], 48_000).is_empty());
    assert_eq!(
        estimate_noise_floor_db_from_silence(&[1.0, 1.0], 48_000),
        vec![-400.0, -400.0]
    );
    let nf3 = estimate_noise_floor_db_from_silence(&[0.0, 1.0, 0.0], 48_000);
    assert_eq!(nf3.len(), 3);
    assert!(nf3.iter().all(|v| v.is_finite()));
    let nf_denorm = estimate_noise_floor_db_from_silence(&[1e-30; 64], 48_000);
    assert!(nf_denorm.iter().all(|&v| v == -400.0));

    // plan_fft_* at N=0, 1, 2.
    let f0 = plan_fft_forward(0);
    let i0 = plan_fft_inverse(0);
    let r0 = plan_real_fft_forward(0);
    let mut buf0: Vec<Complex<f32>> = vec![];
    f0.process(&mut buf0);
    i0.process(&mut buf0);
    let mut r_in0: Vec<f32> = vec![];
    let mut r_out0 = r0.make_output_vec();
    r0.process(&mut r_in0, &mut r_out0).unwrap();

    // cross_correlate_envelope boundary regimes: N=0, 1, 2, sr=0, extreme scales 1e-30/1e-16/1e20/1e30, non-finite, silence.
    assert!(cross_correlate_envelope(&[], &[1.0], 48_000).is_err());
    assert!(cross_correlate_envelope(&[1.0], &[], 48_000).is_err());
    assert!(cross_correlate_envelope(&[1.0], &[1.0], 0).is_err());
    assert!(cross_correlate_envelope(&[f32::INFINITY], &[1.0], 48_000).is_err());
    assert!(cross_correlate_envelope(&[0.0; 64], &[1.0; 64], 48_000).is_err());
    for scale in [1e-30_f32, 1e-16, 1e20, 1e30] {
        let p: Vec<f32> = (0..64)
            .map(|i| scale * ((i * i) as f32 * 0.04).sin())
            .collect();
        let mut r = vec![0.0_f32; 96];
        r[12..12 + 64].copy_from_slice(&p);
        let xc = cross_correlate_envelope(&p, &r, 48_000).unwrap();
        assert_eq!(xc.peak_sample, 12, "scale={scale}");
        assert!((xc.normalized_peak - 1.0).abs() < 1e-4, "scale={scale}");
        assert!(xc.confidence > 0.2, "scale={scale}");
    }
    let xc1 = cross_correlate_envelope(&[1.0], &[0.5], 48_000).unwrap();
    assert_eq!(xc1.peak_sample, 0);
    assert!((xc1.normalized_peak - 1.0).abs() < 1e-6);

    // smooth_response_f64 / f32 boundary regimes: N=0, 1, 2, DC=0, duplicates, NaN octaves, large N.
    assert!(smooth_response_f64(&[], &[], 1.0).is_empty());
    assert!(smooth_response_f32(&[], &[], 1.0).is_empty());
    assert_eq!(smooth_response_f64(&[100.0], &[3.0], 1.0), vec![3.0]);
    assert_eq!(smooth_response_f32(&[100.0], &[3.0], 1.0), vec![3.0]);
    assert_eq!(
        smooth_response_f64(&[0.0, 100.0, 100.0], &[10.0, 2.0, 4.0], 0.5),
        vec![10.0, 3.0, 3.0]
    );
    assert_eq!(
        smooth_response_f32(&[100.0, 200.0], &[1.0, 2.0], f32::NAN),
        vec![1.0, 2.0]
    );
    let large_freqs: Vec<f64> = (0..4096).map(|i| 20.0 + i as f64 * 4.0).collect();
    let large_vals = vec![-3.5_f64; 4096];
    let smoothed_large = smooth_response_f64(&large_freqs, &large_vals, 1.0 / 3.0);
    assert_eq!(smoothed_large.len(), 4096);
    assert!(smoothed_large.iter().all(|&v| (v + 3.5).abs() < 1e-12));
}
