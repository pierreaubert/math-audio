//! Phase 4 Gate 2 & Gate 3 audit tests for Shard 21:
//! `ParametricEq`, `peq_smoothness_penalty*`, `peq_sparsity_penalty*`,
//! `GraphicEq`, `SvFilter`, and `SvfType`.

#![allow(
    clippy::cast_precision_loss,
    reason = "FFT sizes and indices fit cleanly in f64 for test fixtures"
)]
#![allow(
    non_snake_case,
    reason = "`R` is the standard damping parameter in SVF literature"
)]

use math_audio_autodiff::iir::geq::{DEFAULT_Q, GraphicEq};
use math_audio_autodiff::iir::peq::{
    ParametricEq, PeqBandType, peq_smoothness_penalty, peq_smoothness_penalty_backward,
    peq_sparsity_penalty, peq_sparsity_penalty_backward,
};
use math_audio_autodiff::iir::svf::{SvFilter, SvfType};
use math_audio_autodiff::module::DiffModule;
use math_audio_autodiff::tensor::DiffTensor;
use math_audio_iir_fir::svf::{SvfFilter as RefSvfFilter, SvfFilterType};
use math_audio_iir_fir::{Biquad as IirBiquad, BiquadFilterType};
use ndarray::{Array3, ArrayD, IxDyn};
use num_complex::{Complex32, Complex64};
use proptest::prelude::*;
use std::f64::consts::PI;

fn make_spectrum_f64(batch: usize, nfft: usize, channels: usize, seed: u64) -> DiffTensor<f64> {
    let n_bins = nfft / 2 + 1;
    let even = nfft.is_multiple_of(2);
    let mut data = Vec::with_capacity(batch * n_bins * channels);
    for b in 0..batch {
        for bin in 0..n_bins {
            for ch in 0..channels {
                let idx = ((b * n_bins + bin) * channels + ch) as f64 + (seed as f64) * 0.37;
                let re = 0.4 + 0.6 * (idx * 0.23).sin();
                // Keep DC and Nyquist real as in valid rfft spectra.
                let im = if bin == 0 || (even && bin == n_bins - 1) {
                    0.0
                } else {
                    0.5 * (idx * 0.31).cos() - 0.15
                };
                data.push(Complex64::new(re, im));
            }
        }
    }
    DiffTensor::from_array(Array3::from_shape_vec((batch, n_bins, channels), data).unwrap())
}

fn make_spectrum_f32(batch: usize, nfft: usize, channels: usize, seed: u64) -> DiffTensor<f32> {
    let t64 = make_spectrum_f64(batch, nfft, channels, seed);
    DiffTensor::from_array(t64.data.mapv(|c| Complex32::new(c.re as f32, c.im as f32)))
}

fn target_spectrum_f64(batch: usize, nfft: usize, channels: usize, seed: u64) -> DiffTensor<f64> {
    make_spectrum_f64(batch, nfft, channels, seed + 101)
}

fn target_spectrum_f32(batch: usize, nfft: usize, channels: usize, seed: u64) -> DiffTensor<f32> {
    make_spectrum_f32(batch, nfft, channels, seed + 101)
}

fn mse_loss_f64(output: &DiffTensor<f64>, target: &DiffTensor<f64>) -> f64 {
    output
        .data
        .iter()
        .zip(target.data.iter())
        .map(|(o, t)| (o - t).norm_sqr())
        .sum()
}

fn mse_loss_channel_f64(output: &DiffTensor<f64>, target: &DiffTensor<f64>, ch: usize) -> f64 {
    let shape = output.data.shape();
    let (batch, n_bins) = (shape[0], shape[1]);
    let mut sum = 0.0_f64;
    for b in 0..batch {
        for bin in 0..n_bins {
            sum += (output.data[[b, bin, ch]] - target.data[[b, bin, ch]]).norm_sqr();
        }
    }
    sum
}

fn mse_grad_f64(output: &DiffTensor<f64>, target: &DiffTensor<f64>) -> DiffTensor<f64> {
    let data: Vec<Complex64> = output
        .data
        .iter()
        .zip(target.data.iter())
        .map(|(o, t)| 2.0 * (o - t))
        .collect();
    DiffTensor::from_array(ArrayD::from_shape_vec(IxDyn(output.data.shape()), data).unwrap())
}

fn mse_loss_f32(output: &DiffTensor<f32>, target: &DiffTensor<f32>) -> f32 {
    output
        .data
        .iter()
        .zip(target.data.iter())
        .map(|(o, t)| (o - t).norm_sqr())
        .sum()
}

fn mse_grad_f32(output: &DiffTensor<f32>, target: &DiffTensor<f32>) -> DiffTensor<f32> {
    let data: Vec<Complex32> = output
        .data
        .iter()
        .zip(target.data.iter())
        .map(|(o, t)| Complex32::new(2.0, 0.0) * (o - t))
        .collect();
    DiffTensor::from_array(ArrayD::from_shape_vec(IxDyn(output.data.shape()), data).unwrap())
}

fn eval_biquad_z(b: [f64; 3], a: [f64; 3], bin: usize, nfft: usize, gamma: f64) -> Complex64 {
    let even = nfft.is_multiple_of(2);
    let n_bins = nfft / 2 + 1;
    let z1 = if bin == 0 {
        Complex64::new(1.0, 0.0)
    } else if even && bin == n_bins - 1 {
        Complex64::new(-1.0, 0.0)
    } else {
        let angle = -2.0 * PI * (bin as f64) / (nfft as f64);
        Complex64::new(angle.cos(), angle.sin())
    };
    let z1_g = z1 * gamma;
    let z2_g = z1_g * z1_g;
    let num = b[0] + b[1] * z1_g + b[2] * z2_g;
    let den = a[0] + a[1] * z1_g + a[2] * z2_g;
    num / den
}

fn map_peq_type(ty: PeqBandType) -> BiquadFilterType {
    match ty {
        PeqBandType::Peak => BiquadFilterType::Peak,
        PeqBandType::Lowshelf => BiquadFilterType::Lowshelf,
        PeqBandType::Highshelf => BiquadFilterType::Highshelf,
    }
}

fn map_svf_type(ty: SvfType) -> SvfFilterType {
    match ty {
        SvfType::Lowpass => SvfFilterType::Lowpass,
        SvfType::Highpass => SvfFilterType::Highpass,
        SvfType::Bandpass => SvfFilterType::Bandpass,
        SvfType::Notch => SvfFilterType::Notch,
        SvfType::Peak => SvfFilterType::Peak,
        SvfType::Lowshelf => SvfFilterType::Lowshelf,
        SvfType::Highshelf => SvfFilterType::Highshelf,
        SvfType::Allpass => SvfFilterType::Allpass,
    }
}

fn all_svf_types() -> [SvfType; 8] {
    [
        SvfType::Lowpass,
        SvfType::Highpass,
        SvfType::Bandpass,
        SvfType::Notch,
        SvfType::Peak,
        SvfType::Lowshelf,
        SvfType::Highshelf,
        SvfType::Allpass,
    ]
}

// ---------------------------------------------------------------------------
// Gate 2: Boundary Regimes & Error Handling
// ---------------------------------------------------------------------------

#[test]
fn peq_boundary_regimes_lengths_rates_extremes_f64_and_f32() {
    // Error cases: zero dims, non-positive/non-finite fs, non-finite alias_decay_db.
    assert!(ParametricEq::<f64>::new(0, 48_000.0, 1, 1, PeqBandType::Peak, 0.0).is_err());
    assert!(ParametricEq::<f64>::new(64, 48_000.0, 0, 1, PeqBandType::Peak, 0.0).is_err());
    assert!(ParametricEq::<f64>::new(64, 48_000.0, 1, 0, PeqBandType::Peak, 0.0).is_err());
    assert!(ParametricEq::<f64>::new(64, 0.0, 1, 1, PeqBandType::Peak, 0.0).is_err());
    assert!(ParametricEq::<f64>::new(64, -48_000.0, 1, 1, PeqBandType::Peak, 0.0).is_err());
    assert!(ParametricEq::<f64>::new(64, f64::NAN, 1, 1, PeqBandType::Peak, 0.0).is_err());
    assert!(ParametricEq::<f64>::new(64, f64::INFINITY, 1, 1, PeqBandType::Peak, 0.0).is_err());
    assert!(ParametricEq::<f64>::new(64, 48_000.0, 1, 1, PeqBandType::Peak, f64::NAN).is_err());

    // N = 1, 2, 3, 4096 and sample rates 8k..192k
    for &nfft in &[1usize, 2, 3, 4096] {
        for &fs in &[8_000.0_f64, 44_100.0, 48_000.0, 96_000.0, 192_000.0] {
            let mut peq =
                ParametricEq::<f64>::new(nfft, fs, 2, 2, PeqBandType::Peak, 60.0).unwrap();
            assert_eq!(peq.input_channels(), 2);
            assert_eq!(peq.output_channels(), 2);
            assert_eq!(peq.n_bins(), nfft / 2 + 1);
            peq.param[[0, 2, 0]] = 6.0;
            peq.param[[1, 2, 1]] = -6.0;
            let input = make_spectrum_f64(1, nfft, 2, 7);
            let out = peq.forward(&input).unwrap();
            assert_eq!(out.data.shape(), input.data.shape());
            assert!(out.data.iter().all(|c| c.is_finite()));
            let target = target_spectrum_f64(1, nfft, 2, 7);
            let grad_out = mse_grad_f64(&out, &target);
            let grad_in = peq.backward(&input, &out, &grad_out).unwrap();
            assert_eq!(grad_in.data.shape(), input.data.shape());
            assert!(grad_in.data.iter().all(|c| c.is_finite()));
            assert!(peq.gradients()[0].iter().all(|v| v.is_finite()));
        }
    }

    // Extreme fc_raw (near DC and near Nyquist), Q clamping, gain extremes +-24 and +-60,
    // duplicate band frequencies, both f64 and f32.
    let mut peq_failures = Vec::new();
    for band_type in [
        PeqBandType::Peak,
        PeqBandType::Lowshelf,
        PeqBandType::Highshelf,
    ] {
        for &(fc_raw, q_raw, gain_raw) in &[
            (-40.0_f64, -10.0, -24.0),
            (40.0, 10.0, 24.0),
            (-20.0, 20.0_f64.ln(), 60.0),
            (20.0, 0.1_f64.ln(), -60.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, -100.0),
            (0.0, 0.0, 100.0),
        ] {
            let mut peq64 = ParametricEq::<f64>::new(64, 48_000.0, 2, 1, band_type, 0.0).unwrap();
            for s in 0..2 {
                // Duplicate frequencies across sections
                peq64.param[[s, 0, 0]] = fc_raw;
                peq64.param[[s, 1, 0]] = q_raw;
                peq64.param[[s, 2, 0]] = gain_raw;
            }
            let in64 = make_spectrum_f64(2, 64, 1, 3);
            match peq64.forward(&in64) {
                Err(e) => peq_failures.push(format!(
                    "peq64 forward err {band_type:?} ({fc_raw}, {q_raw}, {gain_raw}): {e}"
                )),
                Ok(out64) => {
                    if !out64.data.iter().all(|c| c.is_finite()) {
                        peq_failures.push(format!(
                            "peq64 non-finite out {band_type:?} ({fc_raw}, {q_raw}, {gain_raw})"
                        ));
                    } else {
                        let grad_out64 = mse_grad_f64(&out64, &target_spectrum_f64(2, 64, 1, 3));
                        match peq64.backward(&in64, &out64, &grad_out64) {
                            Err(e) => peq_failures.push(format!("peq64 backward err {band_type:?} ({fc_raw}, {q_raw}, {gain_raw}): {e}")),
                            Ok(grad_in64) => {
                                if !grad_in64.data.iter().all(|c| c.is_finite()) || !peq64.param_grad.iter().all(|v| v.is_finite()) {
                                    peq_failures.push(format!("peq64 non-finite grad {band_type:?} ({fc_raw}, {q_raw}, {gain_raw})"));
                                }
                            }
                        }
                    }
                }
            }

            let mut peq32 = ParametricEq::<f32>::new(64, 48_000.0, 2, 1, band_type, 0.0).unwrap();
            for s in 0..2 {
                peq32.param[[s, 0, 0]] = fc_raw as f32;
                peq32.param[[s, 1, 0]] = q_raw as f32;
                peq32.param[[s, 2, 0]] = gain_raw as f32;
            }
            let in32 = make_spectrum_f32(2, 64, 1, 3);
            match peq32.forward(&in32) {
                Err(e) => peq_failures.push(format!(
                    "peq32 forward err {band_type:?} ({fc_raw}, {q_raw}, {gain_raw}): {e}"
                )),
                Ok(out32) => {
                    if !out32.data.iter().all(|c| c.is_finite()) {
                        peq_failures.push(format!(
                            "peq32 non-finite out {band_type:?} ({fc_raw}, {q_raw}, {gain_raw})"
                        ));
                    } else {
                        let grad_out32 = mse_grad_f32(&out32, &target_spectrum_f32(2, 64, 1, 3));
                        match peq32.backward(&in32, &out32, &grad_out32) {
                            Err(e) => peq_failures.push(format!("peq32 backward err {band_type:?} ({fc_raw}, {q_raw}, {gain_raw}): {e}")),
                            Ok(grad_in32) => {
                                if !grad_in32.data.iter().all(|c| c.is_finite()) || !peq32.param_grad.iter().all(|v| v.is_finite()) {
                                    peq_failures.push(format!("peq32 non-finite grad {band_type:?} ({fc_raw}, {q_raw}, {gain_raw})"));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
        peq_failures.is_empty(),
        "PEQ failures:\n{}",
        peq_failures.join("\n")
    );
}

#[test]
fn peq_priors_boundary_regimes_and_gradient_lifecycle() {
    // Shape validation errors
    let bad_rank = ArrayD::<f64>::zeros(IxDyn(&[2, 3]));
    assert!(peq_smoothness_penalty(&bad_rank).is_err());
    assert!(peq_smoothness_penalty_backward(&bad_rank).is_err());
    assert!(peq_sparsity_penalty(&bad_rank).is_err());
    assert!(peq_sparsity_penalty_backward(&bad_rank).is_err());

    let bad_mid = ArrayD::<f64>::zeros(IxDyn(&[2, 2, 1]));
    assert!(peq_smoothness_penalty(&bad_mid).is_err());
    assert!(peq_sparsity_penalty(&bad_mid).is_err());

    let zero_sec = ArrayD::<f64>::zeros(IxDyn(&[0, 3, 1]));
    assert!(peq_smoothness_penalty(&zero_sec).is_err());
    assert!(peq_sparsity_penalty(&zero_sec).is_err());

    let zero_ch = ArrayD::<f64>::zeros(IxDyn(&[2, 3, 0]));
    assert!(peq_smoothness_penalty(&zero_ch).is_err());
    assert!(peq_sparsity_penalty(&zero_ch).is_err());

    // Single section smoothness is exactly 0
    let mut one_sec = ArrayD::<f64>::zeros(IxDyn(&[1, 3, 2]));
    one_sec[[0, 2, 0]] = 5.0;
    one_sec[[0, 2, 1]] = -3.0;
    assert_eq!(peq_smoothness_penalty(&one_sec).unwrap(), 0.0);
    let one_grad = peq_smoothness_penalty_backward(&one_sec).unwrap();
    assert!(one_grad.iter().all(|&g| g == 0.0));

    // Sparsity at exact zero has zero subgradient
    let all_zero = ArrayD::<f32>::zeros(IxDyn(&[3, 3, 2]));
    assert_eq!(peq_sparsity_penalty(&all_zero).unwrap(), 0.0);
    let sp_grad = peq_sparsity_penalty_backward(&all_zero).unwrap();
    assert!(sp_grad.iter().all(|&g| g == 0.0));

    // Zero_grad & accumulation lifecycle on ParametricEq
    let mut peq = ParametricEq::<f64>::new(64, 48_000.0, 2, 2, PeqBandType::Peak, 0.0).unwrap();
    peq.param[[0, 2, 0]] = 3.0;
    let input = make_spectrum_f64(1, 64, 2, 11);
    let out = peq.forward(&input).unwrap();
    let grad_out = mse_grad_f64(&out, &target_spectrum_f64(1, 64, 2, 11));
    peq.backward(&input, &out, &grad_out).unwrap();
    let g1 = peq.gradients()[0].clone();
    peq.backward(&input, &out, &grad_out).unwrap();
    let g2 = peq.gradients()[0].clone();
    for (&a, &b) in g1.iter().zip(g2.iter()) {
        assert!((b - 2.0 * a).abs() < 1e-12);
    }
    peq.zero_grad();
    assert!(peq.gradients()[0].iter().all(|&v| v == 0.0));
}

#[test]
fn geq_boundary_regimes_lengths_rates_extremes_f64_and_f32() {
    assert!(GraphicEq::<f64>::new(0, 48_000.0, 5, 1, 0.0).is_err());
    assert!(GraphicEq::<f64>::new(64, 48_000.0, 0, 1, 0.0).is_err());
    assert!(GraphicEq::<f64>::new(64, 48_000.0, 11, 1, 0.0).is_err());
    assert!(GraphicEq::<f64>::new(64, 48_000.0, 5, 0, 0.0).is_err());
    assert!(GraphicEq::<f64>::new(64, 0.0, 5, 1, 0.0).is_err());
    assert!(GraphicEq::<f64>::new(64, f64::NAN, 5, 1, 0.0).is_err());
    assert!(GraphicEq::<f64>::new(64, 48_000.0, 5, 1, f64::INFINITY).is_err());

    // Low sample rate (8 kHz) with all 10 bands clamps top bands below Nyquist cleanly.
    let geq_8k = GraphicEq::<f64>::new(256, 8_000.0, 10, 1, 0.0).unwrap();
    assert!(geq_8k.frequencies.iter().all(|&f| f > 0.0 && f < 4_000.0));
    assert_eq!(geq_8k.frequencies[9], 8_000.0 * 0.499);

    for &nfft in &[1usize, 2, 3, 4096] {
        for &n_bands in &[1usize, 2, 10] {
            for &fs in &[8_000.0_f64, 44_100.0, 48_000.0, 192_000.0] {
                let mut geq = GraphicEq::<f64>::new(nfft, fs, n_bands, 2, 40.0).unwrap();
                assert_eq!(geq.input_channels(), 2);
                assert_eq!(geq.output_channels(), 2);
                assert_eq!(geq.n_bins(), nfft / 2 + 1);
                geq.param[[0, 0]] = 2.0;
                if n_bands > 1 {
                    geq.param[[n_bands - 1, 1]] = 0.5;
                }
                let input = make_spectrum_f64(1, nfft, 2, 19);
                let out = geq.forward(&input).unwrap();
                assert!(out.data.iter().all(|c| c.is_finite()));
                let grad_out = mse_grad_f64(&out, &target_spectrum_f64(1, nfft, 2, 19));
                let grad_in = geq.backward(&input, &out, &grad_out).unwrap();
                assert!(grad_in.data.iter().all(|c| c.is_finite()));
                assert!(geq.param_grad.iter().all(|v| v.is_finite()));
            }
        }
    }

    // Gain clamping extremes & f32 parity
    for &gain in &[0.0_f64, -1.0, 1e-3, 1.0, 1e3, 1e4] {
        let mut geq64 = GraphicEq::<f64>::new(64, 48_000.0, 4, 1, 0.0).unwrap();
        geq64.param.fill(gain);
        let in64 = make_spectrum_f64(1, 64, 1, 21);
        let out64 = geq64.forward(&in64).unwrap();
        assert!(out64.data.iter().all(|c| c.is_finite()));
        let grad_out64 = mse_grad_f64(&out64, &target_spectrum_f64(1, 64, 1, 21));
        geq64.backward(&in64, &out64, &grad_out64).unwrap();
        assert!(geq64.param_grad.iter().all(|v| v.is_finite()));

        let mut geq32 = GraphicEq::<f32>::new(64, 48_000.0, 4, 1, 0.0).unwrap();
        geq32.param.fill(gain as f32);
        let in32 = make_spectrum_f32(1, 64, 1, 21);
        let out32 = geq32.forward(&in32).unwrap();
        assert!(out32.data.iter().all(|c| c.is_finite()));
        let grad_out32 = mse_grad_f32(&out32, &target_spectrum_f32(1, 64, 1, 21));
        geq32.backward(&in32, &out32, &grad_out32).unwrap();
        assert!(geq32.param_grad.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn svf_boundary_regimes_types_rates_extremes_f64_and_f32() {
    assert!(SvFilter::<f64>::new(0, 48_000.0, 1, 1, SvfType::Lowpass, 0.0).is_err());
    assert!(SvFilter::<f64>::new(64, 0.0, 1, 1, SvfType::Lowpass, 0.0).is_err());
    assert!(SvFilter::<f64>::new(64, 1.5, 1, 1, SvfType::Lowpass, 0.0).is_err());
    assert!(SvFilter::<f64>::new(64, f64::NAN, 1, 1, SvfType::Lowpass, 0.0).is_err());
    assert!(SvFilter::<f64>::new(64, 48_000.0, 0, 1, SvfType::Lowpass, 0.0).is_err());
    assert!(SvFilter::<f64>::new(64, 48_000.0, 1, 0, SvfType::Lowpass, 0.0).is_err());
    assert!(SvFilter::<f64>::new(64, 48_000.0, 1, 1, SvfType::Lowpass, f64::NAN).is_err());

    assert_eq!(SvfType::Lowpass.n_params(), 2);
    assert_eq!(SvfType::Highpass.n_params(), 2);
    assert_eq!(SvfType::Bandpass.n_params(), 2);
    assert_eq!(SvfType::Notch.n_params(), 2);
    assert_eq!(SvfType::Allpass.n_params(), 2);
    assert_eq!(SvfType::Peak.n_params(), 3);
    assert_eq!(SvfType::Lowshelf.n_params(), 3);
    assert_eq!(SvfType::Highshelf.n_params(), 3);

    // MIMO rectangular channel layout + N = 1, 2, 3, 4096 + rates 8k..192k
    for &nfft in &[1usize, 2, 3, 4096] {
        for &fs in &[8_000.0_f64, 44_100.0, 48_000.0, 96_000.0, 192_000.0] {
            let mut svf = SvFilter::<f64>::new(nfft, fs, 3, 2, SvfType::Peak, 40.0).unwrap();
            assert_eq!(svf.input_channels(), 2);
            assert_eq!(svf.output_channels(), 3);
            assert_eq!(svf.n_bins(), nfft / 2 + 1);
            for out_ch in 0..3 {
                for in_ch in 0..2 {
                    svf.param[[0, 0, out_ch, in_ch]] = (500.0 * (out_ch + 1) as f64).min(fs * 0.4);
                    svf.param[[0, 1, out_ch, in_ch]] = 0.5 + 0.3 * in_ch as f64;
                    svf.param[[0, 2, out_ch, in_ch]] = -6.0 + 4.0 * out_ch as f64;
                }
            }
            let input = make_spectrum_f64(2, nfft, 2, 31);
            let out = svf.forward(&input).unwrap();
            assert_eq!(out.data.shape(), &[2, nfft / 2 + 1, 3]);
            assert!(out.data.iter().all(|c| c.is_finite()));
            let grad_out = mse_grad_f64(&out, &target_spectrum_f64(2, nfft, 3, 31));
            let grad_in = svf.backward(&input, &out, &grad_out).unwrap();
            assert_eq!(grad_in.data.shape(), input.data.shape());
            assert!(grad_in.data.iter().all(|c| c.is_finite()));
            assert!(svf.param_grad.iter().all(|v| v.is_finite()));
        }
    }

    // Extremes: DC/Nyquist clamp, Q extremes (R = 0.05..10.0 and R = 1e-6), gain_db = -24, 0, +24
    let mut svf_failures = Vec::new();
    for ty in all_svf_types() {
        for &(fc, r, gain_db) in &[
            (0.0_f64, 0.05, -24.0),
            (48_000.0, 10.0, 24.0),
            (23_952.0, 0.05, 24.0),
            (23_952.0, 1e-6, 0.0),
            (1.0, 1e-6, -24.0),
            (1_000.0, 1.0, 0.0),
        ] {
            let mut svf64 = SvFilter::<f64>::new(64, 48_000.0, 1, 1, ty, 0.0).unwrap();
            svf64.param[[0, 0, 0, 0]] = fc;
            svf64.param[[0, 1, 0, 0]] = r;
            if ty.n_params() > 2 {
                svf64.param[[0, 2, 0, 0]] = gain_db;
            }
            let in64 = make_spectrum_f64(1, 64, 1, 5);
            match svf64.forward(&in64) {
                Err(e) => svf_failures.push(format!(
                    "svf64 forward err {ty:?} ({fc}, {r}, {gain_db}): {e}"
                )),
                Ok(out64) => {
                    if !out64.data.iter().all(|c| c.is_finite()) {
                        svf_failures.push(format!(
                            "svf64 non-finite out {ty:?} ({fc}, {r}, {gain_db})"
                        ));
                    } else {
                        let grad_out64 = mse_grad_f64(&out64, &target_spectrum_f64(1, 64, 1, 5));
                        if let Err(e) = svf64.backward(&in64, &out64, &grad_out64) {
                            svf_failures.push(format!(
                                "svf64 backward err {ty:?} ({fc}, {r}, {gain_db}): {e}"
                            ));
                        } else if !svf64.param_grad.iter().all(|v| v.is_finite()) {
                            svf_failures.push(format!(
                                "svf64 non-finite grad {ty:?} ({fc}, {r}, {gain_db})"
                            ));
                        }
                    }
                }
            }

            let mut svf32 = SvFilter::<f32>::new(64, 48_000.0, 1, 1, ty, 0.0).unwrap();
            svf32.param[[0, 0, 0, 0]] = fc as f32;
            svf32.param[[0, 1, 0, 0]] = r as f32;
            if ty.n_params() > 2 {
                svf32.param[[0, 2, 0, 0]] = gain_db as f32;
            }
            let in32 = make_spectrum_f32(1, 64, 1, 5);
            match svf32.forward(&in32) {
                Err(e) => svf_failures.push(format!(
                    "svf32 forward err {ty:?} ({fc}, {r}, {gain_db}): {e}"
                )),
                Ok(out32) => {
                    if !out32.data.iter().all(|c| c.is_finite()) {
                        svf_failures.push(format!(
                            "svf32 non-finite out {ty:?} ({fc}, {r}, {gain_db})"
                        ));
                    } else {
                        let grad_out32 = mse_grad_f32(&out32, &target_spectrum_f32(1, 64, 1, 5));
                        if let Err(e) = svf32.backward(&in32, &out32, &grad_out32) {
                            svf_failures.push(format!(
                                "svf32 backward err {ty:?} ({fc}, {r}, {gain_db}): {e}"
                            ));
                        } else if !svf32.param_grad.iter().all(|v| v.is_finite()) {
                            svf_failures.push(format!(
                                "svf32 non-finite grad {ty:?} ({fc}, {r}, {gain_db})"
                            ));
                        }
                    }
                }
            }
        }
    }
    assert!(
        svf_failures.is_empty(),
        "SVF failures:\n{}",
        svf_failures.join("\n")
    );
}

// ---------------------------------------------------------------------------
// Gate 3: Proptests & Randomized Differential Tests
// ---------------------------------------------------------------------------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn proptest_peq_forward_linearity_and_backward_matches_fd(
        band_idx in 0usize..3,
        n_sections in 1usize..4,
        n_channels in 1usize..3,
        fs in prop_oneof![Just(8_000.0_f64), Just(44_100.0), Just(48_000.0), Just(96_000.0), Just(192_000.0)],
        fc_raws in prop::collection::vec(-3.5_f64..3.5, 12),
        q_raws in prop::collection::vec(-1.8_f64..2.2, 12),
        gain_raws in prop::collection::vec(-24.0_f64..24.0, 12),
        alias_decay_db in prop_oneof![Just(0.0_f64), Just(40.0)],
        seed in 0u64..1000,
    ) {
        let band_type = [PeqBandType::Peak, PeqBandType::Lowshelf, PeqBandType::Highshelf][band_idx];
        let nfft = 64;
        let mut peq = ParametricEq::<f64>::new(nfft, fs, n_sections, n_channels, band_type, alias_decay_db).unwrap();
        for s in 0..n_sections {
            for ch in 0..n_channels {
                let idx = (s * n_channels + ch) % 12;
                peq.param[[s, 0, ch]] = fc_raws[idx];
                peq.param[[s, 1, ch]] = q_raws[idx];
                peq.param[[s, 2, ch]] = gain_raws[idx];
            }
        }

        let x1 = make_spectrum_f64(2, nfft, n_channels, seed);
        let x2 = make_spectrum_f64(2, nfft, n_channels, seed + 17);
        let y1 = peq.forward(&x1).unwrap();
        let y2 = peq.forward(&x2).unwrap();

        // Linearity: f(a*x1 + b*x2) = a*f(x1) + b*f(x2)
        let alpha = Complex64::new(0.7, -0.3);
        let beta = Complex64::new(-0.4, 0.8);
        let lin_in = DiffTensor::from_array(&x1.data * alpha + &x2.data * beta);
        let lin_out = peq.forward(&lin_in).unwrap();
        let expected_lin = &y1.data * alpha + &y2.data * beta;
        for (a, e) in lin_out.data.iter().zip(expected_lin.iter()) {
            prop_assert!((a - e).norm() < 1e-10 * e.norm().max(1.0));
        }

        // Direct complex frequency response check against Biquad::new product
        let gamma = 10.0_f64.powf(-alias_decay_db.abs() / (20.0 * nfft as f64));
        let unit = DiffTensor::from_array(Array3::from_elem((1, nfft / 2 + 1, n_channels), Complex64::new(1.0, 0.0)));
        let unit_out = peq.forward(&unit).unwrap();
        for ch in 0..n_channels {
            for bin in [0, 7, nfft / 2] {
                let mut h_ref = Complex64::new(1.0, 0.0);
                for s in 0..n_sections {
                    let fc = (1.0 / (1.0 + (-peq.param[[s, 0, ch]]).exp())) * (fs / 2.0);
                    let q = peq.param[[s, 1, ch]].exp().clamp(0.1, 20.0);
                    let g_db = peq.param[[s, 2, ch]].clamp(-60.0, 60.0);
                    let c = IirBiquad::new(map_peq_type(band_type), fc, fs, q, g_db).coefficients();
                    h_ref *= eval_biquad_z([c.b0, c.b1, c.b2], [1.0, c.a1, c.a2], bin, nfft, gamma);
                }
                let actual = unit_out.data[[0, bin, ch]];
                prop_assert!((actual - h_ref).norm() <= 1e-9 * h_ref.norm().max(1.0));
            }
        }

        // Backward parameter gradient & input gradient check against central finite differences
        let target = target_spectrum_f64(2, nfft, n_channels, seed);
        let grad_out = mse_grad_f64(&y1, &target);
        peq.zero_grad();
        let grad_in = peq.backward(&x1, &y1, &grad_out).unwrap();
        let param_grad = peq.param_grad.clone();

        let eps = 1e-6;
        for s in 0..n_sections {
            for p in 0..3 {
                for ch in 0..n_channels {
                    let mut p_plus = peq.clone();
                    p_plus.param[[s, p, ch]] += eps;
                    let l_plus = mse_loss_channel_f64(&p_plus.forward(&x1).unwrap(), &target, ch);
                    let mut p_minus = peq.clone();
                    p_minus.param[[s, p, ch]] -= eps;
                    let l_minus = mse_loss_channel_f64(&p_minus.forward(&x1).unwrap(), &target, ch);
                    let fd = (l_plus - l_minus) / (2.0 * eps);
                    let an = param_grad[[s, p, ch]];
                    let fd_roundoff =
                        16.0 * l_plus.abs().max(l_minus.abs()) * f64::EPSILON / (2.0 * eps);
                    let tol = (1e-4 * fd.abs().max(1.0)).max(fd_roundoff);
                    prop_assert!(
                        (an - fd).abs() <= tol,
                        "PEQ param_grad[{s},{p},{ch}]={an} != fd={fd} (tol={tol})"
                    );
                }
            }
        }

        // Spot-check Wirtinger input gradient: for L = |y - t|^2 and grad_out = 2*(y - t),
        // backward returns grad_in = dL/dx_re + i * dL/dx_im.
        for &(b, bin, ch) in &[(0, 0, 0), (1, 11, n_channels - 1)] {
            let mut xp = x1.data.clone();
            let mut xm = x1.data.clone();
            xp[[b, bin, ch]].re += eps;
            xm[[b, bin, ch]].re -= eps;
            let lp_re =
                mse_loss_channel_f64(&peq.forward(&DiffTensor::from_array(xp)).unwrap(), &target, ch);
            let lm_re =
                mse_loss_channel_f64(&peq.forward(&DiffTensor::from_array(xm)).unwrap(), &target, ch);
            let fd_re = (lp_re - lm_re) / (2.0 * eps);

            let mut xpi = x1.data.clone();
            let mut xmi = x1.data.clone();
            xpi[[b, bin, ch]].im += eps;
            xmi[[b, bin, ch]].im -= eps;
            let lp_im = mse_loss_channel_f64(
                &peq.forward(&DiffTensor::from_array(xpi)).unwrap(),
                &target,
                ch,
            );
            let lm_im = mse_loss_channel_f64(
                &peq.forward(&DiffTensor::from_array(xmi)).unwrap(),
                &target,
                ch,
            );
            let fd_im = (lp_im - lm_im) / (2.0 * eps);

            let g = grad_in.data[[b, bin, ch]];
            let tol_re = (1e-4 * fd_re.abs().max(1.0))
                .max(16.0 * lp_re.abs().max(lm_re.abs()) * f64::EPSILON / (2.0 * eps));
            let tol_im = (1e-4 * fd_im.abs().max(1.0))
                .max(16.0 * lp_im.abs().max(lm_im.abs()) * f64::EPSILON / (2.0 * eps));
            prop_assert!((g.re - fd_re).abs() <= tol_re);
            prop_assert!((g.im - fd_im).abs() <= tol_im);
        }
    }

    #[test]
    fn proptest_peq_priors_invariants_and_fd(
        n_sections in 1usize..6,
        n_channels in 1usize..4,
        gains in prop::collection::vec(-20.0_f64..20.0, 24),
        shift in -5.0_f64..5.0,
    ) {
        let mut param = ArrayD::<f64>::zeros(IxDyn(&[n_sections, 3, n_channels]));
        for k in 0..n_sections {
            for ch in 0..n_channels {
                // Avoid exact 0 so sparsity subgradient is unique
                let g = gains[(k * n_channels + ch) % 24];
                param[[k, 2, ch]] = if g.abs() < 0.05 { 0.25 } else { g };
            }
        }

        let sm = peq_smoothness_penalty(&param).unwrap();
        let sp = peq_sparsity_penalty(&param).unwrap();
        prop_assert!(sm >= 0.0);
        prop_assert!(sp >= 0.0);

        // Smoothness shift invariance: adding constant to all gains preserves smoothness
        let mut shifted = param.clone();
        for k in 0..n_sections {
            for ch in 0..n_channels {
                shifted[[k, 2, ch]] += shift;
            }
        }
        let sm_shifted = peq_smoothness_penalty(&shifted).unwrap();
        prop_assert!((sm - sm_shifted).abs() < 1e-11 * sm.max(1.0));

        // Gradients match finite differences
        let g_sm = peq_smoothness_penalty_backward(&param).unwrap();
        let g_sp = peq_sparsity_penalty_backward(&param).unwrap();
        let eps = 1e-6;
        for k in 0..n_sections {
            for p in 0..3 {
                for ch in 0..n_channels {
                    let mut pp = param.clone();
                    let mut pm = param.clone();
                    pp[[k, p, ch]] += eps;
                    pm[[k, p, ch]] -= eps;
                    let fd_sm = (peq_smoothness_penalty(&pp).unwrap()
                        - peq_smoothness_penalty(&pm).unwrap())
                        / (2.0 * eps);
                    let fd_sp = (peq_sparsity_penalty(&pp).unwrap()
                        - peq_sparsity_penalty(&pm).unwrap())
                        / (2.0 * eps);
                    prop_assert!((g_sm[[k, p, ch]] - fd_sm).abs() < 1e-6);
                    prop_assert!((g_sp[[k, p, ch]] - fd_sp).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn proptest_geq_forward_and_backward_match_fd(
        n_bands in 1usize..11,
        n_channels in 1usize..3,
        fs in prop_oneof![Just(8_000.0_f64), Just(44_100.0), Just(48_000.0), Just(192_000.0)],
        gains in prop::collection::vec(0.1_f64..8.0, 30),
        alias_decay_db in prop_oneof![Just(0.0_f64), Just(30.0)],
        seed in 0u64..1000,
    ) {
        let nfft = 64;
        let mut geq = GraphicEq::<f64>::new(nfft, fs, n_bands, n_channels, alias_decay_db).unwrap();
        for b in 0..n_bands {
            for ch in 0..n_channels {
                geq.param[[b, ch]] = gains[(b * n_channels + ch) % 30];
            }
        }

        // Verify constant-Q octave center frequency spacing below Nyquist clamp
        for w in geq.frequencies.windows(2) {
            prop_assert!(w[1] >= w[0]);
            if w[1] < fs * 0.499 - 1e-6 {
                prop_assert!((w[1] / w[0] - 2.0).abs() < 1e-12);
            }
        }

        // Direct reference check on unit spectrum
        let gamma = 10.0_f64.powf(-alias_decay_db.abs() / (20.0 * nfft as f64));
        let unit = DiffTensor::from_array(Array3::from_elem((1, nfft / 2 + 1, n_channels), Complex64::new(1.0, 0.0)));
        let unit_out = geq.forward(&unit).unwrap();
        for ch in 0..n_channels {
            for bin in [0, 9, nfft / 2] {
                let mut h_ref = Complex64::new(1.0, 0.0);
                for (b, &fc) in geq.frequencies.iter().enumerate() {
                    let g_db = 20.0 * geq.param[[b, ch]].log10();
                    let c = IirBiquad::new(BiquadFilterType::Peak, fc, fs, DEFAULT_Q, g_db).coefficients();
                    h_ref *= eval_biquad_z([c.b0, c.b1, c.b2], [1.0, c.a1, c.a2], bin, nfft, gamma);
                }
                let actual = unit_out.data[[0, bin, ch]];
                prop_assert!((actual - h_ref).norm() <= 1e-9 * h_ref.norm().max(1.0));
            }
        }

        let x = make_spectrum_f64(2, nfft, n_channels, seed);
        let y = geq.forward(&x).unwrap();
        let target = target_spectrum_f64(2, nfft, n_channels, seed);
        let grad_out = mse_grad_f64(&y, &target);
        geq.zero_grad();
        let grad_in = geq.backward(&x, &y, &grad_out).unwrap();
        let param_grad = geq.param_grad.clone();

        let eps = 1e-5;
        for b in 0..n_bands {
            for ch in 0..n_channels {
                let mut gp = geq.clone();
                gp.param[[b, ch]] += eps;
                let lp = mse_loss_f64(&gp.forward(&x).unwrap(), &target);
                let mut gm = geq.clone();
                gm.param[[b, ch]] -= eps;
                let lm = mse_loss_f64(&gm.forward(&x).unwrap(), &target);
                let fd = (lp - lm) / (2.0 * eps);
                let an = param_grad[[b, ch]];
                prop_assert!(
                    (an - fd).abs() <= 1e-4 * fd.abs().max(1.0),
                    "GEQ param_grad[{b},{ch}]={an} != fd={fd}"
                );
            }
        }
        prop_assert!(grad_in.data.iter().all(|c| c.is_finite()));
    }

    #[test]
    fn proptest_svf_coefficients_response_and_backward_match_fd(
        ty_idx in 0usize..8,
        n_out in 1usize..3,
        n_in in 1usize..3,
        fs in prop_oneof![Just(8_000.0_f64), Just(44_100.0), Just(48_000.0), Just(192_000.0)],
        fc_fracs in prop::collection::vec(0.02_f64..0.45, 9),
        r_vals in prop::collection::vec(0.1_f64..3.0, 9),
        gain_dbs in prop::collection::vec(-20.0_f64..20.0, 9),
        alias_decay_db in prop_oneof![Just(0.0_f64), Just(40.0)],
        seed in 0u64..1000,
    ) {
        let ty = all_svf_types()[ty_idx];
        let nfft = 64;
        let mut svf = SvFilter::<f64>::new(nfft, fs, n_out, n_in, ty, alias_decay_db).unwrap();
        let n_params = ty.n_params();
        for o in 0..n_out {
            for i in 0..n_in {
                let idx = (o * n_in + i) % 9;
                svf.param[[0, 0, o, i]] = (fc_fracs[idx] * fs).max(5.0);
                svf.param[[0, 1, o, i]] = r_vals[idx];
                if n_params > 2 {
                    svf.param[[0, 2, o, i]] = gain_dbs[idx];
                }
            }
        }

        // Compare channel (0,0) coefficients() with forward on unit impulse spectrum & RefSvfFilter
        let (b, a) = svf.coefficients();
        let ref_svf = RefSvfFilter::new(
            map_svf_type(ty),
            svf.param[[0, 0, 0, 0]],
            fs,
            1.0 / svf.param[[0, 1, 0, 0]],
            if n_params > 2 { svf.param[[0, 2, 0, 0]] } else { 0.0 },
        );
        let gamma = 10.0_f64.powf(-alias_decay_db.abs() / (20.0 * nfft as f64));
        let unit = DiffTensor::from_array(Array3::from_elem((1, nfft / 2 + 1, n_in), Complex64::new(1.0, 0.0)));
        let unit_out = svf.forward(&unit).unwrap();
        if n_in == 1 {
            for bin in [0, 5, 19, nfft / 2] {
                let h_c = eval_biquad_z(b, a, bin, nfft, gamma);
                let actual = unit_out.data[[0, bin, 0]];
                prop_assert!((actual - h_c).norm() <= 1e-10 * h_c.norm().max(1.0));
                if alias_decay_db == 0.0 && bin < nfft / 2 {
                    let freq = (bin as f64) * fs / (nfft as f64);
                    let h_ref = ref_svf.response_at(freq);
                    prop_assert!((actual - h_ref).norm() <= 1e-8 * h_ref.norm().max(1.0));
                }
            }
        }
        if ty == SvfType::Allpass && alias_decay_db == 0.0 && n_in == 1 {
            for bin in 0..=nfft / 2 {
                prop_assert!((unit_out.data[[0, bin, 0]].norm() - 1.0).abs() < 1e-9);
            }
        }

        // Backward check against central finite differences for all parameters and grad_input
        let x = make_spectrum_f64(2, nfft, n_in, seed);
        let y = svf.forward(&x).unwrap();
        let target = target_spectrum_f64(2, nfft, n_out, seed);
        let grad_out = mse_grad_f64(&y, &target);
        svf.zero_grad();
        let grad_in = svf.backward(&x, &y, &grad_out).unwrap();
        let param_grad = svf.param_grad.clone();

        for o in 0..n_out {
            for i in 0..n_in {
                for p in 0..n_params {
                    let eps = if p == 0 {
                        (svf.param[[0, 0, o, i]] * 1e-5).max(1e-3)
                    } else {
                        1e-5
                    };
                    let mut sp = svf.clone();
                    sp.param[[0, p, o, i]] += eps;
                    let lp = mse_loss_f64(&sp.forward(&x).unwrap(), &target);
                    let mut sm = svf.clone();
                    sm.param[[0, p, o, i]] -= eps;
                    let lm = mse_loss_f64(&sm.forward(&x).unwrap(), &target);
                    let fd = (lp - lm) / (2.0 * eps);
                    let an = param_grad[[0, p, o, i]];
                    prop_assert!(
                        (an - fd).abs() <= 1e-4 * fd.abs().max(1.0),
                        "SVF {ty:?} param_grad[0,{p},{o},{i}]={an} != fd={fd}"
                    );
                }
            }
        }

        let eps_x = 1e-6;
        for &(b, bin, i) in &[(0, 0, 0), (1, 13, n_in - 1)] {
            let mut xp = x.data.clone();
            let mut xm = x.data.clone();
            xp[[b, bin, i]].re += eps_x;
            xm[[b, bin, i]].re -= eps_x;
            let fd_re = (mse_loss_f64(&svf.forward(&DiffTensor::from_array(xp)).unwrap(), &target)
                - mse_loss_f64(&svf.forward(&DiffTensor::from_array(xm)).unwrap(), &target))
                / (2.0 * eps_x);

            let mut xpi = x.data.clone();
            let mut xmi = x.data.clone();
            xpi[[b, bin, i]].im += eps_x;
            xmi[[b, bin, i]].im -= eps_x;
            let fd_im = (mse_loss_f64(&svf.forward(&DiffTensor::from_array(xpi)).unwrap(), &target)
                - mse_loss_f64(&svf.forward(&DiffTensor::from_array(xmi)).unwrap(), &target))
                / (2.0 * eps_x);

            let g = grad_in.data[[b, bin, i]];
            prop_assert!((g.re - fd_re).abs() <= 1e-4 * fd_re.abs().max(1.0));
            prop_assert!((g.im - fd_im).abs() <= 1e-4 * fd_im.abs().max(1.0));
        }
    }
}

#[test]
fn f32_backward_matches_finite_differences_across_peq_geq_svf() {
    let nfft = 32;
    let fs = 48_000.0_f32;
    let x = make_spectrum_f32(1, nfft, 1, 99);
    let target = target_spectrum_f32(1, nfft, 1, 99);

    // ParametricEq f32
    for band_type in [
        PeqBandType::Peak,
        PeqBandType::Lowshelf,
        PeqBandType::Highshelf,
    ] {
        let mut peq = ParametricEq::<f32>::new(nfft, fs, 1, 1, band_type, 0.0).unwrap();
        peq.param[[0, 0, 0]] = -1.2;
        peq.param[[0, 1, 0]] = 0.4;
        peq.param[[0, 2, 0]] = 4.5;
        let y = peq.forward(&x).unwrap();
        let grad_out = mse_grad_f32(&y, &target);
        peq.zero_grad();
        peq.backward(&x, &y, &grad_out).unwrap();
        let eps = 1e-3_f32;
        for p in 0..3 {
            let mut pp = peq.clone();
            pp.param[[0, p, 0]] += eps;
            let lp = mse_loss_f32(&pp.forward(&x).unwrap(), &target);
            let mut pm = peq.clone();
            pm.param[[0, p, 0]] -= eps;
            let lm = mse_loss_f32(&pm.forward(&x).unwrap(), &target);
            let fd = (lp - lm) / (2.0 * eps);
            let an = peq.param_grad[[0, p, 0]];
            assert!(
                (an - fd).abs() <= 5e-2 * fd.abs().max(1.0),
                "PEQ f32 {band_type:?} p={p}: an={an} fd={fd}"
            );
        }
    }

    // GraphicEq f32
    let mut geq = GraphicEq::<f32>::new(nfft, fs, 6, 1, 0.0).unwrap();
    geq.param[[3, 0]] = 1.6;
    geq.param[[5, 0]] = 0.7;
    let y = geq.forward(&x).unwrap();
    let grad_out = mse_grad_f32(&y, &target);
    geq.zero_grad();
    geq.backward(&x, &y, &grad_out).unwrap();
    let eps = 1e-3_f32;
    for b in [3, 5] {
        let mut gp = geq.clone();
        gp.param[[b, 0]] += eps;
        let lp = mse_loss_f32(&gp.forward(&x).unwrap(), &target);
        let mut gm = geq.clone();
        gm.param[[b, 0]] -= eps;
        let lm = mse_loss_f32(&gm.forward(&x).unwrap(), &target);
        let fd = (lp - lm) / (2.0 * eps);
        let an = geq.param_grad[[b, 0]];
        assert!(
            (an - fd).abs() <= 5e-2 * fd.abs().max(1.0),
            "GEQ f32 b={b}: an={an} fd={fd}"
        );
    }

    // SvFilter f32 across all 8 types
    for ty in all_svf_types() {
        let mut svf = SvFilter::<f32>::new(nfft, fs, 1, 1, ty, 0.0).unwrap();
        svf.param[[0, 0, 0, 0]] = 1_500.0;
        svf.param[[0, 1, 0, 0]] = 0.8;
        if ty.n_params() > 2 {
            svf.param[[0, 2, 0, 0]] = 5.0;
        }
        let y = svf.forward(&x).unwrap();
        let grad_out = mse_grad_f32(&y, &target);
        svf.zero_grad();
        svf.backward(&x, &y, &grad_out).unwrap();
        for p in 0..ty.n_params() {
            let eps = if p == 0 { 1.0_f32 } else { 1e-3_f32 };
            let mut sp = svf.clone();
            sp.param[[0, p, 0, 0]] += eps;
            let lp = mse_loss_f32(&sp.forward(&x).unwrap(), &target);
            let mut sm = svf.clone();
            sm.param[[0, p, 0, 0]] -= eps;
            let lm = mse_loss_f32(&sm.forward(&x).unwrap(), &target);
            let fd = (lp - lm) / (2.0 * eps);
            let an = svf.param_grad[[0, p, 0, 0]];
            assert!(
                (an - fd).abs() <= 5e-2 * fd.abs().max(1.0),
                "SVF f32 {ty:?} p={p}: an={an} fd={fd}"
            );
        }
    }
}

#[test]
fn nonfinite_params_and_scalars_are_rejected_consistently() {
    let nfft = 32;
    let fs = 48_000.0_f64;
    let x = make_spectrum_f64(1, nfft, 1, 13);

    // ParametricEq: non-finite param (NaN, +Inf, -Inf), fs, or alias_decay_db
    for band_type in [
        PeqBandType::Peak,
        PeqBandType::Lowshelf,
        PeqBandType::Highshelf,
    ] {
        let base = ParametricEq::<f64>::new(nfft, fs, 1, 1, band_type, 0.0).unwrap();
        let valid_out = base.forward(&x).unwrap();

        for p in 0..3 {
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut peq = base.clone();
                peq.param[[0, p, 0]] = bad;
                assert!(peq.forward(&x).is_err());
                assert!(peq.backward(&x, &valid_out, &valid_out).is_err());
                assert!(peq.param_grad.iter().all(|&g| g == 0.0));
            }
        }

        let mut bad_fs = base.clone();
        bad_fs.fs = f64::NAN;
        assert!(bad_fs.forward(&x).is_err());
        assert!(bad_fs.backward(&x, &valid_out, &valid_out).is_err());

        let mut bad_decay = base.clone();
        bad_decay.alias_decay_db = f64::INFINITY;
        assert!(bad_decay.forward(&x).is_err());
        assert!(bad_decay.backward(&x, &valid_out, &valid_out).is_err());
    }

    // PEQ priors: non-finite param must error
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut p = ArrayD::<f64>::zeros(IxDyn(&[2, 3, 1]));
        p[[0, 2, 0]] = bad;
        assert!(peq_smoothness_penalty(&p).is_err());
        assert!(peq_smoothness_penalty_backward(&p).is_err());
        assert!(peq_sparsity_penalty(&p).is_err());
        assert!(peq_sparsity_penalty_backward(&p).is_err());
    }

    // GraphicEq: non-finite param, fs, or alias_decay_db
    let base_geq = GraphicEq::<f64>::new(nfft, fs, 4, 1, 0.0).unwrap();
    let valid_geq_out = base_geq.forward(&x).unwrap();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut geq = base_geq.clone();
        geq.param[[1, 0]] = bad;
        assert!(geq.forward(&x).is_err());
        assert!(geq.backward(&x, &valid_geq_out, &valid_geq_out).is_err());
        assert!(geq.param_grad.iter().all(|&g| g == 0.0));
    }

    // SvFilter: non-finite param (including gain_db = +Inf on Peak/Shelves)
    for ty in all_svf_types() {
        let base_svf = SvFilter::<f64>::new(nfft, fs, 1, 1, ty, 0.0).unwrap();
        let valid_svf_out = base_svf.forward(&x).unwrap();
        for p in 0..ty.n_params() {
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut svf = base_svf.clone();
                svf.param[[0, p, 0, 0]] = bad;
                assert!(svf.forward(&x).is_err());
                assert!(svf.backward(&x, &valid_svf_out, &valid_svf_out).is_err());
                assert!(svf.param_grad.iter().all(|&g| g == 0.0));
            }
        }
    }
}

#[test]
fn gate2_peq_steep_lowshelf_backward_regression() {
    let nfft = 64;
    let fs = 8_000.0_f64;
    // Scale amplitude to keep cascaded Q=18, +24 dB shelf MSE O(1) so eps=1e-6 FD avoids f64 cancellation.
    let x = DiffTensor::from_array(make_spectrum_f64(2, nfft, 2, 193).data.mapv(|c| c * 1e-2));
    let target =
        DiffTensor::from_array(target_spectrum_f64(2, nfft, 2, 193).data.mapv(|c| c * 1e-2));

    for &(fc_raw, q_raw, gain_raw) in &[(-0.5_f64, 2.0, -24.0), (1.2, 2.9, 24.0), (-2.5, 2.5, 18.0)]
    {
        let mut peq = ParametricEq::<f64>::new(nfft, fs, 2, 2, PeqBandType::Lowshelf, 0.0).unwrap();
        for s in 0..2 {
            for ch in 0..2 {
                peq.param[[s, 0, ch]] = fc_raw + 0.15 * (s as f64) - 0.1 * (ch as f64);
                peq.param[[s, 1, ch]] = q_raw - 0.1 * (ch as f64);
                peq.param[[s, 2, ch]] = gain_raw * if ch == 0 { 1.0 } else { -0.75 };
            }
        }

        let y = peq.forward(&x).unwrap();
        let grad_out = mse_grad_f64(&y, &target);
        peq.zero_grad();
        let grad_in = peq.backward(&x, &y, &grad_out).unwrap();
        let param_grad = peq.param_grad.clone();

        let eps = 1e-6;
        for s in 0..2 {
            for p in 0..3 {
                for ch in 0..2 {
                    let mut p_plus = peq.clone();
                    p_plus.param[[s, p, ch]] += eps;
                    let l_plus = mse_loss_f64(&p_plus.forward(&x).unwrap(), &target);
                    let mut p_minus = peq.clone();
                    p_minus.param[[s, p, ch]] -= eps;
                    let l_minus = mse_loss_f64(&p_minus.forward(&x).unwrap(), &target);
                    let fd = (l_plus - l_minus) / (2.0 * eps);
                    let an = param_grad[[s, p, ch]];
                    assert!(
                        (an - fd).abs() <= 1e-4 * fd.abs().max(1.0),
                        "steep Lowshelf param_grad[{s},{p},{ch}]={an} != fd={fd}"
                    );
                }
            }
        }

        for &(b, bin, ch) in &[(0, 0, 0), (1, 11, 1)] {
            let mut xp = x.data.clone();
            let mut xm = x.data.clone();
            xp[[b, bin, ch]].re += eps;
            xm[[b, bin, ch]].re -= eps;
            let fd_re = (mse_loss_f64(&peq.forward(&DiffTensor::from_array(xp)).unwrap(), &target)
                - mse_loss_f64(&peq.forward(&DiffTensor::from_array(xm)).unwrap(), &target))
                / (2.0 * eps);

            let mut xpi = x.data.clone();
            let mut xmi = x.data.clone();
            xpi[[b, bin, ch]].im += eps;
            xmi[[b, bin, ch]].im -= eps;
            let fd_im =
                (mse_loss_f64(&peq.forward(&DiffTensor::from_array(xpi)).unwrap(), &target)
                    - mse_loss_f64(&peq.forward(&DiffTensor::from_array(xmi)).unwrap(), &target))
                    / (2.0 * eps);

            let g = grad_in.data[[b, bin, ch]];
            assert!((g.re - fd_re).abs() <= 1e-4 * fd_re.abs().max(1.0));
            assert!((g.im - fd_im).abs() <= 1e-4 * fd_im.abs().max(1.0));
        }
    }
}
