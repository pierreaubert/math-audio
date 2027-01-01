#![allow(
    clippy::cast_precision_loss,
    reason = "test indices and FFT sizes fit cleanly in f32/f64"
)]

use approx::assert_abs_diff_eq;
use math_audio_autodiff::delay::Delay;
use math_audio_autodiff::fft::{Fft, FftAntiAlias, FftPlans, FftScalar, Ifft, IfftAntiAlias};
use math_audio_autodiff::iir::biquad::Biquad;
use math_audio_autodiff::module::DiffModule;
use math_audio_autodiff::tensor::DiffTensor;
use math_audio_iir_fir::BiquadFilterType;
use ndarray::{Array1, Array2, Array3, Array4, IxDyn};
use num_complex::Complex;
use proptest::prelude::*;
use std::sync::Arc;

fn is_packed_endpoint(nfft: usize, bin: usize) -> bool {
    bin == 0 || (nfft.is_multiple_of(2) && bin == nfft / 2)
}

fn real_inner_product<T: FftScalar>(a: &DiffTensor<T>, b: &DiffTensor<T>) -> T {
    assert_eq!(a.data.shape(), b.data.shape());
    a.data
        .iter()
        .zip(b.data.iter())
        .map(|(x, y)| x.re * y.re + x.im * y.im)
        .sum()
}

fn packed_spectrum_from_raw<T: FftScalar>(
    batch: usize,
    nfft: usize,
    channels: usize,
    raw: &[T],
) -> DiffTensor<T> {
    let n_bins = nfft / 2 + 1;
    let mut data = Array3::<Complex<T>>::zeros((batch, n_bins, channels));
    let mut idx = 0;
    for b in 0..batch {
        for k in 0..n_bins {
            for c in 0..channels {
                let re = raw[idx % raw.len()];
                let im = if is_packed_endpoint(nfft, k) {
                    T::zero()
                } else {
                    raw[(idx + 1) % raw.len()]
                };
                data[[b, k, c]] = Complex::new(re, im);
                idx += 2;
            }
        }
    }
    DiffTensor::from_array(data)
}

fn full_complex_tensor<T: FftScalar>(
    batch: usize,
    mid: usize,
    channels: usize,
    raw: &[T],
) -> DiffTensor<T> {
    let mut data = Array3::<Complex<T>>::zeros((batch, mid, channels));
    let mut idx = 0;
    for b in 0..batch {
        for m in 0..mid {
            for c in 0..channels {
                let re = raw[idx % raw.len()];
                let im = raw[(idx + 1) % raw.len()];
                data[[b, m, c]] = Complex::new(re, im);
                idx += 2;
            }
        }
    }
    DiffTensor::from_array(data)
}

fn assert_vjp_matches_central_fd<M: DiffModule<f64>>(
    module: &mut M,
    input: &DiffTensor<f64>,
    grad_output: &DiffTensor<f64>,
    nfft: usize,
    packed_spectrum_input: bool,
    tol: f64,
) {
    let output = module.forward(input).expect("forward should succeed");
    let analytical = module
        .backward(input, &output, grad_output)
        .expect("backward should succeed");
    assert_eq!(analytical.data.shape(), input.data.shape());

    let eps = 1e-6_f64;
    let shape = input.data.shape();
    let (batch, mid, channels) = (shape[0], shape[1], shape[2]);

    for b in 0..batch {
        for m in 0..mid {
            for c in 0..channels {
                for imag in [false, true] {
                    if packed_spectrum_input && imag && is_packed_endpoint(nfft, m) {
                        assert_abs_diff_eq!(analytical.data[[b, m, c]].im, 0.0, epsilon = 1e-12);
                        continue;
                    }
                    let mut plus = input.clone();
                    let mut minus = input.clone();
                    if imag {
                        plus.data[[b, m, c]].im += eps;
                        minus.data[[b, m, c]].im -= eps;
                    } else {
                        plus.data[[b, m, c]].re += eps;
                        minus.data[[b, m, c]].re -= eps;
                    }
                    let lp = real_inner_product(
                        &module.forward(&plus).expect("plus forward"),
                        grad_output,
                    );
                    let lm = real_inner_product(
                        &module.forward(&minus).expect("minus forward"),
                        grad_output,
                    );
                    let fd = (lp - lm) / (2.0 * eps);
                    let actual = if imag {
                        analytical.data[[b, m, c]].im
                    } else {
                        analytical.data[[b, m, c]].re
                    };
                    assert!(
                        (actual - fd).abs() <= tol,
                        "FD mismatch at [{b},{m},{c}] imag={imag}: analytical={actual}, fd={fd}"
                    );
                }
            }
        }
    }
}

// ============================================================================
// Gate 2: Boundary regimes, extreme scales, pipelines, error handling, metadata
// ============================================================================

#[test]
fn gate2_construction_panics_on_invalid_config() {
    assert!(std::panic::catch_unwind(|| Fft::<f64>::new(0)).is_err());
    assert!(std::panic::catch_unwind(|| Fft::<f64>::with_channels(8, 0)).is_err());
    assert!(std::panic::catch_unwind(|| Ifft::<f64>::new(0)).is_err());
    assert!(std::panic::catch_unwind(|| Ifft::<f64>::with_channels(8, 0)).is_err());
    assert!(std::panic::catch_unwind(|| FftAntiAlias::<f64>::new(0, 60.0)).is_err());
    assert!(std::panic::catch_unwind(|| FftAntiAlias::<f64>::with_channels(8, 0, 60.0)).is_err());
    assert!(std::panic::catch_unwind(|| FftAntiAlias::<f64>::new(8, f64::NAN)).is_err());
    assert!(std::panic::catch_unwind(|| FftAntiAlias::<f32>::new(8, f32::INFINITY)).is_err());
    assert!(std::panic::catch_unwind(|| IfftAntiAlias::<f64>::new(0, 60.0)).is_err());
    assert!(std::panic::catch_unwind(|| IfftAntiAlias::<f64>::with_channels(8, 0, 60.0)).is_err());
    assert!(std::panic::catch_unwind(|| IfftAntiAlias::<f64>::new(8, f64::NAN)).is_err());
    assert!(std::panic::catch_unwind(|| IfftAntiAlias::<f32>::new(8, f32::NEG_INFINITY)).is_err());
}

#[test]
fn gate2_scalar_copy_rejects_mismatched_lengths_in_release() {
    let src64 = vec![Complex::new(1.0_f64, 2.0); 4];
    let mut dst64_short = vec![0.0_f64; 3];
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            f64::copy_real_parts(&src64, &mut dst64_short);
        }))
        .is_err()
    );

    let src_real64 = vec![1.0_f64; 4];
    let mut dst64_complex_short = vec![Complex::new(0.0_f64, 0.0); 2];
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            f64::store_real_as_complex(&src_real64, &mut dst64_complex_short, 1.0);
        }))
        .is_err()
    );

    let src32 = vec![Complex::new(1.0_f32, 2.0); 4];
    let mut dst32_short = vec![0.0_f32; 2];
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            f32::copy_real_parts(&src32, &mut dst32_short);
        }))
        .is_err()
    );

    let src_real32 = vec![1.0_f32; 4];
    let mut dst32_complex_short = vec![Complex::new(0.0_f32, 0.0); 2];
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            f32::store_real_as_complex(&src_real32, &mut dst32_complex_short, 1.0);
        }))
        .is_err()
    );
}

#[test]
fn gate2_sizes_1_to_4096_and_multichannel_roundtrip_and_adjoints() {
    for nfft in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 4096] {
        for channels in [1usize, 2, 4] {
            let mut fft = Fft::<f64>::with_channels(nfft, channels);
            let mut ifft = Ifft::<f64>::with_channels(nfft, channels);
            let mut fft_aa = FftAntiAlias::<f64>::with_channels(nfft, channels, 20.0);
            let mut ifft_aa = IfftAntiAlias::<f64>::with_channels(nfft, channels, 20.0);

            assert_eq!(fft.input_channels(), channels);
            assert_eq!(fft.output_channels(), channels);
            assert_eq!(fft.n_bins(), nfft / 2 + 1);
            assert!(fft.parameters().is_empty());
            assert!(fft.parameters_mut().is_empty());
            assert!(fft.gradients().is_empty());
            fft.zero_grad();

            assert_eq!(ifft.input_channels(), channels);
            assert_eq!(ifft.output_channels(), channels);
            assert_eq!(ifft.n_bins(), nfft / 2 + 1);
            assert!(ifft.parameters().is_empty());
            assert!(ifft.parameters_mut().is_empty());
            assert!(ifft.gradients().is_empty());
            ifft.zero_grad();

            assert_eq!(fft_aa.input_channels(), channels);
            assert_eq!(fft_aa.output_channels(), channels);
            assert_eq!(fft_aa.n_bins(), nfft / 2 + 1);
            assert!(fft_aa.parameters().is_empty());
            assert!(fft_aa.parameters_mut().is_empty());
            assert!(fft_aa.gradients().is_empty());
            fft_aa.zero_grad();

            assert_eq!(ifft_aa.input_channels(), channels);
            assert_eq!(ifft_aa.output_channels(), channels);
            assert_eq!(ifft_aa.n_bins(), nfft / 2 + 1);
            assert!(ifft_aa.parameters().is_empty());
            assert!(ifft_aa.parameters_mut().is_empty());
            assert!(ifft_aa.gradients().is_empty());
            ifft_aa.zero_grad();

            let input =
                DiffTensor::from_array(Array3::from_shape_fn((2, nfft, channels), |(b, t, c)| {
                    let x = ((b * 11 + t * 7 + c * 3) as f64 * 0.31).sin();
                    Complex::new(x, 0.0)
                }));

            let spec = fft.forward(&input).unwrap();
            let rec = ifft.forward(&spec).unwrap();
            for (a, b) in input.data.iter().zip(rec.data.iter()) {
                assert_abs_diff_eq!(a.re, b.re, epsilon = 1e-10);
            }

            let spec_aa = fft_aa.forward(&input).unwrap();
            let rec_aa = ifft_aa.forward(&spec_aa).unwrap();
            for (a, b) in input.data.iter().zip(rec_aa.data.iter()) {
                assert_abs_diff_eq!(a.re, b.re, epsilon = 1e-9);
            }

            // Adjoint identity <J x, y> == <x, J^T y> even at N=4096
            let y_spec = DiffTensor::from_array(Array3::from_shape_fn(
                (2, nfft / 2 + 1, channels),
                |(b, k, c)| {
                    let phase = (b * 5 + k * 13 + c * 7) as f64 * 0.17;
                    Complex::new(phase.cos(), phase.sin())
                },
            ));
            let jt_y = fft.backward(&input, &spec, &y_spec).unwrap();
            let lhs = real_inner_product(&spec, &y_spec);
            let rhs = real_inner_product(&input, &jt_y);
            assert_abs_diff_eq!(lhs, rhs, epsilon = 1e-8 * (nfft as f64));

            let jt_y_aa = fft_aa.backward(&input, &spec_aa, &y_spec).unwrap();
            let lhs_aa = real_inner_product(&spec_aa, &y_spec);
            let rhs_aa = real_inner_product(&input, &jt_y_aa);
            assert_abs_diff_eq!(lhs_aa, rhs_aa, epsilon = 1e-8 * (nfft as f64));
        }
    }
}

#[test]
fn gate2_dc_only_and_nyquist_only_spectra() {
    for nfft in [2usize, 4, 6, 8, 16] {
        let n_bins = nfft / 2 + 1;
        let fft = Fft::<f64>::new(nfft);
        let ifft = Ifft::<f64>::new(nfft);

        // DC-only: X[0] = N * A, others = 0 => constant signal A
        let mut dc_spec = Array1::<Complex<f64>>::zeros(n_bins);
        dc_spec[0] = Complex::new(2.5 * nfft as f64, 0.0);
        let dc_time = ifft
            .forward(&DiffTensor::from_array(dc_spec.clone()))
            .unwrap();
        for s in &dc_time.data {
            assert_abs_diff_eq!(s.re, 2.5, epsilon = 1e-12);
            assert_abs_diff_eq!(s.im, 0.0, epsilon = 1e-12);
        }
        let dc_back = fft.forward(&dc_time).unwrap();
        assert_abs_diff_eq!(dc_back.data[0].re, dc_spec[0].re, epsilon = 1e-11);
        for k in 1..n_bins {
            assert_abs_diff_eq!(dc_back.data[k].norm(), 0.0, epsilon = 1e-11);
        }

        // Nyquist-only (even N): X[N/2] = N * A, others = 0 => alternating +A, -A
        let mut nyq_spec = Array1::<Complex<f64>>::zeros(n_bins);
        nyq_spec[nfft / 2] = Complex::new(1.5 * nfft as f64, 0.0);
        let nyq_time = ifft
            .forward(&DiffTensor::from_array(nyq_spec.clone()))
            .unwrap();
        for (t, s) in nyq_time.data.iter().enumerate() {
            let expected = if t % 2 == 0 { 1.5 } else { -1.5 };
            assert_abs_diff_eq!(s.re, expected, epsilon = 1e-12);
            assert_abs_diff_eq!(s.im, 0.0, epsilon = 1e-12);
        }
        let nyq_back = fft.forward(&nyq_time).unwrap();
        for k in 0..n_bins {
            if k == nfft / 2 {
                assert_abs_diff_eq!(nyq_back.data[k].re, nyq_spec[k].re, epsilon = 1e-11);
                assert_abs_diff_eq!(nyq_back.data[k].im, 0.0, epsilon = 1e-11);
            } else {
                assert_abs_diff_eq!(nyq_back.data[k].norm(), 0.0, epsilon = 1e-11);
            }
        }
    }
}

#[test]
fn gate2_magnitude_scales_silence_denormal_tiny_huge() {
    let nfft = 16;
    let fft = Fft::<f64>::new(nfft);
    let ifft = Ifft::<f64>::new(nfft);
    let fft_aa = FftAntiAlias::<f64>::new(nfft, 20.0);
    let ifft_aa = IfftAntiAlias::<f64>::new(nfft, 20.0);

    for scale in [0.0_f64, 1e-30, 1e-7, 1.0, 1e6, -1e6] {
        let input = DiffTensor::from_array(Array1::from_iter(
            (0..nfft).map(|t| Complex::new(scale * ((t as f64 * 0.4).sin() - 0.25), 0.0)),
        ));
        let spec = fft.forward(&input).unwrap();
        let rec = ifft.forward(&spec).unwrap();
        let tol = (scale.abs() * 1e-12).max(1e-40);
        for (a, b) in input.data.iter().zip(rec.data.iter()) {
            assert_abs_diff_eq!(a.re, b.re, epsilon = tol);
        }

        let spec_aa = fft_aa.forward(&input).unwrap();
        let rec_aa = ifft_aa.forward(&spec_aa).unwrap();
        for (a, b) in input.data.iter().zip(rec_aa.data.iter()) {
            assert_abs_diff_eq!(a.re, b.re, epsilon = tol * 10.0);
        }
    }

    // f32 denormal / tiny / huge
    let fft32 = Fft::<f32>::new(nfft);
    let ifft32 = Ifft::<f32>::new(nfft);
    for scale in [0.0_f32, 1e-30, 1e-7, 1.0, 1e6] {
        let input = DiffTensor::from_array(Array1::from_iter(
            (0..nfft).map(|t| Complex::new(scale * (t as f32 * 0.4).sin(), 0.0)),
        ));
        let spec = fft32.forward(&input).unwrap();
        let rec = ifft32.forward(&spec).unwrap();
        let tol = (scale.abs() * 1e-5).max(1e-35);
        for (a, b) in input.data.iter().zip(rec.data.iter()) {
            assert_abs_diff_eq!(a.re, b.re, epsilon = tol);
        }
    }
}

#[test]
fn gate2_ranks_non_contiguous_and_zero_batch() {
    let nfft = 12;
    let channels = 2;
    let fft = Fft::<f64>::with_channels(nfft, channels);
    let ifft = Ifft::<f64>::with_channels(nfft, channels);
    let fft_aa = FftAntiAlias::<f64>::with_channels(nfft, channels, 30.0);
    let ifft_aa = IfftAntiAlias::<f64>::with_channels(nfft, channels, 30.0);

    // Rank 2: [nfft, channels]
    let r2 = DiffTensor::from_array(Array2::from_shape_fn((nfft, channels), |(t, c)| {
        Complex::new((t as f64 * 0.2 + c as f64).cos(), 0.0)
    }));
    let r2_spec = fft.forward(&r2).unwrap();
    assert_eq!(r2_spec.data.shape(), &[nfft / 2 + 1, channels]);
    let r2_rec = ifft.forward(&r2_spec).unwrap();
    assert_eq!(r2_rec.data.shape(), &[nfft, channels]);

    // Rank 4 non-contiguous: [2, 3, nfft, channels] permuted
    let r4_raw = Array4::from_shape_fn((3, 2, nfft, channels), |(a, b, t, c)| {
        Complex::new(((a * 5 + b * 3 + t + c) as f64 * 0.27).sin(), 0.0)
    })
    .permuted_axes([1, 0, 2, 3])
    .into_dyn();
    assert!(!r4_raw.is_standard_layout());
    let r4 = DiffTensor::from_array(r4_raw);
    let r4_spec = fft_aa.forward(&r4).unwrap();
    assert_eq!(r4_spec.data.shape(), &[2, 3, nfft / 2 + 1, channels]);
    let r4_rec = ifft_aa.forward(&r4_spec).unwrap();
    assert_eq!(r4_rec.data.shape(), &[2, 3, nfft, channels]);
    for (a, b) in r4.data.iter().zip(r4_rec.data.iter()) {
        assert_abs_diff_eq!(a.re, b.re, epsilon = 1e-10);
    }

    // Zero batch: [0, nfft, channels]
    let empty = DiffTensor::<f64>::zeros(IxDyn(&[0, nfft, channels]));
    let empty_spec = fft.forward(&empty).unwrap();
    assert_eq!(empty_spec.data.shape(), &[0, nfft / 2 + 1, channels]);
    let empty_rec = ifft.forward(&empty_spec).unwrap();
    assert_eq!(empty_rec.data.shape(), &[0, nfft, channels]);
}

#[test]
fn gate2_shape_and_endpoint_rejection_errors() {
    let mut fft = Fft::<f64>::with_channels(8, 2);
    let mut ifft = Ifft::<f64>::with_channels(8, 2);
    let mut fft_aa = FftAntiAlias::<f64>::with_channels(8, 2, 20.0);
    let mut ifft_aa = IfftAntiAlias::<f64>::with_channels(8, 2, 20.0);

    // Rank-0 tensor
    let rank0 = DiffTensor::<f64>::zeros(IxDyn(&[]));
    assert!(fft.forward(&rank0).is_err());
    assert!(ifft.forward(&rank0).is_err());
    assert!(fft_aa.forward(&rank0).is_err());
    assert!(ifft_aa.forward(&rank0).is_err());

    // Wrong time/bin dimension
    let bad_time = DiffTensor::<f64>::zeros(IxDyn(&[1, 7, 2]));
    let bad_bins = DiffTensor::<f64>::zeros(IxDyn(&[1, 4, 2]));
    assert!(fft.forward(&bad_time).is_err());
    assert!(fft.backward(&bad_time, &bad_bins, &bad_bins).is_err());
    assert!(ifft.forward(&bad_bins).is_err());
    assert!(ifft.backward(&bad_bins, &bad_time, &bad_time).is_err());
    assert!(fft_aa.forward(&bad_time).is_err());
    assert!(fft_aa.backward(&bad_time, &bad_bins, &bad_bins).is_err());
    assert!(ifft_aa.forward(&bad_bins).is_err());
    assert!(ifft_aa.backward(&bad_bins, &bad_time, &bad_time).is_err());

    // Wrong channel count
    let bad_ch_time = DiffTensor::<f64>::zeros(IxDyn(&[1, 8, 1]));
    let bad_ch_bins = DiffTensor::<f64>::zeros(IxDyn(&[1, 5, 1]));
    assert!(fft.forward(&bad_ch_time).is_err());
    assert!(
        fft.backward(&bad_ch_time, &bad_ch_bins, &bad_ch_bins)
            .is_err()
    );
    assert!(ifft.forward(&bad_ch_bins).is_err());
    assert!(
        ifft.backward(&bad_ch_bins, &bad_ch_time, &bad_ch_time)
            .is_err()
    );
    assert!(fft_aa.forward(&bad_ch_time).is_err());
    assert!(
        fft_aa
            .backward(&bad_ch_time, &bad_ch_bins, &bad_ch_bins)
            .is_err()
    );
    assert!(ifft_aa.forward(&bad_ch_bins).is_err());
    assert!(
        ifft_aa
            .backward(&bad_ch_bins, &bad_ch_time, &bad_ch_time)
            .is_err()
    );

    // Non-real packed endpoints rejected in both Ifft and IfftAntiAlias
    let ifft1 = Ifft::<f64>::new(8);
    let ifft_aa1 = IfftAntiAlias::<f64>::new(8, 20.0);
    for (bin, bad_im) in [
        (0usize, 1.0_f64),
        (4, 1.0),
        (0, 1e-3),
        (4, f64::NAN),
        (0, f64::INFINITY),
    ] {
        let mut spec = Array1::<Complex<f64>>::zeros(5);
        spec[bin].im = bad_im;
        let t = DiffTensor::from_array(spec);
        assert!(
            ifft1.forward(&t).is_err(),
            "Ifft must reject bin={bin} im={bad_im}"
        );
        assert!(
            ifft_aa1.forward(&t).is_err(),
            "IfftAntiAlias must reject bin={bin} im={bad_im}"
        );
    }
}

#[test]
fn gate2_pipeline_delay_biquad_f32_and_f64() {
    for nfft in [8usize, 16, 32, 64] {
        // f32 Fft -> Delay -> Ifft
        let fft32 = Fft::<f32>::new(nfft);
        let ifft32 = Ifft::<f32>::new(nfft);
        let delay32 = Delay::<f32>::new(nfft, 1, 1, 3.0).unwrap();
        let mut imp32 = Array3::<Complex<f32>>::zeros((1, nfft, 1));
        imp32[[0, 1, 0]] = Complex::new(1.0, 0.0);
        let out32 = ifft32
            .forward(
                &delay32
                    .forward(&fft32.forward(&DiffTensor::from_array(imp32)).unwrap())
                    .unwrap(),
            )
            .unwrap();
        assert_abs_diff_eq!(out32.data[[0, 4, 0]].re, 1.0, epsilon = 1e-4);

        // f64 Fft -> Delay -> Ifft at huge scale 1e6
        let fft64 = Fft::<f64>::new(nfft);
        let ifft64 = Ifft::<f64>::new(nfft);
        let delay64 = Delay::<f64>::new(nfft, 1, 1, 3.0).unwrap();
        let mut imp64 = Array3::<Complex<f64>>::zeros((1, nfft, 1));
        imp64[[0, 1, 0]] = Complex::new(1e6, 0.0);
        let out64 = ifft64
            .forward(
                &delay64
                    .forward(&fft64.forward(&DiffTensor::from_array(imp64)).unwrap())
                    .unwrap(),
            )
            .unwrap();
        assert_abs_diff_eq!(out64.data[[0, 4, 0]].re, 1e6, epsilon = 1e-4);

        // Anti-aliased pipeline: FftAntiAlias -> Delay -> IfftAntiAlias (f64 and f32)
        let decay = 20.0_f64;
        let fft_aa64 = FftAntiAlias::<f64>::new(nfft, decay);
        let ifft_aa64 = IfftAntiAlias::<f64>::new(nfft, decay);
        let delay_aa64 = Delay::<f64>::new(nfft, 1, 1, 3.0)
            .unwrap()
            .with_alias_decay_db(decay);
        let mut imp_aa64 = Array3::<Complex<f64>>::zeros((1, nfft, 1));
        imp_aa64[[0, 1, 0]] = Complex::new(1.0, 0.0);
        let spec_aa64 = fft_aa64.forward(&DiffTensor::from_array(imp_aa64)).unwrap();
        let delayed_aa64 = delay_aa64.forward(&spec_aa64).unwrap();
        let out_aa64 = ifft_aa64.forward(&delayed_aa64).unwrap();
        assert_abs_diff_eq!(out_aa64.data[[0, 4, 0]].re, 1.0, epsilon = 1e-9);

        let fft_aa32 = FftAntiAlias::<f32>::new(nfft, decay as f32);
        let ifft_aa32 = IfftAntiAlias::<f32>::new(nfft, decay as f32);
        let delay_aa32 = Delay::<f32>::new(nfft, 1, 1, 3.0)
            .unwrap()
            .with_alias_decay_db(decay as f32);
        let mut imp_aa32 = Array3::<Complex<f32>>::zeros((1, nfft, 1));
        imp_aa32[[0, 1, 0]] = Complex::new(1.0, 0.0);
        let out_aa32 = ifft_aa32
            .forward(
                &delay_aa32
                    .forward(&fft_aa32.forward(&DiffTensor::from_array(imp_aa32)).unwrap())
                    .unwrap(),
            )
            .unwrap();
        assert_abs_diff_eq!(out_aa32.data[[0, 4, 0]].re, 1.0, epsilon = 1e-4);

        // Anti-aliased pipeline: FftAntiAlias -> Biquad -> IfftAntiAlias
        let bq64 =
            Biquad::<f64>::new(nfft, 48_000.0, 1, BiquadFilterType::Lowpass, 1, 1, decay).unwrap();
        let bq_out = ifft_aa64
            .forward(&bq64.forward(&spec_aa64).unwrap())
            .unwrap();
        assert!(bq_out.data.iter().all(|c| c.re.is_finite() && c.im == 0.0));
    }
}

#[test]
fn gate2_repeated_calls_into_variants_and_decay_symmetry() {
    let nfft = 16;
    let mut fft = Fft::<f64>::new(nfft);
    let mut ifft = Ifft::<f64>::new(nfft);
    let mut fft_aa_pos = FftAntiAlias::<f64>::new(nfft, 30.0);
    let fft_aa_neg = FftAntiAlias::<f64>::new(nfft, -30.0);
    let fft_aa_zero = FftAntiAlias::<f64>::new(nfft, 0.0);
    let ifft_aa_zero = IfftAntiAlias::<f64>::new(nfft, 0.0);

    // Negative decay_db matches positive decay_db
    for (a, b) in fft_aa_pos.envelope.iter().zip(fft_aa_neg.envelope.iter()) {
        assert_abs_diff_eq!(a, b, epsilon = 1e-15);
    }

    // Zero decay_db matches plain Fft/Ifft
    let input = DiffTensor::from_array(Array1::from_iter(
        (0..nfft).map(|t| Complex::new((t as f64 * 0.23).sin(), 0.0)),
    ));
    let spec_plain = fft.forward(&input).unwrap();
    let spec_zero = fft_aa_zero.forward(&input).unwrap();
    for (a, b) in spec_plain.data.iter().zip(spec_zero.data.iter()) {
        assert_abs_diff_eq!(a.re, b.re, epsilon = 1e-12);
        assert_abs_diff_eq!(a.im, b.im, epsilon = 1e-12);
    }
    let rec_zero = ifft_aa_zero.forward(&spec_zero).unwrap();
    for (a, b) in input.data.iter().zip(rec_zero.data.iter()) {
        assert_abs_diff_eq!(a.re, b.re, epsilon = 1e-12);
    }

    // Repeated forward_into / backward_into / backward_params_only reuse buffers cleanly
    let mut spec_buf = DiffTensor::zeros(IxDyn(&[1]));
    let mut grad_buf = DiffTensor::zeros(IxDyn(&[1]));
    let mut ifft_grad_buf = DiffTensor::zeros(IxDyn(&[1]));
    for _ in 0..5 {
        fft.forward_into(&input, &mut spec_buf).unwrap();
        fft.backward_into(&input, &spec_buf, &spec_buf, &mut grad_buf)
            .unwrap();
        fft.backward_params_only(&input, &spec_buf, &spec_buf)
            .unwrap();
        ifft.forward_into(&spec_buf, &mut grad_buf).unwrap();
        ifft.backward_into(&spec_buf, &grad_buf, &input, &mut ifft_grad_buf)
            .unwrap();
        fft_aa_pos.forward_into(&input, &mut spec_buf).unwrap();
        fft_aa_pos
            .backward_into(&input, &spec_buf, &spec_buf, &mut grad_buf)
            .unwrap();
    }
}

#[test]
fn gate2_fft_plans_and_scalar_direct_coverage() {
    let plans64_a: Arc<FftPlans<f64>> = f64::shared_plans(16);
    let plans64_b: Arc<FftPlans<f64>> = f64::shared_plans(16);
    assert!(Arc::ptr_eq(&plans64_a, &plans64_b));
    let plans64_clone = (*plans64_a).clone();
    assert_eq!(format!("{plans64_clone:?}"), "FftPlans");

    let plans32_a: Arc<FftPlans<f32>> = f32::shared_plans(16);
    let plans32_b: Arc<FftPlans<f32>> = f32::shared_plans(16);
    assert!(Arc::ptr_eq(&plans32_a, &plans32_b));
    assert_eq!(format!("{plans32_a:?}"), "FftPlans");

    // with_fft_buffers handles zero and non-zero scratch lengths
    f64::with_fft_buffers(16, 0, |real, complex, scratch| {
        assert_eq!(real.len(), 16);
        assert_eq!(complex.len(), 9);
        assert_eq!(scratch.len(), 0);
    });
    f64::with_fft_buffers(16, 64, |real, complex, scratch| {
        assert_eq!(real.len(), 16);
        assert_eq!(complex.len(), 9);
        assert_eq!(scratch.len(), 64);
    });
    f32::with_fft_buffers(15, 32, |real, complex, scratch| {
        assert_eq!(real.len(), 15);
        assert_eq!(complex.len(), 8);
        assert_eq!(scratch.len(), 32);
    });
}

// ============================================================================
// Gate 3: Randomized proptest! differential tests for all Shard 18 entry points
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// FFT / IFFT (f64): roundtrip, Parseval energy conservation, linearity,
    /// adjoint dot-product identity, and central finite-difference VJP check.
    #[test]
    fn prop_fft_and_ifft_f64_invariants(
        nfft in prop::sample::select(vec![2usize, 3, 4, 6, 7, 8, 12, 16]),
        channels in 1usize..=3,
        batch in 1usize..=2,
        a_raw in prop::collection::vec(-2.0_f64..2.0_f64, 16..32),
        b_raw in prop::collection::vec(-2.0_f64..2.0_f64, 16..32),
        alpha in -1.5_f64..1.5_f64,
        beta in -1.5_f64..1.5_f64,
    ) {
        let mut fft = Fft::<f64>::with_channels(nfft, channels);
        let mut ifft = Ifft::<f64>::with_channels(nfft, channels);

        let x = full_complex_tensor::<f64>(batch, nfft, channels, &a_raw);
        let y = full_complex_tensor::<f64>(batch, nfft, channels, &b_raw);

        // 1. Forward-inverse roundtrip (real part preserved, imag output == 0)
        let spec_x = fft.forward(&x).unwrap();
        let rec_x = ifft.forward(&spec_x).unwrap();
        prop_assert_eq!(rec_x.data.shape(), x.data.shape());
        for (orig, rec) in x.data.iter().zip(rec_x.data.iter()) {
            prop_assert!((orig.re - rec.re).abs() < 1e-10, "roundtrip {} != {}", orig.re, rec.re);
            prop_assert!((rec.im).abs() < 1e-12);
        }

        // 2. Parseval energy conservation per batch & channel
        let n_bins = nfft / 2 + 1;
        for b in 0..batch {
            for c in 0..channels {
                let time_e: f64 = (0..nfft).map(|t| x.data[[b, t, c]].re.powi(2)).sum();
                let spec_e: f64 = (0..n_bins)
                    .map(|k| {
                        let w = if is_packed_endpoint(nfft, k) { 1.0 } else { 2.0 };
                        w * spec_x.data[[b, k, c]].norm_sqr()
                    })
                    .sum::<f64>()
                    / (nfft as f64);
                prop_assert!(
                    (time_e - spec_e).abs() <= 1e-9 * time_e.max(1.0),
                    "Parseval mismatch: time={time_e}, spec={spec_e}"
                );
            }
        }

        // 3. Linearity
        let spec_y = fft.forward(&y).unwrap();
        let lin_in = DiffTensor::from_array(&x.data * Complex::new(alpha, 0.0) + &y.data * Complex::new(beta, 0.0));
        let spec_lin = fft.forward(&lin_in).unwrap();
        let spec_comb = &spec_x.data * Complex::new(alpha, 0.0) + &spec_y.data * Complex::new(beta, 0.0);
        for (a, b) in spec_lin.data.iter().zip(spec_comb.iter()) {
            prop_assert!((*a - *b).norm() < 1e-10);
        }

        // 4. Adjoint dot-product identity Re(<J x, g>) == <x, J^T g> for Fft and Ifft
        let g_spec = full_complex_tensor::<f64>(batch, n_bins, channels, &b_raw);
        let jt_g_fft = fft.backward(&x, &spec_x, &g_spec).unwrap();
        let fft_lhs = real_inner_product(&spec_x, &g_spec);
        let fft_rhs = real_inner_product(&x, &jt_g_fft);
        prop_assert!((fft_lhs - fft_rhs).abs() < 1e-9, "Fft adjoint {fft_lhs} != {fft_rhs}");

        let packed_in = packed_spectrum_from_raw::<f64>(batch, nfft, channels, &a_raw);
        let ifft_out = ifft.forward(&packed_in).unwrap();
        let jt_g_ifft = ifft.backward(&packed_in, &ifft_out, &y).unwrap();
        let ifft_lhs = real_inner_product(&ifft_out, &y);
        let ifft_rhs = real_inner_product(&packed_in, &jt_g_ifft);
        prop_assert!((ifft_lhs - ifft_rhs).abs() < 1e-9, "Ifft adjoint {ifft_lhs} != {ifft_rhs}");

        // 5. Central finite-difference VJP verification
        assert_vjp_matches_central_fd(&mut fft, &x, &g_spec, nfft, false, 1e-6);
        assert_vjp_matches_central_fd(&mut ifft, &packed_in, &y, nfft, true, 1e-6);
    }

    /// FFT / IFFT (f32): roundtrip, Parseval energy, and adjoint dot-product identity.
    #[test]
    fn prop_fft_and_ifft_f32_invariants(
        nfft in prop::sample::select(vec![2usize, 3, 4, 6, 8, 15, 16]),
        channels in 1usize..=3,
        raw_a in prop::collection::vec(-2.0_f32..2.0_f32, 16..32),
        raw_b in prop::collection::vec(-2.0_f32..2.0_f32, 16..32),
    ) {
        let mut fft = Fft::<f32>::with_channels(nfft, channels);
        let mut ifft = Ifft::<f32>::with_channels(nfft, channels);
        let x = full_complex_tensor::<f32>(1, nfft, channels, &raw_a);
        let spec = fft.forward(&x).unwrap();
        let rec = ifft.forward(&spec).unwrap();
        for (a, b) in x.data.iter().zip(rec.data.iter()) {
            prop_assert!((a.re - b.re).abs() < 1e-4);
        }

        let n_bins = nfft / 2 + 1;
        let g_spec = full_complex_tensor::<f32>(1, n_bins, channels, &raw_b);
        let jt_g_fft = fft.backward(&x, &spec, &g_spec).unwrap();
        let fft_lhs = real_inner_product(&spec, &g_spec);
        let fft_rhs = real_inner_product(&x, &jt_g_fft);
        prop_assert!((fft_lhs - fft_rhs).abs() < 1e-3 * fft_lhs.abs().max(1.0));

        let packed_in = packed_spectrum_from_raw::<f32>(1, nfft, channels, &raw_a);
        let ifft_out = ifft.forward(&packed_in).unwrap();
        let g_time = full_complex_tensor::<f32>(1, nfft, channels, &raw_b);
        let jt_g_ifft = ifft.backward(&packed_in, &ifft_out, &g_time).unwrap();
        let ifft_lhs = real_inner_product(&ifft_out, &g_time);
        let ifft_rhs = real_inner_product(&packed_in, &jt_g_ifft);
        prop_assert!((ifft_lhs - ifft_rhs).abs() < 1e-3 * ifft_lhs.abs().max(1.0));
    }

    /// FftAntiAlias / IfftAntiAlias (f64 & f32): roundtrip, adjoint identity, and FD VJP.
    #[test]
    fn prop_antialias_fft_and_ifft_invariants(
        nfft in prop::sample::select(vec![2usize, 3, 4, 6, 7, 8, 12, 16]),
        channels in 1usize..=3,
        decay_db in 0.0_f64..50.0_f64,
        raw_a in prop::collection::vec(-2.0_f64..2.0_f64, 16..32),
        raw_b in prop::collection::vec(-2.0_f64..2.0_f64, 16..32),
    ) {
        let mut fft_aa = FftAntiAlias::<f64>::with_channels(nfft, channels, decay_db);
        let mut ifft_aa = IfftAntiAlias::<f64>::with_channels(nfft, channels, decay_db);
        let x = full_complex_tensor::<f64>(1, nfft, channels, &raw_a);

        // Roundtrip
        let spec = fft_aa.forward(&x).unwrap();
        let rec = ifft_aa.forward(&spec).unwrap();
        for (a, b) in x.data.iter().zip(rec.data.iter()) {
            prop_assert!((a.re - b.re).abs() < 1e-8);
        }

        // Adjoint dot-product & finite differences
        let n_bins = nfft / 2 + 1;
        let g_spec = full_complex_tensor::<f64>(1, n_bins, channels, &raw_b);
        let jt_g_fft = fft_aa.backward(&x, &spec, &g_spec).unwrap();
        let lhs = real_inner_product(&spec, &g_spec);
        let rhs = real_inner_product(&x, &jt_g_fft);
        prop_assert!((lhs - rhs).abs() < 1e-9);
        assert_vjp_matches_central_fd(&mut fft_aa, &x, &g_spec, nfft, false, 1e-6);

        let packed_in = packed_spectrum_from_raw::<f64>(1, nfft, channels, &raw_a);
        let out_time = ifft_aa.forward(&packed_in).unwrap();
        let g_time = full_complex_tensor::<f64>(1, nfft, channels, &raw_b);
        let jt_g_ifft = ifft_aa.backward(&packed_in, &out_time, &g_time).unwrap();
        let ilhs = real_inner_product(&out_time, &g_time);
        let irhs = real_inner_product(&packed_in, &jt_g_ifft);
        prop_assert!((ilhs - irhs).abs() < 1e-8);
        assert_vjp_matches_central_fd(&mut ifft_aa, &packed_in, &g_time, nfft, true, 1e-5);

        // f32 anti-alias roundtrip and adjoint
        let mut fft_aa32 = FftAntiAlias::<f32>::with_channels(nfft, channels, decay_db as f32);
        let mut ifft_aa32 = IfftAntiAlias::<f32>::with_channels(nfft, channels, decay_db as f32);
        let raw_a32: Vec<f32> = raw_a.iter().map(|&v| v as f32).collect();
        let raw_b32: Vec<f32> = raw_b.iter().map(|&v| v as f32).collect();
        let x32 = full_complex_tensor::<f32>(1, nfft, channels, &raw_a32);
        let spec32 = fft_aa32.forward(&x32).unwrap();
        let rec32 = ifft_aa32.forward(&spec32).unwrap();
        for (a, b) in x32.data.iter().zip(rec32.data.iter()) {
            prop_assert!((a.re - b.re).abs() < 1e-3);
        }
        let g_spec32 = full_complex_tensor::<f32>(1, n_bins, channels, &raw_b32);
        let jt_g32 = fft_aa32.backward(&x32, &spec32, &g_spec32).unwrap();
        let lhs32 = real_inner_product(&spec32, &g_spec32);
        let rhs32 = real_inner_product(&x32, &jt_g32);
        prop_assert!((lhs32 - rhs32).abs() < 1e-3 * lhs32.abs().max(1.0));

        let packed_in32 = packed_spectrum_from_raw::<f32>(1, nfft, channels, &raw_a32);
        let out_time32 = ifft_aa32.forward(&packed_in32).unwrap();
        let g_time32 = full_complex_tensor::<f32>(1, nfft, channels, &raw_b32);
        let jt_gi32 = ifft_aa32.backward(&packed_in32, &out_time32, &g_time32).unwrap();
        let ilhs32 = real_inner_product(&out_time32, &g_time32);
        let irhs32 = real_inner_product(&packed_in32, &jt_gi32);
        prop_assert!((ilhs32 - irhs32).abs() < 1e-3 * ilhs32.abs().max(1.0));
    }

    /// FftScalar copy kernels (`copy_real_parts` & `store_real_as_complex`) across odd/even lengths.
    #[test]
    fn prop_fft_scalar_kernels_f32_and_f64(
        re_vals in prop::collection::vec(-10.0_f64..10.0_f64, 0..=65),
        im_vals in prop::collection::vec(-10.0_f64..10.0_f64, 0..=65),
        scale in -3.0_f64..3.0_f64,
    ) {
        let len = re_vals.len().min(im_vals.len());
        let src64: Vec<Complex<f64>> = (0..len).map(|i| Complex::new(re_vals[i], im_vals[i])).collect();
        let mut real64 = vec![0.0_f64; len];
        f64::copy_real_parts(&src64, &mut real64);
        for i in 0..len {
            prop_assert_eq!(real64[i], re_vals[i]);
        }
        let mut complex64 = vec![Complex::new(1.0_f64, 1.0); len];
        f64::store_real_as_complex(&real64, &mut complex64, scale);
        for i in 0..len {
            prop_assert_eq!(complex64[i].re, re_vals[i] * scale);
            prop_assert_eq!(complex64[i].im, 0.0);
        }

        let src32: Vec<Complex<f32>> = src64
            .iter()
            .map(|c| Complex::new(c.re as f32, c.im as f32))
            .collect();
        let mut real32 = vec![0.0_f32; len];
        f32::copy_real_parts(&src32, &mut real32);
        for i in 0..len {
            prop_assert_eq!(real32[i], src32[i].re);
        }
        let mut complex32 = vec![Complex::new(1.0_f32, 1.0); len];
        f32::store_real_as_complex(&real32, &mut complex32, scale as f32);
        for i in 0..len {
            prop_assert_eq!(complex32[i].re, src32[i].re * (scale as f32));
            prop_assert_eq!(complex32[i].im, 0.0);
        }
    }
}

#[test]
fn ma3_simd_copy_helpers_match_scalar_reference_across_lengths() {
    use math_audio_autodiff::fft::{copy_real_parts_scalar, store_real_as_complex_scalar};

    let lengths = [0usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 63, 257, 4096];
    let scales = [1.0_f64, -2.5, 0.125, 0.0];

    for &len in &lengths {
        let src64: Vec<Complex<f64>> = (0..len)
            .map(|i| {
                let re = ((i as f64) * 0.37 - 1.2).sin() * 13.7;
                let im = ((i as f64) * 0.71 + 0.4).cos() * 9.3;
                Complex::new(re, im)
            })
            .collect();
        let mut real_simd64 = vec![f64::NAN; len];
        let mut real_ref64 = vec![f64::NAN; len];
        f64::copy_real_parts(&src64, &mut real_simd64);
        copy_real_parts_scalar(&src64, &mut real_ref64);
        assert_eq!(
            real_simd64, real_ref64,
            "f64 copy_real_parts mismatch at len={len}"
        );

        let src32: Vec<Complex<f32>> = src64
            .iter()
            .map(|c| Complex::new(c.re as f32, c.im as f32))
            .collect();
        let mut real_simd32 = vec![f32::NAN; len];
        let mut real_ref32 = vec![f32::NAN; len];
        f32::copy_real_parts(&src32, &mut real_simd32);
        copy_real_parts_scalar(&src32, &mut real_ref32);
        assert_eq!(
            real_simd32, real_ref32,
            "f32 copy_real_parts mismatch at len={len}"
        );

        for &scale in &scales {
            let mut dst_simd64 = vec![Complex::new(f64::NAN, f64::NAN); len];
            let mut dst_ref64 = vec![Complex::new(f64::NAN, f64::NAN); len];
            f64::store_real_as_complex(&real_ref64, &mut dst_simd64, scale);
            store_real_as_complex_scalar(&real_ref64, &mut dst_ref64, scale);
            assert_eq!(
                dst_simd64, dst_ref64,
                "f64 store_real_as_complex mismatch at len={len}, scale={scale}"
            );

            let mut dst_simd32 = vec![Complex::new(f32::NAN, f32::NAN); len];
            let mut dst_ref32 = vec![Complex::new(f32::NAN, f32::NAN); len];
            f32::store_real_as_complex(&real_ref32, &mut dst_simd32, scale as f32);
            store_real_as_complex_scalar(&real_ref32, &mut dst_ref32, scale as f32);
            assert_eq!(
                dst_simd32, dst_ref32,
                "f32 store_real_as_complex mismatch at len={len}, scale={scale}"
            );
        }
    }
}
