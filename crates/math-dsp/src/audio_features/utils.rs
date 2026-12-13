//! Utility functions for audio feature extraction.
//!
//! Ported from bliss-audio utils.rs — pure Rust implementations of
//! mean, geometric mean, normalization, zero-crossing, STFT, etc.

use ndarray::{Array, Array1, Array2, s};
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;

use crate::analysis::plan_fft_forward;
use crate::stft::generate_hann_window;

/// Normalize a value from [min, max] to [-1, 1].
pub fn normalize(value: f32, min_value: f32, max_value: f32) -> f32 {
    2. * (value - min_value) / (max_value - min_value) - 1.
}

/// Arithmetic mean of a slice.
pub fn mean(input: &[f32]) -> f32 {
    if input.is_empty() {
        return 0.0;
    }
    input.iter().sum::<f32>() / input.len() as f32
}

/// Optimized geometric mean (from bliss, courtesy of Jacques-Henri Jourdan).
/// Only works for input of size a multiple of 8, with values in [0, 2^65].
pub fn geometric_mean(input: &[f32]) -> f32 {
    if input.is_empty() {
        return 0.0;
    }
    assert!(
        input.len().is_multiple_of(8),
        "geometric_mean input length must be a multiple of 8, got {}",
        input.len()
    );
    let mut exponents: i64 = 0;
    let mut mantissas: f64 = 1.;
    for ch in input.as_chunks::<8>().0 {
        let mut m = (ch[0] as f64 * ch[1] as f64) * (ch[2] as f64 * ch[3] as f64);
        m *= 3.273390607896142e150; // 2^500 : avoid underflows and denormals
        m *= (ch[4] as f64 * ch[5] as f64) * (ch[6] as f64 * ch[7] as f64);
        if m == 0. {
            return 0.;
        }
        let bits = m.to_bits();
        exponents += (bits >> 52) as i64;
        mantissas *= f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
        // Re-normalize mantissas into [1, 2) so large arrays cannot overflow f32 or f64.
        let mb = mantissas.to_bits();
        exponents += ((mb >> 52) as i64) - 1023;
        mantissas = f64::from_bits((mb & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    }

    let n = input.len() as f64;
    ((mantissas.log2() + exponents as f64) / n - (1023. + 500.) / 8.).exp2() as f32
}

/// Count zero-crossings in a signal (Essentia algorithm).
pub fn number_crossings(input: &[f32]) -> u32 {
    if input.is_empty() {
        return 0;
    }
    let mut crossings = 0u32;
    let mut was_positive = input[0] > 0.;

    for &sample in input {
        let is_positive = sample > 0.;
        if was_positive != is_positive {
            crossings += 1;
            was_positive = is_positive;
        }
    }
    crossings
}

/// Reflect-pad an array (mirror boundary conditions without repeating edge elements).
///
/// Matches NumPy `np.pad(array, pad, mode='reflect')`, including when `pad >= array.len()`,
/// `array.len() == 1`, or `array.is_empty()`.
pub fn reflect_pad(array: &[f32], pad: usize) -> Vec<f32> {
    let len = array.len();
    if len == 0 {
        return Vec::new();
    }
    if len == 1 {
        return vec![array[0]; 1 + 2 * pad];
    }

    #[inline]
    fn reflect_index(d: usize, len: usize) -> usize {
        let period = 2 * (len - 1);
        let m = d % period;
        if m >= len { period - m } else { m }
    }

    let mut output = Vec::with_capacity(len + 2 * pad);
    for d in (1..=pad).rev() {
        output.push(array[reflect_index(d, len)]);
    }
    output.extend_from_slice(array);
    for d in 1..=pad {
        output.push(array[len - 1 - reflect_index(d, len)]);
    }
    output
}

/// Short-time Fourier transform with Hann window.
pub fn stft(signal: &[f32], window_length: usize, hop_length: usize) -> Array2<f64> {
    assert!(
        window_length > 0 && hop_length > 0,
        "window_length and hop_length must be positive"
    );
    let n_frames = signal.len().div_ceil(hop_length);
    let n_bins = window_length / 2 + 1;
    // Build directly in (n_bins, n_frames) standard layout so downstream
    // consumers (e.g. the chroma matmul fast path) get a contiguous array
    // instead of a permuted-axes view.
    let mut stft = Array2::zeros((n_bins, n_frames));
    if signal.is_empty() {
        return stft;
    }
    let signal = reflect_pad(signal, window_length / 2);

    // Periodic Hann window
    let hann_window = generate_hann_window(window_length);

    let fft = plan_fft_forward(window_length);
    // Single reused FFT input buffer — no per-frame array allocations.
    let mut fft_input = vec![Complex::new(0.0, 0.0); window_length];

    for (window, mut stft_col) in signal
        .windows(window_length)
        .step_by(hop_length)
        .zip(stft.columns_mut())
    {
        for (x, (&w, &h)) in fft_input
            .iter_mut()
            .zip(window.iter().zip(hann_window.iter()))
        {
            *x = Complex::new(w * h, 0.0);
        }
        fft.process(&mut fft_input);
        for (i, &x) in fft_input[..n_bins].iter().enumerate() {
            stft_col[i] = f64::from(x.re).hypot(f64::from(x.im));
        }
    }
    stft
}

/// Convert Hz frequencies to fractional octaves (in-place).
pub fn hz_to_octs_inplace(
    frequencies: &mut Array1<f64>,
    tuning: f64,
    bins_per_octave: u32,
) -> &mut Array1<f64> {
    let a440 = if tuning == 0.0 || bins_per_octave == 0 {
        440.0
    } else {
        440.0 * 2_f64.powf(tuning / f64::from(bins_per_octave))
    };
    *frequencies /= a440 / 16.;
    frequencies.mapv_inplace(f64::log2);
    frequencies
}

/// FFT-based convolution (same-size output).
pub fn convolve(input: &Array1<f64>, kernel: &Array1<f64>) -> Result<Array1<f64>, String> {
    if input.is_empty() || kernel.is_empty() {
        return Err("convolve requires non-empty input and kernel".to_string());
    }
    let mut common_length = input.len() + kernel.len();
    if !common_length.is_multiple_of(2) {
        common_length -= 1;
    }
    let mut padded_input = Array::from_elem(
        common_length,
        Complex {
            re: 0.0_f64,
            im: 0.0,
        },
    );
    padded_input
        .slice_mut(s![..input.len()])
        .assign(&input.mapv(|x| Complex::new(x, 0.)));
    let mut padded_kernel = Array::from_elem(
        common_length,
        Complex {
            re: 0.0_f64,
            im: 0.0,
        },
    );
    padded_kernel
        .slice_mut(s![..kernel.len()])
        .assign(&kernel.mapv(|x| Complex::new(x, 0.)));

    let mut planner = FftPlanner::new();
    let forward = planner.plan_fft_forward(common_length);
    let padded_input_slice = padded_input
        .as_slice_mut()
        .ok_or("FFT buffer must be contiguous")?;
    forward.process(padded_input_slice);
    let padded_kernel_slice = padded_kernel
        .as_slice_mut()
        .ok_or("FFT buffer must be contiguous")?;
    forward.process(padded_kernel_slice);

    let mut multiplication = padded_input * padded_kernel;

    let back = planner.plan_fft_inverse(common_length);
    let multiplication_slice = multiplication
        .as_slice_mut()
        .ok_or("FFT buffer must be contiguous")?;
    back.process(multiplication_slice);

    let multiplication_length = multiplication.len() as f64;
    let multiplication = multiplication
        .slice_move(s![
            (kernel.len() - 1) / 2..(kernel.len() - 1) / 2 + input.len()
        ])
        .mapv(|x| x.re);
    Ok(multiplication / multiplication_length)
}

/// Standard deviation of a slice of f32 values.
pub fn std_deviation(values: &[f32]) -> f32 {
    if values.len() <= 1 {
        return 0.0;
    }
    let m = mean(values);
    let variance = values.iter().map(|&x| (x - m) * (x - m)).sum::<f32>() / values.len() as f32;
    variance.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mean() {
        let numbers = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        assert_eq!(2.0, mean(&numbers));
    }

    #[test]
    fn test_geometric_mean() {
        let numbers = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        assert_eq!(0.0, geometric_mean(&numbers));

        let numbers = vec![4.0, 2.0, 1.0, 4.0, 2.0, 1.0, 2.0, 2.0];
        assert!(0.0001 > (2.0 - geometric_mean(&numbers)).abs());
    }

    #[test]
    #[should_panic(expected = "geometric_mean input length must be a multiple of 8")]
    fn test_geometric_mean_panics_on_non_multiple_of_8() {
        // Issue #3: chunks_exact(8) silently drops the remainder, producing
        // a wrong result when the length is not a multiple of 8.
        let numbers = vec![1.0f32; 9];
        geometric_mean(&numbers);
    }

    #[test]
    fn test_number_crossings() {
        let input = vec![-1.0, 1.0, -1.0, 1.0];
        assert_eq!(3, number_crossings(&input));

        let input = vec![1.0, 1.0, 1.0];
        assert_eq!(0, number_crossings(&input));
    }

    #[test]
    fn test_normalize() {
        assert!((0.0 - normalize(0.5, 0.0, 1.0)).abs() < 1e-6);
        assert!((-1.0 - normalize(0.0, 0.0, 1.0)).abs() < 1e-6);
        assert!((1.0 - normalize(1.0, 0.0, 1.0)).abs() < 1e-6);
    }

    #[test]
    fn test_std_deviation() {
        let values = vec![2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        assert!((2.0 - std_deviation(&values)).abs() < 0.01);
    }

    #[test]
    fn test_reflect_pad() {
        let array: Vec<f32> = (0..100).map(|x| x as f32).collect();
        let output = reflect_pad(&array, 3);
        assert_eq!(&output[..4], &[3.0, 2.0, 1.0, 0.0]);
        assert_eq!(&output[3..103], &array[..]);
        assert_eq!(&output[103..106], &[98.0, 97.0, 96.0]);
    }
}

#[test]
fn test_mean_empty() {
    assert_eq!(mean(&[]), 0.0);
}

#[test]
fn test_std_deviation_empty_and_single() {
    assert_eq!(std_deviation(&[]), 0.0);
    assert_eq!(std_deviation(&[5.0]), 0.0);
}

#[test]
fn test_number_crossings_empty_and_no_cross() {
    assert_eq!(number_crossings(&[]), 0);
    assert_eq!(number_crossings(&[0.0, 0.0, 0.0]), 0);
    assert_eq!(number_crossings(&[-1.0, -0.5, -0.1]), 0);
}

#[test]
fn test_reflect_pad_small() {
    let array = vec![0.0f32, 1.0, 2.0];
    let out = reflect_pad(&array, 1);
    assert_eq!(out, vec![1.0, 0.0, 1.0, 2.0, 1.0]);
}

#[test]
fn test_reflect_pad_pad_ge_len_and_small() {
    assert_eq!(
        reflect_pad(&[0.0, 1.0], 2),
        vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    );
    assert_eq!(reflect_pad(&[42.0], 2), vec![42.0; 5]);
    assert!(reflect_pad(&[], 2).is_empty());
    assert_eq!(reflect_pad(&[1.0, 2.0, 3.0], 0), vec![1.0, 2.0, 3.0]);
}

#[test]
fn test_stft_basic_shape() {
    let signal: Vec<f32> = (0..1024)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 22050.0).sin())
        .collect();
    let spec = stft(&signal, 512, 128);
    assert_eq!(spec.dim().0, 512 / 2 + 1);
    assert_eq!(spec.dim().1, (1024_f32 / 128.0).ceil() as usize);
}

#[test]
fn test_hz_to_octs_inplace() {
    let mut freqs = ndarray::arr1(&[220.0, 440.0, 880.0]);
    hz_to_octs_inplace(&mut freqs, 0.0, 12);
    // Reference is A440/16 = A27.5, so A220=8=2^3, A440=16=2^4, A880=32=2^5.
    assert!((freqs[0] - 3.0).abs() < 1e-6, "got {}", freqs[0]);
    assert!((freqs[1] - 4.0).abs() < 1e-6, "got {}", freqs[1]);
    assert!((freqs[2] - 5.0).abs() < 1e-6, "got {}", freqs[2]);
}

#[test]
fn test_convolve_delta() {
    let input = ndarray::arr1(&[0.0, 0.0, 1.0, 0.0, 0.0]);
    let kernel = ndarray::arr1(&[1.0, 2.0, 3.0]);
    let out = convolve(&input, &kernel).unwrap();
    assert_eq!(out.len(), input.len());
    assert!((out[2] - 2.0).abs() < 1e-6, "got {}", out[2]);
}
