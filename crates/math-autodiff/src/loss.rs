//! Loss functions for frequency-domain differentiable DSP.

#![allow(
    clippy::cast_precision_loss,
    reason = "tensor length fits exactly in f64 for practical audio buffer sizes"
)]

use math_audio_dsp::psychoacoustics::{BARK_BAND_EDGES, critical_bandwidth};
use num_complex::Complex;

use crate::error::AutodiffError;
use crate::module::{Scalar, fconst};
use crate::tensor::DiffTensor;

fn validate_loss_inputs<T: Scalar>(
    pred: &DiffTensor<T>,
    target: &DiffTensor<T>,
) -> Result<(), AutodiffError> {
    if pred.data.shape() != target.data.shape() {
        return Err(AutodiffError::Message(format!(
            "loss: prediction shape {:?} does not match target shape {:?}",
            pred.data.shape(),
            target.data.shape()
        )));
    }
    if pred.data.is_empty() {
        return Err(AutodiffError::Message(
            "loss: tensors must not be empty".to_string(),
        ));
    }
    Ok(())
}

/// Mean squared error between two complex tensors.
///
/// `L = (1/N) * sum_i |pred_i - target_i|^2`.
///
/// # Example
///
/// ```rust
/// use math_audio_autodiff::loss::mse_loss;
/// use math_audio_autodiff::tensor::DiffTensor;
/// use ndarray::array;
/// use num_complex::Complex;
///
/// let pred = DiffTensor::from_array(array![[Complex::new(1.0, 0.0), Complex::new(2.0, 0.0)]]);
/// let target = DiffTensor::from_array(array![[Complex::new(1.0, 0.0), Complex::new(1.0, 0.0)]]);
///
/// // Only the second bin differs, by 1.0, so the mean error is 0.5.
/// assert!((mse_loss::<f64>(&pred, &target).unwrap() - 0.5).abs() < 1e-12);
/// ```
///
/// # Errors
///
/// Returns an error if the tensors have different shapes or are empty.
pub fn mse_loss<T: Scalar>(
    pred: &DiffTensor<T>,
    target: &DiffTensor<T>,
) -> Result<T, AutodiffError> {
    validate_loss_inputs(pred, target)?;
    // Fused single pass: no temporary difference tensor.
    let sum: T = if let (Some(p), Some(t)) = (pred.data.as_slice(), target.data.as_slice()) {
        p.iter()
            .zip(t.iter())
            .map(|(a, b)| (*a - *b).norm_sqr())
            .sum()
    } else {
        pred.data
            .iter()
            .zip(target.data.iter())
            .map(|(a, b)| (*a - *b).norm_sqr())
            .sum()
    };
    Ok(sum / fconst::<T>(pred.data.len() as f64))
}

/// Gradient of [`mse_loss`] with respect to `pred`.
///
/// # Errors
///
/// Returns an error if the tensors have different shapes or are empty.
pub fn mse_loss_backward<T: Scalar>(
    pred: &DiffTensor<T>,
    target: &DiffTensor<T>,
) -> Result<DiffTensor<T>, AutodiffError> {
    validate_loss_inputs(pred, target)?;
    let scale = fconst::<T>(2.0) / fconst::<T>(pred.data.len() as f64);
    let mut grad = ndarray::ArrayD::<Complex<T>>::zeros(pred.data.raw_dim());
    ndarray::azip!((g in &mut grad, &p in &pred.data, &t in &target.data) {
        *g = (p - t) * scale;
    });
    Ok(DiffTensor::from_array(grad))
}

/// Mean squared error between magnitude spectra.
///
/// `L = (1/N) * sum_i (|pred_i| - |target_i|)^2`.
///
/// # Errors
///
/// Returns an error if the tensors have different shapes or are empty.
pub fn magnitude_mse_loss<T: Scalar>(
    pred: &DiffTensor<T>,
    target: &DiffTensor<T>,
) -> Result<T, AutodiffError> {
    validate_loss_inputs(pred, target)?;
    Ok(pred
        .data
        .iter()
        .zip(target.data.iter())
        .map(|(p, t)| {
            let diff = p.norm() - t.norm();
            diff * diff
        })
        .sum::<T>()
        / fconst::<T>(pred.data.len() as f64))
}

/// Gradient of [`magnitude_mse_loss`] with respect to `pred`.
///
/// For `|pred_i| > 0` the gradient is `(2/N) * (|pred_i| - |target_i|) * pred_i / |pred_i|`,
/// and zero where `|pred_i|` is zero to avoid division by zero.
///
/// # Errors
///
/// Returns an error if the tensors have different shapes or are empty.
pub fn magnitude_mse_loss_backward<T: Scalar>(
    pred: &DiffTensor<T>,
    target: &DiffTensor<T>,
) -> Result<DiffTensor<T>, AutodiffError> {
    validate_loss_inputs(pred, target)?;
    let scale = fconst::<T>(2.0) / fconst::<T>(pred.data.len() as f64);
    let mut grad = ndarray::ArrayD::<Complex<T>>::zeros(pred.data.raw_dim());
    ndarray::azip!((g in &mut grad, p in &pred.data, t in &target.data) {
        let mag = p.norm();
        *g = if mag > T::zero() {
            (*p / mag) * (scale * (mag - t.norm()))
        } else {
            Complex::new(T::zero(), T::zero())
        };
    });
    Ok(DiffTensor::from_array(grad))
}

/// Default pooling windows (in bins) for [`multi_scale_spectral_loss`].
///
/// Scale 1 is the full-resolution magnitude MSE; wider windows compare
/// progressively coarser spectral envelopes.
pub const DEFAULT_SPECTRAL_SCALES: &[usize] = &[1, 2, 4, 8];

/// Bin center frequencies in Hz for a real spectrum with `n_bins` bins.
///
/// `f[k] = k * sample_rate / nfft`. Used to build perceptual weightings
/// ([`bark_weights`], [`erb_weights`]) for spectra produced by an `nfft`-point
/// transform.
#[must_use]
pub fn bin_frequencies<T: Scalar>(n_bins: usize, sample_rate: T, nfft: usize) -> Vec<T> {
    let nfft = fconst::<T>(nfft.max(1) as f64);
    (0..n_bins)
        .map(|k| fconst::<T>(k as f64) * sample_rate / nfft)
        .collect()
}

/// Assign a frequency in Hz to one of the 24 Bark bands (0-23).
///
/// Uses the standard band edges
/// ([`BARK_BAND_EDGES`](math_audio_dsp::psychoacoustics::BARK_BAND_EDGES))
/// from `math-dsp`, matching its `bark_spectrum` assignment; out-of-range
/// inputs clamp to the nearest band.
#[must_use]
pub fn bark_band_index<T: Scalar>(f: T) -> usize {
    let f = num_traits::NumCast::from(f).unwrap_or(0.0);
    BARK_BAND_EDGES
        .partition_point(|&edge| edge <= f)
        .saturating_sub(1)
        .min(23)
}

/// Per-bin perceptual weights inversely proportional to critical bandwidth.
///
/// `w(f) = 1 / critical_bandwidth(f)` with `f` clamped to at least 20 Hz,
/// normalized to mean 1. Narrow (low-frequency) Bark bands span few FFT bins,
/// so without weighting a per-bin loss overemphasizes high frequencies; these
/// weights make each Bark band contribute roughly equally. Non-finite or
/// non-positive frequencies get weight 0.
///
/// The bandwidth comes from
/// [`critical_bandwidth`](math_audio_dsp::psychoacoustics::critical_bandwidth)
/// in `math-dsp`.
#[must_use]
pub fn bark_weights<T: Scalar>(freqs: &[T]) -> Vec<T> {
    let mut weights: Vec<T> = freqs
        .iter()
        .map(|&f| {
            let f64f: f64 = num_traits::NumCast::from(f).unwrap_or(0.0);
            if !f64f.is_finite() || f64f <= 0.0 {
                T::zero()
            } else {
                T::one() / fconst::<T>(critical_bandwidth(f64f.max(20.0)))
            }
        })
        .collect();
    normalize_weights_mean_one(&mut weights);
    weights
}

/// Equivalent rectangular bandwidth (Glasberg-Moore) in Hz.
///
/// `ERB(f) = 24.7 * (4.37 * f / 1000 + 1)`. `math-dsp` provides no ERB helper,
/// so the closed form lives here.
fn erb_hz<T: Scalar>(f: T) -> T {
    fconst::<T>(24.7) * (fconst::<T>(4.37) * f / fconst::<T>(1000.0) + T::one())
}

/// Per-bin perceptual weights inversely proportional to ERB.
///
/// Same convention as [`bark_weights`]: `w(f) = 1 / ERB(f)` with `f` clamped
/// to at least 20 Hz, normalized to mean 1, weight 0 for non-finite or
/// non-positive frequencies.
#[must_use]
pub fn erb_weights<T: Scalar>(freqs: &[T]) -> Vec<T> {
    let mut weights: Vec<T> = freqs
        .iter()
        .map(|&f| {
            if !f.is_finite() || f <= T::zero() {
                T::zero()
            } else {
                T::one() / erb_hz(f.max(fconst::<T>(20.0)))
            }
        })
        .collect();
    normalize_weights_mean_one(&mut weights);
    weights
}

fn normalize_weights_mean_one<T: Scalar>(weights: &mut [T]) {
    if weights.is_empty() {
        return;
    }
    let mean = weights.iter().copied().sum::<T>() / fconst::<T>(weights.len() as f64);
    if mean > T::zero() && mean.is_finite() {
        for w in weights.iter_mut() {
            *w /= mean;
        }
    }
}

fn validate_loss_weights<T: Scalar>(
    pred: &DiffTensor<T>,
    target: &DiffTensor<T>,
    weights: &[T],
) -> Result<(), AutodiffError> {
    validate_loss_inputs(pred, target)?;
    if weights.len() != pred.data.len() {
        return Err(AutodiffError::Message(format!(
            "loss: weights length {} does not match tensor length {}",
            weights.len(),
            pred.data.len()
        )));
    }
    if weights.iter().any(|w| !w.is_finite() || *w < T::zero()) {
        return Err(AutodiffError::Message(
            "loss: weights must be finite and non-negative".to_string(),
        ));
    }
    Ok(())
}

/// Weighted mean squared error between two complex tensors.
///
/// `L = sum_i w_i * |pred_i - target_i|^2 / sum_i w_i`.
///
/// # Errors
///
/// Returns an error if the tensors have different shapes, are empty, if
/// `weights` has the wrong length or contains negative/non-finite values, or
/// if all weights are zero.
pub fn weighted_mse_loss<T: Scalar>(
    pred: &DiffTensor<T>,
    target: &DiffTensor<T>,
    weights: &[T],
) -> Result<T, AutodiffError> {
    validate_loss_weights(pred, target, weights)?;
    let max_w = weights.iter().copied().fold(T::zero(), T::max);
    if max_w <= T::zero() {
        return Err(AutodiffError::Message(
            "loss: weights must not all be zero".to_string(),
        ));
    }
    let total: T = weights.iter().copied().sum();
    if !total.is_finite()
        || !(fconst::<T>(2.0) / total).is_finite()
        || max_w >= fconst::<T>(1e10)
        || max_w <= fconst::<T>(1e-10)
    {
        let norm_total: T = weights.iter().map(|&w| w / max_w).sum();
        return Ok(pred
            .data
            .iter()
            .zip(target.data.iter())
            .zip(weights.iter())
            .map(|((p, t), &w)| ((w / max_w) / norm_total) * (p - t).norm_sqr())
            .sum::<T>());
    }
    Ok(pred
        .data
        .iter()
        .zip(target.data.iter())
        .zip(weights.iter())
        .map(|((p, t), &w)| w * (p - t).norm_sqr())
        .sum::<T>()
        / total)
}

/// Gradient of [`weighted_mse_loss`] with respect to `pred`.
///
/// The gradient is `(2 / sum w) * w_i * (pred_i - target_i)`.
///
/// # Errors
///
/// Same conditions as [`weighted_mse_loss`].
pub fn weighted_mse_loss_backward<T: Scalar>(
    pred: &DiffTensor<T>,
    target: &DiffTensor<T>,
    weights: &[T],
) -> Result<DiffTensor<T>, AutodiffError> {
    validate_loss_weights(pred, target, weights)?;
    let max_w = weights.iter().copied().fold(T::zero(), T::max);
    if max_w <= T::zero() {
        return Err(AutodiffError::Message(
            "loss: weights must not all be zero".to_string(),
        ));
    }
    let total: T = weights.iter().copied().sum();
    let two = fconst::<T>(2.0);
    let mut grad = ndarray::ArrayD::<Complex<T>>::zeros(pred.data.raw_dim());
    if !total.is_finite() || !(two / total).is_finite() {
        let norm_total: T = weights.iter().map(|&w| w / max_w).sum();
        if let (Some(g), Some(p), Some(t)) = (
            grad.as_slice_mut(),
            pred.data.as_slice(),
            target.data.as_slice(),
        ) {
            for (i, gv) in g.iter_mut().enumerate() {
                *gv = (p[i] - t[i]) * (two * ((weights[i] / max_w) / norm_total));
            }
        } else {
            for (i, ((gv, p), t)) in grad
                .iter_mut()
                .zip(pred.data.iter())
                .zip(target.data.iter())
                .enumerate()
            {
                *gv = (*p - *t) * (two * ((weights[i] / max_w) / norm_total));
            }
        }
        return Ok(DiffTensor::from_array(grad));
    }
    let scale = two / total;
    // Index weights directly instead of cloning them into a temporary array.
    if let (Some(g), Some(p), Some(t)) = (
        grad.as_slice_mut(),
        pred.data.as_slice(),
        target.data.as_slice(),
    ) {
        for (i, gv) in g.iter_mut().enumerate() {
            *gv = (p[i] - t[i]) * (scale * weights[i]);
        }
    } else {
        for (i, ((gv, p), t)) in grad
            .iter_mut()
            .zip(pred.data.iter())
            .zip(target.data.iter())
            .enumerate()
        {
            *gv = (*p - *t) * (scale * weights[i]);
        }
    }
    Ok(DiffTensor::from_array(grad))
}

fn expand_perceptual_weights<T: Scalar>(
    pred: &DiffTensor<T>,
    target: &DiffTensor<T>,
    freqs: &[T],
    weight_fn: fn(&[T]) -> Vec<T>,
) -> Result<Vec<T>, AutodiffError> {
    validate_loss_inputs(pred, target)?;
    let n_total = pred.data.len();
    if freqs.len() == n_total {
        return Ok(weight_fn(freqs));
    }
    let (batch, n_bins, channels) = spectral_axis_dims(pred.data.shape());
    if freqs.len() == n_bins {
        let bin_w = weight_fn(freqs);
        let mut expanded = Vec::with_capacity(n_total);
        for _ in 0..batch {
            for &w in &bin_w {
                for _ in 0..channels {
                    expanded.push(w);
                }
            }
        }
        return Ok(expanded);
    }
    Err(AutodiffError::Message(format!(
        "loss: freqs length {} does not match tensor length {} or frequency axis length {}",
        freqs.len(),
        n_total,
        n_bins
    )))
}

/// Bark-weighted complex MSE: [`weighted_mse_loss`] with [`bark_weights`].
///
/// Accepts `freqs` of length `pred.data.len()` (flat) or length `n_bins`
/// (broadcast along batch and channel axes).
///
/// # Errors
///
/// Returns an error if the tensors have different shapes, are empty, or if
/// `freqs` has the wrong length.
pub fn bark_weighted_loss<T: Scalar>(
    pred: &DiffTensor<T>,
    target: &DiffTensor<T>,
    freqs: &[T],
) -> Result<T, AutodiffError> {
    let weights = expand_perceptual_weights(pred, target, freqs, bark_weights)?;
    weighted_mse_loss(pred, target, &weights)
}

/// Gradient of [`bark_weighted_loss`] with respect to `pred`.
///
/// # Errors
///
/// Same conditions as [`bark_weighted_loss`].
pub fn bark_weighted_loss_backward<T: Scalar>(
    pred: &DiffTensor<T>,
    target: &DiffTensor<T>,
    freqs: &[T],
) -> Result<DiffTensor<T>, AutodiffError> {
    let weights = expand_perceptual_weights(pred, target, freqs, bark_weights)?;
    weighted_mse_loss_backward(pred, target, &weights)
}

/// ERB-weighted complex MSE: [`weighted_mse_loss`] with [`erb_weights`].
///
/// Accepts `freqs` of length `pred.data.len()` (flat) or length `n_bins`
/// (broadcast along batch and channel axes).
///
/// # Errors
///
/// Returns an error if the tensors have different shapes, are empty, or if
/// `freqs` has the wrong length.
pub fn erb_weighted_loss<T: Scalar>(
    pred: &DiffTensor<T>,
    target: &DiffTensor<T>,
    freqs: &[T],
) -> Result<T, AutodiffError> {
    let weights = expand_perceptual_weights(pred, target, freqs, erb_weights)?;
    weighted_mse_loss(pred, target, &weights)
}

/// Gradient of [`erb_weighted_loss`] with respect to `pred`.
///
/// # Errors
///
/// Same conditions as [`erb_weighted_loss`].
pub fn erb_weighted_loss_backward<T: Scalar>(
    pred: &DiffTensor<T>,
    target: &DiffTensor<T>,
    freqs: &[T],
) -> Result<DiffTensor<T>, AutodiffError> {
    let weights = expand_perceptual_weights(pred, target, freqs, erb_weights)?;
    weighted_mse_loss_backward(pred, target, &weights)
}

fn scaled_diff_and_target_norms<T: Scalar>(
    pred: &DiffTensor<T>,
    target: &DiffTensor<T>,
    eps: T,
) -> (T, T) {
    let mut max_diff = T::zero();
    let mut max_target = T::zero();
    for (p, t) in pred.data.iter().zip(target.data.iter()) {
        let pm = p.norm();
        let tm = t.norm();
        let d = (pm - tm).abs();
        if d > max_diff {
            max_diff = d;
        }
        if tm > max_target {
            max_target = tm;
        }
    }
    let num = if max_diff > T::zero() {
        let sum_sq: T = pred
            .data
            .iter()
            .zip(target.data.iter())
            .map(|(p, t)| {
                let scaled = (p.norm() - t.norm()) / max_diff;
                scaled * scaled
            })
            .sum();
        max_diff * sum_sq.sqrt()
    } else {
        T::zero()
    };
    let den_norm = if max_target > T::zero() {
        let sum_sq: T = target
            .data
            .iter()
            .map(|t| {
                let scaled = t.norm() / max_target;
                scaled * scaled
            })
            .sum();
        max_target * sum_sq.sqrt()
    } else {
        T::zero()
    };
    (num, den_norm.max(eps))
}

/// Spectral convergence loss between magnitude spectra.
///
/// `L = || |pred| - |target| ||_2 / max(||target||_2, eps)`.
///
/// # Errors
///
/// Returns an error if the tensors have different shapes, are empty, or if
/// `eps` is not positive and finite.
pub fn spectral_convergence_loss<T: Scalar>(
    pred: &DiffTensor<T>,
    target: &DiffTensor<T>,
    eps: T,
) -> Result<T, AutodiffError> {
    validate_loss_inputs(pred, target)?;
    if !eps.is_finite() || eps <= T::zero() {
        return Err(AutodiffError::Message(
            "loss: eps must be positive and finite".to_string(),
        ));
    }
    let (num, den) = scaled_diff_and_target_norms(pred, target, eps);
    Ok(num / den)
}

/// Gradient of [`spectral_convergence_loss`] with respect to `pred`.
///
/// Zero where `|pred_i|` is zero or where the prediction already matches the
/// target (`num == 0`).
///
/// # Errors
///
/// Same conditions as [`spectral_convergence_loss`].
pub fn spectral_convergence_loss_backward<T: Scalar>(
    pred: &DiffTensor<T>,
    target: &DiffTensor<T>,
    eps: T,
) -> Result<DiffTensor<T>, AutodiffError> {
    validate_loss_inputs(pred, target)?;
    if !eps.is_finite() || eps <= T::zero() {
        return Err(AutodiffError::Message(
            "loss: eps must be positive and finite".to_string(),
        ));
    }
    let (num, den) = scaled_diff_and_target_norms(pred, target, eps);
    let mut grad = ndarray::ArrayD::<Complex<T>>::zeros(pred.data.raw_dim());
    if num > T::zero() {
        ndarray::azip!((g in &mut grad, p in &pred.data, t in &target.data) {
            let mag = p.norm();
            *g = if mag > T::zero() {
                // Factor divisions so mag * num * den cannot underflow to 0 in f32.
                (*p / mag) * (((mag - t.norm()) / num) / den)
            } else {
                Complex::new(T::zero(), T::zero())
            };
        });
    }
    Ok(DiffTensor::from_array(grad))
}

/// Mean squared error between log magnitude spectra.
///
/// `L = (1/N) * sum_i (log(|pred_i| + eps) - log(|target_i| + eps))^2`.
///
/// # Errors
///
/// Returns an error if the tensors have different shapes, are empty, or if
/// `eps` is not positive and finite.
pub fn log_magnitude_loss<T: Scalar>(
    pred: &DiffTensor<T>,
    target: &DiffTensor<T>,
    eps: T,
) -> Result<T, AutodiffError> {
    validate_loss_inputs(pred, target)?;
    if !eps.is_finite() || eps <= T::zero() {
        return Err(AutodiffError::Message(
            "loss: eps must be positive and finite".to_string(),
        ));
    }
    Ok(pred
        .data
        .iter()
        .zip(target.data.iter())
        .map(|(p, t)| {
            let diff = (p.norm() + eps).ln() - (t.norm() + eps).ln();
            diff * diff
        })
        .sum::<T>()
        / fconst::<T>(pred.data.len() as f64))
}

/// Gradient of [`log_magnitude_loss`] with respect to `pred`.
///
/// Zero where `|pred_i|` is zero to avoid division by zero.
///
/// # Errors
///
/// Same conditions as [`log_magnitude_loss`].
pub fn log_magnitude_loss_backward<T: Scalar>(
    pred: &DiffTensor<T>,
    target: &DiffTensor<T>,
    eps: T,
) -> Result<DiffTensor<T>, AutodiffError> {
    validate_loss_inputs(pred, target)?;
    if !eps.is_finite() || eps <= T::zero() {
        return Err(AutodiffError::Message(
            "loss: eps must be positive and finite".to_string(),
        ));
    }
    let scale = fconst::<T>(2.0) / fconst::<T>(pred.data.len() as f64);
    let mut grad = ndarray::ArrayD::<Complex<T>>::zeros(pred.data.raw_dim());
    ndarray::azip!((g in &mut grad, p in &pred.data, t in &target.data) {
        let mag = p.norm();
        *g = if mag > T::zero() {
            let diff = (mag + eps).ln() - (t.norm() + eps).ln();
            // Factor divisions so mag * (mag + eps) cannot underflow to 0 in f32.
            (*p / mag) * (scale * diff / (mag + eps))
        } else {
            Complex::new(T::zero(), T::zero())
        };
    });
    Ok(DiffTensor::from_array(grad))
}

fn validate_spectral_scales<T: Scalar>(
    pred: &DiffTensor<T>,
    target: &DiffTensor<T>,
    scales: &[usize],
) -> Result<(), AutodiffError> {
    validate_loss_inputs(pred, target)?;
    if scales.is_empty() {
        return Err(AutodiffError::Message(
            "loss: scales must not be empty".to_string(),
        ));
    }
    if scales.contains(&0) {
        return Err(AutodiffError::Message(
            "loss: scales must all be at least 1".to_string(),
        ));
    }
    Ok(())
}

fn spectral_axis_dims(shape: &[usize]) -> (usize, usize, usize) {
    match shape.len() {
        0 => (1, 1, 1),
        1 => (1, shape[0], 1),
        2 => (1, shape[0], shape[1]),
        _ => (shape[0], shape[1], shape[2..].iter().product()),
    }
}

/// Multi-scale magnitude-spectrum MSE.
///
/// For each pooling window `s` in `scales`, the magnitude spectra are averaged
/// over non-overlapping pools of `s` bins (the final pool may be shorter) and
/// the MSE of the pooled magnitudes is computed; the loss is the mean over
/// scales. Scale 1 reproduces [`magnitude_mse_loss`]. Coarse scales compare
/// spectral envelopes while fine scales preserve detail, mirroring the intent
/// of multi-resolution STFT losses for fixed-grid frequency-domain tensors.
///
/// # Errors
///
/// Returns an error if the tensors have different shapes, are empty, if
/// `scales` is empty, or if any scale is zero.
pub fn multi_scale_spectral_loss<T: Scalar>(
    pred: &DiffTensor<T>,
    target: &DiffTensor<T>,
    scales: &[usize],
) -> Result<T, AutodiffError> {
    validate_spectral_scales(pred, target, scales)?;
    let (batch, n_bins, channels) = spectral_axis_dims(pred.data.shape());
    let pred_mag: Vec<T> = pred.data.iter().map(|c| c.norm()).collect();
    let target_mag: Vec<T> = target.data.iter().map(|c| c.norm()).collect();
    let mut slice_pred = vec![T::zero(); n_bins];
    let mut slice_target = vec![T::zero(); n_bins];
    let mut total = T::zero();
    let n_slices = batch * channels;
    for b in 0..batch {
        for c in 0..channels {
            for bin in 0..n_bins {
                let idx = (b * n_bins + bin) * channels + c;
                slice_pred[bin] = pred_mag[idx];
                slice_target[bin] = target_mag[idx];
            }
            for &s in scales {
                total += pooled_magnitude_mse(&slice_pred, &slice_target, s);
            }
        }
    }
    Ok(total / fconst::<T>((scales.len() * n_slices) as f64))
}

fn pooled_magnitude_mse<T: Scalar>(pred_mag: &[T], target_mag: &[T], window: usize) -> T {
    let n_pools = pred_mag.len().div_ceil(window);
    let mut sum = T::zero();
    for pool in 0..n_pools {
        let start = pool * window;
        let end = (start + window).min(pred_mag.len());
        let len = fconst::<T>((end - start) as f64);
        let mean_pred: T = pred_mag[start..end].iter().copied().sum::<T>() / len;
        let mean_target: T = target_mag[start..end].iter().copied().sum::<T>() / len;
        let diff = mean_pred - mean_target;
        sum += diff * diff;
    }
    sum / fconst::<T>(n_pools as f64)
}

/// Gradient of [`multi_scale_spectral_loss`] with respect to `pred`.
///
/// Each bin's gradient is the mean over scales of its pool's mean-magnitude
/// error, backpropagated through `|pred_i|`; zero where `|pred_i|` is zero.
///
/// # Errors
///
/// Same conditions as [`multi_scale_spectral_loss`].
pub fn multi_scale_spectral_loss_backward<T: Scalar>(
    pred: &DiffTensor<T>,
    target: &DiffTensor<T>,
    scales: &[usize],
) -> Result<DiffTensor<T>, AutodiffError> {
    validate_spectral_scales(pred, target, scales)?;
    let n = pred.data.len();
    let (batch, n_bins, channels) = spectral_axis_dims(pred.data.shape());
    let pred_mag: Vec<T> = pred.data.iter().map(|c| c.norm()).collect();
    let target_mag: Vec<T> = target.data.iter().map(|c| c.norm()).collect();
    // Accumulate per-bin dL/d|pred_i| over scales along the frequency axis for
    // each independent (batch, channel) slice, then chain through |pred_i|.
    let mut dmag = vec![T::zero(); n];
    let n_slices = fconst::<T>((batch * channels) as f64);
    let n_scales = fconst::<T>(scales.len() as f64);
    for b in 0..batch {
        for c in 0..channels {
            for &window in scales {
                let n_pools = n_bins.div_ceil(window);
                for pool in 0..n_pools {
                    let start = pool * window;
                    let end = (start + window).min(n_bins);
                    let len = fconst::<T>((end - start) as f64);
                    let mut mean_pred = T::zero();
                    let mut mean_target = T::zero();
                    for bin in start..end {
                        let idx = (b * n_bins + bin) * channels + c;
                        mean_pred += pred_mag[idx];
                        mean_target += target_mag[idx];
                    }
                    mean_pred /= len;
                    mean_target /= len;
                    let coeff = fconst::<T>(2.0) * (mean_pred - mean_target)
                        / (n_slices * n_scales * fconst::<T>(n_pools as f64) * len);
                    for bin in start..end {
                        let idx = (b * n_bins + bin) * channels + c;
                        dmag[idx] += coeff;
                    }
                }
            }
        }
    }
    let dmag_array = ndarray::ArrayD::from_shape_vec(pred.data.raw_dim(), dmag)
        .map_err(|e| AutodiffError::Message(e.to_string()))?;
    let mut grad = ndarray::ArrayD::<Complex<T>>::zeros(pred.data.raw_dim());
    ndarray::azip!((g in &mut grad, p in &pred.data, &d in &dmag_array) {
        let mag = p.norm();
        *g = if mag > T::zero() { (*p / mag) * d } else { Complex::new(T::zero(), T::zero()) };
    });
    Ok(DiffTensor::from_array(grad))
}
