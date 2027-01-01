//! Time-domain signal generators for differentiable DSP experiments.

#![allow(
    clippy::cast_precision_loss,
    reason = "sample counts and channel counts fit exactly in f64 for practical values"
)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "signal indices are derived from positive finite floating-point intervals and clamped to valid ranges"
)]

use std::f64::consts::PI;

use ndarray::Array3;
use num_complex::Complex;
use rand::RngExt;

use crate::error::AutodiffError;
use crate::module::{Scalar, fconst};
use crate::tensor::DiffTensor;

/// Available signal types for `signal_gallery`.
#[derive(Debug, Clone, Copy)]
pub enum SignalType {
    /// Single unit impulse at sample 0.
    Impulse,
    /// Sine wave at `freq_hz`.
    Sine {
        /// Frequency in Hz.
        freq_hz: f64,
    },
    /// Linear sweep from `f0_hz` to `f1_hz`.
    Sweep {
        /// Start frequency in Hz.
        f0_hz: f64,
        /// End frequency in Hz.
        f1_hz: f64,
    },
    /// Uniform white noise in `[-1, 1)`.
    WhiteNoise,
    /// Exponential decay with time constant controlled by `rate`.
    ExpDecay {
        /// Decay rate in s⁻¹ (higher = faster decay).
        rate: f64,
    },
    /// Velvet noise with average `density` impulses per second.
    VelvetNoise {
        /// Impulse density in impulses per second.
        density: f64,
    },
}

/// Fallible version of [`signal_gallery`] returning an error instead of
/// panicking on invalid dimensions or non-finite parameters.
///
/// # Errors
///
/// Returns an error if dimensions or signal parameters are invalid or non-finite.
pub fn try_signal_gallery<T: Scalar>(
    signal_type: SignalType,
    n_samples: usize,
    n_channels: usize,
    fs: f64,
) -> Result<DiffTensor<T>, AutodiffError> {
    if n_samples == 0 {
        return Err(AutodiffError::Message(
            "signal_gallery: n_samples must be greater than 0".to_string(),
        ));
    }
    if n_channels == 0 {
        return Err(AutodiffError::Message(
            "signal_gallery: n_channels must be greater than 0".to_string(),
        ));
    }
    if !(fs > 0.0 && fs.is_finite()) {
        return Err(AutodiffError::Message(
            "signal_gallery: fs must be positive and finite".to_string(),
        ));
    }
    match signal_type {
        SignalType::Impulse | SignalType::WhiteNoise => {}
        SignalType::Sine { freq_hz } => {
            if !freq_hz.is_finite() {
                return Err(AutodiffError::Message(
                    "signal_gallery: sine frequency must be finite".to_string(),
                ));
            }
        }
        SignalType::Sweep { f0_hz, f1_hz } => {
            if !(f0_hz.is_finite() && f1_hz.is_finite()) {
                return Err(AutodiffError::Message(
                    "signal_gallery: sweep frequencies must be finite".to_string(),
                ));
            }
        }
        SignalType::ExpDecay { rate } => {
            if !(rate >= 0.0 && rate.is_finite()) {
                return Err(AutodiffError::Message(
                    "signal_gallery: decay rate must be non-negative and finite".to_string(),
                ));
            }
        }
        SignalType::VelvetNoise { density } => {
            if !(density > 0.0 && density.is_finite()) {
                return Err(AutodiffError::Message(
                    "signal_gallery: velvet noise density must be positive and finite".to_string(),
                ));
            }
            if density > fs {
                return Err(AutodiffError::Message(
                    "signal_gallery: velvet noise density must not exceed the sample rate"
                        .to_string(),
                ));
            }
        }
    }
    Ok(signal_gallery(signal_type, n_samples, n_channels, fs))
}

/// Generate a real-valued signal of shape `(1, n_samples, n_channels)`.
///
/// The returned tensor contains complex samples with zero imaginary part so it
/// can be fed directly into `Fft`/`Shell`.
///
/// # Panics
///
/// Panics if dimensions or signal parameters are invalid or non-finite.
#[must_use]
pub fn signal_gallery<T: Scalar>(
    signal_type: SignalType,
    n_samples: usize,
    n_channels: usize,
    fs: f64,
) -> DiffTensor<T> {
    assert!(
        n_samples > 0,
        "signal_gallery: n_samples must be greater than 0"
    );
    assert!(
        n_channels > 0,
        "signal_gallery: n_channels must be greater than 0"
    );
    assert!(
        fs > 0.0 && fs.is_finite(),
        "signal_gallery: fs must be positive and finite"
    );

    let mut data = Array3::<Complex<T>>::zeros((1, n_samples, n_channels));

    match signal_type {
        SignalType::Impulse => {
            for ch in 0..n_channels {
                data[[0, 0, ch]] = Complex::new(T::one(), T::zero());
            }
        }
        SignalType::Sine { freq_hz } => {
            assert!(
                freq_hz.is_finite(),
                "signal_gallery: sine frequency must be finite"
            );
            let omega = 2.0 * PI * freq_hz / fs;
            for n in 0..n_samples {
                let sample = Complex::new(fconst::<T>((omega * n as f64).sin()), T::zero());
                for ch in 0..n_channels {
                    data[[0, n, ch]] = sample;
                }
            }
        }
        SignalType::Sweep { f0_hz, f1_hz } => {
            assert!(
                f0_hz.is_finite() && f1_hz.is_finite(),
                "signal_gallery: sweep frequencies must be finite"
            );
            let duration = n_samples as f64 / fs;
            for n in 0..n_samples {
                let t = n as f64 / fs;
                // Linear chirp phase: phi(t) = 2*pi*(f0*t + (f1-f0)*t^2/(2*T))
                let phase = 2.0 * PI * (f0_hz * t + (f1_hz - f0_hz) * t * t / (2.0 * duration));
                let sample = Complex::new(fconst::<T>(phase.sin()), T::zero());
                for ch in 0..n_channels {
                    data[[0, n, ch]] = sample;
                }
            }
        }
        SignalType::WhiteNoise => {
            let mut rng = rand::rng();
            for n in 0..n_samples {
                for ch in 0..n_channels {
                    data[[0, n, ch]] =
                        Complex::new(fconst::<T>(rng.random::<f64>() * 2.0 - 1.0), T::zero());
                }
            }
        }
        SignalType::ExpDecay { rate } => {
            assert!(
                rate >= 0.0 && rate.is_finite(),
                "signal_gallery: decay rate must be non-negative and finite"
            );
            for n in 0..n_samples {
                let sample = Complex::new(fconst::<T>((-rate * n as f64 / fs).exp()), T::zero());
                for ch in 0..n_channels {
                    data[[0, n, ch]] = sample;
                }
            }
        }
        SignalType::VelvetNoise { density } => {
            assert!(
                density > 0.0 && density.is_finite(),
                "signal_gallery: velvet noise density must be positive and finite"
            );
            assert!(
                density <= fs,
                "signal_gallery: velvet noise density must not exceed the sample rate"
            );
            let td = fs / density; // average spacing in samples
            let num_impulses = (n_samples as f64 / td).floor() as usize;
            let mut rng = rand::rng();

            for ch in 0..n_channels {
                for i in 0..num_impulses.max(1) {
                    let grid = i as f64 * td;
                    let jitter = rng.random::<f64>() * (td - 1.0);
                    let mut idx = (grid + jitter).ceil() as usize;
                    if i == 0 {
                        idx = 0;
                    }
                    idx = idx.min(n_samples - 1);
                    let sign = if rng.random::<bool>() { 1.0 } else { -1.0 };
                    data[[0, idx, ch]] = Complex::new(fconst::<T>(sign), T::zero());
                }
            }
        }
    }

    DiffTensor::from_array(data.into_dyn())
}
