//! Fixed-frequency graphic equalizer with learnable per-band gains.

#![allow(
    clippy::uninlined_format_args,
    reason = "format strings are clearer with explicit arguments in error messages"
)]

use ndarray::{ArrayD, IxDyn};

use crate::dual::Dual;
use crate::error::AutodiffError;
use crate::iir::response::BasisCache;
use crate::iir::sos_filter::SosFilter;
use crate::module::{DiffModule, Scalar, fconst, to_f64, validate_spectral_gradient_shape};
use crate::tensor::DiffTensor;

/// Default quality factor for the peaking biquad sections.
pub const DEFAULT_Q: f64 = 1.0 / std::f64::consts::SQRT_2;
const MIN_LINEAR_GAIN: f64 = 1e-3;
const MAX_LINEAR_GAIN: f64 = 1e3;

/// ISO octave center frequencies from 31.25 Hz to 16 kHz.
const ISO_CENTER_FREQUENCIES: [f64; 10] = [
    31.25, 62.5, 125.0, 250.0, 500.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0, 16_000.0,
];

/// Build normalized peaking-biquad coefficients whose centre gain is given as
/// a positive linear amplitude.
fn peak_coefficients<T: Scalar>(fc: T, q: T, fs: T, linear_gain: T) -> ([T; 3], [T; 3]) {
    // RBJ coefficient math runs in f64 (the external biquad designer's native
    // precision) and is cast once; the gradient path stays in T.
    let fc = to_f64(fc);
    let q = to_f64(q);
    let fs = to_f64(fs);
    let linear_gain = to_f64(linear_gain);
    let gain_db = 20.0 * linear_gain.clamp(MIN_LINEAR_GAIN, MAX_LINEAR_GAIN).log10();
    let coeffs = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Peak,
        fc,
        fs,
        q,
        gain_db,
    )
    .coefficients();
    (
        [
            fconst::<T>(coeffs.b0),
            fconst::<T>(coeffs.b1),
            fconst::<T>(coeffs.b2),
        ],
        [T::one(), fconst::<T>(coeffs.a1), fconst::<T>(coeffs.a2)],
    )
}

fn peak_coefficient_gain_derivatives<T: Scalar>(
    fc: T,
    q: T,
    fs: T,
    linear_gain: T,
) -> ([T; 3], [T; 3]) {
    if !(fconst::<T>(MIN_LINEAR_GAIN)..fconst::<T>(MAX_LINEAR_GAIN)).contains(&linear_gain) {
        return ([T::zero(); 3], [T::zero(); 3]);
    }
    // Exact forward-mode Dual differentiation w.r.t. linear_gain:
    // A = 10^(gain_db / 40) = sqrt(linear_gain).
    let g_d = Dual::<f64, 1>::variable(to_f64(linear_gain), 0);
    let a = g_d.sqrt();
    let omega = 2.0 * std::f64::consts::PI * to_f64(fc) / to_f64(fs);
    let (sn, cs) = omega.sin_cos();
    let alpha = Dual::constant(sn / (2.0 * to_f64(q).max(1.0e-2)));
    let one = Dual::one();
    let neg_two_cs = Dual::constant(-2.0 * cs);

    let a0 = one + alpha / a;
    if a0.val.abs() < 1e-15 {
        return ([T::zero(); 3], [T::zero(); 3]);
    }
    let b0 = (one + alpha * a) / a0;
    let b1 = neg_two_cs / a0;
    let b2 = (one - alpha * a) / a0;
    let a1 = neg_two_cs / a0;
    let a2 = (one - alpha / a) / a0;

    (
        [
            fconst::<T>(b0.eps[0]),
            fconst::<T>(b1.eps[0]),
            fconst::<T>(b2.eps[0]),
        ],
        [T::zero(), fconst::<T>(a1.eps[0]), fconst::<T>(a2.eps[0])],
    )
}

/// Fixed-frequency bank of peaking biquads at ISO octave center frequencies.
///
/// Each band/channel has a single learnable positive linear centre gain. The underlying
/// cascade is a [`SosFilter`] whose coefficients are rebuilt from the gain
/// parameters on every forward/backward pass.
#[derive(Debug, Clone)]
pub struct GraphicEq<T = f64> {
    pub nfft: usize,
    pub fs: T,
    pub n_bands: usize,
    pub n_channels: usize,
    pub frequencies: Vec<T>,
    pub alias_decay_db: T,
    pub param: ArrayD<T>,
    pub param_grad: ArrayD<T>,
    inner: SosFilter<T>,
}

impl<T: BasisCache> GraphicEq<T> {
    /// Create a new graphic equalizer.
    ///
    /// `n_bands` selects the first `n_bands` frequencies from the ISO octave
    /// center list. `n_channels` is both the input and output channel count;
    /// each channel is processed independently by the same filter bank.
    ///
    /// # Errors
    ///
    /// Returns an error if `nfft`, `n_bands`, or `n_channels` is zero, or if
    /// `n_bands` exceeds the number of available ISO center frequencies.
    pub fn new(
        nfft: usize,
        fs: T,
        n_bands: usize,
        n_channels: usize,
        alias_decay_db: T,
    ) -> Result<Self, AutodiffError> {
        if nfft == 0 {
            return Err(AutodiffError::Message(format!(
                "GraphicEq: nfft must be greater than 0, got {nfft}"
            )));
        }
        if n_bands == 0 {
            return Err(AutodiffError::Message(format!(
                "GraphicEq: n_bands must be greater than 0, got {n_bands}"
            )));
        }
        if n_channels == 0 {
            return Err(AutodiffError::Message(format!(
                "GraphicEq: n_channels must be greater than 0, got {n_channels}"
            )));
        }
        if n_bands > ISO_CENTER_FREQUENCIES.len() {
            return Err(AutodiffError::Message(format!(
                "GraphicEq: n_bands {} exceeds available ISO center frequencies {}",
                n_bands,
                ISO_CENTER_FREQUENCIES.len()
            )));
        }
        if fs <= T::zero() || !fs.is_finite() {
            return Err(AutodiffError::Message(format!(
                "GraphicEq: sample rate must be positive and finite, got {}",
                fs
            )));
        }

        let frequencies: Vec<T> = ISO_CENTER_FREQUENCIES[..n_bands]
            .iter()
            .map(|&f| fconst::<T>(f).min(fs * fconst::<T>(0.499)))
            .collect();

        let param = ArrayD::ones(IxDyn(&[n_bands, n_channels]));
        let param_grad = ArrayD::zeros(IxDyn(&[n_bands, n_channels]));
        let inner = SosFilter::<T>::new(nfft, n_bands, n_channels, n_channels, alias_decay_db)?;

        let mut geq = Self {
            nfft,
            fs,
            n_bands,
            n_channels,
            frequencies,
            alias_decay_db,
            param,
            param_grad,
            inner,
        };
        geq.rebuild_inner();
        Ok(geq)
    }

    fn n_bins(&self) -> usize {
        self.nfft / 2 + 1
    }

    fn validate_state(&self, context: &str) -> Result<(), AutodiffError> {
        if self.nfft == 0 || self.n_bands == 0 || self.n_channels == 0 {
            return Err(AutodiffError::Message(format!(
                "{context}: nfft, n_bands, and n_channels must be greater than 0"
            )));
        }
        if self.fs <= T::zero() || !self.fs.is_finite() {
            return Err(AutodiffError::Message(format!(
                "{context}: sample rate must be positive and finite, got {}",
                self.fs
            )));
        }
        if !self.alias_decay_db.is_finite() {
            return Err(AutodiffError::Message(format!(
                "{context}: alias_decay_db must be finite, got {}",
                self.alias_decay_db
            )));
        }
        if self.param.shape() != [self.n_bands, self.n_channels] {
            return Err(AutodiffError::Message(format!(
                "{context}: expected param shape [{}, {}], got {:?}",
                self.n_bands,
                self.n_channels,
                self.param.shape()
            )));
        }
        if !self.param.iter().all(|v| v.is_finite()) {
            return Err(AutodiffError::Message(format!(
                "{context}: param must contain only finite values"
            )));
        }
        Ok(())
    }

    /// Fill an SOS coefficient tensor for a graphic EQ.
    ///
    /// `param` must have shape `(n_bands, 6, n_channels, n_channels)`.
    /// Per-channel diagonal coefficients realize the peaking filters; all
    /// off-diagonal couplings are set to a zero-response section
    /// (`b = [0, 0, 0]`, `a = [1, 0, 0]`) so that the cascade response stays
    /// finite and the output channel matrix remains diagonal.
    fn fill_sos_param(param: &mut ArrayD<T>, frequencies: &[T], gains: &ArrayD<T>, fs: T) {
        let n_bands = frequencies.len();
        let n_channels = gains.shape()[1];
        param.fill(T::zero());
        for band in 0..n_bands {
            for out_ch in 0..n_channels {
                for in_ch in 0..n_channels {
                    param[[band, 3, out_ch, in_ch]] = T::one();
                }
            }
        }
        for (band, &fc) in frequencies.iter().enumerate() {
            for ch in 0..n_channels {
                let gain = gains[[band, ch]];
                let (b_peak, a) = peak_coefficients(fc, fconst::<T>(DEFAULT_Q), fs, gain);
                for (tap, &b_tap) in b_peak.iter().enumerate() {
                    param[[band, tap, ch, ch]] = b_tap;
                    param[[band, 3 + tap, ch, ch]] = a[tap];
                }
            }
        }
    }

    /// Rebuild the inner SOS coefficients from the current gain parameters.
    fn rebuild_inner(&mut self) {
        Self::fill_sos_param(
            &mut self.inner.param,
            &self.frequencies,
            &self.param,
            self.fs,
        );
    }

    /// Build a fresh inner SOS filter reflecting the current parameters.
    ///
    /// Used by the immutable `forward` pass.
    fn build_fresh_inner(&self) -> Result<SosFilter<T>, AutodiffError> {
        let mut inner = SosFilter::<T>::new(
            self.nfft,
            self.n_bands,
            self.n_channels,
            self.n_channels,
            self.alias_decay_db,
        )?;
        Self::fill_sos_param(&mut inner.param, &self.frequencies, &self.param, self.fs);
        Ok(inner)
    }

    /// Map the inner SOS coefficient gradients back to per-band gain gradients.
    fn map_inner_grad(&mut self) {
        for (band, &fc) in self.frequencies.iter().enumerate() {
            for ch in 0..self.n_channels {
                let gain = self.param[[band, ch]];
                let (numerator_gain_derivative, denominator_gain_derivative) =
                    peak_coefficient_gain_derivatives(fc, fconst::<T>(DEFAULT_Q), self.fs, gain);
                let mut accum = T::zero();
                for tap in 0..3 {
                    accum +=
                        self.inner.param_grad[[band, tap, ch, ch]] * numerator_gain_derivative[tap];
                    accum += self.inner.param_grad[[band, 3 + tap, ch, ch]]
                        * denominator_gain_derivative[tap];
                }
                self.param_grad[[band, ch]] += accum;
            }
        }
    }
}

impl<T: BasisCache> DiffModule<T> for GraphicEq<T> {
    fn forward(&self, input: &DiffTensor<T>) -> Result<DiffTensor<T>, AutodiffError> {
        self.validate_state("GraphicEq::forward")?;
        let input_shape = input.data.shape();
        if input_shape.len() < 3 {
            return Err(AutodiffError::Message(format!(
                "GraphicEq::forward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        }
        let n_bins = input_shape[1];
        let n_in = input_shape[2];
        if n_bins != self.n_bins() {
            return Err(AutodiffError::Message(format!(
                "GraphicEq::forward: expected {} frequency bins, got {}",
                self.n_bins(),
                n_bins
            )));
        }
        if n_in != self.n_channels {
            return Err(AutodiffError::Message(format!(
                "GraphicEq::forward: expected {} input channels, got {}",
                self.n_channels, n_in
            )));
        }

        let inner = self.build_fresh_inner()?;
        inner.forward(input)
    }

    fn backward(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<DiffTensor<T>, AutodiffError> {
        self.validate_state("GraphicEq::backward")?;
        let input_shape = input.data.shape();
        let grad_shape = grad_output.data.shape();
        let output_shape = output.data.shape();
        validate_spectral_gradient_shape(
            "GraphicEq::backward",
            input_shape,
            grad_shape,
            self.n_channels,
        )?;
        if grad_shape != output_shape {
            return Err(AutodiffError::Message(format!(
                "GraphicEq::backward: grad_output shape {:?} does not match output shape {:?}",
                grad_shape, output_shape
            )));
        }
        if input_shape.len() < 3 {
            return Err(AutodiffError::Message(format!(
                "GraphicEq::backward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        }
        let n_bins = input_shape[1];
        let n_in = input_shape[2];
        if n_bins != self.n_bins() {
            return Err(AutodiffError::Message(format!(
                "GraphicEq::backward: expected {} frequency bins, got {}",
                self.n_bins(),
                n_bins
            )));
        }
        if n_in != self.n_channels {
            return Err(AutodiffError::Message(format!(
                "GraphicEq::backward: expected {} input channels, got {}",
                self.n_channels, n_in
            )));
        }

        self.rebuild_inner();
        self.inner.zero_grad();
        let grad_input = self.inner.backward(input, output, grad_output)?;
        self.map_inner_grad();

        Ok(grad_input)
    }

    fn input_channels(&self) -> usize {
        self.n_channels
    }

    fn output_channels(&self) -> usize {
        self.n_channels
    }

    fn n_bins(&self) -> usize {
        self.nfft / 2 + 1
    }

    fn parameters(&self) -> Vec<&ArrayD<T>> {
        vec![&self.param]
    }

    fn parameters_mut(&mut self) -> Vec<&mut ArrayD<T>> {
        vec![&mut self.param]
    }

    fn gradients(&self) -> Vec<&ArrayD<T>> {
        vec![&self.param_grad]
    }

    fn zero_grad(&mut self) {
        self.param_grad.fill(T::zero());
        self.inner.zero_grad();
    }
}
