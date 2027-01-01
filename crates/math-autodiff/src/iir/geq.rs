//! Fixed-frequency graphic equalizer with learnable per-band gains.

#![allow(
    clippy::uninlined_format_args,
    reason = "format strings are clearer with explicit arguments in error messages"
)]

use ndarray::{Array3, Array4, ArrayD, Axis, IxDyn};
use num_complex::Complex;
use std::cell::RefCell;

use crate::dual::Dual;
use crate::error::AutodiffError;
use crate::iir::response::{
    BasisCache, SosFrequencyBasis, SosVjpScratch, sos_coefficient_vjp_with_basis_into,
    sos_frequency_response_into,
};
use crate::module::{
    DiffModule, Scalar, ensure_buffer, fconst, to_f64, validate_spectral_gradient_shape,
};
use crate::tensor::DiffTensor;
use crate::transfer::{TransferModule, ZContour};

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

#[derive(Debug, Clone)]
struct GeqScratch<T> {
    b: Array4<Complex<T>>,
    a: Array4<Complex<T>>,
    h: Array3<Complex<T>>,
    b_resp: Array4<Complex<T>>,
    a_resp: Array4<Complex<T>>,
    dl_dh: Array3<Complex<T>>,
    vjp: SosVjpScratch<T>,
}

/// Fixed-frequency bank of peaking biquads at ISO octave center frequencies.
///
/// Each band/channel has a single learnable positive linear centre gain. The
/// cascade is evaluated directly across diagonal `(n_bands, 3, n_channels, 1)`
/// sections in $O(M C (K + B))$ without dense $O(C^2)$ off-diagonal work.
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
    scratch: RefCell<GeqScratch<T>>,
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
        if !alias_decay_db.is_finite() {
            return Err(AutodiffError::Message(format!(
                "GraphicEq: alias_decay_db must be finite, got {}",
                alias_decay_db
            )));
        }

        let frequencies: Vec<T> = ISO_CENTER_FREQUENCIES[..n_bands]
            .iter()
            .map(|&f| fconst::<T>(f).min(fs * fconst::<T>(0.499)))
            .collect();

        let param = ArrayD::ones(IxDyn(&[n_bands, n_channels]));
        let param_grad = ArrayD::zeros(IxDyn(&[n_bands, n_channels]));

        Ok(Self {
            nfft,
            fs,
            n_bands,
            n_channels,
            frequencies,
            alias_decay_db,
            param,
            param_grad,
            scratch: RefCell::new(GeqScratch {
                b: Array4::zeros((0, 0, 0, 0)),
                a: Array4::zeros((0, 0, 0, 0)),
                h: Array3::zeros((0, 0, 0)),
                b_resp: Array4::zeros((0, 0, 0, 0)),
                a_resp: Array4::zeros((0, 0, 0, 0)),
                dl_dh: Array3::zeros((0, 0, 0)),
                vjp: SosVjpScratch::new(),
            }),
        })
    }

    fn n_bins(&self) -> usize {
        self.nfft / 2 + 1
    }

    #[allow(clippy::cast_precision_loss)]
    fn gamma(&self) -> [T; 3] {
        let gamma = fconst::<T>(10.0)
            .powf(-self.alias_decay_db.abs() / (fconst::<T>(20.0) * fconst::<T>(self.nfft as f64)));
        [T::one(), gamma, gamma * gamma]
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

    fn fill_diag_coeffs(&self, b: &mut Array4<Complex<T>>, a: &mut Array4<Complex<T>>) {
        if b.dim() != (self.n_bands, 3, self.n_channels, 1) {
            *b = Array4::zeros((self.n_bands, 3, self.n_channels, 1));
        }
        if a.dim() != (self.n_bands, 3, self.n_channels, 1) {
            *a = Array4::zeros((self.n_bands, 3, self.n_channels, 1));
        }
        for (band, &fc) in self.frequencies.iter().enumerate() {
            for ch in 0..self.n_channels {
                let gain = self.param[[band, ch]];
                let (b_peak, a_peak) = peak_coefficients(fc, fconst::<T>(DEFAULT_Q), self.fs, gain);
                for tap in 0..3 {
                    b[[band, tap, ch, 0]] = Complex::new(b_peak[tap], T::zero());
                    a[[band, tap, ch, 0]] = Complex::new(a_peak[tap], T::zero());
                }
            }
        }
    }
}

impl<T: BasisCache> DiffModule<T> for GraphicEq<T> {
    fn forward(&self, input: &DiffTensor<T>) -> Result<DiffTensor<T>, AutodiffError> {
        let mut out = DiffTensor::zeros(IxDyn(&[0]));
        self.forward_into(input, &mut out)?;
        Ok(out)
    }

    fn forward_into(
        &self,
        input: &DiffTensor<T>,
        out: &mut DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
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

        let gamma = self.gamma();
        let basis = SosFrequencyBasis::new(self.nfft, &gamma);
        let mut scratch = self.scratch.borrow_mut();
        let GeqScratch { b, a, h, .. } = &mut *scratch;
        self.fill_diag_coeffs(b, a);
        sos_frequency_response_into(b, a, &basis, h);

        ensure_buffer(out, input_shape);
        let n_ch = self.n_channels;
        if input_shape.len() == 3
            && let Some(h_data) = h.as_slice()
            && let Some(in_data) = input.data.as_slice()
            && let Some(out_data) = out.data.as_slice_mut()
        {
            let batch = input_shape[0];
            for ch in 0..n_ch {
                for bin in 0..n_bins {
                    let h_val = h_data[bin * n_ch + ch];
                    for batch_idx in 0..batch {
                        let idx = (batch_idx * n_bins + bin) * n_ch + ch;
                        out_data[idx] = in_data[idx] * h_val;
                    }
                }
            }
            return Ok(());
        }

        for ch in 0..n_ch {
            for bin in 0..n_bins {
                let h_val = h[[bin, ch, 0]];
                let in_axis2 = input.data.index_axis(Axis(2), ch);
                let in_bin = in_axis2.index_axis(Axis(1), bin);
                let mut out_axis2 = out.data.index_axis_mut(Axis(2), ch);
                let mut out_bin = out_axis2.index_axis_mut(Axis(1), bin);
                for (dst, &src) in out_bin.iter_mut().zip(in_bin.iter()) {
                    *dst = src * h_val;
                }
            }
        }
        Ok(())
    }

    fn backward(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<DiffTensor<T>, AutodiffError> {
        let mut grad_input = DiffTensor::zeros(IxDyn(&[0]));
        self.backward_into(input, output, grad_output, &mut grad_input)?;
        Ok(grad_input)
    }

    fn backward_into(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
        grad_input_out: &mut DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        self.backward_params_only(input, output, grad_output)?;

        let input_shape = input.data.shape();
        let n_bins = input_shape[1];
        let n_ch = self.n_channels;
        ensure_buffer(grad_input_out, input_shape);
        let scratch = self.scratch.borrow();
        let h = &scratch.h;

        if input_shape.len() == 3
            && let Some(h_data) = h.as_slice()
            && let Some(grad_data) = grad_output.data.as_slice()
            && let Some(out_data) = grad_input_out.data.as_slice_mut()
        {
            let batch = input_shape[0];
            for ch in 0..n_ch {
                for bin in 0..n_bins {
                    let h_conj = h_data[bin * n_ch + ch].conj();
                    for batch_idx in 0..batch {
                        let idx = (batch_idx * n_bins + bin) * n_ch + ch;
                        out_data[idx] = grad_data[idx] * h_conj;
                    }
                }
            }
            return Ok(());
        }

        for ch in 0..n_ch {
            for bin in 0..n_bins {
                let h_conj = h[[bin, ch, 0]].conj();
                let grad_axis2 = grad_output.data.index_axis(Axis(2), ch);
                let grad_bin = grad_axis2.index_axis(Axis(1), bin);
                let mut out_axis2 = grad_input_out.data.index_axis_mut(Axis(2), ch);
                let mut out_bin = out_axis2.index_axis_mut(Axis(1), bin);
                for (dst, &g) in out_bin.iter_mut().zip(grad_bin.iter()) {
                    *dst = g * h_conj;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn backward_params_only(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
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
        let n_ch = input_shape[2];
        if n_bins != self.n_bins() {
            return Err(AutodiffError::Message(format!(
                "GraphicEq::backward: expected {} frequency bins, got {}",
                self.n_bins(),
                n_bins
            )));
        }
        if n_ch != self.n_channels {
            return Err(AutodiffError::Message(format!(
                "GraphicEq::backward: expected {} input channels, got {}",
                self.n_channels, n_ch
            )));
        }

        let gamma = self.gamma();
        let basis = SosFrequencyBasis::new(self.nfft, &gamma);
        let mut scratch = self.scratch.borrow_mut();
        let GeqScratch {
            b,
            a,
            h,
            b_resp,
            a_resp,
            dl_dh,
            vjp,
        } = &mut *scratch;
        self.fill_diag_coeffs(b, a);

        if dl_dh.dim() != (n_bins, n_ch, 1) {
            *dl_dh = Array3::zeros((n_bins, n_ch, 1));
        }
        if h.dim() != (n_bins, n_ch, 1) {
            *h = Array3::zeros((n_bins, n_ch, 1));
        }
        if b_resp.dim() != (self.n_bands, n_bins, n_ch, 1) {
            *b_resp = Array4::zeros((self.n_bands, n_bins, n_ch, 1));
        }
        if a_resp.dim() != (self.n_bands, n_bins, n_ch, 1) {
            *a_resp = Array4::zeros((self.n_bands, n_bins, n_ch, 1));
        }

        if input_shape.len() == 3
            && grad_shape.len() == 3
            && let Some(grad_data) = grad_output.data.as_slice()
            && let Some(in_data) = input.data.as_slice()
            && let Some(dl_data) = dl_dh.as_slice_mut()
        {
            let batch = input_shape[0];
            for ch in 0..n_ch {
                for bin in 0..n_bins {
                    let mut accum = Complex::new(T::zero(), T::zero());
                    for batch_idx in 0..batch {
                        let idx = (batch_idx * n_bins + bin) * n_ch + ch;
                        accum += grad_data[idx] * in_data[idx].conj();
                    }
                    dl_data[bin * n_ch + ch] = accum;
                }
            }
        } else {
            for ch in 0..n_ch {
                let grad_axis2 = grad_output.data.index_axis(Axis(2), ch);
                let in_axis2 = input.data.index_axis(Axis(2), ch);
                for bin in 0..n_bins {
                    let grad_bin = grad_axis2.index_axis(Axis(1), bin);
                    let in_bin = in_axis2.index_axis(Axis(1), bin);
                    dl_dh[[bin, ch, 0]] = grad_bin
                        .iter()
                        .zip(in_bin.iter())
                        .map(|(g, x)| *g * x.conj())
                        .sum::<Complex<T>>();
                }
            }
        }

        sos_coefficient_vjp_with_basis_into(b, a, &basis, dl_dh, h, b_resp, a_resp, vjp)?;

        for (band, &fc) in self.frequencies.iter().enumerate() {
            for ch in 0..n_ch {
                let gain = self.param[[band, ch]];
                let (dnum_dg, dden_dg) =
                    peak_coefficient_gain_derivatives(fc, fconst::<T>(DEFAULT_Q), self.fs, gain);
                let mut accum = T::zero();
                for tap in 0..3 {
                    accum += vjp.db[[band, tap, ch, 0]] * dnum_dg[tap]
                        + vjp.da[[band, tap, ch, 0]] * dden_dg[tap];
                }
                self.param_grad[[band, ch]] += accum;
            }
        }

        Ok(())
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
    }

    fn fold_parameters(&self, visitor: &mut dyn FnMut(&ArrayD<T>)) {
        visitor(&self.param);
    }

    fn transfer_response_into(&self, out: &mut Array3<Complex<T>>) -> Result<bool, AutodiffError> {
        self.validate_state("GraphicEq::transfer_response_into")?;
        let gamma = self.gamma();
        let basis = SosFrequencyBasis::new(self.nfft, &gamma);
        let mut scratch = self.scratch.borrow_mut();
        let GeqScratch { b, a, h, .. } = &mut *scratch;
        self.fill_diag_coeffs(b, a);
        sos_frequency_response_into(b, a, &basis, h);
        let n_bins = self.n_bins();
        let n_ch = self.n_channels;
        if out.dim() == (n_bins, n_ch, n_ch) {
            out.fill(Complex::new(T::zero(), T::zero()));
        } else {
            *out = Array3::zeros((n_bins, n_ch, n_ch));
        }
        for bin in 0..n_bins {
            for ch in 0..n_ch {
                out[[bin, ch, ch]] = h[[bin, ch, 0]];
            }
        }
        Ok(true)
    }
}

impl<T: BasisCache> TransferModule<T> for GraphicEq<T> {
    fn input_channels(&self) -> usize {
        self.n_channels
    }

    fn output_channels(&self) -> usize {
        self.n_channels
    }

    fn transfer_response(
        &self,
        contour: &ZContour<T>,
    ) -> Result<Array3<Complex<T>>, AutodiffError> {
        self.validate_state("GraphicEq::transfer_response")?;
        let g = contour.gamma;
        let gamma = [T::one(), g, g * g];
        let basis = SosFrequencyBasis::new(contour.nfft, &gamma);
        let mut scratch = self.scratch.borrow_mut();
        let GeqScratch { b, a, h, .. } = &mut *scratch;
        self.fill_diag_coeffs(b, a);
        sos_frequency_response_into(b, a, &basis, h);
        let n_bins = contour.n_bins();
        let n_ch = self.n_channels;
        let mut out = Array3::zeros((n_bins, n_ch, n_ch));
        for bin in 0..n_bins {
            for ch in 0..n_ch {
                out[[bin, ch, ch]] = h[[bin, ch, 0]];
            }
        }
        Ok(out)
    }
}
