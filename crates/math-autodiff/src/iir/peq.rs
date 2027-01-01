//! Differentiable parametric equalizer: cascade of peaking or shelving sections.

#![allow(
    clippy::cast_precision_loss,
    reason = "nfft is an audio buffer length that fits exactly in f64 for practical values"
)]
#![allow(
    clippy::similar_names,
    reason = "coefficient derivative names are intentionally paired (db_dparam/da_dparam)"
)]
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

/// Minimum allowed quality factor.
const Q_MIN: f64 = 0.1;
/// Maximum allowed quality factor.
const Q_MAX: f64 = 20.0;
/// Minimum allowed gain in dB.
const GAIN_DB_MIN: f64 = -60.0;
/// Maximum allowed gain in dB.
const GAIN_DB_MAX: f64 = 60.0;

/// Parametric EQ band type.
#[derive(Debug, Clone, Copy)]
pub enum PeqBandType {
    /// Peaking (bell) filter.
    Peak,
    /// Low shelving filter.
    Lowshelf,
    /// High shelving filter.
    Highshelf,
}

/// Coefficients and their physical parameter derivatives for a single
/// peaking/shelving section.
#[derive(Debug, Clone, Copy)]
struct SectionCoeffs<T> {
    b: [T; 3],
    a: [T; 3],
    /// `db_dparam[tap][param]` w.r.t. physical parameters (`fc`, `Q`, `gain_db`).
    db_dparam: [[T; 3]; 3],
    /// `da_dparam[tap][param]` w.r.t. physical parameters.
    da_dparam: [[T; 3]; 3],
}

impl<T: Scalar> SectionCoeffs<T> {
    fn zeros() -> Self {
        Self {
            b: [T::zero(); 3],
            a: [T::zero(); 3],
            db_dparam: [[T::zero(); 3]; 3],
            da_dparam: [[T::zero(); 3]; 3],
        }
    }
}

/// Sigmoid activation mapping raw parameters to the `(0, 1)` interval.
#[inline]
fn sigmoid<T: Scalar>(x: T) -> T {
    T::one() / (T::one() + (-x).exp())
}

/// Derivative of [`sigmoid`] expressed as a function of its output.
#[inline]
fn sigmoid_derivative_from_output<T: Scalar>(s: T) -> T {
    s * (T::one() - s)
}

/// Map a raw cutoff parameter to a physical cutoff frequency in Hz.
fn raw_to_fc<T: Scalar>(fc_raw: T, half_fs: T) -> T {
    sigmoid(fc_raw) * half_fs
}

/// Derivative of [`raw_to_fc`] w.r.t. the raw cutoff parameter.
fn raw_to_fc_derivative<T: Scalar>(fc_raw: T, half_fs: T) -> T {
    sigmoid_derivative_from_output(sigmoid(fc_raw)) * half_fs
}

/// Map a raw Q parameter to a physical quality factor.
fn raw_to_q<T: Scalar>(q_raw: T) -> T {
    q_raw.exp().max(fconst::<T>(Q_MIN)).min(fconst::<T>(Q_MAX))
}

/// Derivative of [`raw_to_q`] w.r.t. the raw Q parameter.
fn raw_to_q_derivative<T: Scalar>(q_raw: T) -> T {
    let q = q_raw.exp();
    if q <= fconst::<T>(Q_MIN) || q >= fconst::<T>(Q_MAX) {
        T::zero()
    } else {
        q
    }
}

/// Map a raw gain parameter to a physical gain in dB.
fn raw_to_gain_db<T: Scalar>(gain_raw: T) -> T {
    gain_raw
        .max(fconst::<T>(GAIN_DB_MIN))
        .min(fconst::<T>(GAIN_DB_MAX))
}

/// Derivative of [`raw_to_gain_db`] w.r.t. the raw gain parameter.
fn raw_to_gain_db_derivative<T: Scalar>(gain_raw: T) -> T {
    if gain_raw <= fconst::<T>(GAIN_DB_MIN) || gain_raw >= fconst::<T>(GAIN_DB_MAX) {
        T::zero()
    } else {
        T::one()
    }
}

/// Validate a raw PEQ parameter tensor and return `(n_sections, n_channels)`.
///
/// Expects shape `(n_sections, 3, n_channels)` for `[fc_raw, q_raw, gain_raw]`.
fn validate_prior_param<T: Scalar>(param: &ArrayD<T>) -> Result<(usize, usize), AutodiffError> {
    let shape = param.shape();
    if shape.len() != 3 || shape[1] != 3 {
        return Err(AutodiffError::Message(format!(
            "PEQ prior: expected shape (n_sections, 3, n_channels), got {shape:?}"
        )));
    }
    if shape[0] == 0 || shape[2] == 0 {
        return Err(AutodiffError::Message(
            "PEQ prior: n_sections and n_channels must be greater than 0".to_string(),
        ));
    }
    if !param.iter().all(|v| v.is_finite()) {
        return Err(AutodiffError::Message(
            "PEQ prior: param must contain only finite values".to_string(),
        ));
    }
    Ok((shape[0], shape[2]))
}

/// Smoothness prior over raw PEQ gains.
///
/// Mean squared difference of `gain_raw` between adjacent sections, averaged
/// over channels: `sum_ch sum_{k>0} (g[k] - g[k-1])^2 / (C * (K - 1))`.
/// Penalizes jagged cascades where neighboring sections fight each other. A
/// single section has no neighbor and returns `T::zero()`.
///
/// # Errors
///
/// Returns an error if `param` does not have shape
/// `(n_sections, 3, n_channels)`.
pub fn peq_smoothness_penalty<T: Scalar>(param: &ArrayD<T>) -> Result<T, AutodiffError> {
    let (n_sections, n_channels) = validate_prior_param(param)?;
    if n_sections < 2 {
        return Ok(T::zero());
    }
    let mut sum = T::zero();
    for ch in 0..n_channels {
        for k in 1..n_sections {
            let diff = param[[k, 2, ch]] - param[[k - 1, 2, ch]];
            sum += diff * diff;
        }
    }
    Ok(sum / fconst::<T>((n_channels * (n_sections - 1)) as f64))
}

/// Gradient of [`peq_smoothness_penalty`] w.r.t. the raw parameter tensor.
///
/// Only the `gain_raw` row is non-zero.
///
/// # Errors
///
/// Same conditions as [`peq_smoothness_penalty`].
pub fn peq_smoothness_penalty_backward<T: Scalar>(
    param: &ArrayD<T>,
) -> Result<ArrayD<T>, AutodiffError> {
    let (n_sections, n_channels) = validate_prior_param(param)?;
    let mut grad = ArrayD::zeros(param.raw_dim());
    if n_sections < 2 {
        return Ok(grad);
    }
    let denom = fconst::<T>((n_channels * (n_sections - 1)) as f64);
    for ch in 0..n_channels {
        for k in 0..n_sections {
            let mut g = T::zero();
            if k > 0 {
                g += param[[k, 2, ch]] - param[[k - 1, 2, ch]];
            }
            if k + 1 < n_sections {
                g -= param[[k + 1, 2, ch]] - param[[k, 2, ch]];
            }
            grad[[k, 2, ch]] = fconst::<T>(2.0) * g / denom;
        }
    }
    Ok(grad)
}

/// Sparsity prior over raw PEQ gains.
///
/// Mean absolute `gain_raw` over sections and channels. Encourages solutions
/// that use few active bands.
///
/// # Errors
///
/// Returns an error if `param` does not have shape
/// `(n_sections, 3, n_channels)`.
pub fn peq_sparsity_penalty<T: Scalar>(param: &ArrayD<T>) -> Result<T, AutodiffError> {
    let (n_sections, n_channels) = validate_prior_param(param)?;
    let mut sum = T::zero();
    for k in 0..n_sections {
        for ch in 0..n_channels {
            sum += param[[k, 2, ch]].abs();
        }
    }
    Ok(sum / fconst::<T>((n_sections * n_channels) as f64))
}

/// Subgradient of [`peq_sparsity_penalty`] w.r.t. the raw parameter tensor.
///
/// `sign(gain_raw) / (K * C)` on the gain row (0 at exactly zero), zero
/// elsewhere.
///
/// # Errors
///
/// Same conditions as [`peq_sparsity_penalty`].
pub fn peq_sparsity_penalty_backward<T: Scalar>(
    param: &ArrayD<T>,
) -> Result<ArrayD<T>, AutodiffError> {
    let (n_sections, n_channels) = validate_prior_param(param)?;
    let mut grad = ArrayD::zeros(param.raw_dim());
    let denom = fconst::<T>((n_sections * n_channels) as f64);
    for k in 0..n_sections {
        for ch in 0..n_channels {
            let g = param[[k, 2, ch]];
            grad[[k, 2, ch]] = if g > T::zero() {
                T::one() / denom
            } else if g < T::zero() {
                -T::one() / denom
            } else {
                T::zero()
            };
        }
    }
    Ok(grad)
}

/// Minimum fractional margin away from DC (`0`) and Nyquist (`fs/2`) for
/// `T`-representable stable SOS coefficients and non-degenerate endpoint sums.
fn peq_fc_bounds<T: Scalar>(half_fs: T) -> (T, T) {
    let margin_ratio = T::epsilon().cbrt().min(fconst::<T>(1.5e-3));
    let margin = half_fs * margin_ratio;
    (margin, half_fs - margin)
}

/// Compute normalized RBJ peaking or shelving coefficients.
fn compute_peq_coeffs<T: Scalar>(
    fc: T,
    q: T,
    gain_db: T,
    fs: T,
    band_type: PeqBandType,
) -> ([T; 3], [T; 3]) {
    let half_fs = fs / fconst::<T>(2.0);
    let (fc_min, fc_max) = peq_fc_bounds(half_fs);
    let fc = fc.clamp(fc_min, fc_max);
    let filter_type = match band_type {
        PeqBandType::Peak => math_audio_iir_fir::BiquadFilterType::Peak,
        PeqBandType::Lowshelf => math_audio_iir_fir::BiquadFilterType::Lowshelf,
        PeqBandType::Highshelf => math_audio_iir_fir::BiquadFilterType::Highshelf,
    };
    // RBJ coefficient math runs in f64 (the external biquad designer's native
    // precision) and is cast once; the gradient path stays in T.
    let coeffs = math_audio_iir_fir::Biquad::new(
        filter_type,
        to_f64(fc),
        to_f64(fs),
        to_f64(q),
        to_f64(gain_db),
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

/// Compute normalized RBJ peaking or shelving coefficients and their exact
/// analytical physical parameter derivatives via forward-mode [`Dual`]
/// arithmetic (matching `math_audio_iir_fir::Biquad::new`).
fn compute_peq_coeffs_with_grads<T: Scalar>(
    fc: T,
    q: T,
    gain_db: T,
    fs: T,
    band_type: PeqBandType,
) -> SectionCoeffs<T> {
    let fs_f = to_f64(fs);
    let (fc_min, fc_max) = peq_fc_bounds(fs / fconst::<T>(2.0));
    let fc_d = Dual::<f64, 3>::variable(to_f64(fc), 0).clamp(to_f64(fc_min), to_f64(fc_max));
    let q_d = Dual::<f64, 3>::variable(to_f64(q), 1).max_const(1.0e-2);
    let gain_d = Dual::<f64, 3>::variable(to_f64(gain_db), 2);

    let a = Dual::exp_base(10.0, gain_d.scale(1.0 / 40.0));
    let omega = fc_d.scale(2.0 * std::f64::consts::PI / fs_f);
    let (sn, cs) = omega.sin_cos();
    let alpha = sn / q_d.scale(2.0);
    let one = Dual::one();
    let two = Dual::from_f64(2.0);
    let neg_two = Dual::from_f64(-2.0);

    let (b_un, a_un) = match band_type {
        PeqBandType::Peak => {
            let b0 = one + alpha * a;
            let b1 = neg_two * cs;
            let b2 = one - alpha * a;
            let a0 = one + alpha / a;
            let a1 = neg_two * cs;
            let a2 = one - alpha / a;
            ([b0, b1, b2], [a0, a1, a2])
        }
        PeqBandType::Lowshelf => {
            let ap1 = a + one;
            let am1 = a - one;
            // RBJ shelf with Q specified (matches math-iir-fir Biquad).
            let bsn = two * a.sqrt() * alpha;
            let b0 = a * (ap1 - am1 * cs + bsn);
            let b1 = two * a * (am1 - ap1 * cs);
            let b2 = a * (ap1 - am1 * cs - bsn);
            let a0 = ap1 + am1 * cs + bsn;
            let a1 = neg_two * (am1 + ap1 * cs);
            let a2 = ap1 + am1 * cs - bsn;
            ([b0, b1, b2], [a0, a1, a2])
        }
        PeqBandType::Highshelf => {
            let ap1 = a + one;
            let am1 = a - one;
            let bsn = two * a.sqrt() * alpha;
            let b0 = a * (ap1 + am1 * cs + bsn);
            let b1 = neg_two * a * (am1 + ap1 * cs);
            let b2 = a * (ap1 + am1 * cs - bsn);
            let a0 = ap1 - am1 * cs + bsn;
            let a1 = two * (am1 - ap1 * cs);
            let a2 = ap1 - am1 * cs - bsn;
            ([b0, b1, b2], [a0, a1, a2])
        }
    };

    let norm = a_un[0];
    if norm.val.abs() < 1e-15 {
        let mut coeffs = SectionCoeffs::<T>::zeros();
        coeffs.b[0] = T::one();
        coeffs.a[0] = T::one();
        return coeffs;
    }

    let b_d = [b_un[0] / norm, b_un[1] / norm, b_un[2] / norm];
    let a_d = [one, a_un[1] / norm, a_un[2] / norm];

    let mut coeffs = SectionCoeffs::<T>::zeros();
    for tap in 0..3 {
        coeffs.b[tap] = fconst::<T>(b_d[tap].val);
        coeffs.a[tap] = fconst::<T>(a_d[tap].val);
        for p in 0..3 {
            coeffs.db_dparam[tap][p] = fconst::<T>(b_d[tap].eps[p]);
            coeffs.da_dparam[tap][p] = fconst::<T>(a_d[tap].eps[p]);
        }
    }
    coeffs
}

#[derive(Debug, Clone)]
struct PeqScratch<T> {
    b: Array4<Complex<T>>,
    a: Array4<Complex<T>>,
    h: Array3<Complex<T>>,
    b_resp: Array4<Complex<T>>,
    a_resp: Array4<Complex<T>>,
    dl_dh: Array3<Complex<T>>,
    vjp: SosVjpScratch<T>,
}

/// Differentiable parametric equalizer: a cascade of peaking or shelving
/// sections, each with learnable frequency, Q, and gain.
#[derive(Debug, Clone)]
pub struct ParametricEq<T = f64> {
    /// FFT length.
    pub nfft: usize,
    /// Sample rate in Hz.
    pub fs: T,
    /// Number of cascaded sections.
    pub n_sections: usize,
    /// Number of input/output channels.
    pub n_channels: usize,
    /// Band type for every section.
    pub band_type: PeqBandType,
    /// Anti-aliasing decay in dB.
    pub alias_decay_db: T,
    /// Raw parameters, shape `(n_sections, 3, n_channels)` for
    /// `[fc_raw, q_raw, gain_db_raw]`.
    pub param: ArrayD<T>,
    /// Accumulated parameter gradients, same shape as `param`.
    pub param_grad: ArrayD<T>,
    scratch: RefCell<PeqScratch<T>>,
}

impl<T: BasisCache> ParametricEq<T> {
    /// Create a new parametric equalizer.
    ///
    /// # Errors
    ///
    /// Returns an error if `nfft`, `n_sections`, or `n_channels` is zero, or if
    /// `fs` is not positive and finite.
    pub fn new(
        nfft: usize,
        fs: T,
        n_sections: usize,
        n_channels: usize,
        band_type: PeqBandType,
        alias_decay_db: T,
    ) -> Result<Self, AutodiffError> {
        if nfft == 0 {
            return Err(AutodiffError::Message(format!(
                "ParametricEq: nfft must be greater than 0, got {nfft}"
            )));
        }
        if n_sections == 0 {
            return Err(AutodiffError::Message(format!(
                "ParametricEq: n_sections must be greater than 0, got {n_sections}"
            )));
        }
        if n_channels == 0 {
            return Err(AutodiffError::Message(format!(
                "ParametricEq: n_channels must be greater than 0, got {n_channels}"
            )));
        }
        if fs <= T::zero() || !fs.is_finite() {
            return Err(AutodiffError::Message(format!(
                "ParametricEq: sample rate must be positive and finite, got {fs}"
            )));
        }
        if !alias_decay_db.is_finite() {
            return Err(AutodiffError::Message(format!(
                "ParametricEq: alias_decay_db must be finite, got {alias_decay_db}"
            )));
        }

        let param = ArrayD::zeros(IxDyn(&[n_sections, 3, n_channels]));
        let param_grad = ArrayD::zeros(IxDyn(&[n_sections, 3, n_channels]));

        Ok(Self {
            nfft,
            fs,
            n_sections,
            n_channels,
            band_type,
            alias_decay_db,
            param,
            param_grad,
            scratch: RefCell::new(PeqScratch {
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

    fn gamma(&self) -> [T; 3] {
        let gamma = fconst::<T>(10.0)
            .powf(-self.alias_decay_db.abs() / (fconst::<T>(20.0) * fconst::<T>(self.nfft as f64)));
        [T::one(), gamma, gamma * gamma]
    }

    fn validate_state(&self, context: &str) -> Result<(), AutodiffError> {
        if self.nfft == 0 || self.n_sections == 0 || self.n_channels == 0 {
            return Err(AutodiffError::Message(format!(
                "{context}: nfft, n_sections, and n_channels must be greater than 0"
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
        if self.param.shape() != [self.n_sections, 3, self.n_channels] {
            return Err(AutodiffError::Message(format!(
                "{context}: expected param shape [{}, 3, {}], got {:?}",
                self.n_sections,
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
        if b.dim() != (self.n_sections, 3, self.n_channels, 1) {
            *b = Array4::zeros((self.n_sections, 3, self.n_channels, 1));
        }
        if a.dim() != (self.n_sections, 3, self.n_channels, 1) {
            *a = Array4::zeros((self.n_sections, 3, self.n_channels, 1));
        }
        let half_fs = self.fs / fconst::<T>(2.0);
        for section in 0..self.n_sections {
            for ch in 0..self.n_channels {
                let fc_raw = self.param[[section, 0, ch]];
                let q_raw = self.param[[section, 1, ch]];
                let gain_raw = self.param[[section, 2, ch]];
                let fc = raw_to_fc(fc_raw, half_fs);
                let q = raw_to_q(q_raw);
                let gain_db = raw_to_gain_db(gain_raw);

                let (b_sec, a_sec) = compute_peq_coeffs(fc, q, gain_db, self.fs, self.band_type);
                for tap in 0..3 {
                    b[[section, tap, ch, 0]] = Complex::new(b_sec[tap], T::zero());
                    a[[section, tap, ch, 0]] = Complex::new(a_sec[tap], T::zero());
                }
            }
        }
    }
}

impl<T: BasisCache> DiffModule<T> for ParametricEq<T> {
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
        self.validate_state("ParametricEq::forward")?;
        let input_shape = input.data.shape();
        if input_shape.len() < 3 {
            return Err(AutodiffError::Message(format!(
                "ParametricEq::forward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        }
        let n_bins = input_shape[1];
        let n_in = input_shape[2];
        if n_bins != self.n_bins() {
            return Err(AutodiffError::Message(format!(
                "ParametricEq::forward: expected {} frequency bins, got {}",
                self.n_bins(),
                n_bins
            )));
        }
        if n_in != self.n_channels {
            return Err(AutodiffError::Message(format!(
                "ParametricEq::forward: expected {} input channels, got {}",
                self.n_channels, n_in
            )));
        }

        let gamma = self.gamma();
        let basis = SosFrequencyBasis::new(self.nfft, &gamma);
        let mut scratch = self.scratch.borrow_mut();
        let PeqScratch { b, a, h, .. } = &mut *scratch;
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
        self.validate_state("ParametricEq::backward")?;
        let input_shape = input.data.shape();
        let grad_shape = grad_output.data.shape();
        let output_shape = output.data.shape();
        validate_spectral_gradient_shape(
            "ParametricEq::backward",
            input_shape,
            grad_shape,
            self.n_channels,
        )?;
        if grad_shape != output_shape {
            return Err(AutodiffError::Message(format!(
                "ParametricEq::backward: grad_output shape {:?} does not match output shape {:?}",
                grad_shape, output_shape
            )));
        }
        if input_shape.len() < 3 {
            return Err(AutodiffError::Message(format!(
                "ParametricEq::backward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        }
        let n_bins = input_shape[1];
        let n_ch = input_shape[2];
        if n_bins != self.n_bins() {
            return Err(AutodiffError::Message(format!(
                "ParametricEq::backward: expected {} frequency bins, got {}",
                self.n_bins(),
                n_bins
            )));
        }
        if n_ch != self.n_channels {
            return Err(AutodiffError::Message(format!(
                "ParametricEq::backward: expected {} input channels, got {}",
                self.n_channels, n_ch
            )));
        }

        let gamma = self.gamma();
        let basis = SosFrequencyBasis::new(self.nfft, &gamma);
        let mut scratch = self.scratch.borrow_mut();
        let PeqScratch {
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
        if b_resp.dim() != (self.n_sections, n_bins, n_ch, 1) {
            *b_resp = Array4::zeros((self.n_sections, n_bins, n_ch, 1));
        }
        if a_resp.dim() != (self.n_sections, n_bins, n_ch, 1) {
            *a_resp = Array4::zeros((self.n_sections, n_bins, n_ch, 1));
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

        let mut param_grad = self
            .param_grad
            .view_mut()
            .into_shape_with_order((self.n_sections, 3, n_ch))
            .map_err(|e| {
                AutodiffError::Message(format!(
                    "ParametricEq::backward: failed to reshape param_grad: {e}"
                ))
            })?;

        let half_fs = self.fs / fconst::<T>(2.0);
        for section in 0..self.n_sections {
            for ch in 0..n_ch {
                let fc_raw = self.param[[section, 0, ch]];
                let q_raw = self.param[[section, 1, ch]];
                let gain_raw = self.param[[section, 2, ch]];
                let fc = raw_to_fc(fc_raw, half_fs);
                let q = raw_to_q(q_raw);
                let gain_db = raw_to_gain_db(gain_raw);
                let coeffs = compute_peq_coeffs_with_grads(fc, q, gain_db, self.fs, self.band_type);

                let dfc_dfc_raw = raw_to_fc_derivative(fc_raw, half_fs);
                let dq_dq_raw = raw_to_q_derivative(q_raw);
                let dgain_db_dgain_raw = raw_to_gain_db_derivative(gain_raw);

                for p in 0..3 {
                    let mut accum = T::zero();
                    for tap in 0..3 {
                        let dl_db = vjp.db[[section, tap, ch, 0]];
                        let dl_da = vjp.da[[section, tap, ch, 0]];
                        let db_dp = coeffs.db_dparam[tap][p];
                        let da_dp = coeffs.da_dparam[tap][p];
                        let (db_dp_raw, da_dp_raw) = match p {
                            0 => (db_dp * dfc_dfc_raw, da_dp * dfc_dfc_raw),
                            1 => (db_dp * dq_dq_raw, da_dp * dq_dq_raw),
                            _ => (db_dp * dgain_db_dgain_raw, da_dp * dgain_db_dgain_raw),
                        };
                        accum += dl_db * db_dp_raw + dl_da * da_dp_raw;
                    }
                    param_grad[[section, p, ch]] += accum;
                }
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
        self.validate_state("ParametricEq::transfer_response_into")?;
        let gamma = self.gamma();
        let basis = SosFrequencyBasis::new(self.nfft, &gamma);
        let mut scratch = self.scratch.borrow_mut();
        let PeqScratch { b, a, h, .. } = &mut *scratch;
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

impl<T: BasisCache> TransferModule<T> for ParametricEq<T> {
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
        self.validate_state("ParametricEq::transfer_response")?;
        let g = contour.gamma;
        let gamma = [T::one(), g, g * g];
        let basis = SosFrequencyBasis::new(contour.nfft, &gamma);
        let mut scratch = self.scratch.borrow_mut();
        let PeqScratch { b, a, h, .. } = &mut *scratch;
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
