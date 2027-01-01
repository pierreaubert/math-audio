//! Frequency-domain differentiable delay modules.

#![allow(
    clippy::cast_precision_loss,
    reason = "nfft is an audio buffer length that fits exactly in f64 for practical values"
)]
#![allow(
    clippy::uninlined_format_args,
    reason = "format strings are clearer with explicit arguments in error messages"
)]

use ndarray::{Array3, ArrayD, ArrayView2, ArrayViewMut2, Axis, IxDyn};
use num_complex::Complex;
use std::cell::RefCell;

use crate::error::AutodiffError;
use crate::module::{
    DiffModule, Scalar, ensure_buffer, fconst, fnv1a_init, fnv1a_step, reset_buffer,
    reset_buffer_with_axis, validate_spectral_gradient_shape,
};
use crate::tensor::DiffTensor;
use crate::transfer::{TransferModule, ZContour};

/// Softplus mapping raw parameters to positive delay samples.
#[inline]
fn softplus<T: Scalar>(x: T) -> T {
    if x > T::zero() {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// Derivative of softplus.
#[inline]
fn softplus_derivative<T: Scalar>(x: T) -> T {
    if x >= T::zero() {
        T::one() / (T::one() + (-x).exp())
    } else {
        let exp_x = x.exp();
        exp_x / (T::one() + exp_x)
    }
}

/// Map a raw delay parameter to a positive delay in samples.
///
/// `raw = 0` maps to `tau_min`, so the default initialization yields the
/// minimum (often zero) delay.
#[inline]
fn raw_to_tau<T: Scalar>(raw: T, tau_min: T) -> T {
    tau_min + (softplus(raw) - softplus(T::zero())).max(T::zero())
}

/// Derivative of [`raw_to_tau`]. Negative raw values intentionally remain on
/// the exact `tau_min` plateau; optimizers must cross the initialization point
/// through an explicit parameter update before delay can increase.
#[inline]
fn raw_to_tau_derivative<T: Scalar>(raw: T) -> T {
    if raw < T::zero() {
        T::zero()
    } else {
        softplus_derivative(raw)
    }
}

/// Bins between exact re-anchors in [`delay_response`]'s recurrence.
const RECURRENCE_ANCHOR_BINS: usize = 256;

fn alias_ln_gamma<T: Scalar>(alias_decay_db: T, nfft: usize) -> T {
    if alias_decay_db == T::zero() {
        T::zero()
    } else {
        -alias_decay_db.abs() * fconst::<T>(std::f64::consts::LN_10 / 20.0)
            / fconst::<T>(nfft as f64)
    }
}

/// Build the complex delay frequency response for one delay value on the
/// damped circle `|z| = gamma^{-1}` (`H_k(tau) = gamma^tau * exp(-j*2*pi*k*tau/nfft)`).
///
/// Uses a complex-exponential recurrence (`h[k+1] = h[k] * step`) instead of
/// one `cos`/`sin` pair per bin, re-anchoring to an exact evaluation every
/// [`RECURRENCE_ANCHOR_BINS`] bins so floating-point drift stays bounded.
fn delay_response<T: Scalar>(
    tau: T,
    nfft: usize,
    alias_decay_db: T,
) -> Result<Vec<Complex<T>>, AutodiffError> {
    if nfft == 0 {
        return Err(AutodiffError::Message(
            "Delay: nfft must be greater than 0".to_string(),
        ));
    }
    let n_bins = nfft / 2 + 1;
    let scale = fconst::<T>(-2.0 * std::f64::consts::PI) / fconst::<T>(nfft as f64);
    let amp = (alias_ln_gamma(alias_decay_db, nfft) * tau).exp();
    let step_phase = scale * tau;
    let step = Complex::new(step_phase.cos(), step_phase.sin());
    let mut response = Vec::with_capacity(n_bins);
    let mut current = Complex::new(amp, T::zero());
    for bin in 0..n_bins {
        if bin % RECURRENCE_ANCHOR_BINS == 0 {
            // Re-anchor: exact evaluation kills accumulated recurrence error.
            let phase = scale * fconst::<T>(bin as f64) * tau;
            current = Complex::new(amp * phase.cos(), amp * phase.sin());
        }
        response.push(current);
        current *= step;
    }
    Ok(response)
}

#[derive(Debug, Clone)]
struct DelayResponseCache<T> {
    hash: u64,
    shape: Vec<usize>,
    tau_min_bits: u64,
    alias_decay_bits: u64,
    responses: Vec<Vec<Complex<T>>>,
}

fn with_cached_delay_responses<T: Scalar, R>(
    cache: &RefCell<Option<DelayResponseCache<T>>>,
    param: &ArrayD<T>,
    nfft: usize,
    tau_min: T,
    alias_decay_db: T,
    operation: impl FnOnce(&[Vec<Complex<T>>]) -> R,
) -> Result<R, AutodiffError> {
    if !alias_decay_db.is_finite() {
        return Err(AutodiffError::Message(
            "Delay: alias_decay_db must be finite".to_string(),
        ));
    }
    if !tau_min.is_finite() {
        return Err(AutodiffError::Message(
            "Delay: tau_min must be finite".to_string(),
        ));
    }
    let mut hash = fnv1a_init();
    for &dim in param.shape() {
        hash = fnv1a_step(hash, dim as u64);
    }
    if let Some(slice) = param.as_slice() {
        for &value in slice {
            if !value.is_finite() {
                return Err(AutodiffError::Message(
                    "Delay: parameter tensor must contain only finite values".to_string(),
                ));
            }
            hash = fnv1a_step(hash, value.hash_bits());
        }
    } else {
        for &value in param {
            if !value.is_finite() {
                return Err(AutodiffError::Message(
                    "Delay: parameter tensor must contain only finite values".to_string(),
                ));
            }
            hash = fnv1a_step(hash, value.hash_bits());
        }
    }
    let param_shape = param.shape();
    let tau_min_bits = tau_min.hash_bits();
    let alias_decay_bits = alias_decay_db.hash_bits();
    let mut cached = cache.borrow_mut();
    let stale = cached.as_ref().is_none_or(|entry| {
        entry.hash != hash
            || entry.shape.as_slice() != param_shape
            || entry.tau_min_bits != tau_min_bits
            || entry.alias_decay_bits != alias_decay_bits
            || entry.responses.len() != param.len()
    });
    if stale {
        let responses = param
            .iter()
            .map(|&raw| delay_response(raw_to_tau(raw, tau_min), nfft, alias_decay_db))
            .collect::<Result<Vec<_>, _>>()?;
        *cached = Some(DelayResponseCache {
            hash,
            shape: param_shape.to_vec(),
            tau_min_bits,
            alias_decay_bits,
            responses,
        });
    }
    let entry = cached.as_ref().ok_or_else(|| {
        AutodiffError::Message("Delay: response cache unexpectedly empty".to_string())
    })?;
    Ok(operation(&entry.responses))
}

fn view2<'a, T>(param: &'a ArrayD<T>, name: &str) -> Result<ArrayView2<'a, T>, AutodiffError> {
    let shape = param.shape();
    if shape.len() != 2 {
        return Err(AutodiffError::Message(format!(
            "{name}: expected 2-D parameter tensor, got shape {:?}",
            shape
        )));
    }
    let (n_out, n_in) = (shape[0], shape[1]);
    param
        .view()
        .into_shape_with_order((n_out, n_in))
        .map_err(|e| AutodiffError::Message(format!("{name}: failed to reshape param: {e}")))
}

fn view2_mut<'a, T>(
    param: &'a mut ArrayD<T>,
    name: &str,
) -> Result<ArrayViewMut2<'a, T>, AutodiffError> {
    let shape = param.shape();
    if shape.len() != 2 {
        return Err(AutodiffError::Message(format!(
            "{name}: expected 2-D parameter gradient tensor, got shape {:?}",
            shape
        )));
    }
    let (n_out, n_in) = (shape[0], shape[1]);
    param
        .view_mut()
        .into_shape_with_order((n_out, n_in))
        .map_err(|e| AutodiffError::Message(format!("{name}: failed to reshape param_grad: {e}")))
}

fn view1<'a, T>(
    param: &'a ArrayD<T>,
    name: &str,
) -> Result<ndarray::ArrayView1<'a, T>, AutodiffError> {
    if param.ndim() != 1 {
        return Err(AutodiffError::Message(format!(
            "{name}: expected 1-D parameter tensor, got shape {:?}",
            param.shape()
        )));
    }
    param
        .view()
        .into_shape_with_order(param.len())
        .map_err(|e| AutodiffError::Message(format!("{name}: failed to reshape param: {e}")))
}

fn view1_mut<'a, T>(
    param: &'a mut ArrayD<T>,
    name: &str,
) -> Result<ndarray::ArrayViewMut1<'a, T>, AutodiffError> {
    if param.ndim() != 1 {
        return Err(AutodiffError::Message(format!(
            "{name}: expected 1-D parameter gradient tensor, got shape {:?}",
            param.shape()
        )));
    }
    let len = param.len();
    param
        .view_mut()
        .into_shape_with_order(len)
        .map_err(|e| AutodiffError::Message(format!("{name}: failed to reshape param_grad: {e}")))
}

/// MIMO frequency-domain delay.
#[derive(Debug, Clone)]
pub struct Delay<T = f64> {
    pub nfft: usize,
    pub n_out: usize,
    pub n_in: usize,
    pub tau_min: T,
    /// Anti-aliasing radial decay in dB (`0.0` = unit circle).
    pub alias_decay_db: T,
    pub param: ArrayD<T>,
    pub param_grad: ArrayD<T>,
    response_cache: RefCell<Option<DelayResponseCache<T>>>,
}

impl<T: Scalar> Delay<T> {
    /// Create a new MIMO frequency-domain delay module.
    ///
    /// # Errors
    ///
    /// Returns an error if `nfft` is zero.
    pub fn new(nfft: usize, n_out: usize, n_in: usize, tau_min: T) -> Result<Self, AutodiffError> {
        if nfft == 0 {
            return Err(AutodiffError::Message(
                "Delay: nfft must be greater than 0".to_string(),
            ));
        }
        if n_out == 0 || n_in == 0 {
            return Err(AutodiffError::Message(
                "Delay: channel counts must be greater than 0".to_string(),
            ));
        }
        if !tau_min.is_finite() {
            return Err(AutodiffError::Message(
                "Delay: tau_min must be finite".to_string(),
            ));
        }
        Ok(Self {
            nfft,
            n_out,
            n_in,
            tau_min,
            alias_decay_db: T::zero(),
            param: ArrayD::zeros(IxDyn(&[n_out, n_in])),
            param_grad: ArrayD::zeros(IxDyn(&[n_out, n_in])),
            response_cache: RefCell::new(None),
        })
    }

    /// Set the anti-aliasing radial decay in dB so `Delay` evaluates on the
    /// exact same `|z| = gamma^{-1}` circle as `FftAntiAlias` and `SosFilter`.
    #[must_use]
    pub const fn with_alias_decay_db(mut self, alias_decay_db: T) -> Self {
        self.alias_decay_db = alias_decay_db;
        self
    }

    /// Fallible setter for `alias_decay_db` rejecting non-finite values.
    ///
    /// # Errors
    ///
    /// Returns an error if `alias_decay_db` is non-finite.
    pub fn try_with_alias_decay_db(mut self, alias_decay_db: T) -> Result<Self, AutodiffError> {
        if !alias_decay_db.is_finite() {
            return Err(AutodiffError::Message(
                "Delay: alias_decay_db must be finite".to_string(),
            ));
        }
        self.alias_decay_db = alias_decay_db;
        Ok(self)
    }

    fn n_bins(&self) -> usize {
        self.nfft / 2 + 1
    }
}

impl<T: Scalar> DiffModule<T> for Delay<T> {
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
        let input_shape = input.data.shape();
        if input_shape.len() < 3 {
            return Err(AutodiffError::Message(format!(
                "Delay::forward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        }
        let n_bins = input_shape[1];
        let param = view2(&self.param, "Delay")?;
        let (n_out, n_in) = param.dim();
        if n_bins != self.n_bins() {
            return Err(AutodiffError::Message(format!(
                "Delay::forward: expected {} frequency bins, got {}",
                self.n_bins(),
                n_bins
            )));
        }
        if input_shape[2] != n_in {
            return Err(AutodiffError::Message(format!(
                "Delay::forward: expected {} input channels, got {}",
                n_in, input_shape[2]
            )));
        }
        reset_buffer_with_axis(out, input_shape, 2, n_out);
        let output = &mut out.data;

        with_cached_delay_responses(
            &self.response_cache,
            &self.param,
            self.nfft,
            self.tau_min,
            self.alias_decay_db,
            |responses| {
                if input_shape.len() == 3
                    && n_bins > 0
                    && n_in > 0
                    && n_out > 0
                    && let Some(input_data) = input.data.as_slice()
                    && let Some(output_data) = output.as_slice_mut()
                {
                    // Contiguous fast path: batch-and-bin iterator traversal (zero bounds checks).
                    for (in_batch, out_batch) in input_data
                        .chunks_exact(n_bins * n_in)
                        .zip(output_data.chunks_exact_mut(n_bins * n_out))
                    {
                        for (bin, (in_frame, out_frame)) in in_batch
                            .chunks_exact(n_in)
                            .zip(out_batch.chunks_exact_mut(n_out))
                            .enumerate()
                        {
                            for (out_ch, out_val) in out_frame.iter_mut().enumerate() {
                                let row_start = out_ch * n_in;
                                let mut sum = Complex::new(T::zero(), T::zero());
                                if let Some(row_resps) = responses.get(row_start..row_start + n_in)
                                {
                                    for (h, &x) in row_resps.iter().zip(in_frame.iter()) {
                                        if let Some(&h_val) = h.get(bin) {
                                            sum += x * h_val;
                                        }
                                    }
                                }
                                *out_val = sum;
                            }
                        }
                    }
                    return;
                }
                for out_ch in 0..n_out {
                    for in_ch in 0..n_in {
                        let h = &responses[out_ch * n_in + in_ch];
                        for (bin, &h_val) in h.iter().enumerate() {
                            let input_slice = input.data.index_axis(Axis(1), bin);
                            let input_bin = input_slice.index_axis(Axis(1), in_ch);
                            let mut output_slice = output.index_axis_mut(Axis(1), bin);
                            let mut output_bin = output_slice.index_axis_mut(Axis(1), out_ch);
                            for (destination, &source) in
                                output_bin.iter_mut().zip(input_bin.iter())
                            {
                                *destination += source * h_val;
                            }
                        }
                    }
                }
            },
        )?;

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

    #[allow(clippy::too_many_lines)]
    fn backward_into(
        &mut self,
        input: &DiffTensor<T>,
        _output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
        grad_input_out: &mut DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        let input_shape = input.data.shape();
        let grad_shape = grad_output.data.shape();
        let param = view2(&self.param, "Delay")?;
        let (n_out, n_in) = param.dim();
        validate_spectral_gradient_shape("Delay::backward", input_shape, grad_shape, n_out)?;
        let n_bins = input_shape[1];
        if n_bins != self.n_bins() || input_shape[2] != n_in {
            return Err(AutodiffError::Message(format!(
                "Delay::backward: input shape {input_shape:?} is incompatible with expected bins {} and input channels {n_in}",
                self.n_bins()
            )));
        }

        let mut param_grad = view2_mut(&mut self.param_grad, "Delay")?;
        if param_grad.dim() != (n_out, n_in) {
            return Err(AutodiffError::Message(format!(
                "Delay::backward: parameter gradient shape {:?} does not match parameter shape {:?}",
                param_grad.dim(),
                (n_out, n_in)
            )));
        }

        let scale = fconst::<T>(-2.0 * std::f64::consts::PI) / fconst::<T>(self.nfft as f64);
        let ln_gamma = alias_ln_gamma(self.alias_decay_db, self.nfft);
        reset_buffer(grad_input_out, input_shape);
        let grad_input = &mut grad_input_out.data;

        with_cached_delay_responses(
            &self.response_cache,
            &self.param,
            self.nfft,
            self.tau_min,
            self.alias_decay_db,
            |responses| {
                if input_shape.len() == 3
                    && grad_shape.len() == 3
                    && n_bins > 0
                    && n_in > 0
                    && n_out > 0
                    && let Some(input_data) = input.data.as_slice()
                    && let Some(grad_data) = grad_output.data.as_slice()
                    && let Some(grad_input_data) = grad_input.as_slice_mut()
                {
                    for ((in_batch, grad_batch), gi_batch) in input_data
                        .chunks_exact(n_bins * n_in)
                        .zip(grad_data.chunks_exact(n_bins * n_out))
                        .zip(grad_input_data.chunks_exact_mut(n_bins * n_in))
                    {
                        for (bin, ((in_frame, grad_frame), gi_frame)) in in_batch
                            .chunks_exact(n_in)
                            .zip(grad_batch.chunks_exact(n_out))
                            .zip(gi_batch.chunks_exact_mut(n_in))
                            .enumerate()
                        {
                            let d_factor = Complex::new(ln_gamma, scale * fconst::<T>(bin as f64));
                            for (out_ch, &g) in grad_frame.iter().enumerate() {
                                let row_start = out_ch * n_in;
                                if let Some(row_resps) = responses.get(row_start..row_start + n_in)
                                {
                                    for (in_ch, ((h, &x), gi_dst)) in row_resps
                                        .iter()
                                        .zip(in_frame.iter())
                                        .zip(gi_frame.iter_mut())
                                        .enumerate()
                                    {
                                        if let Some(&h_val) = h.get(bin) {
                                            let dh_dtau = h_val * d_factor;
                                            let dtau_draw =
                                                raw_to_tau_derivative(param[[out_ch, in_ch]]);
                                            param_grad[[out_ch, in_ch]] +=
                                                (g * x.conj() * dh_dtau.conj()).re * dtau_draw;
                                            *gi_dst += g * h_val.conj();
                                        }
                                    }
                                }
                            }
                        }
                    }
                    return;
                }
                for out_ch in 0..n_out {
                    for in_ch in 0..n_in {
                        let raw = param[[out_ch, in_ch]];
                        let dtau_draw = raw_to_tau_derivative(raw);
                        let h = &responses[out_ch * n_in + in_ch];

                        for (bin, &h_val) in h.iter().enumerate() {
                            let dh_dtau =
                                h_val * Complex::new(ln_gamma, scale * fconst::<T>(bin as f64));

                            let input_slice = input.data.index_axis(Axis(1), bin);
                            let input_bin = input_slice.index_axis(Axis(1), in_ch);
                            let grad_slice = grad_output.data.index_axis(Axis(1), bin);
                            let grad_bin = grad_slice.index_axis(Axis(1), out_ch);

                            // Parameter gradient.
                            let accum: Complex<T> = grad_bin
                                .iter()
                                .zip(input_bin.iter())
                                .map(|(g, x)| g * x.conj() * dh_dtau.conj())
                                .sum();
                            param_grad[[out_ch, in_ch]] += accum.re * dtau_draw;

                            // Input gradient.
                            let mut input_grad_slice = grad_input.index_axis_mut(Axis(1), bin);
                            let mut input_grad_bin =
                                input_grad_slice.index_axis_mut(Axis(1), in_ch);
                            for (destination, &gradient) in
                                input_grad_bin.iter_mut().zip(grad_bin.iter())
                            {
                                *destination += gradient * h_val.conj();
                            }
                        }
                    }
                }
            },
        )?;

        Ok(())
    }

    fn backward_params_only(
        &mut self,
        input: &DiffTensor<T>,
        _output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        let input_shape = input.data.shape();
        let grad_shape = grad_output.data.shape();
        let param = view2(&self.param, "Delay")?;
        let (n_out, n_in) = param.dim();
        validate_spectral_gradient_shape("Delay::backward", input_shape, grad_shape, n_out)?;
        let n_bins = input_shape[1];
        if n_bins != self.n_bins() || input_shape[2] != n_in {
            return Err(AutodiffError::Message(format!(
                "Delay::backward: input shape {input_shape:?} is incompatible with expected bins {} and input channels {n_in}",
                self.n_bins()
            )));
        }

        let mut param_grad = view2_mut(&mut self.param_grad, "Delay")?;
        if param_grad.dim() != (n_out, n_in) {
            return Err(AutodiffError::Message(format!(
                "Delay::backward: parameter gradient shape {:?} does not match parameter shape {:?}",
                param_grad.dim(),
                (n_out, n_in)
            )));
        }

        let scale = fconst::<T>(-2.0 * std::f64::consts::PI) / fconst::<T>(self.nfft as f64);
        let ln_gamma = alias_ln_gamma(self.alias_decay_db, self.nfft);

        with_cached_delay_responses(
            &self.response_cache,
            &self.param,
            self.nfft,
            self.tau_min,
            self.alias_decay_db,
            |responses| {
                if input_shape.len() == 3
                    && grad_shape.len() == 3
                    && let Some(input_data) = input.data.as_slice()
                    && let Some(grad_data) = grad_output.data.as_slice()
                {
                    let batch = input_shape[0];
                    for out_ch in 0..n_out {
                        for in_ch in 0..n_in {
                            let dtau_draw = raw_to_tau_derivative(param[[out_ch, in_ch]]);
                            let h = &responses[out_ch * n_in + in_ch];
                            let mut accum = T::zero();
                            for batch_index in 0..batch {
                                for (bin, &h_val) in h.iter().enumerate() {
                                    let frame = batch_index * n_bins + bin;
                                    let x = input_data[frame * n_in + in_ch];
                                    let g = grad_data[frame * n_out + out_ch];
                                    let dh_dtau = h_val
                                        * Complex::new(ln_gamma, scale * fconst::<T>(bin as f64));
                                    accum += (g * x.conj() * dh_dtau.conj()).re;
                                }
                            }
                            param_grad[[out_ch, in_ch]] += accum * dtau_draw;
                        }
                    }
                    return;
                }
                for out_ch in 0..n_out {
                    for in_ch in 0..n_in {
                        let dtau_draw = raw_to_tau_derivative(param[[out_ch, in_ch]]);
                        let h = &responses[out_ch * n_in + in_ch];
                        for (bin, &h_val) in h.iter().enumerate() {
                            let dh_dtau =
                                h_val * Complex::new(ln_gamma, scale * fconst::<T>(bin as f64));
                            let input_slice = input.data.index_axis(Axis(1), bin);
                            let input_bin = input_slice.index_axis(Axis(1), in_ch);
                            let grad_slice = grad_output.data.index_axis(Axis(1), bin);
                            let grad_bin = grad_slice.index_axis(Axis(1), out_ch);
                            let accum: Complex<T> = grad_bin
                                .iter()
                                .zip(input_bin.iter())
                                .map(|(g, x)| g * x.conj() * dh_dtau.conj())
                                .sum();
                            param_grad[[out_ch, in_ch]] += accum.re * dtau_draw;
                        }
                    }
                }
            },
        )?;

        Ok(())
    }

    fn input_channels(&self) -> usize {
        self.param.shape().get(1).copied().unwrap_or(0)
    }
    fn output_channels(&self) -> usize {
        self.param.shape().first().copied().unwrap_or(0)
    }
    fn n_bins(&self) -> usize {
        self.n_bins()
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
        let param = view2(&self.param, "Delay")?;
        let (n_out, n_in) = param.dim();
        let n_bins = self.n_bins();
        if out.dim() != (n_bins, n_out, n_in) {
            *out = Array3::zeros((n_bins, n_out, n_in));
        }
        with_cached_delay_responses(
            &self.response_cache,
            &self.param,
            self.nfft,
            self.tau_min,
            self.alias_decay_db,
            |responses| {
                for o in 0..n_out {
                    for i in 0..n_in {
                        let h = &responses[o * n_in + i];
                        for (bin, &val) in h.iter().enumerate() {
                            out[[bin, o, i]] = val;
                        }
                    }
                }
            },
        )?;
        Ok(true)
    }
}

impl<T: Scalar> TransferModule<T> for Delay<T> {
    fn input_channels(&self) -> usize {
        self.param.shape().get(1).copied().unwrap_or(0)
    }

    fn output_channels(&self) -> usize {
        self.param.shape().first().copied().unwrap_or(0)
    }

    fn transfer_response(
        &self,
        contour: &ZContour<T>,
    ) -> Result<Array3<Complex<T>>, AutodiffError> {
        let param = view2(&self.param, "Delay")?;
        let (n_out, n_in) = param.dim();
        let n_bins = contour.n_bins();
        let ln_gamma = contour.gamma.ln();
        let scale = fconst::<T>(-2.0 * std::f64::consts::PI) / fconst::<T>(contour.nfft as f64);
        let mut h = Array3::zeros((n_bins, n_out, n_in));
        for o in 0..n_out {
            for i in 0..n_in {
                let raw = param[[o, i]];
                if !raw.is_finite() {
                    return Err(AutodiffError::Message(
                        "Delay: parameter tensor must contain only finite values".to_string(),
                    ));
                }
                let tau = raw_to_tau(raw, self.tau_min);
                let amp = (ln_gamma * tau).exp();
                for bin in 0..n_bins {
                    let phase = scale * fconst::<T>(bin as f64) * tau;
                    h[[bin, o, i]] = Complex::new(amp * phase.cos(), amp * phase.sin());
                }
            }
        }
        Ok(h)
    }
}

/// Diagonal per-channel frequency-domain delay.
#[derive(Debug, Clone)]
pub struct ParallelDelay<T = f64> {
    pub nfft: usize,
    pub n_channels: usize,
    pub tau_min: T,
    /// Anti-aliasing radial decay in dB (`0.0` = unit circle).
    pub alias_decay_db: T,
    pub param: ArrayD<T>,
    pub param_grad: ArrayD<T>,
    response_cache: RefCell<Option<DelayResponseCache<T>>>,
}

impl<T: Scalar> ParallelDelay<T> {
    /// Create a new diagonal per-channel frequency-domain delay module.
    ///
    /// # Errors
    ///
    /// Returns an error if `nfft` is zero.
    pub fn new(nfft: usize, n_channels: usize, tau_min: T) -> Result<Self, AutodiffError> {
        if nfft == 0 {
            return Err(AutodiffError::Message(
                "ParallelDelay: nfft must be greater than 0".to_string(),
            ));
        }
        if n_channels == 0 {
            return Err(AutodiffError::Message(
                "ParallelDelay: n_channels must be greater than 0".to_string(),
            ));
        }
        if !tau_min.is_finite() {
            return Err(AutodiffError::Message(
                "ParallelDelay: tau_min must be finite".to_string(),
            ));
        }
        Ok(Self {
            nfft,
            n_channels,
            tau_min,
            alias_decay_db: T::zero(),
            param: ArrayD::zeros(IxDyn(&[n_channels])),
            param_grad: ArrayD::zeros(IxDyn(&[n_channels])),
            response_cache: RefCell::new(None),
        })
    }

    /// Set the anti-aliasing radial decay in dB so `ParallelDelay` evaluates on
    /// the exact same `|z| = gamma^{-1}` circle as `FftAntiAlias` and `SosFilter`.
    #[must_use]
    pub const fn with_alias_decay_db(mut self, alias_decay_db: T) -> Self {
        self.alias_decay_db = alias_decay_db;
        self
    }

    /// Fallible setter for `alias_decay_db` rejecting non-finite values.
    ///
    /// # Errors
    ///
    /// Returns an error if `alias_decay_db` is non-finite.
    pub fn try_with_alias_decay_db(mut self, alias_decay_db: T) -> Result<Self, AutodiffError> {
        if !alias_decay_db.is_finite() {
            return Err(AutodiffError::Message(
                "ParallelDelay: alias_decay_db must be finite".to_string(),
            ));
        }
        self.alias_decay_db = alias_decay_db;
        Ok(self)
    }

    fn n_bins(&self) -> usize {
        self.nfft / 2 + 1
    }
}

impl<T: Scalar> DiffModule<T> for ParallelDelay<T> {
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
        let input_shape = input.data.shape();
        if input_shape.len() < 3 {
            return Err(AutodiffError::Message(format!(
                "ParallelDelay::forward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        }
        let n_bins = input_shape[1];
        let param = view1(&self.param, "ParallelDelay")?;
        let n_channels = param.len();
        if n_bins != self.n_bins() {
            return Err(AutodiffError::Message(format!(
                "ParallelDelay::forward: expected {} frequency bins, got {}",
                self.n_bins(),
                n_bins
            )));
        }
        if input_shape[2] != n_channels {
            return Err(AutodiffError::Message(format!(
                "ParallelDelay::forward: expected {} channels, got {}",
                n_channels, input_shape[2]
            )));
        }
        ensure_buffer(out, input_shape);
        with_cached_delay_responses(
            &self.response_cache,
            &self.param,
            self.nfft,
            self.tau_min,
            self.alias_decay_db,
            |responses| {
                if input_shape.len() == 3
                    && n_bins > 0
                    && n_channels > 0
                    && let Some(in_slice) = input.data.as_slice()
                    && let Some(out_slice) = out.data.as_slice_mut()
                {
                    for (in_batch, out_batch) in in_slice
                        .chunks_exact(n_bins * n_channels)
                        .zip(out_slice.chunks_exact_mut(n_bins * n_channels))
                    {
                        for (bin, (in_frame, out_frame)) in in_batch
                            .chunks_exact(n_channels)
                            .zip(out_batch.chunks_exact_mut(n_channels))
                            .enumerate()
                        {
                            for ((dst, &x), response) in out_frame
                                .iter_mut()
                                .zip(in_frame.iter())
                                .zip(responses.iter())
                            {
                                if let Some(&h_val) = response.get(bin) {
                                    *dst = x * h_val;
                                }
                            }
                        }
                    }
                    return;
                }
                for (ch, response) in responses.iter().take(n_channels).enumerate() {
                    for (bin, &h_val) in response.iter().enumerate() {
                        let in_slice = input.data.index_axis(Axis(1), bin);
                        let in_ch = in_slice.index_axis(Axis(1), ch);
                        let mut out_slice = out.data.index_axis_mut(Axis(1), bin);
                        let mut out_ch = out_slice.index_axis_mut(Axis(1), ch);
                        for (dst, &src) in out_ch.iter_mut().zip(in_ch.iter()) {
                            *dst = src * h_val;
                        }
                    }
                }
            },
        )?;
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

    #[allow(clippy::too_many_lines)]
    fn backward_into(
        &mut self,
        input: &DiffTensor<T>,
        _output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
        grad_input_out: &mut DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        let input_shape = input.data.shape();
        let grad_shape = grad_output.data.shape();
        if input_shape != grad_shape {
            return Err(AutodiffError::Message(format!(
                "ParallelDelay::backward: input shape {:?} does not match grad_output shape {:?}",
                input_shape, grad_shape
            )));
        }
        if input_shape.len() < 3 {
            return Err(AutodiffError::Message(format!(
                "ParallelDelay::backward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        }
        let param = view1(&self.param, "ParallelDelay")?;
        let n_channels = param.len();
        let n_bins = input_shape[1];
        if n_bins != self.n_bins() || n_channels != input_shape[2] {
            return Err(AutodiffError::Message(format!(
                "ParallelDelay::backward: input shape {:?} is incompatible with the module",
                input_shape
            )));
        }
        let mut param_grad = view1_mut(&mut self.param_grad, "ParallelDelay")?;
        if param_grad.len() != n_channels {
            return Err(AutodiffError::Message(format!(
                "ParallelDelay::backward: parameter gradient shape {:?} does not match parameter shape {:?}",
                param_grad.shape(),
                param.shape()
            )));
        }

        let scale = fconst::<T>(-2.0 * std::f64::consts::PI) / fconst::<T>(self.nfft as f64);
        let ln_gamma = alias_ln_gamma(self.alias_decay_db, self.nfft);
        ensure_buffer(grad_input_out, input_shape);

        with_cached_delay_responses(
            &self.response_cache,
            &self.param,
            self.nfft,
            self.tau_min,
            self.alias_decay_db,
            |responses| {
                if input_shape.len() == 3
                    && n_bins > 0
                    && n_channels > 0
                    && let Some(in_slice) = input.data.as_slice()
                    && let Some(grad_slice) = grad_output.data.as_slice()
                    && let Some(out_slice) = grad_input_out.data.as_slice_mut()
                    && let Some(p_slice) = param.as_slice()
                    && let Some(pg_slice) = param_grad.as_slice_mut()
                {
                    for ((in_batch, grad_batch), out_batch) in in_slice
                        .chunks_exact(n_bins * n_channels)
                        .zip(grad_slice.chunks_exact(n_bins * n_channels))
                        .zip(out_slice.chunks_exact_mut(n_bins * n_channels))
                    {
                        for (bin, ((in_frame, grad_frame), out_frame)) in in_batch
                            .chunks_exact(n_channels)
                            .zip(grad_batch.chunks_exact(n_channels))
                            .zip(out_batch.chunks_exact_mut(n_channels))
                            .enumerate()
                        {
                            let d_factor = Complex::new(ln_gamma, scale * fconst::<T>(bin as f64));
                            for ((((&x, &g), dst), (&raw, pg)), response) in in_frame
                                .iter()
                                .zip(grad_frame.iter())
                                .zip(out_frame.iter_mut())
                                .zip(p_slice.iter().zip(pg_slice.iter_mut()))
                                .zip(responses.iter())
                            {
                                if let Some(&h_val) = response.get(bin) {
                                    let dh_dtau = h_val * d_factor;
                                    *pg += (g * x.conj() * dh_dtau.conj()).re
                                        * raw_to_tau_derivative(raw);
                                    *dst = g * h_val.conj();
                                }
                            }
                        }
                    }
                    return;
                }
                for ch in 0..n_channels {
                    let raw = param[ch];
                    let dtau_draw = raw_to_tau_derivative(raw);
                    let h = &responses[ch];

                    for (bin, &h_val) in h.iter().enumerate() {
                        let dh_dtau =
                            h_val * Complex::new(ln_gamma, scale * fconst::<T>(bin as f64));

                        let input_slice = input.data.index_axis(Axis(1), bin);
                        let input_bin = input_slice.index_axis(Axis(1), ch);
                        let grad_slice = grad_output.data.index_axis(Axis(1), bin);
                        let grad_bin = grad_slice.index_axis(Axis(1), ch);

                        let accum: Complex<T> = grad_bin
                            .iter()
                            .zip(input_bin.iter())
                            .map(|(g, x)| g * x.conj() * dh_dtau.conj())
                            .sum();
                        param_grad[ch] += accum.re * dtau_draw;

                        let mut input_grad_slice = grad_input_out.data.index_axis_mut(Axis(1), bin);
                        let mut input_grad_bin = input_grad_slice.index_axis_mut(Axis(1), ch);
                        for (destination, &gradient) in
                            input_grad_bin.iter_mut().zip(grad_bin.iter())
                        {
                            *destination = gradient * h_val.conj();
                        }
                    }
                }
            },
        )?;

        Ok(())
    }

    fn backward_params_only(
        &mut self,
        input: &DiffTensor<T>,
        _output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        let input_shape = input.data.shape();
        let grad_shape = grad_output.data.shape();
        if input_shape != grad_shape {
            return Err(AutodiffError::Message(format!(
                "ParallelDelay::backward: input shape {:?} does not match grad_output shape {:?}",
                input_shape, grad_shape
            )));
        }
        if input_shape.len() < 3 {
            return Err(AutodiffError::Message(format!(
                "ParallelDelay::backward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        }
        let param = view1(&self.param, "ParallelDelay")?;
        let n_channels = param.len();
        let n_bins = input_shape[1];
        if n_bins != self.n_bins() || n_channels != input_shape[2] {
            return Err(AutodiffError::Message(format!(
                "ParallelDelay::backward: input shape {:?} is incompatible with the module",
                input_shape
            )));
        }
        let mut param_grad = view1_mut(&mut self.param_grad, "ParallelDelay")?;
        if param_grad.len() != n_channels {
            return Err(AutodiffError::Message(format!(
                "ParallelDelay::backward: parameter gradient shape {:?} does not match parameter shape {:?}",
                param_grad.shape(),
                param.shape()
            )));
        }

        let scale = fconst::<T>(-2.0 * std::f64::consts::PI) / fconst::<T>(self.nfft as f64);
        let ln_gamma = alias_ln_gamma(self.alias_decay_db, self.nfft);

        with_cached_delay_responses(
            &self.response_cache,
            &self.param,
            self.nfft,
            self.tau_min,
            self.alias_decay_db,
            |responses| {
                if input_shape.len() == 3
                    && let Some(in_slice) = input.data.as_slice()
                    && let Some(grad_slice) = grad_output.data.as_slice()
                {
                    let batch = input_shape[0];
                    for ch in 0..n_channels {
                        let dtau_draw = raw_to_tau_derivative(param[ch]);
                        let h = &responses[ch];
                        let mut accum = T::zero();
                        for b in 0..batch {
                            for (bin, &h_val) in h.iter().enumerate() {
                                let idx = (b * n_bins + bin) * n_channels + ch;
                                let x = in_slice[idx];
                                let g = grad_slice[idx];
                                let dh_dtau =
                                    h_val * Complex::new(ln_gamma, scale * fconst::<T>(bin as f64));
                                accum += (g * x.conj() * dh_dtau.conj()).re;
                            }
                        }
                        param_grad[ch] += accum * dtau_draw;
                    }
                    return;
                }
                for ch in 0..n_channels {
                    let dtau_draw = raw_to_tau_derivative(param[ch]);
                    let h = &responses[ch];
                    for (bin, &h_val) in h.iter().enumerate() {
                        let dh_dtau =
                            h_val * Complex::new(ln_gamma, scale * fconst::<T>(bin as f64));
                        let input_slice = input.data.index_axis(Axis(1), bin);
                        let input_bin = input_slice.index_axis(Axis(1), ch);
                        let grad_slice = grad_output.data.index_axis(Axis(1), bin);
                        let grad_bin = grad_slice.index_axis(Axis(1), ch);
                        let accum: Complex<T> = grad_bin
                            .iter()
                            .zip(input_bin.iter())
                            .map(|(g, x)| g * x.conj() * dh_dtau.conj())
                            .sum();
                        param_grad[ch] += accum.re * dtau_draw;
                    }
                }
            },
        )?;

        Ok(())
    }

    fn input_channels(&self) -> usize {
        self.param.shape().first().copied().unwrap_or(0)
    }
    fn output_channels(&self) -> usize {
        self.param.shape().first().copied().unwrap_or(0)
    }
    fn n_bins(&self) -> usize {
        self.n_bins()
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
        let param = view1(&self.param, "ParallelDelay")?;
        let n_ch = param.len();
        let n_bins = self.n_bins();
        if out.dim() == (n_bins, n_ch, n_ch) {
            out.fill(Complex::new(T::zero(), T::zero()));
        } else {
            *out = Array3::zeros((n_bins, n_ch, n_ch));
        }
        with_cached_delay_responses(
            &self.response_cache,
            &self.param,
            self.nfft,
            self.tau_min,
            self.alias_decay_db,
            |responses| {
                for (ch, h) in responses.iter().take(n_ch).enumerate() {
                    for (bin, &val) in h.iter().enumerate() {
                        out[[bin, ch, ch]] = val;
                    }
                }
            },
        )?;
        Ok(true)
    }
}

impl<T: Scalar> TransferModule<T> for ParallelDelay<T> {
    fn input_channels(&self) -> usize {
        self.param.shape().first().copied().unwrap_or(0)
    }

    fn output_channels(&self) -> usize {
        self.param.shape().first().copied().unwrap_or(0)
    }

    fn transfer_response(
        &self,
        contour: &ZContour<T>,
    ) -> Result<Array3<Complex<T>>, AutodiffError> {
        let param = view1(&self.param, "ParallelDelay")?;
        let n_ch = param.len();
        let n_bins = contour.n_bins();
        let ln_gamma = contour.gamma.ln();
        let scale = fconst::<T>(-2.0 * std::f64::consts::PI) / fconst::<T>(contour.nfft as f64);
        let mut h = Array3::zeros((n_bins, n_ch, n_ch));
        for ch in 0..n_ch {
            let raw = param[ch];
            if !raw.is_finite() {
                return Err(AutodiffError::Message(
                    "ParallelDelay: parameter tensor must contain only finite values".to_string(),
                ));
            }
            let tau = raw_to_tau(raw, self.tau_min);
            let amp = (ln_gamma * tau).exp();
            for bin in 0..n_bins {
                let phase = scale * fconst::<T>(bin as f64) * tau;
                h[[bin, ch, ch]] = Complex::new(amp * phase.cos(), amp * phase.sin());
            }
        }
        Ok(h)
    }
}
