//! Differentiable RBJ and matched biquad filter modules.

#![allow(
    clippy::cast_precision_loss,
    reason = "nfft is an audio buffer length that fits exactly in f64 for practical values"
)]
#![allow(
    clippy::manual_midpoint,
    reason = "RBJ formulas are documented with the (a+b)/2 form"
)]
#![allow(
    clippy::similar_names,
    reason = "coefficient derivative names are intentionally paired (b/a, raw/gain/norm)"
)]
#![allow(
    clippy::type_complexity,
    reason = "SOS coefficient Jacobians are inherently multi-dimensional"
)]
#![allow(
    clippy::uninlined_format_args,
    reason = "format strings are clearer with explicit arguments in error messages"
)]

use crate::error::AutodiffError;
use crate::iir::response::{
    BasisCache, SosFrequencyBasis, SosVjpScratch, complex_div, sos_coefficient_vjp_with_basis_into,
};
use crate::module::{
    DiffModule, Scalar, fconst, reset_buffer, reset_buffer_with_axis, to_f64,
    validate_spectral_gradient_shape,
};
use crate::tensor::DiffTensor;
use crate::transfer::{TransferModule, ZContour};
use math_audio_iir_fir::BiquadFilterType;
use ndarray::{Array3, Array4, Array5, ArrayD, ArrayView4, ArrayViewMut4, Axis, IxDyn};
use num_complex::Complex;
use std::cell::RefCell;

#[path = "biquad/compute.rs"]
mod compute;
#[path = "biquad/misc.rs"]
mod misc;
#[path = "biquad/parallel.rs"]
mod parallel;
#[path = "biquad/parallel_biquad.rs"]
mod parallel_biquad;
#[path = "biquad/section_coeffs.rs"]
mod section_coeffs;
#[path = "biquad/types.rs"]
mod types;

pub use parallel_biquad::*;

use compute::{eval_section_coeffs_and_grads_f64, eval_section_coeffs_f64};
use misc::{hash_state, n_params_for};
use types::BiquadCoeffCache;

fn biquad_param_view<T: Scalar>(
    param: &ArrayD<T>,
    expected_sections: usize,
    expected_params: usize,
) -> Result<ArrayView4<'_, T>, AutodiffError> {
    let shape = param.shape();
    if shape.len() != 4 {
        return Err(AutodiffError::Message(format!(
            "Biquad: expected 4-D parameter tensor, got shape {:?}",
            shape
        )));
    }
    if shape[0] != expected_sections || shape[1] != expected_params {
        return Err(AutodiffError::Message(format!(
            "Biquad: expected param shape ({}, {}, N_out, N_in), got {:?}",
            expected_sections, expected_params, shape
        )));
    }
    if shape[2] == 0 || shape[3] == 0 {
        return Err(AutodiffError::Message(
            "Biquad: channel counts must be greater than 0".to_string(),
        ));
    }
    let (n_sections, n_params, n_out, n_in) = (shape[0], shape[1], shape[2], shape[3]);
    param
        .view()
        .into_shape_with_order((n_sections, n_params, n_out, n_in))
        .map_err(|e| AutodiffError::Message(format!("Biquad: failed to reshape param: {e}")))
}

fn biquad_param_grad_view_mut<'a, T: Scalar>(
    param_grad: &'a mut ArrayD<T>,
    expected_shape: &[usize],
) -> Result<ArrayViewMut4<'a, T>, AutodiffError> {
    let shape = param_grad.shape();
    if shape != expected_shape {
        return Err(AutodiffError::Message(format!(
            "Biquad: expected param_grad shape {:?}, got {:?}",
            expected_shape, shape
        )));
    }
    let (n_sections, n_params, n_out, n_in) = (shape[0], shape[1], shape[2], shape[3]);
    param_grad
        .view_mut()
        .into_shape_with_order((n_sections, n_params, n_out, n_in))
        .map_err(|e| AutodiffError::Message(format!("Biquad: failed to reshape param_grad: {e}")))
}

/// Differentiable RBJ/matched biquad with arbitrary input/output channel coupling.
#[derive(Debug, Clone)]
pub struct Biquad<T = f64> {
    /// FFT length.
    pub nfft: usize,
    /// Sample rate in Hz.
    pub fs: T,
    /// Number of cascaded SOS sections.
    pub n_sections: usize,
    /// Filter type (all [`BiquadFilterType`] variants supported).
    pub filter_type: BiquadFilterType,
    /// Raw parameters, shape `(n_sections, P, n_out, n_in)`.
    pub param: ArrayD<T>,
    /// Accumulated parameter gradients, same shape as `param`.
    pub param_grad: ArrayD<T>,
    /// Anti-aliasing decay in dB.
    pub alias_decay_db: T,
    /// Coefficient cache keyed by `(fs, filter_type, param)` hash.
    coeff_cache: Option<BiquadCoeffCache>,
    /// Hash of state used to build `coeff_cache`.
    param_hash: u64,
    /// Reusable working buffers for forward and backward passes (evaluated in `f64`).
    forward_h: RefCell<Array3<Complex<f64>>>,
    work_h: Array3<Complex<f64>>,
    work_b_response: Array4<Complex<f64>>,
    work_a_response: Array4<Complex<f64>>,
    work_dl_dh: Array3<Complex<f64>>,
    vjp_scratch: SosVjpScratch<f64>,
}

impl<T: BasisCache> Biquad<T> {
    /// Create a new biquad module with trainable unity gain and zero gradients.
    ///
    /// # Errors
    ///
    /// Returns an error if `nfft`, `n_sections`, `n_out`, or `n_in` is zero,
    /// or if `fs` or `alias_decay_db` is invalid.
    pub fn new(
        nfft: usize,
        fs: T,
        n_sections: usize,
        filter_type: BiquadFilterType,
        n_out: usize,
        n_in: usize,
        alias_decay_db: T,
    ) -> Result<Self, AutodiffError> {
        if nfft == 0 {
            return Err(AutodiffError::Message(
                "Biquad: nfft must be greater than 0".to_string(),
            ));
        }
        if fs <= T::zero() || !fs.is_finite() {
            return Err(AutodiffError::Message(
                "Biquad: fs must be positive and finite".to_string(),
            ));
        }
        if n_sections == 0 || n_out == 0 || n_in == 0 {
            return Err(AutodiffError::Message(
                "Biquad: section and channel counts must be greater than 0".to_string(),
            ));
        }
        if !alias_decay_db.is_finite() {
            return Err(AutodiffError::Message(
                "Biquad: alias_decay_db must be finite".to_string(),
            ));
        }
        let n_params = n_params_for(filter_type);
        let mut param = ArrayD::zeros(IxDyn(&[n_sections, n_params, n_out, n_in]));
        match filter_type {
            BiquadFilterType::Lowpass | BiquadFilterType::Highpass => {
                for section in 0..n_sections {
                    for out_ch in 0..n_out {
                        for in_ch in 0..n_in {
                            param[[section, 1, out_ch, in_ch]] = T::one();
                        }
                    }
                }
            }
            BiquadFilterType::Bandpass => {
                let ln3 = -fconst::<T>(3.0).ln();
                for section in 0..n_sections {
                    for out_ch in 0..n_out {
                        for in_ch in 0..n_in {
                            param[[section, 0, out_ch, in_ch]] = ln3;
                            param[[section, 2, out_ch, in_ch]] = T::one();
                        }
                    }
                }
            }
            BiquadFilterType::Peak
            | BiquadFilterType::Lowshelf
            | BiquadFilterType::Highshelf
            | BiquadFilterType::Notch
            | BiquadFilterType::AllPass
            | BiquadFilterType::HighpassVariableQ
            | BiquadFilterType::LowshelfOrf
            | BiquadFilterType::HighshelfOrf
            | BiquadFilterType::PeakMatched => {}
        }
        Ok(Self {
            nfft,
            fs,
            n_sections,
            filter_type,
            param,
            param_grad: ArrayD::zeros(IxDyn(&[n_sections, n_params, n_out, n_in])),
            alias_decay_db,
            coeff_cache: None,
            param_hash: 0,
            forward_h: RefCell::new(Array3::zeros((0, 0, 0))),
            work_h: Array3::zeros((0, 0, 0)),
            work_b_response: Array4::zeros((0, 0, 0, 0)),
            work_a_response: Array4::zeros((0, 0, 0, 0)),
            work_dl_dh: Array3::zeros((0, 0, 0)),
            vjp_scratch: SosVjpScratch::new(),
        })
    }

    fn n_bins(&self) -> usize {
        self.nfft / 2 + 1
    }

    fn validate_scalars(&self, context: &str) -> Result<(), AutodiffError> {
        if self.nfft == 0 {
            return Err(AutodiffError::Message(format!(
                "{context}: nfft must be greater than 0"
            )));
        }
        if self.fs <= T::zero() || !self.fs.is_finite() {
            return Err(AutodiffError::Message(format!(
                "{context}: fs must be positive and finite"
            )));
        }
        if self.n_sections == 0 {
            return Err(AutodiffError::Message(format!(
                "{context}: n_sections must be greater than 0"
            )));
        }
        if !self.alias_decay_db.is_finite() {
            return Err(AutodiffError::Message(format!(
                "{context}: alias_decay_db must be finite"
            )));
        }
        if !self.param.iter().all(|v| v.is_finite()) {
            return Err(AutodiffError::Message(format!(
                "{context}: parameter tensor must contain only finite values"
            )));
        }
        Ok(())
    }

    /// Build the anti-aliasing envelope `[gamma^0, gamma^1, gamma^2]` in `f64`.
    fn gamma_f64(&self) -> [f64; 3] {
        let gamma = 10.0_f64.powf(-to_f64(self.alias_decay_db).abs() / (20.0 * self.nfft as f64));
        [1.0, gamma, gamma * gamma]
    }

    /// Ensure `coeff_cache` is populated for the current `(fs, filter_type, param)`.
    fn ensure_coeffs_cached(&mut self) -> Result<(), AutodiffError> {
        let hash = hash_state(self.fs, self.filter_type, &self.param);
        if self.coeff_cache.is_none() || self.param_hash != hash {
            let (b, a, db_dparam, da_dparam) = self.build_coeffs_and_grads()?;
            self.param_hash = hash;
            self.coeff_cache = Some(BiquadCoeffCache {
                b,
                a,
                db_dparam,
                da_dparam,
            });
        }
        Ok(())
    }

    /// Map raw parameters to normalized coefficients and parameter gradients in `f64`.
    fn build_coeffs_and_grads(
        &self,
    ) -> Result<
        (
            Array4<Complex<f64>>,
            Array4<Complex<f64>>,
            Array5<f64>,
            Array5<f64>,
        ),
        AutodiffError,
    > {
        let expected_params = n_params_for(self.filter_type);
        let param = biquad_param_view(&self.param, self.n_sections, expected_params)?;
        let (n_sections, n_params, n_out, n_in) = param.dim();
        let mut b = Array4::zeros((n_sections, 3, n_out, n_in));
        let mut a = Array4::zeros((n_sections, 3, n_out, n_in));
        let mut db_dparam = Array5::zeros((n_sections, 3, n_params, n_out, n_in));
        let mut da_dparam = Array5::zeros((n_sections, 3, n_params, n_out, n_in));

        let fs_f64 = to_f64(self.fs);

        for section in 0..n_sections {
            for out_ch in 0..n_out {
                for in_ch in 0..n_in {
                    let mut raw = [0.0_f64; 3];
                    for p in 0..n_params {
                        raw[p] = to_f64(param[[section, p, out_ch, in_ch]]);
                    }
                    let coeffs = eval_section_coeffs_and_grads_f64(self.filter_type, fs_f64, &raw);
                    for tap in 0..3 {
                        b[[section, tap, out_ch, in_ch]] = Complex::new(coeffs.b[tap], 0.0);
                        a[[section, tap, out_ch, in_ch]] = Complex::new(coeffs.a[tap], 0.0);
                        for param_idx in 0..n_params {
                            db_dparam[[section, tap, param_idx, out_ch, in_ch]] =
                                coeffs.db_dparam[tap][param_idx];
                            da_dparam[[section, tap, param_idx, out_ch, in_ch]] =
                                coeffs.da_dparam[tap][param_idx];
                        }
                    }
                }
            }
        }

        Ok((b, a, db_dparam, da_dparam))
    }
}

impl<T: BasisCache> Biquad<T> {
    fn eval_transfer_f64_into(
        &self,
        nfft: usize,
        gamma: &[f64; 3],
        h_acc: &mut Array3<Complex<f64>>,
    ) -> Result<(usize, usize, usize), AutodiffError> {
        let expected_params = n_params_for(self.filter_type);
        let param = biquad_param_view(&self.param, self.n_sections, expected_params)?;
        let (n_sections, n_params, n_out, n_in) = param.dim();
        let n_bins = nfft / 2 + 1;
        let basis = SosFrequencyBasis::<f64>::new(nfft, gamma);
        if h_acc.dim() == (n_bins, n_out, n_in) {
            h_acc.fill(Complex::new(1.0_f64, 0.0_f64));
        } else {
            *h_acc = Array3::from_elem((n_bins, n_out, n_in), Complex::new(1.0_f64, 0.0_f64));
        }
        let basis_slice = basis.response.as_slice().ok_or_else(|| {
            AutodiffError::Message("Biquad: SOS basis not contiguous".to_string())
        })?;
        let h_slice = h_acc.as_slice_mut().ok_or_else(|| {
            AutodiffError::Message("Biquad: transfer accumulator not contiguous".to_string())
        })?;
        let fs_f64 = to_f64(self.fs);

        for section in 0..n_sections {
            for out_ch in 0..n_out {
                for in_ch in 0..n_in {
                    let mut raw = [0.0_f64; 3];
                    for p in 0..n_params {
                        raw[p] = to_f64(param[[section, p, out_ch, in_ch]]);
                    }
                    let (b, a) = eval_section_coeffs_f64(self.filter_type, fs_f64, &raw);

                    for bin in 0..n_bins {
                        let z1 = basis_slice[n_bins + bin];
                        let z2 = basis_slice[2 * n_bins + bin];
                        let numerator = Complex::new(
                            b[0] + b[1] * z1.re + b[2] * z2.re,
                            b[1] * z1.im + b[2] * z2.im,
                        );
                        let denominator = Complex::new(
                            a[0] + a[1] * z1.re + a[2] * z2.re,
                            a[1] * z1.im + a[2] * z2.im,
                        );
                        let acc_idx = (bin * n_out + out_ch) * n_in + in_ch;
                        h_slice[acc_idx] *= complex_div(numerator, denominator);
                    }
                }
            }
        }
        Ok((n_bins, n_out, n_in))
    }
}

impl<T: BasisCache> DiffModule<T> for Biquad<T> {
    fn forward(&self, input: &DiffTensor<T>) -> Result<DiffTensor<T>, AutodiffError> {
        let mut out = DiffTensor::zeros(IxDyn(&[0]));
        self.forward_into(input, &mut out)?;
        Ok(out)
    }

    #[allow(clippy::too_many_lines)]
    fn forward_into(
        &self,
        input: &DiffTensor<T>,
        out: &mut DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        self.validate_scalars("Biquad::forward")?;
        let input_shape = input.data.shape();
        if input_shape.len() < 3 {
            return Err(AutodiffError::Message(format!(
                "Biquad::forward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        }
        let n_bins = input_shape[1];
        let n_in = input_shape[2];
        let expected_params = n_params_for(self.filter_type);
        let param = biquad_param_view(&self.param, self.n_sections, expected_params)?;
        let (_, _, n_out, n_in_stored) = param.dim();
        if n_bins != self.n_bins() {
            return Err(AutodiffError::Message(format!(
                "Biquad::forward: expected {} frequency bins, got {}",
                self.n_bins(),
                n_bins
            )));
        }
        if n_in != n_in_stored {
            return Err(AutodiffError::Message(format!(
                "Biquad::forward: expected {} input channels, got {}",
                n_in_stored, n_in
            )));
        }

        let gamma = self.gamma_f64();
        let mut h_acc = self.forward_h.borrow_mut();
        self.eval_transfer_f64_into(self.nfft, &gamma, &mut h_acc)?;

        reset_buffer_with_axis(out, input_shape, 2, n_out);
        let output = &mut out.data;

        if input_shape.len() == 3
            && let Some(h_slice) = h_acc.as_slice()
            && let Some(input_data) = input.data.as_slice()
            && let Some(output_data) = output.as_slice_mut()
        {
            let batch = input_shape[0];
            for out_ch in 0..n_out {
                for in_ch in 0..n_in {
                    for bin in 0..n_bins {
                        let hv = h_slice[(bin * n_out + out_ch) * n_in + in_ch];
                        let h_val = Complex::new(fconst::<T>(hv.re), fconst::<T>(hv.im));
                        for batch_index in 0..batch {
                            let frame = batch_index * n_bins + bin;
                            output_data[frame * n_out + out_ch] +=
                                input_data[frame * n_in + in_ch] * h_val;
                        }
                    }
                }
            }
            return Ok(());
        }

        for bin in 0..n_bins {
            for in_ch in 0..n_in {
                let input_axis2 = input.data.index_axis(Axis(2), in_ch);
                let input_bin = input_axis2.index_axis(Axis(1), bin);
                for out_ch in 0..n_out {
                    let hv = h_acc[[bin, out_ch, in_ch]];
                    let h_val = Complex::new(fconst::<T>(hv.re), fconst::<T>(hv.im));
                    let mut output_axis2 = output.index_axis_mut(Axis(1), bin);
                    let mut output_bin = output_axis2.index_axis_mut(Axis(1), out_ch);
                    for (destination, &source) in output_bin.iter_mut().zip(input_bin.iter()) {
                        *destination += source * h_val;
                    }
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

    #[allow(clippy::too_many_lines)]
    fn backward_into(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
        grad_input_out: &mut DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        self.backward_params_only(input, output, grad_output)?;

        let input_shape = input.data.shape();
        let grad_shape = grad_output.data.shape();
        let n_bins = input_shape[1];
        let n_in = input_shape[2];
        let n_out = grad_shape[2];

        reset_buffer(grad_input_out, input_shape);
        let grad_input = &mut grad_input_out.data;

        if input_shape.len() == 3
            && grad_shape.len() == 3
            && let Some(h_data) = self.work_h.as_slice()
            && let Some(grad_data) = grad_output.data.as_slice()
            && let Some(grad_input_data) = grad_input.as_slice_mut()
        {
            let batch = input_shape[0];
            for in_ch in 0..n_in {
                for out_ch in 0..n_out {
                    for bin in 0..n_bins {
                        let hc = h_data[(bin * n_out + out_ch) * n_in + in_ch].conj();
                        let h_conj = Complex::new(fconst::<T>(hc.re), fconst::<T>(hc.im));
                        for batch_index in 0..batch {
                            let frame = batch_index * n_bins + bin;
                            grad_input_data[frame * n_in + in_ch] +=
                                grad_data[frame * n_out + out_ch] * h_conj;
                        }
                    }
                }
            }
        } else {
            for in_ch in 0..n_in {
                for out_ch in 0..n_out {
                    for bin in 0..n_bins {
                        let hc = self.work_h[[bin, out_ch, in_ch]].conj();
                        let h_conj = Complex::new(fconst::<T>(hc.re), fconst::<T>(hc.im));
                        let grad_axis2 = grad_output.data.index_axis(Axis(2), out_ch);
                        let grad_bin = grad_axis2.index_axis(Axis(1), bin);
                        let mut input_axis2 = grad_input.index_axis_mut(Axis(2), in_ch);
                        let mut input_bin = input_axis2.index_axis_mut(Axis(1), bin);
                        for (destination, &gradient) in input_bin.iter_mut().zip(grad_bin.iter()) {
                            *destination += gradient * h_conj;
                        }
                    }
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
        self.validate_scalars("Biquad::backward")?;
        let input_shape = input.data.shape();
        let grad_shape = grad_output.data.shape();
        let output_shape = output.data.shape();
        if grad_shape != output_shape {
            return Err(AutodiffError::Message(format!(
                "Biquad::backward: grad_output shape {:?} does not match output shape {:?}",
                grad_shape, output_shape
            )));
        }
        if input_shape.len() < 3 {
            return Err(AutodiffError::Message(format!(
                "Biquad::backward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        }
        let n_bins = input_shape[1];
        let n_in = input_shape[2];
        let expected_params = n_params_for(self.filter_type);
        let (n_sections, n_params, n_out, n_in_stored) = {
            let view = biquad_param_view(&self.param, self.n_sections, expected_params)?;
            view.dim()
        };
        let expected_param_shape = [n_sections, n_params, n_out, n_in_stored];
        if self.param_grad.shape() != expected_param_shape {
            return Err(AutodiffError::Message(format!(
                "Biquad::backward: param_grad shape {:?} does not match param shape {:?}",
                self.param_grad.shape(),
                expected_param_shape
            )));
        }
        validate_spectral_gradient_shape("Biquad::backward", input_shape, grad_shape, n_out)?;
        if n_bins != self.n_bins() {
            return Err(AutodiffError::Message(format!(
                "Biquad::backward: expected {} frequency bins, got {}",
                self.n_bins(),
                n_bins
            )));
        }
        if n_in != n_in_stored {
            return Err(AutodiffError::Message(format!(
                "Biquad::backward: expected {} input channels, got {}",
                n_in_stored, n_in
            )));
        }

        let nfft = self.nfft;
        let gamma = self.gamma_f64();

        self.ensure_coeffs_cached()?;
        let cache = self.coeff_cache.take().ok_or_else(|| {
            AutodiffError::Message("Biquad: coefficient cache missing".to_string())
        })?;
        let result = (|| {
            let b = &cache.b;
            let a = &cache.a;
            let db_dparam = &cache.db_dparam;
            let da_dparam = &cache.da_dparam;

            if self.work_dl_dh.dim() != (n_bins, n_out, n_in) {
                self.work_dl_dh = Array3::zeros((n_bins, n_out, n_in));
            }
            if self.work_h.dim() != (n_bins, n_out, n_in) {
                self.work_h = Array3::zeros((n_bins, n_out, n_in));
            }
            if self.work_b_response.dim() != (n_sections, n_bins, n_out, n_in) {
                self.work_b_response = Array4::zeros((n_sections, n_bins, n_out, n_in));
            }
            if self.work_a_response.dim() != (n_sections, n_bins, n_out, n_in) {
                self.work_a_response = Array4::zeros((n_sections, n_bins, n_out, n_in));
            }

            self.work_dl_dh.fill(Complex::new(0.0, 0.0));
            if input_shape.len() == 3
                && grad_shape.len() == 3
                && let Some(grad_data) = grad_output.data.as_slice()
                && let Some(input_data) = input.data.as_slice()
                && let Some(dl_dh_data) = self.work_dl_dh.as_slice_mut()
            {
                let batch = input_shape[0];
                for out_ch in 0..n_out {
                    for in_ch in 0..n_in {
                        for bin in 0..n_bins {
                            let mut accum = Complex::new(0.0_f64, 0.0_f64);
                            for batch_index in 0..batch {
                                let frame = batch_index * n_bins + bin;
                                let g = grad_data[frame * n_out + out_ch];
                                let x = input_data[frame * n_in + in_ch];
                                let g64 = Complex::new(to_f64(g.re), to_f64(g.im));
                                let x64 = Complex::new(to_f64(x.re), to_f64(x.im));
                                accum += g64 * x64.conj();
                            }
                            dl_dh_data[(bin * n_out + out_ch) * n_in + in_ch] = accum;
                        }
                    }
                }
            } else {
                for out_ch in 0..n_out {
                    let grad_axis2 = grad_output.data.index_axis(Axis(2), out_ch);
                    for in_ch in 0..n_in {
                        let input_axis2 = input.data.index_axis(Axis(2), in_ch);
                        for bin in 0..n_bins {
                            let grad_bin = grad_axis2.index_axis(Axis(1), bin);
                            let input_bin = input_axis2.index_axis(Axis(1), bin);
                            self.work_dl_dh[[bin, out_ch, in_ch]] = grad_bin
                                .iter()
                                .zip(input_bin.iter())
                                .map(|(grad, inp)| {
                                    let g64 = Complex::new(to_f64(grad.re), to_f64(grad.im));
                                    let x64 = Complex::new(to_f64(inp.re), to_f64(inp.im));
                                    g64 * x64.conj()
                                })
                                .sum::<Complex<f64>>();
                        }
                    }
                }
            }

            let basis = SosFrequencyBasis::<f64>::new(nfft, &gamma);
            sos_coefficient_vjp_with_basis_into(
                b,
                a,
                &basis,
                &self.work_dl_dh,
                &mut self.work_h,
                &mut self.work_b_response,
                &mut self.work_a_response,
                &mut self.vjp_scratch,
            )?;

            {
                let mut param_grad =
                    biquad_param_grad_view_mut(&mut self.param_grad, &expected_param_shape)?;
                for section in 0..n_sections {
                    for out_ch in 0..n_out {
                        for in_ch in 0..n_in {
                            for param_idx in 0..n_params {
                                let mut accum = 0.0_f64;
                                for tap in 0..3 {
                                    accum += self.vjp_scratch.db[[section, tap, out_ch, in_ch]]
                                        * db_dparam[[section, tap, param_idx, out_ch, in_ch]]
                                        + self.vjp_scratch.da[[section, tap, out_ch, in_ch]]
                                            * da_dparam[[section, tap, param_idx, out_ch, in_ch]];
                                }
                                param_grad[[section, param_idx, out_ch, in_ch]] +=
                                    fconst::<T>(accum);
                            }
                        }
                    }
                }
            }

            Ok(())
        })();
        self.coeff_cache = Some(cache);
        result
    }

    fn input_channels(&self) -> usize {
        self.param.shape().get(3).copied().unwrap_or(0)
    }

    fn output_channels(&self) -> usize {
        self.param.shape().get(2).copied().unwrap_or(0)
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
        self.validate_scalars("Biquad::transfer_response_into")?;
        let gamma = self.gamma_f64();
        let mut h_acc = self.forward_h.borrow_mut();
        let (n_bins, n_out, n_in) = self.eval_transfer_f64_into(self.nfft, &gamma, &mut h_acc)?;
        if out.dim() != (n_bins, n_out, n_in) {
            *out = Array3::zeros((n_bins, n_out, n_in));
        }
        for bin in 0..n_bins {
            for o in 0..n_out {
                for i in 0..n_in {
                    let hv = h_acc[[bin, o, i]];
                    out[[bin, o, i]] = Complex::new(fconst::<T>(hv.re), fconst::<T>(hv.im));
                }
            }
        }
        Ok(true)
    }
}

impl<T: BasisCache> TransferModule<T> for Biquad<T> {
    fn input_channels(&self) -> usize {
        self.param.shape().get(3).copied().unwrap_or(0)
    }

    fn output_channels(&self) -> usize {
        self.param.shape().get(2).copied().unwrap_or(0)
    }

    fn transfer_response(
        &self,
        contour: &ZContour<T>,
    ) -> Result<Array3<Complex<T>>, AutodiffError> {
        self.validate_scalars("Biquad::transfer_response")?;
        let g = to_f64(contour.gamma);
        let gamma = [1.0, g, g * g];
        let mut h_acc = self.forward_h.borrow_mut();
        let (n_bins, n_out, n_in) =
            self.eval_transfer_f64_into(contour.nfft, &gamma, &mut h_acc)?;
        let mut out = Array3::zeros((n_bins, n_out, n_in));
        for bin in 0..n_bins {
            for o in 0..n_out {
                for i in 0..n_in {
                    let hv = h_acc[[bin, o, i]];
                    out[[bin, o, i]] = Complex::new(fconst::<T>(hv.re), fconst::<T>(hv.im));
                }
            }
        }
        Ok(out)
    }
}
