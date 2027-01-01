//! Generic differentiable cascade of second-order sections.

#![allow(
    clippy::cast_precision_loss,
    reason = "nfft is an audio buffer length that fits exactly in f64 for practical values"
)]
#![allow(
    clippy::similar_names,
    reason = "coefficient derivative names are intentionally paired (dh_db/dh_da)"
)]
#![allow(
    clippy::type_complexity,
    reason = "SOS coefficient tensors are inherently multi-dimensional"
)]
#![allow(
    clippy::uninlined_format_args,
    reason = "format strings are clearer with explicit arguments in error messages"
)]

use ndarray::{Array3, Array4, ArrayD, Axis, IxDyn};
use num_complex::Complex;
use std::cell::RefCell;

use crate::error::AutodiffError;
use crate::iir::response::{
    BasisCache, SosFrequencyBasis, SosVjpScratch, complex_div, sos_coefficient_vjp_with_basis_into,
    sos_frequency_response_into,
};
use crate::module::{
    DiffModule, Scalar, fconst, reset_buffer, reset_buffer_with_axis,
    validate_spectral_gradient_shape,
};
use crate::tensor::DiffTensor;
use crate::transfer::{TransferModule, ZContour};

/// Split the packed SOS parameter tensor into reusable `b` and `a` coefficient tensors.
fn split_param_into<T: Scalar>(
    param: &ArrayD<T>,
    b: &mut Array4<Complex<T>>,
    a: &mut Array4<Complex<T>>,
) -> Result<(), AutodiffError> {
    let shape = param.shape();
    if shape.len() != 4 || shape[1] != 6 {
        return Err(AutodiffError::Message(format!(
            "SosFilter: expected param shape (K, 6, N_out, N_in), got {:?}",
            shape
        )));
    }
    let (k, n_out, n_in) = (shape[0], shape[2], shape[3]);
    if b.dim() != (k, 3, n_out, n_in) {
        *b = Array4::zeros((k, 3, n_out, n_in));
    }
    if a.dim() != (k, 3, n_out, n_in) {
        *a = Array4::zeros((k, 3, n_out, n_in));
    }
    for section in 0..k {
        for out_ch in 0..n_out {
            for in_ch in 0..n_in {
                for tap in 0..3 {
                    let b_val = param[[section, tap, out_ch, in_ch]];
                    let a_val = param[[section, 3 + tap, out_ch, in_ch]];
                    if !b_val.is_finite() || !a_val.is_finite() {
                        return Err(AutodiffError::Message(
                            "SosFilter: coefficients must be finite".to_string(),
                        ));
                    }
                    b[[section, tap, out_ch, in_ch]] = Complex::new(b_val, T::zero());
                    a[[section, tap, out_ch, in_ch]] = Complex::new(a_val, T::zero());
                }
            }
        }
    }
    Ok(())
}

fn validate_stable_denominators<T: Scalar>(a: &Array4<Complex<T>>) -> Result<(), AutodiffError> {
    for section in 0..a.dim().0 {
        for out_ch in 0..a.dim().2 {
            for in_ch in 0..a.dim().3 {
                let a0 = a[[section, 0, out_ch, in_ch]];
                let a1 = a[[section, 1, out_ch, in_ch]];
                let a2 = a[[section, 2, out_ch, in_ch]];
                if !(a0.re.is_finite() && a0.im.is_finite()) || a0.norm() <= T::epsilon() {
                    return Err(AutodiffError::Message(format!(
                        "SosFilter: denominator section {section} has an invalid leading coefficient"
                    )));
                }
                let a1_norm = complex_div(a1, a0);
                let a2_norm = complex_div(a2, a0);
                let discriminant =
                    (a1_norm * a1_norm - Complex::from(fconst::<T>(4.0)) * a2_norm).sqrt();
                let half = Complex::from(fconst::<T>(0.5));
                let pole_a = (-a1_norm + discriminant) * half;
                let pole_b = (-a1_norm - discriminant) * half;
                if !(pole_a.re.is_finite()
                    && pole_a.im.is_finite()
                    && pole_b.re.is_finite()
                    && pole_b.im.is_finite())
                    || pole_a.norm() >= T::one()
                    || pole_b.norm() >= T::one()
                {
                    return Err(AutodiffError::Message(format!(
                        "SosFilter: denominator section {section} has an unstable pole"
                    )));
                }
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct SosForwardScratch<T> {
    b: Array4<Complex<T>>,
    a: Array4<Complex<T>>,
    h: Array3<Complex<T>>,
}

/// Generic cascade of second-order sections with learnable coefficients.
///
/// The raw-coefficient interface intentionally exposes pole stability to the
/// optimizer, but forward and backward reject non-finite or unit-circle poles
/// with [`AutodiffError`] instead of producing NaNs.
#[derive(Debug, Clone)]
pub struct SosFilter<T = f64> {
    pub nfft: usize,
    pub n_sections: usize,
    pub n_out: usize,
    pub n_in: usize,
    pub alias_decay_db: T,
    pub param: ArrayD<T>,
    pub param_grad: ArrayD<T>,
    forward_scratch: RefCell<SosForwardScratch<T>>,
    work_h: Array3<Complex<T>>,
    work_b_response: Array4<Complex<T>>,
    work_a_response: Array4<Complex<T>>,
    work_dl_dh: Array3<Complex<T>>,
    vjp_scratch: SosVjpScratch<T>,
}

impl<T: BasisCache> SosFilter<T> {
    /// Create a finite zero-response SOS filter with unit denominator leading
    /// coefficients and zero-initialized gradients.
    ///
    /// # Errors
    ///
    /// Returns an error if `nfft` or `n_sections` is zero.
    pub fn new(
        nfft: usize,
        n_sections: usize,
        n_out: usize,
        n_in: usize,
        alias_decay_db: T,
    ) -> Result<Self, AutodiffError> {
        if nfft == 0 {
            return Err(AutodiffError::Message(
                "SosFilter: nfft must be greater than 0".to_string(),
            ));
        }
        if n_sections == 0 {
            return Err(AutodiffError::Message(
                "SosFilter: n_sections must be greater than 0".to_string(),
            ));
        }
        if n_out == 0 {
            return Err(AutodiffError::Message(
                "SosFilter: n_out must be greater than 0".to_string(),
            ));
        }
        if n_in == 0 {
            return Err(AutodiffError::Message(
                "SosFilter: n_in must be greater than 0".to_string(),
            ));
        }
        if !alias_decay_db.is_finite() {
            return Err(AutodiffError::Message(
                "SosFilter: alias_decay_db must be finite".to_string(),
            ));
        }
        let mut param = ArrayD::zeros(IxDyn(&[n_sections, 6, n_out, n_in]));
        for section in 0..n_sections {
            for out_ch in 0..n_out {
                for in_ch in 0..n_in {
                    param[[section, 3, out_ch, in_ch]] = T::one();
                }
            }
        }
        Ok(Self {
            nfft,
            n_sections,
            n_out,
            n_in,
            alias_decay_db,
            param,
            param_grad: ArrayD::zeros(IxDyn(&[n_sections, 6, n_out, n_in])),
            forward_scratch: RefCell::new(SosForwardScratch {
                b: Array4::zeros((0, 0, 0, 0)),
                a: Array4::zeros((0, 0, 0, 0)),
                h: Array3::zeros((0, 0, 0)),
            }),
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

    fn gamma(&self) -> [T; 3] {
        let gamma = fconst::<T>(10.0)
            .powf(-self.alias_decay_db.abs() / (fconst::<T>(20.0) * fconst::<T>(self.nfft as f64)));
        [T::one(), gamma, gamma * gamma]
    }
}

impl<T: BasisCache> DiffModule<T> for SosFilter<T> {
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
                "SosFilter::forward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        }
        let n_bins = input_shape[1];
        let n_in = input_shape[2];
        if n_bins != self.n_bins() {
            return Err(AutodiffError::Message(format!(
                "SosFilter::forward: expected {} frequency bins, got {}",
                self.n_bins(),
                n_bins
            )));
        }
        if n_in != self.n_in {
            return Err(AutodiffError::Message(format!(
                "SosFilter::forward: expected {} input channels, got {}",
                self.n_in, n_in
            )));
        }

        let mut scratch = self.forward_scratch.borrow_mut();
        let SosForwardScratch { b, a, h } = &mut *scratch;
        split_param_into(&self.param, b, a)?;
        validate_stable_denominators(a)?;
        let gamma = self.gamma();
        let basis = SosFrequencyBasis::new(self.nfft, &gamma);
        sos_frequency_response_into(b, a, &basis, h);

        reset_buffer_with_axis(out, input_shape, 2, self.n_out);
        let output = &mut out.data;

        if input_shape.len() == 3
            && let Some(h_data) = h.as_slice()
            && let Some(input_data) = input.data.as_slice()
            && let Some(output_data) = output.as_slice_mut()
        {
            let batch = input_shape[0];
            let n_out = self.n_out;
            for out_ch in 0..n_out {
                for in_ch in 0..n_in {
                    for bin in 0..n_bins {
                        let h_val = h_data[(bin * n_out + out_ch) * n_in + in_ch];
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

        for out_ch in 0..self.n_out {
            for in_ch in 0..n_in {
                for bin in 0..n_bins {
                    let h_val = h[[bin, out_ch, in_ch]];
                    let input_slice = input.data.index_axis(Axis(1), bin);
                    let input_bin = input_slice.index_axis(Axis(1), in_ch);
                    let mut output_slice = output.index_axis_mut(Axis(1), bin);
                    let mut output_bin = output_slice.index_axis_mut(Axis(1), out_ch);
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
                        let h_conj = h_data[(bin * n_out + out_ch) * n_in + in_ch].conj();
                        for batch_index in 0..batch {
                            let frame = batch_index * n_bins + bin;
                            grad_input_data[frame * n_in + in_ch] +=
                                grad_data[frame * n_out + out_ch] * h_conj;
                        }
                    }
                }
            }
        } else {
            let h = &self.work_h;
            for in_ch in 0..n_in {
                for out_ch in 0..n_out {
                    for bin in 0..n_bins {
                        let h_conj = h[[bin, out_ch, in_ch]].conj();
                        let grad_slice = grad_output.data.index_axis(Axis(1), bin);
                        let grad_bin = grad_slice.index_axis(Axis(1), out_ch);
                        let mut input_grad_slice = grad_input.index_axis_mut(Axis(1), bin);
                        let mut input_grad_bin = input_grad_slice.index_axis_mut(Axis(1), in_ch);
                        for (destination, &gradient) in
                            input_grad_bin.iter_mut().zip(grad_bin.iter())
                        {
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
        _output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        let input_shape = input.data.shape();
        let grad_shape = grad_output.data.shape();
        validate_spectral_gradient_shape(
            "SosFilter::backward",
            input_shape,
            grad_shape,
            self.n_out,
        )?;
        let n_bins = input_shape[1];
        let n_in = input_shape[2];
        let n_out = grad_shape[2];
        if n_bins != self.n_bins() {
            return Err(AutodiffError::Message(format!(
                "SosFilter::backward: expected {} frequency bins, got {}",
                self.n_bins(),
                n_bins
            )));
        }
        if n_out != self.n_out {
            return Err(AutodiffError::Message(format!(
                "SosFilter::backward: expected {} output channels, got {}",
                self.n_out, n_out
            )));
        }
        if n_in != self.n_in {
            return Err(AutodiffError::Message(format!(
                "SosFilter::backward: expected {} input channels, got {}",
                self.n_in, n_in
            )));
        }

        let mut fwd = self.forward_scratch.borrow_mut();
        let SosForwardScratch { b, a, .. } = &mut *fwd;
        split_param_into(&self.param, b, a)?;
        validate_stable_denominators(a)?;
        let gamma = self.gamma();
        let basis = SosFrequencyBasis::new(self.nfft, &gamma);

        if self.work_dl_dh.dim() != (n_bins, n_out, n_in) {
            self.work_dl_dh = Array3::zeros((n_bins, n_out, n_in));
        }
        if self.work_h.dim() != (n_bins, n_out, n_in) {
            self.work_h = Array3::zeros((n_bins, n_out, n_in));
        }
        if self.work_b_response.dim() != (self.n_sections, n_bins, n_out, n_in) {
            self.work_b_response = Array4::zeros((self.n_sections, n_bins, n_out, n_in));
        }
        if self.work_a_response.dim() != (self.n_sections, n_bins, n_out, n_in) {
            self.work_a_response = Array4::zeros((self.n_sections, n_bins, n_out, n_in));
        }
        self.work_dl_dh.fill(Complex::new(T::zero(), T::zero()));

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
                        let mut accum = Complex::new(T::zero(), T::zero());
                        for batch_index in 0..batch {
                            let frame = batch_index * n_bins + bin;
                            accum += grad_data[frame * n_out + out_ch]
                                * input_data[frame * n_in + in_ch].conj();
                        }
                        dl_dh_data[(bin * n_out + out_ch) * n_in + in_ch] = accum;
                    }
                }
            }
        } else {
            for bin in 0..n_bins {
                for out_ch in 0..n_out {
                    for in_ch in 0..n_in {
                        let grad_slice = grad_output.data.index_axis(Axis(1), bin);
                        let grad_bin = grad_slice.index_axis(Axis(1), out_ch);
                        let input_slice = input.data.index_axis(Axis(1), bin);
                        let input_bin = input_slice.index_axis(Axis(1), in_ch);
                        self.work_dl_dh[[bin, out_ch, in_ch]] = grad_bin
                            .iter()
                            .zip(input_bin.iter())
                            .map(|(g, x)| *g * x.conj())
                            .sum::<Complex<T>>();
                    }
                }
            }
        }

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
            let mut param_grad = self
                .param_grad
                .view_mut()
                .into_shape_with_order((self.n_sections, 6, self.n_out, self.n_in))
                .map_err(|e| {
                    AutodiffError::Message(format!("SosFilter: failed to reshape param_grad: {e}"))
                })?;

            for section in 0..self.n_sections {
                for out_ch in 0..n_out {
                    for in_ch in 0..n_in {
                        for tap in 0..3 {
                            let accum_b = self.vjp_scratch.db[[section, tap, out_ch, in_ch]];
                            let accum_a = self.vjp_scratch.da[[section, tap, out_ch, in_ch]];
                            param_grad[[section, tap, out_ch, in_ch]] += accum_b;
                            param_grad[[section, 3 + tap, out_ch, in_ch]] += accum_a;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn input_channels(&self) -> usize {
        self.n_in
    }
    fn output_channels(&self) -> usize {
        self.n_out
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
        let mut scratch = self.forward_scratch.borrow_mut();
        let SosForwardScratch { b, a, .. } = &mut *scratch;
        split_param_into(&self.param, b, a)?;
        validate_stable_denominators(a)?;
        let gamma = self.gamma();
        let basis = SosFrequencyBasis::new(self.nfft, &gamma);
        sos_frequency_response_into(b, a, &basis, out);
        Ok(true)
    }
}

impl<T: BasisCache> TransferModule<T> for SosFilter<T> {
    fn input_channels(&self) -> usize {
        self.n_in
    }

    fn output_channels(&self) -> usize {
        self.n_out
    }

    fn transfer_response(
        &self,
        contour: &ZContour<T>,
    ) -> Result<Array3<Complex<T>>, AutodiffError> {
        let mut scratch = self.forward_scratch.borrow_mut();
        let SosForwardScratch { b, a, .. } = &mut *scratch;
        split_param_into(&self.param, b, a)?;
        validate_stable_denominators(a)?;
        let g = contour.gamma;
        let gamma = [T::one(), g, g * g];
        let basis = SosFrequencyBasis::new(contour.nfft, &gamma);
        let mut h = Array3::zeros((contour.n_bins(), self.n_out, self.n_in));
        sos_frequency_response_into(b, a, &basis, &mut h);
        Ok(h)
    }
}
