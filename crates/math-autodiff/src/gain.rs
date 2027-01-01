//! Simple differentiable gain modules.

#![allow(
    clippy::cast_precision_loss,
    reason = "nfft is an audio buffer length that fits exactly in f64 for practical values"
)]
#![allow(
    clippy::uninlined_format_args,
    reason = "format strings are clearer with explicit arguments in error messages"
)]

use ndarray::{Array3, ArrayD, ArrayView1, ArrayView2, ArrayViewMut1, ArrayViewMut2, Axis, IxDyn};
use num_complex::Complex;

use crate::error::AutodiffError;
use crate::module::{
    DiffModule, Scalar, ensure_buffer, reset_buffer, reset_buffer_with_axis,
    validate_spectral_gradient_shape,
};
use crate::tensor::DiffTensor;
use crate::transfer::{TransferModule, ZContour};

fn view2<'a, T>(param: &'a ArrayD<T>, name: &str) -> Result<ArrayView2<'a, T>, AutodiffError> {
    let &[n_out, n_in] = param.shape() else {
        return Err(AutodiffError::Message(format!(
            "{name}: expected 2-D parameter tensor, got shape {:?}",
            param.shape()
        )));
    };
    param
        .view()
        .into_shape_with_order((n_out, n_in))
        .map_err(|e| AutodiffError::Message(format!("{name}: failed to reshape param: {e}")))
}

fn view2_mut<'a, T>(
    param: &'a mut ArrayD<T>,
    name: &str,
) -> Result<ArrayViewMut2<'a, T>, AutodiffError> {
    let &[n_out, n_in] = param.shape() else {
        return Err(AutodiffError::Message(format!(
            "{name}: expected 2-D parameter gradient tensor, got shape {:?}",
            param.shape()
        )));
    };
    param
        .view_mut()
        .into_shape_with_order((n_out, n_in))
        .map_err(|e| AutodiffError::Message(format!("{name}: failed to reshape param_grad: {e}")))
}

fn view1<'a, T>(param: &'a ArrayD<T>, name: &str) -> Result<ArrayView1<'a, T>, AutodiffError> {
    let &[n] = param.shape() else {
        return Err(AutodiffError::Message(format!(
            "{name}: expected 1-D parameter tensor, got shape {:?}",
            param.shape()
        )));
    };
    param
        .view()
        .into_shape_with_order(n)
        .map_err(|e| AutodiffError::Message(format!("{name}: failed to reshape param: {e}")))
}

fn view1_mut<'a, T>(
    param: &'a mut ArrayD<T>,
    name: &str,
) -> Result<ArrayViewMut1<'a, T>, AutodiffError> {
    let &[n] = param.shape() else {
        return Err(AutodiffError::Message(format!(
            "{name}: expected 1-D parameter gradient tensor, got shape {:?}",
            param.shape()
        )));
    };
    param
        .view_mut()
        .into_shape_with_order(n)
        .map_err(|e| AutodiffError::Message(format!("{name}: failed to reshape param_grad: {e}")))
}

/// Matrix gain module: mixes `n_in` input channels into `n_out` output channels
/// with a frequency-independent real gain matrix.
#[derive(Debug, Clone)]
pub struct Gain<T = f64> {
    /// FFT length.
    pub nfft: usize,
    /// Raw gain parameters, shape `(n_out, n_in)`.
    pub param: ArrayD<T>,
    /// Accumulated parameter gradients, same shape as `param`.
    pub param_grad: ArrayD<T>,
}

impl<T: Scalar> Gain<T> {
    /// Create a new gain module with zero-initialized parameters and gradients.
    ///
    /// # Errors
    ///
    /// Returns an error if `nfft` is zero.
    pub fn new(nfft: usize, n_out: usize, n_in: usize) -> Result<Self, AutodiffError> {
        if nfft == 0 {
            return Err(AutodiffError::Message(
                "Gain: nfft must be greater than 0".to_string(),
            ));
        }
        if n_out == 0 || n_in == 0 {
            return Err(AutodiffError::Message(
                "Gain: channel counts must be greater than 0".to_string(),
            ));
        }
        Ok(Self {
            nfft,
            param: ArrayD::zeros(IxDyn(&[n_out, n_in])),
            param_grad: ArrayD::zeros(IxDyn(&[n_out, n_in])),
        })
    }

    fn n_bins(&self) -> usize {
        self.nfft / 2 + 1
    }
}

impl<T: Scalar> DiffModule<T> for Gain<T> {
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
        let param = view2(&self.param, "Gain")?;
        let input_shape = input.data.shape();
        let [_, n_bins, n_in, ..] = *input_shape else {
            return Err(AutodiffError::Message(format!(
                "Gain::forward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        };
        let (n_out, n_in_stored) = param.dim();
        if n_bins != self.n_bins() {
            return Err(AutodiffError::Message(format!(
                "Gain::forward: expected {} frequency bins, got {}",
                self.n_bins(),
                n_bins
            )));
        }
        if n_in != n_in_stored {
            return Err(AutodiffError::Message(format!(
                "Gain::forward: expected {} input channels, got {}",
                n_in_stored, n_in
            )));
        }

        reset_buffer_with_axis(out, input_shape, 2, n_out);
        let output = &mut out.data;

        if input_shape.len() == 3
            && n_in > 0
            && n_out > 0
            && let Some(input_data) = input.data.as_slice()
            && let Some(output_data) = output.as_slice_mut()
            && let Some(param_slice) = param.as_slice()
        {
            // Contiguous fast path: frame-wise slice iteration (no bounds checks).
            for (in_frame, out_frame) in input_data
                .chunks_exact(n_in)
                .zip(output_data.chunks_exact_mut(n_out))
            {
                for (p_row, out_val) in param_slice.chunks_exact(n_in).zip(out_frame.iter_mut()) {
                    let mut sum = Complex::new(T::zero(), T::zero());
                    for (&h, &x) in p_row.iter().zip(in_frame.iter()) {
                        sum += x * h;
                    }
                    *out_val = sum;
                }
            }
            return Ok(());
        }

        for out_ch in 0..n_out {
            for in_ch in 0..n_in {
                let h = Complex::new(param[[out_ch, in_ch]], T::zero());
                let input_slice = input.data.index_axis(Axis(2), in_ch);
                let mut output_slice = output.index_axis_mut(Axis(2), out_ch);
                for (dst, &src) in output_slice.iter_mut().zip(input_slice.iter()) {
                    *dst += src * h;
                }
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_lines)]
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
        let n_bins_expected = self.n_bins();
        let param_shape = self.param.shape();
        let [n_out, n_in_stored] = *param_shape else {
            return Err(AutodiffError::Message(format!(
                "Gain::backward: expected 2-D parameter tensor, got shape {:?}",
                param_shape
            )));
        };
        let param = view2(&self.param, "Gain")?;
        let mut param_grad = view2_mut(&mut self.param_grad, "Gain")?;
        if param_grad.dim() != (n_out, n_in_stored) {
            return Err(AutodiffError::Message(format!(
                "Gain::backward: parameter gradient shape {:?} does not match parameter shape {:?}",
                param_grad.dim(),
                (n_out, n_in_stored)
            )));
        }

        let input_shape = input.data.shape();
        let grad_shape = grad_output.data.shape();
        validate_spectral_gradient_shape("Gain::backward", input_shape, grad_shape, n_out)?;
        let [_, n_bins, n_in, ..] = *input_shape else {
            return Err(AutodiffError::Message(format!(
                "Gain::backward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        };
        let [_, g_bins, g_out, ..] = *grad_shape else {
            return Err(AutodiffError::Message(format!(
                "Gain::backward: grad_output must have at least 3 dimensions, got {:?}",
                grad_shape
            )));
        };
        if n_bins != n_bins_expected {
            return Err(AutodiffError::Message(format!(
                "Gain::backward: expected {} frequency bins, got {}",
                n_bins_expected, n_bins
            )));
        }
        if n_in != n_in_stored {
            return Err(AutodiffError::Message(format!(
                "Gain::backward: expected {} input channels, got {}",
                n_in_stored, n_in
            )));
        }
        if g_bins != n_bins || g_out != n_out {
            return Err(AutodiffError::Message(format!(
                "Gain::backward: grad_output shape {:?} incompatible with (..., {}, {})",
                grad_shape, n_bins, n_out
            )));
        }

        // Accumulate parameter gradients.
        if input_shape.len() == 3
            && grad_shape.len() == 3
            && n_in > 0
            && n_out > 0
            && let Some(input_data) = input.data.as_slice()
            && let Some(grad_data) = grad_output.data.as_slice()
            && let Some(pg_slice) = param_grad.as_slice_mut()
        {
            for (g_frame, x_frame) in grad_data
                .chunks_exact(n_out)
                .zip(input_data.chunks_exact(n_in))
            {
                for (pg_row, &g) in pg_slice.chunks_exact_mut(n_in).zip(g_frame.iter()) {
                    for (dst, &x) in pg_row.iter_mut().zip(x_frame.iter()) {
                        *dst += (g * x.conj()).re;
                    }
                }
            }
        } else {
            for out_ch in 0..n_out {
                let grad_slice = grad_output.data.index_axis(Axis(2), out_ch);
                for in_ch in 0..n_in {
                    let input_slice = input.data.index_axis(Axis(2), in_ch);
                    let mut sum = T::zero();
                    for (g, x) in grad_slice.iter().zip(input_slice.iter()) {
                        sum += (g * x.conj()).re;
                    }
                    param_grad[[out_ch, in_ch]] += sum;
                }
            }
        }

        // Compute dLoss/dInput.
        reset_buffer(grad_input_out, input_shape);
        let grad_input = &mut grad_input_out.data;
        if grad_shape.len() == 3
            && n_in > 0
            && n_out > 0
            && let Some(grad_data) = grad_output.data.as_slice()
            && let Some(grad_input_data) = grad_input.as_slice_mut()
            && let Some(param_slice) = param.as_slice()
        {
            for (g_frame, gi_frame) in grad_data
                .chunks_exact(n_out)
                .zip(grad_input_data.chunks_exact_mut(n_in))
            {
                for (p_row, &g) in param_slice.chunks_exact(n_in).zip(g_frame.iter()) {
                    for (dst, &h) in gi_frame.iter_mut().zip(p_row.iter()) {
                        *dst += g * h;
                    }
                }
            }
        } else {
            for in_ch in 0..n_in {
                for out_ch in 0..n_out {
                    let h = Complex::new(param[[out_ch, in_ch]], T::zero());
                    let grad_slice = grad_output.data.index_axis(Axis(2), out_ch);
                    let mut input_grad_slice = grad_input.index_axis_mut(Axis(2), in_ch);
                    for (dst, &g) in input_grad_slice.iter_mut().zip(grad_slice.iter()) {
                        *dst += g * h;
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
        let n_bins_expected = self.n_bins();
        let param_shape = self.param.shape();
        let [n_out, n_in_stored] = *param_shape else {
            return Err(AutodiffError::Message(format!(
                "Gain::backward: expected 2-D parameter tensor, got shape {:?}",
                param_shape
            )));
        };
        let mut param_grad = view2_mut(&mut self.param_grad, "Gain")?;
        if param_grad.dim() != (n_out, n_in_stored) {
            return Err(AutodiffError::Message(format!(
                "Gain::backward_params_only: parameter gradient shape {:?} does not match parameter shape {:?}",
                param_grad.dim(),
                (n_out, n_in_stored)
            )));
        }

        let input_shape = input.data.shape();
        let grad_shape = grad_output.data.shape();
        validate_spectral_gradient_shape("Gain::backward", input_shape, grad_shape, n_out)?;
        let [_, n_bins, n_in, ..] = *input_shape else {
            return Err(AutodiffError::Message(format!(
                "Gain::backward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        };
        let [_, g_bins, g_out, ..] = *grad_shape else {
            return Err(AutodiffError::Message(format!(
                "Gain::backward: grad_output must have at least 3 dimensions, got {:?}",
                grad_shape
            )));
        };
        if n_bins != n_bins_expected {
            return Err(AutodiffError::Message(format!(
                "Gain::backward: expected {} frequency bins, got {}",
                n_bins_expected, n_bins
            )));
        }
        if n_in != n_in_stored {
            return Err(AutodiffError::Message(format!(
                "Gain::backward: expected {} input channels, got {}",
                n_in_stored, n_in
            )));
        }
        if g_bins != n_bins || g_out != n_out {
            return Err(AutodiffError::Message(format!(
                "Gain::backward: grad_output shape {:?} incompatible with (..., {}, {})",
                grad_shape, n_bins, n_out
            )));
        }

        // Accumulate parameter gradients (dLoss/dInput is skipped entirely).
        if input_shape.len() == 3
            && grad_shape.len() == 3
            && n_in > 0
            && n_out > 0
            && let Some(input_data) = input.data.as_slice()
            && let Some(grad_data) = grad_output.data.as_slice()
            && let Some(pg_slice) = param_grad.as_slice_mut()
        {
            for (g_frame, x_frame) in grad_data
                .chunks_exact(n_out)
                .zip(input_data.chunks_exact(n_in))
            {
                for (pg_row, &g) in pg_slice.chunks_exact_mut(n_in).zip(g_frame.iter()) {
                    for (dst, &x) in pg_row.iter_mut().zip(x_frame.iter()) {
                        *dst += (g * x.conj()).re;
                    }
                }
            }
        } else {
            for out_ch in 0..n_out {
                let grad_slice = grad_output.data.index_axis(Axis(2), out_ch);
                for in_ch in 0..n_in {
                    let input_slice = input.data.index_axis(Axis(2), in_ch);
                    let mut sum = T::zero();
                    for (g, x) in grad_slice.iter().zip(input_slice.iter()) {
                        sum += (g * x.conj()).re;
                    }
                    param_grad[[out_ch, in_ch]] += sum;
                }
            }
        }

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
        let param = view2(&self.param, "Gain")?;
        let (n_out, n_in) = param.dim();
        let n_bins = self.n_bins();
        if out.dim() != (n_bins, n_out, n_in) {
            *out = Array3::zeros((n_bins, n_out, n_in));
        }
        if n_in > 0
            && n_out > 0
            && let (Some(slice), Some(p_slice)) = (out.as_slice_mut(), param.as_slice())
        {
            for bin_block in slice.chunks_exact_mut(n_out * n_in) {
                for (dst, &p) in bin_block.iter_mut().zip(p_slice.iter()) {
                    *dst = Complex::new(p, T::zero());
                }
            }
        } else {
            for bin in 0..n_bins {
                for o in 0..n_out {
                    for i in 0..n_in {
                        out[[bin, o, i]] = Complex::new(param[[o, i]], T::zero());
                    }
                }
            }
        }
        Ok(true)
    }
}

impl<T: Scalar> TransferModule<T> for Gain<T> {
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
        let param = view2(&self.param, "Gain")?;
        let (n_out, n_in) = param.dim();
        let n_bins = contour.n_bins();
        let mut h = Array3::zeros((n_bins, n_out, n_in));
        for bin in 0..n_bins {
            for o in 0..n_out {
                for i in 0..n_in {
                    h[[bin, o, i]] = Complex::new(param[[o, i]], T::zero());
                }
            }
        }
        Ok(h)
    }
}

/// Parallel (per-channel) gain module: multiplies each channel by a scalar
/// frequency-independent gain.
#[derive(Debug, Clone)]
pub struct ParallelGain<T = f64> {
    /// FFT length.
    pub nfft: usize,
    /// Raw gain parameters, shape `(n_channels,)`.
    pub param: ArrayD<T>,
    /// Accumulated parameter gradients, same shape as `param`.
    pub param_grad: ArrayD<T>,
}

impl<T: Scalar> ParallelGain<T> {
    /// Create a new parallel gain module with zero-initialized parameters and
    /// gradients.
    ///
    /// # Errors
    ///
    /// Returns an error if `nfft` is zero.
    pub fn new(nfft: usize, n_channels: usize) -> Result<Self, AutodiffError> {
        if nfft == 0 {
            return Err(AutodiffError::Message(
                "ParallelGain: nfft must be greater than 0".to_string(),
            ));
        }
        if n_channels == 0 {
            return Err(AutodiffError::Message(
                "ParallelGain: n_channels must be greater than 0".to_string(),
            ));
        }
        Ok(Self {
            nfft,
            param: ArrayD::zeros(IxDyn(&[n_channels])),
            param_grad: ArrayD::zeros(IxDyn(&[n_channels])),
        })
    }

    fn n_bins(&self) -> usize {
        self.nfft / 2 + 1
    }
}

impl<T: Scalar> DiffModule<T> for ParallelGain<T> {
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
        let param = view1(&self.param, "ParallelGain")?;
        let input_shape = input.data.shape();
        let [_, n_bins, n_channels, ..] = *input_shape else {
            return Err(AutodiffError::Message(format!(
                "ParallelGain::forward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        };
        if n_bins != self.n_bins() {
            return Err(AutodiffError::Message(format!(
                "ParallelGain::forward: expected {} frequency bins, got {}",
                self.n_bins(),
                n_bins
            )));
        }
        if n_channels != param.len() {
            return Err(AutodiffError::Message(format!(
                "ParallelGain::forward: expected {} channels, got {}",
                param.len(),
                n_channels
            )));
        }

        ensure_buffer(out, input_shape);
        if input_shape.len() == 3
            && n_channels > 0
            && let Some(in_slice) = input.data.as_slice()
            && let Some(out_slice) = out.data.as_slice_mut()
            && let Some(p_slice) = param.as_slice()
        {
            for (in_frame, out_frame) in in_slice
                .chunks_exact(n_channels)
                .zip(out_slice.chunks_exact_mut(n_channels))
            {
                for ((dst, &x), &p) in out_frame
                    .iter_mut()
                    .zip(in_frame.iter())
                    .zip(p_slice.iter())
                {
                    *dst = x * p;
                }
            }
            return Ok(());
        }

        for ch in 0..n_channels {
            let h = Complex::new(param[ch], T::zero());
            let in_slice = input.data.index_axis(Axis(2), ch);
            let mut out_slice = out.data.index_axis_mut(Axis(2), ch);
            for (dst, &src) in out_slice.iter_mut().zip(in_slice.iter()) {
                *dst = src * h;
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
        let param = view1(&self.param, "ParallelGain")?;
        let input_shape = input.data.shape();
        let n_channels = param.len();

        ensure_buffer(grad_input_out, input_shape);
        if input_shape.len() == 3
            && n_channels > 0
            && let Some(grad_slice) = grad_output.data.as_slice()
            && let Some(out_slice) = grad_input_out.data.as_slice_mut()
            && let Some(p_slice) = param.as_slice()
        {
            for (g_frame, out_frame) in grad_slice
                .chunks_exact(n_channels)
                .zip(out_slice.chunks_exact_mut(n_channels))
            {
                for ((dst, &g), &p) in out_frame.iter_mut().zip(g_frame.iter()).zip(p_slice.iter())
                {
                    *dst = g * p;
                }
            }
            return Ok(());
        }

        for ch in 0..n_channels {
            let h = param[ch];
            let grad_slice = grad_output.data.index_axis(Axis(2), ch);
            let mut input_grad_slice = grad_input_out.data.index_axis_mut(Axis(2), ch);
            for (destination, &gradient) in input_grad_slice.iter_mut().zip(grad_slice.iter()) {
                *destination = gradient * h;
            }
        }
        Ok(())
    }

    fn backward_params_only(
        &mut self,
        input: &DiffTensor<T>,
        _output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        let n_bins_expected = self.n_bins();
        let param_shape = self.param.shape();
        if param_shape.len() != 1 {
            return Err(AutodiffError::Message(format!(
                "ParallelGain::backward: expected 1-D parameter tensor, got shape {:?}",
                param_shape
            )));
        }
        let n_channels_stored = param_shape[0];
        let mut param_grad = view1_mut(&mut self.param_grad, "ParallelGain")?;
        if param_grad.len() != n_channels_stored {
            return Err(AutodiffError::Message(format!(
                "ParallelGain::backward: parameter gradient length {} does not match parameter length {}",
                param_grad.len(),
                n_channels_stored
            )));
        }

        let input_shape = input.data.shape();
        let grad_shape = grad_output.data.shape();
        if input_shape != grad_shape {
            return Err(AutodiffError::Message(format!(
                "ParallelGain::backward: input shape {:?} does not match grad_output shape {:?}",
                input_shape, grad_shape
            )));
        }
        if input_shape.len() < 3 {
            return Err(AutodiffError::Message(format!(
                "ParallelGain::backward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        }
        let n_bins = input_shape[1];
        let n_channels = input_shape[2];
        if n_bins != n_bins_expected {
            return Err(AutodiffError::Message(format!(
                "ParallelGain::backward: expected {} frequency bins, got {}",
                n_bins_expected, n_bins
            )));
        }
        if n_channels != n_channels_stored {
            return Err(AutodiffError::Message(format!(
                "ParallelGain::backward: expected {} channels, got {}",
                n_channels_stored, n_channels
            )));
        }

        if input_shape.len() == 3
            && n_channels > 0
            && let Some(in_slice) = input.data.as_slice()
            && let Some(grad_slice) = grad_output.data.as_slice()
            && let Some(pg_slice) = param_grad.as_slice_mut()
        {
            for (g_frame, x_frame) in grad_slice
                .chunks_exact(n_channels)
                .zip(in_slice.chunks_exact(n_channels))
            {
                for ((dst, &g), &x) in pg_slice.iter_mut().zip(g_frame.iter()).zip(x_frame.iter()) {
                    *dst += (g * x.conj()).re;
                }
            }
            return Ok(());
        }

        for ch in 0..n_channels {
            let grad_slice = grad_output.data.index_axis(Axis(2), ch);
            let input_slice = input.data.index_axis(Axis(2), ch);
            param_grad[ch] += grad_slice
                .iter()
                .zip(input_slice.iter())
                .map(|(gradient, sample)| *gradient * sample.conj())
                .sum::<Complex<T>>()
                .re;
        }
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
        let param = view1(&self.param, "ParallelGain")?;
        let n_ch = param.len();
        let n_bins = self.n_bins();
        if out.dim() == (n_bins, n_ch, n_ch) {
            out.fill(Complex::new(T::zero(), T::zero()));
        } else {
            *out = Array3::zeros((n_bins, n_ch, n_ch));
        }
        for bin in 0..n_bins {
            for ch in 0..n_ch {
                out[[bin, ch, ch]] = Complex::new(param[ch], T::zero());
            }
        }
        Ok(true)
    }
}

impl<T: Scalar> TransferModule<T> for ParallelGain<T> {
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
        let param = view1(&self.param, "ParallelGain")?;
        let n_ch = param.len();
        let n_bins = contour.n_bins();
        let mut h = Array3::zeros((n_bins, n_ch, n_ch));
        for bin in 0..n_bins {
            for ch in 0..n_ch {
                h[[bin, ch, ch]] = Complex::new(param[ch], T::zero());
            }
        }
        Ok(h)
    }
}

/// Element-wise magnitude module.
///
/// Forward returns `|x|` (real non-negative). Backward propagates through
/// complex values as `grad_input = grad_output * x / |x|` for `|x| > 0`, and
/// zero otherwise.
#[derive(Debug, Clone)]
pub struct Magnitude {
    /// FFT length.
    pub nfft: usize,
    /// Number of channels.
    pub n_channels: usize,
}

impl Magnitude {
    /// Fallible constructor for a magnitude module.
    ///
    /// # Errors
    ///
    /// Returns an error if `nfft == 0` or `n_channels == 0`.
    pub fn try_new(nfft: usize, n_channels: usize) -> Result<Self, AutodiffError> {
        if nfft == 0 {
            return Err(AutodiffError::Message(
                "Magnitude: nfft must be greater than 0".to_string(),
            ));
        }
        if n_channels == 0 {
            return Err(AutodiffError::Message(
                "Magnitude: n_channels must be greater than 0".to_string(),
            ));
        }
        Ok(Self { nfft, n_channels })
    }

    /// Create a new magnitude module.
    ///
    /// # Panics
    ///
    /// Panics if the FFT size or channel count is zero.
    #[must_use]
    pub const fn new(nfft: usize, n_channels: usize) -> Self {
        assert!(nfft > 0, "Magnitude: nfft must be greater than 0");
        assert!(
            n_channels > 0,
            "Magnitude: n_channels must be greater than 0"
        );
        Self { nfft, n_channels }
    }

    fn n_bins(&self) -> usize {
        self.nfft / 2 + 1
    }
}

impl<T: Scalar> DiffModule<T> for Magnitude {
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
                "Magnitude::forward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        }
        let n_bins = input_shape[1];
        let n_channels = input_shape[2];
        if n_bins != self.n_bins() {
            return Err(AutodiffError::Message(format!(
                "Magnitude::forward: expected {} frequency bins, got {}",
                self.n_bins(),
                n_bins
            )));
        }
        if n_channels != self.n_channels {
            return Err(AutodiffError::Message(format!(
                "Magnitude::forward: expected {} channels, got {}",
                self.n_channels, n_channels
            )));
        }

        ensure_buffer(out, input_shape);
        for (dst, &x) in out.data.iter_mut().zip(input.data.iter()) {
            let norm = x.norm();
            *dst = if norm > T::zero() {
                Complex::new(norm, T::zero())
            } else {
                Complex::new(T::zero(), T::zero())
            };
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
        _output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
        grad_input_out: &mut DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        let input_shape = input.data.shape();
        let grad_shape = grad_output.data.shape();
        if input_shape != grad_shape {
            return Err(AutodiffError::Message(format!(
                "Magnitude::backward: input shape {:?} does not match grad_output shape {:?}",
                input_shape, grad_shape
            )));
        }
        if input_shape.len() < 3 {
            return Err(AutodiffError::Message(format!(
                "Magnitude::backward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        }
        if input_shape[1] != self.n_bins() {
            return Err(AutodiffError::Message(format!(
                "Magnitude::backward: expected {} frequency bins, got {}",
                self.n_bins(),
                input_shape[1]
            )));
        }
        if input_shape[2] != self.n_channels {
            return Err(AutodiffError::Message(format!(
                "Magnitude::backward: expected {} channels, got {}",
                self.n_channels, input_shape[2]
            )));
        }

        ensure_buffer(grad_input_out, input_shape);
        for ((dst, &x), &g) in grad_input_out
            .data
            .iter_mut()
            .zip(input.data.iter())
            .zip(grad_output.data.iter())
        {
            let norm = x.norm();
            *dst = if norm > T::zero() {
                (x / norm) * g.re
            } else {
                Complex::new(T::zero(), T::zero())
            };
        }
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
                "Magnitude::backward: input shape {:?} does not match grad_output shape {:?}",
                input_shape, grad_shape
            )));
        }
        if input_shape.len() < 3 {
            return Err(AutodiffError::Message(format!(
                "Magnitude::backward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        }
        if input_shape[1] != self.n_bins() {
            return Err(AutodiffError::Message(format!(
                "Magnitude::backward: expected {} frequency bins, got {}",
                self.n_bins(),
                input_shape[1]
            )));
        }
        if input_shape[2] != self.n_channels {
            return Err(AutodiffError::Message(format!(
                "Magnitude::backward: expected {} channels, got {}",
                self.n_channels, input_shape[2]
            )));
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
        self.n_bins()
    }

    fn parameters(&self) -> Vec<&ArrayD<T>> {
        vec![]
    }

    fn parameters_mut(&mut self) -> Vec<&mut ArrayD<T>> {
        vec![]
    }

    fn gradients(&self) -> Vec<&ArrayD<T>> {
        vec![]
    }

    fn zero_grad(&mut self) {}

    fn fold_parameters(&self, _visitor: &mut dyn FnMut(&ArrayD<T>)) {}
}
