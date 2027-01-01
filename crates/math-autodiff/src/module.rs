use ndarray::{Array3, ArrayD, IxDyn};
use num_complex::Complex;
use num_traits::Zero;

use crate::error::AutodiffError;
use crate::tensor::DiffTensor;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// Initial FNV-1a hash state for cache-validation fingerprints.
///
/// Fingerprints only guard internal caches against stale reuse; they are not
/// cryptographic hashes and must not be used where collision resistance
/// matters.
#[inline]
pub(crate) const fn fnv1a_init() -> u64 {
    FNV_OFFSET_BASIS
}

/// Fold one `u64` into a 64-bit cache-validation fingerprint with full bit avalanche.
///
/// Unlike byte-wise FNV-1a applied to a full `u64` (where bit 63 — the IEEE-754 `f64`
/// sign bit — cannot propagate downward and cancels deterministically on any even
/// number of sign flips), rotating and mixing with a `SplitMix64` multiplier avalanches
/// all 64 bits including the sign bit.
#[inline]
pub(crate) fn fnv1a_step(hash: u64, value: u64) -> u64 {
    let mut x = hash.rotate_left(13) ^ value.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^ (x >> 27)
}

/// Cast an `f64` constant to generic float code. Infallible for `f32`/`f64`,
/// the only types modules are implemented for.
#[inline]
pub(crate) fn fconst<T: num_traits::Float>(x: f64) -> T {
    T::from(x).unwrap_or_else(T::zero)
}

/// Cast a generic scalar to `f64` for cross-crate calls. Infallible for
/// `f32`/`f64`, the only types modules are implemented for.
#[inline]
pub(crate) fn to_f64<T: num_traits::ToPrimitive + Copy>(x: T) -> f64 {
    x.to_f64().unwrap_or(0.0)
}

/// Bit representation for cache-validation fingerprints over generic floats.
pub trait HashBits: Copy {
    /// Return the value's bit pattern widened to `u64`.
    fn hash_bits(self) -> u64;
}

impl HashBits for f32 {
    #[inline]
    fn hash_bits(self) -> u64 {
        // Canonicalize -0.0 to +0.0 so equivalent zeroes hash identically.
        let canonical = if self == 0.0 { 0.0 } else { self };
        u64::from(canonical.to_bits())
    }
}

impl HashBits for f64 {
    #[inline]
    fn hash_bits(self) -> u64 {
        let canonical = if self == 0.0 { 0.0 } else { self };
        canonical.to_bits()
    }
}

/// Combined bound for differentiable-module scalar types: float arithmetic,
/// in-place ops, and fingerprint hashing. Implemented for `f32`/`f64`.
pub trait Scalar:
    num_traits::Float
    + num_traits::NumAssign
    + HashBits
    + std::iter::Sum
    + std::fmt::Display
    + std::fmt::Debug
{
}

impl<
    T: num_traits::Float
        + num_traits::NumAssign
        + HashBits
        + std::iter::Sum
        + std::fmt::Display
        + std::fmt::Debug,
> Scalar for T
{
}

/// Resize `tensor` to `shape` (zeroed) when its shape differs, otherwise zero
/// it in place. Used by `*_into` overrides to reuse caller-provided buffers.
pub(crate) fn reset_buffer<T>(tensor: &mut DiffTensor<T>, shape: &[usize])
where
    T: Clone + num_traits::Num,
{
    if tensor.data.shape() == shape {
        tensor.data.fill(Complex::zero());
    } else {
        tensor.data = ArrayD::from_elem(IxDyn(shape), Complex::zero());
    }
}

/// Resize `tensor` to `input_shape` with `axis` replaced by `axis_len` (zeroed),
/// reusing the allocation with zero heap allocations when the shape already matches.
pub(crate) fn reset_buffer_with_axis<T>(
    tensor: &mut DiffTensor<T>,
    input_shape: &[usize],
    axis: usize,
    axis_len: usize,
) where
    T: Clone + num_traits::Num,
{
    let cur = tensor.data.shape();
    let matches = cur.len() == input_shape.len()
        && cur
            .iter()
            .enumerate()
            .all(|(i, &d)| d == if i == axis { axis_len } else { input_shape[i] });
    if matches && tensor.data.is_standard_layout() {
        tensor.data.fill(Complex::zero());
    } else {
        let mut shape = input_shape.to_vec();
        shape[axis] = axis_len;
        tensor.data = ArrayD::from_elem(IxDyn(&shape), Complex::zero());
    }
}

/// Ensure `tensor` has `input_shape` with `axis` replaced by `axis_len` in standard layout,
/// reusing existing storage without zero-filling when the caller overwrites every element.
pub(crate) fn ensure_buffer_with_axis<T>(
    tensor: &mut DiffTensor<T>,
    input_shape: &[usize],
    axis: usize,
    axis_len: usize,
) where
    T: Clone + num_traits::Num,
{
    let cur = tensor.data.shape();
    let matches = cur.len() == input_shape.len()
        && cur
            .iter()
            .enumerate()
            .all(|(i, &d)| d == if i == axis { axis_len } else { input_shape[i] });
    if !(matches && tensor.data.is_standard_layout()) {
        let mut shape = input_shape.to_vec();
        shape[axis] = axis_len;
        tensor.data = ArrayD::from_elem(IxDyn(&shape), Complex::zero());
    }
}

/// Ensure `tensor` has exact `shape` in standard layout without reallocating when it matches.
pub(crate) fn ensure_buffer<T>(tensor: &mut DiffTensor<T>, shape: &[usize])
where
    T: Clone + num_traits::Num,
{
    if !(tensor.data.shape() == shape && tensor.data.is_standard_layout()) {
        tensor.data = ArrayD::from_elem(IxDyn(shape), Complex::zero());
    }
}

/// Copy `src` into `dst` without heap allocation when `dst` already has the same shape.
pub(crate) fn copy_tensor_into<T>(src: &DiffTensor<T>, dst: &mut DiffTensor<T>)
where
    T: Clone + num_traits::Num,
{
    if dst.data.shape() == src.data.shape() {
        dst.data.assign(&src.data);
    } else {
        dst.data.clone_from(&src.data);
    }
}

pub(crate) fn validate_spectral_gradient_shape(
    name: &str,
    input_shape: &[usize],
    grad_shape: &[usize],
    output_channels: usize,
) -> Result<(), AutodiffError> {
    if input_shape.len() < 3 || grad_shape.len() != input_shape.len() {
        return Err(AutodiffError::Message(format!(
            "{name}: input and grad_output must have the same rank of at least 3, got {input_shape:?} and {grad_shape:?}"
        )));
    }
    if grad_shape[2] != output_channels {
        return Err(AutodiffError::Message(format!(
            "{name}: expected {output_channels} output channels, got {}",
            grad_shape[2]
        )));
    }
    for axis in 0..input_shape.len() {
        if axis != 2 && input_shape[axis] != grad_shape[axis] {
            return Err(AutodiffError::Message(format!(
                "{name}: input shape {input_shape:?} and grad_output shape {grad_shape:?} differ at axis {axis}"
            )));
        }
    }
    Ok(())
}

/// A differentiable frequency-domain audio module.
pub trait DiffModule<T> {
    /// Forward pass: compute output spectrum from input spectrum.
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying operation fails (for example, an FFT
    /// processing error).
    fn forward(&self, input: &DiffTensor<T>) -> Result<DiffTensor<T>, AutodiffError>;

    /// Accumulate gradients of the loss w.r.t. this module's parameters.
    /// `grad_output` is dLoss/dOutput.
    /// Returns dLoss/dInput.
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying operation fails (for example, an FFT
    /// processing error).
    fn backward(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<DiffTensor<T>, AutodiffError>;

    /// Forward pass writing into a caller-provided buffer.
    ///
    /// `out` is resized (and zeroed) when its shape is wrong, so hot loops can
    /// reuse one allocation across calls. The default implementation allocates
    /// via [`forward`](Self::forward); override to reuse `out`'s storage.
    ///
    /// # Errors
    ///
    /// Same conditions as [`forward`](Self::forward).
    fn forward_into(
        &self,
        input: &DiffTensor<T>,
        out: &mut DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        *out = self.forward(input)?;
        Ok(())
    }

    /// Backward pass writing dLoss/dInput into a caller-provided buffer.
    ///
    /// `grad_input_out` is resized (and zeroed) when its shape is wrong, so
    /// hot loops can reuse one allocation across calls. The default
    /// implementation allocates via [`backward`](Self::backward); override to
    /// reuse `grad_input_out`'s storage.
    ///
    /// # Errors
    ///
    /// Same conditions as [`backward`](Self::backward).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors backward plus the out-buffer"
    )]
    fn backward_into(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
        grad_input_out: &mut DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        *grad_input_out = self.backward(input, output, grad_output)?;
        Ok(())
    }

    /// Backward pass that only accumulates parameter gradients.
    ///
    /// Equivalent to [`backward`](Self::backward) except the dLoss/dInput
    /// tensor is neither computed nor returned, for callers that provably
    /// discard it. The default implementation calls `backward` and drops the
    /// result; override to skip the `grad_input` computation.
    ///
    /// # Errors
    ///
    /// Same conditions as [`backward`](Self::backward).
    fn backward_params_only(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        let _ = self.backward(input, output, grad_output)?;
        Ok(())
    }

    /// Number of input channels expected by this module.
    fn input_channels(&self) -> usize;

    /// Number of output channels produced by this module.
    fn output_channels(&self) -> usize;

    /// Number of FFT frequency bins (`nfft/2+1`).
    fn n_bins(&self) -> usize;

    /// Return references to this module's parameter tensors.
    fn parameters(&self) -> Vec<&ArrayD<T>>;

    /// Return mutable references to this module's parameter tensors.
    fn parameters_mut(&mut self) -> Vec<&mut ArrayD<T>>;

    /// Return references to this module's accumulated parameter gradients.
    fn gradients(&self) -> Vec<&ArrayD<T>>;

    /// Zero all accumulated parameter gradients.
    fn zero_grad(&mut self);

    /// Visit every parameter tensor of this module without heap allocation.
    ///
    /// Built-in modules override this to avoid constructing a temporary `Vec`
    /// when computing cache fingerprints. The default implementation falls back
    /// to [`parameters`](Self::parameters).
    fn fold_parameters(&self, visitor: &mut dyn FnMut(&ArrayD<T>)) {
        for p in self.parameters() {
            visitor(p);
        }
    }

    /// Return `true` if this module owns at least one parameter tensor.
    fn has_parameters(&self) -> bool {
        let mut any = false;
        self.fold_parameters(&mut |_| any = true);
        any
    }

    /// Write this module's `(n_bins, output_channels, input_channels)` complex
    /// transfer matrix directly into `out` if the module is an LTI operator.
    ///
    /// Returns `Ok(true)` if `out` was populated directly, or `Ok(false)` to
    /// indicate that callers should fall back to probing `forward` with an
    /// identity spectrum.
    ///
    /// # Errors
    ///
    /// Returns an error if the module's internal parameters are invalid or
    /// non-finite.
    fn transfer_response_into(&self, _out: &mut Array3<Complex<T>>) -> Result<bool, AutodiffError> {
        Ok(false)
    }
}

/// Fold all parameter tensors of `module` into an existing FNV-1a fingerprint
/// without allocating a `Vec`.
pub(crate) fn fold_module_param_fingerprint<T: Scalar>(
    module: &dyn DiffModule<T>,
    mut hash: u64,
) -> u64 {
    module.fold_parameters(&mut |parameter| {
        for &dim in parameter.shape() {
            hash = fnv1a_step(hash, dim as u64);
        }
        if let Some(slice) = parameter.as_slice() {
            for &value in slice {
                hash = fnv1a_step(hash, value.hash_bits());
            }
        } else {
            for &value in parameter {
                hash = fnv1a_step(hash, value.hash_bits());
            }
        }
    });
    hash
}
