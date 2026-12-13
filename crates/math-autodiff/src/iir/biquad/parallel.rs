use crate::error::AutodiffError;
use crate::module::Scalar;
use ndarray::{ArrayD, ArrayView3, ArrayViewMut3};

pub(super) fn parallel_biquad_param_view<T: Scalar>(
    param: &ArrayD<T>,
    expected_sections: usize,
    expected_params: usize,
) -> Result<ArrayView3<'_, T>, AutodiffError> {
    let shape = param.shape();
    if shape.len() != 3 {
        return Err(AutodiffError::Message(format!(
            "ParallelBiquad: expected 3-D parameter tensor, got shape {:?}",
            shape
        )));
    }
    if shape[0] != expected_sections || shape[1] != expected_params {
        return Err(AutodiffError::Message(format!(
            "ParallelBiquad: expected param shape ({}, {}, N), got {:?}",
            expected_sections, expected_params, shape
        )));
    }
    if shape[2] == 0 {
        return Err(AutodiffError::Message(
            "ParallelBiquad: channel count must be greater than 0".to_string(),
        ));
    }
    let (n_sections, n_params, n_channels) = (shape[0], shape[1], shape[2]);
    param
        .view()
        .into_shape_with_order((n_sections, n_params, n_channels))
        .map_err(|e| {
            AutodiffError::Message(format!("ParallelBiquad: failed to reshape param: {e}"))
        })
}

pub(super) fn parallel_biquad_param_grad_view_mut<'a, T: Scalar>(
    param_grad: &'a mut ArrayD<T>,
    expected_shape: &[usize],
) -> Result<ArrayViewMut3<'a, T>, AutodiffError> {
    let shape = param_grad.shape();
    if shape != expected_shape {
        return Err(AutodiffError::Message(format!(
            "ParallelBiquad: expected param_grad shape {:?}, got {:?}",
            expected_shape, shape
        )));
    }
    let (n_sections, n_params, n_channels) = (shape[0], shape[1], shape[2]);
    param_grad
        .view_mut()
        .into_shape_with_order((n_sections, n_params, n_channels))
        .map_err(|e| {
            AutodiffError::Message(format!("ParallelBiquad: failed to reshape param_grad: {e}"))
        })
}
