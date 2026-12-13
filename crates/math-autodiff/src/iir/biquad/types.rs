use ndarray::{Array4, Array5};
use num_complex::Complex;

/// Cached coefficient set for a [`Biquad`] module (computed in `f64`).
#[derive(Debug, Clone)]
pub(super) struct BiquadCoeffCache {
    pub(super) b: Array4<Complex<f64>>,
    pub(super) a: Array4<Complex<f64>>,
    pub(super) db_dparam: Array5<f64>,
    pub(super) da_dparam: Array5<f64>,
}

/// Cached coefficient set for a [`ParallelBiquad`] module (computed in `f64`).
#[derive(Debug, Clone)]
pub(super) struct ParallelBiquadCoeffCache {
    pub(super) b: Array4<Complex<f64>>,
    pub(super) a: Array4<Complex<f64>>,
    pub(super) db_dparam: Array4<f64>,
    pub(super) da_dparam: Array4<f64>,
}
