//! Differentiable State Variable Filter (SVF) mapped to a single SOS section.

#![allow(
    clippy::cast_precision_loss,
    reason = "nfft is an audio buffer length that fits exactly in f64 for practical values"
)]
#![allow(
    non_snake_case,
    reason = "`R` is the damping coefficient naming used in the task brief and SVF literature"
)]
#![allow(
    clippy::similar_names,
    reason = "coefficient derivative names are intentionally paired (db_dparam/da_dparam, dl_db/dl_da)"
)]
#![allow(
    clippy::type_complexity,
    reason = "SOS coefficient Jacobians are inherently multi-dimensional"
)]
#![allow(
    clippy::uninlined_format_args,
    reason = "format strings are clearer with explicit arguments in error messages"
)]

use ndarray::{Array3, Array5, ArrayD, IxDyn};
use num_complex::Complex;
use std::cell::RefCell;
use std::f64::consts::PI;

use crate::dual::Dual;
use crate::error::AutodiffError;
use crate::iir::response::BasisCache;
use crate::iir::sos_filter::SosFilter;
use crate::module::{DiffModule, Scalar, fconst, to_f64, validate_spectral_gradient_shape};
use crate::tensor::DiffTensor;
use crate::transfer::{TransferModule, ZContour};

/// SVF filter type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SvfType {
    Lowpass,
    Highpass,
    Bandpass,
    Notch,
    Peak,
    Lowshelf,
    Highshelf,
    Allpass,
}

impl SvfType {
    /// Number of physical parameters for this filter type.
    #[must_use]
    pub const fn n_params(self) -> usize {
        match self {
            Self::Peak | Self::Lowshelf | Self::Highshelf => 3,
            _ => 2,
        }
    }
}

/// Coefficients and their physical parameter derivatives for a single
/// SVF-mapped biquad section.
#[derive(Debug, Clone, Copy)]
struct SvfCoeffs<T> {
    b: [T; 3],
    a: [T; 3],
    /// `db_dparam[tap][param]` w.r.t. physical parameters (`fc`/`R`/`gain_db`).
    db_dparam: [[T; 3]; 3],
    /// `da_dparam[tap][param]` w.r.t. physical parameters.
    da_dparam: [[T; 3]; 3],
}

impl<T: Scalar> SvfCoeffs<T> {
    fn zeros() -> Self {
        Self {
            b: [T::zero(); 3],
            a: [T::zero(); 3],
            db_dparam: [[T::zero(); 3]; 3],
            da_dparam: [[T::zero(); 3]; 3],
        }
    }
}

/// Compute normalized biquad coefficients `(b, a)` in `f64` forward-mode
/// dual arithmetic so a single evaluation produces both the exact SVF transfer
/// coefficients and their analytical partial derivatives w.r.t. `(fc, R, gain_db)`
/// without `f32` cancellation in `1 + k*g + g^2` or `-2 + 2*g^2`.
fn svf_coefficients_dual<T: Scalar, const P: usize>(
    fc: Dual<f64, P>,
    R: Dual<f64, P>,
    gain_db: Dual<f64, P>,
    fs: T,
    filter_type: SvfType,
) -> ([Dual<f64, P>; 3], [Dual<f64, P>; 3]) {
    let fs_f = to_f64(fs);
    let eps_sqrt = to_f64(T::epsilon()).sqrt();
    let fc_min = 1.0_f64.max(fs_f * 0.5 * eps_sqrt * 3.0);
    let fc_max = fs_f * 0.499;
    let k_min = 1e-6_f64.max(eps_sqrt);

    let fc = fc.clamp(fc_min, fc_max);
    let k = R.max_const(k_min);
    let g = fc.scale(PI / fs_f).tan();
    let a = Dual::exp_base(10.0, gain_db.scale(1.0 / 40.0));

    let one = Dual::one();
    let zero = Dual::zero();
    let two = Dual::from_f64(2.0);
    let neg_two = Dual::from_f64(-2.0);

    let g2 = g * g;
    let hp = [one, neg_two, one];
    let bp = [g, zero, -g];
    let lp = [g2, g2 * two, g2];

    let a0 = one + k * g + g2;
    let a1_un = neg_two + g2 * two;
    let a2_un = one - k * g + g2;

    let (b_un, denom_un): ([Dual<f64, P>; 3], [Dual<f64, P>; 3]) = match filter_type {
        SvfType::Lowpass => (lp, [a0, a1_un, a2_un]),
        SvfType::Highpass => (hp, [a0, a1_un, a2_un]),
        SvfType::Bandpass => (bp, [a0, a1_un, a2_un]),
        SvfType::Notch => (
            [hp[0] + lp[0], hp[1] + lp[1], hp[2] + lp[2]],
            [a0, a1_un, a2_un],
        ),
        SvfType::Allpass => (
            [
                hp[0] - k * bp[0] + lp[0],
                hp[1] - k * bp[1] + lp[1],
                hp[2] - k * bp[2] + lp[2],
            ],
            [a0, a1_un, a2_un],
        ),
        SvfType::Peak => {
            let k_peak = k / a;
            let mix_bp = k * a;
            let b = [
                hp[0] + mix_bp * bp[0] + lp[0],
                hp[1] + mix_bp * bp[1] + lp[1],
                hp[2] + mix_bp * bp[2] + lp[2],
            ];
            let a0_peak = one + k_peak * g + g2;
            let a1_peak = neg_two + g2 * two;
            let a2_peak = one - k_peak * g + g2;
            (b, [a0_peak, a1_peak, a2_peak])
        }
        SvfType::Lowshelf => {
            let g_prime = g / a.sqrt();
            let gp2 = g_prime * g_prime;
            let a2 = a * a;
            let hp_p = [one, neg_two, one];
            let bp_p = [g_prime, zero, -g_prime];
            let lp_p = [gp2, gp2 * two, gp2];
            let mix_bp = k * a;
            let b = [
                hp_p[0] + mix_bp * bp_p[0] + a2 * lp_p[0],
                hp_p[1] + mix_bp * bp_p[1] + a2 * lp_p[1],
                hp_p[2] + mix_bp * bp_p[2] + a2 * lp_p[2],
            ];
            let a0_s = one + k * g_prime + gp2;
            let a1_s = neg_two + gp2 * two;
            let a2_s = one - k * g_prime + gp2;
            (b, [a0_s, a1_s, a2_s])
        }
        SvfType::Highshelf => {
            let g_prime = g * a.sqrt();
            let gp2 = g_prime * g_prime;
            let a2 = a * a;
            let hp_p = [one, neg_two, one];
            let bp_p = [g_prime, zero, -g_prime];
            let lp_p = [gp2, gp2 * two, gp2];
            let mix_bp = k * a;
            let b = [
                a2 * hp_p[0] + mix_bp * bp_p[0] + lp_p[0],
                a2 * hp_p[1] + mix_bp * bp_p[1] + lp_p[1],
                a2 * hp_p[2] + mix_bp * bp_p[2] + lp_p[2],
            ];
            let a0_s = one + k * g_prime + gp2;
            let a1_s = neg_two + gp2 * two;
            let a2_s = one - k * g_prime + gp2;
            (b, [a0_s, a1_s, a2_s])
        }
    };

    let norm = denom_un[0];
    (
        [b_un[0] / norm, b_un[1] / norm, b_un[2] / norm],
        [one, denom_un[1] / norm, denom_un[2] / norm],
    )
}

/// Primal-only SVF coefficients (zero-tangent `Dual<f64, 0>` specialization).
fn svf_coefficients<T: Scalar>(
    fc: T,
    R: T,
    gain_db: T,
    fs: T,
    filter_type: SvfType,
) -> ([T; 3], [T; 3]) {
    let (b_d, a_d) = svf_coefficients_dual::<T, 0>(
        Dual::constant(to_f64(fc)),
        Dual::constant(to_f64(R)),
        Dual::constant(to_f64(gain_db)),
        fs,
        filter_type,
    );
    (
        [
            fconst::<T>(b_d[0].val),
            fconst::<T>(b_d[1].val),
            fconst::<T>(b_d[2].val),
        ],
        [T::one(), fconst::<T>(a_d[1].val), fconst::<T>(a_d[2].val)],
    )
}

/// Compute coefficients and their exact analytical physical parameter
/// derivatives via forward-mode [`Dual`] arithmetic.
fn svf_coefficients_with_gradients<T: Scalar>(
    fc: T,
    R: T,
    gain_db: T,
    fs: T,
    filter_type: SvfType,
) -> SvfCoeffs<T> {
    let n_params = filter_type.n_params();
    let (b_d, a_d) = svf_coefficients_dual::<T, 3>(
        Dual::variable(to_f64(fc), 0),
        Dual::variable(to_f64(R), 1),
        if n_params >= 3 {
            Dual::variable(to_f64(gain_db), 2)
        } else {
            Dual::constant(to_f64(gain_db))
        },
        fs,
        filter_type,
    );

    let mut coeffs = SvfCoeffs::<T>::zeros();
    for tap in 0..3 {
        coeffs.b[tap] = fconst::<T>(b_d[tap].val);
        coeffs.a[tap] = fconst::<T>(a_d[tap].val);
        for p in 0..n_params {
            coeffs.db_dparam[tap][p] = fconst::<T>(b_d[tap].eps[p]);
            coeffs.da_dparam[tap][p] = fconst::<T>(a_d[tap].eps[p]);
        }
    }
    coeffs
}

/// Differentiable State Variable Filter mapped to a single SOS section.
#[derive(Debug, Clone)]
pub struct SvFilter<T = f64> {
    pub nfft: usize,
    pub fs: T,
    pub filter_type: SvfType,
    pub n_out: usize,
    pub n_in: usize,
    pub alias_decay_db: T,
    /// Physical parameters, shape `(1, P, N_out, N_in)` where `P` is 2 or 3.
    pub param: ArrayD<T>,
    /// Accumulated parameter gradients, same shape as `param`.
    pub param_grad: ArrayD<T>,
    inner: RefCell<SosFilter<T>>,
    work_db_dparam: Array5<T>,
    work_da_dparam: Array5<T>,
}

impl<T: BasisCache> SvFilter<T> {
    /// Create a new SVF filter module with trainable interior defaults and zero gradients.
    ///
    /// # Errors
    ///
    /// Returns an error if `nfft`, `n_out`, or `n_in` is zero, or if `fs` is not
    /// finite and positive.
    pub fn new(
        nfft: usize,
        fs: T,
        n_out: usize,
        n_in: usize,
        filter_type: SvfType,
        alias_decay_db: T,
    ) -> Result<Self, AutodiffError> {
        if nfft == 0 {
            return Err(AutodiffError::Message(
                "SvFilter: nfft must be greater than 0".to_string(),
            ));
        }
        if fs <= T::zero() || !fs.is_finite() {
            return Err(AutodiffError::Message(
                "SvFilter: fs must be finite and greater than 0".to_string(),
            ));
        }
        if fs * fconst::<T>(0.499) <= T::one() {
            return Err(AutodiffError::Message(
                "SvFilter: fs is too small for a valid cutoff interval".to_string(),
            ));
        }
        if n_out == 0 {
            return Err(AutodiffError::Message(
                "SvFilter: n_out must be greater than 0".to_string(),
            ));
        }
        if n_in == 0 {
            return Err(AutodiffError::Message(
                "SvFilter: n_in must be greater than 0".to_string(),
            ));
        }
        let n_params = filter_type.n_params();
        let mut param = ArrayD::zeros(IxDyn(&[1, n_params, n_out, n_in]));
        let default_fc =
            fconst::<T>(1000.0).min((T::one() + fs * fconst::<T>(0.499)) * fconst::<T>(0.5));
        for out_ch in 0..n_out {
            for in_ch in 0..n_in {
                param[[0, 0, out_ch, in_ch]] = default_fc;
                param[[0, 1, out_ch, in_ch]] = fconst::<T>(std::f64::consts::SQRT_2);
            }
        }
        let param_grad = ArrayD::zeros(IxDyn(&[1, n_params, n_out, n_in]));
        let inner = SosFilter::<T>::new(nfft, 1, n_out, n_in, alias_decay_db)?;

        Ok(Self {
            nfft,
            fs,
            filter_type,
            n_out,
            n_in,
            alias_decay_db,
            param,
            param_grad,
            inner: RefCell::new(inner),
            work_db_dparam: Array5::zeros((1, 3, n_params, n_out, n_in)),
            work_da_dparam: Array5::zeros((1, 3, n_params, n_out, n_in)),
        })
    }

    fn n_bins(&self) -> usize {
        self.nfft / 2 + 1
    }

    fn validate_state(&self, context: &str) -> Result<(), AutodiffError> {
        if self.nfft == 0 || self.n_out == 0 || self.n_in == 0 {
            return Err(AutodiffError::Message(format!(
                "{context}: nfft, n_out, and n_in must be greater than 0"
            )));
        }
        if self.fs <= T::zero() || !self.fs.is_finite() {
            return Err(AutodiffError::Message(format!(
                "{context}: fs must be finite and greater than 0, got {}",
                self.fs
            )));
        }
        if !self.alias_decay_db.is_finite() {
            return Err(AutodiffError::Message(format!(
                "{context}: alias_decay_db must be finite, got {}",
                self.alias_decay_db
            )));
        }
        let n_params = self.filter_type.n_params();
        if self.param.shape() != [1, n_params, self.n_out, self.n_in] {
            return Err(AutodiffError::Message(format!(
                "{context}: expected param shape [1, {n_params}, {}, {}], got {:?}",
                self.n_out,
                self.n_in,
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

    /// Return the normalized biquad coefficients `(b, a)` for the first
    /// input/output channel pair.
    ///
    /// This is a convenience accessor for tests and debugging; the module's
    /// `forward`/`backward` handle multi-channel tensors internally.
    #[must_use]
    pub fn coefficients(&self) -> ([T; 3], [T; 3]) {
        let fc = self.param[[0, 0, 0, 0]];
        let R = self.param[[0, 1, 0, 0]];
        let gain_db = if self.filter_type.n_params() > 2 {
            self.param[[0, 2, 0, 0]]
        } else {
            T::zero()
        };
        svf_coefficients(fc, R, gain_db, self.fs, self.filter_type)
    }

    fn sync_inner_coeffs(&self, inner: &mut SosFilter<T>) -> Result<(), AutodiffError> {
        let n_params = self.filter_type.n_params();
        let param_view = self
            .param
            .view()
            .into_shape_with_order((1, n_params, self.n_out, self.n_in))
            .map_err(|e| {
                AutodiffError::Message(format!("SvFilter: failed to reshape param: {e}"))
            })?;
        inner.alias_decay_db = self.alias_decay_db;
        for out_ch in 0..self.n_out {
            for in_ch in 0..self.n_in {
                let fc = param_view[[0, 0, out_ch, in_ch]];
                let R = param_view[[0, 1, out_ch, in_ch]];
                let gain_db = if n_params > 2 {
                    param_view[[0, 2, out_ch, in_ch]]
                } else {
                    T::zero()
                };
                let (b, a) = svf_coefficients(fc, R, gain_db, self.fs, self.filter_type);
                for tap in 0..3 {
                    inner.param[[0, tap, out_ch, in_ch]] = b[tap];
                    inner.param[[0, 3 + tap, out_ch, in_ch]] = a[tap];
                }
            }
        }
        Ok(())
    }

    fn sync_inner_coeffs_and_grads(&mut self) -> Result<(), AutodiffError> {
        let n_params = self.filter_type.n_params();
        let param_view = self
            .param
            .view()
            .into_shape_with_order((1, n_params, self.n_out, self.n_in))
            .map_err(|e| {
                AutodiffError::Message(format!("SvFilter: failed to reshape param: {e}"))
            })?;
        if self.work_db_dparam.dim() != (1, 3, n_params, self.n_out, self.n_in) {
            self.work_db_dparam = Array5::zeros((1, 3, n_params, self.n_out, self.n_in));
        }
        if self.work_da_dparam.dim() != (1, 3, n_params, self.n_out, self.n_in) {
            self.work_da_dparam = Array5::zeros((1, 3, n_params, self.n_out, self.n_in));
        }
        let mut inner = self.inner.borrow_mut();
        inner.alias_decay_db = self.alias_decay_db;
        inner.zero_grad();
        for out_ch in 0..self.n_out {
            for in_ch in 0..self.n_in {
                let fc = param_view[[0, 0, out_ch, in_ch]];
                let R = param_view[[0, 1, out_ch, in_ch]];
                let gain_db = if n_params > 2 {
                    param_view[[0, 2, out_ch, in_ch]]
                } else {
                    T::zero()
                };
                let coeffs =
                    svf_coefficients_with_gradients(fc, R, gain_db, self.fs, self.filter_type);
                for tap in 0..3 {
                    inner.param[[0, tap, out_ch, in_ch]] = coeffs.b[tap];
                    inner.param[[0, 3 + tap, out_ch, in_ch]] = coeffs.a[tap];
                    for p in 0..n_params {
                        self.work_db_dparam[[0, tap, p, out_ch, in_ch]] = coeffs.db_dparam[tap][p];
                        self.work_da_dparam[[0, tap, p, out_ch, in_ch]] = coeffs.da_dparam[tap][p];
                    }
                }
            }
        }
        Ok(())
    }

    fn map_inner_grads_to_param_grad(&mut self) -> Result<(), AutodiffError> {
        let n_params = self.filter_type.n_params();
        let inner = self.inner.borrow();
        let inner_grad = inner
            .param_grad
            .view()
            .into_shape_with_order((1, 6, self.n_out, self.n_in))
            .map_err(|e| {
                AutodiffError::Message(format!(
                    "SvFilter::backward: failed to reshape inner param_grad: {e}"
                ))
            })?;
        let mut param_grad = self
            .param_grad
            .view_mut()
            .into_shape_with_order((1, n_params, self.n_out, self.n_in))
            .map_err(|e| {
                AutodiffError::Message(format!(
                    "SvFilter::backward: failed to reshape param_grad: {e}"
                ))
            })?;

        for out_ch in 0..self.n_out {
            for in_ch in 0..self.n_in {
                for p in 0..n_params {
                    let mut accum = T::zero();
                    for tap in 0..3 {
                        let dl_db = inner_grad[[0, tap, out_ch, in_ch]];
                        let dl_da = inner_grad[[0, 3 + tap, out_ch, in_ch]];
                        accum += dl_db * self.work_db_dparam[[0, tap, p, out_ch, in_ch]];
                        accum += dl_da * self.work_da_dparam[[0, tap, p, out_ch, in_ch]];
                    }
                    param_grad[[0, p, out_ch, in_ch]] += accum;
                }
            }
        }
        Ok(())
    }
}

impl<T: BasisCache> DiffModule<T> for SvFilter<T> {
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
        self.validate_state("SvFilter::forward")?;
        let input_shape = input.data.shape();
        if input_shape.len() < 3 {
            return Err(AutodiffError::Message(format!(
                "SvFilter::forward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        }
        let n_bins = input_shape[1];
        let n_in = input_shape[2];
        if n_bins != self.n_bins() {
            return Err(AutodiffError::Message(format!(
                "SvFilter::forward: expected {} frequency bins, got {}",
                self.n_bins(),
                n_bins
            )));
        }
        if n_in != self.n_in {
            return Err(AutodiffError::Message(format!(
                "SvFilter::forward: expected {} input channels, got {}",
                self.n_in, n_in
            )));
        }

        let mut inner = self.inner.borrow_mut();
        self.sync_inner_coeffs(&mut inner)?;
        inner.forward_into(input, out)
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
        self.validate_state("SvFilter::backward")?;
        let input_shape = input.data.shape();
        let grad_shape = grad_output.data.shape();
        let output_shape = output.data.shape();
        validate_spectral_gradient_shape(
            "SvFilter::backward",
            input_shape,
            grad_shape,
            self.n_out,
        )?;
        if grad_shape != output_shape {
            return Err(AutodiffError::Message(format!(
                "SvFilter::backward: grad_output shape {:?} does not match output shape {:?}",
                grad_shape, output_shape
            )));
        }
        if input_shape.len() < 3 {
            return Err(AutodiffError::Message(format!(
                "SvFilter::backward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        }
        if input_shape[1] != self.n_bins() {
            return Err(AutodiffError::Message(format!(
                "SvFilter::backward: expected {} frequency bins, got {}",
                self.n_bins(),
                input_shape[1]
            )));
        }
        if input_shape[2] != self.n_in {
            return Err(AutodiffError::Message(format!(
                "SvFilter::backward: expected {} input channels, got {}",
                self.n_in, input_shape[2]
            )));
        }

        self.sync_inner_coeffs_and_grads()?;
        self.inner
            .borrow_mut()
            .backward_into(input, output, grad_output, grad_input_out)?;
        self.map_inner_grads_to_param_grad()
    }

    fn backward_params_only(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        self.validate_state("SvFilter::backward")?;
        let input_shape = input.data.shape();
        let grad_shape = grad_output.data.shape();
        let output_shape = output.data.shape();
        validate_spectral_gradient_shape(
            "SvFilter::backward",
            input_shape,
            grad_shape,
            self.n_out,
        )?;
        if grad_shape != output_shape {
            return Err(AutodiffError::Message(format!(
                "SvFilter::backward: grad_output shape {:?} does not match output shape {:?}",
                grad_shape, output_shape
            )));
        }
        if input_shape.len() < 3 {
            return Err(AutodiffError::Message(format!(
                "SvFilter::backward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        }
        if input_shape[1] != self.n_bins() {
            return Err(AutodiffError::Message(format!(
                "SvFilter::backward: expected {} frequency bins, got {}",
                self.n_bins(),
                input_shape[1]
            )));
        }
        if input_shape[2] != self.n_in {
            return Err(AutodiffError::Message(format!(
                "SvFilter::backward: expected {} input channels, got {}",
                self.n_in, input_shape[2]
            )));
        }

        self.sync_inner_coeffs_and_grads()?;
        self.inner
            .borrow_mut()
            .backward_params_only(input, output, grad_output)?;
        self.map_inner_grads_to_param_grad()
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
        self.inner.borrow_mut().zero_grad();
    }

    fn fold_parameters(&self, visitor: &mut dyn FnMut(&ArrayD<T>)) {
        visitor(&self.param);
    }

    fn transfer_response_into(&self, out: &mut Array3<Complex<T>>) -> Result<bool, AutodiffError> {
        self.validate_state("SvFilter::transfer_response_into")?;
        let mut inner = self.inner.borrow_mut();
        self.sync_inner_coeffs(&mut inner)?;
        inner.transfer_response_into(out)
    }
}

impl<T: BasisCache> TransferModule<T> for SvFilter<T> {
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
        self.validate_state("SvFilter::transfer_response")?;
        let mut inner = self.inner.borrow_mut();
        self.sync_inner_coeffs(&mut inner)?;
        inner.transfer_response(contour)
    }
}
