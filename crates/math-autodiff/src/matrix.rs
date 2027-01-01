//! Learnable frequency-domain matrix modules.

#![allow(
    clippy::cast_precision_loss,
    reason = "nfft is an audio buffer length that fits exactly in f64 for practical values"
)]
#![allow(
    clippy::uninlined_format_args,
    reason = "format strings are clearer with explicit arguments in error messages"
)]

use nalgebra::DMatrix;
use ndarray::{Array2, Array3, ArrayD, ArrayView2, ArrayViewMut2, Axis, IxDyn};
use num_complex::Complex;
use std::cell::RefCell;

use crate::error::AutodiffError;
use crate::module::{
    DiffModule, Scalar, fconst, fnv1a_init, fnv1a_step, reset_buffer, reset_buffer_with_axis,
    to_f64, validate_spectral_gradient_shape,
};
use crate::tensor::DiffTensor;
use crate::transfer::{TransferModule, ZContour};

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

fn ndarray2_to_dmatrix<T: Scalar + nalgebra::RealField>(mat: &Array2<T>) -> DMatrix<T> {
    let data: Vec<T> = mat.iter().copied().collect();
    DMatrix::from_row_slice(mat.nrows(), mat.ncols(), &data)
}

fn dmatrix_to_ndarray2<T: Scalar + nalgebra::RealField>(mat: &DMatrix<T>) -> Array2<T> {
    let mut out = Array2::zeros((mat.nrows(), mat.ncols()));
    for i in 0..mat.nrows() {
        for j in 0..mat.ncols() {
            out[[i, j]] = mat[(i, j)];
        }
    }
    out
}

fn matrix_exp_skew_view<T: Scalar + nalgebra::RealField>(raw: &ArrayView2<T>) -> Array2<T> {
    let skew = raw.to_owned() - raw.t();
    let dm = ndarray2_to_dmatrix(&skew);
    let exp = dm.exp();
    dmatrix_to_ndarray2(&exp)
}

/// Compute the matrix exponential of the skew-symmetric matrix `raw - raw.t()`.
///
/// The result is an orthogonal matrix.
#[must_use]
pub fn matrix_exp_skew<T: Scalar + nalgebra::RealField>(raw: &Array2<T>) -> Array2<T> {
    matrix_exp_skew_view(&raw.view())
}

/// Parameterization type for the `Matrix` module.
#[derive(Debug, Clone, Copy)]
pub enum MatrixType {
    /// Unconstrained real matrix.
    Dense,
    /// Orthogonal matrix parameterized as the exponential of a skew-symmetric
    /// matrix.
    Orthogonal,
}

/// Preallocated scratch buffers for zero-allocation steady-state `Matrix` forward/backward.
#[derive(Debug, Clone, Default)]
struct MatrixScratch<T> {
    cached_hash: u64,
    cached_shape: (usize, usize),
    cached_valid: bool,
    /// Cached real matrix `M` in row-major `(n_out, n_in)`.
    m_real: Vec<T>,
    /// Reusable `dl_dm` buffer in row-major `(n_out, n_in)`.
    dl_dm: Vec<T>,
    /// Reusable `f64` Padé(13) matrix-exponential scratch for `MatrixType::Orthogonal`.
    pade_dim: usize,
    pade_a: Vec<f64>,
    pade_a2: Vec<f64>,
    pade_a4: Vec<f64>,
    pade_a6: Vec<f64>,
    pade_u: Vec<f64>,
    pade_v: Vec<f64>,
    pade_num: Vec<f64>,
    pade_den: Vec<f64>,
    pade_tmp: Vec<f64>,
}

impl<T: Scalar> MatrixScratch<T> {
    fn ensure_pade(&mut self, dim: usize) {
        if self.pade_dim != dim {
            let len = dim * dim;
            self.pade_dim = dim;
            self.pade_a.resize(len, 0.0);
            self.pade_a2.resize(len, 0.0);
            self.pade_a4.resize(len, 0.0);
            self.pade_a6.resize(len, 0.0);
            self.pade_u.resize(len, 0.0);
            self.pade_v.resize(len, 0.0);
            self.pade_num.resize(len, 0.0);
            self.pade_den.resize(len, 0.0);
            self.pade_tmp.resize(len, 0.0);
        }
    }

    /// Compute `exp(self.pade_a)` of size `dim x dim` in place using Higham's
    /// scaling-and-squaring Padé(13) approximant, storing the result in `self.pade_num`
    /// with zero heap allocations once sized.
    #[allow(clippy::too_many_lines)]
    fn expm_in_place(&mut self, dim: usize) {
        const THETA_13: f64 = 5.371_920_351_148_152;
        const B: [f64; 14] = [
            64_764_752_532_480_000.0,
            32_382_376_266_240_000.0,
            7_771_770_303_897_600.0,
            1_187_353_796_428_800.0,
            129_060_195_264_000.0,
            10_559_470_521_600.0,
            670_442_572_800.0,
            33_522_128_640.0,
            1_323_241_920.0,
            40_840_800.0,
            960_960.0,
            16_380.0,
            182.0,
            1.0,
        ];

        let len = dim * dim;
        // Compute 1-norm (max column abs-sum) of pade_a.
        let mut norm1 = 0.0_f64;
        for col in 0..dim {
            let mut col_sum = 0.0_f64;
            for row_slice in self.pade_a.chunks_exact(dim).take(dim) {
                if let Some(&v) = row_slice.get(col) {
                    col_sum += v.abs();
                }
            }
            if col_sum > norm1 {
                norm1 = col_sum;
            }
        }

        let s = if norm1 > THETA_13 {
            let ratio = norm1 / THETA_13;
            let ceil_log2 = ratio.log2().ceil();
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let steps = ceil_log2.max(0.0) as u32;
            steps.min(60)
        } else {
            0
        };

        if s > 0 {
            let inv_scale = 2.0_f64.powi(-s.cast_signed());
            for val in self.pade_a.iter_mut().take(len) {
                *val *= inv_scale;
            }
        }

        // A2 = A * A, A4 = A2 * A2, A6 = A2 * A4
        mat_mul_flat(dim, &self.pade_a, &self.pade_a, &mut self.pade_a2);
        mat_mul_flat(dim, &self.pade_a2, &self.pade_a2, &mut self.pade_a4);
        mat_mul_flat(dim, &self.pade_a2, &self.pade_a4, &mut self.pade_a6);

        // tmp = b13*A6 + b11*A4 + b9*A2
        for (((dst, &a6), &a4), &a2) in self
            .pade_tmp
            .iter_mut()
            .zip(&self.pade_a6)
            .zip(&self.pade_a4)
            .zip(&self.pade_a2)
            .take(len)
        {
            *dst = B[13] * a6 + B[11] * a4 + B[9] * a2;
        }
        // u = A6 * tmp
        mat_mul_flat(dim, &self.pade_a6, &self.pade_tmp, &mut self.pade_u);
        // u += b7*A6 + b5*A4 + b3*A2 + b1*I
        for (((dst, &a6), &a4), &a2) in self
            .pade_u
            .iter_mut()
            .zip(&self.pade_a6)
            .zip(&self.pade_a4)
            .zip(&self.pade_a2)
            .take(len)
        {
            *dst += B[7] * a6 + B[5] * a4 + B[3] * a2;
        }
        for (d, row) in self.pade_u.chunks_exact_mut(dim).take(dim).enumerate() {
            if let Some(diag) = row.get_mut(d) {
                *diag += B[1];
            }
        }
        // tmp = A * u; copy into u
        mat_mul_flat(dim, &self.pade_a, &self.pade_u, &mut self.pade_tmp);
        for (dst, &src) in self.pade_u.iter_mut().zip(&self.pade_tmp).take(len) {
            *dst = src;
        }

        // tmp = b12*A6 + b10*A4 + b8*A2
        for (((dst, &a6), &a4), &a2) in self
            .pade_tmp
            .iter_mut()
            .zip(&self.pade_a6)
            .zip(&self.pade_a4)
            .zip(&self.pade_a2)
            .take(len)
        {
            *dst = B[12] * a6 + B[10] * a4 + B[8] * a2;
        }
        // v = A6 * tmp
        mat_mul_flat(dim, &self.pade_a6, &self.pade_tmp, &mut self.pade_v);
        // v += b6*A6 + b4*A4 + b2*A2 + b0*I
        for (((dst, &a6), &a4), &a2) in self
            .pade_v
            .iter_mut()
            .zip(&self.pade_a6)
            .zip(&self.pade_a4)
            .zip(&self.pade_a2)
            .take(len)
        {
            *dst += B[6] * a6 + B[4] * a4 + B[2] * a2;
        }
        for (d, row) in self.pade_v.chunks_exact_mut(dim).take(dim).enumerate() {
            if let Some(diag) = row.get_mut(d) {
                *diag += B[0];
            }
        }

        // num = v + u, den = v - u
        for ((num, den), (&v, &u)) in self
            .pade_num
            .iter_mut()
            .zip(&mut self.pade_den)
            .zip(self.pade_v.iter().zip(&self.pade_u))
            .take(len)
        {
            *num = v + u;
            *den = v - u;
        }

        // Solve den * X = num in place via partial-pivoting Gaussian elimination -> result in pade_num.
        solve_linear_in_place(dim, &mut self.pade_den, &mut self.pade_num);

        // Repeated squaring: R <- R * R, s times.
        for _ in 0..s {
            mat_mul_flat(dim, &self.pade_num, &self.pade_num, &mut self.pade_tmp);
            for (dst, &src) in self.pade_num.iter_mut().zip(&self.pade_tmp).take(len) {
                *dst = src;
            }
        }
    }
}

fn mat_mul_flat(dim: usize, a: &[f64], b: &[f64], out: &mut [f64]) {
    if dim == 0 {
        return;
    }
    let len = dim * dim;
    for v in out.iter_mut().take(len) {
        *v = 0.0;
    }
    for (a_row, out_row) in a.chunks_exact(dim).zip(out.chunks_exact_mut(dim)).take(dim) {
        for (&aik, b_row) in a_row.iter().zip(b.chunks_exact(dim)) {
            if aik == 0.0 {
                continue;
            }
            for (dst, &bkj) in out_row.iter_mut().zip(b_row.iter()) {
                *dst += aik * bkj;
            }
        }
    }
}

fn solve_linear_in_place(dim: usize, a: &mut [f64], rhs: &mut [f64]) {
    if dim == 0 {
        return;
    }
    for col in 0..dim {
        let mut pivot_row = col;
        let mut max_abs = a.get(col * dim + col).copied().unwrap_or(0.0).abs();
        for (offset, row_slice) in a.chunks_exact(dim).skip(col + 1).enumerate() {
            let val = row_slice.get(col).copied().unwrap_or(0.0).abs();
            if val > max_abs {
                max_abs = val;
                pivot_row = col + 1 + offset;
            }
        }
        if pivot_row != col {
            for j in col..dim {
                a.swap(col * dim + j, pivot_row * dim + j);
            }
            for j in 0..dim {
                rhs.swap(col * dim + j, pivot_row * dim + j);
            }
        }
        let pivot = a.get(col * dim + col).copied().unwrap_or(0.0);
        if pivot == 0.0 {
            continue;
        }
        let inv_pivot = 1.0 / pivot;
        let split_a = (col + 1) * dim;
        if let (Some((a_top, a_bot)), Some((r_top, r_bot))) = (
            a.split_at_mut_checked(split_a),
            rhs.split_at_mut_checked(split_a),
        ) {
            let pivot_mat_row = a_top.chunks_exact(dim).nth(col).unwrap_or(&[]);
            let pivot_rhs_row = r_top.chunks_exact(dim).nth(col).unwrap_or(&[]);
            for (a_row, r_row) in a_bot.chunks_exact_mut(dim).zip(r_bot.chunks_exact_mut(dim)) {
                let factor = a_row.get(col).copied().unwrap_or(0.0) * inv_pivot;
                if let Some(cell) = a_row.get_mut(col) {
                    *cell = 0.0;
                }
                for (dst, &piv) in a_row
                    .iter_mut()
                    .skip(col + 1)
                    .zip(pivot_mat_row.iter().skip(col + 1))
                {
                    *dst -= factor * piv;
                }
                for (dst, &piv) in r_row.iter_mut().zip(pivot_rhs_row.iter()) {
                    *dst -= factor * piv;
                }
            }
        }
    }
    // Back-substitution
    for row in (0..dim).rev() {
        let pivot = a.get(row * dim + row).copied().unwrap_or(0.0);
        if pivot == 0.0 {
            continue;
        }
        let inv_pivot = 1.0 / pivot;
        let split_r = (row + 1) * dim;
        if let Some((r_top, r_bot)) = rhs.split_at_mut_checked(split_r)
            && let Some(cur_r) = r_top.chunks_exact_mut(dim).nth(row)
            && let Some(cur_a) = a.chunks_exact(dim).nth(row)
        {
            for (&a_rk, lower_r) in cur_a.iter().skip(row + 1).zip(r_bot.chunks_exact(dim)) {
                if a_rk == 0.0 {
                    continue;
                }
                for (dst, &val) in cur_r.iter_mut().zip(lower_r.iter()) {
                    *dst -= a_rk * val;
                }
            }
            for dst in cur_r.iter_mut() {
                *dst *= inv_pivot;
            }
        }
    }
}

fn param_hash_2d<T: Scalar>(param: &ArrayD<T>) -> u64 {
    let mut hash = fnv1a_init();
    for &dim in param.shape() {
        hash = fnv1a_step(hash, dim as u64);
    }
    if let Some(slice) = param.as_slice() {
        for &v in slice {
            hash = fnv1a_step(hash, v.hash_bits());
        }
    } else {
        for &v in param {
            hash = fnv1a_step(hash, v.hash_bits());
        }
    }
    hash
}

/// Frequency-independent learnable matrix module.
#[derive(Debug, Clone)]
pub struct Matrix<T = f64> {
    /// FFT length.
    pub nfft: usize,
    /// Number of output channels.
    pub n_out: usize,
    /// Number of input channels.
    pub n_in: usize,
    /// Parameterization type.
    pub matrix_type: MatrixType,
    /// Raw parameters, shape `(n_out, n_in)`.
    pub param: ArrayD<T>,
    /// Accumulated parameter gradients, same shape as `param`.
    pub param_grad: ArrayD<T>,
    scratch: RefCell<MatrixScratch<T>>,
}

impl<T: Scalar + nalgebra::RealField> Matrix<T> {
    /// Create a new learnable matrix module.
    ///
    /// # Errors
    ///
    /// Returns an error if `nfft` is zero, or if `MatrixType::Orthogonal` is
    /// requested with non-square dimensions.
    pub fn new(
        nfft: usize,
        n_out: usize,
        n_in: usize,
        matrix_type: MatrixType,
    ) -> Result<Self, AutodiffError> {
        if nfft == 0 {
            return Err(AutodiffError::Message(
                "Matrix: nfft must be greater than 0".to_string(),
            ));
        }
        if n_out == 0 || n_in == 0 {
            return Err(AutodiffError::Message(
                "Matrix: channel counts must be greater than 0".to_string(),
            ));
        }
        let param_shape = match matrix_type {
            MatrixType::Dense => [n_out, n_in],
            MatrixType::Orthogonal => {
                if n_out != n_in {
                    return Err(AutodiffError::Message(
                        "Matrix::Orthogonal requires square shape".to_string(),
                    ));
                }
                [n_out, n_in]
            }
        };
        Ok(Self {
            nfft,
            n_out,
            n_in,
            matrix_type,
            param: ArrayD::zeros(IxDyn(&param_shape)),
            param_grad: ArrayD::zeros(IxDyn(&param_shape)),
            scratch: RefCell::new(MatrixScratch {
                cached_hash: 0,
                cached_shape: (0, 0),
                cached_valid: false,
                m_real: Vec::new(),
                dl_dm: Vec::new(),
                pade_dim: 0,
                pade_a: Vec::new(),
                pade_a2: Vec::new(),
                pade_a4: Vec::new(),
                pade_a6: Vec::new(),
                pade_u: Vec::new(),
                pade_v: Vec::new(),
                pade_num: Vec::new(),
                pade_den: Vec::new(),
                pade_tmp: Vec::new(),
            }),
        })
    }

    fn n_bins(&self) -> usize {
        self.nfft / 2 + 1
    }

    /// Populate `scratch.m_real` (row-major `n_out x n_in`) from `self.param` without
    /// heap allocation in steady state.
    fn ensure_matrix_cached(
        &self,
        scratch: &mut MatrixScratch<T>,
    ) -> Result<(usize, usize), AutodiffError> {
        let v = view2(&self.param, "Matrix")?;
        let (n_out, n_in) = v.dim();
        if matches!(self.matrix_type, MatrixType::Orthogonal) && n_out != n_in {
            return Err(AutodiffError::Message(format!(
                "Matrix::Orthogonal requires square parameter shape, got {:?}",
                v.dim()
            )));
        }
        let hash = param_hash_2d(&self.param);
        if scratch.cached_valid
            && scratch.cached_hash == hash
            && scratch.cached_shape == (n_out, n_in)
        {
            return Ok((n_out, n_in));
        }

        let len = n_out * n_in;
        if scratch.m_real.len() != len {
            scratch.m_real.resize(len, T::zero());
        }
        match self.matrix_type {
            MatrixType::Dense => {
                for o in 0..n_out {
                    for i in 0..n_in {
                        scratch.m_real[o * n_in + i] = v[[o, i]];
                    }
                }
            }
            MatrixType::Orthogonal => {
                let n = n_out;
                scratch.ensure_pade(n);
                for r in 0..n {
                    for c in 0..n {
                        scratch.pade_a[r * n + c] = to_f64(v[[r, c]]) - to_f64(v[[c, r]]);
                    }
                }
                scratch.expm_in_place(n);
                for idx in 0..(n * n) {
                    scratch.m_real[idx] = fconst::<T>(scratch.pade_num[idx]);
                }
            }
        }
        scratch.cached_hash = hash;
        scratch.cached_shape = (n_out, n_in);
        scratch.cached_valid = true;
        Ok((n_out, n_in))
    }

    /// Build the real frequency-independent matrix `M`.
    ///
    /// # Errors
    ///
    /// Returns an error if the parameter tensor has an unexpected shape.
    pub fn build_matrix(&self) -> Result<Array2<Complex<T>>, AutodiffError> {
        let mut scratch = self.scratch.borrow_mut();
        let (n_out, n_in) = self.ensure_matrix_cached(&mut scratch)?;
        let mut out = Array2::zeros((n_out, n_in));
        for o in 0..n_out {
            for i in 0..n_in {
                out[[o, i]] = Complex::new(scratch.m_real[o * n_in + i], T::zero());
            }
        }
        Ok(out)
    }
}

impl<T: Scalar + nalgebra::RealField> DiffModule<T> for Matrix<T> {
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
                "Matrix::forward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        }
        let n_bins = input_shape[1];
        let mut scratch = self.scratch.borrow_mut();
        let (n_out, n_in) = self.ensure_matrix_cached(&mut scratch)?;
        if n_bins != self.n_bins() {
            return Err(AutodiffError::Message(format!(
                "Matrix::forward: expected {} frequency bins, got {}",
                self.n_bins(),
                n_bins
            )));
        }
        if input_shape[2] != n_in {
            return Err(AutodiffError::Message(format!(
                "Matrix::forward: expected {} input channels, got {}",
                n_in, input_shape[2]
            )));
        }

        reset_buffer_with_axis(out, input_shape, 2, n_out);
        let output = &mut out.data;

        if input_shape.len() == 3
            && n_in > 0
            && n_out > 0
            && let Some(input_data) = input.data.as_slice()
            && let Some(output_data) = output.as_slice_mut()
        {
            for (in_frame, out_frame) in input_data
                .chunks_exact(n_in)
                .zip(output_data.chunks_exact_mut(n_out))
            {
                for (m_row, out_val) in scratch.m_real.chunks_exact(n_in).zip(out_frame.iter_mut())
                {
                    let mut sum = Complex::new(T::zero(), T::zero());
                    for (&h, &x) in m_row.iter().zip(in_frame.iter()) {
                        sum += x * h;
                    }
                    *out_val = sum;
                }
            }
            return Ok(());
        }

        for out_ch in 0..n_out {
            for in_ch in 0..n_in {
                let h = Complex::new(scratch.m_real[out_ch * n_in + in_ch], T::zero());
                let input_slice = input.data.index_axis(Axis(2), in_ch);
                let mut output_slice = output.index_axis_mut(Axis(2), out_ch);
                for (destination, &source) in output_slice.iter_mut().zip(input_slice.iter()) {
                    *destination += source * h;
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
        let scratch = self.scratch.borrow();
        let (n_out, n_in) = scratch.cached_shape;

        reset_buffer(grad_input_out, input_shape);
        let grad_input = &mut grad_input_out.data;

        if input_shape.len() == 3
            && grad_shape.len() == 3
            && n_in > 0
            && n_out > 0
            && let Some(grad_data) = grad_output.data.as_slice()
            && let Some(grad_input_data) = grad_input.as_slice_mut()
        {
            for (g_frame, gi_frame) in grad_data
                .chunks_exact(n_out)
                .zip(grad_input_data.chunks_exact_mut(n_in))
            {
                for (m_row, &g) in scratch.m_real.chunks_exact(n_in).zip(g_frame.iter()) {
                    for (dst, &h) in gi_frame.iter_mut().zip(m_row.iter()) {
                        *dst += g * h;
                    }
                }
            }
            return Ok(());
        }

        for in_ch in 0..n_in {
            for out_ch in 0..n_out {
                let h = Complex::new(scratch.m_real[out_ch * n_in + in_ch], T::zero());
                let grad_slice = grad_output.data.index_axis(Axis(2), out_ch);
                let mut input_grad_slice = grad_input.index_axis_mut(Axis(2), in_ch);
                for (destination, &gradient) in input_grad_slice.iter_mut().zip(grad_slice.iter()) {
                    *destination += gradient * h;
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
        let mut scratch = self.scratch.borrow_mut();
        let (n_out, n_in) = self.ensure_matrix_cached(&mut scratch)?;
        validate_spectral_gradient_shape("Matrix::backward", input_shape, grad_shape, n_out)?;
        let n_bins = input_shape[1];
        if input_shape[2] != n_in {
            return Err(AutodiffError::Message(format!(
                "Matrix::backward: expected {} input channels, got {}",
                n_in, input_shape[2]
            )));
        }
        if grad_shape[1] != n_bins || grad_shape[2] != n_out {
            return Err(AutodiffError::Message(format!(
                "Matrix::backward: grad_output shape {:?} incompatible with (..., {}, {})",
                grad_shape, n_bins, n_out
            )));
        }
        if n_bins != self.n_bins() {
            return Err(AutodiffError::Message(format!(
                "Matrix::backward: expected {} bins, got {n_bins}",
                self.n_bins()
            )));
        }

        // Compute dL/dM into scratch.dl_dm (zero heap allocation after first call).
        let len = n_out * n_in;
        if scratch.dl_dm.len() != len {
            scratch.dl_dm.resize(len, T::zero());
        }
        if input_shape.len() == 3
            && grad_shape.len() == 3
            && n_in > 0
            && n_out > 0
            && let Some(in_slice) = input.data.as_slice()
            && let Some(grad_slice) = grad_output.data.as_slice()
        {
            scratch.dl_dm.fill(T::zero());
            for (g_frame, x_frame) in grad_slice
                .chunks_exact(n_out)
                .zip(in_slice.chunks_exact(n_in))
            {
                for (dm_row, &g) in scratch.dl_dm.chunks_exact_mut(n_in).zip(g_frame.iter()) {
                    for (dst, &x) in dm_row.iter_mut().zip(x_frame.iter()) {
                        *dst += (g * x.conj()).re;
                    }
                }
            }
        } else {
            for o in 0..n_out {
                let grad_slice = grad_output.data.index_axis(Axis(2), o);
                for i in 0..n_in {
                    let input_slice = input.data.index_axis(Axis(2), i);
                    scratch.dl_dm[o * n_in + i] = grad_slice
                        .iter()
                        .zip(input_slice.iter())
                        .map(|(gradient, sample)| *gradient * sample.conj())
                        .sum::<Complex<T>>()
                        .re;
                }
            }
        }

        match self.matrix_type {
            MatrixType::Dense => {
                let mut pg = view2_mut(&mut self.param_grad, "Matrix")?;
                if pg.dim() != (n_out, n_in) {
                    return Err(AutodiffError::Message(format!(
                        "Matrix::backward: parameter gradient shape {:?} does not match matrix shape {:?}",
                        pg.dim(),
                        (n_out, n_in)
                    )));
                }
                for o in 0..n_out {
                    for i in 0..n_in {
                        pg[[o, i]] += scratch.dl_dm[o * n_in + i];
                    }
                }
            }
            MatrixType::Orthogonal => {
                let v = view2(&self.param, "Matrix")?;
                if v.dim() != (n_out, n_in) {
                    return Err(AutodiffError::Message(format!(
                        "Matrix::backward: parameter shape {:?} does not match matrix shape {:?}",
                        v.dim(),
                        (n_out, n_in)
                    )));
                }
                let n = n_out;
                let dim = 2 * n;
                scratch.ensure_pade(dim);
                scratch.pade_a[..dim * dim].fill(0.0);
                for row in 0..n {
                    for col in 0..n {
                        // S^T[row, col] = S[col, row] = raw[col, row] - raw[row, col]
                        let st = to_f64(v[[col, row]]) - to_f64(v[[row, col]]);
                        scratch.pade_a[row * dim + col] = st;
                        scratch.pade_a[(n + row) * dim + (n + col)] = st;
                        scratch.pade_a[row * dim + (n + col)] =
                            to_f64(scratch.dl_dm[row * n + col]);
                    }
                }
                scratch.expm_in_place(dim);
                let mut pg = view2_mut(&mut self.param_grad, "Matrix")?;
                if pg.dim() != (n, n) {
                    return Err(AutodiffError::Message(format!(
                        "Matrix::backward: parameter gradient shape {:?} does not match matrix shape {:?}",
                        pg.dim(),
                        (n, n)
                    )));
                }
                for row in 0..n {
                    for col in 0..n {
                        let u_rc = scratch.pade_num[row * dim + (n + col)];
                        let u_cr = scratch.pade_num[col * dim + (n + row)];
                        pg[[row, col]] += fconst::<T>(u_rc - u_cr);
                    }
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
        let mut scratch = self.scratch.borrow_mut();
        let (n_out, n_in) = self.ensure_matrix_cached(&mut scratch)?;
        let n_bins = self.n_bins();
        if out.dim() != (n_bins, n_out, n_in) {
            *out = Array3::zeros((n_bins, n_out, n_in));
        }
        for bin in 0..n_bins {
            for o in 0..n_out {
                for i in 0..n_in {
                    out[[bin, o, i]] = Complex::new(scratch.m_real[o * n_in + i], T::zero());
                }
            }
        }
        Ok(true)
    }
}

impl<T: Scalar + nalgebra::RealField> TransferModule<T> for Matrix<T> {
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
        let mut scratch = self.scratch.borrow_mut();
        let (n_out, n_in) = self.ensure_matrix_cached(&mut scratch)?;
        let n_bins = contour.n_bins();
        let mut h = Array3::zeros((n_bins, n_out, n_in));
        for bin in 0..n_bins {
            for o in 0..n_out {
                for i in 0..n_in {
                    h[[bin, o, i]] = Complex::new(scratch.m_real[o * n_in + i], T::zero());
                }
            }
        }
        Ok(h)
    }
}
