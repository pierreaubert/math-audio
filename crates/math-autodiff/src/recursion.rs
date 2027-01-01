//! Closed-loop recursion module.

#![allow(
    clippy::uninlined_format_args,
    reason = "format strings are clearer with explicit arguments in error messages"
)]
#![allow(
    clippy::similar_names,
    reason = "ff/fb suffixes denote feedforward/feedback quantities"
)]

use nalgebra::DMatrix;
use ndarray::{Array2, Array3, ArrayD, Axis, IxDyn};
use num_complex::Complex;
use std::mem::MaybeUninit;
use std::sync::Mutex;

use crate::error::AutodiffError;
use crate::module::{
    DiffModule, Scalar, ensure_buffer_with_axis, fconst, fnv1a_init, fnv1a_step,
    fold_module_param_fingerprint, reset_buffer, to_f64, validate_spectral_gradient_shape,
};
use crate::tensor::DiffTensor;

/// Extract the transfer matrix of a submodule as `(n_bins, n_out, n_in)` into `h`.
///
/// Queries [`DiffModule::transfer_response_into`] first to avoid impulse-batch
/// fabrication for LTI modules, falling back to probing `forward_into` with a
/// preallocated identity spectrum only for non-LTI or custom modules.
fn module_response_into<T: Scalar + 'static>(
    module: &dyn DiffModule<T>,
    identity: &DiffTensor<T>,
    probe_out: &mut DiffTensor<T>,
    h: &mut Array3<Complex<T>>,
) -> Result<(), AutodiffError> {
    let nb = module.n_bins();
    let n_in = module.input_channels();
    let n_out = module.output_channels();
    if h.dim() != (nb, n_out, n_in) {
        *h = Array3::zeros((nb, n_out, n_in));
    }
    if module.transfer_response_into(h)? {
        return Ok(());
    }

    let identity_shape = identity.data.shape();
    let [id_n_in, id_nb, _] = *identity_shape else {
        return Err(AutodiffError::Message(format!(
            "Recursion: identity spectrum shape {:?} incompatible with module ({n_in} ch, {nb} bins)",
            identity_shape
        )));
    };
    if id_nb != nb || id_n_in != n_in {
        return Err(AutodiffError::Message(format!(
            "Recursion: identity spectrum shape {:?} incompatible with module ({n_in} ch, {nb} bins)",
            identity_shape
        )));
    }
    module.forward_into(identity, probe_out)?;
    let out_shape = probe_out.data.shape();
    let [o0, o1, o2] = *out_shape else {
        return Err(AutodiffError::Message(format!(
            "Recursion: submodule response has unexpected shape {:?}",
            out_shape
        )));
    };
    if o0 != n_in || o1 != nb || o2 != n_out {
        return Err(AutodiffError::Message(format!(
            "Recursion: submodule response has unexpected shape {:?}",
            out_shape
        )));
    }
    if let (Some(src), Some(dst)) = (probe_out.data.as_slice(), h.as_slice_mut()) {
        for i in 0..n_in {
            for f in 0..nb {
                let src_base = (i * nb + f) * n_out;
                let dst_f_base = f * n_out * n_in;
                for o in 0..n_out {
                    dst[dst_f_base + o * n_in + i] = src[src_base + o];
                }
            }
        }
    } else {
        for i in 0..n_in {
            for f in 0..nb {
                for o in 0..n_out {
                    h[[f, o, i]] = probe_out.data[[i, f, o]];
                }
            }
        }
    }
    Ok(())
}

/// Invert `(I - H_fb)` at frequency `bin` into preallocated `out`, enforcing
/// unified scale-relative singularity and reciprocal-condition checks across
/// `1x1`, `2x2`, and `N >= 3` matrices.
#[allow(
    clippy::too_many_lines,
    reason = "1x1, 2x2, and general NxN inversion branches share one conditioning threshold"
)]
fn invert_complex_matrix_into<T: Scalar>(
    mat: &Array2<Complex<T>>,
    out: &mut Array2<Complex<T>>,
    bin: usize,
) -> Result<(), AutodiffError> {
    const COND_LIMIT: f64 = 1e12;
    const REL_TOL: f64 = 1.0 / COND_LIMIT;
    const RESIDUAL_LIMIT: f64 = 1e-4;

    let n = mat.nrows();
    if n == 0 {
        return Ok(());
    }
    // Closed-form fast paths for 1x1 (mono) and 2x2 (stereo) avoid heap
    // allocations per frequency bin.
    if n == 1 {
        let a = Complex::new(to_f64(mat[[0, 0]].re), to_f64(mat[[0, 0]].im));
        // Scale relative to max(1, |H_fb|) so near-unity feedback (H_fb ~ 1)
        // is rejected consistently with higher-dimensional conditioning bounds.
        let h_fb_est = Complex::new(1.0, 0.0) - a;
        let scale = 1.0_f64.max(h_fb_est.norm());
        if !a.re.is_finite()
            || !a.im.is_finite()
            || !scale.is_finite()
            || a.norm() <= REL_TOL * scale
        {
            return Err(AutodiffError::Message(format!(
                "Recursion: failed to invert (I - H_fb) at frequency bin {bin}"
            )));
        }
        let inv = Complex::new(1.0, 0.0) / a;
        let inv_t = Complex::new(fconst::<T>(inv.re), fconst::<T>(inv.im));
        if !inv_t.re.is_finite() || !inv_t.im.is_finite() {
            return Err(AutodiffError::Message(format!(
                "Recursion: failed to invert (I - H_fb) at frequency bin {bin}"
            )));
        }
        out[[0, 0]] = inv_t;
        return Ok(());
    }
    if n == 2 {
        let m00 = Complex::new(to_f64(mat[[0, 0]].re), to_f64(mat[[0, 0]].im));
        let m01 = Complex::new(to_f64(mat[[0, 1]].re), to_f64(mat[[0, 1]].im));
        let m10 = Complex::new(to_f64(mat[[1, 0]].re), to_f64(mat[[1, 0]].im));
        let m11 = Complex::new(to_f64(mat[[1, 1]].re), to_f64(mat[[1, 1]].im));
        let scale_sq = m00.norm_sqr() + m01.norm_sqr() + m10.norm_sqr() + m11.norm_sqr();
        let det = m00 * m11 - m01 * m10;
        if !scale_sq.is_finite()
            || scale_sq == 0.0
            || !det.re.is_finite()
            || !det.im.is_finite()
            || det.norm_sqr() == 0.0
            || det.norm() <= REL_TOL * scale_sq
        {
            return Err(AutodiffError::Message(format!(
                "Recursion: failed to invert (I - H_fb) at frequency bin {bin}"
            )));
        }
        let inv_det = Complex::new(1.0, 0.0) / det;
        let e00 = m11 * inv_det;
        let e01 = -m01 * inv_det;
        let e10 = -m10 * inv_det;
        let e11 = m00 * inv_det;
        out[[0, 0]] = Complex::new(fconst::<T>(e00.re), fconst::<T>(e00.im));
        out[[0, 1]] = Complex::new(fconst::<T>(e01.re), fconst::<T>(e01.im));
        out[[1, 0]] = Complex::new(fconst::<T>(e10.re), fconst::<T>(e10.im));
        out[[1, 1]] = Complex::new(fconst::<T>(e11.re), fconst::<T>(e11.im));
        if out.iter().any(|c| !c.re.is_finite() || !c.im.is_finite()) {
            return Err(AutodiffError::Message(format!(
                "Recursion: failed to invert (I - H_fb) at frequency bin {bin}"
            )));
        }
        return Ok(());
    }

    // General NxN inverse runs in f64 with infinity-norm condition number and
    // residual verification so near-singular systems (kappa >= 1e12) are rejected.
    let dm = DMatrix::from_fn(n, n, |r, c| {
        let v = mat[[r, c]];
        Complex::new(to_f64(v.re), to_f64(v.im))
    });
    if dm.iter().any(|c| !c.re.is_finite() || !c.im.is_finite()) {
        return Err(AutodiffError::Message(format!(
            "Recursion: failed to invert (I - H_fb) at frequency bin {bin}"
        )));
    }
    let mut norm_m = 0.0_f64;
    for r in 0..n {
        let mut row_sum = 0.0_f64;
        for c in 0..n {
            row_sum += dm[(r, c)].norm();
        }
        if row_sum > norm_m {
            norm_m = row_sum;
        }
    }
    if !norm_m.is_finite() || norm_m == 0.0 {
        return Err(AutodiffError::Message(format!(
            "Recursion: failed to invert (I - H_fb) at frequency bin {bin}"
        )));
    }
    let inv = dm.clone().try_inverse().ok_or_else(|| {
        AutodiffError::Message(format!(
            "Recursion: failed to invert (I - H_fb) at frequency bin {bin}"
        ))
    })?;
    let mut norm_inv = 0.0_f64;
    for r in 0..n {
        let mut row_sum = 0.0_f64;
        for c in 0..n {
            let v = inv[(r, c)];
            if !v.re.is_finite() || !v.im.is_finite() {
                return Err(AutodiffError::Message(format!(
                    "Recursion: failed to invert (I - H_fb) at frequency bin {bin}"
                )));
            }
            row_sum += v.norm();
        }
        if row_sum > norm_inv {
            norm_inv = row_sum;
        }
    }
    let cond_est = norm_m * norm_inv;
    if !cond_est.is_finite() || cond_est >= COND_LIMIT {
        return Err(AutodiffError::Message(format!(
            "Recursion: ill-conditioned (I - H_fb) at frequency bin {bin} (cond_inf={cond_est:.3e})"
        )));
    }
    // Check ||M * M^-1 - I||_inf residual to catch silent LU cancellation.
    let mut res_inf = 0.0_f64;
    for r in 0..n {
        let mut row_sum = 0.0_f64;
        for c in 0..n {
            let mut sum = Complex::new(0.0, 0.0);
            for k in 0..n {
                sum += dm[(r, k)] * inv[(k, c)];
            }
            if r == c {
                sum.re -= 1.0;
            }
            row_sum += sum.norm();
        }
        if row_sum > res_inf {
            res_inf = row_sum;
        }
    }
    if !res_inf.is_finite() || res_inf > RESIDUAL_LIMIT {
        return Err(AutodiffError::Message(format!(
            "Recursion: inaccurate inverse of (I - H_fb) at frequency bin {bin} (residual={res_inf:.3e})"
        )));
    }
    for r in 0..n {
        for c in 0..n {
            let v = inv[(r, c)];
            let t = Complex::new(fconst::<T>(v.re), fconst::<T>(v.im));
            if !t.re.is_finite() || !t.im.is_finite() {
                return Err(AutodiffError::Message(format!(
                    "Recursion: failed to invert (I - H_fb) at frequency bin {bin}"
                )));
            }
            out[[r, c]] = t;
        }
    }
    Ok(())
}

/// Compute `out = a @ b` into the pre-allocated `out` buffer.
#[allow(clippy::many_single_char_names)]
fn matmul_into<T: Scalar>(
    a: &Array2<Complex<T>>,
    b: &Array2<Complex<T>>,
    out: &mut Array2<Complex<T>>,
) {
    let (m, k) = (a.nrows(), a.ncols());
    let n = b.ncols();
    assert_eq!(b.nrows(), k, "matmul_into: incompatible inner dimensions");
    assert_eq!(out.dim(), (m, n), "matmul_into: incompatible output shape");
    out.fill(Complex::new(T::zero(), T::zero()));
    for i in 0..m {
        for l in 0..k {
            let a_il = a[[i, l]];
            if a_il == Complex::new(T::zero(), T::zero()) {
                continue;
            }
            for j in 0..n {
                out[[i, j]] += a_il * b[[l, j]];
            }
        }
    }
}

/// Compute the conjugate transpose `out = a^H` into the pre-allocated `out` buffer.
fn conj_transpose_into<T: Scalar>(src: &Array2<Complex<T>>, dst: &mut Array2<Complex<T>>) {
    let (m, n) = (src.nrows(), src.ncols());
    assert_eq!(
        dst.dim(),
        (n, m),
        "conj_transpose_into: incompatible output shape"
    );
    for i in 0..m {
        for j in 0..n {
            dst[[j, i]] = src[[i, j]].conj();
        }
    }
}

/// Maximum channel count served by [`fused_backward_bins`].
///
/// Wider systems fall back to the reusable-buffer path in
/// [`Recursion::backward`]; the bound keeps the per-bin stack temporaries
/// small (two 16x16 complex matrices).
const MAX_STACK_CHANNELS: usize = 16;

/// Contiguous slice views for [`fused_backward_bins`].
///
/// Source tensors use `(bins, rows, cols)` C-order; destination tensors use
/// `(cols, bins, rows)` C-order, matching the layouts built by
/// [`Recursion::backward`].
struct FusedBinViews<'a, T> {
    h_ff: &'a [Complex<T>],
    h_fb: &'a [Complex<T>],
    a: &'a [Complex<T>],
    dl_dh_closed: &'a [Complex<T>],
    h_ff_response: &'a mut [Complex<T>],
    h_fb_response: &'a mut [Complex<T>],
    grad_ff: &'a mut [Complex<T>],
    grad_fb: &'a mut [Complex<T>],
}

/// Fused per-bin backward solve over contiguous slices.
///
/// Computes `dL/dH_ff[f] = A^H @ G` once per bin and reuses it for
/// `dL/dH_fb[f] = (A^H @ G) @ H_ff^H @ A^H`, scattering both gradients and
/// the response blocks directly into their destination tensors. Inner
/// accumulation order matches [`matmul_into`], so results agree with the
/// buffered path. Each iteration touches only its own disjoint slice regions
/// plus loop-local temporaries, keeping bins independent.
#[allow(
    clippy::many_single_char_names,
    reason = "matrix-index names match the surrounding recursion math"
)]
fn fused_backward_bins<T: Scalar>(
    views: FusedBinViews<'_, T>,
    nb: usize,
    n_in: usize,
    n_out: usize,
) {
    debug_assert!(n_out <= MAX_STACK_CHANNELS && n_in <= MAX_STACK_CHANNELS);
    let zero = Complex::new(T::zero(), T::zero());
    let FusedBinViews {
        h_ff,
        h_fb,
        a,
        dl_dh_closed,
        h_ff_response,
        h_fb_response,
        grad_ff,
        grad_fb,
    } = views;
    for f in 0..nb {
        let a_base = f * n_out * n_out;
        let hff_base = f * n_out * n_in;
        // Loop-local uninitialized scratch: only `[..n_out][..n_in]` is
        // written below, and only that region is read back, so no per-bin
        // zeroing is needed and iterations share no state.
        let mut t1: [[MaybeUninit<Complex<T>>; MAX_STACK_CHANNELS]; MAX_STACK_CHANNELS] =
            [[MaybeUninit::uninit(); MAX_STACK_CHANNELS]; MAX_STACK_CHANNELS];
        for i in 0..n_in {
            let row = (i * nb + f) * n_out;
            for o in 0..n_out {
                h_ff_response[row + o] = h_ff[hff_base + o * n_in + i];
                let mut sum = zero;
                for k in 0..n_out {
                    sum += a[a_base + k * n_out + o].conj() * dl_dh_closed[hff_base + k * n_in + i];
                }
                t1[o][i].write(sum);
                grad_ff[row + o] = sum;
            }
        }
        // T2 = T1 @ H_ff^H (n_out x n_out) on the stack.
        let mut t2: [[MaybeUninit<Complex<T>>; MAX_STACK_CHANNELS]; MAX_STACK_CHANNELS] =
            [[MaybeUninit::uninit(); MAX_STACK_CHANNELS]; MAX_STACK_CHANNELS];
        for r in 0..n_out {
            for k in 0..n_out {
                let mut sum = zero;
                for j in 0..n_in {
                    // SAFETY: `t1[r][j]` was written for all `r < n_out`,
                    // `j < n_in` in the loop above.
                    let t = unsafe { t1[r][j].assume_init() };
                    sum += t * h_ff[hff_base + k * n_in + j].conj();
                }
                t2[r][k].write(sum);
            }
        }
        // T3 = T2 @ A^H scattered to grad_fb alongside the H_fb response copy.
        let hfb_base = f * n_out * n_out;
        for c in 0..n_out {
            let row = (c * nb + f) * n_out;
            for r in 0..n_out {
                h_fb_response[row + r] = h_fb[hfb_base + r * n_out + c];
                let mut sum = zero;
                for k in 0..n_out {
                    // SAFETY: `t2[r][k]` was written for all `r < n_out`,
                    // `k < n_out` in the loop above.
                    let t = unsafe { t2[r][k].assume_init() };
                    sum += t * a[a_base + c * n_out + k].conj();
                }
                grad_fb[row + r] = sum;
            }
        }
    }
}

/// Fill an `(n, nb, n)` tensor with an identity spectrum.
fn fill_identity_spectrum<T: Scalar>(n: usize, nb: usize, tensor: &mut DiffTensor<T>) {
    tensor.data.fill(Complex::new(T::zero(), T::zero()));
    for i in 0..n {
        for f in 0..nb {
            tensor.data[[i, f, i]] = Complex::new(T::one(), T::zero());
        }
    }
}

struct RecursionCache<T> {
    fingerprint: Option<u64>,
    h_closed: Array3<Complex<T>>,
    h_ff: Array3<Complex<T>>,
    h_fb: Array3<Complex<T>>,
    a_arr: Array3<Complex<T>>,
    probe_ff: DiffTensor<T>,
    probe_fb: DiffTensor<T>,
    i_min_h_fb: Array2<Complex<T>>,
    inv_buf: Array2<Complex<T>>,
}

/// Closed-loop MIMO composition `y = (I - H_fb)^-1 @ H_ff @ x`.
pub struct Recursion<T: 'static = f64> {
    pub feedforward: Box<dyn DiffModule<T>>,
    pub feedback: Box<dyn DiffModule<T>>,
    n_bins: usize,
    response_cache: Mutex<RecursionCache<T>>,
    // Reusable backward buffers to avoid per-call heap allocations.
    identity_ff: DiffTensor<T>,
    identity_fb: DiffTensor<T>,
    h_ff_response: DiffTensor<T>,
    h_fb_response: DiffTensor<T>,
    grad_ff: DiffTensor<T>,
    grad_fb: DiffTensor<T>,
    dl_dh_closed: Array3<Complex<T>>,
    // 2-D per-bin work buffers.
    a_buf: Array2<Complex<T>>,
    a_h_buf: Array2<Complex<T>>,
    h_ff_f_buf: Array2<Complex<T>>,
    h_ff_h_buf: Array2<Complex<T>>,
    dl_dh_closed_f_buf: Array2<Complex<T>>,
    dl_dh_ff_bin_buf: Array2<Complex<T>>,
    work_buf: Array2<Complex<T>>,
    work2_buf: Array2<Complex<T>>,
}

impl<T> std::fmt::Debug for Recursion<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Recursion")
            .field("n_bins", &self.n_bins)
            .field("feedforward", &"<dyn DiffModule>")
            .field("feedback", &"<dyn DiffModule>")
            .field("response_cache", &"<cached closed-loop response>")
            .field("backward_buffers", &"<reused>")
            .finish_non_exhaustive()
    }
}

impl<T: Scalar> Recursion<T> {
    /// Create a new closed-loop recursion module.
    ///
    /// # Errors
    ///
    /// Returns an error if the feedforward and feedback modules have incompatible
    /// frequency-bin counts or channel dimensions.
    pub fn new(
        feedforward: Box<dyn DiffModule<T>>,
        feedback: Box<dyn DiffModule<T>>,
    ) -> Result<Self, AutodiffError> {
        if feedforward.n_bins() != feedback.n_bins() {
            return Err(AutodiffError::Message(format!(
                "Recursion: feedforward has {} bins, feedback has {}",
                feedforward.n_bins(),
                feedback.n_bins()
            )));
        }
        if feedforward.output_channels() != feedback.input_channels() {
            return Err(AutodiffError::Message(format!(
                "Recursion: feedforward outputs {}, feedback expects {}",
                feedforward.output_channels(),
                feedback.input_channels()
            )));
        }
        if feedback.output_channels() != feedforward.output_channels() {
            return Err(AutodiffError::Message(format!(
                "Recursion: feedback outputs {}, feedforward outputs {}",
                feedback.output_channels(),
                feedforward.output_channels()
            )));
        }
        let n_bins = feedforward.n_bins();
        let n_in = feedforward.input_channels();
        let n_out = feedforward.output_channels();

        let mut identity_ff = DiffTensor::zeros(IxDyn(&[n_in, n_bins, n_in]));
        fill_identity_spectrum(n_in, n_bins, &mut identity_ff);
        let mut identity_fb = DiffTensor::zeros(IxDyn(&[n_out, n_bins, n_out]));
        fill_identity_spectrum(n_out, n_bins, &mut identity_fb);

        Ok(Self {
            n_bins,
            feedforward,
            feedback,
            response_cache: Mutex::new(RecursionCache {
                fingerprint: None,
                h_closed: Array3::zeros((n_bins, n_out, n_in)),
                h_ff: Array3::zeros((n_bins, n_out, n_in)),
                h_fb: Array3::zeros((n_bins, n_out, n_out)),
                a_arr: Array3::zeros((n_bins, n_out, n_out)),
                probe_ff: DiffTensor::zeros(IxDyn(&[n_in, n_bins, n_out])),
                probe_fb: DiffTensor::zeros(IxDyn(&[n_out, n_bins, n_out])),
                i_min_h_fb: Array2::zeros((n_out, n_out)),
                inv_buf: Array2::zeros((n_out, n_out)),
            }),
            identity_ff,
            identity_fb,
            h_ff_response: DiffTensor::zeros(IxDyn(&[n_in, n_bins, n_out])),
            h_fb_response: DiffTensor::zeros(IxDyn(&[n_out, n_bins, n_out])),
            grad_ff: DiffTensor::zeros(IxDyn(&[n_in, n_bins, n_out])),
            grad_fb: DiffTensor::zeros(IxDyn(&[n_out, n_bins, n_out])),
            dl_dh_closed: Array3::zeros((n_bins, n_out, n_in)),
            a_buf: Array2::zeros((n_out, n_out)),
            a_h_buf: Array2::zeros((n_out, n_out)),
            h_ff_f_buf: Array2::zeros((n_out, n_in)),
            h_ff_h_buf: Array2::zeros((n_in, n_out)),
            dl_dh_closed_f_buf: Array2::zeros((n_out, n_in)),
            dl_dh_ff_bin_buf: Array2::zeros((n_out, n_in)),
            work_buf: Array2::zeros((n_out, n_out)),
            work2_buf: Array2::zeros((n_out, n_out)),
        })
    }

    fn n_bins(&self) -> usize {
        self.n_bins
    }

    fn response_fingerprint(&self) -> u64 {
        let mut hash = fnv1a_step(fnv1a_init(), self.n_bins as u64);
        hash = fold_module_param_fingerprint(self.feedforward.as_ref(), hash);
        fold_module_param_fingerprint(self.feedback.as_ref(), hash)
    }

    fn ensure_cached_response(&self, cache: &mut RecursionCache<T>) -> Result<(), AutodiffError> {
        let fingerprint = self.response_fingerprint();
        if cache.fingerprint == Some(fingerprint) {
            return Ok(());
        }

        let n_in = self.feedforward.input_channels();
        let n_out = self.feedforward.output_channels();
        let nb = self.n_bins();

        // Mark invalid while recomputing so a mid-computation error cannot leave
        // stale responses tagged with the old fingerprint.
        cache.fingerprint = None;

        module_response_into(
            self.feedforward.as_ref(),
            &self.identity_ff,
            &mut cache.probe_ff,
            &mut cache.h_ff,
        )?;
        module_response_into(
            self.feedback.as_ref(),
            &self.identity_fb,
            &mut cache.probe_fb,
            &mut cache.h_fb,
        )?;

        for f in 0..nb {
            for r in 0..n_out {
                for c in 0..n_out {
                    let mut entry = if r == c {
                        Complex::new(T::one(), T::zero())
                    } else {
                        Complex::new(T::zero(), T::zero())
                    };
                    entry -= cache.h_fb[[f, r, c]];
                    cache.i_min_h_fb[[r, c]] = entry;
                }
            }
            invert_complex_matrix_into(&cache.i_min_h_fb, &mut cache.inv_buf, f)?;
            for r in 0..n_out {
                for c in 0..n_out {
                    cache.a_arr[[f, r, c]] = cache.inv_buf[[r, c]];
                }
            }
            for o in 0..n_out {
                for i in 0..n_in {
                    let mut sum = Complex::new(T::zero(), T::zero());
                    for k in 0..n_out {
                        sum += cache.inv_buf[[o, k]] * cache.h_ff[[f, k, i]];
                    }
                    cache.h_closed[[f, o, i]] = sum;
                }
            }
        }

        cache.fingerprint = Some(fingerprint);
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn backward_impl(
        &mut self,
        input: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
        grad_input_out: Option<&mut DiffTensor<T>>,
    ) -> Result<(), AutodiffError> {
        let input_shape = input.data.shape();
        let grad_shape = grad_output.data.shape();
        let n_out = self.feedforward.output_channels();
        validate_spectral_gradient_shape("Recursion::backward", input_shape, grad_shape, n_out)?;
        let nb = input_shape[1];
        let n_in = input_shape[2];
        if nb != self.n_bins() {
            return Err(AutodiffError::Message(format!(
                "Recursion::backward: expected {} bins, got {}",
                self.n_bins(),
                nb
            )));
        }
        if n_in != self.feedforward.input_channels() {
            return Err(AutodiffError::Message(format!(
                "Recursion::backward: expected {} input channels, got {n_in}",
                self.feedforward.input_channels()
            )));
        }

        // Compute dL/dH_closed[f, o, i] = sum_b grad_output[b, f, o] * conj(input[b, f, i])
        if input_shape.len() == 3
            && let Some(grad_output_data) = grad_output.data.as_slice()
            && let Some(input_data) = input.data.as_slice()
            && let Some(dl_dh_closed) = self.dl_dh_closed.as_slice_mut()
        {
            let batch = input_shape[0];
            for f in 0..nb {
                for o in 0..n_out {
                    for i in 0..n_in {
                        let mut sum = Complex::new(T::zero(), T::zero());
                        for batch_index in 0..batch {
                            let grad_index = (batch_index * nb + f) * n_out + o;
                            let input_index = (batch_index * nb + f) * n_in + i;
                            sum += grad_output_data[grad_index] * input_data[input_index].conj();
                        }
                        dl_dh_closed[(f * n_out + o) * n_in + i] = sum;
                    }
                }
            }
        } else {
            for f in 0..nb {
                for o in 0..n_out {
                    for i in 0..n_in {
                        let grad_slice = grad_output.data.index_axis(Axis(1), f);
                        let grad_bin = grad_slice.index_axis(Axis(1), o);
                        let input_slice = input.data.index_axis(Axis(1), f);
                        let input_bin = input_slice.index_axis(Axis(1), i);
                        self.dl_dh_closed[[f, o, i]] = grad_bin
                            .iter()
                            .zip(input_bin.iter())
                            .map(|(g, x)| g * x.conj())
                            .sum::<Complex<T>>();
                    }
                }
            }
        }

        // Populate submodule response & upstream gradient buffers under the cache lock.
        {
            let mut cache = self
                .response_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.ensure_cached_response(&mut cache)?;

            let h_ff = &cache.h_ff;
            let h_fb = &cache.h_fb;
            let a_arr = &cache.a_arr;

            let small = n_out <= MAX_STACK_CHANNELS && n_in <= MAX_STACK_CHANNELS;
            let views = small
                .then(|| {
                    Some(FusedBinViews {
                        h_ff: h_ff.as_slice()?,
                        h_fb: h_fb.as_slice()?,
                        a: a_arr.as_slice()?,
                        dl_dh_closed: self.dl_dh_closed.as_slice()?,
                        h_ff_response: self.h_ff_response.data.as_slice_mut()?,
                        h_fb_response: self.h_fb_response.data.as_slice_mut()?,
                        grad_ff: self.grad_ff.data.as_slice_mut()?,
                        grad_fb: self.grad_fb.data.as_slice_mut()?,
                    })
                })
                .flatten();
            if let Some(views) = views {
                fused_backward_bins(views, nb, n_in, n_out);
            } else {
                for f in 0..nb {
                    for i in 0..n_in {
                        for o in 0..n_out {
                            self.h_ff_response.data[[i, f, o]] = h_ff[[f, o, i]];
                        }
                    }
                    for i in 0..n_out {
                        for o in 0..n_out {
                            self.h_fb_response.data[[i, f, o]] = h_fb[[f, o, i]];
                        }
                    }

                    for r in 0..n_out {
                        for c in 0..n_out {
                            self.a_buf[[r, c]] = a_arr[[f, r, c]];
                        }
                    }
                    conj_transpose_into(&self.a_buf, &mut self.a_h_buf);
                    for r in 0..n_out {
                        for c in 0..n_in {
                            self.h_ff_f_buf[[r, c]] = h_ff[[f, r, c]];
                        }
                    }
                    conj_transpose_into(&self.h_ff_f_buf, &mut self.h_ff_h_buf);
                    for r in 0..n_out {
                        for c in 0..n_in {
                            self.dl_dh_closed_f_buf[[r, c]] = self.dl_dh_closed[[f, r, c]];
                        }
                    }

                    // dL/dH_ff[f] = A^H @ dL/dH_closed[f]
                    matmul_into(
                        &self.a_h_buf,
                        &self.dl_dh_closed_f_buf,
                        &mut self.dl_dh_ff_bin_buf,
                    );
                    for o in 0..n_out {
                        for i in 0..n_in {
                            self.grad_ff.data[[i, f, o]] = self.dl_dh_ff_bin_buf[[o, i]];
                        }
                    }

                    // dL/dH_fb[f] = (A^H @ dL/dH_closed[f]) @ H_ff^H @ A^H
                    matmul_into(
                        &self.dl_dh_ff_bin_buf,
                        &self.h_ff_h_buf,
                        &mut self.work2_buf,
                    );
                    matmul_into(&self.work2_buf, &self.a_h_buf, &mut self.work_buf);
                    for r in 0..n_out {
                        for c in 0..n_out {
                            self.grad_fb.data[[c, f, r]] = self.work_buf[[r, c]];
                        }
                    }
                }
            }
        }

        // Backward through feedforward and feedback submodules (dLoss/dInput discarded).
        self.feedforward.backward_params_only(
            &self.identity_ff,
            &self.h_ff_response,
            &self.grad_ff,
        )?;
        self.feedback.backward_params_only(
            &self.identity_fb,
            &self.h_fb_response,
            &self.grad_fb,
        )?;

        if let Some(grad_input_out) = grad_input_out {
            let cache = self
                .response_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let h_closed = &cache.h_closed;
            if input_shape.len() == 3
                && nb > 0
                && n_in > 0
                && n_out > 0
                && let Some(grad_output_data) = grad_output.data.as_slice()
                && let Some(h_closed_data) = h_closed.as_slice()
            {
                reset_buffer(grad_input_out, input_shape);
                if let Some(grad_input_data) = grad_input_out.data.as_slice_mut() {
                    for (grad_batch, gi_batch) in grad_output_data
                        .chunks_exact(nb * n_out)
                        .zip(grad_input_data.chunks_exact_mut(nb * n_in))
                    {
                        for ((grad_frame, gi_frame), h_bin) in grad_batch
                            .chunks_exact(n_out)
                            .zip(gi_batch.chunks_exact_mut(n_in))
                            .zip(h_closed_data.chunks_exact(n_out * n_in))
                        {
                            for (&g, h_row) in grad_frame.iter().zip(h_bin.chunks_exact(n_in)) {
                                for (dst, &h_val) in gi_frame.iter_mut().zip(h_row.iter()) {
                                    *dst += g * h_val.conj();
                                }
                            }
                        }
                    }
                    return Ok(());
                }
            }
            reset_buffer(grad_input_out, input_shape);
            for i in 0..n_in {
                for o in 0..n_out {
                    for f in 0..nb {
                        let h_conj = h_closed[[f, o, i]].conj();
                        let grad_slice = grad_output.data.index_axis(Axis(1), f);
                        let grad_bin = grad_slice.index_axis(Axis(1), o);
                        let mut input_grad_slice = grad_input_out.data.index_axis_mut(Axis(1), f);
                        let mut input_grad_bin = input_grad_slice.index_axis_mut(Axis(1), i);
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
}

impl<T: Scalar> DiffModule<T> for Recursion<T> {
    fn forward(&self, input: &DiffTensor<T>) -> Result<DiffTensor<T>, AutodiffError> {
        let mut out = DiffTensor::zeros(IxDyn(&[]));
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
                "Recursion::forward: input must have at least 3 dimensions, got {:?}",
                input_shape
            )));
        }
        let nb = input_shape[1];
        let n_in = input_shape[2];
        if nb != self.n_bins() {
            return Err(AutodiffError::Message(format!(
                "Recursion::forward: expected {} bins, got {}",
                self.n_bins(),
                nb
            )));
        }
        if n_in != self.feedforward.input_channels() {
            return Err(AutodiffError::Message(format!(
                "Recursion::forward: expected {} input channels, got {}",
                self.feedforward.input_channels(),
                n_in
            )));
        }

        let mut cache = self
            .response_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.ensure_cached_response(&mut cache)?;
        let h_closed = &cache.h_closed;
        let n_out = self.feedforward.output_channels();

        if input_shape.len() == 3
            && nb > 0
            && n_in > 0
            && n_out > 0
            && let Some(input_data) = input.data.as_slice()
            && let Some(h_closed_data) = h_closed.as_slice()
        {
            ensure_buffer_with_axis(out, input_shape, 2, n_out);
            if let Some(output_data) = out.data.as_slice_mut() {
                for (in_batch, out_batch) in input_data
                    .chunks_exact(nb * n_in)
                    .zip(output_data.chunks_exact_mut(nb * n_out))
                {
                    for ((in_frame, out_frame), h_bin) in in_batch
                        .chunks_exact(n_in)
                        .zip(out_batch.chunks_exact_mut(n_out))
                        .zip(h_closed_data.chunks_exact(n_out * n_in))
                    {
                        for (out_val, h_row) in out_frame.iter_mut().zip(h_bin.chunks_exact(n_in)) {
                            let mut sum = Complex::new(T::zero(), T::zero());
                            for (&x, &h_val) in in_frame.iter().zip(h_row.iter()) {
                                sum += x * h_val;
                            }
                            *out_val = sum;
                        }
                    }
                }
                return Ok(());
            }
        }

        crate::module::reset_buffer_with_axis(out, input_shape, 2, n_out);
        for o in 0..n_out {
            for i in 0..n_in {
                for f in 0..nb {
                    let h = h_closed[[f, o, i]];
                    let input_slice = input.data.index_axis(Axis(1), f);
                    let input_bin = input_slice.index_axis(Axis(1), i);
                    let mut output_slice = out.data.index_axis_mut(Axis(1), f);
                    let mut output_bin = output_slice.index_axis_mut(Axis(1), o);
                    for (destination, &source) in output_bin.iter_mut().zip(input_bin.iter()) {
                        *destination += source * h;
                    }
                }
            }
        }
        Ok(())
    }

    fn backward(
        &mut self,
        input: &DiffTensor<T>,
        _output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<DiffTensor<T>, AutodiffError> {
        let mut grad_input = DiffTensor::zeros(IxDyn(&[]));
        self.backward_impl(input, grad_output, Some(&mut grad_input))?;
        Ok(grad_input)
    }

    fn backward_into(
        &mut self,
        input: &DiffTensor<T>,
        _output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
        grad_input_out: &mut DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        self.backward_impl(input, grad_output, Some(grad_input_out))
    }

    fn backward_params_only(
        &mut self,
        input: &DiffTensor<T>,
        _output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        self.backward_impl(input, grad_output, None)
    }

    fn input_channels(&self) -> usize {
        self.feedforward.input_channels()
    }
    fn output_channels(&self) -> usize {
        self.feedforward.output_channels()
    }
    fn n_bins(&self) -> usize {
        self.n_bins()
    }
    fn parameters(&self) -> Vec<&ArrayD<T>> {
        let mut p = Vec::new();
        p.extend(self.feedforward.parameters());
        p.extend(self.feedback.parameters());
        p
    }
    fn parameters_mut(&mut self) -> Vec<&mut ArrayD<T>> {
        let mut p = Vec::new();
        p.extend(self.feedforward.parameters_mut());
        p.extend(self.feedback.parameters_mut());
        p
    }
    fn gradients(&self) -> Vec<&ArrayD<T>> {
        let mut g = Vec::new();
        g.extend(self.feedforward.gradients());
        g.extend(self.feedback.gradients());
        g
    }
    fn zero_grad(&mut self) {
        self.feedforward.zero_grad();
        self.feedback.zero_grad();
    }
    fn fold_parameters(&self, visitor: &mut dyn FnMut(&ArrayD<T>)) {
        self.feedforward.fold_parameters(visitor);
        self.feedback.fold_parameters(visitor);
    }
    fn transfer_response_into(&self, out: &mut Array3<Complex<T>>) -> Result<bool, AutodiffError> {
        let mut cache = self
            .response_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.ensure_cached_response(&mut cache)?;
        if out.dim() != cache.h_closed.dim() {
            *out = Array3::zeros(cache.h_closed.dim());
        }
        out.assign(&cache.h_closed);
        Ok(true)
    }
}
