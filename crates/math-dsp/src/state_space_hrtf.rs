#![forbid(unsafe_code)]

//! Projected Eigensystem Realization Algorithm (ERA) state-space HRTF reduction.
//!
//! Implements loss-free virtual-input projection and balanced Hankel ERA
//! truncation for MIMO head-related impulse response (HRIR) datasets following
//! Pelling & Sarradj (Forum Acusticum 2026, paper `000662`):
//!
//! - Optional `-20 dB` pre-peak ITD extraction and left-alignment (§3.2, §4.2).
//! - Thin SVD of the stacked non-direct Markov matrix `Theta_R in R^{(2s) x m}`
//!   to build an orthonormal virtual-input basis `W_2 in R^{m x q}` with
//!   `q <= min(2s, m)` (Theorem 2.2).
//! - Balanced Hankel ERA realization `(A_r, B_hat_r, C_r, D = h_0)` on projected
//!   Markov parameters `h_hat_k = h_k W_2`, stability verification
//!   (`|lambda_i(A_r)| < 1.0`), and backprojection `B_r = B_hat_r W_2^T`.
//! - Projection-aware a priori Frobenius error bound
//!   `(r + q + 2) * sigma_{r+1}^2` (Theorem 2.3).

use nalgebra::DMatrix;
use rayon::prelude::*;

/// Number of output ears (`p = 2`: left and right).
const NUM_EARS: usize = 2;

/// Projected Hankel SVD outputs: `(U, singular_values, V_top_q_transpose)`.
type HankelSvdFactors = (DMatrix<f64>, Vec<f64>, DMatrix<f64>);

/// Reduced-order MIMO state-space HRTF model identified by loss-free projected ERA.
///
/// Represents the discrete-time linear system with `num_directions` inputs and
/// `num_ears = 2` outputs:
///
/// ```text
/// x[k + 1] = A_r x[k] + B_r u[k]
/// y[k]     = C_r x[k] + D   u[k]
/// ```
///
/// Matrices are stored in row-major order.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedEraHrtf {
    /// State transition matrix `A_r` with shape `[state_order, state_order]`.
    pub a_r: Vec<f64>,
    /// Backprojected input matrix `B_r = B_hat_r * W_2^T` with shape `[state_order, num_directions]`.
    pub b_r: Vec<f64>,
    /// Virtual-input matrix `B_hat_r` with shape `[state_order, virtual_rank_q]`.
    pub b_hat_r: Vec<f64>,
    /// Output matrix `C_r` with shape `[2, state_order]`.
    pub c_r: Vec<f64>,
    /// Direct feedthrough matrix `D = h_0` with shape `[2, num_directions]`.
    pub d: Vec<f64>,
    /// Orthonormal virtual-input projection basis `W_2` with shape `[num_directions, virtual_rank_q]`.
    pub w_2: Vec<f64>,
    /// Realized state order `r`.
    pub state_order: usize,
    /// Virtual-input projection rank `q <= min(2 * non_direct_steps, num_directions)`.
    pub virtual_rank_q: usize,
    /// Number of measured source directions `m`.
    pub num_directions: usize,
    /// Number of output channels (`2`).
    pub num_ears: usize,
    /// Number of non-direct Markov steps `s` retained after optional ITD alignment.
    pub non_direct_steps: usize,
    /// Original HRIR length `N` in samples.
    pub ir_len: usize,
    /// Sampling rate in Hz.
    pub sample_rate: f64,
    /// Whether `-20 dB` pre-peak ITD extraction and left-alignment was enabled.
    pub itd_removed: bool,
    /// Per-direction pre-peak onset delay `[left_samples, right_samples]`.
    pub itds_samples: Vec<[usize; 2]>,
    /// Hankel singular values of `H_0` in descending order.
    pub hankel_singular_values: Vec<f64>,
    /// Theorem 2.3 a priori squared Frobenius error bound `(r + q + 2) * sigma_{r+1}^2`.
    pub error_bound_frobenius_sq: f64,
}

impl ProjectedEraHrtf {
    /// Identify a reduced-order projected ERA state-space model from flattened
    /// MIMO HRIRs of layout `[num_directions][2][ir_len]`.
    ///
    /// # Arguments
    /// * `hrirs` - Flattened HRIR tensor of length `num_directions * 2 * ir_len`.
    /// * `num_directions` - Number of measured directions `m >= 1`.
    /// * `ir_len` - Impulse response length `N >= 2`.
    /// * `sample_rate` - Sample rate in Hz (`> 0`).
    /// * `target_order` - Desired state-space order `r >= 1` (capped by numerical Hankel rank).
    /// * `virtual_rank_q` - Optional virtual-input rank `q` (`None` defaults to `min(2*s, m)`).
    /// * `remove_itd` - Whether to extract and remove `-20 dB` pre-peak onsets before reduction.
    ///
    /// # Errors
    /// Returns an `Err` message if dimensions are invalid, inputs contain
    /// non-finite values, `target_order == 0`, or `virtual_rank_q == Some(0)`.
    pub fn from_hrirs(
        hrirs: &[f64],
        num_directions: usize,
        ir_len: usize,
        sample_rate: f64,
        target_order: usize,
        virtual_rank_q: Option<usize>,
        remove_itd: bool,
    ) -> Result<Self, String> {
        validate_inputs(
            hrirs,
            num_directions,
            ir_len,
            sample_rate,
            target_order,
            virtual_rank_q,
        )?;

        let (aligned, itds_samples, non_direct_steps) =
            prepare_aligned_hrirs(hrirs, num_directions, ir_len, remove_itd);

        // Direct feedthrough D = h_0 in R^{2 x m} (row-major).
        let mut d = Vec::with_capacity(NUM_EARS * num_directions);
        for ear in 0..NUM_EARS {
            for dir in 0..num_directions {
                d.push(aligned[(dir * NUM_EARS + ear) * ir_len]);
            }
        }

        // Stack all s non-direct Markov steps k = 1..=s into Theta_R in R^{(2s) x m}.
        let rows_theta = NUM_EARS * non_direct_steps;
        let theta_r = DMatrix::from_fn(rows_theta, num_directions, |row, col| {
            let k = (row / NUM_EARS) + 1;
            let ear = row % NUM_EARS;
            aligned[(col * NUM_EARS + ear) * ir_len + k]
        });

        let max_q = rows_theta.min(num_directions);
        let q = virtual_rank_q.map_or(max_q, |req| req.min(max_q));

        // Thin SVD of Theta_R to obtain orthonormal W_2 = V_bar[:, 0..q] in R^{m x q}.
        let w2_mat = compute_virtual_basis(&theta_r, q)?;

        // Project all s non-direct Markov parameters at once: H_hat = Theta_R * W_2 in R^{(2s) x q}.
        let h_hat = &theta_r * &w2_mat;

        // Compute thin SVD of projected block Hankel matrix H_0 in R^{(2s) x (q*s)}
        // and extract the first q rows of right singular vectors V needed for B_hat_r.
        let (u_full, hankel_singular_values, v_top_q_t) =
            projected_hankel_svd(&h_hat, non_direct_steps, q)?;

        let sigma_1 = hankel_singular_values.first().copied().unwrap_or(0.0);
        let max_r = target_order.min(hankel_singular_values.len());
        let state_order = if sigma_1 <= 0.0 {
            0
        } else {
            let tol = 1e-14 * sigma_1;
            hankel_singular_values[..max_r]
                .iter()
                .take_while(|&&sv| sv > tol)
                .count()
        };

        let sigma_next = hankel_singular_values
            .get(state_order)
            .copied()
            .unwrap_or(0.0);
        let bound_factor = f64::from(
            u32::try_from(state_order + q + NUM_EARS)
                .map_err(|err| format!("model dimensions exceed u32 range: {err}"))?,
        );
        let error_bound_frobenius_sq = bound_factor * sigma_next * sigma_next;

        if state_order == 0 {
            return Ok(Self {
                a_r: Vec::new(),
                b_r: Vec::new(),
                b_hat_r: Vec::new(),
                c_r: Vec::new(),
                d,
                w_2: matrix_to_row_major(&w2_mat),
                state_order: 0,
                virtual_rank_q: q,
                num_directions,
                num_ears: NUM_EARS,
                non_direct_steps,
                ir_len,
                sample_rate,
                itd_removed: remove_itd,
                itds_samples,
                hankel_singular_values,
                error_bound_frobenius_sq,
            });
        }

        let (a_mat, b_hat_mat, b_mat, c_mat) = build_realization_matrices(
            &u_full,
            &hankel_singular_values,
            &v_top_q_t,
            &w2_mat,
            state_order,
            non_direct_steps,
            q,
        );

        Ok(Self {
            a_r: matrix_to_row_major(&a_mat),
            b_r: matrix_to_row_major(&b_mat),
            b_hat_r: matrix_to_row_major(&b_hat_mat),
            c_r: matrix_to_row_major(&c_mat),
            d,
            w_2: matrix_to_row_major(&w2_mat),
            state_order,
            virtual_rank_q: q,
            num_directions,
            num_ears: NUM_EARS,
            non_direct_steps,
            ir_len,
            sample_rate,
            itd_removed: remove_itd,
            itds_samples,
            hankel_singular_values,
            error_bound_frobenius_sq,
        })
    }

    /// Estimate `-20 dB` pre-peak onset delay in samples (`000662` §3.2 / `pyFAR`).
    ///
    /// Scans backward from the absolute peak sample to find the last sample whose
    /// magnitude is strictly below `0.1 * A_peak` (`-20 dB` relative to peak).
    /// Returns `0` for zero signals or when no pre-peak sample falls below the threshold.
    #[must_use]
    pub fn extract_pre_peak_itd(ir: &[f64]) -> usize {
        if ir.is_empty() {
            return 0;
        }
        let mut peak_idx = 0usize;
        let mut peak_val = 0.0_f64;
        for (idx, &sample) in ir.iter().enumerate() {
            let mag = sample.abs();
            if mag > peak_val {
                peak_val = mag;
                peak_idx = idx;
            }
        }
        if peak_val <= 0.0 {
            return 0;
        }
        let threshold = 0.1 * peak_val;
        for idx in (0..peak_idx).rev() {
            if ir[idx].abs() < threshold {
                return idx;
            }
        }
        0
    }

    /// Advance the MIMO state-space model by one discrete sample without heap allocation.
    ///
    /// `input_u` must have length `num_directions`, while `state` and `next_state`
    /// must each have length `state_order`.
    ///
    /// # Errors
    /// Returns an `Err` if slice lengths do not match the model dimensions.
    pub fn process_frame(
        &self,
        input_u: &[f64],
        state: &mut [f64],
        next_state: &mut [f64],
        output_y: &mut [f64; 2],
    ) -> Result<(), String> {
        let r = self.state_order;
        let m = self.num_directions;
        if input_u.len() != m {
            return Err(format!(
                "input_u length {} does not match num_directions {}",
                input_u.len(),
                m
            ));
        }
        if state.len() != r || next_state.len() != r {
            return Err(format!(
                "state buffers must have length state_order={} (got {}, {})",
                r,
                state.len(),
                next_state.len()
            ));
        }

        for (ear, out) in output_y.iter_mut().enumerate() {
            let c_row = &self.c_r[ear * r..(ear + 1) * r];
            let d_row = &self.d[ear * m..(ear + 1) * m];
            let mut acc = 0.0;
            for (c_val, s_val) in c_row.iter().zip(state.iter()) {
                acc += c_val * s_val;
            }
            for (d_val, u_val) in d_row.iter().zip(input_u.iter()) {
                acc += d_val * u_val;
            }
            *out = acc;
        }

        for (row, next_val) in next_state.iter_mut().enumerate() {
            let a_row = &self.a_r[row * r..(row + 1) * r];
            let b_row = &self.b_r[row * m..(row + 1) * m];
            let mut acc = 0.0;
            for (a_val, s_val) in a_row.iter().zip(state.iter()) {
                acc += a_val * s_val;
            }
            for (b_val, u_val) in b_row.iter().zip(input_u.iter()) {
                acc += b_val * u_val;
            }
            *next_val = acc;
        }

        state.copy_from_slice(next_state);
        Ok(())
    }

    /// Synthesize the aligned (pre-ITD-restoration) impulse response for one
    /// `(direction_idx, ear_idx)` pair into `out` using caller-supplied scratch
    /// buffers of length `state_order`, avoiding all heap allocations.
    ///
    /// # Errors
    /// Returns an `Err` if indices are out of range or scratch buffer lengths
    /// do not match `state_order`.
    pub fn synthesize_aligned_hrir_into(
        &self,
        direction_idx: usize,
        ear_idx: usize,
        out: &mut [f64],
        state_buf: &mut [f64],
        next_state_buf: &mut [f64],
    ) -> Result<(), String> {
        if direction_idx >= self.num_directions {
            return Err(format!(
                "direction_idx {} out of bounds (num_directions={})",
                direction_idx, self.num_directions
            ));
        }
        if ear_idx >= NUM_EARS {
            return Err(format!("ear_idx {ear_idx} must be 0 or 1"));
        }
        let r = self.state_order;
        if state_buf.len() != r || next_state_buf.len() != r {
            return Err(format!("scratch buffers must have length state_order={r}"));
        }
        if out.is_empty() {
            return Ok(());
        }

        let m = self.num_directions;
        out[0] = self.d[ear_idx * m + direction_idx];
        if out.len() == 1 || r == 0 {
            out[1..].fill(0.0);
            return Ok(());
        }

        // x[1] = B_r[:, direction_idx]
        for (row, slot) in state_buf.iter_mut().enumerate() {
            *slot = self.b_r[row * m + direction_idx];
        }

        let c_row = &self.c_r[ear_idx * r..(ear_idx + 1) * r];
        for sample in out.iter_mut().skip(1) {
            let mut y = 0.0;
            for (c_val, s_val) in c_row.iter().zip(state_buf.iter()) {
                y += c_val * s_val;
            }
            *sample = y;

            for (row, next_val) in next_state_buf.iter_mut().enumerate() {
                let a_row = &self.a_r[row * r..(row + 1) * r];
                let mut acc = 0.0;
                for (a_val, s_val) in a_row.iter().zip(state_buf.iter()) {
                    acc += a_val * s_val;
                }
                *next_val = acc;
            }
            state_buf.copy_from_slice(next_state_buf);
        }

        Ok(())
    }

    /// Synthesize the aligned (without ITD shift) impulse response of length `num_samples`.
    ///
    /// # Errors
    /// Returns an `Err` if `direction_idx >= num_directions` or `ear_idx >= 2`.
    pub fn synthesize_aligned_hrir(
        &self,
        direction_idx: usize,
        ear_idx: usize,
        num_samples: usize,
    ) -> Result<Vec<f64>, String> {
        let mut out = vec![0.0; num_samples];
        let mut state = vec![0.0; self.state_order];
        let mut next_state = vec![0.0; self.state_order];
        self.synthesize_aligned_hrir_into(
            direction_idx,
            ear_idx,
            &mut out,
            &mut state,
            &mut next_state,
        )?;
        Ok(out)
    }

    /// Synthesize the impulse response of length `num_samples`, restoring the
    /// extracted `-20 dB` pre-peak ITD delay when `itd_removed` is `true`.
    ///
    /// # Errors
    /// Returns an `Err` if `direction_idx >= num_directions` or `ear_idx >= 2`.
    pub fn synthesize_hrir(
        &self,
        direction_idx: usize,
        ear_idx: usize,
        num_samples: usize,
    ) -> Result<Vec<f64>, String> {
        let aligned = self.synthesize_aligned_hrir(direction_idx, ear_idx, num_samples)?;
        if !self.itd_removed {
            return Ok(aligned);
        }
        let delay = self.itds_samples[direction_idx][ear_idx];
        if delay == 0 {
            return Ok(aligned);
        }
        let mut restored = vec![0.0; num_samples];
        if delay < num_samples {
            let copy_len = num_samples - delay;
            restored[delay..num_samples].copy_from_slice(&aligned[..copy_len]);
        }
        Ok(restored)
    }

    /// Return the maximum pole magnitude `max_i |lambda_i(A_r)|` of the realized
    /// state matrix (always `< 1.0`).
    #[must_use]
    pub fn max_pole_magnitude(&self) -> f64 {
        if self.state_order == 0 {
            return 0.0;
        }
        let a_mat = DMatrix::from_row_slice(self.state_order, self.state_order, &self.a_r);
        max_pole_magnitude_mat(&a_mat)
    }

    /// Compute the unprojected Hankel singular values of `H in R^{(2s) x (ms)}`
    /// for Theorem 2.2 verification.
    ///
    /// # Errors
    /// Returns an `Err` if inputs are invalid or SVD fails.
    pub fn unprojected_hankel_singular_values(
        hrirs: &[f64],
        num_directions: usize,
        ir_len: usize,
        remove_itd: bool,
    ) -> Result<Vec<f64>, String> {
        validate_inputs(hrirs, num_directions, ir_len, 48_000.0, 1, None)?;
        let (aligned, _, s) = prepare_aligned_hrirs(hrirs, num_directions, ir_len, remove_itd);
        let rows = NUM_EARS * s;
        let cols = num_directions * s;

        // Factor wide Hankel matrices via parallel block-sparse TSQR + square SVD of R^T.
        if cols > 2 * rows {
            let (r_mat, _) = hankel_tsqr(s, num_directions, false, |block_col, block| {
                let active_blocks = s - block_col;
                for block_row in 0..active_blocks {
                    let k = block_row + block_col + 1;
                    let row_offset = block_row * NUM_EARS;
                    for dir in 0..num_directions {
                        let base = (dir * NUM_EARS) * ir_len + k;
                        block[(dir, row_offset)] = aligned[base];
                        block[(dir, row_offset + 1)] = aligned[base + ir_len];
                    }
                }
            });
            let r_t = r_mat.transpose();
            let svd = r_t.svd(false, false);
            Ok(svd.singular_values.as_slice().to_vec())
        } else {
            let mut h = DMatrix::<f64>::zeros(rows, cols);
            for block_col in 0..s {
                let col_offset = block_col * num_directions;
                for block_row in 0..s {
                    let k = block_row + block_col + 1;
                    if k > s {
                        break;
                    }
                    let row_offset = block_row * NUM_EARS;
                    for dir in 0..num_directions {
                        let base = (dir * NUM_EARS) * ir_len + k;
                        h[(row_offset, col_offset + dir)] = aligned[base];
                        h[(row_offset + 1, col_offset + dir)] = aligned[base + ir_len];
                    }
                }
            }
            let svd = h.svd(false, false);
            Ok(svd.singular_values.as_slice().to_vec())
        }
    }
}

fn validate_inputs(
    hrirs: &[f64],
    num_directions: usize,
    ir_len: usize,
    sample_rate: f64,
    target_order: usize,
    virtual_rank_q: Option<usize>,
) -> Result<(), String> {
    if num_directions == 0 {
        return Err("num_directions must be at least 1".to_string());
    }
    if ir_len < 2 {
        return Err("ir_len must be at least 2 (direct sample plus >= 1 Markov step)".to_string());
    }
    let expected_len = num_directions
        .checked_mul(NUM_EARS)
        .and_then(|v| v.checked_mul(ir_len))
        .ok_or_else(|| "HRIR buffer dimensions overflow usize".to_string())?;
    if hrirs.len() != expected_len {
        return Err(format!(
            "hrirs length {} does not match num_directions * 2 * ir_len ({expected_len})",
            hrirs.len()
        ));
    }
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Err(format!(
            "sample_rate must be finite and positive, got {sample_rate}"
        ));
    }
    if target_order == 0 {
        return Err("target_order must be at least 1".to_string());
    }
    if virtual_rank_q == Some(0) {
        return Err("virtual_rank_q must be at least 1 when specified".to_string());
    }
    if let Some((idx, &val)) = hrirs.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(format!("non-finite HRIR sample at index {idx}: {val}"));
    }
    Ok(())
}

fn prepare_aligned_hrirs(
    hrirs: &[f64],
    num_directions: usize,
    ir_len: usize,
    remove_itd: bool,
) -> (Vec<f64>, Vec<[usize; 2]>, usize) {
    if !remove_itd {
        return (hrirs.to_vec(), vec![[0, 0]; num_directions], ir_len - 1);
    }

    let mut aligned = vec![0.0; hrirs.len()];
    let mut itds_samples = Vec::with_capacity(num_directions);
    let mut max_nonzero_k = 1usize;

    for dir in 0..num_directions {
        let mut pair = [0usize; 2];
        for (ear, slot) in pair.iter_mut().enumerate() {
            let start = (dir * NUM_EARS + ear) * ir_len;
            let src = &hrirs[start..start + ir_len];
            let delay = ProjectedEraHrtf::extract_pre_peak_itd(src);
            *slot = delay;

            let dst = &mut aligned[start..start + ir_len];
            let copy_len = ir_len - delay;
            dst[..copy_len].copy_from_slice(&src[delay..]);

            if let Some(last_nz) = (1..copy_len).rfind(|&k| dst[k] != 0.0) {
                max_nonzero_k = max_nonzero_k.max(last_nz);
            }
        }
        itds_samples.push(pair);
    }

    (aligned, itds_samples, max_nonzero_k)
}

fn compute_virtual_basis(theta_r: &DMatrix<f64>, q: usize) -> Result<DMatrix<f64>, String> {
    let rows = theta_r.nrows();
    let cols = theta_r.ncols();

    if cols > 2 * rows {
        // Theta_R^T = Q_th * R_th => Theta_R = R_th^T * Q_th^T
        // Right singular basis of Theta_R is Q_th * V_tilde[:, 0..q].
        let qr = theta_r.transpose().qr();
        let q_th = qr.q();
        let r_t = qr.r().transpose();
        let svd = r_t.svd(false, true);
        let v_tilde_t = svd
            .v_t
            .ok_or_else(|| "SVD of Theta_R R^T factor failed to produce V^T".to_string())?;
        Ok(q_th * v_tilde_t.rows(0, q).transpose())
    } else {
        let svd = theta_r.clone().svd(false, true);
        let v_t = svd
            .v_t
            .ok_or_else(|| "SVD of Theta_R failed to produce V^T".to_string())?;
        Ok(v_t.rows(0, q).transpose())
    }
}

/// Parallel block-sparse Tall-Skinny QR (TSQR) for a wide block-Hankel matrix
/// `H^T in R^{(block_rows * s) x (2 * s)}` where block `j in 0..s` has only
/// `2 * (s - j)` nonzero leading columns.
///
/// Returns `(R, q_top)` where `R` is the upper-triangular factor and, when
/// `track_q_top` is `true`, `q_top = Some(Q[0..block_rows, :])`.
fn hankel_tsqr<F>(
    s: usize,
    block_rows: usize,
    track_q_top: bool,
    fill_block: F,
) -> (DMatrix<f64>, Option<DMatrix<f64>>)
where
    F: Fn(usize, &mut DMatrix<f64>) + Sync,
{
    let mut nodes: Vec<(DMatrix<f64>, Option<DMatrix<f64>>)> = (0..s)
        .into_par_iter()
        .map(|block_col| {
            let width = NUM_EARS * (s - block_col);
            let mut block = DMatrix::<f64>::zeros(block_rows, width);
            fill_block(block_col, &mut block);
            let qr = block.qr();
            let q_top = if track_q_top && block_col == 0 {
                Some(qr.q())
            } else {
                None
            };
            (qr.r(), q_top)
        })
        .collect();

    while nodes.len() > 1 {
        let mut pairs = Vec::with_capacity(nodes.len().div_ceil(2));
        let mut iter = nodes.into_iter();
        while let Some(left) = iter.next() {
            pairs.push((left, iter.next()));
        }
        nodes = pairs
            .into_par_iter()
            .map(|(left, right)| match right {
                None => left,
                Some((r_r, _)) => {
                    let (r_l, q_l) = left;
                    let rows_l = r_l.nrows();
                    let rows_r = r_r.nrows();
                    let cols = r_l.ncols().max(r_r.ncols());
                    let mut stacked = DMatrix::<f64>::zeros(rows_l + rows_r, cols);
                    stacked
                        .view_mut((0, 0), (rows_l, r_l.ncols()))
                        .copy_from(&r_l);
                    stacked
                        .view_mut((rows_l, 0), (rows_r, r_r.ncols()))
                        .copy_from(&r_r);
                    let qr = stacked.qr();
                    let r_new = qr.r();
                    let q_new = q_l.map(|q_top| {
                        let q_merge = qr.q();
                        q_top * q_merge.rows(0, rows_l)
                    });
                    (r_new, q_new)
                }
            })
            .collect();
    }

    nodes
        .into_iter()
        .next()
        .unwrap_or_else(|| (DMatrix::<f64>::zeros(0, 0), None))
}

fn projected_hankel_svd(
    h_hat: &DMatrix<f64>,
    s: usize,
    q: usize,
) -> Result<HankelSvdFactors, String> {
    let rows = NUM_EARS * s;
    let cols = q * s;

    if cols > 2 * rows {
        // Factor H_0^T in R^{(q*s) x (2*s)} via parallel block-sparse TSQR,
        // tracking only Q[0..q, :] along the leftmost merge path, then compute
        // SVD(R^T) = U * Sigma * V_tilde^T and V^T[:, 0..q] = V_tilde^T * Q[0..q, :]^T.
        let (r_mat, q_top) = hankel_tsqr(s, q, true, |block_col, block| {
            let active_blocks = s - block_col;
            for block_row in 0..active_blocks {
                let k = block_row + block_col + 1;
                let src_row = (k - 1) * NUM_EARS;
                let dst_row = block_row * NUM_EARS;
                for v_idx in 0..q {
                    block[(v_idx, dst_row)] = h_hat[(src_row, v_idx)];
                    block[(v_idx, dst_row + 1)] = h_hat[(src_row + 1, v_idx)];
                }
            }
        });
        let q_top =
            q_top.ok_or_else(|| "projected Hankel TSQR failed to produce Q_top".to_string())?;
        let r_t = r_mat.transpose();
        let svd = r_t.svd(true, true);
        let u = svd
            .u
            .ok_or_else(|| "projected Hankel SVD failed to produce U".to_string())?;
        let v_tilde_t = svd
            .v_t
            .ok_or_else(|| "projected Hankel SVD failed to produce V^T".to_string())?;
        let v_top_q_t = &v_tilde_t * q_top.transpose();
        Ok((u, svd.singular_values.as_slice().to_vec(), v_top_q_t))
    } else {
        let mut h0 = DMatrix::<f64>::zeros(rows, cols);
        for block_col in 0..s {
            let col_offset = block_col * q;
            for block_row in 0..s {
                let k = block_row + block_col + 1;
                if k > s {
                    break;
                }
                let src_row = (k - 1) * NUM_EARS;
                let dst_row = block_row * NUM_EARS;
                for v_idx in 0..q {
                    h0[(dst_row, col_offset + v_idx)] = h_hat[(src_row, v_idx)];
                    h0[(dst_row + 1, col_offset + v_idx)] = h_hat[(src_row + 1, v_idx)];
                }
            }
        }
        let svd = h0.svd(true, true);
        let u = svd
            .u
            .ok_or_else(|| "projected Hankel SVD failed to produce U".to_string())?;
        let v_t = svd
            .v_t
            .ok_or_else(|| "projected Hankel SVD failed to produce V^T".to_string())?;
        let v_top_q_t = v_t.columns(0, q).into_owned();
        Ok((u, svd.singular_values.as_slice().to_vec(), v_top_q_t))
    }
}

fn build_realization_matrices(
    u_full: &DMatrix<f64>,
    hankel_singular_values: &[f64],
    v_top_q_t: &DMatrix<f64>,
    w2_mat: &DMatrix<f64>,
    state_order: usize,
    non_direct_steps: usize,
    q: usize,
) -> (DMatrix<f64>, DMatrix<f64>, DMatrix<f64>, DMatrix<f64>) {
    let mut sqrt_sigma = Vec::with_capacity(state_order);
    let mut inv_sqrt_sigma = Vec::with_capacity(state_order);
    for &sv in &hankel_singular_values[..state_order] {
        let root = sv.sqrt();
        sqrt_sigma.push(root);
        inv_sqrt_sigma.push(1.0 / root);
    }

    // C_r = U_r[0..2, :] * Sigma_r^{1/2} in R^{2 x r}.
    let u_r = u_full.columns(0, state_order);
    let mut c_mat = DMatrix::<f64>::zeros(NUM_EARS, state_order);
    for ear in 0..NUM_EARS {
        for col in 0..state_order {
            c_mat[(ear, col)] = u_r[(ear, col)] * sqrt_sigma[col];
        }
    }

    // B_hat_r = Sigma_r^{1/2} * V_r^T[:, 0..q] in R^{r x q}.
    let mut b_hat_mat = DMatrix::<f64>::zeros(state_order, q);
    for row in 0..state_order {
        for col in 0..q {
            b_hat_mat[(row, col)] = sqrt_sigma[row] * v_top_q_t[(row, col)];
        }
    }

    // For s x s zero-extended block Hankel matrices H_0, H_1:
    // H_1 shifts H_0 up by p = 2 rows and zero-pads the bottom 2 rows, so
    // A_r = Sigma_r^{-1/2} * U_r^T * H_1 * V_r * Sigma_r^{-1/2}
    //     = Sigma_r^{-1/2} * (U_r[0..2(s-1), :]^T * U_r[2..2s, :]) * Sigma_r^{1/2}.
    let mut a_mat = if non_direct_steps <= 1 {
        DMatrix::<f64>::zeros(state_order, state_order)
    } else {
        let shift_rows = NUM_EARS * (non_direct_steps - 1);
        let u_top = u_r.rows(0, shift_rows);
        let u_bot = u_r.rows(NUM_EARS, shift_rows);
        let mut a_tilde = u_top.transpose() * u_bot;
        for row in 0..state_order {
            for col in 0..state_order {
                a_tilde[(row, col)] *= inv_sqrt_sigma[row] * sqrt_sigma[col];
            }
        }
        a_tilde
    };

    enforce_pole_stability(&mut a_mat);

    // Backproject B_r = B_hat_r * W_2^T in R^{r x m}.
    let b_mat = &b_hat_mat * w2_mat.transpose();
    (a_mat, b_hat_mat, b_mat, c_mat)
}

fn max_pole_magnitude_mat(a_mat: &DMatrix<f64>) -> f64 {
    if a_mat.nrows() == 0 {
        return 0.0;
    }
    let eigs = a_mat.clone().complex_eigenvalues();
    eigs.iter().map(|c| c.norm()).fold(0.0_f64, f64::max)
}

fn enforce_pole_stability(a_mat: &mut DMatrix<f64>) {
    if a_mat.nrows() == 0 {
        return;
    }
    let max_mag = max_pole_magnitude_mat(a_mat);
    if max_mag >= 1.0 - 1e-12 {
        let scale = (1.0 - 1e-10) / max_mag;
        *a_mat *= scale;
    }
}

fn matrix_to_row_major(mat: &DMatrix<f64>) -> Vec<f64> {
    let nrows = mat.nrows();
    let ncols = mat.ncols();
    let mut out = Vec::with_capacity(nrows * ncols);
    for row in 0..nrows {
        for col in 0..ncols {
            out.push(mat[(row, col)]);
        }
    }
    out
}

#[cfg(test)]
fn eval_markov_frobenius_error(model: &ProjectedEraHrtf, reference_aligned: &[f64]) -> f64 {
    let m = model.num_directions;
    let s = model.non_direct_steps;
    let n = model.ir_len;
    let max_k = 2 * s - 1;
    let r = model.state_order;

    let a_mat = DMatrix::from_row_slice(r, r, &model.a_r);
    let b_mat = DMatrix::from_row_slice(r, m, &model.b_r);
    let c_mat = DMatrix::from_row_slice(NUM_EARS, r, &model.c_r);

    let mut total_sq = 0.0;
    let mut state_mat = b_mat; // A_r^{k-1} * B_r at k = 1
    for k in 1..=max_k {
        let h_model = &c_mat * &state_mat; // 2 x m
        for dir in 0..m {
            for ear in 0..NUM_EARS {
                let ref_val = if k < n {
                    reference_aligned[(dir * NUM_EARS + ear) * n + k]
                } else {
                    0.0
                };
                let diff = h_model[(ear, dir)] - ref_val;
                total_sq += diff * diff;
            }
        }
        if k < max_k {
            state_mat = &a_mat * &state_mat;
        }
    }
    total_sq
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_f64_u32(val: usize) -> f64 {
        f64::from(u32::try_from(val).expect("value fits in u32"))
    }

    /// Generate a deterministic synthetic MIMO HRIR dataset with realistic
    /// direction-dependent resonances, head-shadowing, and ITD delays.
    fn make_synthetic_hrirs(
        num_directions: usize,
        ir_len: usize,
        with_itd: bool,
    ) -> (Vec<f64>, Vec<[usize; 2]>) {
        let mut hrirs = vec![0.0; num_directions * NUM_EARS * ir_len];
        let mut true_delays = Vec::with_capacity(num_directions);
        let m_f64 = to_f64_u32(num_directions);

        for dir in 0..num_directions {
            let az = 2.0 * std::f64::consts::PI * to_f64_u32(dir) / m_f64;
            let el = 0.35 * (3.0 * az).sin();

            // Smooth direction-dependent modal mixture (common acoustical poles + directional residues)
            let w1 = 0.14 + 0.02 * az.cos();
            let w2 = 0.39 + 0.03 * el.sin();
            let w3 = 0.72 + 0.04 * (2.0 * az).sin();
            let r1 = 0.90_f64;
            let r2 = 0.87_f64;
            let r3 = 0.82_f64;

            let mut pair = [0usize; 2];
            for (ear, slot) in pair.iter_mut().enumerate() {
                let ear_sign = if ear == 0 { 1.0 } else { -1.0 };
                let delay = if with_itd {
                    let itd_offset = (10.0 - 8.0 * ear_sign * az.sin()).round();
                    #[allow(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "clamped to [2.0, 22.0] non-negative integer range"
                    )]
                    let d_idx = itd_offset.clamp(2.0, 22.0) as usize;
                    d_idx
                } else {
                    0usize
                };
                *slot = delay;

                let gain_l = 1.0 + 0.35 * ear_sign * az.sin();
                let gain_2 = 0.65 * (az + ear_sign * 0.7).cos();
                let gain_3 = 0.40 * (2.0 * az - ear_sign * 0.4).sin() + 0.25 * el.cos();

                let dst = &mut hrirs
                    [(dir * NUM_EARS + ear) * ir_len..(dir * NUM_EARS + ear + 1) * ir_len];
                for (n, sample) in dst.iter_mut().enumerate() {
                    if n >= delay {
                        let t = to_f64_u32(n - delay);
                        let env = (-0.035 * t).exp();
                        let val = gain_l * r1.powf(t) * (w1 * t + 0.2).cos()
                            + gain_2 * r2.powf(t) * (w2 * t).sin()
                            + gain_3 * r3.powf(t) * (w3 * t + 0.5).cos();
                        *sample = env * val;
                    }
                }
            }
            true_delays.push(pair);
        }

        (hrirs, true_delays)
    }

    #[test]
    fn test_pre_peak_itd_extraction_accuracy() {
        // Delayed damped impulse with known onset at sample 18
        let mut ir = vec![0.0; 129];
        for (n, sample) in ir.iter_mut().enumerate().skip(18) {
            let t = to_f64_u32(n - 18);
            *sample = (-0.08 * t).exp() * (0.4 * t).cos();
        }
        let onset = ProjectedEraHrtf::extract_pre_peak_itd(&ir);
        assert!(
            onset.abs_diff(18) <= 1,
            "expected onset within 1 sample of 18, got {onset}"
        );

        // Zero signal and immediate-peak edge cases
        assert_eq!(ProjectedEraHrtf::extract_pre_peak_itd(&[0.0; 16]), 0);
        assert_eq!(ProjectedEraHrtf::extract_pre_peak_itd(&[1.0, 0.5, 0.1]), 0);
        assert_eq!(ProjectedEraHrtf::extract_pre_peak_itd(&[0.2, 1.0, 0.1]), 0);
        assert_eq!(
            ProjectedEraHrtf::extract_pre_peak_itd(&[0.0, 0.01, 0.05, 0.3, 1.0, 0.4]),
            2
        );
    }

    #[test]
    fn test_theorem_2_2_and_2_3_synthetic_m360_s128() {
        let m = 360usize;
        let s = 128usize;
        let ir_len = s + 1; // h_0 plus s = 128 non-direct Markov steps
        let (hrirs, _) = make_synthetic_hrirs(m, ir_len, false);

        let unprojected_sv =
            ProjectedEraHrtf::unprojected_hankel_singular_values(&hrirs, m, ir_len, false)
                .expect("unprojected Hankel SVD should succeed");

        let q = 2 * s;
        for &r in &[8usize, 16, 32] {
            let model =
                ProjectedEraHrtf::from_hrirs(&hrirs, m, ir_len, 48_000.0, r, Some(q), false)
                    .expect("projected ERA should succeed");

            assert_eq!(model.num_directions, m);
            assert_eq!(model.num_ears, 2);
            assert_eq!(model.non_direct_steps, s);
            assert_eq!(model.virtual_rank_q, q);
            assert_eq!(model.state_order, r);

            // Theorem 2.2: All nonzero Hankel singular values at q = 2s match unprojected SVD <= 1e-10 rel err.
            let sigma_1 = unprojected_sv[0];
            assert!(sigma_1 > 0.0);
            for (idx, (&proj, &unproj)) in model
                .hankel_singular_values
                .iter()
                .zip(unprojected_sv.iter())
                .enumerate()
            {
                let norm_diff = (proj - unproj).abs() / sigma_1;
                assert!(
                    norm_diff <= 1e-13,
                    "Hankel singular value {idx} normalized error {norm_diff} > 1e-13 (proj={proj}, unproj={unproj}, sigma_1={sigma_1})"
                );
                if unproj > 1e-6 * sigma_1 {
                    let rel_err = (proj - unproj).abs() / unproj;
                    assert!(
                        rel_err <= 1e-10,
                        "Hankel singular value {idx} rel error {rel_err} > 1e-10 (proj={proj}, unproj={unproj})"
                    );
                }
            }

            // Pole stability guard: |lambda_i(A_r)| < 1.0
            let max_pole = model.max_pole_magnitude();
            assert!(
                max_pole < 1.0,
                "expected all poles strictly inside unit circle, got max_pole={max_pole}"
            );

            // Theorem 2.3: empirical Frobenius error <= (r + q + 2) * sigma_{r+1}^2
            let emp_err_sq = eval_markov_frobenius_error(&model, &hrirs);
            assert!(
                emp_err_sq <= model.error_bound_frobenius_sq * (1.0 + 1e-12),
                "Theorem 2.3 violated at r={r}: empirical={emp_err_sq}, bound={}",
                model.error_bound_frobenius_sq
            );
        }
    }

    #[test]
    fn test_itd_removal_improves_singular_value_decay_and_restores_delay() {
        let m = 72usize;
        let ir_len = 97usize;
        let (hrirs, true_delays) = make_synthetic_hrirs(m, ir_len, true);

        let orig = ProjectedEraHrtf::from_hrirs(&hrirs, m, ir_len, 48_000.0, 20, None, false)
            .expect("original-delay ERA");
        let aligned = ProjectedEraHrtf::from_hrirs(&hrirs, m, ir_len, 48_000.0, 20, None, true)
            .expect("ITD-removed ERA");

        // Verify ITD estimates match true delays within 1 sample.
        for (dir, (&est_pair, &true_pair)) in aligned
            .itds_samples
            .iter()
            .zip(true_delays.iter())
            .enumerate()
        {
            for ear in 0..2 {
                assert!(
                    est_pair[ear].abs_diff(true_pair[ear]) <= 1,
                    "dir {dir} ear {ear}: estimated ITD {} vs true {}",
                    est_pair[ear],
                    true_pair[ear]
                );
            }
        }

        // Normalized singular values decay faster with ITD alignment (000662 §4.2).
        let orig_ratio = orig.hankel_singular_values[20] / orig.hankel_singular_values[0];
        let aligned_ratio = aligned.hankel_singular_values[20] / aligned.hankel_singular_values[0];
        assert!(
            aligned_ratio < orig_ratio,
            "expected faster singular value decay after ITD removal: aligned={aligned_ratio}, orig={orig_ratio}"
        );

        // Restoring ITD shifts the peak back near the original arrival time.
        let restored = aligned.synthesize_hrir(10, 0, ir_len).unwrap();
        let restored_onset = ProjectedEraHrtf::extract_pre_peak_itd(&restored);
        assert!(
            restored_onset.abs_diff(true_delays[10][0]) <= 2,
            "restored onset {restored_onset} too far from true {}",
            true_delays[10][0]
        );
    }

    #[test]
    fn test_process_frame_and_scratch_synthesis_zero_alloc_equivalence() {
        let m = 24usize;
        let ir_len = 33usize;
        let (hrirs, _) = make_synthetic_hrirs(m, ir_len, false);
        let model = ProjectedEraHrtf::from_hrirs(&hrirs, m, ir_len, 44_100.0, 12, None, false)
            .expect("model");

        let dir = 7usize;
        let synth_l = model.synthesize_aligned_hrir(dir, 0, ir_len).unwrap();
        let synth_r = model.synthesize_aligned_hrir(dir, 1, ir_len).unwrap();

        let mut u = vec![0.0; m];
        let mut state = vec![0.0; model.state_order];
        let mut next_state = vec![0.0; model.state_order];
        let mut y = [0.0; 2];

        for k in 0..ir_len {
            u.fill(0.0);
            if k == 0 {
                u[dir] = 1.0;
            }
            model
                .process_frame(&u, &mut state, &mut next_state, &mut y)
                .unwrap();
            assert!((y[0] - synth_l[k]).abs() < 1e-13);
            assert!((y[1] - synth_r[k]).abs() < 1e-13);
        }
    }

    #[test]
    fn test_edge_cases_and_validation() {
        // Validation errors
        let _ = ProjectedEraHrtf::from_hrirs(&[], 0, 4, 48_000.0, 2, None, false).unwrap_err();
        let _ =
            ProjectedEraHrtf::from_hrirs(&[1.0, 2.0], 1, 1, 48_000.0, 1, None, false).unwrap_err();
        let _ =
            ProjectedEraHrtf::from_hrirs(&[0.0; 7], 1, 4, 48_000.0, 1, None, false).unwrap_err();
        let _ =
            ProjectedEraHrtf::from_hrirs(&[0.0; 8], 1, 4, -48_000.0, 1, None, false).unwrap_err();
        let _ =
            ProjectedEraHrtf::from_hrirs(&[0.0; 8], 1, 4, 48_000.0, 0, None, false).unwrap_err();
        let _ =
            ProjectedEraHrtf::from_hrirs(&[0.0; 8], 1, 4, 48_000.0, 1, Some(0), false).unwrap_err();
        let _ = ProjectedEraHrtf::from_hrirs(
            &[0.0, f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            1,
            4,
            48_000.0,
            1,
            None,
            false,
        )
        .unwrap_err();

        // Pure direct feedthrough (h_k = 0 for k >= 1)
        let mut feedthrough = vec![0.0; 3 * 2 * 4];
        feedthrough[0] = 0.5;
        feedthrough[4] = -0.25;
        let model =
            ProjectedEraHrtf::from_hrirs(&feedthrough, 3, 4, 48_000.0, 4, None, false).unwrap();
        assert_eq!(model.state_order, 0);
        assert_eq!(model.max_pole_magnitude(), 0.0);
        let ir0 = model.synthesize_hrir(0, 0, 4).unwrap();
        assert_eq!(ir0, vec![0.5, 0.0, 0.0, 0.0]);
        let ir1 = model.synthesize_hrir(0, 1, 4).unwrap();
        assert_eq!(ir1, vec![-0.25, 0.0, 0.0, 0.0]);

        // Minimal length ir_len = 2 (s = 1)
        let ir_s1 = vec![0.1, 0.8, -0.2, 0.4, 0.3, -0.5, 0.2, 0.1];
        let model_s1 =
            ProjectedEraHrtf::from_hrirs(&ir_s1, 2, 2, 48_000.0, 2, None, false).unwrap();
        assert_eq!(model_s1.non_direct_steps, 1);
        assert!(model_s1.max_pole_magnitude() < 1.0);
    }
}
