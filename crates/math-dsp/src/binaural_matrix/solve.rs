use super::transfer_matrix_bin::TransferMatrixBin;
use super::transfer_matrix_bin::position_errors;
use super::types::MatrixInverseBin;
use nalgebra::DMatrix;
use num_complex::Complex64;

/// Solve a regularized binaural inverse for one frequency bin.
///
/// Minimizes `sum_p ||H_p F - target||^2 + beta ||F||^2`.
/// `target` is row-major with shape `num_ears x num_ears`; pass identity for
/// ordinary cross-talk cancellation.
pub fn solve_regularized_inverse_bin(
    positions: &[TransferMatrixBin],
    target: &[Complex64],
    beta: f64,
    max_gain_db: Option<f64>,
) -> Result<MatrixInverseBin, String> {
    let weights = vec![1.0; positions.len()];
    solve_weighted_regularized_inverse_bin(positions, &weights, target, beta, max_gain_db)
}

/// Solve a weighted regularized binaural inverse for one frequency bin.
///
/// Each position contributes `weights[p] * ||H_p F - target||^2`.
pub fn solve_weighted_regularized_inverse_bin(
    positions: &[TransferMatrixBin],
    weights: &[f64],
    target: &[Complex64],
    beta: f64,
    max_gain_db: Option<f64>,
) -> Result<MatrixInverseBin, String> {
    let first = positions
        .first()
        .ok_or_else(|| "at least one transfer matrix position is required".to_string())?;
    if weights.len() != positions.len() {
        return Err(format!(
            "weights len {} != positions len {}",
            weights.len(),
            positions.len()
        ));
    }
    if target.len() != first.num_ears * first.num_ears {
        return Err(format!(
            "target has {} entries, expected {}",
            target.len(),
            first.num_ears * first.num_ears
        ));
    }
    if beta < 0.0 || !beta.is_finite() {
        return Err("beta must be finite and non-negative".to_string());
    }
    if let Some(db) = max_gain_db
        && !db.is_finite()
    {
        return Err("max_gain_db must be finite".to_string());
    }
    if target
        .iter()
        .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err("target entries must be finite".to_string());
    }

    for (idx, matrix) in positions.iter().enumerate() {
        if !weights[idx].is_finite() || weights[idx] < 0.0 {
            return Err("weights must be finite and non-negative".to_string());
        }
        if matrix.num_ears != first.num_ears || matrix.num_speakers != first.num_speakers {
            return Err("all transfer matrices must have the same shape".to_string());
        }
        if matrix
            .values
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err("transfer matrix entries must be finite".to_string());
        }
    }

    let speakers = first.num_speakers;
    let ears = first.num_ears;
    if speakers == 0 || ears == 0 {
        return Err("transfer matrix dimensions must be non-zero".to_string());
    }
    let target_matrix = DMatrix::from_row_slice(ears, ears, target);
    // Copy each position's transfer matrix once and reuse it across solver and error passes.
    let h_matrices: Vec<DMatrix<Complex64>> =
        positions.iter().map(TransferMatrixBin::as_matrix).collect();

    // Build stacked weighted data operator A_data = [sqrt(w_p) * H_p] for active (w_p > 0)
    // positions to measure multi-position conditioning without squaring kappa(H).
    let active_indices: Vec<usize> = weights
        .iter()
        .enumerate()
        .filter_map(|(i, &w)| (w > 0.0).then_some(i))
        .collect();
    let active_rows = active_indices.len() * ears;
    let mut a_data = DMatrix::<Complex64>::zeros(active_rows, speakers);
    for (block_idx, &pos_idx) in active_indices.iter().enumerate() {
        let sqrt_w = weights[pos_idx].sqrt();
        let row_offset = block_idx * ears;
        let h = &h_matrices[pos_idx];
        for r in 0..ears {
            for c in 0..speakers {
                a_data[(row_offset + r, c)] = h[(r, c)] * sqrt_w;
            }
        }
    }

    let (max_sv, min_sv, system_cond) = if active_rows == 0 {
        (0.0, 0.0, f64::INFINITY)
    } else {
        let svd = a_data.svd(false, false);
        let mut max_s = 0.0_f64;
        let mut min_s = f64::INFINITY;
        for &s in svd.singular_values.iter() {
            if !s.is_finite() {
                return Err("non-finite singular value in transfer operator".to_string());
            }
            if s > max_s {
                max_s = s;
            }
            if s < min_s {
                min_s = s;
            }
        }
        // An operator with fewer rows than speakers has nullspace -> min_sv = 0.
        if active_rows < speakers {
            min_s = 0.0;
        }
        let cond = if min_s > 0.0 && max_s.is_finite() {
            max_s / min_s
        } else {
            f64::INFINITY
        };
        (max_s, min_s, cond)
    };

    // Effective conditioning of the regularized stacked operator [A_data; sqrt(beta)*I].
    let max_aug_sv = (max_sv * max_sv + beta).sqrt();
    let min_aug_sv = (min_sv * min_sv + beta).sqrt();
    let aug_cond = if min_aug_sv > 0.0 {
        max_aug_sv / min_aug_sv
    } else {
        f64::INFINITY
    };

    // Fast Hermitian Cholesky path when the augmented operator is well-conditioned
    // (avoids kappa^2 normal-equation precision loss); otherwise fall back to a
    // direct stacked SVD least-squares solve on [A_data; sqrt(beta) I].
    let cholesky_solution = if aug_cond < 1e6 && max_aug_sv > 0.0 {
        let mut normal = DMatrix::<Complex64>::zeros(speakers, speakers);
        let mut rhs = DMatrix::<Complex64>::zeros(speakers, ears);
        for &pos_idx in &active_indices {
            let h = &h_matrices[pos_idx];
            let h_h = h.adjoint();
            let w = Complex64::new(weights[pos_idx], 0.0);
            normal += (&h_h * h) * w;
            rhs += (h_h * &target_matrix) * w;
        }
        for idx in 0..speakers {
            normal[(idx, idx)] += Complex64::new(beta, 0.0);
        }
        normal.cholesky().map(|chol| chol.solve(&rhs))
    } else {
        None
    };

    let mut inverse = if let Some(sol) = cholesky_solution {
        sol
    } else {
        if active_rows == 0 {
            if beta > 0.0 {
                DMatrix::<Complex64>::zeros(speakers, ears)
            } else {
                return Err("regularized normal matrix is singular".to_string());
            }
        } else {
            let extra_rows = if beta > 0.0 { speakers } else { 0 };
            let total_rows = active_rows + extra_rows;
            let mut a_aug = DMatrix::<Complex64>::zeros(total_rows, speakers);
            let mut b_aug = DMatrix::<Complex64>::zeros(total_rows, ears);

            for (block_idx, &pos_idx) in active_indices.iter().enumerate() {
                let sqrt_w = weights[pos_idx].sqrt();
                let row_offset = block_idx * ears;
                let h = &h_matrices[pos_idx];
                for r in 0..ears {
                    for c in 0..speakers {
                        a_aug[(row_offset + r, c)] = h[(r, c)] * sqrt_w;
                    }
                    for c in 0..ears {
                        b_aug[(row_offset + r, c)] = target_matrix[(r, c)] * sqrt_w;
                    }
                }
            }
            if beta > 0.0 {
                let sqrt_beta = Complex64::new(beta.sqrt(), 0.0);
                for idx in 0..speakers {
                    a_aug[(active_rows + idx, idx)] = sqrt_beta;
                }
            }

            let svd = a_aug.svd(true, true);
            let sv_tol = f64::EPSILON * max_aug_sv * (total_rows.max(speakers) as f64);
            if beta == 0.0
                && (total_rows < speakers
                    || svd.singular_values.len() < speakers
                    || svd
                        .singular_values
                        .iter()
                        .any(|&s| !s.is_finite() || s <= sv_tol))
            {
                return Err("regularized normal matrix is singular".to_string());
            }
            svd.solve(&b_aug, sv_tol)
                .map_err(|_| "regularized normal matrix is singular".to_string())?
        }
    };

    if let Some(max_gain_db) = max_gain_db {
        let max_gain = 10.0_f64.powf(max_gain_db / 20.0);
        for value in inverse.iter_mut() {
            let mag = value.norm();
            if mag > max_gain && mag > 0.0 {
                *value *= max_gain / mag;
            }
        }
    }

    let mut position_errors = Vec::with_capacity(positions.len());
    for h in &h_matrices {
        let delivered = h * &inverse;
        let mut position_error = 0.0;
        let mut count = 0usize;
        for row in 0..ears {
            for col in 0..ears {
                position_error += (delivered[(row, col)] - target_matrix[(row, col)]).norm_sqr();
                count += 1;
            }
        }
        position_errors.push(if count == 0 {
            0.0
        } else {
            position_error / count as f64
        });
    }

    let mut values = Vec::with_capacity(speakers * ears);
    for row in 0..speakers {
        for col in 0..ears {
            values.push(inverse[(row, col)]);
        }
    }

    let reconstruction_error = if position_errors.is_empty() {
        0.0
    } else {
        position_errors.iter().sum::<f64>() / position_errors.len() as f64
    };
    let worst_position_error = position_errors.iter().copied().fold(0.0, f64::max);

    Ok(MatrixInverseBin {
        values,
        condition_number: system_cond,
        reconstruction_error,
        worst_position_error,
    })
}

/// Approximate a minimax binaural inverse with iterative worst-position reweighting.
///
/// The exact minimax problem is convex but requires a constrained optimizer. This
/// routine keeps the closed-form weighted Tikhonov solve and repeatedly increases
/// weights for positions whose reconstruction error is close to the current
/// worst case. It returns the lowest worst-position solution encountered.
pub fn solve_minimax_regularized_inverse_bin(
    positions: &[TransferMatrixBin],
    target: &[Complex64],
    beta: f64,
    max_gain_db: Option<f64>,
    iterations: usize,
) -> Result<MatrixInverseBin, String> {
    if positions.is_empty() {
        return Err("at least one transfer matrix position is required".to_string());
    }
    let iterations = iterations.max(1);
    let mut weights = vec![1.0; positions.len()];
    let mut best =
        solve_weighted_regularized_inverse_bin(positions, &weights, target, beta, max_gain_db)?;

    for _ in 1..iterations {
        let errors = position_errors(positions, &best.values, target)?;
        let worst = errors.iter().copied().fold(0.0, f64::max).max(1e-18);
        for (weight, error) in weights.iter_mut().zip(errors) {
            let ratio = (error / worst).clamp(0.0, 1.0);
            *weight = (*weight * (1.0 + 2.0 * ratio * ratio)).clamp(1e-6, 1e6);
        }
        // Renormalize weights to mean 1.0 so Tikhonov regularization beta stays invariant.
        let mean_weight = weights.iter().sum::<f64>() / weights.len() as f64;
        if mean_weight > 0.0 && mean_weight.is_finite() {
            for weight in &mut weights {
                *weight /= mean_weight;
            }
        }
        let candidate =
            solve_weighted_regularized_inverse_bin(positions, &weights, target, beta, max_gain_db)?;
        if candidate.worst_position_error < best.worst_position_error {
            best = candidate;
        }
    }

    Ok(best)
}

const MIN_CTC_DENOM: f64 = 1e-30;
const MAX_CTC_SEPARATION_DB: f64 = 120.0;

#[inline]
fn singular_filter_gain(sigma: f64, beta: f64) -> f64 {
    if sigma <= 0.0 {
        0.0
    } else {
        sigma / (sigma * sigma + beta).max(MIN_CTC_DENOM)
    }
}

/// Predict expected crosstalk cancellation (CTC) channel separation in dB under
/// uncorrelated circular-symmetric complex plant perturbations.
///
/// Implements Veronesi, Fazi, and Hollebon (FA2026 `000545`, Eq. 11-14):
/// `zeta_m = sigma_m / (sigma_m^2 + beta)`, and
/// `CTCL(beta, s^2) = 10 * log10(E[|p1|^2] / E[|p2|^2])`.
///
/// Degenerate denominators are clamped at `1e-30`, and singular ideal separation
/// (when `E[|p2|^2] <= 1e-30` while `E[|p1|^2] > 1e-30`) is capped at `120.0 dB`.
/// Zero-signal or non-finite inputs return `0.0 dB`.
#[must_use]
pub fn expected_ctc_separation_db(
    sigma1: f64,
    sigma2: f64,
    beta: f64,
    mismatch_variance_s2: f64,
) -> f64 {
    if !sigma1.is_finite()
        || !sigma2.is_finite()
        || !beta.is_finite()
        || !mismatch_variance_s2.is_finite()
    {
        return 0.0;
    }

    let s1 = sigma1.max(0.0);
    let s2 = sigma2.max(0.0);
    let reg = beta.max(0.0);
    let var = mismatch_variance_s2.max(0.0);

    let z1 = singular_filter_gain(s1, reg);
    let z2 = singular_filter_gain(s2, reg);

    let bright = s1 * z1 + s2 * z2;
    let dark = s1 * z1 - s2 * z2;
    let perturbation = 0.5 * var * (z1 * z1 + z2 * z2);

    let num = 0.25 * bright * bright + perturbation;
    let den = 0.25 * dark * dark + perturbation;

    if num <= MIN_CTC_DENOM && den <= MIN_CTC_DENOM {
        return 0.0;
    }
    if den <= MIN_CTC_DENOM {
        return MAX_CTC_SEPARATION_DB;
    }

    let ratio = (num / den).max(1.0);
    (10.0 * ratio.log10()).min(MAX_CTC_SEPARATION_DB)
}

/// Compute the Tikhonov regularization parameter `beta` maximizing expected CTC
/// separation `CTCL(beta, s^2)` (`000545` §3), optionally subject to a maximum
/// filter gain constraint `||zeta||_inf <= 10^(max_gain_db / 20)`.
///
/// For `sigma1 > 0`, `sigma2 > 0`, and `mismatch_variance_s2 > 0`, `CTCL(beta, s^2)`
/// is unimodal on `[0, infinity)` with a unique stationary point
/// `beta* in (0, sigma1 * sigma2)` solving the exact rational derivative condition.
/// When `max_gain_db` imposes a higher regularization floor `beta_min`, the
/// constrained optimum is `max(beta*, beta_min)`.
#[must_use]
pub fn optimal_ctc_beta(
    sigma1: f64,
    sigma2: f64,
    mismatch_variance_s2: f64,
    max_gain_db: Option<f64>,
) -> f64 {
    if !sigma1.is_finite() || !sigma2.is_finite() || !mismatch_variance_s2.is_finite() {
        return 0.0;
    }

    let s1 = sigma1.max(0.0);
    let s2 = sigma2.max(0.0);
    let var = mismatch_variance_s2.max(0.0);

    let beta_min = match max_gain_db {
        Some(db) if db.is_finite() => {
            let max_gain = 10.0_f64.powf(db / 20.0).max(MIN_CTC_DENOM);
            let floor1 = if s1 > 0.0 {
                (s1 / max_gain - s1 * s1).max(0.0)
            } else {
                0.0
            };
            let floor2 = if s2 > 0.0 {
                (s2 / max_gain - s2 * s2).max(0.0)
            } else {
                0.0
            };
            floor1.max(floor2)
        }
        _ => 0.0,
    };

    if s1 <= 0.0 || s2 <= 0.0 || var <= 0.0 {
        return beta_min;
    }

    let scale = s1.max(s2).max(var.sqrt());
    let a = s1 / scale;
    let b = s2 / scale;
    let v = var / (scale * scale);

    let ab = a * b;
    let half_ab = 0.5 * ab;
    let disc = (half_ab * half_ab + v * (0.5 * (a * a + b * b) + v)).sqrt();
    let denom = half_ab + disc;
    let beta_hat = if denom > 0.0 { (v * ab) / denom } else { 0.0 };
    let beta_star = beta_hat * (scale * scale);

    beta_star.max(beta_min)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eq11_reference_ctcl_db(sigma1: f64, sigma2: f64, beta: f64, s2: f64) -> f64 {
        let z1 = sigma1 / (sigma1 * sigma1 + beta);
        let z2 = sigma2 / (sigma2 * sigma2 + beta);
        let num = 0.25 * (sigma1 * z1 + sigma2 * z2).powi(2) + 0.5 * s2 * (z1 * z1 + z2 * z2);
        let den = 0.25 * (sigma1 * z1 - sigma2 * z2).powi(2) + 0.5 * s2 * (z1 * z1 + z2 * z2);
        10.0 * (num / den).log10()
    }

    fn golden_section_beta(sigma1: f64, sigma2: f64, s2: f64, lo: f64, hi: f64) -> f64 {
        let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
        let mut a = lo.ln();
        let mut b = hi.ln();
        let mut c = b - phi * (b - a);
        let mut d = a + phi * (b - a);
        let mut fc = expected_ctc_separation_db(sigma1, sigma2, c.exp(), s2);
        let mut fd = expected_ctc_separation_db(sigma1, sigma2, d.exp(), s2);

        for _ in 0..140 {
            if fc < fd {
                a = c;
                c = d;
                fc = fd;
                d = a + phi * (b - a);
                fd = expected_ctc_separation_db(sigma1, sigma2, d.exp(), s2);
            } else {
                b = d;
                d = c;
                fd = fc;
                c = b - phi * (b - a);
                fc = expected_ctc_separation_db(sigma1, sigma2, c.exp(), s2);
            }
        }
        (0.5 * (a + b)).exp()
    }

    #[test]
    fn expected_ctc_separation_matches_eq11_reference() {
        let cases = [
            (1.0, 0.2, 0.01, 0.01),
            (1.2, 0.05, 0.001, 0.0025),
            (0.85, 0.35, 0.1, 0.04),
            (2.0, 0.01, 0.005, 1e-4),
            (0.4, 0.38, 0.0, 0.02),
            (1.5, 0.75, 0.25, 0.5),
        ];

        for (sigma1, sigma2, beta, s2) in cases {
            let got = expected_ctc_separation_db(sigma1, sigma2, beta, s2);
            let expected = eq11_reference_ctcl_db(sigma1, sigma2, beta, s2);
            assert!(
                (got - expected).abs() < 1e-10,
                "mismatch for ({sigma1}, {sigma2}, {beta}, {s2}): got {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn optimal_ctc_beta_matches_golden_section_and_dominates_sweep() {
        let cases = [
            (1.0, 0.2, 0.01),
            (1.0, 0.05, 0.001),
            (0.8, 0.01, 1e-5),
            (2.5, 0.5, 0.2),
            (0.3, 0.25, 0.05),
            (1.2, 0.001, 0.1),
            (1.0, 0.1, 10.0),
        ];

        for (sigma1, sigma2, s2) in cases {
            let beta_star = optimal_ctc_beta(sigma1, sigma2, s2, None);
            let beta_gs = golden_section_beta(sigma1, sigma2, s2, 1e-12, 100.0);
            let rel_err = (beta_star - beta_gs).abs() / beta_gs;
            assert!(
                rel_err < 1e-6,
                "relative error too high for ({sigma1}, {sigma2}, {s2}): beta*={beta_star}, gs={beta_gs}, rel={rel_err}"
            );

            let opt_ctcl = expected_ctc_separation_db(sigma1, sigma2, beta_star, s2);
            for exp in -12..=4 {
                for mult in [1.0, 2.0, 5.0] {
                    let beta = mult * 10.0_f64.powi(exp);
                    let ctcl = expected_ctc_separation_db(sigma1, sigma2, beta, s2);
                    assert!(
                        opt_ctcl + 1e-12 >= ctcl,
                        "CTCL(beta*)={opt_ctcl} < CTCL({beta})={ctcl} for ({sigma1}, {sigma2}, {s2})"
                    );
                }
            }
            let ctcl_zero = expected_ctc_separation_db(sigma1, sigma2, 0.0, s2);
            assert!(opt_ctcl + 1e-12 >= ctcl_zero);
        }
    }

    #[test]
    fn ctc_edge_cases_zero_variance_equal_singular_values_and_ill_conditioned() {
        // 1. s^2 = 0 with unequal singular values: optimal beta is 0.0
        let beta_zero_var = optimal_ctc_beta(1.0, 0.25, 0.0, None);
        assert!(beta_zero_var.abs() < 1e-15);
        let sep_zero_var = expected_ctc_separation_db(1.0, 0.25, beta_zero_var, 0.0);
        // At beta = 0, s1*z1 = 1, s2*z2 = 1 => bright = 2, dark = 0 => capped at 120 dB
        assert!((sep_zero_var - 120.0).abs() < 1e-12);

        // With beta > 0 and s^2 = 0, separation is finite and decreases as beta grows
        let sep_b1 = expected_ctc_separation_db(1.0, 0.25, 0.01, 0.0);
        let sep_b2 = expected_ctc_separation_db(1.0, 0.25, 0.1, 0.0);
        assert!(sep_b1 > sep_b2);
        assert!((sep_b1 - eq11_reference_ctcl_db(1.0, 0.25, 0.01, 0.0)).abs() < 1e-10);

        // 2. sigma1 == sigma2: CTCL is invariant across finite beta and capped at 120 dB when s^2 = 0
        let sep_eq_ideal = expected_ctc_separation_db(0.8, 0.8, 0.0, 0.0);
        assert!((sep_eq_ideal - 120.0).abs() < 1e-12);
        let beta_eq = optimal_ctc_beta(0.8, 0.8, 0.02, None);
        assert!(beta_eq.is_finite() && beta_eq > 0.0);
        let sep_eq_opt = expected_ctc_separation_db(0.8, 0.8, beta_eq, 0.02);
        let sep_eq_other = expected_ctc_separation_db(0.8, 0.8, 0.5, 0.02);
        assert!((sep_eq_opt - sep_eq_other).abs() < 1e-12);

        // 3. Ill-conditioned sigma2 << sigma1: beta* lies strictly in (0, sigma1 * sigma2)
        let (s1_ill, s2_ill, var_ill) = (1.5, 1e-4, 1e-3);
        let beta_ill = optimal_ctc_beta(s1_ill, s2_ill, var_ill, None);
        assert!(beta_ill > 0.0 && beta_ill < s1_ill * s2_ill);
        let sep_ill_opt = expected_ctc_separation_db(s1_ill, s2_ill, beta_ill, var_ill);
        let sep_ill_zero = expected_ctc_separation_db(s1_ill, s2_ill, 0.0, var_ill);
        let sep_ill_large = expected_ctc_separation_db(s1_ill, s2_ill, 1.0, var_ill);
        assert!(sep_ill_opt > sep_ill_zero);
        assert!(sep_ill_opt > sep_ill_large);

        // 4. Degenerate zero singular values and non-finite inputs
        assert!(expected_ctc_separation_db(0.0, 0.0, 0.0, 0.0).abs() < 1e-15);
        assert!(expected_ctc_separation_db(1.0, 0.0, 0.01, 0.05).abs() < 1e-15);
        assert!(expected_ctc_separation_db(f64::NAN, 0.5, 0.01, 0.01).abs() < 1e-15);
        assert!(optimal_ctc_beta(0.0, 0.0, 0.01, None).abs() < 1e-15);
        assert!(optimal_ctc_beta(f64::NAN, 0.5, 0.01, None).abs() < 1e-15);
    }

    #[test]
    fn optimal_ctc_beta_respects_max_gain_db_floor() {
        let sigma1 = 1.0;
        let sigma2 = 0.2;
        let s2 = 0.01;
        let unconstrained = optimal_ctc_beta(sigma1, sigma2, s2, None);

        // Tight gain limit (6 dB -> max_gain ~ 1.995) forces a higher beta floor
        let tight_db = 6.0;
        let max_gain = 10.0_f64.powf(tight_db / 20.0);
        let constrained = optimal_ctc_beta(sigma1, sigma2, s2, Some(tight_db));
        assert!(constrained > unconstrained);

        let z1 = singular_filter_gain(sigma1, constrained);
        let z2 = singular_filter_gain(sigma2, constrained);
        assert!(z1 <= max_gain + 1e-12);
        assert!(z2 <= max_gain + 1e-12);

        // Verify constrained optimum beats any higher beta
        let sep_constrained = expected_ctc_separation_db(sigma1, sigma2, constrained, s2);
        for factor in [1.05, 1.5, 2.0, 5.0, 10.0] {
            let sep_higher = expected_ctc_separation_db(sigma1, sigma2, constrained * factor, s2);
            assert!(sep_constrained + 1e-12 >= sep_higher);
        }

        // Loose gain limit (40 dB) does not bind when unconstrained gain is smaller
        let loose = optimal_ctc_beta(sigma1, sigma2, s2, Some(40.0));
        assert!((loose - unconstrained).abs() < 1e-15);

        // Binding via sigma1 when sigma1 / max_gain - sigma1^2 > sigma2 / max_gain - sigma2^2
        let beta_s1_bound = optimal_ctc_beta(0.5, 0.1, 0.0, Some(0.0));
        assert!((beta_s1_bound - 0.25).abs() < 1e-12);
        assert!(singular_filter_gain(0.5, beta_s1_bound) <= 1.0 + 1e-12);
        assert!(singular_filter_gain(0.1, beta_s1_bound) <= 1.0 + 1e-12);
    }
}
