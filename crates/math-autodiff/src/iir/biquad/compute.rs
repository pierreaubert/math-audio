use super::misc::{
    raw_to_gain_db_derivative_f64, raw_to_gain_db_f64, raw_to_q_derivative_f64, raw_to_q_f64,
    sigmoid_derivative_from_output_f64, sigmoid_f64,
};
use super::section_coeffs::SectionCoeffs;
use crate::dual::Dual;
use math_audio_iir_fir::BiquadFilterType;
use std::f64::consts::{PI, SQRT_2};

/// Compute `w / sin(w)` and `d(w / sin(w)) / dw` with Taylor fallback near `w = 0`.
#[inline]
fn sinc_inv_and_deriv(w: f64) -> (f64, f64) {
    if w.abs() < 1e-4 {
        let w2 = w * w;
        let w_over_sin = 1.0 + w2 / 6.0 + (7.0 / 360.0) * w2 * w2;
        let deriv = w / 3.0 + (w * w2) / 45.0;
        (w_over_sin, deriv)
    } else {
        let (sn, cs) = w.sin_cos();
        (w / sn, (sn - w * cs) / (sn * sn))
    }
}

/// Compute normalized RBJ lowpass or highpass coefficients without gradients.
pub(super) fn compute_lowpass_highpass_coeffs(
    fc: f64,
    gain: f64,
    fs: f64,
    highpass: bool,
) -> ([f64; 3], [f64; 3]) {
    let omega = 2.0 * PI * fc / fs;
    let (sn, cs) = omega.sin_cos();
    let q = 1.0 / SQRT_2;
    let alpha = sn / (2.0 * q);

    let (b0, b1, b2) = if highpass {
        let c_half = (0.5 * omega).cos();
        let c2 = c_half * c_half;
        (c2, -2.0 * c2, c2)
    } else {
        let s_half = (0.5 * omega).sin();
        let s2 = s_half * s_half;
        (s2, 2.0 * s2, s2)
    };
    let a0 = 1.0 + alpha;
    let a1 = -2.0 * cs;
    let a2 = 1.0 - alpha;

    let inv_a0 = 1.0 / a0;
    (
        [b0 * gain * inv_a0, b1 * gain * inv_a0, b2 * gain * inv_a0],
        [1.0, a1 * inv_a0, a2 * inv_a0],
    )
}

/// Compute normalized RBJ lowpass or highpass coefficients and physical
/// parameter gradients (`fc`, `gain`).
pub(super) fn compute_lowpass_highpass(
    fc: f64,
    gain: f64,
    fs: f64,
    highpass: bool,
) -> SectionCoeffs {
    let omega = 2.0 * PI * fc / fs;
    let (sn, cs) = omega.sin_cos();
    let q = 1.0 / SQRT_2;
    let alpha = sn / (2.0 * q);

    let (b0, b1, b2) = if highpass {
        let c_half = (0.5 * omega).cos();
        let c2 = c_half * c_half;
        (c2, -2.0 * c2, c2)
    } else {
        let s_half = (0.5 * omega).sin();
        let s2 = s_half * s_half;
        (s2, 2.0 * s2, s2)
    };
    let a0 = 1.0 + alpha;
    let a1 = -2.0 * cs;
    let a2 = 1.0 - alpha;

    let domega_dfc = 2.0 * PI / fs;
    let dcs_dfc = -sn * domega_dfc;
    let dsn_dfc = cs * domega_dfc;
    let dalpha_dfc = dsn_dfc / (2.0 * q);

    let (db0_dfc, db1_dfc, db2_dfc) = if highpass {
        (0.5 * dcs_dfc, -dcs_dfc, 0.5 * dcs_dfc)
    } else {
        (-0.5 * dcs_dfc, -dcs_dfc, -0.5 * dcs_dfc)
    };
    let da0_dfc = dalpha_dfc;
    let da1_dfc = -2.0 * dcs_dfc;
    let da2_dfc = -dalpha_dfc;

    let b0_g = b0 * gain;
    let b1_g = b1 * gain;
    let b2_g = b2 * gain;

    let a0_sq = a0 * a0;
    let b0_n = b0_g / a0;
    let b1_n = b1_g / a0;
    let b2_n = b2_g / a0;
    let a1_n = a1 / a0;
    let a2_n = a2 / a0;

    let db0_g_dfc = db0_dfc * gain;
    let db1_g_dfc = db1_dfc * gain;
    let db2_g_dfc = db2_dfc * gain;

    let db0_n_dfc = (db0_g_dfc * a0 - b0_g * da0_dfc) / a0_sq;
    let db1_n_dfc = (db1_g_dfc * a0 - b1_g * da0_dfc) / a0_sq;
    let db2_n_dfc = (db2_g_dfc * a0 - b2_g * da0_dfc) / a0_sq;
    let da1_n_dfc = (da1_dfc * a0 - a1 * da0_dfc) / a0_sq;
    let da2_n_dfc = (da2_dfc * a0 - a2 * da0_dfc) / a0_sq;

    let db0_n_dgain = b0 / a0;
    let db1_n_dgain = b1 / a0;
    let db2_n_dgain = b2 / a0;

    let mut coeffs = SectionCoeffs::zeros();
    coeffs.b = [b0_n, b1_n, b2_n];
    coeffs.a = [1.0, a1_n, a2_n];
    coeffs.db_dparam = [
        [db0_n_dfc, db0_n_dgain, 0.0],
        [db1_n_dfc, db1_n_dgain, 0.0],
        [db2_n_dfc, db2_n_dgain, 0.0],
    ];
    coeffs.da_dparam = [
        [0.0, 0.0, 0.0],
        [da1_n_dfc, 0.0, 0.0],
        [da2_n_dfc, 0.0, 0.0],
    ];
    coeffs
}

/// Compute normalized RBJ bandpass coefficients without gradients.
pub(super) fn compute_bandpass_coeffs(
    fc1: f64,
    fc2: f64,
    gain: f64,
    fs: f64,
) -> ([f64; 3], [f64; 3]) {
    let omega_c = 2.0 * PI * (fc1 * fc2).sqrt() / fs;
    let bw = (fc2 / fc1).log2();

    let (sn_c, cs_c) = omega_c.sin_cos();
    let (w_over_sin, _) = sinc_inv_and_deriv(omega_c);
    let c = std::f64::consts::LN_2 * 0.5;
    let alpha = sn_c * (c * bw * w_over_sin).sinh();

    let b0 = alpha;
    let b2 = -alpha;
    let a0 = 1.0 + alpha;
    let a1 = -2.0 * cs_c;
    let a2 = 1.0 - alpha;

    let inv_a0 = 1.0 / a0;
    (
        [b0 * gain * inv_a0, 0.0, b2 * gain * inv_a0],
        [1.0, a1 * inv_a0, a2 * inv_a0],
    )
}

/// Compute normalized RBJ bandpass coefficients and physical parameter gradients.
pub(super) fn compute_bandpass(fc1: f64, fc2: f64, gain: f64, fs: f64) -> SectionCoeffs {
    let omega_c = 2.0 * PI * (fc1 * fc2).sqrt() / fs;
    let bw = (fc2 / fc1).log2();

    let (sn_c, cs_c) = omega_c.sin_cos();
    let (w_over_sin, d_w_over_sin_dw) = sinc_inv_and_deriv(omega_c);
    let c = std::f64::consts::LN_2 * 0.5;
    let u = c * bw * w_over_sin;
    let sh_u = u.sinh();
    let ch_u = u.cosh();
    let alpha = sn_c * sh_u;

    let b0 = alpha;
    let b2 = -alpha;
    let a0 = 1.0 + alpha;
    let a1 = -2.0 * cs_c;
    let a2 = 1.0 - alpha;

    let b0_g = b0 * gain;
    let b2_g = b2 * gain;

    let a0_sq = a0 * a0;
    let b0_n = b0_g / a0;
    let b2_n = b2_g / a0;
    let a1_n = a1 / a0;
    let a2_n = a2 / a0;

    let domega_c_dfc1 = omega_c / (2.0 * fc1);
    let domega_c_dfc2 = omega_c / (2.0 * fc2);
    let dbw_dfc1 = -1.0 / (fc1 * std::f64::consts::LN_2);
    let dbw_dfc2 = 1.0 / (fc2 * std::f64::consts::LN_2);

    let dalpha_dfc = |domega_c_dfc: f64, dbw_dfc: f64| {
        let du_dfc = c * (dbw_dfc * w_over_sin + bw * d_w_over_sin_dw * domega_c_dfc);
        cs_c * domega_c_dfc * sh_u + sn_c * ch_u * du_dfc
    };
    let dalpha_dfc1 = dalpha_dfc(domega_c_dfc1, dbw_dfc1);
    let dalpha_dfc2 = dalpha_dfc(domega_c_dfc2, dbw_dfc2);

    let da1_dfc1 = 2.0 * sn_c * domega_c_dfc1;
    let da1_dfc2 = 2.0 * sn_c * domega_c_dfc2;

    let db0_g_dfc1 = dalpha_dfc1 * gain;
    let db2_g_dfc1 = -dalpha_dfc1 * gain;
    let db0_g_dfc2 = dalpha_dfc2 * gain;
    let db2_g_dfc2 = -dalpha_dfc2 * gain;

    let db0_n_dfc1 = (db0_g_dfc1 * a0 - b0_g * dalpha_dfc1) / a0_sq;
    let db2_n_dfc1 = (db2_g_dfc1 * a0 - b2_g * dalpha_dfc1) / a0_sq;
    let da1_n_dfc1 = (da1_dfc1 * a0 - a1 * dalpha_dfc1) / a0_sq;
    let da2_n_dfc1 = (-dalpha_dfc1 * a0 - a2 * dalpha_dfc1) / a0_sq;

    let db0_n_dfc2 = (db0_g_dfc2 * a0 - b0_g * dalpha_dfc2) / a0_sq;
    let db2_n_dfc2 = (db2_g_dfc2 * a0 - b2_g * dalpha_dfc2) / a0_sq;
    let da1_n_dfc2 = (da1_dfc2 * a0 - a1 * dalpha_dfc2) / a0_sq;
    let da2_n_dfc2 = (-dalpha_dfc2 * a0 - a2 * dalpha_dfc2) / a0_sq;

    let db0_n_dgain = b0 / a0;
    let db2_n_dgain = b2 / a0;

    let mut coeffs = SectionCoeffs::zeros();
    coeffs.b = [b0_n, 0.0, b2_n];
    coeffs.a = [1.0, a1_n, a2_n];
    coeffs.db_dparam = [
        [db0_n_dfc1, db0_n_dfc2, db0_n_dgain],
        [0.0, 0.0, 0.0],
        [db2_n_dfc1, db2_n_dfc2, db2_n_dgain],
    ];
    coeffs.da_dparam = [
        [0.0, 0.0, 0.0],
        [da1_n_dfc1, da1_n_dfc2, 0.0],
        [da2_n_dfc1, da2_n_dfc2, 0.0],
    ];
    coeffs
}

/// Evaluate RBJ/matched biquad coefficients in forward-mode `Dual<f64, P>`.
///
/// Handles `Peak`, `Lowshelf`, `Highshelf`, `Notch`, `AllPass`,
/// `HighpassVariableQ`, `LowshelfOrf`, `HighshelfOrf`, and `PeakMatched`.
#[allow(
    clippy::too_many_lines,
    reason = "single dispatch covering all 9 dual-differentiated BiquadFilterType formulas"
)]
fn compute_filter_dual<const P: usize>(
    filter_type: BiquadFilterType,
    fc_d: Dual<f64, P>,
    q_d: Dual<f64, P>,
    gain_db_d: Dual<f64, P>,
    fs: f64,
) -> ([Dual<f64, P>; 3], [Dual<f64, P>; 3]) {
    let omega = fc_d.scale(2.0 * PI / fs);
    let (sn, cs) = omega.sin_cos();
    let (s_half, c_half) = omega.scale(0.5).sin_cos();
    let s_half_sq = s_half * s_half;
    let c_half_sq = c_half * c_half;
    let alpha = sn / q_d.scale(2.0);

    let one = Dual::one();
    let two = Dual::from_f64(2.0);
    let neg_two = Dual::from_f64(-2.0);
    let eight = Dual::from_f64(8.0);

    let (b_un, a_un) = match filter_type {
        BiquadFilterType::Peak => {
            let a = Dual::exp_base(10.0, gain_db_d.scale(1.0 / 40.0));
            let b0 = one + alpha * a;
            let b1 = neg_two * cs;
            let b2 = one - alpha * a;
            let a0 = one + alpha / a;
            let a1 = neg_two * cs;
            let a2 = one - alpha / a;
            ([b0, b1, b2], [a0, a1, a2])
        }
        BiquadFilterType::Lowshelf => {
            let a = Dual::exp_base(10.0, gain_db_d.scale(1.0 / 40.0));
            let bsn = two * a.sqrt() * alpha;
            let two_ap1_m_am1_cs = two * (c_half_sq + a * s_half_sq);
            let two_ap1_p_am1_cs = two * (a * c_half_sq + s_half_sq);
            let two_am1_m_ap1_cs = two * (a * s_half_sq - c_half_sq);
            let two_am1_p_ap1_cs = two * (a * c_half_sq - s_half_sq);
            let b0 = a * (two_ap1_m_am1_cs + bsn);
            let b1 = two * a * two_am1_m_ap1_cs;
            let b2 = a * (two_ap1_m_am1_cs - bsn);
            let a0 = two_ap1_p_am1_cs + bsn;
            let a1 = neg_two * two_am1_p_ap1_cs;
            let a2 = two_ap1_p_am1_cs - bsn;
            ([b0, b1, b2], [a0, a1, a2])
        }
        BiquadFilterType::Highshelf => {
            let a = Dual::exp_base(10.0, gain_db_d.scale(1.0 / 40.0));
            let bsn = two * a.sqrt() * alpha;
            let two_ap1_m_am1_cs = two * (c_half_sq + a * s_half_sq);
            let two_ap1_p_am1_cs = two * (a * c_half_sq + s_half_sq);
            let two_am1_m_ap1_cs = two * (a * s_half_sq - c_half_sq);
            let two_am1_p_ap1_cs = two * (a * c_half_sq - s_half_sq);
            let b0 = a * (two_ap1_p_am1_cs + bsn);
            let b1 = neg_two * a * two_am1_p_ap1_cs;
            let b2 = a * (two_ap1_p_am1_cs - bsn);
            let a0 = two_ap1_m_am1_cs + bsn;
            let a1 = two * two_am1_m_ap1_cs;
            let a2 = two_ap1_m_am1_cs - bsn;
            ([b0, b1, b2], [a0, a1, a2])
        }
        BiquadFilterType::Notch => {
            let b1 = neg_two * cs;
            ([one, b1, one], [one + alpha, b1, one - alpha])
        }
        BiquadFilterType::AllPass => {
            let b1 = neg_two * cs;
            (
                [one - alpha, b1, one + alpha],
                [one + alpha, b1, one - alpha],
            )
        }
        BiquadFilterType::HighpassVariableQ => {
            let b0 = c_half_sq;
            let b1 = neg_two * c_half_sq;
            let b2 = c_half_sq;
            ([b0, b1, b2], [one + alpha, neg_two * cs, one - alpha])
        }
        BiquadFilterType::LowshelfOrf => {
            let a = Dual::exp_base(10.0, gain_db_d.scale(1.0 / 40.0));
            let ap1 = a + one;
            let am1 = a - one;
            let beta = (a + a).sqrt();
            let two_ap1_p_am1_cs = two * (a * c_half_sq + s_half_sq);
            let a0 = two_ap1_p_am1_cs + beta * sn;
            let a1 = neg_two * (am1 + ap1 * cs);
            let a2 = two_ap1_p_am1_cs - beta * sn;
            let sum_b = eight * a * a * s_half_sq;
            let diff_b = eight * a * c_half_sq;
            let p = (sum_b + diff_b).scale(0.5);
            let d = two * a * beta * sn;
            (
                [
                    (p + d).scale(0.5),
                    (sum_b - diff_b).scale(0.5),
                    (p - d).scale(0.5),
                ],
                [a0, a1, a2],
            )
        }
        BiquadFilterType::HighshelfOrf => {
            let a = Dual::exp_base(10.0, gain_db_d.scale(1.0 / 40.0));
            let ap1 = a + one;
            let am1 = a - one;
            let beta = (a + a).sqrt();
            let two_ap1_m_am1_cs = two * (c_half_sq + a * s_half_sq);
            let a0 = two_ap1_m_am1_cs + beta * sn;
            let a1 = two * (am1 - ap1 * cs);
            let a2 = two_ap1_m_am1_cs - beta * sn;
            let sum_b = eight * a * s_half_sq;
            let diff_b = eight * a * a * c_half_sq;
            let p = (sum_b + diff_b).scale(0.5);
            let d = two * a * beta * sn;
            (
                [
                    (p + d).scale(0.5),
                    (sum_b - diff_b).scale(0.5),
                    (p - d).scale(0.5),
                ],
                [a0, a1, a2],
            )
        }
        BiquadFilterType::PeakMatched => {
            let is_cut = gain_db_d.val < 0.0;
            let gain_abs_db = if is_cut { -gain_db_d } else { gain_db_d };
            let gain = Dual::exp_base(10.0, gain_abs_db.scale(1.0 / 20.0));
            let gain_sq = gain * gain;
            let sigma = omega / q_d.scale(2.0);
            let r = (-sigma).exp();
            let one_minus_r = if sigma.val.abs() < 1e-4 {
                sigma
                    * (one
                        - sigma.scale(0.5)
                            * (one - sigma.scale(1.0 / 3.0) * (one - sigma.scale(0.25))))
            } else {
                one - r
            };
            let one_minus_r_sq = one_minus_r * (one + r);
            let p = one + r * r;
            let pole_b1 = neg_two * r * cs;
            let real_over_sin = one_minus_r * one_minus_r * cs / sn;
            let d = (gain_sq * one_minus_r_sq * one_minus_r_sq
                + (gain_sq - one) * real_over_sin * real_over_sin)
                .sqrt();
            let boost_b0 = (p + d).scale(0.5);
            let boost_b2 = (p - d).scale(0.5);
            if is_cut {
                ([one, pole_b1, r * r], [boost_b0, pole_b1, boost_b2])
            } else {
                ([boost_b0, pole_b1, boost_b2], [one, pole_b1, r * r])
            }
        }
        BiquadFilterType::Lowpass | BiquadFilterType::Highpass | BiquadFilterType::Bandpass => {
            unreachable!("handled by dedicated Lowpass/Highpass/Bandpass routines")
        }
    };

    let norm = a_un[0];
    if norm.val.abs() < 1e-15 {
        return (
            [one, Dual::zero(), Dual::zero()],
            [one, Dual::zero(), Dual::zero()],
        );
    }
    (
        [b_un[0] / norm, b_un[1] / norm, b_un[2] / norm],
        [one, a_un[1] / norm, a_un[2] / norm],
    )
}

/// Compute normalized RBJ/matched coefficients without gradients.
pub(super) fn compute_q_filter_coeffs(
    filter_type: BiquadFilterType,
    fc: f64,
    q: f64,
    gain_db: f64,
    fs: f64,
) -> ([f64; 3], [f64; 3]) {
    let (b_d, a_d) = compute_filter_dual::<0>(
        filter_type,
        Dual::constant(fc),
        Dual::constant(q),
        Dual::constant(gain_db),
        fs,
    );
    (
        [b_d[0].val, b_d[1].val, b_d[2].val],
        [a_d[0].val, a_d[1].val, a_d[2].val],
    )
}

/// Compute normalized RBJ/matched coefficients and physical parameter gradients.
///
/// The returned `db_dparam` / `da_dparam` columns are `[fc, q, gain_db]`.
pub(super) fn compute_q_filter(
    filter_type: BiquadFilterType,
    fc: f64,
    q: f64,
    gain_db: f64,
    fs: f64,
) -> SectionCoeffs {
    let (b_d, a_d) = compute_filter_dual::<3>(
        filter_type,
        Dual::variable(fc, 0),
        Dual::variable(q, 1),
        Dual::variable(gain_db, 2),
        fs,
    );

    let mut coeffs = SectionCoeffs::zeros();
    for tap in 0..3 {
        coeffs.b[tap] = b_d[tap].val;
        coeffs.a[tap] = a_d[tap].val;
        for p in 0..3 {
            coeffs.db_dparam[tap][p] = b_d[tap].eps[p];
            coeffs.da_dparam[tap][p] = a_d[tap].eps[p];
        }
    }
    coeffs
}

/// Evaluate normalized `(b, a)` coefficients in `f64` from raw section parameters.
pub(super) fn eval_section_coeffs_f64(
    filter_type: BiquadFilterType,
    fs: f64,
    raw: &[f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let half_fs = fs * 0.5;
    match filter_type {
        BiquadFilterType::Lowpass | BiquadFilterType::Highpass => {
            let fc = sigmoid_f64(raw[0]) * half_fs;
            let gain = raw[1];
            compute_lowpass_highpass_coeffs(fc, gain, fs, filter_type == BiquadFilterType::Highpass)
        }
        BiquadFilterType::Bandpass => {
            let fc1_norm = sigmoid_f64(raw[0]);
            let fc2_norm = sigmoid_f64(raw[1]);
            let (fc_low_norm, fc_high_norm) = if fc1_norm <= fc2_norm {
                (fc1_norm, fc2_norm)
            } else {
                (fc2_norm, fc1_norm)
            };
            compute_bandpass_coeffs(fc_low_norm * half_fs, fc_high_norm * half_fs, raw[2], fs)
        }
        BiquadFilterType::Peak
        | BiquadFilterType::Lowshelf
        | BiquadFilterType::Highshelf
        | BiquadFilterType::PeakMatched => {
            let fc = sigmoid_f64(raw[0]) * half_fs;
            let q = raw_to_q_f64(raw[1]);
            let gain_db = raw_to_gain_db_f64(raw[2]);
            compute_q_filter_coeffs(filter_type, fc, q, gain_db, fs)
        }
        BiquadFilterType::Notch
        | BiquadFilterType::AllPass
        | BiquadFilterType::HighpassVariableQ => {
            let fc = sigmoid_f64(raw[0]) * half_fs;
            let q = raw_to_q_f64(raw[1]);
            compute_q_filter_coeffs(filter_type, fc, q, 0.0, fs)
        }
        BiquadFilterType::LowshelfOrf | BiquadFilterType::HighshelfOrf => {
            let fc = sigmoid_f64(raw[0]) * half_fs;
            let gain_db = raw_to_gain_db_f64(raw[1]);
            compute_q_filter_coeffs(filter_type, fc, 1.0, gain_db, fs)
        }
    }
}

/// Evaluate normalized `(b, a)` coefficients and raw-parameter gradients in `f64`.
pub(super) fn eval_section_coeffs_and_grads_f64(
    filter_type: BiquadFilterType,
    fs: f64,
    raw: &[f64; 3],
) -> SectionCoeffs {
    let half_fs = fs * 0.5;
    match filter_type {
        BiquadFilterType::Lowpass | BiquadFilterType::Highpass => {
            let fc_norm = sigmoid_f64(raw[0]);
            let fc = fc_norm * half_fs;
            let gain = raw[1];
            let mut c =
                compute_lowpass_highpass(fc, gain, fs, filter_type == BiquadFilterType::Highpass);
            let dfc_dfc_raw = sigmoid_derivative_from_output_f64(fc_norm) * half_fs;
            for tap in 0..3 {
                c.db_dparam[tap][0] *= dfc_dfc_raw;
                c.da_dparam[tap][0] *= dfc_dfc_raw;
            }
            c
        }
        BiquadFilterType::Bandpass => {
            let fc1_norm = sigmoid_f64(raw[0]);
            let fc2_norm = sigmoid_f64(raw[1]);
            let (fc_low_norm, fc_high_norm, swapped) = if fc1_norm <= fc2_norm {
                (fc1_norm, fc2_norm, false)
            } else {
                (fc2_norm, fc1_norm, true)
            };
            let mut c = compute_bandpass(fc_low_norm * half_fs, fc_high_norm * half_fs, raw[2], fs);
            let dfc1_raw = sigmoid_derivative_from_output_f64(fc1_norm) * half_fs;
            let dfc2_raw = sigmoid_derivative_from_output_f64(fc2_norm) * half_fs;

            for tap in 0..3 {
                let db_df1 = c.db_dparam[tap][0];
                let db_df2 = c.db_dparam[tap][1];
                c.db_dparam[tap][0] = if swapped { db_df2 } else { db_df1 } * dfc1_raw;
                c.db_dparam[tap][1] = if swapped { db_df1 } else { db_df2 } * dfc2_raw;

                let da_df1 = c.da_dparam[tap][0];
                let da_df2 = c.da_dparam[tap][1];
                c.da_dparam[tap][0] = if swapped { da_df2 } else { da_df1 } * dfc1_raw;
                c.da_dparam[tap][1] = if swapped { da_df1 } else { da_df2 } * dfc2_raw;
            }
            c
        }
        BiquadFilterType::Peak
        | BiquadFilterType::Lowshelf
        | BiquadFilterType::Highshelf
        | BiquadFilterType::PeakMatched => {
            let fc_norm = sigmoid_f64(raw[0]);
            let fc = fc_norm * half_fs;
            let q = raw_to_q_f64(raw[1]);
            let gain_db = raw_to_gain_db_f64(raw[2]);
            let mut c = compute_q_filter(filter_type, fc, q, gain_db, fs);

            let dfc_raw = sigmoid_derivative_from_output_f64(fc_norm) * half_fs;
            let dq_raw = raw_to_q_derivative_f64(raw[1]);
            let dgain_raw = raw_to_gain_db_derivative_f64(raw[2]);

            for tap in 0..3 {
                c.db_dparam[tap][0] *= dfc_raw;
                c.db_dparam[tap][1] *= dq_raw;
                c.db_dparam[tap][2] *= dgain_raw;
                c.da_dparam[tap][0] *= dfc_raw;
                c.da_dparam[tap][1] *= dq_raw;
                c.da_dparam[tap][2] *= dgain_raw;
            }
            c
        }
        BiquadFilterType::Notch
        | BiquadFilterType::AllPass
        | BiquadFilterType::HighpassVariableQ => {
            let fc_norm = sigmoid_f64(raw[0]);
            let fc = fc_norm * half_fs;
            let q = raw_to_q_f64(raw[1]);
            let mut c = compute_q_filter(filter_type, fc, q, 0.0, fs);

            let dfc_raw = sigmoid_derivative_from_output_f64(fc_norm) * half_fs;
            let dq_raw = raw_to_q_derivative_f64(raw[1]);

            for tap in 0..3 {
                c.db_dparam[tap][0] *= dfc_raw;
                c.db_dparam[tap][1] *= dq_raw;
                c.db_dparam[tap][2] = 0.0;
                c.da_dparam[tap][0] *= dfc_raw;
                c.da_dparam[tap][1] *= dq_raw;
                c.da_dparam[tap][2] = 0.0;
            }
            c
        }
        BiquadFilterType::LowshelfOrf | BiquadFilterType::HighshelfOrf => {
            let fc_norm = sigmoid_f64(raw[0]);
            let fc = fc_norm * half_fs;
            let gain_db = raw_to_gain_db_f64(raw[1]);
            let mut c = compute_q_filter(filter_type, fc, 1.0, gain_db, fs);

            let dfc_raw = sigmoid_derivative_from_output_f64(fc_norm) * half_fs;
            let dgain_raw = raw_to_gain_db_derivative_f64(raw[1]);

            for tap in 0..3 {
                c.db_dparam[tap][0] *= dfc_raw;
                c.db_dparam[tap][1] = c.db_dparam[tap][2] * dgain_raw;
                c.db_dparam[tap][2] = 0.0;
                c.da_dparam[tap][0] *= dfc_raw;
                c.da_dparam[tap][1] = c.da_dparam[tap][2] * dgain_raw;
                c.da_dparam[tap][2] = 0.0;
            }
            c
        }
    }
}
