use crate::module::{Scalar, fnv1a_init, fnv1a_step};
use math_audio_iir_fir::BiquadFilterType;
use ndarray::ArrayD;

/// Minimum allowed quality factor.
pub(super) const Q_MIN: f64 = 0.01;
/// Maximum allowed quality factor.
pub(super) const Q_MAX: f64 = 1000.0;
/// Minimum allowed gain in dB.
pub(super) const GAIN_DB_MIN: f64 = -60.0;
/// Maximum allowed gain in dB.
pub(super) const GAIN_DB_MAX: f64 = 60.0;

/// Sigmoid activation mapping raw parameters to `(eps, 1 - eps)` in `f64`.
#[inline]
pub(super) fn sigmoid_f64(x: f64) -> f64 {
    let eps = 1e-6_f64;
    let s = 1.0_f64 / (1.0_f64 + (-x).exp());
    if s.is_finite() {
        s.clamp(eps, 1.0 - eps)
    } else if x > 0.0 {
        1.0 - eps
    } else {
        eps
    }
}

/// Derivative of [`sigmoid_f64`] expressed as a function of its output.
#[inline]
pub(super) fn sigmoid_derivative_from_output_f64(s: f64) -> f64 {
    let eps = 1e-6_f64;
    if !s.is_finite() || s <= eps || s >= 1.0 - eps {
        0.0
    } else {
        s * (1.0 - s)
    }
}

/// Map a raw Q parameter (`ln Q`) to a physical quality factor in `[Q_MIN, Q_MAX]`.
#[inline]
pub(super) fn raw_to_q_f64(q_raw: f64) -> f64 {
    let q = q_raw.exp();
    if q.is_finite() {
        q.clamp(Q_MIN, Q_MAX)
    } else if q_raw > 0.0 {
        Q_MAX
    } else {
        Q_MIN
    }
}

/// Derivative of [`raw_to_q_f64`] w.r.t. `q_raw`.
#[inline]
pub(super) fn raw_to_q_derivative_f64(q_raw: f64) -> f64 {
    let q = q_raw.exp();
    if !q.is_finite() || q <= Q_MIN || q >= Q_MAX {
        0.0
    } else {
        q
    }
}

/// Map a raw gain parameter in dB to `[GAIN_DB_MIN, GAIN_DB_MAX]`.
#[inline]
pub(super) fn raw_to_gain_db_f64(gain_raw: f64) -> f64 {
    if gain_raw.is_finite() {
        gain_raw.clamp(GAIN_DB_MIN, GAIN_DB_MAX)
    } else if gain_raw.is_nan() {
        0.0
    } else if gain_raw > 0.0 {
        GAIN_DB_MAX
    } else {
        GAIN_DB_MIN
    }
}

/// Derivative of [`raw_to_gain_db_f64`] w.r.t. `gain_raw`.
#[inline]
pub(super) fn raw_to_gain_db_derivative_f64(gain_raw: f64) -> f64 {
    if !gain_raw.is_finite() || gain_raw <= GAIN_DB_MIN || gain_raw >= GAIN_DB_MAX {
        0.0
    } else {
        1.0
    }
}

/// Number of tunable parameters for a given filter type.
pub(super) const fn n_params_for(filter_type: BiquadFilterType) -> usize {
    match filter_type {
        BiquadFilterType::Bandpass
        | BiquadFilterType::Peak
        | BiquadFilterType::Lowshelf
        | BiquadFilterType::Highshelf
        | BiquadFilterType::PeakMatched => 3,
        BiquadFilterType::Lowpass
        | BiquadFilterType::Highpass
        | BiquadFilterType::Notch
        | BiquadFilterType::AllPass
        | BiquadFilterType::HighpassVariableQ
        | BiquadFilterType::LowshelfOrf
        | BiquadFilterType::HighshelfOrf => 2,
    }
}

const fn filter_type_tag(filter_type: BiquadFilterType) -> u64 {
    match filter_type {
        BiquadFilterType::Lowpass => 1,
        BiquadFilterType::Highpass => 2,
        BiquadFilterType::HighpassVariableQ => 3,
        BiquadFilterType::Bandpass => 4,
        BiquadFilterType::Peak => 5,
        BiquadFilterType::Notch => 6,
        BiquadFilterType::Lowshelf => 7,
        BiquadFilterType::Highshelf => 8,
        BiquadFilterType::AllPass => 9,
        BiquadFilterType::LowshelfOrf => 10,
        BiquadFilterType::HighshelfOrf => 11,
        BiquadFilterType::PeakMatched => 12,
    }
}

/// Fast FNV-1a/SplitMix64 hash over `(fs, filter_type, param)` for cache invalidation.
pub(super) fn hash_state<T: Scalar>(
    fs: T,
    filter_type: BiquadFilterType,
    param: &ArrayD<T>,
) -> u64 {
    let mut h = fnv1a_init();
    h = fnv1a_step(h, fs.hash_bits());
    h = fnv1a_step(h, filter_type_tag(filter_type));
    if let Some(slice) = param.as_slice() {
        for &v in slice {
            h = fnv1a_step(h, v.hash_bits());
        }
    } else {
        for &v in param {
            h = fnv1a_step(h, v.hash_bits());
        }
    }
    h
}
