//! Numeric trait for generic filter implementations.
//!
//! [`FilterFloat`] abstracts over `f32` and `f64`, allowing all filter types
//! in this crate to be instantiated with either precision.

use std::fmt::{Debug, Display};
use std::iter::Sum;

mod sealed {
    /// Sealing supertrait: only `f32` and `f64` can implement
    /// [`super::FilterFloat`], so SIMD dispatch keyed on the concrete
    /// primitive can never be reached by a downstream numeric type.
    pub trait Sealed: Copy {
        /// Convert an `f64` constant to `Self` without panicking.
        fn from_f64_lossy(v: f64) -> Self;
        /// Widen `Self` losslessly to `f64`.
        fn to_f64_lossless(self) -> f64;
        /// Maximum absolute decibel gain whose linear amplitude squared remains
        /// safely finite in `Self`.
        const MAX_SAFE_GAIN_DB: f64;
    }

    impl Sealed for f32 {
        #[inline(always)]
        fn from_f64_lossy(v: f64) -> Self {
            v as f32
        }

        #[inline(always)]
        fn to_f64_lossless(self) -> f64 {
            self as f64
        }

        const MAX_SAFE_GAIN_DB: f64 = 180.0;
    }

    impl Sealed for f64 {
        #[inline(always)]
        fn from_f64_lossy(v: f64) -> Self {
            v
        }

        #[inline(always)]
        fn to_f64_lossless(self) -> f64 {
            self
        }

        const MAX_SAFE_GAIN_DB: f64 = 1000.0;
    }
}

/// Trait bound for the numeric type used throughout the filter crate.
///
/// Implemented only for `f32` and `f64`. The trait is sealed: downstream
/// crates cannot implement it, which keeps every primitive-specific
/// (SIMD) code path reachable only with the exact type it was written
/// for. All filter structs are generic over `T: FilterFloat` with a
/// default of `f64` for backward compatibility.
///
/// # Example
///
/// ```rust
/// use math_audio_iir_fir::{Biquad, BiquadFilterType};
///
/// // f64 (default — same as before)
/// let bq64 = Biquad::new(BiquadFilterType::Peak, 1000.0, 48000.0, 2.0, 3.0);
///
/// // f32 (explicit)
/// let bq32 = Biquad::<f32>::new(
///     BiquadFilterType::Peak, 1000.0f32, 48000.0f32, 2.0f32, 3.0f32,
/// );
/// ```
pub trait FilterFloat:
    sealed::Sealed
    + num_traits::Float
    + num_traits::FloatConst
    + num_traits::NumAssign
    + num_traits::FromPrimitive
    + Default
    + Copy
    + Send
    + Sync
    + Debug
    + Display
    + Sum
    + ndarray::ScalarOperand
    + serde::Serialize
    + for<'de> serde::Deserialize<'de>
    + 'static
{
}

impl FilterFloat for f32 {}
impl FilterFloat for f64 {}

/// Convert an `f64` literal to `T`.
///
/// Use for constant values in generic filter code:
/// ```ignore
/// let two_pi = lit::<T>(2.0) * T::PI();
/// ```
#[inline(always)]
pub(crate) fn lit<T: FilterFloat>(v: f64) -> T {
    T::from_f64_lossy(v)
}

/// Losslessly widen a [`FilterFloat`] (`f32` or `f64`) to `f64` without panicking.
#[inline(always)]
pub(crate) fn to_f64_exact<T: FilterFloat>(v: T) -> f64 {
    v.to_f64_lossless()
}

/// Map a non-finite input sample (`NaN`, `±Infinity`) to `0.0` before it enters
/// filter state so one bad sample cannot poison delay or integrator histories.
#[inline(always)]
pub(crate) fn sanitize_sample<T: FilterFloat>(x: T) -> T {
    if x.is_finite() { x } else { T::zero() }
}

/// Sanitize sample rate (`> 0` finite, fallback `48_000.0`) and frequency strictly
/// inside `(0, Nyquist)` with a `sqrt(epsilon)` relative endpoint margin.
#[inline]
pub(crate) fn sanitize_rate_and_freq<T: FilterFloat>(srate: T, freq: T) -> (T, T) {
    let zero = T::zero();
    let srate = if srate.is_finite() && srate > zero {
        srate
    } else {
        lit(48_000.0)
    };
    let nyquist = srate / lit(2.0);
    let margin = nyquist * T::epsilon().sqrt();
    let freq = if !freq.is_finite() || freq <= zero {
        margin
    } else if freq >= nyquist {
        nyquist - margin
    } else {
        freq
    };
    (srate, freq)
}

/// Sanitize a frequency against a positive finite sample rate.
#[inline]
pub(crate) fn sanitize_freq<T: FilterFloat>(freq: T, srate: T) -> T {
    sanitize_rate_and_freq(srate, freq).1
}

/// Sanitize a quality factor to a finite value `>= min_q`.
#[inline]
pub(crate) fn sanitize_q<T: FilterFloat>(q: T, min_q: T) -> T {
    if !q.is_finite() || q < min_q {
        min_q
    } else {
        q
    }
}

/// Sanitize decibel gain to a finite value whose linear amplitude squared
/// remains finite in `T`.
#[inline]
pub(crate) fn sanitize_gain_db<T: FilterFloat>(gain_db: T) -> T {
    if !gain_db.is_finite() {
        return T::zero();
    }
    let max_db = lit::<T>(T::MAX_SAFE_GAIN_DB);
    gain_db.clamp(-max_db, max_db)
}
