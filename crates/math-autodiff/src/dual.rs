//! Stack-allocated forward-mode dual numbers for exact scalar and filter
//! coefficient differentiation.
//!
//! A [`Dual<T, P>`] carries a primal value `val: T` together with `P` tangent
//! derivatives `eps: [T; P]`. Running a parametric filter designer (such as
//! RBJ biquads, Zavalishin TPT SVFs, or Butterworth/Linkwitz–Riley sections)
//! once on `Dual<T, P>` yields machine-precision exact analytical Jacobians
//! $\partial (b, a) / \partial \theta$ with zero heap allocation and zero
//! finite-difference step-size error.

use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::error::AutodiffError;
use crate::module::{Scalar, fconst};

/// Forward-mode dual number with `P` tangent components.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dual<T: Scalar, const P: usize> {
    /// Primal value.
    pub val: T,
    /// Partial derivatives with respect to the `P` seed variables.
    pub eps: [T; P],
}

impl<T: Scalar, const P: usize> Dual<T, P> {
    /// Create a constant dual number with zero tangent vector.
    #[must_use]
    #[inline]
    pub fn constant(val: T) -> Self {
        Self {
            val,
            eps: [T::zero(); P],
        }
    }

    /// Fallible constructor for a seed variable dual number with `eps[index] = 1`.
    ///
    /// # Errors
    ///
    /// Returns an error if `index >= P`.
    #[inline]
    pub fn try_variable(val: T, index: usize) -> Result<Self, AutodiffError> {
        if index >= P {
            return Err(AutodiffError::Message(format!(
                "Dual::try_variable index {index} out of bounds for P = {P}"
            )));
        }
        let mut eps = [T::zero(); P];
        eps[index] = T::one();
        Ok(Self { val, eps })
    }

    /// Create a seed variable dual number with `eps[index] = 1` and all other
    /// tangent entries zero.
    ///
    /// # Panics
    ///
    /// Panics if `index >= P`.
    #[must_use]
    #[inline]
    pub fn variable(val: T, index: usize) -> Self {
        assert!(
            index < P,
            "Dual::variable index {index} out of bounds for P = {P}"
        );
        let mut eps = [T::zero(); P];
        eps[index] = T::one();
        Self { val, eps }
    }

    /// Zero constant.
    #[must_use]
    #[inline]
    pub fn zero() -> Self {
        Self::constant(T::zero())
    }

    /// Unit constant.
    #[must_use]
    #[inline]
    pub fn one() -> Self {
        Self::constant(T::one())
    }

    /// Constant converted from `f64`.
    #[must_use]
    #[inline]
    pub fn from_f64(v: f64) -> Self {
        Self::constant(fconst::<T>(v))
    }

    /// Scale by a scalar constant `c`.
    #[must_use]
    #[inline]
    pub fn scale(self, c: T) -> Self {
        let mut eps = [T::zero(); P];
        for i in 0..P {
            eps[i] = self.eps[i] * c;
        }
        Self {
            val: self.val * c,
            eps,
        }
    }

    /// Clamp primal value to `[lo, hi]`, zeroing the tangent vector when
    /// strictly clamped outside the interval.
    #[must_use]
    #[inline]
    pub fn clamp(self, lo: T, hi: T) -> Self {
        if self.val < lo {
            Self::constant(lo)
        } else if self.val > hi {
            Self::constant(hi)
        } else {
            self
        }
    }

    /// Clamp primal value from below at `lo`, zeroing the tangent vector when
    /// strictly below `lo`.
    #[must_use]
    #[inline]
    pub fn max_const(self, lo: T) -> Self {
        if self.val < lo {
            Self::constant(lo)
        } else {
            self
        }
    }

    /// Square root: $\frac{d}{dx}\sqrt{x} = \frac{1}{2\sqrt{x}}$.
    #[must_use]
    #[inline]
    pub fn sqrt(self) -> Self {
        let s = self.val.sqrt();
        let deriv = if s > T::zero() {
            T::one() / (fconst::<T>(2.0) * s)
        } else {
            T::zero()
        };
        let mut eps = [T::zero(); P];
        for i in 0..P {
            eps[i] = self.eps[i] * deriv;
        }
        Self { val: s, eps }
    }

    /// Exponential: $\frac{d}{dx} e^x = e^x$.
    #[must_use]
    #[inline]
    pub fn exp(self) -> Self {
        let e = self.val.exp();
        let mut eps = [T::zero(); P];
        for i in 0..P {
            eps[i] = self.eps[i] * e;
        }
        Self { val: e, eps }
    }

    /// Natural logarithm: $\frac{d}{dx}\ln(x) = 1/x$.
    #[must_use]
    #[inline]
    pub fn ln(self) -> Self {
        let inv = T::one() / self.val;
        let mut eps = [T::zero(); P];
        for i in 0..P {
            eps[i] = self.eps[i] * inv;
        }
        Self {
            val: self.val.ln(),
            eps,
        }
    }

    /// Constant base raised to a dual exponent: $b^x = e^{x \ln b}$.
    #[must_use]
    #[inline]
    pub fn exp_base(base: T, exponent: Self) -> Self {
        let val = base.powf(exponent.val);
        let factor = val * base.ln();
        let mut eps = [T::zero(); P];
        for i in 0..P {
            eps[i] = exponent.eps[i] * factor;
        }
        Self { val, eps }
    }

    /// Sine and cosine computed simultaneously.
    #[must_use]
    #[inline]
    pub fn sin_cos(self) -> (Self, Self) {
        let (s, c) = self.val.sin_cos();
        let mut eps_s = [T::zero(); P];
        let mut eps_c = [T::zero(); P];
        for i in 0..P {
            eps_s[i] = self.eps[i] * c;
            eps_c[i] = -self.eps[i] * s;
        }
        (Self { val: s, eps: eps_s }, Self { val: c, eps: eps_c })
    }

    /// Sine: $\frac{d}{dx}\sin(x) = \cos(x)$.
    #[must_use]
    #[inline]
    pub fn sin(self) -> Self {
        self.sin_cos().0
    }

    /// Cosine: $\frac{d}{dx}\cos(x) = -\sin(x)$.
    #[must_use]
    #[inline]
    pub fn cos(self) -> Self {
        self.sin_cos().1
    }

    /// Tangent: $\frac{d}{dx}\tan(x) = 1 + \tan^2(x) = \sec^2(x)$.
    #[must_use]
    #[inline]
    pub fn tan(self) -> Self {
        let t = self.val.tan();
        let sec2 = T::one() + t * t;
        let mut eps = [T::zero(); P];
        for i in 0..P {
            eps[i] = self.eps[i] * sec2;
        }
        Self { val: t, eps }
    }

    /// Hyperbolic tangent: $\frac{d}{dx}\tanh(x) = 1 - \tanh^2(x)$.
    #[must_use]
    #[inline]
    pub fn tanh(self) -> Self {
        let t = self.val.tanh();
        let dt = T::one() - t * t;
        let mut eps = [T::zero(); P];
        for i in 0..P {
            eps[i] = self.eps[i] * dt;
        }
        Self { val: t, eps }
    }

    /// Logistic sigmoid: $\sigma(x) = (1 + e^{-x})^{-1}$, $\sigma'(x) = \sigma(x)(1 - \sigma(x))$.
    #[must_use]
    #[inline]
    pub fn sigmoid(self) -> Self {
        let s = T::one() / (T::one() + (-self.val).exp());
        let ds = s * (T::one() - s);
        let mut eps = [T::zero(); P];
        for i in 0..P {
            eps[i] = self.eps[i] * ds;
        }
        Self { val: s, eps }
    }
}

impl<T: Scalar, const P: usize> Neg for Dual<T, P> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        let mut eps = [T::zero(); P];
        for i in 0..P {
            eps[i] = -self.eps[i];
        }
        Self {
            val: -self.val,
            eps,
        }
    }
}

impl<T: Scalar, const P: usize> Add for Dual<T, P> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        let mut eps = [T::zero(); P];
        for i in 0..P {
            eps[i] = self.eps[i] + rhs.eps[i];
        }
        Self {
            val: self.val + rhs.val,
            eps,
        }
    }
}

impl<T: Scalar, const P: usize> Sub for Dual<T, P> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        let mut eps = [T::zero(); P];
        for i in 0..P {
            eps[i] = self.eps[i] - rhs.eps[i];
        }
        Self {
            val: self.val - rhs.val,
            eps,
        }
    }
}

impl<T: Scalar, const P: usize> Mul for Dual<T, P> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        let mut eps = [T::zero(); P];
        for i in 0..P {
            eps[i] = self.eps[i] * rhs.val + self.val * rhs.eps[i];
        }
        Self {
            val: self.val * rhs.val,
            eps,
        }
    }
}

impl<T: Scalar, const P: usize> Div for Dual<T, P> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self::Output {
        let inv_rhs = T::one() / rhs.val;
        let q = self.val * inv_rhs;
        let mut eps = [T::zero(); P];
        for i in 0..P {
            eps[i] = (self.eps[i] - q * rhs.eps[i]) * inv_rhs;
        }
        Self { val: q, eps }
    }
}

#[cfg(test)]
mod tests {
    use super::Dual;

    #[test]
    fn dual_arithmetic_and_transcendentals_match_finite_difference() {
        let f = |x: f64, y: f64| -> f64 {
            let a = (x * y + x.tan()).exp();
            let b = (y.sqrt() + 10.0_f64.powf(x / 40.0)).tanh();
            a / (1.0 + b * b)
        };
        let f_dual = |x: Dual<f64, 2>, y: Dual<f64, 2>| -> Dual<f64, 2> {
            let a = (x * y + x.tan()).exp();
            let b = (y.sqrt() + Dual::exp_base(10.0, x.scale(1.0 / 40.0))).tanh();
            a / (Dual::one() + b * b)
        };

        let (x0, y0) = (0.42_f64, 1.37_f64);
        let res = f_dual(Dual::variable(x0, 0), Dual::variable(y0, 1));
        assert!((res.val - f(x0, y0)).abs() < 1e-13);

        let h = 1e-7;
        let grad_first = (f(x0 + h, y0) - f(x0 - h, y0)) / (2.0 * h);
        let grad_second = (f(x0, y0 + h) - f(x0, y0 - h)) / (2.0 * h);
        assert!((res.eps[0] - grad_first).abs() < 1e-8);
        assert!((res.eps[1] - grad_second).abs() < 1e-8);
    }

    #[test]
    fn dual_clamp_zeros_gradient_when_clamped() {
        let x = Dual::<f64, 1>::variable(5.0, 0).clamp(0.0, 2.0);
        assert_eq!(x.val, 2.0);
        assert_eq!(x.eps[0], 0.0);

        let y = Dual::<f64, 1>::variable(1.0, 0).clamp(0.0, 2.0);
        assert_eq!(y.val, 1.0);
        assert_eq!(y.eps[0], 1.0);
    }
}
