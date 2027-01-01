use crate::traits::{FilterFloat, lit};

/// Modified Bessel function of the first kind (I0), used for Kaiser window.
pub(super) fn bessel_i0<T: FilterFloat>(x: T) -> T {
    if !x.is_finite() {
        return T::one();
    }
    let mut sum = T::one();
    let mut term = T::one();
    let mut k = T::one();

    let half_x_sq = (x / lit(2.0)) * (x / lit(2.0));

    // Series expansion: I₀(x) = Σ ((x/2)^k / k!)²
    // Each term is: term_k = term_{k-1} * (x/2)² / k²
    for _ in 0..200 {
        term = term * half_x_sq / (k * k);
        if !term.is_finite() {
            break;
        }
        sum += term;
        if !sum.is_finite() || term < lit::<T>(1e-12) * sum {
            break;
        }
        k += T::one();
    }

    sum
}
