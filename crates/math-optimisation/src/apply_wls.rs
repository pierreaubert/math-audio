use ndarray::{Array1, DataMut, Ix1};
use rand::seq::SliceRandom;
use rand::{Rng, RngExt};
use std::cell::RefCell;
use std::f64::consts::PI;

thread_local! {
    static WLS_DIMS_SCRATCH: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// Wrapper Local Search (WLS) strategy for local refinement
/// Uses Cauchy distribution to perturb selected dimensions
#[allow(dead_code)]
pub(crate) fn apply_wls<R: Rng + ?Sized>(
    x: &Array1<f64>,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    scale: f64,
    rng: &mut R,
) -> Array1<f64> {
    let mut result = x.clone();
    apply_wls_in_place(&mut result, lower, upper, scale, rng);
    result
}

/// In-place variant of [`apply_wls`].
pub(crate) fn apply_wls_in_place<R, S>(
    x: &mut ndarray::ArrayBase<S, Ix1>,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    scale: f64,
    rng: &mut R,
) where
    R: Rng + ?Sized,
    S: DataMut<Elem = f64>,
{
    let n_dims = x.len();
    if n_dims == 0 {
        return;
    }

    // Generate random wrapper mask - selects which dimensions to perturb,
    // reusing a thread-local permutation buffer to avoid per-trial allocations.
    let n_selected = rng.random_range(1..=n_dims);
    WLS_DIMS_SCRATCH.with(|slot| {
        let mut dimensions = slot.borrow_mut();
        dimensions.clear();
        dimensions.extend(0..n_dims);
        dimensions.shuffle(rng);

        // Apply Cauchy perturbations to selected dimensions. Heavy tails give WLS
        // occasional longer local jumps while clipping keeps candidates feasible.
        for &dim in &dimensions[0..n_selected] {
            let u = rng.random::<f64>().clamp(f64::EPSILON, 1.0 - f64::EPSILON);
            let perturbation = (PI * (u - 0.5)).tan() * scale;
            let new_val = x[dim] + perturbation;
            // Clip to bounds
            x[dim] = new_val.max(lower[dim]).min(upper[dim]);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn wls_preserves_shape_and_bounds() {
        let x = Array1::from(vec![0.0, 0.5, -0.5]);
        let lower = Array1::from(vec![-1.0, -1.0, -1.0]);
        let upper = Array1::from(vec![1.0, 1.0, 1.0]);
        let mut rng = StdRng::seed_from_u64(7);

        let y = apply_wls(&x, &lower, &upper, 10.0, &mut rng);

        assert_eq!(y.len(), x.len());
        for i in 0..y.len() {
            assert!(
                y[i] >= lower[i] && y[i] <= upper[i],
                "dimension {i} escaped bounds: {} not in [{}, {}]",
                y[i],
                lower[i],
                upper[i]
            );
        }
    }

    #[test]
    fn zero_scale_wls_is_identity() {
        let x = Array1::from(vec![0.0, 0.5, -0.5]);
        let lower = Array1::from(vec![-1.0, -1.0, -1.0]);
        let upper = Array1::from(vec![1.0, 1.0, 1.0]);
        let mut rng = StdRng::seed_from_u64(11);

        let y = apply_wls(&x, &lower, &upper, 0.0, &mut rng);

        assert_eq!(y, x);
    }

    #[test]
    fn wls_handles_zero_dim_single_dim_and_zero_width_bounds() {
        let mut rng = StdRng::seed_from_u64(31);
        let mut empty = Array1::zeros(0);
        apply_wls_in_place(
            &mut empty,
            &Array1::zeros(0),
            &Array1::zeros(0),
            1.0,
            &mut rng,
        );
        assert_eq!(empty.len(), 0);

        let mut fixed = Array1::from(vec![2.5]);
        let lo = Array1::from(vec![2.5]);
        let hi = Array1::from(vec![2.5]);
        apply_wls_in_place(&mut fixed, &lo, &hi, 5.0, &mut rng);
        assert_eq!(fixed[0], 2.5);
    }
}
