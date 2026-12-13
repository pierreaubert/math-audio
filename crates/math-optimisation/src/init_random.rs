use ndarray::{Array1, Array2};
use rand::{Rng, RngExt};

pub(crate) fn init_random<R: Rng + ?Sized>(
    n: usize,
    npop: usize,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    is_free: &[bool],
    rng: &mut R,
) -> Array2<f64> {
    let mut pop = Array2::<f64>::zeros((npop, n));
    for i in 0..npop {
        for j in 0..n {
            if is_free[j] {
                let u: f64 = rng.random::<f64>();
                let span = upper[j] - lower[j];
                let val = if span.is_finite() {
                    lower[j] + u * span
                } else {
                    (1.0 - u) * lower[j] + u * upper[j]
                };
                pop[(i, j)] = val.clamp(lower[j], upper[j]);
            } else {
                pop[(i, j)] = lower[j];
            }
        }
    }
    pop
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn random_init_respects_fixed_wide_and_empty_bounds() {
        let mut rng = StdRng::seed_from_u64(13);
        let lower = Array1::from(vec![-2.0, 5.0, -1e308]);
        let upper = Array1::from(vec![3.0, 5.0, 1e308]);
        let is_free = [true, false, true];
        let pop = init_random(3, 20, &lower, &upper, &is_free, &mut rng);
        for i in 0..20 {
            assert!((-2.0..=3.0).contains(&pop[(i, 0)]));
            assert_eq!(pop[(i, 1)], 5.0);
            assert!(pop[(i, 2)].is_finite() && (-1e308..=1e308).contains(&pop[(i, 2)]));
        }
        assert_eq!(
            init_random(0, 4, &Array1::zeros(0), &Array1::zeros(0), &[], &mut rng).shape(),
            &[4, 0]
        );
        assert_eq!(
            init_random(3, 0, &lower, &upper, &is_free, &mut rng).shape(),
            &[0, 3]
        );
    }
}
