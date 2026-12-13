use ndarray::{Array1, Array2};
use rand::seq::SliceRandom;
use rand::{Rng, RngExt};

pub(crate) fn init_latin_hypercube<R: Rng + ?Sized>(
    n: usize,
    npop: usize,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    is_free: &[bool],
    rng: &mut R,
) -> Array2<f64> {
    let mut samples = Array2::<f64>::zeros((npop, n));
    // For each dimension, create stratified samples and permute
    for j in 0..n {
        if !is_free[j] {
            // fixed variable
            for i in 0..npop {
                samples[(i, j)] = 0.0;
            }
            continue;
        }
        let mut vals = Vec::with_capacity(npop);
        for k in 0..npop {
            let u: f64 = rng.random::<f64>();
            vals.push(((k as f64) + u) / (npop as f64));
        }
        vals.shuffle(rng);
        for i in 0..npop {
            samples[(i, j)] = vals[i];
        }
    }
    // Scale to [lower, upper]
    for i in 0..npop {
        for j in 0..n {
            if is_free[j] {
                let u = samples[(i, j)];
                let span = upper[j] - lower[j];
                let val = if span.is_finite() {
                    lower[j] + u * span
                } else {
                    (1.0 - u) * lower[j] + u * upper[j]
                };
                samples[(i, j)] = val.clamp(lower[j], upper[j]);
            } else {
                samples[(i, j)] = lower[j];
            }
        }
    }
    samples
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn lhs_stratification_fixed_and_wide_bounds() {
        let mut rng = StdRng::seed_from_u64(42);
        let lower = Array1::from(vec![0.0, 3.0, -1e308]);
        let upper = Array1::from(vec![10.0, 3.0, 1e308]);
        let is_free = [true, false, true];
        let npop = 12;

        let pop = init_latin_hypercube(3, npop, &lower, &upper, &is_free, &mut rng);
        assert_eq!(pop.shape(), &[npop, 3]);

        // Dimension 0: exactly one sample per stratum [k*10/12, (k+1)*10/12]
        let mut strata = vec![0usize; npop];
        for i in 0..npop {
            let v = pop[(i, 0)];
            assert!((0.0..=10.0).contains(&v));
            let s = ((v / 10.0) * npop as f64).floor() as usize;
            strata[s.min(npop - 1)] += 1;

            // Fixed dim 1
            assert_eq!(pop[(i, 1)], 3.0);

            // Wide dim 2: finite and in [-1e308, 1e308]
            let w = pop[(i, 2)];
            assert!(w.is_finite() && (-1e308..=1e308).contains(&w));
        }
        assert!(strata.iter().all(|&c| c == 1), "strata={strata:?}");

        // Edge shapes: npop = 0, n = 0
        assert_eq!(
            init_latin_hypercube(0, 5, &Array1::zeros(0), &Array1::zeros(0), &[], &mut rng).shape(),
            &[5, 0]
        );
        assert_eq!(
            init_latin_hypercube(3, 0, &lower, &upper, &is_free, &mut rng).shape(),
            &[0, 3]
        );
    }
}
