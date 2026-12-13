use ndarray::Array1;
use rand::{Rng, RngExt};

#[allow(dead_code)]
pub(crate) fn binomial_crossover<R: Rng + ?Sized>(
    target: &Array1<f64>,
    mutant: &Array1<f64>,
    cr: f64,
    rng: &mut R,
) -> Array1<f64> {
    let mut trial = target.clone();
    binomial_crossover_into(
        trial.as_slice_mut().expect("contiguous"),
        target.as_slice().expect("contiguous"),
        mutant.as_slice().expect("contiguous"),
        cr,
        rng,
    );
    trial
}

pub(crate) fn binomial_crossover_into<R: Rng + ?Sized>(
    out: &mut [f64],
    target: &[f64],
    mutant: &[f64],
    cr: f64,
    rng: &mut R,
) {
    let n = out.len();
    debug_assert_eq!(n, target.len());
    debug_assert_eq!(n, mutant.len());
    if n == 0 {
        return;
    }
    let jrand = rng.random_range(0..n);
    out.copy_from_slice(target);
    for j in 0..n {
        if j == jrand || rng.random::<f64>() < cr {
            out[j] = mutant[j];
        }
    }
}

/// Binomial crossover fused with per-element bound clipping.
/// Equivalent to `binomial_crossover_into` followed by clamping each element to
/// `[lower[j], upper[j]]`, but performed in a single pass.
pub(crate) fn binomial_crossover_clamp_into<R: Rng + ?Sized>(
    out: &mut [f64],
    target: &[f64],
    mutant: &[f64],
    cr: f64,
    lower: &[f64],
    upper: &[f64],
    rng: &mut R,
) {
    let n = out.len();
    debug_assert_eq!(n, target.len());
    debug_assert_eq!(n, mutant.len());
    debug_assert_eq!(n, lower.len());
    debug_assert_eq!(n, upper.len());
    if n == 0 {
        return;
    }
    let jrand = rng.random_range(0..n);
    out.copy_from_slice(target);
    for j in 0..n {
        if j == jrand || rng.random::<f64>() < cr {
            let v = mutant[j];
            out[j] = v.clamp(lower[j], upper[j]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn binomial_zero_dim_and_cr_extremes() {
        let mut rng = StdRng::seed_from_u64(11);
        let mut empty = [];
        binomial_crossover_into(&mut empty, &[], &[], 0.5, &mut rng);
        binomial_crossover_clamp_into(&mut empty, &[], &[], 0.5, &[], &[], &mut rng);

        let target = array![1.0, 2.0, 3.0, 4.0];
        let mutant = array![10.0, 20.0, 30.0, 40.0];

        // CR = 0.0: exactly 1 coordinate (j_rand) must come from mutant.
        let mut seen_jrand = [false; 4];
        for _ in 0..100 {
            let trial = binomial_crossover(&target, &mutant, 0.0, &mut rng);
            let diffs: Vec<usize> = (0..4).filter(|&j| trial[j] == mutant[j]).collect();
            assert_eq!(diffs.len(), 1);
            seen_jrand[diffs[0]] = true;
        }
        assert!(
            seen_jrand.iter().all(|&b| b),
            "j_rand must cover all indices"
        );

        // CR = 1.0: all coordinates must come from mutant.
        let trial_full = binomial_crossover(&target, &mutant, 1.0, &mut rng);
        assert_eq!(trial_full, mutant);

        // Clamped crossover at CR = 1.0 clamps mutant to [lo, hi].
        let mut out = [0.0; 4];
        binomial_crossover_clamp_into(
            &mut out,
            target.as_slice().unwrap(),
            &[-5.0, 20.0, 100.0, 3.0],
            1.0,
            &[0.0, 0.0, 0.0, 0.0],
            &[5.0, 25.0, 50.0, 5.0],
            &mut rng,
        );
        assert_eq!(out, [0.0, 20.0, 50.0, 3.0]);
    }
}
