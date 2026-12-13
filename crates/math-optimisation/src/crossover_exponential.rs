use ndarray::Array1;
use rand::{Rng, RngExt};

#[allow(dead_code)]
pub(crate) fn exponential_crossover<R: Rng + ?Sized>(
    target: &Array1<f64>,
    mutant: &Array1<f64>,
    cr: f64,
    rng: &mut R,
) -> Array1<f64> {
    let mut trial = target.clone();
    exponential_crossover_into(
        trial.as_slice_mut().expect("contiguous"),
        target.as_slice().expect("contiguous"),
        mutant.as_slice().expect("contiguous"),
        cr,
        rng,
    );
    trial
}

pub(crate) fn exponential_crossover_into<R: Rng + ?Sized>(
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
    out.copy_from_slice(target);
    let mut j = rng.random_range(0..n);
    let mut l = 0usize;
    // ensure at least one parameter from mutant
    loop {
        out[j] = mutant[j];
        l += 1;
        j = (j + 1) % n;
        if rng.random::<f64>() >= cr || l >= n {
            break;
        }
    }
}

/// Exponential crossover fused with per-element bound clipping.
pub(crate) fn exponential_crossover_clamp_into<R: Rng + ?Sized>(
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
    out.copy_from_slice(target);
    let mut j = rng.random_range(0..n);
    let mut l = 0usize;
    // ensure at least one parameter from mutant
    loop {
        let v = mutant[j];
        out[j] = v.clamp(lower[j], upper[j]);
        l += 1;
        j = (j + 1) % n;
        if rng.random::<f64>() >= cr || l >= n {
            break;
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
    fn exponential_zero_dim_wrap_around_and_cr_extremes() {
        let mut rng = StdRng::seed_from_u64(19);
        let mut empty = [];
        exponential_crossover_into(&mut empty, &[], &[], 0.5, &mut rng);
        exponential_crossover_clamp_into(&mut empty, &[], &[], 0.5, &[], &[], &mut rng);

        let target = array![0.0, 0.0, 0.0, 0.0, 0.0];
        let mutant = array![1.0, 1.0, 1.0, 1.0, 1.0];

        // CR = 0.0: L = 1 always.
        for _ in 0..50 {
            let trial = exponential_crossover(&target, &mutant, 0.0, &mut rng);
            let count = trial.iter().filter(|&&v| v == 1.0).count();
            assert_eq!(count, 1);
        }

        // CR = 1.0: L = n always.
        let trial_full = exponential_crossover(&target, &mutant, 1.0, &mut rng);
        assert_eq!(trial_full, mutant);

        // CR = 0.6: copied positions must form a single contiguous circular block on Z_5,
        // and expected L = sum_{k=0}^{n-1} CR^k = (1 - CR^n) / (1 - CR).
        let cr = 0.6;
        let n = 5usize;
        let trials = 4000;
        let mut total_l = 0usize;
        let mut saw_wrap = false;
        for _ in 0..trials {
            let trial = exponential_crossover(&target, &mutant, cr, &mut rng);
            let ones: Vec<bool> = trial.iter().map(|&v| v == 1.0).collect();
            let l = ones.iter().filter(|&&b| b).count();
            assert!((1..=n).contains(&l));
            total_l += l;
            if l < n {
                // Count false->true transitions on the circle; must be exactly 1.
                let transitions = (0..n).filter(|&k| !ones[k] && ones[(k + 1) % n]).count();
                assert_eq!(transitions, 1, "non-contiguous block: {ones:?}");
                if ones[0] && ones[n - 1] {
                    saw_wrap = true;
                }
            }
        }
        assert!(saw_wrap, "expected circular wrap-around blocks");
        let expected_mean_l = (1.0 - cr.powi(n as i32)) / (1.0 - cr);
        let mean_l = total_l as f64 / trials as f64;
        assert!(
            (mean_l - expected_mean_l).abs() < 0.1,
            "mean_l={mean_l:.4}, expected={expected_mean_l:.4}"
        );

        // Clamped exponential crossover
        let mut out = [0.0; 3];
        exponential_crossover_clamp_into(
            &mut out,
            &[0.0, 0.0, 0.0],
            &[-10.0, 5.0, 100.0],
            1.0,
            &[-1.0, -1.0, -1.0],
            &[1.0, 10.0, 2.0],
            &mut rng,
        );
        assert_eq!(out, [-1.0, 5.0, 2.0]);
    }
}
