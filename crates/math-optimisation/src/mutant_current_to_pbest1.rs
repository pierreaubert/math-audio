//! Current-to-pbest/1 mutation strategy
//!
//! This is the key mutation strategy used by SHADE, L-SHADE and their variants.
//! It blends the current individual with one of the top-p% best individuals,
//! plus a difference vector that can include archive solutions.

use ndarray::{Array1, Array2};
use rand::{Rng, RngExt};

use crate::distinct_indices::{distinct_indices_into, distinct_indices_with_excludes_into};
use crate::external_archive::ExternalArchive;

/// Current-to-pbest/1 mutation with optional archive
///
/// v_i = x_i + F * (x_pbest - x_i) + F * (x_r1 - x_r2)
///
/// Where:
/// - x_pbest is randomly selected from top p% of population
/// - x_r1 is a random individual from population
/// - x_r2 can be from population OR from external archive
#[allow(clippy::too_many_arguments)]
pub(crate) fn mutant_current_to_pbest1_into<R: Rng + ?Sized>(
    out: &mut Array1<f64>,
    i: usize,
    pop: &Array2<f64>,
    sorted_indices: &[usize],
    p_best_size: usize,
    archive: Option<&ExternalArchive>,
    f: f64,
    rng: &mut R,
) {
    let npop = pop.nrows();
    if npop == 0 || sorted_indices.is_empty() {
        return;
    }

    let effective_p = p_best_size.clamp(1, npop.min(sorted_indices.len()));
    let pbest_idx = sorted_indices[rng.random_range(0..effective_p)];

    let mut r1_buf = [0usize; 1];
    let n_r1 = distinct_indices_into(i, 1, npop, rng, &mut r1_buf);
    let r1 = if n_r1 == 0 { i } else { r1_buf[0] };

    // Choose r2 uniformly from the union (P \ {i, r1}) U A (JADE / L-SHADE).
    let out_slice = out.as_slice_mut().expect("contiguous");
    let curr_row = pop.row(i);
    let curr = curr_row.as_slice().expect("contiguous row");
    let pbest_row = pop.row(pbest_idx);
    let pbest = pbest_row.as_slice().expect("contiguous row");
    let x1_row = pop.row(r1);
    let x1 = x1_row.as_slice().expect("contiguous row");

    let pop_avail = if r1 == i {
        npop.saturating_sub(1)
    } else {
        npop.saturating_sub(2)
    };
    let arch_len = archive.map_or(0, ExternalArchive::len);
    let total = pop_avail + arch_len;

    if total > 0 {
        let pick = rng.random_range(0..total);
        if pick >= pop_avail
            && let Some(arch) = archive
            && let Some(sol) = arch.get(pick - pop_avail)
        {
            let x2 = sol.as_slice().expect("contiguous archive row");
            for j in 0..out_slice.len() {
                out_slice[j] = curr[j] + f * (pbest[j] - curr[j]) + f * (x1[j] - x2[j]);
            }
            return;
        }
    }

    let r2_idx = {
        let mut available = [0usize; 1];
        let n_found = distinct_indices_with_excludes_into(&[i, r1], 1, npop, rng, &mut available);
        if n_found == 0 { r1 } else { available[0] }
    };

    let x2_row = pop.row(r2_idx);
    let x2 = x2_row.as_slice().expect("contiguous row");
    for j in 0..out_slice.len() {
        out_slice[j] = curr[j] + f * (pbest[j] - curr[j]) + f * (x1[j] - x2[j]);
    }
}

/// Compute p_best_size from p parameter (0 < p <= 1)
/// p=0.1 means top 10% of population
#[inline]
pub(crate) fn compute_pbest_size(p: f64, npop: usize) -> usize {
    ((p * npop as f64).ceil() as usize).max(1).min(npop)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn test_pbest_size() {
        assert_eq!(compute_pbest_size(0.1, 100), 10);
        assert_eq!(compute_pbest_size(0.1, 50), 5);
        assert_eq!(compute_pbest_size(0.1, 10), 1);
        assert_eq!(compute_pbest_size(0.5, 10), 5);
        assert_eq!(compute_pbest_size(1.0, 10), 10);
        assert_eq!(compute_pbest_size(0.0, 10), 1);
        assert_eq!(compute_pbest_size(0.5, 0), 0);
        assert_eq!(compute_pbest_size(f64::NAN, 10), 1);
    }

    #[test]
    fn test_mutant_basic() {
        let pop = array![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];
        let sorted_indices = vec![3, 2, 1, 0];

        let mut rng = StdRng::seed_from_u64(42);
        let mut mutant = Array1::zeros(pop.ncols());
        mutant_current_to_pbest1_into(
            &mut mutant,
            0,
            &pop,
            &sorted_indices,
            2,
            None,
            0.5,
            &mut rng,
        );

        assert_eq!(mutant.len(), 2);
    }

    #[test]
    fn pbest_size_equal_np_samples_across_all_individuals() {
        // With F = 1.0, curr = 0, x_r1 = 0, x_r2 = 0:
        // mutant = x_pbest. If p_best_size == npop, all sorted_indices must appear,
        // not just sorted_indices[0].
        let pop = array![[0.0], [0.0], [0.0], [10.0]];
        // sorted_indices[0] = 0 (value 0.0), sorted_indices[3] = 3 (value 10.0)
        // Wait: to keep x_r1 - x_r2 == 0 when i = 0, use distinct marker on pbest?
        // Simpler: use pop = [[0],[0],[0],[0]]? No, if pop = [[1],[2],[3],[4]] with pbest_size=4,
        // test mean across many draws! E[x_r1 - x_r2] = 0, E[mutant] = E[x_pbest] = 2.5.
        let pop2 = array![[1.0], [2.0], [3.0], [4.0]];
        let sorted = vec![0, 1, 2, 3];
        let mut rng = StdRng::seed_from_u64(123);
        let mut mutant = Array1::zeros(1);
        let mut sum = 0.0;
        let trials = 2000;
        for _ in 0..trials {
            mutant_current_to_pbest1_into(&mut mutant, 0, &pop2, &sorted, 4, None, 1.0, &mut rng);
            sum += mutant[0];
        }
        let mean = sum / trials as f64;
        // If collapsed to sorted[0] = 0 (value 1.0), mean would be 1.0 + E[x_r1 - x_r2] = 1.0.
        // With uniform over 0..4, mean is 2.5.
        assert!((mean - 2.5).abs() < 0.15, "mean={mean}, expected ~2.5");
        let _ = pop;
    }

    #[test]
    fn archive_union_probability_scales_with_archive_over_union() {
        // NP = 20, |A| = 1 -> expected archive prob = 1 / 19.
        let mut pop = Array2::zeros((20, 1));
        pop[[0, 0]] = 0.0;
        let sorted: Vec<usize> = (0..20).collect();
        let mut arch = ExternalArchive::new(10);
        arch.add(array![100.0]);

        let mut rng = StdRng::seed_from_u64(77);
        let mut mutant = Array1::zeros(1);
        let mut arch_hits = 0usize;
        let trials = 4000;
        for _ in 0..trials {
            mutant_current_to_pbest1_into(
                &mut mutant,
                0,
                &pop,
                &sorted,
                1,
                Some(&arch),
                1.0,
                &mut rng,
            );
            if mutant[0] < -50.0 {
                arch_hits += 1;
            }
        }
        let rate = arch_hits as f64 / trials as f64;
        let expected = 1.0 / 19.0;
        assert!(
            (rate - expected).abs() < 0.015,
            "rate={rate:.4}, expected={expected:.4}"
        );

        // NP = 6, |A| = 10 -> expected archive prob = 10 / (4 + 10) = 10 / 14.
        let pop_small = Array2::zeros((6, 1));
        let sorted_small: Vec<usize> = (0..6).collect();
        let mut arch_large = ExternalArchive::new(10);
        for _ in 0..10 {
            arch_large.add(array![100.0]);
        }
        let mut hits_large = 0usize;
        for _ in 0..trials {
            mutant_current_to_pbest1_into(
                &mut mutant,
                0,
                &pop_small,
                &sorted_small,
                1,
                Some(&arch_large),
                1.0,
                &mut rng,
            );
            if mutant[0] < -50.0 {
                hits_large += 1;
            }
        }
        let rate_large = hits_large as f64 / trials as f64;
        let expected_large = 10.0 / 14.0;
        assert!(
            (rate_large - expected_large).abs() < 0.025,
            "rate_large={rate_large:.4}, expected={expected_large:.4}"
        );
    }

    #[test]
    fn edge_dim_zero_and_empty_archive() {
        let pop = Array2::zeros((4, 0));
        let sorted = vec![0, 1, 2, 3];
        let arch = ExternalArchive::new(4);
        let mut rng = StdRng::seed_from_u64(9);
        let mut mutant = Array1::zeros(0);
        mutant_current_to_pbest1_into(&mut mutant, 0, &pop, &sorted, 2, Some(&arch), 0.5, &mut rng);
        assert_eq!(mutant.len(), 0);
    }
}
