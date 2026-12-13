use ndarray::{Array1, Array2};
use rand::Rng;

use crate::distinct_indices::distinct_indices_into;

pub(crate) fn mutant_current_to_best1_into<R: Rng + ?Sized>(
    out: &mut Array1<f64>,
    i: usize,
    pop: &Array2<f64>,
    best_idx: usize,
    f: f64,
    rng: &mut R,
) {
    let mut idxs = [0usize; 2];
    let n_found = distinct_indices_into(i, 2, pop.nrows(), rng, &mut idxs);
    assert_eq!(
        n_found,
        2,
        "current-to-best/1 needs NP >= 3, got population {}",
        pop.nrows()
    );
    let r0 = idxs[0];
    let r1 = idxs[1];

    let out_slice = out.as_slice_mut().expect("contiguous");
    let curr_row = pop.row(i);
    let curr = curr_row.as_slice().expect("contiguous row");
    let best_row = pop.row(best_idx);
    let best = best_row.as_slice().expect("contiguous row");
    let row0 = pop.row(r0);
    let x0 = row0.as_slice().expect("contiguous row");
    let row1 = pop.row(r1);
    let x1 = row1.as_slice().expect("contiguous row");
    for j in 0..out_slice.len() {
        out_slice[j] = curr[j] + f * (best[j] - curr[j] + x0[j] - x1[j]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn current_to_best1_formula_and_f_zero() {
        let pop = array![[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [10.0, 10.0]];
        let mut rng = StdRng::seed_from_u64(5);
        let mut out = Array1::zeros(2);
        mutant_current_to_best1_into(&mut out, 0, &pop, 3, 0.0, &mut rng);
        assert_eq!(out, array![1.0, 1.0]);

        mutant_current_to_best1_into(&mut out, 0, &pop, 3, 1.0, &mut rng);
        // With F=1 and i=0, best=3: x_0 + (x_best - x_0 + x_r0 - x_r1) = x_best + (x_r0 - x_r1)
        // r0, r1 in {1, 2, 3} -> |x_r0 - x_r1| <= 8.0, so in [2.0, 18.0].
        assert!(out[0] >= 2.0 && out[0] <= 18.0);
    }
}
