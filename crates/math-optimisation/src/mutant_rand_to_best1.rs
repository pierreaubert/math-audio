use ndarray::{Array1, Array2};
use rand::Rng;

use crate::distinct_indices::distinct_indices_into;

pub(crate) fn mutant_rand_to_best1_into<R: Rng + ?Sized>(
    out: &mut Array1<f64>,
    i: usize,
    pop: &Array2<f64>,
    best_idx: usize,
    f: f64,
    rng: &mut R,
) {
    // x_r0 + F * (x_best - x_r0 + x_r1 - x_r2)
    let mut idxs = [0usize; 3];
    let n_found = distinct_indices_into(i, 3, pop.nrows(), rng, &mut idxs);
    assert_eq!(
        n_found,
        3,
        "rand-to-best/1 needs NP >= 4, got population {}",
        pop.nrows()
    );
    let r0 = idxs[0];
    let r1 = idxs[1];
    let r2 = idxs[2];

    let out_slice = out.as_slice_mut().expect("contiguous");
    let row0 = pop.row(r0);
    let x_r0 = row0.as_slice().expect("contiguous row");
    let best_row = pop.row(best_idx);
    let best = best_row.as_slice().expect("contiguous row");
    let row1 = pop.row(r1);
    let x1 = row1.as_slice().expect("contiguous row");
    let row2 = pop.row(r2);
    let x2 = row2.as_slice().expect("contiguous row");
    for j in 0..out_slice.len() {
        out_slice[j] = x_r0[j] + f * (best[j] - x_r0[j] + x1[j] - x2[j]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn rand_to_best1_formula_and_f_zero() {
        let pop = array![[99.0], [1.0], [1.0], [1.0]];
        let mut rng = StdRng::seed_from_u64(7);
        let mut out = Array1::zeros(1);
        mutant_rand_to_best1_into(&mut out, 0, &pop, 1, 0.0, &mut rng);
        // i=0 excluded -> r0 in {1,2,3}, all equal 1.0
        assert_eq!(out[0], 1.0);
    }
}
