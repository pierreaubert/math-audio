use ndarray::{Array1, Array2};
use rand::Rng;

use crate::distinct_indices::distinct_indices_into;

pub(crate) fn mutant_rand1_into<R: Rng + ?Sized>(
    out: &mut Array1<f64>,
    i: usize,
    pop: &Array2<f64>,
    f: f64,
    rng: &mut R,
) {
    let mut idxs = [0usize; 3];
    let n_found = distinct_indices_into(i, 3, pop.nrows(), rng, &mut idxs);
    assert_eq!(
        n_found,
        3,
        "rand/1 needs NP >= 4, got population {}",
        pop.nrows()
    );
    let r0 = idxs[0];
    let r1 = idxs[1];
    let r2 = idxs[2];

    let out_slice = out.as_slice_mut().expect("contiguous");
    let row0 = pop.row(r0);
    let x0 = row0.as_slice().expect("contiguous row");
    let row1 = pop.row(r1);
    let x1 = row1.as_slice().expect("contiguous row");
    let row2 = pop.row(r2);
    let x2 = row2.as_slice().expect("contiguous row");
    for j in 0..out_slice.len() {
        out_slice[j] = x0[j] + f * (x1[j] - x2[j]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn rand1_formula_and_f_zero() {
        let pop = array![[100.0], [2.0], [2.0], [2.0]];
        let mut rng = StdRng::seed_from_u64(9);
        let mut out = Array1::zeros(1);
        mutant_rand1_into(&mut out, 0, &pop, 0.5, &mut rng);
        assert_eq!(out[0], 2.0);
    }
}
