use ndarray::{Array1, Array2};
use rand::Rng;

use crate::distinct_indices::distinct_indices_into;

pub(crate) fn mutant_rand2_into<R: Rng + ?Sized>(
    out: &mut Array1<f64>,
    i: usize,
    pop: &Array2<f64>,
    f: f64,
    rng: &mut R,
) {
    let mut idxs = [0usize; 5];
    let n_found = distinct_indices_into(i, 5, pop.nrows(), rng, &mut idxs);
    assert_eq!(
        n_found,
        5,
        "rand/2 needs NP >= 6, got population {}",
        pop.nrows()
    );
    let r0 = idxs[0];
    let r1 = idxs[1];
    let r2 = idxs[2];
    let r3 = idxs[3];
    let r4 = idxs[4];

    let out_slice = out.as_slice_mut().expect("contiguous");
    let row0 = pop.row(r0);
    let x0 = row0.as_slice().expect("contiguous row");
    let row1 = pop.row(r1);
    let x1 = row1.as_slice().expect("contiguous row");
    let row2 = pop.row(r2);
    let x2 = row2.as_slice().expect("contiguous row");
    let row3 = pop.row(r3);
    let x3 = row3.as_slice().expect("contiguous row");
    let row4 = pop.row(r4);
    let x4 = row4.as_slice().expect("contiguous row");
    for j in 0..out_slice.len() {
        out_slice[j] = x0[j] + f * (x1[j] + x2[j] - x3[j] - x4[j]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn rand2_formula_at_min_np6() {
        let pop = array![[99.0], [3.0], [3.0], [3.0], [3.0], [3.0]];
        let mut rng = StdRng::seed_from_u64(15);
        let mut out = Array1::zeros(1);
        mutant_rand2_into(&mut out, 0, &pop, 0.8, &mut rng);
        assert!((out[0] - 3.0).abs() < 1e-12);
    }
}
