use ndarray::{Array1, Array2};

use crate::LinearPenalty;

pub(crate) fn stack_linear_penalty(dst: &mut LinearPenalty, src: &LinearPenalty) {
    assert_eq!(
        dst.lb.len(),
        dst.a.nrows(),
        "LinearPenalty dst lb length mismatch"
    );
    assert_eq!(
        dst.ub.len(),
        dst.a.nrows(),
        "LinearPenalty dst ub length mismatch"
    );
    assert_eq!(
        src.lb.len(),
        src.a.nrows(),
        "LinearPenalty src lb length mismatch"
    );
    assert_eq!(
        src.ub.len(),
        src.a.nrows(),
        "LinearPenalty src ub length mismatch"
    );

    let merged_weight = if dst.weight.is_nan() || src.weight.is_nan() {
        f64::NAN
    } else {
        dst.weight.max(src.weight)
    };

    if dst.a.nrows() == 0 && dst.a.ncols() == 0 {
        dst.a = src.a.clone();
        dst.lb = src.lb.clone();
        dst.ub = src.ub.clone();
        dst.weight = merged_weight;
        return;
    }
    if src.a.nrows() == 0 && src.a.ncols() == 0 {
        dst.weight = merged_weight;
        return;
    }

    // Vertically stack A, lb, ub; pick max weight to enforce strongest among merged
    let a_dst = dst.a.clone();
    let a_src = src.a.clone();
    let rows = a_dst.nrows() + a_src.nrows();
    let cols = a_dst.ncols();
    assert_eq!(
        cols,
        a_src.ncols(),
        "LinearPenalty A width mismatch while stacking"
    );
    let mut a_new = Array2::<f64>::zeros((rows, cols));
    // copy
    for i in 0..a_dst.nrows() {
        for j in 0..cols {
            a_new[(i, j)] = a_dst[(i, j)];
        }
    }
    for i in 0..a_src.nrows() {
        for j in 0..cols {
            a_new[(a_dst.nrows() + i, j)] = a_src[(i, j)];
        }
    }
    let mut lb_new = Array1::<f64>::zeros(rows);
    let mut ub_new = Array1::<f64>::zeros(rows);
    for i in 0..a_dst.nrows() {
        lb_new[i] = dst.lb[i];
        ub_new[i] = dst.ub[i];
    }
    for i in 0..a_src.nrows() {
        lb_new[a_dst.nrows() + i] = src.lb[i];
        ub_new[a_dst.nrows() + i] = src.ub[i];
    }
    dst.a = a_new;
    dst.lb = lb_new;
    dst.ub = ub_new;
    dst.weight = merged_weight;
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn stacks_rows_and_uses_stronger_weight() {
        let mut dst = LinearPenalty {
            a: array![[1.0, 0.0]],
            lb: array![0.0],
            ub: array![1.0],
            weight: 10.0,
        };
        let src = LinearPenalty {
            a: array![[0.0, 1.0], [1.0, 1.0]],
            lb: array![-1.0, 0.5],
            ub: array![2.0, 3.0],
            weight: 20.0,
        };

        stack_linear_penalty(&mut dst, &src);

        assert_eq!(dst.a, array![[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]);
        assert_eq!(dst.lb, array![0.0, -1.0, 0.5]);
        assert_eq!(dst.ub, array![1.0, 2.0, 3.0]);
        assert_eq!(dst.weight, 20.0);
    }

    #[test]
    #[should_panic(expected = "LinearPenalty A width mismatch while stacking")]
    fn rejects_width_mismatch() {
        let mut dst = LinearPenalty {
            a: array![[1.0, 0.0]],
            lb: array![0.0],
            ub: array![1.0],
            weight: 10.0,
        };
        let src = LinearPenalty {
            a: array![[1.0, 0.0, 1.0]],
            lb: array![0.0],
            ub: array![1.0],
            weight: 10.0,
        };

        stack_linear_penalty(&mut dst, &src);
    }

    #[test]
    fn stacks_empty_zero_by_zero_cleanly_and_propagates_nan_weight() {
        let mut empty = LinearPenalty {
            a: Array2::zeros((0, 0)),
            lb: Array1::zeros(0),
            ub: Array1::zeros(0),
            weight: 1.0,
        };
        let non_empty = LinearPenalty {
            a: array![[1.0, -2.0]],
            lb: array![-1.0],
            ub: array![3.0],
            weight: 50.0,
        };
        stack_linear_penalty(&mut empty, &non_empty);
        assert_eq!(empty.a, array![[1.0, -2.0]]);
        assert_eq!(empty.weight, 50.0);

        let empty_src = LinearPenalty {
            a: Array2::zeros((0, 0)),
            lb: Array1::zeros(0),
            ub: Array1::zeros(0),
            weight: f64::NAN,
        };
        stack_linear_penalty(&mut empty, &empty_src);
        assert_eq!(empty.a, array![[1.0, -2.0]]);
        assert!(empty.weight.is_nan());
    }
}
