use ndarray::{Array1, DataMut, Ix1};

pub(crate) fn apply_integrality<S>(
    x: &mut ndarray::ArrayBase<S, Ix1>,
    mask: &[bool],
    lower: &Array1<f64>,
    upper: &Array1<f64>,
) where
    S: DataMut<Elem = f64>,
{
    for i in 0..x.len() {
        if i < mask.len() && mask[i] {
            let int_lo = lower[i].ceil();
            let int_hi = upper[i].floor();
            if int_lo <= int_hi {
                x[i] = x[i].round().clamp(int_lo, int_hi);
            } else {
                // Defensive clamp if caller bypassed setup validation on an empty integer interval.
                x[i] = x[i].clamp(lower[i], upper[i]);
            }
            if x[i] == 0.0 {
                x[i] = 0.0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_masked_dimensions_and_clamps_to_integer_bounds() {
        let mut x = Array1::from(vec![1.6, 2.2, 9.9, -3.2]);
        let mask = [true, false, true, true];
        let lower = Array1::from(vec![0.0, 0.0, 0.0, -2.5]);
        let upper = Array1::from(vec![10.0, 10.0, 4.2, 10.0]);

        apply_integrality(&mut x, &mask, &lower, &upper);

        assert_eq!(x[0], 2.0);
        assert_eq!(x[1], 2.2);
        assert_eq!(x[2], 4.0);
        assert_eq!(x[3], -2.0);
    }

    #[test]
    fn short_mask_leaves_missing_dimensions_continuous() {
        let mut x = Array1::from(vec![1.6, 2.2]);
        let mask = [true];
        let lower = Array1::from(vec![0.0, 0.0]);
        let upper = Array1::from(vec![10.0, 10.0]);

        apply_integrality(&mut x, &mask, &lower, &upper);

        assert_eq!(x[0], 2.0);
        assert_eq!(x[1], 2.2);
    }

    #[test]
    fn edge_empty_zero_width_and_negative_zero() {
        let mut empty = Array1::zeros(0);
        apply_integrality(&mut empty, &[], &Array1::zeros(0), &Array1::zeros(0));
        assert_eq!(empty.len(), 0);

        let mut x = Array1::from(vec![-0.6, 3.4, 2.5]);
        let mask = [true, true, true];
        let lower = Array1::from(vec![-0.5, 3.0, 2.0]);
        let upper = Array1::from(vec![0.5, 3.0, 4.0]);
        apply_integrality(&mut x, &mask, &lower, &upper);
        assert_eq!(x[0], 0.0);
        assert!(!x[0].is_sign_negative(), "must normalize -0.0 to +0.0");
        assert_eq!(x[1], 3.0);
        assert_eq!(x[2], 3.0);
    }
}
