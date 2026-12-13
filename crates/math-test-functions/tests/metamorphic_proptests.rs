//! Metamorphic & metadata invariant property tests for `math-test-functions`.
//!
//! Checks:
//! - Even symmetry `f(-x) == f(x)` across symmetric benchmark functions.
//! - Non-negativity `f(x) >= 0` across functions with global minimum `0`.
//! - `get_function_metadata()` consistency: bounds finite & `lo < hi`,
//!   and every declared global minimum lies inside declared bounds.

use math_audio_test_functions::{
    ackley, alpine_n1, bent_cigar, cigar, discus, elliptic, get_function_metadata, griewank,
    rastrigin, salomon, schaffer_n2, sphere, sum_squares, tablet, xin_she_yang_n1, xin_she_yang_n2,
    xin_she_yang_n3,
};
use ndarray::Array1;
use proptest::prelude::*;

type ObjFn = fn(&Array1<f64>) -> f64;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// SYMMETRY & NON-NEGATIVITY: Even functions satisfy `f(-x) == f(x)` and
    /// `f(x) >= 0` across arbitrary points in `[-5, 5]^d`.
    #[test]
    fn even_nonnegative_functions_invariants(
        coords in prop::collection::vec(-5.0_f64..5.0_f64, 2..6),
    ) {
        let x = Array1::from(coords.clone());
        let neg_x = Array1::from(coords.iter().map(|&v| -v).collect::<Vec<_>>());

        let even_nonneg: [(&str, ObjFn); 12] = [
            ("sphere", sphere),
            ("rastrigin", rastrigin),
            ("ackley", ackley),
            ("griewank", griewank),
            ("salomon", salomon),
            ("sum_squares", sum_squares),
            ("elliptic", elliptic),
            ("bent_cigar", bent_cigar),
            ("discus", discus),
            ("tablet", tablet),
            ("cigar", cigar),
            ("xin_she_yang_n1", xin_she_yang_n1),
        ];

        // alpine_n1 is non-negative (|x sin(x) + 0.1 x| >= 0) but not even.
        let alp = alpine_n1(&x);
        prop_assert!(alp.is_finite() && alp >= -1e-12);

        for (name, f) in even_nonneg {
            let v1 = f(&x);
            let v2 = f(&neg_x);
            prop_assert!(v1.is_finite() && v2.is_finite(), "{name} non-finite");
            let tol = 1e-9 * v1.abs().max(1.0);
            prop_assert!(
                (v1 - v2).abs() <= tol,
                "{name} broke even symmetry: f(x)={v1} != f(-x)={v2}"
            );
            prop_assert!(v1 >= -1e-12, "{name} negative: {v1}");
        }

        // 2D even non-negative functions
        let x2 = Array1::from(vec![coords[0], coords[1]]);
        let nx2 = Array1::from(vec![-coords[0], -coords[1]]);
        let s1 = schaffer_n2(&x2);
        let s2 = schaffer_n2(&nx2);
        prop_assert!((s1 - s2).abs() < 1e-12 && s1 >= -1e-12);

        // Even functions with non-zero minimum
        for (name, f) in [
            ("xin_she_yang_n2", xin_she_yang_n2 as fn(&Array1<f64>) -> f64),
            ("xin_she_yang_n3", xin_she_yang_n3 as fn(&Array1<f64>) -> f64),
        ] {
            let v1 = f(&x);
            let v2 = f(&neg_x);
            prop_assert!(v1.is_finite() && v2.is_finite(), "{name} non-finite");
            prop_assert!(
                (v1 - v2).abs() <= 1e-9 * v1.abs().max(1.0),
                "{name} broke even symmetry: {v1} vs {v2}"
            );
        }
    }
}

#[test]
fn all_metadata_bounds_and_minima_are_consistent() {
    let meta = get_function_metadata();
    assert!(!meta.is_empty());
    for (name, m) in &meta {
        assert!(!m.bounds.is_empty(), "{name}: empty bounds");
        for (i, &(lo, hi)) in m.bounds.iter().enumerate() {
            assert!(
                lo.is_finite() && hi.is_finite() && lo < hi,
                "{name}: invalid bound[{i}] = ({lo}, {hi})"
            );
        }
        for (k, (loc, val)) in m.global_minima.iter().enumerate() {
            assert!(val.is_finite(), "{name}: non-finite minimum[{k}] value");
            for (d, &coord) in loc.iter().enumerate() {
                assert!(coord.is_finite(), "{name}: non-finite minimum[{k}][{d}]");
                if d < m.bounds.len() {
                    let (lo, hi) = m.bounds[d];
                    assert!(
                        coord >= lo - 1e-6 && coord <= hi + 1e-6,
                        "{name}: minimum[{k}][{d}]={coord} outside bounds [{lo}, {hi}]"
                    );
                }
            }
        }
    }
}
