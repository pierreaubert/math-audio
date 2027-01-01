//! Contract, property, and metadata-fidelity tests for `math-test-functions`
//! (`GAP-007-01`, `GAP-007-02`).

use math_audio_test_functions::{
    AritySpec, EvalError, ackley, ackley_n3, beale, binh_korn_weighted, brown, colville,
    epistatic_michalewicz, expanded_griewank_rosenbrock, forrester_2008,
    function_metadata_registry, g04_objective, g09_objective, get_function_bounds_vec,
    get_function_metadata, gramacy_lee_2012, gramacy_lee_function, griewank, griewank2, happycat,
    hartman_3d, hartman_4d, hartman_6d, katsuura, levy, pinter, powell, rosenbrock, salomon,
    salomon_corrected, sphere, try_evaluate, whitley,
};
use ndarray::Array1;
use proptest::prelude::*;

type TestFn = fn(&Array1<f64>) -> f64;
type FixedArityCase<'a> = (
    &'static str,
    usize,
    &'a Array1<f64>,
    &'a Array1<f64>,
    TestFn,
);

#[test]
fn empty_slice_variable_dim_functions_return_finite_values() {
    let empty = Array1::from(Vec::<f64>::new());
    let guarded: [(&str, TestFn); 12] = [
        ("ackley", ackley),
        ("katsuura", katsuura),
        ("griewank", griewank),
        ("griewank2", griewank2),
        ("levy", levy),
        ("salomon", salomon),
        ("salomon_corrected", salomon_corrected),
        ("happycat", happycat),
        ("pinter", pinter),
        ("whitley", whitley),
        ("expanded_griewank_rosenbrock", expanded_griewank_rosenbrock),
        ("epistatic_michalewicz", epistatic_michalewicz),
    ];

    for (name, func) in guarded {
        let val = func(&empty);
        assert!(
            val.is_finite(),
            "{name}(&[]) returned non-finite value {val}"
        );
    }

    // Every registered AtLeast(1) function must also return a finite value on &[]
    // without panicking or producing NaN via 0/0 or Inf - Inf.
    let registry = function_metadata_registry();
    for (name, meta) in registry {
        if matches!(meta.arity, AritySpec::AtLeast(1)) {
            let val = (meta.func)(&empty);
            assert!(
                val.is_finite(),
                "registered variable-dim function {name}(&[]) returned non-finite value {val}"
            );
        }
    }
}

#[test]
fn try_evaluate_rejects_mismatched_arity_and_unknown_functions() {
    let empty = Array1::from(Vec::<f64>::new());
    let v1 = Array1::from(vec![0.5]);
    let v2 = Array1::from(vec![0.5, 0.5]);
    let v3 = Array1::from(vec![0.5; 3]);
    let v4 = Array1::from(vec![0.5; 4]);
    let v5 = Array1::from(vec![0.5; 5]);
    let v6 = Array1::from(vec![0.5; 6]);
    let v7 = Array1::from(vec![0.5; 7]);
    let v8 = Array1::from(vec![0.5; 8]);

    assert_eq!(
        try_evaluate("__unknown_benchmark__", &v2),
        Err(EvalError::UnknownFunction {
            name: "__unknown_benchmark__".to_string()
        })
    );

    // Fixed-arity rejections (must return Err instead of panicking).
    let fixed_cases: [FixedArityCase<'_>; 10] = [
        ("forrester_2008", 1, &v2, &v1, forrester_2008),
        ("gramacy_lee_2012", 1, &v2, &v1, gramacy_lee_2012),
        ("gramacy_lee_function", 1, &v2, &v1, gramacy_lee_function),
        ("beale", 2, &v3, &v2, beale),
        ("hartman_3d", 3, &v2, &v3, hartman_3d),
        ("hartman_4d", 4, &v3, &v4, hartman_4d),
        ("colville", 4, &v1, &v4, colville),
        ("g04_objective", 5, &v4, &v5, g04_objective),
        ("hartman_6d", 6, &v5, &v6, hartman_6d),
        ("g09_objective", 7, &v6, &v7, g09_objective),
    ];

    for (name, exact_dim, bad_x, good_x, direct) in fixed_cases {
        assert_eq!(
            try_evaluate(name, &empty),
            Err(EvalError::InvalidArity {
                name,
                expected: AritySpec::Exact(exact_dim),
                got: 0,
            })
        );
        assert_eq!(
            try_evaluate(name, bad_x),
            Err(EvalError::InvalidArity {
                name,
                expected: AritySpec::Exact(exact_dim),
                got: bad_x.len(),
            })
        );
        let ok = try_evaluate(name, good_x).expect("valid arity must succeed");
        assert_eq!(ok, direct(good_x));
    }

    // AtLeast(2) rejections.
    for (name, direct) in [
        ("rosenbrock", rosenbrock as TestFn),
        ("brown", brown as TestFn),
    ] {
        for bad in [&empty, &v1] {
            assert_eq!(
                try_evaluate(name, bad),
                Err(EvalError::InvalidArity {
                    name,
                    expected: AritySpec::AtLeast(2),
                    got: bad.len(),
                })
            );
        }
        assert_eq!(try_evaluate(name, &v2), Ok(direct(&v2)));
        assert_eq!(try_evaluate(name, &v5), Ok(direct(&v5)));
    }

    // MultipleOf { min: 4, step: 4 } for powell.
    for bad in [&empty, &v1, &v2, &v3, &v5, &v6, &v7] {
        assert_eq!(
            try_evaluate("powell", bad),
            Err(EvalError::InvalidArity {
                name: "powell",
                expected: AritySpec::MultipleOf { min: 4, step: 4 },
                got: bad.len(),
            })
        );
    }
    assert_eq!(try_evaluate("powell", &v4), Ok(powell(&v4)));
    assert_eq!(try_evaluate("powell", &v8), Ok(powell(&v8)));

    // AtLeast(1) rejections on empty slice.
    for (name, direct) in [
        ("sphere", sphere as TestFn),
        ("ackley", ackley as TestFn),
        ("katsuura", katsuura as TestFn),
        ("pinter", pinter as TestFn),
    ] {
        assert_eq!(
            try_evaluate(name, &empty),
            Err(EvalError::InvalidArity {
                name,
                expected: AritySpec::AtLeast(1),
                got: 0,
            })
        );
        assert_eq!(try_evaluate(name, &v1), Ok(direct(&v1)));
    }
}

#[test]
fn get_function_bounds_vec_preserves_1d_bounds() {
    let default_bounds = (-99.0, 99.0);

    assert_eq!(
        get_function_bounds_vec("forrester_2008", default_bounds),
        vec![(0.0, 1.0)]
    );
    assert_eq!(
        get_function_bounds_vec("gramacy_lee_2012", default_bounds),
        vec![(0.5, 2.5)]
    );
    assert_eq!(
        get_function_bounds_vec("gramacy_lee_function", default_bounds),
        vec![(0.0, 6.0)]
    );

    // Unknown function names still fall back to the 2-element default vector.
    assert_eq!(
        get_function_bounds_vec("__unknown_1d_fn__", default_bounds),
        vec![default_bounds; 2]
    );
}

#[test]
fn arity_spec_and_eval_error_display_messages_are_clear() {
    assert_eq!(AritySpec::Exact(2).to_string(), "exact(2)");
    assert_eq!(AritySpec::AtLeast(1).to_string(), "at least 1");
    assert_eq!(
        AritySpec::MultipleOf { min: 4, step: 4 }.to_string(),
        "multiple of 4 (at least 4)"
    );

    let unknown = EvalError::UnknownFunction {
        name: "missing_fn".to_string(),
    };
    assert!(unknown.to_string().contains("missing_fn"));

    let bad_arity = EvalError::InvalidArity {
        name: "beale",
        expected: AritySpec::Exact(2),
        got: 3,
    };
    let msg = bad_arity.to_string();
    assert!(msg.contains("beale") && msg.contains("exact(2)") && msg.contains("got 3"));
}

#[test]
fn registry_exposes_static_cache_func_and_arity_for_all_functions() {
    let reg1 = function_metadata_registry();
    let reg2 = function_metadata_registry();
    assert!(
        std::ptr::eq(reg1, reg2),
        "function_metadata_registry must return the same static map"
    );
    assert_eq!(reg1.len(), 126);

    let cloned = get_function_metadata();
    assert_eq!(cloned.len(), reg1.len());

    for (name, meta) in reg1 {
        let cloned_meta = cloned
            .get(name)
            .unwrap_or_else(|| panic!("missing cloned metadata for {name}"));
        assert_eq!(meta.name, *name);
        assert_eq!(meta.arity, cloned_meta.arity);
        assert_eq!(meta.bounds, cloned_meta.bounds);
        assert_eq!(meta.global_minima, cloned_meta.global_minima);
        assert!(
            meta.arity.matches(meta.bounds.len()),
            "{name}: bounds len {} does not satisfy arity {:?}",
            meta.bounds.len(),
            meta.arity
        );

        let mid = Array1::from_vec(
            meta.bounds
                .iter()
                .map(|&(lo, hi)| lo + 0.37 * (hi - lo))
                .collect(),
        );
        let via_ptr = (meta.func)(&mid);
        let via_try = try_evaluate(name, &mid).expect("metadata bounds length must be valid");
        assert!(via_ptr.is_finite(), "{name} non-finite at interior point");
        assert_eq!(via_ptr, via_try);
    }
}

#[test]
fn metadata_fidelity_beale_ackley_n3_and_binh_korn_weighted() {
    let reg = function_metadata_registry();

    // Beale: textbook [-4.5, 4.5]^2, multimodal = true, minimum (3.0, 0.5) -> 0.0.
    let beale_meta = &reg["beale"];
    assert_eq!(beale_meta.bounds, vec![(-4.5, 4.5); 2]);
    assert!(beale_meta.multimodal, "beale must be marked multimodal");
    assert_eq!(beale_meta.arity, AritySpec::Exact(2));
    assert_eq!(beale_meta.global_minima, vec![(vec![3.0, 0.5], 0.0)]);
    let beale_val = (beale_meta.func)(&Array1::from(vec![3.0, 0.5]));
    assert!(beale_val.abs() < 1e-12, "beale(3, 0.5) = {beale_val}");

    // Ackley N.3: both symmetric minima at full f64 precision.
    let ack3_meta = &reg["ackley_n3"];
    assert_eq!(ack3_meta.arity, AritySpec::Exact(2));
    assert_eq!(ack3_meta.global_minima.len(), 2);
    let expected_f = -195.62902823841935_f64;
    let expected_pts = [
        vec![0.682584587365898, -0.36075325513719],
        vec![-0.682584587365898, -0.36075325513719],
    ];
    for expected_pt in &expected_pts {
        let entry = ack3_meta
            .global_minima
            .iter()
            .find(|(pt, _)| pt == expected_pt)
            .unwrap_or_else(|| panic!("missing symmetric ackley_n3 minimum {expected_pt:?}"));
        assert!(
            (entry.1 - expected_f).abs() <= 1e-12,
            "ackley_n3 metadata f*={} != {expected_f}",
            entry.1
        );
        let actual = ackley_n3(&Array1::from_vec(expected_pt.clone()));
        assert!(
            (actual - expected_f).abs() <= 1e-12,
            "ackley_n3({expected_pt:?})={actual} != {expected_f}"
        );
    }

    // Binh-Korn weighted: records (0.0, 0.0) minimum with value 0.0, feasible for constraints.
    let bk_meta = &reg["binh_korn_weighted"];
    assert_eq!(bk_meta.arity, AritySpec::Exact(2));
    assert_eq!(bk_meta.global_minima, vec![(vec![0.0, 0.0], 0.0)]);
    let origin = Array1::from(vec![0.0, 0.0]);
    assert_eq!(binh_korn_weighted(&origin), 0.0);
    for c in &bk_meta.inequality_constraints {
        assert!(
            c(&origin) <= 0.0,
            "binh_korn_weighted constraint violated at (0, 0): {}",
            c(&origin)
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// INVARIANT (SC-002): `try_evaluate` across lengths 0..=32 (including extreme
    /// finite coordinates and NaN) never panics for any registered function.
    #[test]
    fn try_evaluate_never_panics_for_any_arity(
        dim in 0usize..=32,
        scale in prop::sample::select(vec![-100.0_f64, -1.0, 0.0, 0.5, 1.0, 100.0, f64::NAN]),
    ) {
        let x = Array1::from_vec(vec![scale; dim]);
        let reg = function_metadata_registry();
        for (name, meta) in reg {
            let res = try_evaluate(name, &x);
            if meta.arity.matches(dim) {
                prop_assert!(
                    res.is_ok(),
                    "{name}: expected Ok for dim={dim} matching {:?}, got {res:?}",
                    meta.arity
                );
            } else {
                prop_assert_eq!(
                    res,
                    Err(EvalError::InvalidArity {
                        name: meta.name.as_str(),
                        expected: meta.arity,
                        got: dim,
                    })
                );
            }
        }
    }
}
