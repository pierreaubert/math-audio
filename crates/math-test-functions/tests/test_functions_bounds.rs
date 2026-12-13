//! Phase 4 comprehensive property-based and boundary-regime tests for all
//! 132 public entry points in `math-test-functions`:
//! - 126 benchmark & constraint functions in `functions::*`
//! - `g09_optimum`
//! - `get_function_metadata`, `get_function_bounds`, `get_function_bounds_2d`,
//!   `get_function_bounds_vec`, and `create_bounds`

#[allow(
    deprecated,
    reason = "phase 4 verification of deprecated happy_cat alias parity"
)]
use math_audio_test_functions::happy_cat;
use math_audio_test_functions::{
    ackley, ackley_n2, ackley_n3, alpine_n1, alpine_n2, beale, bent_cigar, bent_cigar_alt,
    binh_korn_constraint1, binh_korn_constraint2, binh_korn_weighted, bird, bohachevsky1,
    bohachevsky2, bohachevsky3, booth, branin, brown, bukin_n6, chung_reynolds, cigar, colville,
    cosine_mixture, create_bounds, cross_in_tray, de_jong_step2, dejong_f5_foxholes,
    different_powers, discus, dixons_price, drop_wave, easom, eggholder, elliptic,
    epistatic_michalewicz, expanded_griewank_rosenbrock, exponential, forrester_2008,
    freudenstein_roth, g04_constraint1, g04_constraint2, g04_constraint3, g04_constraint4,
    g04_constraint5, g04_constraint6, g04_objective, g06_constraint1, g06_constraint2,
    g06_objective, g08_constraint1, g08_constraint2, g08_objective, g09_constraint1,
    g09_constraint2, g09_constraint3, g09_constraint4, g09_objective, g09_optimum, g24_constraint1,
    g24_constraint2, g24_objective, get_function_bounds, get_function_bounds_2d,
    get_function_bounds_vec, get_function_metadata, goldstein_price, gramacy_lee_2012,
    gramacy_lee_function, griewank, griewank2, happycat, hartman_3d, hartman_4d, hartman_6d,
    himmelblau, holder_table, katsuura, keanes_bump_constraint1, keanes_bump_constraint2,
    keanes_bump_objective, lampinen_simplified, langermann, levi13, levy, levy_n13, matyas,
    mccormick, michalewicz, mishras_bird_constraint, mishras_bird_objective, periodic,
    perm_0_d_beta, perm_d_beta, pinter, powell, power_sum, qing, quadratic, quartic, rastrigin,
    ridge, rosenbrock, rosenbrock_disk_constraint, rosenbrock_objective, rotated_hyper_ellipsoid,
    salomon, salomon_corrected, schaffer_n2, schaffer_n4, schwefel, schwefel2, sharp_ridge, shekel,
    shubert, six_hump_camel, sphere, step, styblinski_tang2, sum_of_different_powers, sum_squares,
    tablet, three_hump_camel, trid, vincent, whitley, xin_she_yang_n1, xin_she_yang_n2,
    xin_she_yang_n3, xin_she_yang_n4, zakharov, zakharov2,
};
use ndarray::Array1;
use proptest::prelude::*;

type TestFn = fn(&Array1<f64>) -> f64;

#[allow(
    deprecated,
    reason = "phase 4 verification of deprecated happy_cat alias parity"
)]
fn happy_cat_wrapper(x: &Array1<f64>) -> f64 {
    happy_cat(x)
}

fn all_126_functions() -> [(&'static str, TestFn); 126] {
    [
        ("ackley", ackley),
        ("ackley_n2", ackley_n2),
        ("ackley_n3", ackley_n3),
        ("alpine_n1", alpine_n1),
        ("alpine_n2", alpine_n2),
        ("beale", beale),
        ("bent_cigar", bent_cigar),
        ("bent_cigar_alt", bent_cigar_alt),
        ("binh_korn_constraint1", binh_korn_constraint1),
        ("binh_korn_constraint2", binh_korn_constraint2),
        ("binh_korn_weighted", binh_korn_weighted),
        ("bird", bird),
        ("bohachevsky1", bohachevsky1),
        ("bohachevsky2", bohachevsky2),
        ("bohachevsky3", bohachevsky3),
        ("booth", booth),
        ("branin", branin),
        ("brown", brown),
        ("bukin_n6", bukin_n6),
        ("chung_reynolds", chung_reynolds),
        ("cigar", cigar),
        ("colville", colville),
        ("cosine_mixture", cosine_mixture),
        ("cross_in_tray", cross_in_tray),
        ("de_jong_step2", de_jong_step2),
        ("dejong_f5_foxholes", dejong_f5_foxholes),
        ("different_powers", different_powers),
        ("discus", discus),
        ("dixons_price", dixons_price),
        ("drop_wave", drop_wave),
        ("easom", easom),
        ("eggholder", eggholder),
        ("elliptic", elliptic),
        ("epistatic_michalewicz", epistatic_michalewicz),
        ("expanded_griewank_rosenbrock", expanded_griewank_rosenbrock),
        ("exponential", exponential),
        ("forrester_2008", forrester_2008),
        ("freudenstein_roth", freudenstein_roth),
        ("g04_constraint1", g04_constraint1),
        ("g04_constraint2", g04_constraint2),
        ("g04_constraint3", g04_constraint3),
        ("g04_constraint4", g04_constraint4),
        ("g04_constraint5", g04_constraint5),
        ("g04_constraint6", g04_constraint6),
        ("g04_objective", g04_objective),
        ("g06_constraint1", g06_constraint1),
        ("g06_constraint2", g06_constraint2),
        ("g06_objective", g06_objective),
        ("g08_constraint1", g08_constraint1),
        ("g08_constraint2", g08_constraint2),
        ("g08_objective", g08_objective),
        ("g09_constraint1", g09_constraint1),
        ("g09_constraint2", g09_constraint2),
        ("g09_constraint3", g09_constraint3),
        ("g09_constraint4", g09_constraint4),
        ("g09_objective", g09_objective),
        ("g24_constraint1", g24_constraint1),
        ("g24_constraint2", g24_constraint2),
        ("g24_objective", g24_objective),
        ("goldstein_price", goldstein_price),
        ("gramacy_lee_2012", gramacy_lee_2012),
        ("gramacy_lee_function", gramacy_lee_function),
        ("griewank", griewank),
        ("griewank2", griewank2),
        ("happy_cat", happy_cat_wrapper),
        ("happycat", happycat),
        ("hartman_3d", hartman_3d),
        ("hartman_4d", hartman_4d),
        ("hartman_6d", hartman_6d),
        ("himmelblau", himmelblau),
        ("holder_table", holder_table),
        ("katsuura", katsuura),
        ("keanes_bump_constraint1", keanes_bump_constraint1),
        ("keanes_bump_constraint2", keanes_bump_constraint2),
        ("keanes_bump_objective", keanes_bump_objective),
        ("lampinen_simplified", lampinen_simplified),
        ("langermann", langermann),
        ("levi13", levi13),
        ("levy", levy),
        ("levy_n13", levy_n13),
        ("matyas", matyas),
        ("mccormick", mccormick),
        ("michalewicz", michalewicz),
        ("mishras_bird_constraint", mishras_bird_constraint),
        ("mishras_bird_objective", mishras_bird_objective),
        ("periodic", periodic),
        ("perm_0_d_beta", perm_0_d_beta),
        ("perm_d_beta", perm_d_beta),
        ("pinter", pinter),
        ("powell", powell),
        ("power_sum", power_sum),
        ("qing", qing),
        ("quadratic", quadratic),
        ("quartic", quartic),
        ("rastrigin", rastrigin),
        ("ridge", ridge),
        ("rosenbrock", rosenbrock),
        ("rosenbrock_disk_constraint", rosenbrock_disk_constraint),
        ("rosenbrock_objective", rosenbrock_objective),
        ("rotated_hyper_ellipsoid", rotated_hyper_ellipsoid),
        ("salomon", salomon),
        ("salomon_corrected", salomon_corrected),
        ("schaffer_n2", schaffer_n2),
        ("schaffer_n4", schaffer_n4),
        ("schwefel", schwefel),
        ("schwefel2", schwefel2),
        ("sharp_ridge", sharp_ridge),
        ("shekel", shekel),
        ("shubert", shubert),
        ("six_hump_camel", six_hump_camel),
        ("sphere", sphere),
        ("step", step),
        ("styblinski_tang2", styblinski_tang2),
        ("sum_of_different_powers", sum_of_different_powers),
        ("sum_squares", sum_squares),
        ("tablet", tablet),
        ("three_hump_camel", three_hump_camel),
        ("trid", trid),
        ("vincent", vincent),
        ("whitley", whitley),
        ("xin_she_yang_n1", xin_she_yang_n1),
        ("xin_she_yang_n2", xin_she_yang_n2),
        ("xin_she_yang_n3", xin_she_yang_n3),
        ("xin_she_yang_n4", xin_she_yang_n4),
        ("zakharov", zakharov),
        ("zakharov2", zakharov2),
    ]
}

fn lerp(lo: f64, hi: f64, t: f64) -> f64 {
    lo + (hi - lo) * t
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// INVARIANT: `create_bounds` produces a `(2, n)` matrix whose first row
    /// equals `lower` and second row equals `upper`, across `n = 0..64` and
    /// arbitrary finite/large/tiny scales.
    #[test]
    fn create_bounds_shape_and_values(
        n in 0usize..64,
        lower in -1.0e6_f64..0.0_f64,
        span in 1.0e-9_f64..1.0e6_f64,
    ) {
        let upper = lower + span;
        let b = create_bounds(n, lower, upper);
        prop_assert_eq!(b.dim(), (2, n));
        for col in 0..n {
            prop_assert_eq!(b[[0, col]], lower);
            prop_assert_eq!(b[[1, col]], upper);
        }
    }

    /// INVARIANT: All 126 benchmark/constraint functions evaluate to finite,
    /// non-NaN values for interior points sampled uniformly in `(0.01, 0.99)`
    /// of their declared metadata bounds. (Using `(0.01, 0.99)` avoids the
    /// `0/0` boundary singularity of `g08_objective` at `x1 = 0`.)
    #[test]
    fn all_126_functions_finite_in_bounds(
        ts in prop::collection::vec(0.01_f64..0.99_f64, 7),
    ) {
        let meta = get_function_metadata();
        for (name, func) in all_126_functions() {
            let m = &meta[name];
            let coords: Vec<f64> = m
                .bounds
                .iter()
                .enumerate()
                .map(|(i, &(lo, hi))| lerp(lo, hi, ts[i % ts.len()]))
                .collect();
            let x = Array1::from(coords);
            let val = func(&x);
            prop_assert!(
                val.is_finite(),
                "{name} returned non-finite value {val} at {x:?}"
            );
        }
    }

    /// INVARIANT: Equivalent function pairs and deprecated aliases produce
    /// identical values across arbitrary vectors.
    #[test]
    fn alias_and_variant_parities(
        coords in prop::collection::vec(-5.0_f64..5.0_f64, 2..6),
    ) {
        let x = Array1::from(coords.clone());
        let x2 = Array1::from(vec![coords[0], coords[1]]);

        prop_assert!((happy_cat_wrapper(&x) - happycat(&x)).abs() <= 1e-12);
        prop_assert!((levi13(&x2) - levy_n13(&x2)).abs() <= 1e-12);
        prop_assert!((zakharov2(&x) - zakharov(&x)).abs() <= 1e-12);
        prop_assert!((griewank2(&x) - griewank(&x)).abs() <= 1e-12);
        prop_assert!((bent_cigar_alt(&x) - bent_cigar(&x)).abs() <= 1e-12);
        prop_assert!((rosenbrock_objective(&x2) - rosenbrock(&x2)).abs() <= 1e-12);
        prop_assert!((quadratic(&x) - sphere(&x)).abs() <= 1e-12);
        prop_assert!((de_jong_step2(&x) - step(&x)).abs() <= 1e-12);
        prop_assert!((different_powers(&x) - sum_of_different_powers(&x)).abs() <= 1e-12);

        let norm_sq: f64 = x.iter().map(|v| v * v).sum();
        if norm_sq > 0.0 {
            prop_assert!((salomon(&x) - salomon_corrected(&x)).abs() <= 1e-12);
        }
    }

    /// INVARIANT: General N-D functions remain finite across odd, even,
    /// `N = 1`, and larger `N = 17` dimensions.
    #[test]
    fn nd_functions_variable_dimensions(
        dim in prop::sample::select(vec![1usize, 2, 3, 4, 5, 8, 17]),
        seed in -2.0_f64..2.0_f64,
    ) {
        let pos_coords: Vec<f64> = (0..dim)
            .map(|i| 0.3 + 0.4 * ((i as f64 + 1.0) * 0.37).sin().abs())
            .collect();
        let sym_coords: Vec<f64> = (0..dim)
            .map(|i| seed * (((i as f64) + 1.0) * 0.5).cos())
            .collect();
        let x_pos = Array1::from(pos_coords);
        let x_sym = Array1::from(sym_coords);

        let nd_any: [(&str, TestFn); 39] = [
            ("ackley", ackley),
            ("alpine_n1", alpine_n1),
            ("bent_cigar", bent_cigar),
            ("bent_cigar_alt", bent_cigar_alt),
            ("chung_reynolds", chung_reynolds),
            ("cigar", cigar),
            ("cosine_mixture", cosine_mixture),
            ("de_jong_step2", de_jong_step2),
            ("different_powers", different_powers),
            ("discus", discus),
            ("dixons_price", dixons_price),
            ("elliptic", elliptic),
            ("epistatic_michalewicz", epistatic_michalewicz),
            ("expanded_griewank_rosenbrock", expanded_griewank_rosenbrock),
            ("exponential", exponential),
            ("griewank", griewank),
            ("griewank2", griewank2),
            ("happycat", happycat),
            ("katsuura", katsuura),
            ("lampinen_simplified", lampinen_simplified),
            ("levy", levy),
            ("periodic", periodic),
            ("perm_0_d_beta", perm_0_d_beta),
            ("perm_d_beta", perm_d_beta),
            ("pinter", pinter),
            ("powell", powell),
            ("qing", qing),
            ("quadratic", quadratic),
            ("quartic", quartic),
            ("rastrigin", rastrigin),
            ("ridge", ridge),
            ("rotated_hyper_ellipsoid", rotated_hyper_ellipsoid),
            ("salomon", salomon),
            ("salomon_corrected", salomon_corrected),
            ("schwefel", schwefel),
            ("schwefel2", schwefel2),
            ("sharp_ridge", sharp_ridge),
            ("sphere", sphere),
            ("sum_squares", sum_squares),
        ];
        for (name, f) in nd_any {
            prop_assert!(f(&x_sym).is_finite(), "{name} non-finite at dim={dim}");
        }
        // Positive-domain N-D functions (`alpine_n2`, `michalewicz`, `vincent`, `keanes_bump_objective`)
        for (name, f) in [
            ("alpine_n2", alpine_n2 as TestFn),
            ("michalewicz", michalewicz as TestFn),
            ("vincent", vincent as TestFn),
            ("keanes_bump_objective", keanes_bump_objective as TestFn),
            ("power_sum", power_sum as TestFn),
            ("shekel", shekel as TestFn),
            ("shubert", shubert as TestFn),
            ("step", step as TestFn),
            ("styblinski_tang2", styblinski_tang2 as TestFn),
            ("sum_of_different_powers", sum_of_different_powers as TestFn),
            ("tablet", tablet as TestFn),
            ("trid", trid as TestFn),
            ("whitley", whitley as TestFn),
            ("xin_she_yang_n1", xin_she_yang_n1 as TestFn),
            ("xin_she_yang_n2", xin_she_yang_n2 as TestFn),
            ("xin_she_yang_n3", xin_she_yang_n3 as TestFn),
            ("xin_she_yang_n4", xin_she_yang_n4 as TestFn),
            ("zakharov", zakharov as TestFn),
            ("zakharov2", zakharov2 as TestFn),
        ] {
            prop_assert!(f(&x_pos).is_finite(), "{name} non-finite at dim={dim}");
        }
        if dim >= 2 {
            prop_assert!(brown(&x_sym).is_finite());
            prop_assert!(rosenbrock(&x_sym).is_finite());
            prop_assert!(colville(&x_sym).is_finite());
            prop_assert!(langermann(&x_pos).is_finite());
        }
    }
}

#[test]
fn bounds_helpers_and_metadata_cover_all_126_functions() {
    let meta = get_function_metadata();
    let funcs = all_126_functions();
    assert_eq!(meta.len(), 126);
    assert_eq!(funcs.len(), 126);

    let default_bounds = (-42.0, 42.0);
    for (name, _) in &funcs {
        let m = meta
            .get(*name)
            .unwrap_or_else(|| panic!("missing metadata for {name}"));
        let opt_bounds = get_function_bounds(name);
        assert_eq!(opt_bounds.as_ref(), Some(&m.bounds));

        let b2d = get_function_bounds_2d(name, default_bounds);
        let bvec = get_function_bounds_vec(name, default_bounds);
        if m.bounds.len() >= 2 {
            assert_eq!(b2d, [m.bounds[0], m.bounds[1]]);
            assert_eq!(bvec, m.bounds);
        } else {
            assert_eq!(b2d, [default_bounds; 2]);
            assert_eq!(bvec, vec![default_bounds; 2]);
        }
    }

    assert!(get_function_bounds("__unknown_test_function__").is_none());
    assert_eq!(
        get_function_bounds_2d("__unknown_test_function__", default_bounds),
        [default_bounds; 2]
    );
    assert_eq!(
        get_function_bounds_vec("__unknown_test_function__", default_bounds),
        vec![default_bounds; 2]
    );
    assert_eq!(create_bounds(0, -1.0, 1.0).dim(), (2, 0));
}

#[test]
fn boundary_corners_empty_arrays_and_g09_optimum() {
    let meta = get_function_metadata();
    for (name, func) in all_126_functions() {
        let m = &meta[name];
        let lo_vec: Vec<f64> = m.bounds.iter().map(|&(lo, _)| lo).collect();
        let hi_vec: Vec<f64> = m.bounds.iter().map(|&(_, hi)| hi).collect();
        let lo_val = func(&Array1::from(lo_vec));
        let hi_val = func(&Array1::from(hi_vec));
        if name == "g08_objective" {
            // At x1 = 0 (lower bound), g08_objective evaluates 0/0 -> NaN (outside feasible domain).
            assert!(lo_val.is_nan());
            assert!(hi_val.is_finite());
        } else {
            assert!(lo_val.is_finite(), "{name} non-finite at lower corner");
            assert!(hi_val.is_finite(), "{name} non-finite at upper corner");
        }
    }

    // Empty-slice N=0 handling on functions supporting 0D
    let empty = Array1::from(Vec::<f64>::new());
    for (name, f, expected) in [
        ("bent_cigar", bent_cigar as TestFn, 0.0),
        ("bent_cigar_alt", bent_cigar_alt as TestFn, 0.0),
        ("cigar", cigar as TestFn, 0.0),
        ("discus", discus as TestFn, 0.0),
        ("dixons_price", dixons_price as TestFn, 0.0),
        ("elliptic", elliptic as TestFn, 0.0),
        ("levy", levy as TestFn, 0.0),
        ("ridge", ridge as TestFn, 0.0),
        ("sharp_ridge", sharp_ridge as TestFn, 0.0),
        ("tablet", tablet as TestFn, 0.0),
        ("sphere", sphere as TestFn, 0.0),
        ("quadratic", quadratic as TestFn, 0.0),
        ("salomon_corrected", salomon_corrected as TestFn, 0.0),
        ("exponential", exponential as TestFn, -1.0),
        ("periodic", periodic as TestFn, 0.9),
    ] {
        let val = f(&empty);
        assert!(
            (val - expected).abs() < 1e-12,
            "{name} on empty array: expected {expected}, got {val}"
        );
    }

    // g09_optimum verification
    let opt = g09_optimum();
    assert_eq!(opt.len(), 7);
    let g09_meta = &meta["g09_objective"];
    for (i, (&coord, &(lo, hi))) in opt.iter().zip(g09_meta.bounds.iter()).enumerate() {
        assert!(
            coord >= lo && coord <= hi,
            "g09_optimum[{i}] = {coord} outside [{lo}, {hi}]"
        );
    }
    assert!(g09_constraint1(&opt) <= 1e-6);
    assert!(g09_constraint2(&opt) <= 1e-6);
    assert!(g09_constraint3(&opt) <= 1e-6);
    assert!(g09_constraint4(&opt) <= 1e-6);
    let obj_val = g09_objective(&opt);
    assert!((obj_val - g09_meta.global_minima[0].1).abs() < 1e-5);
}
