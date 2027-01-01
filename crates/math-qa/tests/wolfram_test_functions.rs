//! Wolfram cross-check: all 127 public functions in `math-test-functions/src/functions`
//! (126 benchmark/constraint functions + `g09_optimum`) and metadata/bounds helpers.
//!
//! Oracle: `wolfram/test_functions.wls` (textbook closed forms).
//! Exact agreement expected; tolerance 1e-12 relative (1e-9 absolute
//! at the known zeros).

use std::collections::HashSet;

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
use math_qa::{
    QaResult, assert_close_abs, assert_finite_close, emit_result, provenance, reference,
};
use ndarray::Array1;

const CASE: &str = "test_functions";
const CASE_ID: &str = "math-qa.test-functions.v1";
const TOL_REL: f64 = 1e-12;
const TOL_ZERO_ABS: f64 = 1e-9;

fn a(coords: &[f64]) -> Array1<f64> {
    Array1::from(coords.to_vec())
}

#[test]
fn wolfram_test_functions() {
    let Some(ref_json) = reference(CASE, "test_functions.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let values: serde_json::Value = ref_json["values"].clone();
    let values_map = values.as_object().expect("values object");

    let meta = get_function_metadata();
    assert_eq!(
        meta.len(),
        126,
        "expected 126 registered benchmark functions"
    );

    // Verify bounds helpers on metadata functions.
    for (name, m) in &meta {
        let b = get_function_bounds(name).expect("bounds present");
        assert_eq!(b, m.bounds);
        let b2d = get_function_bounds_2d(name, (-99.0, 99.0));
        let bvec = get_function_bounds_vec(name, (-99.0, 99.0));
        assert_eq!(
            bvec, m.bounds,
            "1-D and N-D bounds must be preserved for {name}"
        );
        if m.bounds.len() >= 2 {
            assert_eq!(b2d, [m.bounds[0], m.bounds[1]]);
        } else {
            assert_eq!(b2d, [(-99.0, 99.0); 2]);
        }
        let cb = create_bounds(m.bounds.len(), m.bounds[0].0, m.bounds[0].1);
        assert_eq!(cb.dim(), (2, m.bounds.len()));
    }
    assert!(get_function_bounds("nonexistent_fn").is_none());
    assert_eq!(
        get_function_bounds_vec("nonexistent_fn", (-99.0, 99.0)),
        vec![(-99.0, 99.0); 2]
    );
    // Verify 1-D bounds preservation for 1-D benchmark functions.
    for name in ["forrester_2008", "gramacy_lee_2012", "gramacy_lee_function"] {
        assert_eq!(
            get_function_bounds_vec(name, (-99.0, 99.0)).len(),
            1,
            "{name} must preserve 1-D bounds"
        );
    }
    // Verify corrected Wave 1 metadata for beale, ackley_n3, and binh_korn_weighted.
    let beale_meta = &meta["beale"];
    assert_eq!(beale_meta.bounds, vec![(-4.5, 4.5), (-4.5, 4.5)]);
    assert!(beale_meta.multimodal);
    let ackley_n3_meta = &meta["ackley_n3"];
    assert_eq!(ackley_n3_meta.global_minima.len(), 2);
    assert_finite_close(
        ackley_n3(&Array1::from(ackley_n3_meta.global_minima[0].0.clone())),
        ackley_n3_meta.global_minima[0].1,
        TOL_REL,
        "ackley_n3 symmetric min 0",
    );
    assert_finite_close(
        ackley_n3(&Array1::from(ackley_n3_meta.global_minima[1].0.clone())),
        ackley_n3_meta.global_minima[1].1,
        TOL_REL,
        "ackley_n3 symmetric min 1",
    );
    let bk_meta = &meta["binh_korn_weighted"];
    assert_eq!(bk_meta.global_minima[0].0, vec![0.0, 0.0]);
    assert_close_abs(
        binh_korn_weighted(&Array1::from(bk_meta.global_minima[0].0.clone())),
        bk_meta.global_minima[0].1,
        TOL_ZERO_ABS,
        "binh_korn_weighted origin min",
    );

    let rd_meta = meta
        .get("rosenbrock_disk_constraint")
        .expect("rosenbrock_disk_constraint metadata");
    let rd_min_x = Array1::from(rd_meta.global_minima[0].0.clone());

    let g09_opt = g09_optimum();
    let g09_meta = meta.get("g09_objective").expect("g09_objective metadata");
    assert_eq!(g09_opt.to_vec(), g09_meta.global_minima[0].0);
    assert!(g09_constraint1(&g09_opt) <= 1e-5);
    assert!(g09_constraint2(&g09_opt) <= 1e-5);
    assert!(g09_constraint3(&g09_opt) <= 1e-5);
    assert!(g09_constraint4(&g09_opt) <= 1e-5);

    let meta_pt = |name: &str, idx: usize| -> Array1<f64> {
        Array1::from(meta[name].global_minima[idx].0.clone())
    };

    #[allow(
        deprecated,
        reason = "phase 4 verification of deprecated happy_cat alias parity"
    )]
    let happy_cat_eval = |x: &Array1<f64>| happy_cat(x);

    let mut cases: Vec<(&str, f64, Option<f64>)> = vec![
        // --- Existing 30 baseline keys ---
        ("sphere_123", sphere(&a(&[1.0, 2.0, 3.0])), Some(14.0)),
        ("rosenbrock_11", rosenbrock(&a(&[1.0, 1.0])), Some(0.0)),
        ("rosenbrock_m11", rosenbrock(&a(&[-1.0, 1.0])), Some(4.0)),
        ("rastrigin_half", rastrigin(&a(&[0.5, -0.5])), Some(40.5)),
        ("ackley_00", ackley(&a(&[0.0, 0.0])), Some(0.0)),
        (
            "ackley_11",
            ackley(&a(&[1.0, 1.0])),
            Some(20.0 - 20.0 * (-0.2f64).exp()),
        ),
        ("katsuura_0", katsuura(&a(&[0.0, 0.0])), Some(0.0)),
        ("katsuura_asym", katsuura(&a(&[0.15, -0.35])), None),
        ("pinter_0", pinter(&a(&[0.0, 0.0, 0.0])), Some(0.0)),
        ("pinter_asym", pinter(&a(&[0.3, -0.7, 0.5])), None),
        ("xsy4_0", xin_she_yang_n4(&a(&[0.0, 0.0])), Some(-1.0)),
        ("xsy4_asym", xin_she_yang_n4(&a(&[0.4, -0.6])), None),
        (
            "egr_11",
            expanded_griewank_rosenbrock(&a(&[1.0, 1.0])),
            Some(0.0),
        ),
        (
            "egr_asym",
            expanded_griewank_rosenbrock(&a(&[0.5, -0.25, 0.75])),
            None,
        ),
        (
            "binh_korn_c1",
            binh_korn_constraint1(&a(&[2.0, 3.0])),
            Some(-7.0),
        ),
        ("ackley_n2_00", ackley_n2(&a(&[0.0, 0.0])), Some(-200.0)),
        ("ackley_n2_asym", ackley_n2(&a(&[0.5, 0.25])), None),
        ("levy_n13_00", levy_n13(&a(&[0.0, 0.0])), Some(2.0)),
        ("levy_n13_asym", levy_n13(&a(&[2.0, 0.5])), Some(2.25)),
        ("xsy3_00", xin_she_yang_n3(&a(&[0.0, 0.0])), Some(-1.0)),
        ("xsy3_12", xin_she_yang_n3(&a(&[1.0, 2.0])), None),
        ("perm_d_12", perm_d_beta(&a(&[1.0, 2.0])), Some(0.0)),
        ("perm_d_21", perm_d_beta(&a(&[2.0, 1.0])), Some(1.328125)),
        ("ridge_m50", ridge(&a(&[-5.0, 0.0])), Some(-5.0)),
        ("ridge_12", ridge(&a(&[1.0, 2.0])), Some(201.0)),
        ("schaffer_n2_11", schaffer_n2(&a(&[1.0, 1.0])), None),
        ("schaffer_n2_21", schaffer_n2(&a(&[2.0, 1.0])), None),
        ("xsy1_12", xin_she_yang_n1(&a(&[1.0, 2.0])), Some(5.0)),
        ("xsy1_m23", xin_she_yang_n1(&a(&[-2.0, 3.0])), Some(11.0)),
        (
            "rosenbrock_disk_min",
            rosenbrock_disk_constraint(&rd_min_x),
            Some(-2.0),
        ),
        // --- Additional points for the 17 baseline functions ---
        ("ackley_asym3d", ackley(&a(&[1.2, -0.7, 2.5])), None),
        ("ackley_n2_asym2", ackley_n2(&a(&[-1.75, 2.25])), None),
        (
            "binh_korn_c1_feas",
            binh_korn_constraint1(&a(&[1.5, 2.0])),
            None,
        ),
        (
            "binh_korn_c1_infeas",
            binh_korn_constraint1(&a(&[0.5, 2.9])),
            None,
        ),
        (
            "binh_korn_c1_min",
            binh_korn_constraint1(&meta_pt("binh_korn_constraint1", 0)),
            Some(-25.0),
        ),
        (
            "egr_asym2",
            expanded_griewank_rosenbrock(&a(&[-1.2, 0.8])),
            None,
        ),
        ("katsuura_asym2", katsuura(&a(&[0.37, -0.19, 0.41])), None),
        ("levy_n13_min", levy_n13(&meta_pt("levy_n13", 0)), Some(0.0)),
        ("perm_d_asym", perm_d_beta(&a(&[-0.7, 1.3])), None),
        ("pinter_asym2", pinter(&a(&[-1.2, 2.4])), None),
        (
            "rastrigin_min",
            rastrigin(&meta_pt("rastrigin", 0)),
            Some(0.0),
        ),
        ("rastrigin_asym", rastrigin(&a(&[1.2, -0.7, 0.35])), None),
        ("ridge_asym", ridge(&a(&[2.5, -1.5, 0.75])), None),
        ("rosenbrock_asym", rosenbrock(&a(&[0.3, -1.2, 0.7])), None),
        (
            "rosenbrock_disk_feas",
            rosenbrock_disk_constraint(&a(&[0.6, -0.8])),
            Some(-1.0),
        ),
        (
            "rosenbrock_disk_infeas",
            rosenbrock_disk_constraint(&a(&[1.2, 1.1])),
            None,
        ),
        (
            "schaffer_n2_min",
            schaffer_n2(&meta_pt("schaffer_n2", 0)),
            Some(0.0),
        ),
        ("sphere_min", sphere(&a(&[0.0, 0.0, 0.0])), Some(0.0)),
        ("sphere_asym", sphere(&a(&[-1.5, 2.25])), None),
        (
            "xsy1_min",
            xin_she_yang_n1(&meta_pt("xin_she_yang_n1", 0)),
            Some(0.0),
        ),
        ("xsy3_asym", xin_she_yang_n3(&a(&[-2.5, 3.5])), None),
        ("xsy4_asym2", xin_she_yang_n4(&a(&[-1.8, 2.3, -0.9])), None),
        // --- Remaining 81 unconstrained / multimodal / unimodal functions ---
        ("ackley_n3_min", ackley_n3(&a(&[0.682584, -0.36075])), None),
        ("ackley_n3_p1", ackley_n3(&a(&[1.5, -2.25])), None),
        ("ackley_n3_p2", ackley_n3(&a(&[-3.1, 0.8])), None),
        (
            "alpine_n1_min",
            alpine_n1(&meta_pt("alpine_n1", 0)),
            Some(0.0),
        ),
        ("alpine_n1_p1", alpine_n1(&a(&[1.3, -2.7])), None),
        ("alpine_n1_p2", alpine_n1(&a(&[-0.4, 3.8, -1.2])), None),
        ("alpine_n2_min", alpine_n2(&meta_pt("alpine_n2", 0)), None),
        ("alpine_n2_p1", alpine_n2(&a(&[1.5, 4.2])), None),
        ("alpine_n2_p2", alpine_n2(&a(&[2.3, 6.7, 8.1])), None),
        ("beale_min", beale(&meta_pt("beale", 0)), Some(0.0)),
        ("beale_p1", beale(&a(&[1.2, -0.7])), None),
        ("beale_p2", beale(&a(&[-2.1, 1.4])), None),
        (
            "bent_cigar_min",
            bent_cigar(&meta_pt("bent_cigar", 0)),
            Some(0.0),
        ),
        ("bent_cigar_p1", bent_cigar(&a(&[1.5, -0.25])), None),
        ("bent_cigar_p2", bent_cigar(&a(&[-3.2, 0.4, -0.15])), None),
        (
            "bent_cigar_alt_min",
            bent_cigar_alt(&meta_pt("bent_cigar_alt", 0)),
            Some(0.0),
        ),
        ("bent_cigar_alt_p1", bent_cigar_alt(&a(&[1.5, -0.25])), None),
        (
            "bent_cigar_alt_p2",
            bent_cigar_alt(&a(&[-3.2, 0.4, -0.15])),
            None,
        ),
        ("bird_min1", bird(&meta_pt("bird", 0)), None),
        ("bird_min2", bird(&meta_pt("bird", 1)), None),
        ("bird_p1", bird(&a(&[1.2, -2.3])), None),
        ("bird_p2", bird(&a(&[-3.5, 1.8])), None),
        (
            "bohachevsky1_min",
            bohachevsky1(&meta_pt("bohachevsky1", 0)),
            Some(0.0),
        ),
        ("bohachevsky1_p1", bohachevsky1(&a(&[1.3, -2.7])), None),
        ("bohachevsky1_p2", bohachevsky1(&a(&[-0.4, 3.1])), None),
        (
            "bohachevsky2_min",
            bohachevsky2(&meta_pt("bohachevsky2", 0)),
            Some(0.0),
        ),
        ("bohachevsky2_p1", bohachevsky2(&a(&[1.3, -2.7])), None),
        ("bohachevsky2_p2", bohachevsky2(&a(&[-0.4, 3.1])), None),
        (
            "bohachevsky3_min",
            bohachevsky3(&meta_pt("bohachevsky3", 0)),
            Some(0.0),
        ),
        ("bohachevsky3_p1", bohachevsky3(&a(&[1.3, -2.7])), None),
        ("bohachevsky3_p2", bohachevsky3(&a(&[-0.4, 3.1])), None),
        ("booth_min", booth(&meta_pt("booth", 0)), Some(0.0)),
        ("booth_p1", booth(&a(&[-2.5, 1.7])), None),
        ("booth_p2", booth(&a(&[4.2, -3.1])), None),
        ("branin_min1", branin(&meta_pt("branin", 0)), None),
        ("branin_min2", branin(&meta_pt("branin", 1)), None),
        ("branin_min3", branin(&meta_pt("branin", 2)), None),
        ("branin_p1", branin(&a(&[-1.5, 7.2])), None),
        ("branin_p2", branin(&a(&[4.3, 1.8])), None),
        ("brown_min", brown(&meta_pt("brown", 0)), Some(0.0)),
        ("brown_p1", brown(&a(&[0.7, -0.4])), None),
        ("brown_p2", brown(&a(&[1.2, 2.3, 0.5])), None),
        ("bukin_n6_min", bukin_n6(&meta_pt("bukin_n6", 0)), Some(0.0)),
        ("bukin_n6_p1", bukin_n6(&a(&[-7.5, -1.2])), None),
        ("bukin_n6_p2", bukin_n6(&a(&[-12.3, 2.4])), None),
        (
            "chung_reynolds_min",
            chung_reynolds(&meta_pt("chung_reynolds", 0)),
            Some(0.0),
        ),
        ("chung_reynolds_p1", chung_reynolds(&a(&[1.5, -2.5])), None),
        (
            "chung_reynolds_p2",
            chung_reynolds(&a(&[-0.8, 3.1, 1.2])),
            None,
        ),
        ("cigar_min", cigar(&meta_pt("cigar", 0)), Some(0.0)),
        ("cigar_p1", cigar(&a(&[1.5, -0.25])), None),
        ("cigar_p2", cigar(&a(&[-3.2, 0.4, -0.15])), None),
        ("colville_min", colville(&meta_pt("colville", 0)), Some(0.0)),
        ("colville_p1", colville(&a(&[0.5, -1.2, 2.3, -0.7])), None),
        ("colville_p2", colville(&a(&[-1.5, 2.0, -0.5, 3.1])), None),
        (
            "cosine_mixture_min",
            cosine_mixture(&meta_pt("cosine_mixture", 0)),
            Some(-0.2),
        ),
        (
            "cosine_mixture_p1",
            cosine_mixture(&a(&[0.35, -0.72])),
            None,
        ),
        (
            "cosine_mixture_p2",
            cosine_mixture(&a(&[-0.18, 0.64, -0.45])),
            None,
        ),
        (
            "cross_in_tray_min",
            cross_in_tray(&meta_pt("cross_in_tray", 0)),
            None,
        ),
        ("cross_in_tray_p1", cross_in_tray(&a(&[2.7, -4.1])), None),
        ("cross_in_tray_p2", cross_in_tray(&a(&[-6.3, 1.9])), None),
        (
            "de_jong_step2_min",
            de_jong_step2(&meta_pt("de_jong_step2", 0)),
            Some(0.0),
        ),
        ("de_jong_step2_p1", de_jong_step2(&a(&[1.25, -2.75])), None),
        (
            "de_jong_step2_p2",
            de_jong_step2(&a(&[-4.1, 0.3, 3.8])),
            None,
        ),
        (
            "dejong_f5_foxholes_min",
            dejong_f5_foxholes(&meta_pt("dejong_f5_foxholes", 0)),
            None,
        ),
        (
            "dejong_f5_foxholes_p1",
            dejong_f5_foxholes(&a(&[12.5, -24.3])),
            None,
        ),
        (
            "dejong_f5_foxholes_p2",
            dejong_f5_foxholes(&a(&[-15.7, 31.8])),
            None,
        ),
        (
            "different_powers_min",
            different_powers(&meta_pt("different_powers", 0)),
            Some(0.0),
        ),
        (
            "different_powers_p1",
            different_powers(&a(&[0.4, -0.7])),
            None,
        ),
        (
            "different_powers_p2",
            different_powers(&a(&[-0.25, 0.85, -0.5])),
            None,
        ),
        ("discus_min", discus(&meta_pt("discus", 0)), Some(0.0)),
        ("discus_p1", discus(&a(&[0.25, -1.5])), None),
        ("discus_p2", discus(&a(&[-0.15, 3.2, -2.4])), None),
        (
            "dixons_price_min",
            dixons_price(&meta_pt("dixons_price", 0)),
            Some(0.0),
        ),
        ("dixons_price_p1", dixons_price(&a(&[2.3, -1.4])), None),
        (
            "dixons_price_p2",
            dixons_price(&a(&[-0.8, 1.9, -2.5])),
            None,
        ),
        (
            "drop_wave_min",
            drop_wave(&meta_pt("drop_wave", 0)),
            Some(-1.0),
        ),
        ("drop_wave_p1", drop_wave(&a(&[1.1, -0.6])), None),
        ("drop_wave_p2", drop_wave(&a(&[-2.4, 1.7])), None),
        ("easom_min", easom(&meta_pt("easom", 0)), Some(-1.0)),
        ("easom_p1", easom(&a(&[2.7, 3.4])), None),
        ("easom_p2", easom(&a(&[2.5, 3.8])), None),
        ("eggholder_min", eggholder(&meta_pt("eggholder", 0)), None),
        ("eggholder_p1", eggholder(&a(&[123.4, -234.5])), None),
        ("eggholder_p2", eggholder(&a(&[-312.7, 89.2])), None),
        ("elliptic_min", elliptic(&meta_pt("elliptic", 0)), Some(0.0)),
        ("elliptic_p1", elliptic(&a(&[1.3, -2.7])), None),
        ("elliptic_p2", elliptic(&a(&[-0.5, 1.8, -0.9])), None),
        (
            "epistatic_michalewicz_p1",
            epistatic_michalewicz(&a(&[1.7, 2.3])),
            None,
        ),
        (
            "epistatic_michalewicz_p2",
            epistatic_michalewicz(&a(&[0.8, 2.1, 1.4])),
            None,
        ),
        (
            "exponential_min",
            exponential(&meta_pt("exponential", 0)),
            Some(-1.0),
        ),
        ("exponential_p1", exponential(&a(&[0.35, -0.75])), None),
        ("exponential_p2", exponential(&a(&[-0.6, 0.25, 0.45])), None),
        (
            "forrester_2008_min",
            forrester_2008(&meta_pt("forrester_2008", 0)),
            None,
        ),
        ("forrester_2008_p1", forrester_2008(&a(&[0.23])), None),
        ("forrester_2008_p2", forrester_2008(&a(&[0.91])), None),
        (
            "freudenstein_roth_min",
            freudenstein_roth(&meta_pt("freudenstein_roth", 0)),
            Some(0.0),
        ),
        (
            "freudenstein_roth_p1",
            freudenstein_roth(&a(&[1.5, -2.3])),
            None,
        ),
        (
            "freudenstein_roth_p2",
            freudenstein_roth(&a(&[11.41, -0.8968])),
            None,
        ),
        (
            "goldstein_price_min",
            goldstein_price(&meta_pt("goldstein_price", 0)),
            Some(3.0),
        ),
        (
            "goldstein_price_p1",
            goldstein_price(&a(&[0.7, -0.4])),
            None,
        ),
        (
            "goldstein_price_p2",
            goldstein_price(&a(&[-1.2, 0.8])),
            None,
        ),
        (
            "gramacy_lee_2012_min",
            gramacy_lee_2012(&meta_pt("gramacy_lee_2012", 0)),
            None,
        ),
        ("gramacy_lee_2012_p1", gramacy_lee_2012(&a(&[1.37])), None),
        ("gramacy_lee_2012_p2", gramacy_lee_2012(&a(&[2.15])), None),
        ("gramacy_lee_2012_zero", gramacy_lee_2012(&a(&[0.0])), None),
        (
            "gramacy_lee_function_p1",
            gramacy_lee_function(&a(&[0.35])),
            None,
        ),
        (
            "gramacy_lee_function_p2",
            gramacy_lee_function(&a(&[2.75])),
            None,
        ),
        ("griewank_min", griewank(&meta_pt("griewank", 0)), Some(0.0)),
        ("griewank_p1", griewank(&a(&[12.3, -45.6])), None),
        ("griewank_p2", griewank(&a(&[-3.1, 7.4, 2.8])), None),
        (
            "griewank2_min",
            griewank2(&meta_pt("griewank2", 0)),
            Some(0.0),
        ),
        ("griewank2_p1", griewank2(&a(&[12.3, -45.6])), None),
        ("griewank2_p2", griewank2(&a(&[-3.1, 7.4, 2.8])), None),
        (
            "happy_cat_min",
            happy_cat_eval(&meta_pt("happy_cat", 0)),
            Some(0.0),
        ),
        ("happy_cat_p1", happy_cat_eval(&a(&[0.7, -1.3])), None),
        ("happy_cat_p2", happy_cat_eval(&a(&[-0.4, 1.6, -0.8])), None),
        ("happycat_min", happycat(&meta_pt("happycat", 0)), Some(0.0)),
        ("happycat_p1", happycat(&a(&[0.7, -1.3])), None),
        ("happycat_p2", happycat(&a(&[-0.4, 1.6, -0.8])), None),
        (
            "hartman_3d_min",
            hartman_3d(&meta_pt("hartman_3d", 0)),
            None,
        ),
        ("hartman_3d_p1", hartman_3d(&a(&[0.25, 0.72, 0.41])), None),
        ("hartman_3d_p2", hartman_3d(&a(&[0.83, 0.14, 0.67])), None),
        (
            "hartman_4d_min",
            hartman_4d(&meta_pt("hartman_4d", 0)),
            None,
        ),
        (
            "hartman_4d_p1",
            hartman_4d(&a(&[0.35, 0.62, 0.18, 0.79])),
            None,
        ),
        (
            "hartman_4d_p2",
            hartman_4d(&a(&[0.71, 0.24, 0.88, 0.43])),
            None,
        ),
        (
            "hartman_6d_min",
            hartman_6d(&meta_pt("hartman_6d", 0)),
            None,
        ),
        (
            "hartman_6d_p1",
            hartman_6d(&a(&[0.12, 0.34, 0.56, 0.78, 0.23, 0.45])),
            None,
        ),
        (
            "hartman_6d_p2",
            hartman_6d(&a(&[0.87, 0.65, 0.43, 0.21, 0.54, 0.32])),
            None,
        ),
        (
            "himmelblau_min1",
            himmelblau(&meta_pt("himmelblau", 0)),
            Some(0.0),
        ),
        ("himmelblau_p1", himmelblau(&a(&[1.2, -2.7])), None),
        ("himmelblau_p2", himmelblau(&a(&[-4.1, 0.9])), None),
        (
            "holder_table_min",
            holder_table(&meta_pt("holder_table", 0)),
            None,
        ),
        ("holder_table_p1", holder_table(&a(&[3.4, -7.2])), None),
        ("holder_table_p2", holder_table(&a(&[-5.1, 2.8])), None),
        (
            "lampinen_simplified_p1",
            lampinen_simplified(&a(&[1.7, 3.4])),
            None,
        ),
        (
            "lampinen_simplified_p2",
            lampinen_simplified(&a(&[2.1, 0.8, 4.3, 1.5, 2.7, 0.6])),
            None,
        ),
        (
            "langermann_min",
            langermann(&meta_pt("langermann", 0)),
            None,
        ),
        ("langermann_p1", langermann(&a(&[3.7, 4.2])), None),
        ("langermann_p2", langermann(&a(&[6.1, 1.8])), None),
        ("levi13_min", levi13(&meta_pt("levi13", 0)), Some(0.0)),
        ("levi13_p1", levi13(&a(&[0.3, -1.7])), None),
        ("levi13_p2", levi13(&a(&[2.4, 3.1])), None),
        ("levy_min", levy(&meta_pt("levy", 0)), Some(0.0)),
        ("levy_p1", levy(&a(&[-2.3, 4.1])), None),
        ("levy_p2", levy(&a(&[3.2, -1.5, 0.6])), None),
        ("matyas_min", matyas(&meta_pt("matyas", 0)), Some(0.0)),
        ("matyas_p1", matyas(&a(&[2.7, -4.3])), None),
        ("matyas_p2", matyas(&a(&[-1.8, 6.4])), None),
        ("mccormick_min", mccormick(&meta_pt("mccormick", 0)), None),
        ("mccormick_p1", mccormick(&a(&[1.2, -0.8])), None),
        ("mccormick_p2", mccormick(&a(&[3.1, 2.4])), None),
        (
            "michalewicz_min",
            michalewicz(&meta_pt("michalewicz", 0)),
            None,
        ),
        ("michalewicz_p1", michalewicz(&a(&[1.3, 2.4])), None),
        ("michalewicz_p2", michalewicz(&a(&[0.7, 1.9, 2.6])), None),
        ("periodic_min", periodic(&meta_pt("periodic", 0)), Some(0.9)),
        ("periodic_p1", periodic(&a(&[1.4, -2.6])), None),
        ("periodic_p2", periodic(&a(&[-0.7, 3.2, 1.1])), None),
        (
            "perm_0_d_beta_min",
            perm_0_d_beta(&meta_pt("perm_0_d_beta", 0)),
            Some(0.0),
        ),
        ("perm_0_d_beta_p1", perm_0_d_beta(&a(&[-0.7, 1.3])), None),
        (
            "perm_0_d_beta_p2",
            perm_0_d_beta(&a(&[0.6, -1.1, 0.4])),
            None,
        ),
        ("powell_min", powell(&meta_pt("powell", 0)), Some(0.0)),
        ("powell_p1", powell(&a(&[1.2, -0.7, 2.5, -1.8])), None),
        ("powell_p2", powell(&a(&[-2.1, 3.4, -0.5, 4.2])), None),
        (
            "power_sum_min",
            power_sum(&meta_pt("power_sum", 0)),
            Some(0.0),
        ),
        ("power_sum_p1", power_sum(&a(&[0.5, 1.5, 2.5, 3.5])), None),
        ("power_sum_p2", power_sum(&a(&[1.2, 2.7, 0.8, 3.1])), None),
        ("qing_min", qing(&meta_pt("qing", 0)), Some(0.0)),
        ("qing_p1", qing(&a(&[2.3, -1.7])), None),
        ("qing_p2", qing(&a(&[-3.1, 2.4, -0.9])), None),
        (
            "quadratic_min",
            quadratic(&meta_pt("quadratic", 0)),
            Some(0.0),
        ),
        ("quadratic_p1", quadratic(&a(&[2.5, -3.7])), None),
        ("quadratic_p2", quadratic(&a(&[-1.2, 4.3, 0.8])), None),
        ("quartic_min", quartic(&meta_pt("quartic", 0)), Some(0.0)),
        ("quartic_p1", quartic(&a(&[0.6, -0.9])), None),
        ("quartic_p2", quartic(&a(&[-1.1, 0.4, 0.75])), None),
        (
            "rosenbrock_objective_min",
            rosenbrock_objective(&meta_pt("rosenbrock_objective", 0)),
            Some(0.0),
        ),
        (
            "rosenbrock_objective_p1",
            rosenbrock_objective(&a(&[-1.2, 0.7])),
            None,
        ),
        (
            "rosenbrock_objective_p2",
            rosenbrock_objective(&a(&[1.8, -0.9])),
            None,
        ),
        (
            "rotated_hyper_ellipsoid_min",
            rotated_hyper_ellipsoid(&meta_pt("rotated_hyper_ellipsoid", 0)),
            Some(0.0),
        ),
        (
            "rotated_hyper_ellipsoid_p1",
            rotated_hyper_ellipsoid(&a(&[12.5, -24.3])),
            None,
        ),
        (
            "rotated_hyper_ellipsoid_p2",
            rotated_hyper_ellipsoid(&a(&[-5.1, 8.7, -3.2])),
            None,
        ),
        ("salomon_min", salomon(&meta_pt("salomon", 0)), Some(0.0)),
        ("salomon_p1", salomon(&a(&[1.3, -2.7])), None),
        ("salomon_p2", salomon(&a(&[-4.2, 0.8, 3.1])), None),
        (
            "salomon_corrected_min",
            salomon_corrected(&meta_pt("salomon_corrected", 0)),
            Some(0.0),
        ),
        (
            "salomon_corrected_p1",
            salomon_corrected(&a(&[1.3, -2.7])),
            None,
        ),
        (
            "salomon_corrected_p2",
            salomon_corrected(&a(&[-4.2, 0.8, 3.1])),
            None,
        ),
        (
            "schaffer_n4_min",
            schaffer_n4(&meta_pt("schaffer_n4", 0)),
            None,
        ),
        ("schaffer_n4_p1", schaffer_n4(&a(&[1.7, -2.3])), None),
        ("schaffer_n4_p2", schaffer_n4(&a(&[-3.5, 0.8])), None),
        ("schwefel_min", schwefel(&meta_pt("schwefel", 0)), None),
        ("schwefel_p1", schwefel(&a(&[123.4, -234.5])), None),
        ("schwefel_p2", schwefel(&a(&[-312.0, 45.6, 178.9])), None),
        (
            "schwefel2_min",
            schwefel2(&meta_pt("schwefel2", 0)),
            Some(0.0),
        ),
        ("schwefel2_p1", schwefel2(&a(&[1.7, -2.9])), None),
        ("schwefel2_p2", schwefel2(&a(&[-3.4, 5.1, -0.8])), None),
        (
            "sharp_ridge_min",
            sharp_ridge(&meta_pt("sharp_ridge", 0)),
            Some(0.0),
        ),
        ("sharp_ridge_p1", sharp_ridge(&a(&[1.5, -2.3])), None),
        ("sharp_ridge_p2", sharp_ridge(&a(&[-2.7, 0.8, -1.4])), None),
        ("shekel_min", shekel(&meta_pt("shekel", 0)), None),
        ("shekel_p1", shekel(&a(&[1.5, 2.7, 3.4, 4.8])), None),
        ("shekel_p2", shekel(&a(&[7.2, 3.1, 6.4, 2.9])), None),
        ("shubert_min", shubert(&meta_pt("shubert", 0)), None),
        ("shubert_p1", shubert(&a(&[1.3, -2.7])), None),
        ("shubert_p2", shubert(&a(&[-4.5, 3.2])), None),
        (
            "six_hump_camel_min",
            six_hump_camel(&meta_pt("six_hump_camel", 0)),
            None,
        ),
        ("six_hump_camel_p1", six_hump_camel(&a(&[1.4, -0.9])), None),
        ("six_hump_camel_p2", six_hump_camel(&a(&[-2.1, 1.3])), None),
        ("step_min", step(&meta_pt("step", 0)), Some(0.0)),
        ("step_p1", step(&a(&[1.25, -2.75])), None),
        ("step_p2", step(&a(&[-4.1, 0.3, 3.8])), None),
        (
            "styblinski_tang2_min",
            styblinski_tang2(&meta_pt("styblinski_tang2", 0)),
            None,
        ),
        (
            "styblinski_tang2_p1",
            styblinski_tang2(&a(&[1.3, -2.4])),
            None,
        ),
        (
            "styblinski_tang2_p2",
            styblinski_tang2(&a(&[-3.1, 0.7, 2.2])),
            None,
        ),
        (
            "sum_of_different_powers_min",
            sum_of_different_powers(&meta_pt("sum_of_different_powers", 0)),
            Some(0.0),
        ),
        (
            "sum_of_different_powers_p1",
            sum_of_different_powers(&a(&[0.4, -0.7])),
            None,
        ),
        (
            "sum_of_different_powers_p2",
            sum_of_different_powers(&a(&[-0.25, 0.85, -0.5])),
            None,
        ),
        (
            "sum_squares_min",
            sum_squares(&meta_pt("sum_squares", 0)),
            Some(0.0),
        ),
        ("sum_squares_p1", sum_squares(&a(&[2.3, -4.1])), None),
        ("sum_squares_p2", sum_squares(&a(&[-1.7, 3.2, -0.9])), None),
        ("tablet_min", tablet(&meta_pt("tablet", 0)), Some(0.0)),
        ("tablet_p1", tablet(&a(&[0.25, -1.5])), None),
        ("tablet_p2", tablet(&a(&[-0.15, 3.2, -2.4])), None),
        (
            "three_hump_camel_min",
            three_hump_camel(&meta_pt("three_hump_camel", 0)),
            Some(0.0),
        ),
        (
            "three_hump_camel_p1",
            three_hump_camel(&a(&[1.4, -2.3])),
            None,
        ),
        (
            "three_hump_camel_p2",
            three_hump_camel(&a(&[-3.1, 0.8])),
            None,
        ),
        ("trid_min", trid(&meta_pt("trid", 0)), Some(-2.0)),
        ("trid_p1", trid(&a(&[1.3, -2.7])), None),
        ("trid_p2", trid(&a(&[-1.5, 3.2, 2.4])), None),
        ("vincent_min", vincent(&meta_pt("vincent", 0)), Some(-2.0)),
        ("vincent_p1", vincent(&a(&[1.3, 4.7])), None),
        ("vincent_p2", vincent(&a(&[0.6, 8.2, 3.4])), None),
        ("whitley_min", whitley(&meta_pt("whitley", 0)), Some(0.0)),
        ("whitley_p1", whitley(&a(&[0.4, -0.7])), None),
        ("whitley_p2", whitley(&a(&[-1.2, 1.8])), None),
        (
            "xin_she_yang_n2_min",
            xin_she_yang_n2(&meta_pt("xin_she_yang_n2", 0)),
            Some(0.0),
        ),
        (
            "xin_she_yang_n2_p1",
            xin_she_yang_n2(&a(&[1.3, -2.7])),
            None,
        ),
        (
            "xin_she_yang_n2_p2",
            xin_she_yang_n2(&a(&[-0.8, 3.4, -1.5])),
            None,
        ),
        ("zakharov_min", zakharov(&meta_pt("zakharov", 0)), Some(0.0)),
        ("zakharov_p1", zakharov(&a(&[1.4, -2.3])), None),
        ("zakharov_p2", zakharov(&a(&[-0.7, 3.1, 1.8])), None),
        (
            "zakharov2_min",
            zakharov2(&meta_pt("zakharov2", 0)),
            Some(0.0),
        ),
        ("zakharov2_p1", zakharov2(&a(&[1.4, -2.3])), None),
        ("zakharov2_p2", zakharov2(&a(&[-0.7, 3.1, 1.8])), None),
        // --- Constrained objectives & constraints (28 functions + g09_optimum) ---
        (
            "binh_korn_weighted_p1",
            binh_korn_weighted(&a(&[1.5, 2.0])),
            Some(25.0),
        ),
        (
            "binh_korn_weighted_p2",
            binh_korn_weighted(&a(&[4.2, 0.8])),
            None,
        ),
        (
            "binh_korn_c2_feas",
            binh_korn_constraint2(&a(&[1.5, 2.0])),
            None,
        ),
        (
            "binh_korn_c2_box",
            binh_korn_constraint2(&a(&[4.5, 0.5])),
            None,
        ),
        (
            "binh_korn_c2_infeas",
            binh_korn_constraint2(&a(&[7.5, -2.5])),
            None,
        ),
        (
            "g04_obj_min",
            g04_objective(&meta_pt("g04_objective", 0)),
            None,
        ),
        (
            "g04_obj_p1",
            g04_objective(&a(&[85.0, 36.0, 32.0, 38.0, 31.0])),
            None,
        ),
        (
            "g04_obj_p2",
            g04_objective(&a(&[98.0, 42.0, 41.0, 29.0, 43.0])),
            None,
        ),
        (
            "g04_c1_feas",
            g04_constraint1(&a(&[85.0, 37.0, 34.0, 36.0, 33.0])),
            None,
        ),
        (
            "g04_c1_infeas",
            g04_constraint1(&a(&[102.0, 45.0, 27.0, 45.0, 45.0])),
            None,
        ),
        (
            "g04_c2_feas",
            g04_constraint2(&a(&[85.0, 37.0, 34.0, 36.0, 33.0])),
            None,
        ),
        (
            "g04_c2_box",
            g04_constraint2(&a(&[78.0, 33.0, 45.0, 27.0, 27.0])),
            None,
        ),
        (
            "g04_c2_infeas",
            g04_constraint2(&a(&[0.0, 0.0, 1000.0, 0.0, 100.0])),
            None,
        ),
        (
            "g04_c3_feas",
            g04_constraint3(&a(&[85.0, 37.0, 34.0, 36.0, 33.0])),
            None,
        ),
        (
            "g04_c3_infeas",
            g04_constraint3(&a(&[102.0, 45.0, 45.0, 45.0, 45.0])),
            None,
        ),
        (
            "g04_c4_feas",
            g04_constraint4(&a(&[85.0, 37.0, 34.0, 36.0, 33.0])),
            None,
        ),
        (
            "g04_c4_box",
            g04_constraint4(&a(&[78.0, 33.0, 27.0, 27.0, 27.0])),
            None,
        ),
        (
            "g04_c4_infeas",
            g04_constraint4(&a(&[0.0, 0.0, 0.0, 0.0, 0.0])),
            None,
        ),
        (
            "g04_c5_feas",
            g04_constraint5(&a(&[85.0, 37.0, 34.0, 36.0, 33.0])),
            None,
        ),
        (
            "g04_c5_infeas",
            g04_constraint5(&a(&[102.0, 45.0, 45.0, 45.0, 45.0])),
            None,
        ),
        (
            "g04_c6_feas",
            g04_constraint6(&a(&[85.0, 37.0, 34.0, 36.0, 33.0])),
            None,
        ),
        (
            "g04_c6_infeas",
            g04_constraint6(&a(&[78.0, 33.0, 27.0, 27.0, 27.0])),
            None,
        ),
        (
            "g06_obj_min",
            g06_objective(&meta_pt("g06_objective", 0)),
            None,
        ),
        ("g06_obj_p1", g06_objective(&a(&[25.0, 10.0])), None),
        ("g06_obj_p2", g06_objective(&a(&[60.0, 45.0])), None),
        ("g06_c1_feas", g06_constraint1(&a(&[15.0, 4.0])), Some(-1.0)),
        ("g06_c1_infeas", g06_constraint1(&a(&[13.0, 5.0])), None),
        (
            "g06_c2_feas",
            g06_constraint2(&a(&[15.0, 4.0])),
            Some(-0.81),
        ),
        ("g06_c2_infeas", g06_constraint2(&a(&[50.0, 50.0])), None),
        (
            "g08_obj_min",
            g08_objective(&meta_pt("g08_objective", 0)),
            None,
        ),
        ("g08_obj_p1", g08_objective(&a(&[1.35, 4.15])), None),
        ("g08_obj_p2", g08_objective(&a(&[2.4, 3.7])), None),
        (
            "g08_c1_feas",
            g08_constraint1(&meta_pt("g08_objective", 0)),
            None,
        ),
        ("g08_c1_infeas", g08_constraint1(&a(&[5.0, 1.0])), None),
        (
            "g08_c2_feas",
            g08_constraint2(&meta_pt("g08_objective", 0)),
            None,
        ),
        ("g08_c2_infeas", g08_constraint2(&a(&[1.0, 9.0])), None),
        ("g09_obj_min", g09_objective(&g09_opt), None),
        (
            "g09_obj_p1",
            g09_objective(&a(&[1.5, 2.5, -0.5, 3.5, 0.2, 1.2, 1.8])),
            None,
        ),
        (
            "g09_obj_p2",
            g09_objective(&a(&[-2.0, 4.0, 1.5, -3.0, 1.0, 2.5, -1.5])),
            None,
        ),
        (
            "g09_c1_feas",
            g09_constraint1(&a(&[1.5, 1.5, 0.0, 3.0, -1.0, 0.5, 2.5])),
            None,
        ),
        (
            "g09_c1_infeas",
            g09_constraint1(&a(&[5.0, 5.0, 5.0, 5.0, 5.0, 0.0, 0.0])),
            None,
        ),
        (
            "g09_c2_feas",
            g09_constraint2(&a(&[1.5, 1.5, 0.0, 3.0, -1.0, 0.5, 2.5])),
            None,
        ),
        (
            "g09_c2_infeas",
            g09_constraint2(&a(&[8.0, 8.0, 8.0, 8.0, -8.0, 0.0, 0.0])),
            None,
        ),
        (
            "g09_c3_feas",
            g09_constraint3(&a(&[1.5, 1.5, 0.0, 3.0, -1.0, 0.5, 2.5])),
            None,
        ),
        (
            "g09_c3_infeas",
            g09_constraint3(&a(&[9.0, 5.0, 0.0, 0.0, 0.0, 5.0, -5.0])),
            None,
        ),
        (
            "g09_c4_feas",
            g09_constraint4(&a(&[1.5, 1.5, 0.0, 3.0, -1.0, 0.5, 2.5])),
            None,
        ),
        (
            "g09_c4_infeas",
            g09_constraint4(&a(&[8.0, -8.0, 3.0, 0.0, 0.0, 5.0, -5.0])),
            None,
        ),
        (
            "g24_obj_min",
            g24_objective(&meta_pt("g24_objective", 0)),
            None,
        ),
        ("g24_obj_p1", g24_objective(&a(&[1.5, 2.5])), Some(-4.0)),
        ("g24_obj_p2", g24_objective(&a(&[2.8, 3.6])), Some(-6.4)),
        ("g24_c1_feas", g24_constraint1(&a(&[2.0, 1.0])), Some(-1.0)),
        ("g24_c1_infeas", g24_constraint1(&a(&[0.5, 3.8])), None),
        ("g24_c2_feas", g24_constraint2(&a(&[2.0, 1.0])), Some(-3.0)),
        ("g24_c2_infeas", g24_constraint2(&a(&[2.9, 3.9])), None),
        (
            "keanes_bump_obj_p1",
            keanes_bump_objective(&a(&[1.2, 0.8])),
            None,
        ),
        (
            "keanes_bump_obj_p2",
            keanes_bump_objective(&a(&[3.1, 2.4, 1.5, 0.9])),
            None,
        ),
        (
            "keanes_bump_obj_origin",
            keanes_bump_objective(&a(&[0.0, 0.0])),
            None,
        ),
        (
            "keanes_bump_c1_feas",
            keanes_bump_constraint1(&a(&[1.2, 0.8])),
            None,
        ),
        (
            "keanes_bump_c1_infeas",
            keanes_bump_constraint1(&a(&[0.5, 0.8])),
            None,
        ),
        (
            "keanes_bump_c2_feas",
            keanes_bump_constraint2(&a(&[1.2, 0.8])),
            None,
        ),
        (
            "keanes_bump_c2_infeas",
            keanes_bump_constraint2(&a(&[9.0, 8.5])),
            None,
        ),
        (
            "mishras_bird_obj_min",
            mishras_bird_objective(&meta_pt("mishras_bird_objective", 0)),
            None,
        ),
        (
            "mishras_bird_obj_p1",
            mishras_bird_objective(&a(&[-4.2, -2.7])),
            None,
        ),
        (
            "mishras_bird_obj_p2",
            mishras_bird_objective(&a(&[-1.5, -5.2])),
            None,
        ),
        (
            "mishras_bird_c_feas",
            mishras_bird_constraint(&meta_pt("mishras_bird_objective", 0)),
            None,
        ),
        (
            "mishras_bird_c_infeas",
            mishras_bird_constraint(&a(&[-0.5, -0.5])),
            None,
        ),
    ];

    // Verify all *_feas / *_infeas constraint signs
    for &(key, val, _) in &cases {
        if key.ends_with("_feas") {
            assert!(
                val <= 1e-6,
                "constraint {key} should be feasible (<= 1e-6), got {val}"
            );
        } else if key.ends_with("_infeas") {
            assert!(
                val > 0.0,
                "constraint {key} should be infeasible (> 0), got {val}"
            );
        }
    }

    // Ensure 1-to-1 coverage of every key in test_functions.json
    let mut seen = HashSet::new();
    let mut max_err: f64 = 0.0;
    for (key, rust, hand_opt) in cases.drain(..) {
        assert!(seen.insert(key), "duplicate test key {key}");
        let expected: f64 = serde_json::from_value(
            values_map
                .get(key)
                .unwrap_or_else(|| panic!("missing oracle key {key}"))
                .clone(),
        )
        .unwrap();
        if let Some(hand) = hand_opt {
            assert_close_abs(expected, hand, TOL_ZERO_ABS, &format!("oracle {key}"));
        }
        if expected.abs() < 1e-12 {
            assert_close_abs(rust, expected, TOL_ZERO_ABS, key);
        } else {
            assert_finite_close(rust, expected, TOL_REL, key);
            max_err = max_err.max(math_qa::rel_error(rust, expected));
        }
    }
    let missing_in_rust: Vec<_> = values_map
        .keys()
        .filter(|k| !seen.contains(k.as_str()))
        .collect();
    assert!(
        missing_in_rust.is_empty(),
        "oracle keys not checked in Rust: {missing_in_rust:?}"
    );

    let digest = math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances");
    assert_eq!(
        digest,
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "nonzero_relative_error".to_string(),
        unit: "ratio".to_string(),
        error: max_err,
        tolerance: TOL_REL,
        allowance_sha256: digest,
        provenance: provenance(),
    });
}
