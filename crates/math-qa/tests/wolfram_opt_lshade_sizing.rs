//! Wolfram cross-check: L-SHADE linear population size reduction (LPSR)
//! and external archive sizing boundary regimes.
//!
//! Oracle: `wolfram/opt_lshade_sizing.wls`.

use math_audio_optimisation::{ExternalArchive, LShadeConfig};
use math_qa::{QaResult, emit_result, provenance, reference};
use ndarray::array;

const CASE: &str = "opt_lshade_sizing";
const CASE_ID: &str = "math-qa.opt-lshade-sizing.v1";

#[test]
fn wolfram_opt_lshade_sizing() {
    let Some(ref_json) = reference(CASE, "opt_lshade_sizing.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let std_cfg = LShadeConfig::default();
    let std_ref = &ref_json["standard_trajectory"];
    assert_eq!(
        std_cfg.initial_population_size(10),
        std_ref["np_init"].as_u64().unwrap() as usize
    );
    for (key, nfev) in [
        ("np_0", 0usize),
        ("np_quarter", 2500),
        ("np_half", 5000),
        ("np_end", 10000),
        ("np_over", 15000),
    ] {
        let actual = std_cfg.current_population_size(10, nfev, 10000);
        let expected = std_ref[key].as_u64().unwrap() as usize;
        assert_eq!(actual, expected, "standard_trajectory.{key}");
    }

    // Boundary: np_final > initial_population_size(n_dim) must not grow population above np_init
    let small_init_cfg = LShadeConfig {
        np_init: 1,
        np_final: 20,
        p: 0.11,
        arc_rate: 2.1,
        memory_size: 6,
    };
    let gt_ref = &ref_json["boundary_np_final_gt_init"];
    assert_eq!(
        small_init_cfg.initial_population_size(1),
        gt_ref["np_init"].as_u64().unwrap() as usize
    );
    for (key, nfev) in [("np_0", 0usize), ("np_half", 500), ("np_end", 1000)] {
        let actual = small_init_cfg.current_population_size(1, nfev, 1000);
        let expected = gt_ref[key].as_u64().unwrap() as usize;
        assert_eq!(actual, expected, "boundary_np_final_gt_init.{key}");
    }

    // Boundary: max_nfev == 0 (avoid 0/0 = NaN collapsing to np_final at nfev=0)
    let zb_ref = &ref_json["boundary_zero_budget"];
    assert_eq!(
        std_cfg.current_population_size(10, 0, 0),
        zb_ref["np_0_0"].as_u64().unwrap() as usize,
        "boundary_zero_budget.np_0_0"
    );
    assert_eq!(
        std_cfg.current_population_size(10, 5, 0),
        zb_ref["np_nonzero_0"].as_u64().unwrap() as usize,
        "boundary_zero_budget.np_nonzero_0"
    );

    // Archive sizes: LShadeConfig::current_archive_size and ExternalArchive::with_population_size
    let arc_ref = &ref_json["archive_sizes"];
    assert_eq!(
        std_cfg.current_archive_size(100),
        arc_ref["standard_100"].as_u64().unwrap() as usize
    );
    let zero_rate_cfg = LShadeConfig {
        arc_rate: 0.0,
        ..Default::default()
    };
    assert_eq!(
        zero_rate_cfg.current_archive_size(100),
        arc_ref["zero_rate"].as_u64().unwrap() as usize
    );
    let mut arch_zero_rate = ExternalArchive::with_population_size(100, 0.0);
    arch_zero_rate.add(array![1.0]);
    assert_eq!(
        arch_zero_rate.len(),
        arc_ref["zero_rate"].as_u64().unwrap() as usize,
        "ExternalArchive::with_population_size(100, 0.0) must have capacity 0"
    );
    let mut arch_zero_np = ExternalArchive::with_population_size(0, 2.1);
    arch_zero_np.add(array![1.0]);
    assert_eq!(
        arch_zero_np.len(),
        arc_ref["zero_np"].as_u64().unwrap() as usize,
        "ExternalArchive::with_population_size(0, 2.1) must have capacity 0"
    );

    // pbest_size checks
    let pb_ref = &ref_json["pbest_sizes"];
    let p0_cfg = LShadeConfig {
        p: 0.0,
        ..Default::default()
    };
    let p1_cfg = LShadeConfig {
        p: 1.0,
        ..Default::default()
    };
    assert_eq!(
        p0_cfg.pbest_size(10),
        pb_ref["p0_np10"].as_u64().unwrap() as usize
    );
    assert_eq!(
        p1_cfg.pbest_size(10),
        pb_ref["p1_np10"].as_u64().unwrap() as usize
    );
    assert_eq!(
        std_cfg.pbest_size(100),
        pb_ref["p_std_np100"].as_u64().unwrap() as usize
    );
    assert_eq!(
        std_cfg.pbest_size(0),
        pb_ref["np0"].as_u64().unwrap() as usize
    );

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "individuals".to_string(),
        error: 0.0,
        tolerance: 0.0,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
