//! Wolfram cross-check: DE rejects populations too small for /2 mutation.
//!
//! Oracle: `wolfram/de_min_population.wls` (distinct-index counting:
//! rand/2 needs NP >= 6, best/2 NP >= 5). With a 1-D problem the
//! builder multiplier equals NP, so popsize 4/5/6 hit the boundary.

use math_audio_optimisation::{DEConfigBuilder, DEError, Strategy, differential_evolution};
use math_qa::{QaResult, emit_result, provenance, reference};
use ndarray::Array1;

const CASE: &str = "de_min_population";
const CASE_ID: &str = "math-qa.de-min-population.v1";

fn run_1d(strategy: Strategy, popsize: usize) -> Result<(), DEError> {
    let sphere = |x: &Array1<f64>| x.iter().map(|&xi| xi * xi).sum::<f64>();
    let config = DEConfigBuilder::new()
        .seed(7)
        .maxiter(2)
        .popsize(popsize)
        .strategy(strategy)
        .build()?;
    differential_evolution(&sphere, &[(-5.0, 5.0)], config).map(|_| ())
}

#[test]
fn wolfram_de_min_population() {
    let Some(ref_json) = reference(CASE, "de_min_population.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let min_rand2: usize =
        serde_json::from_value(ref_json["min_population"]["rand2"].clone()).unwrap();
    let min_best2: usize =
        serde_json::from_value(ref_json["min_population"]["best2"].clone()).unwrap();
    assert_eq!((min_rand2, min_best2), (6, 5));

    for (strategy, min_np) in [
        (Strategy::Rand2Bin, min_rand2),
        (Strategy::Rand2Exp, min_rand2),
        (Strategy::Best2Bin, min_best2),
        (Strategy::Best2Exp, min_best2),
    ] {
        let too_small = run_1d(strategy, min_np - 1);
        assert!(
            matches!(too_small, Err(DEError::PopulationTooSmall { .. })),
            "{strategy:?} at NP={} must be rejected, got {too_small:?}",
            min_np - 1
        );
        let just_enough = run_1d(strategy, min_np);
        assert!(
            just_enough.is_ok(),
            "{strategy:?} at NP={min_np} must run, got {just_enough:?}"
        );
    }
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
