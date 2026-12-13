//! Wolfram cross-check: Parallel Hammerstein least-squares fit, constant
//! capture centered-RMS rejection, and held-out power-5 overflow classification.
//!
//! Oracle: `wolfram/dsp_hammerstein_fit.wls`.

use math_audio_dsp::analysis::{
    CapturedTrainingOutput, HeldOutRecord, ParallelHammersteinFitOptions,
    ParallelHammersteinOutcome, TrainingInputReference, fit_parallel_hammerstein,
    fit_parallel_hammerstein_reusing_design, prepare_parallel_hammerstein_design,
};
use math_qa::{QaResult, emit_result, provenance, reference};

const CASE: &str = "dsp_hammerstein_fit";
const CASE_ID: &str = "math-qa.dsp-hammerstein-fit.v1";
const TOL: f64 = 1e-8;

#[test]
fn wolfram_dsp_hammerstein_fit() {
    let Some(ref_json) = reference(CASE, "dsp_hammerstein_fit.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let support = ref_json["support"].as_u64().unwrap() as usize;
    let guard = ref_json["guard"].as_u64().unwrap() as usize;
    let n_out = ref_json["n_out"].as_u64().unwrap() as usize;
    let refs: Vec<Vec<f64>> = serde_json::from_value(ref_json["refs"].clone()).unwrap();
    let train_targets: Vec<Vec<f64>> =
        serde_json::from_value(ref_json["train_targets"].clone()).unwrap();
    let held_ref: Vec<f64> = serde_json::from_value(ref_json["held_ref"].clone()).unwrap();
    let held_target: Vec<f64> = serde_json::from_value(ref_json["held_target"].clone()).unwrap();
    let taps_expected: Vec<f64> =
        serde_json::from_value(ref_json["taps_expected"].clone()).unwrap();
    let const_centered_rms = ref_json["constant_centered_rms"].as_f64().unwrap();
    let max_p5_safe = ref_json["max_power5_safe_amplitude"].as_f64().unwrap();

    assert_eq!(const_centered_rms, 0.0);

    let options = ParallelHammersteinFitOptions {
        sample_rate_hz: 48_000,
        support_samples: support,
        guard_samples: guard,
    };
    let training_refs: Vec<_> = refs
        .iter()
        .map(|samples| TrainingInputReference {
            samples,
            sample_rate_hz: 48_000,
        })
        .collect();
    let prepared = prepare_parallel_hammerstein_design(&training_refs, options, || false).unwrap();

    let training_captures: Vec<_> = train_targets
        .iter()
        .map(|samples| CapturedTrainingOutput {
            samples,
            sample_rate_hz: 48_000,
        })
        .collect();
    let held_out = [HeldOutRecord {
        reference: &held_ref,
        reference_sample_rate_hz: 48_000,
        capture: &held_target,
        capture_sample_rate_hz: 48_000,
    }];

    // 1. Tap recovery matches Wolfram LeastSquares.
    let outcome =
        fit_parallel_hammerstein_reusing_design(&prepared, &training_captures, &held_out, || false)
            .unwrap();
    let ParallelHammersteinOutcome::NumericalOnly(candidate) = outcome else {
        panic!("expected NumericalOnly candidate, got {outcome:#?}");
    };
    let mut max_err = 0.0_f64;
    for (&got, &want) in candidate.taps_order_major.iter().zip(taps_expected.iter()) {
        let err = (got - want).abs();
        assert!(
            err <= TOL,
            "tap mismatch: got {got}, expected {want}, err {err} > {TOL}"
        );
        max_err = max_err.max(err);
    }

    // 2. Constant non-zero capture (0.3 repeated) has centered RMS == 0 per Wolfram,
    //    so it must be rejected with InvalidRequest rather than dividing by ~1e-16 drift.
    let const_capture = vec![0.3_f64; n_out];
    let const_training: Vec<_> = (0..refs.len())
        .map(|_| CapturedTrainingOutput {
            samples: &const_capture,
            sample_rate_hz: 48_000,
        })
        .collect();
    let const_res =
        fit_parallel_hammerstein_reusing_design(&prepared, &const_training, &held_out, || false);
    match const_res {
        Err(err) => {
            assert!(
                err.to_string().contains("nonzero centered RMS"),
                "unexpected error for constant 0.3 capture: {err}"
            );
        }
        Ok(other) => {
            panic!("constant 0.3 capture must fail with InvalidRequest, got Ok({other:#?})");
        }
    }

    // 3. Held-out reference amplitude > MaxDouble^(1/5) overflows power-5 in f64
    //    (NonFiniteInput), NOT ResourceLimit.
    let mut overflow_ref = held_ref.clone();
    overflow_ref[0] = max_p5_safe * 100.0;
    let overflow_held = [HeldOutRecord {
        reference: &overflow_ref,
        reference_sample_rate_hz: 48_000,
        capture: &held_target,
        capture_sample_rate_hz: 48_000,
    }];
    let overflow_err =
        fit_parallel_hammerstein(prepared, &training_captures, &overflow_held, || false)
            .expect_err("held-out power-5 overflow must return Err");
    assert!(
        !overflow_err.is_resource_limit(),
        "held-out power-5 overflow misclassified as ResourceLimit: {overflow_err}"
    );

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "tap".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
