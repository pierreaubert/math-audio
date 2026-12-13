//! Phase 4 Gates 2 & 3 tests for `math_audio_dsp::analysis::parallel_hammerstein`.
//!
//! Covers every public entry point in Shard 6 (`dsp_hammerstein_fit`):
//! - `fit_parallel_hammerstein`
//! - `fit_parallel_hammerstein_reusing_design`
//! - `PolynomialFitError::is_resource_limit`, `PolynomialFitError::is_cancelled`
//! - `ParallelHammersteinFitOptions`, `CapturedTrainingOutput`, `TrainingInputReference`,
//!   `HeldOutRecord`, `ParallelHammersteinOutcome`

use math_audio_dsp::analysis::{
    CapturedTrainingOutput, DesignNumericalStatus, FitSolverStop, FitUnavailableReason,
    HeldOutRecord, ParallelHammersteinFitOptions, ParallelHammersteinOutcome, QualificationStatus,
    TrainingInputReference, fit_parallel_hammerstein, fit_parallel_hammerstein_reusing_design,
    parallel_hammerstein::PARALLEL_HAMMERSTEIN_MAX_WORKING_BYTES,
    prepare_parallel_hammerstein_design,
};
use proptest::prelude::*;

const ORDER_COUNT: usize = 5;

fn make_multitone(len: usize, amplitude: f64, phase: f64) -> Vec<f64> {
    (0..len)
        .map(|index| {
            let t = index as f64;
            amplitude
                * (0.53 * (0.17 * t + phase).sin()
                    + 0.31 * (0.43 * t - 0.7 * phase).cos()
                    + 0.16 * (0.071 * t + 1.3 * phase).sin())
        })
        .collect()
}

fn direct_hammerstein(input: &[f64], taps: &[f64], support: usize, guard: usize) -> Vec<f64> {
    let output_len = input.len() + support - 1 + guard;
    let mut output = vec![0.0; output_len];
    for order in 0..ORDER_COUNT {
        for (i, &x) in input.iter().enumerate() {
            let mut power = x;
            for _ in 0..order {
                power *= x;
            }
            for tap in 0..support {
                output[i + tap] += taps[order * support + tap] * power;
            }
        }
    }
    output
}

fn independent_centered_rms(values: &[f64]) -> f64 {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n;
    var.sqrt()
}

fn default_inputs(len: usize, count: usize, scale: f64) -> Vec<Vec<f64>> {
    (0..count)
        .map(|idx| make_multitone(len, scale * (0.24 + 0.045 * idx as f64), 0.37 * idx as f64))
        .collect()
}

fn make_taps(support: usize, active_orders: &[usize]) -> Vec<f64> {
    let mut taps = vec![0.0; ORDER_COUNT * support];
    for &order_1based in active_orders {
        let order = order_1based - 1;
        for tap in 0..support {
            let sign = if (order + tap) % 2 == 0 { 1.0 } else { -1.0 };
            taps[order * support + tap] = sign * (0.15 / order_1based as f64) / (tap + 1) as f64;
        }
    }
    taps
}

// ---------------------------------------------------------------------------
// Gate 2: Boundary regimes
// ---------------------------------------------------------------------------

#[test]
fn boundary_n0_empty_and_invalid_options_rejected() {
    let valid_input = make_multitone(48, 0.3, 0.2);
    let empty_refs: [TrainingInputReference<'_>; 0] = [];
    let err = prepare_parallel_hammerstein_design(
        &empty_refs,
        ParallelHammersteinFitOptions {
            sample_rate_hz: 48_000,
            support_samples: 3,
            guard_samples: 4,
        },
        || false,
    )
    .unwrap_err();
    assert!(!err.is_resource_limit());
    assert!(!err.is_cancelled());

    let zero_len_ref = [TrainingInputReference {
        samples: &[],
        sample_rate_hz: 48_000,
    }];
    assert!(
        prepare_parallel_hammerstein_design(
            &zero_len_ref,
            ParallelHammersteinFitOptions {
                sample_rate_hz: 48_000,
                support_samples: 1,
                guard_samples: 1,
            },
            || false,
        )
        .is_err()
    );

    // Guard = 0, support = 0, support = MAX_SUPPORT_SAMPLES + 1, sample_rate = 0
    for opts in [
        ParallelHammersteinFitOptions {
            sample_rate_hz: 0,
            support_samples: 3,
            guard_samples: 4,
        },
        ParallelHammersteinFitOptions {
            sample_rate_hz: 48_000,
            support_samples: 0,
            guard_samples: 4,
        },
        ParallelHammersteinFitOptions {
            sample_rate_hz: 48_000,
            support_samples: 4_097,
            guard_samples: 4,
        },
        ParallelHammersteinFitOptions {
            sample_rate_hz: 48_000,
            support_samples: 3,
            guard_samples: 0,
        },
    ] {
        let refs = [TrainingInputReference {
            samples: &valid_input,
            sample_rate_hz: 48_000,
        }];
        assert!(prepare_parallel_hammerstein_design(&refs, opts, || false).is_err());
    }

    // Empty training / empty held-out / mismatched capture count / > MAX_RECORDS (16)
    let inputs = default_inputs(48, 5, 1.0);
    let refs: Vec<_> = inputs
        .iter()
        .map(|s| TrainingInputReference {
            samples: s,
            sample_rate_hz: 48_000,
        })
        .collect();
    let prepared = prepare_parallel_hammerstein_design(
        &refs,
        ParallelHammersteinFitOptions {
            sample_rate_hz: 48_000,
            support_samples: 3,
            guard_samples: 4,
        },
        || false,
    )
    .unwrap();
    let taps = make_taps(3, &[1, 2, 3, 4, 5]);
    let train_y: Vec<_> = inputs
        .iter()
        .map(|s| direct_hammerstein(s, &taps, 3, 4))
        .collect();
    let captures: Vec<_> = train_y
        .iter()
        .map(|s| CapturedTrainingOutput {
            samples: s,
            sample_rate_hz: 48_000,
        })
        .collect();
    let held_x = make_multitone(48, 0.33, 0.9);
    let held_y = direct_hammerstein(&held_x, &taps, 3, 4);
    let held = HeldOutRecord {
        reference: &held_x,
        reference_sample_rate_hz: 48_000,
        capture: &held_y,
        capture_sample_rate_hz: 48_000,
    };

    // Empty held_out
    assert!(fit_parallel_hammerstein_reusing_design(&prepared, &captures, &[], || false).is_err());
    // Wrong training capture count
    assert!(
        fit_parallel_hammerstein_reusing_design(&prepared, &captures[..4], &[held], || false)
            .is_err()
    );
    // Exceeding MAX_RECORDS (5 + 12 = 17 > 16)
    let held_12 = [held; 12];
    assert!(
        fit_parallel_hammerstein_reusing_design(&prepared, &captures, &held_12, || false).is_err()
    );
    // Exactly MAX_RECORDS (5 + 11 = 16) succeeds
    let held_11 = [held; 11];
    let ok_16 =
        fit_parallel_hammerstein_reusing_design(&prepared, &captures, &held_11, || false).unwrap();
    assert!(matches!(
        ok_16,
        ParallelHammersteinOutcome::NumericalOnly(_)
    ));
}

#[test]
fn boundary_n1_n2_and_large_n4096_regimes() {
    // N = 1, support = 1, guard = 1 with 5 distinct scalars -> exact 5x5 Vandermonde recovery
    let scalar_inputs = [[0.2], [-0.35], [0.5], [-0.65], [0.85]];
    let refs_n1: Vec<_> = scalar_inputs
        .iter()
        .map(|s| TrainingInputReference {
            samples: s,
            sample_rate_hz: 8_000,
        })
        .collect();
    let opts_n1 = ParallelHammersteinFitOptions {
        sample_rate_hz: 8_000,
        support_samples: 1,
        guard_samples: 1,
    };
    let prepared_n1 = prepare_parallel_hammerstein_design(&refs_n1, opts_n1, || false).unwrap();
    let taps_n1 = make_taps(1, &[1, 2, 3, 4, 5]);
    let train_n1: Vec<_> = scalar_inputs
        .iter()
        .map(|s| direct_hammerstein(s, &taps_n1, 1, 1))
        .collect();
    let captures_n1: Vec<_> = train_n1
        .iter()
        .map(|s| CapturedTrainingOutput {
            samples: s,
            sample_rate_hz: 8_000,
        })
        .collect();
    let held_x_n1 = [0.42];
    let held_y_n1 = direct_hammerstein(&held_x_n1, &taps_n1, 1, 1);
    let held_n1 = [HeldOutRecord {
        reference: &held_x_n1,
        reference_sample_rate_hz: 8_000,
        capture: &held_y_n1,
        capture_sample_rate_hz: 8_000,
    }];
    let out_n1 =
        fit_parallel_hammerstein_reusing_design(&prepared_n1, &captures_n1, &held_n1, || false)
            .unwrap();
    let ParallelHammersteinOutcome::NumericalOnly(cand_n1) = out_n1 else {
        panic!("N=1 Vandermonde fit failed: {out_n1:#?}");
    };
    for (&got, &want) in cand_n1.taps_order_major.iter().zip(&taps_n1) {
        assert!((got - want).abs() < 1e-8, "N=1 tap {got} != {want}");
    }

    // N = 2, support = 1, guard = 1
    let inputs_n2 = [
        [0.2, -0.4],
        [-0.3, 0.6],
        [0.5, 0.1],
        [-0.7, -0.2],
        [0.9, -0.5],
    ];
    let refs_n2: Vec<_> = inputs_n2
        .iter()
        .map(|s| TrainingInputReference {
            samples: s,
            sample_rate_hz: 44_100,
        })
        .collect();
    let opts_n2 = ParallelHammersteinFitOptions {
        sample_rate_hz: 44_100,
        support_samples: 1,
        guard_samples: 1,
    };
    let prepared_n2 = prepare_parallel_hammerstein_design(&refs_n2, opts_n2, || false).unwrap();
    let train_n2: Vec<_> = inputs_n2
        .iter()
        .map(|s| direct_hammerstein(s, &taps_n1, 1, 1))
        .collect();
    let captures_n2: Vec<_> = train_n2
        .iter()
        .map(|s| CapturedTrainingOutput {
            samples: s,
            sample_rate_hz: 44_100,
        })
        .collect();
    let held_x_n2 = [0.35, -0.45];
    let held_y_n2 = direct_hammerstein(&held_x_n2, &taps_n1, 1, 1);
    let held_n2 = [HeldOutRecord {
        reference: &held_x_n2,
        reference_sample_rate_hz: 44_100,
        capture: &held_y_n2,
        capture_sample_rate_hz: 44_100,
    }];
    let out_n2 = fit_parallel_hammerstein(prepared_n2, &captures_n2, &held_n2, || false).unwrap();
    let ParallelHammersteinOutcome::NumericalOnly(cand_n2) = out_n2 else {
        panic!("N=2 fit failed: {out_n2:#?}");
    };
    for (&got, &want) in cand_n2.taps_order_major.iter().zip(&taps_n1) {
        assert!((got - want).abs() < 1e-8, "N=2 tap {got} != {want}");
    }

    // Large N = 4096, support = 16, guard = 32 at 192 kHz
    let inputs_lg = default_inputs(4096, 3, 1.0);
    let refs_lg: Vec<_> = inputs_lg
        .iter()
        .map(|s| TrainingInputReference {
            samples: s,
            sample_rate_hz: 192_000,
        })
        .collect();
    let opts_lg = ParallelHammersteinFitOptions {
        sample_rate_hz: 192_000,
        support_samples: 16,
        guard_samples: 32,
    };
    let prepared_lg = prepare_parallel_hammerstein_design(&refs_lg, opts_lg, || false).unwrap();
    let taps_lg = make_taps(16, &[1, 2, 3, 4, 5]);
    let train_lg: Vec<_> = inputs_lg
        .iter()
        .map(|s| direct_hammerstein(s, &taps_lg, 16, 32))
        .collect();
    let captures_lg: Vec<_> = train_lg
        .iter()
        .map(|s| CapturedTrainingOutput {
            samples: s,
            sample_rate_hz: 192_000,
        })
        .collect();
    let held_x_lg = make_multitone(4096, 0.31, 0.8);
    let held_y_lg = direct_hammerstein(&held_x_lg, &taps_lg, 16, 32);
    let held_lg = [HeldOutRecord {
        reference: &held_x_lg,
        reference_sample_rate_hz: 192_000,
        capture: &held_y_lg,
        capture_sample_rate_hz: 192_000,
    }];
    let out_lg = fit_parallel_hammerstein(prepared_lg, &captures_lg, &held_lg, || false).unwrap();
    let ParallelHammersteinOutcome::NumericalOnly(cand_lg) = out_lg else {
        panic!("N=4096 fit failed: {out_lg:#?}");
    };
    assert_eq!(cand_lg.sample_rate_hz, 192_000);
    assert_eq!(cand_lg.input_samples, 4096);
    for (&got, &want) in cand_lg.taps_order_major.iter().zip(&taps_lg) {
        assert!((got - want).abs() < 1e-8, "N=4096 tap {got} != {want}");
    }
}

#[test]
fn boundary_order_subsets_silence_constant_and_degeneracies() {
    let inputs = default_inputs(96, 5, 1.0);
    let refs: Vec<_> = inputs
        .iter()
        .map(|s| TrainingInputReference {
            samples: s,
            sample_rate_hz: 48_000,
        })
        .collect();
    let opts = ParallelHammersteinFitOptions {
        sample_rate_hz: 48_000,
        support_samples: 4,
        guard_samples: 8,
    };
    let prepared = prepare_parallel_hammerstein_design(&refs, opts, || false).unwrap();
    let held_x = make_multitone(96, 0.35, 1.1);

    // Order 1 only (linear), Orders 1+2 (quadratic), Orders 1..=5
    for active_orders in [&[1][..], &[1, 2][..], &[1, 2, 3, 4, 5][..]] {
        let taps = make_taps(4, active_orders);
        let train_y: Vec<_> = inputs
            .iter()
            .map(|s| direct_hammerstein(s, &taps, 4, 8))
            .collect();
        let captures: Vec<_> = train_y
            .iter()
            .map(|s| CapturedTrainingOutput {
                samples: s,
                sample_rate_hz: 48_000,
            })
            .collect();
        let held_y = direct_hammerstein(&held_x, &taps, 4, 8);
        let held = [HeldOutRecord {
            reference: &held_x,
            reference_sample_rate_hz: 48_000,
            capture: &held_y,
            capture_sample_rate_hz: 48_000,
        }];
        let out =
            fit_parallel_hammerstein_reusing_design(&prepared, &captures, &held, || false).unwrap();
        let ParallelHammersteinOutcome::NumericalOnly(cand) = out else {
            panic!("active orders {active_orders:?} failed: {out:#?}");
        };
        for (&got, &want) in cand.taps_order_major.iter().zip(&taps) {
            assert!((got - want).abs() < 1e-8);
        }
    }

    // Silence (all-zero) training input rejected
    let zero_in = vec![0.0; 96];
    let zero_refs = [TrainingInputReference {
        samples: &zero_in,
        sample_rate_hz: 48_000,
    }];
    assert!(prepare_parallel_hammerstein_design(&zero_refs, opts, || false).is_err());

    // Constant capture output (0.0, 0.3, 1.0) rejected as InvalidRequest (zero centered RMS)
    let out_len = 96 + 4 - 1 + 8;
    let valid_held_y = direct_hammerstein(&held_x, &make_taps(4, &[1]), 4, 8);
    let held = [HeldOutRecord {
        reference: &held_x,
        reference_sample_rate_hz: 48_000,
        capture: &valid_held_y,
        capture_sample_rate_hz: 48_000,
    }];
    for constant in [0.0, 0.3, 0.7, 1.0, -0.13] {
        let const_cap = vec![constant; out_len];
        let const_captures: Vec<_> = (0..5)
            .map(|_| CapturedTrainingOutput {
                samples: &const_cap,
                sample_rate_hz: 48_000,
            })
            .collect();
        let err =
            fit_parallel_hammerstein_reusing_design(&prepared, &const_captures, &held, || false)
                .expect_err("constant capture must return InvalidRequest");
        assert!(!err.is_resource_limit());
        assert!(!err.is_cancelled());
        assert!(err.to_string().contains("nonzero centered RMS"));
    }

    // Constant input -> rank-deficient Unavailable
    let const_in = vec![0.25; 96];
    let rank_def_refs = [TrainingInputReference {
        samples: &const_in,
        sample_rate_hz: 48_000,
    }; 5];
    let bad_design = prepare_parallel_hammerstein_design(&rank_def_refs, opts, || false).unwrap();
    assert!(matches!(
        bad_design.diagnostics_status_check(),
        DesignNumericalStatus::EstimatedRankDeficient
            | DesignNumericalStatus::EstimatedConditionExceeded
    ));
}

trait DesignDiagExt {
    fn diagnostics_status_check(&self) -> DesignNumericalStatus;
}
impl DesignDiagExt for math_audio_dsp::analysis::PreparedParallelHammersteinDesign<'_> {
    fn diagnostics_status_check(&self) -> DesignNumericalStatus {
        let dummy = vec![0.0; 107];
        let captures: Vec<_> = (0..5)
            .map(|_| CapturedTrainingOutput {
                samples: &dummy,
                sample_rate_hz: 48_000,
            })
            .collect();
        let held = [HeldOutRecord {
            reference: &dummy[..96],
            reference_sample_rate_hz: 48_000,
            capture: &dummy,
            capture_sample_rate_hz: 48_000,
        }];
        match fit_parallel_hammerstein_reusing_design(self, &captures, &held, || false).unwrap() {
            ParallelHammersteinOutcome::Unavailable(u) => u.diagnostics.design.status,
            ParallelHammersteinOutcome::NumericalOnly(c) => c.diagnostics.design.status,
        }
    }
}

#[test]
fn boundary_tiny_huge_nan_inf_and_resource_cancellation() {
    let opts = ParallelHammersteinFitOptions {
        sample_rate_hz: 48_000,
        support_samples: 3,
        guard_samples: 6,
    };

    // Tiny input amplitude (1e-4 -> x^5 ~ 1e-20, well above f64::MIN_POSITIVE)
    let tiny_inputs = default_inputs(64, 5, 1e-4);
    let tiny_refs: Vec<_> = tiny_inputs
        .iter()
        .map(|s| TrainingInputReference {
            samples: s,
            sample_rate_hz: 48_000,
        })
        .collect();
    let prepared_tiny = prepare_parallel_hammerstein_design(&tiny_refs, opts, || false).unwrap();
    let taps_tiny = [
        1.0, 0.2, -0.1, 1e3, -2e2, 50.0, 1e6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let train_tiny: Vec<_> = tiny_inputs
        .iter()
        .map(|s| direct_hammerstein(s, &taps_tiny, 3, 6))
        .collect();
    let caps_tiny: Vec<_> = train_tiny
        .iter()
        .map(|s| CapturedTrainingOutput {
            samples: s,
            sample_rate_hz: 48_000,
        })
        .collect();
    let held_x_tiny = make_multitone(64, 0.35e-4, 0.9);
    let held_y_tiny = direct_hammerstein(&held_x_tiny, &taps_tiny, 3, 6);
    let held_tiny = [HeldOutRecord {
        reference: &held_x_tiny,
        reference_sample_rate_hz: 48_000,
        capture: &held_y_tiny,
        capture_sample_rate_hz: 48_000,
    }];
    let out_tiny =
        fit_parallel_hammerstein_reusing_design(&prepared_tiny, &caps_tiny, &held_tiny, || false)
            .unwrap();
    assert!(matches!(
        out_tiny,
        ParallelHammersteinOutcome::NumericalOnly(_)
    ));

    // Subnormal/underflowing power-5 input (1e-70 -> x^5 = 0.0) rejected
    let underflow_inputs = default_inputs(64, 5, 1e-70);
    let underflow_refs: Vec<_> = underflow_inputs
        .iter()
        .map(|s| TrainingInputReference {
            samples: s,
            sample_rate_hz: 48_000,
        })
        .collect();
    assert!(prepare_parallel_hammerstein_design(&underflow_refs, opts, || false).is_err());

    // Huge valid amplitude (1e4 -> x^5 = 1e20) succeeds
    let huge_inputs = default_inputs(64, 5, 1e4);
    let huge_refs: Vec<_> = huge_inputs
        .iter()
        .map(|s| TrainingInputReference {
            samples: s,
            sample_rate_hz: 48_000,
        })
        .collect();
    let prepared_huge = prepare_parallel_hammerstein_design(&huge_refs, opts, || false).unwrap();
    let taps_huge = [
        1e-4, 2e-5, -1e-5, 1e-8, -2e-9, 5e-10, 1e-12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let train_huge: Vec<_> = huge_inputs
        .iter()
        .map(|s| direct_hammerstein(s, &taps_huge, 3, 6))
        .collect();
    let caps_huge: Vec<_> = train_huge
        .iter()
        .map(|s| CapturedTrainingOutput {
            samples: s,
            sample_rate_hz: 48_000,
        })
        .collect();
    let held_x_huge = make_multitone(64, 0.35e4, 0.9);
    let held_y_huge = direct_hammerstein(&held_x_huge, &taps_huge, 3, 6);
    let held_huge = [HeldOutRecord {
        reference: &held_x_huge,
        reference_sample_rate_hz: 48_000,
        capture: &held_y_huge,
        capture_sample_rate_hz: 48_000,
    }];
    let out_huge =
        fit_parallel_hammerstein_reusing_design(&prepared_huge, &caps_huge, &held_huge, || false)
            .unwrap();
    assert!(matches!(
        out_huge,
        ParallelHammersteinOutcome::NumericalOnly(_)
    ));

    // NaN / Inf rejection in training capture, held-out reference, held-out capture, and power-5 overflow
    let inputs = default_inputs(64, 5, 1.0);
    let refs: Vec<_> = inputs
        .iter()
        .map(|s| TrainingInputReference {
            samples: s,
            sample_rate_hz: 48_000,
        })
        .collect();
    let prepared = prepare_parallel_hammerstein_design(&refs, opts, || false).unwrap();
    let taps = make_taps(3, &[1, 2, 3, 4, 5]);
    let train_y: Vec<_> = inputs
        .iter()
        .map(|s| direct_hammerstein(s, &taps, 3, 6))
        .collect();
    let captures: Vec<_> = train_y
        .iter()
        .map(|s| CapturedTrainingOutput {
            samples: s,
            sample_rate_hz: 48_000,
        })
        .collect();
    let held_x = make_multitone(64, 0.35, 0.9);
    let held_y = direct_hammerstein(&held_x, &taps, 3, 6);
    let held = [HeldOutRecord {
        reference: &held_x,
        reference_sample_rate_hz: 48_000,
        capture: &held_y,
        capture_sample_rate_hz: 48_000,
    }];

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bad_train = train_y[0].clone();
        bad_train[10] = bad;
        let mut bad_caps = captures.clone();
        bad_caps[0].samples = &bad_train;
        assert!(
            fit_parallel_hammerstein_reusing_design(&prepared, &bad_caps, &held, || false).is_err()
        );

        let mut bad_held_x = held_x.clone();
        bad_held_x[5] = bad;
        let bad_held = [HeldOutRecord {
            reference: &bad_held_x,
            reference_sample_rate_hz: 48_000,
            capture: &held_y,
            capture_sample_rate_hz: 48_000,
        }];
        assert!(
            fit_parallel_hammerstein_reusing_design(&prepared, &captures, &bad_held, || false)
                .is_err()
        );

        let mut bad_held_y = held_y.clone();
        bad_held_y[5] = bad;
        let bad_held_cap = [HeldOutRecord {
            reference: &held_x,
            reference_sample_rate_hz: 48_000,
            capture: &bad_held_y,
            capture_sample_rate_hz: 48_000,
        }];
        assert!(
            fit_parallel_hammerstein_reusing_design(&prepared, &captures, &bad_held_cap, || false)
                .is_err()
        );
    }

    // Power-5 overflow on held-out reference is NonFiniteInput, NOT ResourceLimit
    let mut p5_overflow_x = held_x.clone();
    p5_overflow_x[0] = 1e70;
    let p5_held = [HeldOutRecord {
        reference: &p5_overflow_x,
        reference_sample_rate_hz: 48_000,
        capture: &held_y,
        capture_sample_rate_hz: 48_000,
    }];
    let p5_err = fit_parallel_hammerstein_reusing_design(&prepared, &captures, &p5_held, || false)
        .unwrap_err();
    assert!(!p5_err.is_resource_limit());

    // Cancellation during fit_parallel_hammerstein_reusing_design (before LSQR, inside LSQR, held-out)
    for cancel_at in [1, 2, 3, 4] {
        let mut polls = 0usize;
        let out = fit_parallel_hammerstein_reusing_design(&prepared, &captures, &held, || {
            polls += 1;
            polls >= cancel_at
        })
        .unwrap();
        let ParallelHammersteinOutcome::Unavailable(unavail) = out else {
            panic!("expected Cancelled outcome at poll {cancel_at}");
        };
        assert_eq!(unavail.reason, FitUnavailableReason::Cancelled);
    }

    // Resource limit check (is_resource_limit)
    let big_input = vec![0.1; 600_000];
    let big_refs = [TrainingInputReference {
        samples: &big_input,
        sample_rate_hz: 48_000,
    }; 5];
    let res_err = prepare_parallel_hammerstein_design(
        &big_refs,
        ParallelHammersteinFitOptions {
            sample_rate_hz: 48_000,
            support_samples: 4_096,
            guard_samples: 64,
        },
        || false,
    )
    .unwrap_err();
    assert!(res_err.is_resource_limit());
    assert!(!res_err.is_cancelled());
    assert_eq!(
        prepared_tiny.resource_estimate().working_set_limit_bytes,
        PARALLEL_HAMMERSTEIN_MAX_WORKING_BYTES
    );
}

#[test]
fn reuse_vs_fresh_fit_equivalence_and_unavailable_gates() {
    let inputs = default_inputs(96, 5, 1.0);
    let refs: Vec<_> = inputs
        .iter()
        .map(|s| TrainingInputReference {
            samples: s,
            sample_rate_hz: 48_000,
        })
        .collect();
    let opts = ParallelHammersteinFitOptions {
        sample_rate_hz: 48_000,
        support_samples: 5,
        guard_samples: 12,
    };
    let prepared_a = prepare_parallel_hammerstein_design(&refs, opts, || false).unwrap();
    let prepared_b = prepare_parallel_hammerstein_design(&refs, opts, || false).unwrap();

    let taps = make_taps(5, &[1, 2, 3, 4, 5]);
    let train_y: Vec<_> = inputs
        .iter()
        .map(|s| direct_hammerstein(s, &taps, 5, 12))
        .collect();
    let captures: Vec<_> = train_y
        .iter()
        .map(|s| CapturedTrainingOutput {
            samples: s,
            sample_rate_hz: 48_000,
        })
        .collect();
    let held_x = make_multitone(96, 0.36, 0.91);
    let held_y = direct_hammerstein(&held_x, &taps, 5, 12);
    let held = [HeldOutRecord {
        reference: &held_x,
        reference_sample_rate_hz: 48_000,
        capture: &held_y,
        capture_sample_rate_hz: 48_000,
    }];

    let out_reuse =
        fit_parallel_hammerstein_reusing_design(&prepared_a, &captures, &held, || false).unwrap();
    let out_fresh = fit_parallel_hammerstein(prepared_b, &captures, &held, || false).unwrap();
    assert_eq!(out_reuse, out_fresh);

    let ParallelHammersteinOutcome::NumericalOnly(cand) = out_reuse else {
        panic!("expected NumericalOnly");
    };
    assert_eq!(
        cand.diagnostics.solver.unwrap().stop,
        FitSolverStop::ResidualTolerance
    );
    assert_eq!(
        cand.qualification,
        [
            QualificationStatus::NotCertified,
            QualificationStatus::CallerDeclaredOnly,
            QualificationStatus::NotProvided,
            QualificationStatus::NotEvaluated,
            QualificationStatus::NotProduced,
        ]
    );

    // TrainingResidualExceeded when training capture has perturbation in guard
    let mut noisy_train = train_y.clone();
    noisy_train[0][96 + 5] += 1e-4;
    let noisy_caps: Vec<_> = noisy_train
        .iter()
        .map(|s| CapturedTrainingOutput {
            samples: s,
            sample_rate_hz: 48_000,
        })
        .collect();
    let train_fail =
        fit_parallel_hammerstein_reusing_design(&prepared_a, &noisy_caps, &held, || false).unwrap();
    let ParallelHammersteinOutcome::Unavailable(train_u) = train_fail else {
        panic!("expected TrainingResidualExceeded");
    };
    assert_eq!(
        train_u.reason,
        FitUnavailableReason::TrainingResidualExceeded
    );

    // HeldOutResidualExceeded when held-out capture has perturbation
    let mut noisy_held_y = held_y.clone();
    noisy_held_y[10] += 1e-4;
    let noisy_held = [HeldOutRecord {
        reference: &held_x,
        reference_sample_rate_hz: 48_000,
        capture: &noisy_held_y,
        capture_sample_rate_hz: 48_000,
    }];
    let held_fail =
        fit_parallel_hammerstein_reusing_design(&prepared_a, &captures, &noisy_held, || false)
            .unwrap();
    let ParallelHammersteinOutcome::Unavailable(held_u) = held_fail else {
        panic!("expected HeldOutResidualExceeded");
    };
    assert_eq!(held_u.reason, FitUnavailableReason::HeldOutResidualExceeded);
}

// ---------------------------------------------------------------------------
// Gate 3: proptest! randomized differential & invariant tests
// ---------------------------------------------------------------------------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn prop_hammerstein_linear_quadratic_cubic_recovery_and_reuse_parity(
        support in 1usize..=6,
        guard in 1usize..=12,
        sample_rate in prop_oneof![Just(8_000u32), Just(44_100), Just(48_000), Just(96_000)],
        h1 in prop::collection::vec(-0.5f64..0.5, 6),
        h2 in prop::collection::vec(-0.3f64..0.3, 6),
        h3 in prop::collection::vec(-0.2f64..0.2, 6),
        held_amp in 0.2f64..0.45,
        held_phase in 0.1f64..2.5,
    ) {
        let len = 80;
        let inputs = default_inputs(len, 5, 1.0);
        let refs: Vec<_> = inputs.iter().map(|s| TrainingInputReference {
            samples: s,
            sample_rate_hz: sample_rate,
        }).collect();
        let opts = ParallelHammersteinFitOptions {
            sample_rate_hz: sample_rate,
            support_samples: support,
            guard_samples: guard,
        };
        let prepared_a = prepare_parallel_hammerstein_design(&refs, opts, || false).unwrap();
        let prepared_b = prepare_parallel_hammerstein_design(&refs, opts, || false).unwrap();

        let mut taps = vec![0.0; ORDER_COUNT * support];
        for i in 0..support {
            taps[i] = h1[i];
            taps[support + i] = h2[i];
            taps[2 * support + i] = h3[i];
        }
        // Ensure non-zero output RMS even if random taps are tiny
        taps[0] = if taps[0].abs() < 0.05 { 0.25 } else { taps[0] };

        let train_y: Vec<_> = inputs.iter().map(|s| direct_hammerstein(s, &taps, support, guard)).collect();
        let captures: Vec<_> = train_y.iter().map(|s| CapturedTrainingOutput {
            samples: s,
            sample_rate_hz: sample_rate,
        }).collect();
        let held_x = make_multitone(len, held_amp, held_phase);
        let held_y = direct_hammerstein(&held_x, &taps, support, guard);
        let held = [HeldOutRecord {
            reference: &held_x,
            reference_sample_rate_hz: sample_rate,
            capture: &held_y,
            capture_sample_rate_hz: sample_rate,
        }];

        let out_reuse = fit_parallel_hammerstein_reusing_design(&prepared_a, &captures, &held, || false).unwrap();
        let out_fresh = fit_parallel_hammerstein(prepared_b, &captures, &held, || false).unwrap();
        prop_assert_eq!(&out_reuse, &out_fresh);

        let ParallelHammersteinOutcome::NumericalOnly(cand) = out_reuse else {
            prop_assert!(false, "expected NumericalOnly: {out_reuse:#?}");
            unreachable!();
        };
        prop_assert_eq!(cand.support_samples, support);
        prop_assert_eq!(cand.guard_samples, guard);
        prop_assert_eq!(cand.sample_rate_hz, sample_rate);
        for (&got, &want) in cand.taps_order_major.iter().zip(&taps) {
            prop_assert!((got - want).abs() < 1e-7, "got {got} != want {want}");
        }
        prop_assert!(cand.diagnostics.held_out[0].normalized_rmse < 1e-8);
        prop_assert!(cand.diagnostics.held_out[0].guard_rms_normalized < 1e-8);
    }

    #[test]
    fn prop_input_amplitude_scaling_and_sign_flip_equivariance(
        alpha in 0.1f64..10.0,
        flip_sign in any::<bool>(),
        support in 1usize..=4,
    ) {
        let len = 72;
        let guard = 6;
        let inputs = default_inputs(len, 5, 1.0);
        let scale_factor = if flip_sign { -alpha } else { alpha };
        let scaled_inputs: Vec<Vec<f64>> = inputs
            .iter()
            .map(|v| v.iter().map(|&x| x * scale_factor).collect())
            .collect();

        let taps = make_taps(support, &[1, 2, 3, 4, 5]);
        let train_y: Vec<_> = inputs.iter().map(|s| direct_hammerstein(s, &taps, support, guard)).collect();
        let held_x = make_multitone(len, 0.34, 0.85);
        let held_y = direct_hammerstein(&held_x, &taps, support, guard);
        let scaled_held_x: Vec<f64> = held_x.iter().map(|&x| x * scale_factor).collect();

        let refs_scaled: Vec<_> = scaled_inputs.iter().map(|s| TrainingInputReference {
            samples: s,
            sample_rate_hz: 48_000,
        }).collect();
        let opts = ParallelHammersteinFitOptions {
            sample_rate_hz: 48_000,
            support_samples: support,
            guard_samples: guard,
        };
        let prepared = prepare_parallel_hammerstein_design(&refs_scaled, opts, || false).unwrap();
        let captures: Vec<_> = train_y.iter().map(|s| CapturedTrainingOutput {
            samples: s,
            sample_rate_hz: 48_000,
        }).collect();
        let held = [HeldOutRecord {
            reference: &scaled_held_x,
            reference_sample_rate_hz: 48_000,
            capture: &held_y,
            capture_sample_rate_hz: 48_000,
        }];

        let ParallelHammersteinOutcome::NumericalOnly(cand) =
            fit_parallel_hammerstein(prepared, &captures, &held, || false).unwrap()
        else {
            prop_assert!(false, "scaled fit failed");
            unreachable!();
        };

        for (idx, (&got, &orig)) in cand.taps_order_major.iter().zip(&taps).enumerate() {
            let order = (idx / support) + 1;
            let expected = orig / scale_factor.powi(order as i32);
            let tol = 1e-6 * expected.abs().max(1.0);
            prop_assert!(
                (got - expected).abs() <= tol,
                "order {order}: got {got} != expected {expected}"
            );
        }
        prop_assert!(cand.diagnostics.held_out[0].normalized_rmse < 1e-8);
    }

    #[test]
    fn prop_held_out_nrmse_matches_independent_formula_and_gate(
        noise_amp in prop_oneof![1e-11f64..1e-9, 1e-6f64..1e-4],
    ) {
        let len = 64;
        let support = 3;
        let guard = 8;
        let inputs = default_inputs(len, 5, 1.0);
        let refs: Vec<_> = inputs.iter().map(|s| TrainingInputReference {
            samples: s,
            sample_rate_hz: 48_000,
        }).collect();
        let opts = ParallelHammersteinFitOptions {
            sample_rate_hz: 48_000,
            support_samples: support,
            guard_samples: guard,
        };
        let prepared = prepare_parallel_hammerstein_design(&refs, opts, || false).unwrap();
        let taps = make_taps(support, &[1, 2, 3]);
        let train_y: Vec<_> = inputs.iter().map(|s| direct_hammerstein(s, &taps, support, guard)).collect();
        let captures: Vec<_> = train_y.iter().map(|s| CapturedTrainingOutput {
            samples: s,
            sample_rate_hz: 48_000,
        }).collect();

        let held_x = make_multitone(len, 0.35, 1.2);
        let clean_held_y = direct_hammerstein(&held_x, &taps, support, guard);
        let mut perturbed_held_y = clean_held_y.clone();
        // Perturb within the active support region (not guard) to test NRMSE formula directly
        perturbed_held_y[10] += noise_amp;
        let held = [HeldOutRecord {
            reference: &held_x,
            reference_sample_rate_hz: 48_000,
            capture: &perturbed_held_y,
            capture_sample_rate_hz: 48_000,
        }];

        let expected_scale = independent_centered_rms(&perturbed_held_y);
        let expected_nrmse =
            (noise_amp / (perturbed_held_y.len() as f64).sqrt()) / expected_scale;

        let out = fit_parallel_hammerstein_reusing_design(&prepared, &captures, &held, || false).unwrap();
        let diag_held = match &out {
            ParallelHammersteinOutcome::NumericalOnly(c) => &c.diagnostics.held_out[0],
            ParallelHammersteinOutcome::Unavailable(u) => {
                prop_assert_eq!(u.reason, FitUnavailableReason::HeldOutResidualExceeded);
                &u.diagnostics.held_out[0]
            }
        };
        prop_assert!(
            (diag_held.normalized_rmse - expected_nrmse).abs() <= 1e-11,
            "nrmse {} vs expected {}",
            diag_held.normalized_rmse,
            expected_nrmse
        );
        prop_assert_eq!(diag_held.residual_gates_passed, expected_nrmse <= 1e-8);
    }

    #[test]
    fn prop_constant_nonzero_capture_always_rejected_as_invalid_request(
        constant in -100.0f64..100.0,
    ) {
        let len = 48;
        let support = 2;
        let guard = 6;
        let out_len = len + support - 1 + guard;
        let inputs = default_inputs(len, 5, 1.0);
        let refs: Vec<_> = inputs.iter().map(|s| TrainingInputReference {
            samples: s,
            sample_rate_hz: 48_000,
        }).collect();
        let opts = ParallelHammersteinFitOptions {
            sample_rate_hz: 48_000,
            support_samples: support,
            guard_samples: guard,
        };
        let prepared = prepare_parallel_hammerstein_design(&refs, opts, || false).unwrap();
        let const_cap = vec![constant; out_len];
        let captures: Vec<_> = (0..5).map(|_| CapturedTrainingOutput {
            samples: &const_cap,
            sample_rate_hz: 48_000,
        }).collect();
        let held_x = make_multitone(len, 0.3, 0.5);
        let held = [HeldOutRecord {
            reference: &held_x,
            reference_sample_rate_hz: 48_000,
            capture: &const_cap,
            capture_sample_rate_hz: 48_000,
        }];
        let err = fit_parallel_hammerstein(prepared, &captures, &held, || false).unwrap_err();
        prop_assert!(!err.is_resource_limit());
        prop_assert!(!err.is_cancelled());
    }
}
