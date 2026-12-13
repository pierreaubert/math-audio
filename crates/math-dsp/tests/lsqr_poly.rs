//! Phase 4 Gate 2 & Gate 3 audit tests for Shard 5 (`dsp_lsqr_poly`):
//! - `lsqr`: `solve_lsqr`, `LeastSquaresOperator`, `LsqrOptions`, `LsqrStop`, `LsqrResult`
//! - `polynomial_convolution`: `PolynomialConvolutionOperator`
//! - `right_preconditioner`: `UpperTriangularRightOperator`
//! - `parallel_hammerstein`: `prepare_parallel_hammerstein_design`, `PreparedParallelHammersteinDesign::resource_estimate`

use math_audio_dsp::analysis::lsqr::{LeastSquaresOperator, LsqrOptions, LsqrStop, solve_lsqr};
use math_audio_dsp::analysis::parallel_hammerstein::{
    CapturedTrainingOutput, DesignNumericalStatus, FitUnavailableReason, HeldOutRecord,
    PARALLEL_HAMMERSTEIN_MAX_WORKING_BYTES, ParallelHammersteinFitOptions,
    ParallelHammersteinOutcome, QualificationStatus, TrainingInputReference,
    fit_parallel_hammerstein_reusing_design, prepare_parallel_hammerstein_design,
};
use math_audio_dsp::analysis::polynomial_convolution::PolynomialConvolutionOperator;
use math_audio_dsp::analysis::right_preconditioner::UpperTriangularRightOperator;
use nalgebra::{DMatrix, DVector};
use proptest::prelude::*;

struct DenseOperator {
    rows: usize,
    columns: usize,
    data_row_major: Vec<f64>,
}

impl DenseOperator {
    fn new(rows: usize, columns: usize, data_row_major: Vec<f64>) -> Self {
        assert_eq!(data_row_major.len(), rows * columns);
        Self {
            rows,
            columns,
            data_row_major,
        }
    }
}

impl LeastSquaresOperator for DenseOperator {
    fn rows(&self) -> usize {
        self.rows
    }

    fn columns(&self) -> usize {
        self.columns
    }

    fn apply(&mut self, input: &[f64], output: &mut [f64]) -> Result<(), String> {
        if input.len() != self.columns || output.len() != self.rows {
            return Err("dimension mismatch".into());
        }
        for (row, out) in self.data_row_major.chunks_exact(self.columns).zip(output) {
            *out = row.iter().zip(input).map(|(a, b)| a * b).sum();
        }
        Ok(())
    }

    fn apply_adjoint(&mut self, input: &[f64], output: &mut [f64]) -> Result<(), String> {
        if input.len() != self.rows || output.len() != self.columns {
            return Err("dimension mismatch".into());
        }
        output.fill(0.0);
        for (row, &y) in self.data_row_major.chunks_exact(self.columns).zip(input) {
            for (dst, &a) in output.iter_mut().zip(row) {
                *dst += a * y;
            }
        }
        Ok(())
    }
}

fn default_lsqr_options() -> LsqrOptions {
    LsqrOptions {
        atol: 1e-13,
        btol: 1e-13,
        condition_limit: 0.0,
        max_iterations: 500,
        max_buffer_bytes: 64 * 1024 * 1024,
    }
}

fn direct_polynomial_convolution(
    input: &[f64],
    coefficients: &[f64],
    support: usize,
    output_len: usize,
) -> Vec<f64> {
    let mut out = vec![0.0; output_len];
    for (order_idx, kernel) in coefficients.chunks_exact(support).enumerate() {
        let exponent = (order_idx + 1) as i32;
        for (delay, &tap) in kernel.iter().enumerate() {
            for (t, &x) in input.iter().enumerate() {
                let n = t + delay;
                if n < output_len {
                    out[n] += tap * x.powi(exponent);
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Gate 2: Boundary Regimes
// ---------------------------------------------------------------------------

#[test]
fn lsqr_boundary_regimes_dimensions_scales_and_degeneracies() {
    // 1. 1x1 exact, tiny (1e-12), and huge (1e6) scales
    for scale in [1e-12, 1.0, 1e6] {
        let mut op = DenseOperator::new(1, 1, vec![2.5 * scale]);
        let rhs = [7.5 * scale];
        let res = solve_lsqr(&mut op, &rhs, default_lsqr_options(), || false).unwrap();
        assert!(matches!(
            res.stop,
            LsqrStop::ResidualTolerance | LsqrStop::NormalResidualTolerance
        ));
        assert!((res.solution[0] - 3.0).abs() < 1e-11, "scale={scale}");
        assert!(res.residual_norm <= 1e-11 * scale.abs().max(1e-12));
    }

    // 2. Zero RHS b = 0 with max_iterations = 0 and > 0
    for max_iterations in [0, 10] {
        let mut op = DenseOperator::new(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let mut opts = default_lsqr_options();
        opts.max_iterations = max_iterations;
        let res = solve_lsqr(&mut op, &[0.0; 3], opts, || false).unwrap();
        assert_eq!(res.stop, LsqrStop::ResidualTolerance);
        assert_eq!(res.iterations, 0);
        assert_eq!(res.solution, vec![0.0, 0.0]);
        assert_eq!(res.residual_norm, 0.0);
        assert_eq!(res.normal_residual_norm, Some(0.0));
    }

    // 3. Zero operator A = 0 with nonzero RHS (and max_iterations = 0)
    for max_iterations in [0, 10] {
        let mut op = DenseOperator::new(3, 2, vec![0.0; 6]);
        let mut opts = default_lsqr_options();
        opts.max_iterations = max_iterations;
        let res = solve_lsqr(&mut op, &[3.0, 4.0, 0.0], opts, || false).unwrap();
        assert_eq!(res.stop, LsqrStop::NormalResidualTolerance);
        assert_eq!(res.iterations, 0);
        assert_eq!(res.solution, vec![0.0, 0.0]);
        assert!((res.residual_norm - 5.0).abs() < 1e-14);
        assert_eq!(res.normal_residual_norm, Some(0.0));
    }

    // 4. Single-row underdetermined 1x4: minimum norm x = A^T (A A^T)^-1 b
    let mut under = DenseOperator::new(1, 4, vec![1.0, -2.0, 2.0, 0.0]);
    let res = solve_lsqr(&mut under, &[9.0], default_lsqr_options(), || false).unwrap();
    assert!(matches!(
        res.stop,
        LsqrStop::ResidualTolerance | LsqrStop::NormalResidualTolerance
    ));
    // A A^T = 1 + 4 + 4 = 9 -> x = [1, -2, 2, 0]
    for (got, exp) in res.solution.iter().zip([1.0, -2.0, 2.0, 0.0]) {
        assert!((got - exp).abs() < 1e-12);
    }

    // 5. Collinear rank-deficient inconsistent system: 3x2, rank 1
    let mut collinear = DenseOperator::new(3, 2, vec![1.0, 2.0, 2.0, 4.0, 3.0, 6.0]);
    let rhs = [1.0, 2.0, 4.0]; // projection onto [1,2,3]: (1+4+12)/14 = 17/14
    let res = solve_lsqr(&mut collinear, &rhs, default_lsqr_options(), || false).unwrap();
    assert!(matches!(
        res.stop,
        LsqrStop::NormalResidualTolerance | LsqrStop::ResidualTolerance
    ));
    // min-norm solution along [1, 2]: c * [1, 2] where 5*c = 17/14 -> c = 17/70
    assert!((res.solution[0] - 17.0 / 70.0).abs() < 1e-12);
    assert!((res.solution[1] - 34.0 / 70.0).abs() < 1e-12);
    assert!(res.normal_residual_norm.unwrap() < 1e-12);

    // 6. max_iterations = 0 and max_iterations = 1 on multi-step system
    let mut diag = DenseOperator::new(3, 3, vec![1.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 25.0]);
    let mut opts0 = default_lsqr_options();
    opts0.max_iterations = 0;
    let r0 = solve_lsqr(&mut diag, &[1.0, 1.0, 1.0], opts0, || false).unwrap();
    assert_eq!(r0.stop, LsqrStop::IterationLimit);
    assert_eq!(r0.iterations, 0);

    let mut opts1 = default_lsqr_options();
    opts1.max_iterations = 1;
    let r1 = solve_lsqr(&mut diag, &[1.0, 1.0, 1.0], opts1, || false).unwrap();
    assert_eq!(r1.stop, LsqrStop::IterationLimit);
    assert_eq!(r1.iterations, 1);

    // 7. Zero dimensions rejected
    struct EmptyOp(usize, usize);
    impl LeastSquaresOperator for EmptyOp {
        fn rows(&self) -> usize {
            self.0
        }
        fn columns(&self) -> usize {
            self.1
        }
        fn apply(&mut self, _: &[f64], _: &mut [f64]) -> Result<(), String> {
            Ok(())
        }
        fn apply_adjoint(&mut self, _: &[f64], _: &mut [f64]) -> Result<(), String> {
            Ok(())
        }
    }
    assert!(solve_lsqr(&mut EmptyOp(0, 2), &[], default_lsqr_options(), || false).is_err());
    assert!(
        solve_lsqr(
            &mut EmptyOp(2, 0),
            &[1.0, 2.0],
            default_lsqr_options(),
            || false
        )
        .is_err()
    );

    // 8. Large N (e.g. 4096 x 8 diagonal/banded system)
    let large_rows = 4096;
    let large_cols = 8;
    let mut data = vec![0.0; large_rows * large_cols];
    for r in 0..large_rows {
        data[r * large_cols + (r % large_cols)] = 1.0 + (r % large_cols) as f64;
    }
    let expected_x: Vec<f64> = (0..large_cols).map(|c| 0.5 * (c as f64 - 3.5)).collect();
    let mut large_op = DenseOperator::new(large_rows, large_cols, data);
    let mut rhs = vec![0.0; large_rows];
    large_op.apply(&expected_x, &mut rhs).unwrap();
    let res = solve_lsqr(&mut large_op, &rhs, default_lsqr_options(), || false).unwrap();
    assert!(matches!(
        res.stop,
        LsqrStop::ResidualTolerance | LsqrStop::NormalResidualTolerance
    ));
    for (got, exp) in res.solution.iter().zip(&expected_x) {
        assert!((got - exp).abs() < 1e-11);
    }
}

#[test]
fn polynomial_convolution_boundary_regimes_n1_n2_large_and_scales() {
    // 1. Minimal N=1, order=1, support=1, output_len=1, max_fft_samples=1
    let mut op1 = PolynomialConvolutionOperator::new(&[2.5], 1, 1, 1, 1, 1 << 16).unwrap();
    assert_eq!(op1.coefficient_len(), 1);
    assert_eq!(op1.output_len(), 1);
    let mut out1 = [0.0];
    op1.apply(&[-4.0], &mut out1).unwrap();
    assert!((out1[0] + 10.0).abs() < 1e-14);
    let mut adj1 = [0.0];
    op1.apply_adjoint(&[3.0], &mut adj1).unwrap();
    assert!((adj1[0] - 7.5).abs() < 1e-14);

    // 2. Unsupported orders (0, 6, 7) rejected
    for bad_order in [0, 6, 7] {
        assert!(
            PolynomialConvolutionOperator::new(&[1.0, 2.0], bad_order, 1, 2, 8, 1 << 16).is_err()
        );
    }

    // 3. N=2, orders=1..=5, truncated output_len=1 and guarded output_len=17
    let inp2 = [0.75, -1.25];
    for orders in 1..=5 {
        for out_len in [1, 2, 5, 17] {
            let mut op =
                PolynomialConvolutionOperator::new(&inp2, orders, 3, out_len, 8, 1 << 20).unwrap();
            let taps: Vec<f64> = (0..orders * 3).map(|i| (i as f64 + 1.0) * 0.1).collect();
            let expected = direct_polynomial_convolution(&inp2, &taps, 3, out_len);
            let mut actual = vec![0.0; out_len];
            op.apply(&taps, &mut actual).unwrap();
            for (a, e) in actual.iter().zip(&expected) {
                assert!((a - e).abs() < 1e-13, "orders={orders} out_len={out_len}");
            }
        }
    }

    // 4. All-zero input signal produces exact zeros in apply & apply_adjoint
    let mut zero_op =
        PolynomialConvolutionOperator::new(&[0.0; 16], 5, 4, 24, 32, 1 << 20).unwrap();
    let mut zero_out = vec![99.0; 24];
    zero_op.apply(&[1.5; 20], &mut zero_out).unwrap();
    assert!(zero_out.iter().all(|&v| v == 0.0));
    let mut zero_adj = vec![99.0; 20];
    zero_op.apply_adjoint(&[2.5; 24], &mut zero_adj).unwrap();
    assert!(zero_adj.iter().all(|&v| v == 0.0));

    // 5. Tiny (1e-12) and huge (1e6) input scales for order 1..=5
    for scale in [1e-12, 1e6] {
        let input: Vec<f64> = (0..11).map(|i| scale * ((i as f64 * 0.7).sin())).collect();
        let mut op = PolynomialConvolutionOperator::new(&input, 5, 3, 13, 16, 1 << 20).unwrap();
        let taps: Vec<f64> = (0..15_i32)
            .map(|i| {
                let ord = i / 3 + 1;
                0.2 / scale.powi(ord)
            })
            .collect();
        let expected = direct_polynomial_convolution(&input, &taps, 3, 13);
        let max_expected = expected
            .iter()
            .fold(0.0_f64, |m, &v| m.max(v.abs()))
            .max(1e-12);
        let mut actual = vec![0.0; 13];
        op.apply(&taps, &mut actual).unwrap();
        for (a, e) in actual.iter().zip(&expected) {
            assert!(
                (a - e).abs() <= 1e-11 * max_expected,
                "scale={scale}: {a} vs {e} (max_expected={max_expected})"
            );
        }
    }

    // 6. Large N >= 4096 odd non-power-of-two length
    let n_large = 4099;
    let support = 17;
    let out_len = n_large + support - 1 + 10;
    let large_input: Vec<f64> = (0..n_large)
        .map(|i| 0.4 * (i as f64 * 0.031).sin())
        .collect();
    let mut large_op = PolynomialConvolutionOperator::new(
        &large_input,
        3,
        support,
        out_len,
        8192,
        32 * 1024 * 1024,
    )
    .unwrap();
    let mut coeffs = vec![0.0; 3 * support];
    coeffs[0] = 0.5;
    coeffs[support + 5] = -0.25;
    coeffs[2 * support + 16] = 0.125;
    let expected = direct_polynomial_convolution(&large_input, &coeffs, support, out_len);
    let mut actual = vec![0.0; out_len];
    large_op.apply(&coeffs, &mut actual).unwrap();
    for (a, e) in actual.iter().zip(&expected) {
        assert!((a - e).abs() < 1e-12);
    }

    // 7. Recovery after error (state is not poisoned)
    let mut bad_out = [42.0; 13];
    let mut recovery_op =
        PolynomialConvolutionOperator::new(&[0.5, -0.5, 0.25], 2, 2, 4, 4, 1 << 20).unwrap();
    assert!(
        recovery_op
            .apply(&[f64::NAN; 4], &mut bad_out[..4])
            .is_err()
    );
    assert_eq!(&bad_out[..4], &[42.0; 4]);
    recovery_op
        .apply(&[1.0, 0.0, 0.0, 0.0], &mut bad_out[..4])
        .unwrap();
    assert!((bad_out[0] - 0.5).abs() < 1e-14);
}

#[test]
fn right_preconditioner_boundary_regimes_and_error_guards() {
    // 1x1 factor with negative diagonal and tiny/huge scales
    for diag in [-1e6, -1e-12, 1e-12, 1e6] {
        let base = DenseOperator::new(2, 1, vec![diag, 2.0 * diag]);
        let mut mapped = UpperTriangularRightOperator::new(base, vec![diag], 1024).unwrap();
        assert_eq!(mapped.rows(), 2);
        assert_eq!(mapped.columns(), 1);
        let mut y = [0.0; 2];
        mapped.apply(&[3.0], &mut y).unwrap();
        assert!((y[0] - 3.0).abs() < 1e-12);
        assert!((y[1] - 6.0).abs() < 1e-12);

        let mut x = [0.0];
        mapped.map_coefficients(&[diag], &mut x).unwrap();
        assert!((x[0] - 1.0).abs() < 1e-12);
    }

    // Reject 0x0 or empty base operator
    struct ZeroColOp;
    impl LeastSquaresOperator for ZeroColOp {
        fn rows(&self) -> usize {
            2
        }
        fn columns(&self) -> usize {
            0
        }
        fn apply(&mut self, _: &[f64], _: &mut [f64]) -> Result<(), String> {
            Ok(())
        }
        fn apply_adjoint(&mut self, _: &[f64], _: &mut [f64]) -> Result<(), String> {
            Ok(())
        }
    }
    assert!(UpperTriangularRightOperator::new(ZeroColOp, vec![], 1024).is_err());

    // Reject -0.0 diagonal (singular) while allowing -0.0 below diagonal
    let base = DenseOperator::new(2, 2, vec![1.0, 0.0, 0.0, 1.0]);
    assert!(UpperTriangularRightOperator::new(base, vec![1.0, 2.0, 0.0, -0.0], 1024).is_err());
    let base2 = DenseOperator::new(2, 2, vec![1.0, 0.0, 0.0, 1.0]);
    assert!(UpperTriangularRightOperator::new(base2, vec![1.0, 2.0, -0.0, 3.0], 1024).is_ok());

    // Overflow in triangular back-substitution preserves caller output
    let base3 = DenseOperator::new(2, 2, vec![1.0, 0.0, 0.0, 1.0]);
    let mut tiny_diag =
        UpperTriangularRightOperator::new(base3, vec![1e-300, 1.0, 0.0, 1e-300], 1024).unwrap();
    let mut out = [7.0, 8.0];
    assert!(tiny_diag.map_coefficients(&[1.0, 1e100], &mut out).is_err());
    assert_eq!(out, [7.0, 8.0]);
    assert!(tiny_diag.apply_adjoint(&[1.0, 1e100], &mut out).is_err());
    assert_eq!(out, [7.0, 8.0]);
}

#[test]
fn prepare_parallel_hammerstein_design_boundary_regimes() {
    // 1. Minimal rows == columns boundary: 5 records, input_len=1, support=1, guard=1 => rows=10 >= cols=5
    // And 1 record, input_len=1, support=1, guard=4 => rows=5 == cols=5 (exact equality accepted; rank deficient)
    let single = [0.5];
    let single_ref = [TrainingInputReference {
        samples: &single,
        sample_rate_hz: 48_000,
    }];
    let eq_opts = ParallelHammersteinFitOptions {
        sample_rate_hz: 48_000,
        support_samples: 1,
        guard_samples: 4,
    };
    let eq_design = prepare_parallel_hammerstein_design(&single_ref, eq_opts, || false).unwrap();
    let dummy_cap = vec![0.0; 1 + 1 - 1 + 4];
    let eq_outcome = fit_parallel_hammerstein_reusing_design(
        &eq_design,
        &[CapturedTrainingOutput {
            samples: &dummy_cap,
            sample_rate_hz: 48_000,
        }],
        &[HeldOutRecord {
            reference: &single,
            reference_sample_rate_hz: 48_000,
            capture: &dummy_cap,
            capture_sample_rate_hz: 48_000,
        }],
        || false,
    )
    .unwrap();
    let ParallelHammersteinOutcome::Unavailable(eq_unavail) = eq_outcome else {
        panic!("expected Unavailable for rank-deficient rows==cols=5");
    };
    assert_eq!(eq_unavail.diagnostics.design.rows, 5);
    assert_eq!(eq_unavail.diagnostics.design.columns, 5);
    assert_eq!(
        eq_unavail.diagnostics.design.status,
        DesignNumericalStatus::EstimatedRankDeficient
    );
    assert_eq!(
        eq_unavail.reason,
        FitUnavailableReason::DesignRankEstimateInsufficient
    );

    // rows == columns - 1 => rejected
    let under_opts = ParallelHammersteinFitOptions {
        sample_rate_hz: 48_000,
        support_samples: 1,
        guard_samples: 3,
    };
    assert!(prepare_parallel_hammerstein_design(&single_ref, under_opts, || false).is_err());

    // 2. All-zero reference rejected (zero numerical scale)
    let zeros = [0.0; 16];
    let zero_ref = [TrainingInputReference {
        samples: &zeros,
        sample_rate_hz: 48_000,
    }];
    assert!(
        prepare_parallel_hammerstein_design(
            &zero_ref,
            ParallelHammersteinFitOptions {
                sample_rate_hz: 48_000,
                support_samples: 1,
                guard_samples: 1,
            },
            || false
        )
        .is_err()
    );

    // 3. Scale regimes: tiny 1e-12 succeeds (order 5 = 1e-60 > MIN_POSITIVE), subnormal 1e-70 rejected, huge 1e6 succeeds, 1e65 overflows
    let base_wave: Vec<f64> = (0..64)
        .map(|i| 0.51 * (0.19 * i as f64).sin() + 0.37 * (0.41 * i as f64).cos())
        .collect();
    for scale in [1e-12, 1e6] {
        let scaled: Vec<f64> = base_wave.iter().map(|&x| x * scale).collect();
        let refs = [TrainingInputReference {
            samples: &scaled,
            sample_rate_hz: 48_000,
        }];
        let design = prepare_parallel_hammerstein_design(
            &refs,
            ParallelHammersteinFitOptions {
                sample_rate_hz: 48_000,
                support_samples: 2,
                guard_samples: 4,
            },
            || false,
        )
        .unwrap();
        let est = design.resource_estimate();
        assert!(est.preflight_peak_bytes <= PARALLEL_HAMMERSTEIN_MAX_WORKING_BYTES);
        assert!(est.preflight_peak_bytes >= est.reusable_fit_fixed_bytes);
        assert!(est.qr_phase_bytes > est.design_matrix_bytes);
        assert!(est.svd_phase_bytes > est.triangular_factor_bytes);
        let out_len = scaled.len() + 2 - 1 + 4;
        let cap: Vec<f64> = (0..out_len).map(|i| ((i + 1) as f64).sin()).collect();
        let outcome = fit_parallel_hammerstein_reusing_design(
            &design,
            &[CapturedTrainingOutput {
                samples: &cap,
                sample_rate_hz: 48_000,
            }],
            &[HeldOutRecord {
                reference: &scaled,
                reference_sample_rate_hz: 48_000,
                capture: &cap,
                capture_sample_rate_hz: 48_000,
            }],
            || false,
        )
        .unwrap();
        let design_diag = match &outcome {
            ParallelHammersteinOutcome::NumericalOnly(c) => &c.diagnostics.design,
            ParallelHammersteinOutcome::Unavailable(u) => &u.diagnostics.design,
        };
        assert_eq!(
            design_diag.status,
            DesignNumericalStatus::EstimateWithinLimits,
            "scale={scale}: {design_diag:?}"
        );
        assert_eq!(
            design_diag.finite_design_qualification,
            QualificationStatus::NotCertified
        );
    }

    let underflow_wave: Vec<f64> = base_wave.iter().map(|&x| x * 1e-70).collect();
    assert!(
        prepare_parallel_hammerstein_design(
            &[TrainingInputReference {
                samples: &underflow_wave,
                sample_rate_hz: 48_000
            }],
            ParallelHammersteinFitOptions {
                sample_rate_hz: 48_000,
                support_samples: 2,
                guard_samples: 4,
            },
            || false
        )
        .is_err()
    );

    let overflow_wave: Vec<f64> = base_wave.iter().map(|&x| x * 1e65).collect();
    assert!(
        prepare_parallel_hammerstein_design(
            &[TrainingInputReference {
                samples: &overflow_wave,
                sample_rate_hz: 48_000
            }],
            ParallelHammersteinFitOptions {
                sample_rate_hz: 48_000,
                support_samples: 2,
                guard_samples: 4,
            },
            || false
        )
        .is_err()
    );

    // 4. Collinear / rank-deficient polynomial columns: +/- 1.0 square wave makes x = x^3 = x^5 and x^2 = x^4 = 1
    let binary_wave: Vec<f64> = (0..64)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let binary_design = prepare_parallel_hammerstein_design(
        &[TrainingInputReference {
            samples: &binary_wave,
            sample_rate_hz: 48_000,
        }],
        ParallelHammersteinFitOptions {
            sample_rate_hz: 48_000,
            support_samples: 2,
            guard_samples: 4,
        },
        || false,
    )
    .unwrap();
    let binary_cap = vec![0.0; binary_wave.len() + 2 - 1 + 4];
    let binary_outcome = fit_parallel_hammerstein_reusing_design(
        &binary_design,
        &[CapturedTrainingOutput {
            samples: &binary_cap,
            sample_rate_hz: 48_000,
        }],
        &[HeldOutRecord {
            reference: &binary_wave,
            reference_sample_rate_hz: 48_000,
            capture: &binary_cap,
            capture_sample_rate_hz: 48_000,
        }],
        || false,
    )
    .unwrap();
    let ParallelHammersteinOutcome::Unavailable(binary_unavail) = binary_outcome else {
        panic!("expected Unavailable for collinear +/-1 binary wave");
    };
    assert_eq!(
        binary_unavail.diagnostics.design.status,
        DesignNumericalStatus::EstimatedRankDeficient
    );
    assert!(
        binary_unavail.diagnostics.design.estimated_rank.unwrap()
            < binary_unavail.diagnostics.design.columns
    );
}

// ---------------------------------------------------------------------------
// Gate 3: proptest! & Randomized Differential Properties
// ---------------------------------------------------------------------------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_polynomial_convolution_matches_direct_and_exact_adjoint(
        input in prop::collection::vec(-1.25f64..1.25, 1..=48),
        orders in 1usize..=5,
        support in 1usize..=13,
        out_mode in 0usize..=3,
        seed in 0u64..100_000,
    ) {
        let full_len = input.len() + support - 1;
        let output_len = match out_mode {
            0 => 1,
            1 => (full_len / 2).max(1),
            2 => full_len,
            _ => full_len + 17,
        };
        let fft_len = full_len.next_power_of_two();
        let mut op = PolynomialConvolutionOperator::new(
            &input,
            orders,
            support,
            output_len,
            fft_len,
            16 * 1024 * 1024,
        ).unwrap();
        prop_assert_eq!(op.coefficient_len(), orders * support);
        prop_assert_eq!(op.output_len(), output_len);
        prop_assert!(op.buffer_bytes() <= 16 * 1024 * 1024);

        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next_f64 = || -> f64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
        };
        let x1: Vec<f64> = (0..op.coefficient_len()).map(|_| next_f64()).collect();
        let x2: Vec<f64> = (0..op.coefficient_len()).map(|_| next_f64()).collect();
        let y: Vec<f64> = (0..output_len).map(|_| next_f64()).collect();

        // Forward vs direct causal polynomial convolution
        let mut ax = vec![0.0; output_len];
        op.apply(&x1, &mut ax).unwrap();
        let direct = direct_polynomial_convolution(&input, &x1, support, output_len);
        for (a, d) in ax.iter().zip(&direct) {
            prop_assert!((a - d).abs() <= 1e-11 * d.abs().max(1.0));
        }

        // Exact dot-product adjointness: <Ax, y> == <x, A^T y>
        let mut aty = vec![0.0; op.coefficient_len()];
        op.apply_adjoint(&y, &mut aty).unwrap();
        let lhs: f64 = ax.iter().zip(&y).map(|(a, b)| a * b).sum();
        let rhs: f64 = x1.iter().zip(&aty).map(|(a, b)| a * b).sum();
        let dot_scale = lhs.abs().max(rhs.abs()).max(1.0);
        prop_assert!((lhs - rhs).abs() <= 1e-11 * dot_scale, "lhs={lhs} rhs={rhs}");

        // Linearity: A(2.5*x1 - 1.3*x2) == 2.5*A(x1) - 1.3*A(x2)
        let mut ax2 = vec![0.0; output_len];
        op.apply(&x2, &mut ax2).unwrap();
        let lin_in: Vec<f64> = x1.iter().zip(&x2).map(|(&a, &b)| 2.5 * a - 1.3 * b).collect();
        let mut lin_out = vec![0.0; output_len];
        op.apply(&lin_in, &mut lin_out).unwrap();
        for i in 0..output_len {
            let exp = 2.5 * ax[i] - 1.3 * ax2[i];
            prop_assert!((lin_out[i] - exp).abs() <= 1e-11 * exp.abs().max(1.0));
        }
    }

    #[test]
    fn prop_upper_triangular_right_operator_adjoint_and_solve_roundtrip(
        rows in 1usize..=16,
        cols in 1usize..=8,
        seed in 0u64..100_000,
    ) {
        let mut state = seed.wrapping_add(1);
        let mut next_f64 = || -> f64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
        };
        let mat_data: Vec<f64> = (0..rows * cols).map(|_| next_f64()).collect();
        let base = DenseOperator::new(rows, cols, mat_data);

        // Well-conditioned upper triangular factor R with signed diagonals in [0.5, 2.5]
        let mut factor = vec![0.0; cols * cols];
        for r in 0..cols {
            let sign = if next_f64() >= 0.0 { 1.0 } else { -1.0 };
            factor[r * cols + r] = sign * (0.5 + 2.0 * next_f64().abs());
            for c in (r + 1)..cols {
                factor[r * cols + c] = 0.35 * next_f64();
            }
        }
        let max_bytes = (cols * cols + 2 * cols) * std::mem::size_of::<f64>();
        let mut mapped = UpperTriangularRightOperator::new(base, factor.clone(), max_bytes).unwrap();
        prop_assert_eq!(mapped.buffer_bytes(), max_bytes);

        let g: Vec<f64> = (0..cols).map(|_| next_f64()).collect();
        let y: Vec<f64> = (0..rows).map(|_| next_f64()).collect();
        let mut bg = vec![0.0; rows];
        let mut bty = vec![0.0; cols];
        mapped.apply(&g, &mut bg).unwrap();
        mapped.apply_adjoint(&y, &mut bty).unwrap();

        let lhs: f64 = bg.iter().zip(&y).map(|(a, b)| a * b).sum();
        let rhs: f64 = g.iter().zip(&bty).map(|(a, b)| a * b).sum();
        prop_assert!((lhs - rhs).abs() <= 1e-12 * lhs.abs().max(rhs.abs()).max(1.0));

        // Verify R * map_coefficients(g) == g
        let mut x = vec![0.0; cols];
        mapped.map_coefficients(&g, &mut x).unwrap();
        for r in 0..cols {
            let reconstructed: f64 = (0..cols).map(|c| factor[r * cols + c] * x[c]).sum();
            prop_assert!((reconstructed - g[r]).abs() <= 1e-13 * g[r].abs().max(1.0));
        }
    }

    #[test]
    fn prop_lsqr_matches_dense_normal_equations_and_minimum_norm_svd(
        rows in 2usize..=18,
        cols in 1usize..=10,
        scale in prop_oneof![Just(1e-6), Just(1.0), Just(1e4)],
        seed in 0u64..100_000,
    ) {
        let mut state = seed.wrapping_add(0x517c_c1b7_2722_0a95);
        let mut next_f64 = || -> f64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
        };

        // Construct A well-conditioned: when rows >= cols, add diagonal boost so A^T A is SPD;
        // when rows < cols, add diagonal boost on first `rows` columns so A A^T is SPD.
        let mut a_row_major = vec![0.0; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let mut v = 0.2 * next_f64();
                if r == c {
                    v += if next_f64() >= 0.0 { 2.0 } else { -2.0 };
                }
                a_row_major[r * cols + c] = v * scale;
            }
        }
        let b: Vec<f64> = (0..rows).map(|_| next_f64() * scale).collect();

        let mut op = DenseOperator::new(rows, cols, a_row_major.clone());
        let res = solve_lsqr(&mut op, &b, default_lsqr_options(), || false).unwrap();
        prop_assert!(matches!(
            res.stop,
            LsqrStop::ResidualTolerance | LsqrStop::NormalResidualTolerance
        ));

        let a_mat = DMatrix::from_row_slice(rows, cols, &a_row_major);
        let b_vec = DVector::from_column_slice(&b);
        let x_lsqr = DVector::from_column_slice(&res.solution);

        if rows >= cols {
            // Overdetermined / square: solve dense normal equations (A^T A) x = A^T b
            let ata = a_mat.transpose() * &a_mat;
            let atb = a_mat.transpose() * &b_vec;
            let x_normal = ata.cholesky().unwrap().solve(&atb);
            let diff = (&x_lsqr - &x_normal).norm();
            let norm_ref = x_normal.norm().max(1.0);
            prop_assert!(diff <= 1e-9 * norm_ref, "diff={diff} ref={norm_ref}");
        } else {
            // Underdetermined: minimum-norm solution x = A^T (A A^T)^{-1} b
            let aat = &a_mat * a_mat.transpose();
            let y = aat.cholesky().unwrap().solve(&b_vec);
            let x_min_norm = a_mat.transpose() * y;
            let diff = (&x_lsqr - &x_min_norm).norm();
            let norm_ref = x_min_norm.norm().max(1.0);
            prop_assert!(diff <= 1e-9 * norm_ref, "underdetermined diff={diff} ref={norm_ref}");
        }

        // Verify actual residual & normal residual norms match direct matrix evaluation
        let r_exact = &b_vec - &a_mat * &x_lsqr;
        let nr_exact = a_mat.transpose() * &r_exact;
        prop_assert!((res.residual_norm - r_exact.norm()).abs() <= 1e-11 * scale.max(1.0));
        prop_assert!(
            (res.normal_residual_norm.unwrap() - nr_exact.norm()).abs()
                <= 1e-10 * scale * scale.max(1.0)
        );
    }

    #[test]
    fn prop_lsqr_rank_deficient_matches_svd_pseudoinverse(
        rows in 3usize..=14,
        cols in 2usize..=8,
        seed in 0u64..10_000,
    ) {
        // Build an exact rank-deficient matrix A = U * V^T of rank k < min(rows, cols)
        let rank = (rows.min(cols) / 2).max(1);
        let mut state = seed.wrapping_add(0x243F_6A88_85A3_08D3);
        let mut next_f64 = || -> f64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
        };
        let u = DMatrix::from_fn(rows, rank, |r, c| if r == c { 1.5 + next_f64().abs() } else { 0.3 * next_f64() });
        let vt = DMatrix::from_fn(rank, cols, |r, c| if r == c { 1.5 + next_f64().abs() } else { 0.3 * next_f64() });
        let a_mat = &u * &vt;
        let mut a_row_major = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                a_row_major.push(a_mat[(r, c)]);
            }
        }
        let b: Vec<f64> = (0..rows).map(|_| next_f64()).collect();
        let b_vec = DVector::from_column_slice(&b);

        let mut op = DenseOperator::new(rows, cols, a_row_major);
        let res = solve_lsqr(&mut op, &b, default_lsqr_options(), || false).unwrap();
        prop_assert!(matches!(
            res.stop,
            LsqrStop::ResidualTolerance | LsqrStop::NormalResidualTolerance
        ));

        // Exact minimum-norm LS solution for A = U * V^T (full-rank U, V):
        // x_pinv = V * (V^T V)^{-1} * (U^T U)^{-1} * U^T * b
        let v = vt.transpose();
        let utu = u.transpose() * &u;
        let vtv = v.transpose() * &v;
        let utb = u.transpose() * &b_vec;
        let z = utu.cholesky().unwrap().solve(&utb);
        let w = vtv.cholesky().unwrap().solve(&z);
        let x_pinv = &v * w;
        let x_lsqr = DVector::from_column_slice(&res.solution);
        let diff = (&x_lsqr - &x_pinv).norm();
        prop_assert!(
            diff <= 1e-10 * x_pinv.norm().max(1.0),
            "pinv diff={diff}, stop={:?}, iters={}",
            res.stop,
            res.iterations
        );
        let normal_res = (a_mat.transpose() * (&b_vec - &a_mat * &x_lsqr)).norm();
        prop_assert!(normal_res <= 1e-11);
    }

    #[test]
    fn prop_prepare_parallel_hammerstein_design_and_resource_estimate(
        records in 1usize..=4,
        input_samples in 16usize..=48,
        support_samples in 1usize..=3,
        guard_samples in 1usize..=8,
        seed in 0u64..10_000,
    ) {
        let mut state = seed.wrapping_add(7);
        let mut next_f64 = || -> f64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) * 1.6 - 0.8
        };
        let buffers: Vec<Vec<f64>> = (0..records)
            .map(|_| (0..input_samples).map(|_| next_f64()).collect())
            .collect();
        let refs: Vec<TrainingInputReference<'_>> = buffers
            .iter()
            .map(|samples| TrainingInputReference {
                samples,
                sample_rate_hz: 48_000,
            })
            .collect();
        let opts = ParallelHammersteinFitOptions {
            sample_rate_hz: 48_000,
            support_samples,
            guard_samples,
        };
        let prepared = prepare_parallel_hammerstein_design(&refs, opts, || false).unwrap();
        let est = prepared.resource_estimate();

        let out_len = input_samples + support_samples - 1 + guard_samples;
        let expected_rows = out_len * records;
        let expected_cols = 5 * support_samples;
        prop_assert_eq!(est.design_matrix_bytes, expected_rows * expected_cols * 8);
        prop_assert_eq!(est.triangular_factor_bytes, expected_cols * expected_cols * 8);
        prop_assert!(est.prepared_factor_capacity_bytes >= est.triangular_factor_bytes);
        prop_assert!(est.preflight_peak_bytes >= est.reusable_fit_fixed_bytes);
        prop_assert!(est.preflight_peak_bytes <= est.working_set_limit_bytes);

        // Hash determinism & design diagnostics via reusing design
        let prepared_again = prepare_parallel_hammerstein_design(&refs, opts, || false).unwrap();
        prop_assert_eq!(prepared.resource_estimate(), prepared_again.resource_estimate());
        let cap: Vec<f64> = (0..out_len).map(|i| ((i + 1) as f64 * 0.1).sin()).collect();
        let train_caps: Vec<_> = (0..records)
            .map(|_| CapturedTrainingOutput {
                samples: &cap,
                sample_rate_hz: 48_000,
            })
            .collect();
        let held = [HeldOutRecord {
            reference: &buffers[0],
            reference_sample_rate_hz: 48_000,
            capture: &cap,
            capture_sample_rate_hz: 48_000,
        }];
        let o1 = fit_parallel_hammerstein_reusing_design(&prepared, &train_caps, &held, || false).unwrap();
        let o2 = fit_parallel_hammerstein_reusing_design(&prepared_again, &train_caps, &held, || false).unwrap();
        let d1 = match &o1 {
            ParallelHammersteinOutcome::NumericalOnly(c) => &c.diagnostics.design,
            ParallelHammersteinOutcome::Unavailable(u) => &u.diagnostics.design,
        };
        let d2 = match &o2 {
            ParallelHammersteinOutcome::NumericalOnly(c) => &c.diagnostics.design,
            ParallelHammersteinOutcome::Unavailable(u) => &u.diagnostics.design,
        };
        prop_assert_eq!(d1.rows, expected_rows);
        prop_assert_eq!(d1.columns, expected_cols);
        prop_assert_eq!(d1.status, DesignNumericalStatus::EstimateWithinLimits);
        prop_assert_eq!(&d1.input_design_sha256, &d2.input_design_sha256);
    }
}

#[test]
fn prepare_design_and_lsqr_right_preconditioned_end_to_end_consistency() {
    // Verify that `prepare_parallel_hammerstein_design` + `fit_parallel_hammerstein_reusing_design`
    // recovers a randomized 5th-order finite Hammerstein system accurately.
    let mut state = 0x1234_5678_9abc_def0_u64;
    let mut next_f64 = || -> f64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64) * 1.4 - 0.7
    };
    let input_len = 80;
    let support = 4;
    let guard = 8;
    let out_len = input_len + support - 1 + guard;

    let train_inputs: Vec<Vec<f64>> = (0..3)
        .map(|_| (0..input_len).map(|_| next_f64()).collect())
        .collect();
    let train_refs: Vec<TrainingInputReference<'_>> = train_inputs
        .iter()
        .map(|s| TrainingInputReference {
            samples: s,
            sample_rate_hz: 48_000,
        })
        .collect();
    let opts = ParallelHammersteinFitOptions {
        sample_rate_hz: 48_000,
        support_samples: support,
        guard_samples: guard,
    };
    let prepared = prepare_parallel_hammerstein_design(&train_refs, opts, || false).unwrap();
    assert!(
        prepared.resource_estimate().preflight_peak_bytes <= PARALLEL_HAMMERSTEIN_MAX_WORKING_BYTES
    );
    let true_taps: Vec<f64> = (0..5 * support).map(|_| 0.25 * next_f64()).collect();
    let train_outputs: Vec<Vec<f64>> = train_inputs
        .iter()
        .map(|inp| direct_polynomial_convolution(inp, &true_taps, support, out_len))
        .collect();
    let train_captures: Vec<_> = train_outputs
        .iter()
        .map(
            |s| math_audio_dsp::analysis::parallel_hammerstein::CapturedTrainingOutput {
                samples: s,
                sample_rate_hz: 48_000,
            },
        )
        .collect();
    let held_in: Vec<f64> = (0..input_len).map(|_| next_f64()).collect();
    let held_out = direct_polynomial_convolution(&held_in, &true_taps, support, out_len);
    let held = [
        math_audio_dsp::analysis::parallel_hammerstein::HeldOutRecord {
            reference: &held_in,
            reference_sample_rate_hz: 48_000,
            capture: &held_out,
            capture_sample_rate_hz: 48_000,
        },
    ];
    let outcome =
        math_audio_dsp::analysis::parallel_hammerstein::fit_parallel_hammerstein_reusing_design(
            &prepared,
            &train_captures,
            &held,
            || false,
        )
        .unwrap();
    let ParallelHammersteinOutcome::NumericalOnly(cand) = outcome else {
        panic!("expected NumericalOnly, got {outcome:#?}");
    };
    for (got, exp) in cand.taps_order_major.iter().zip(&true_taps) {
        assert!((got - exp).abs() < 1e-9, "got={got} exp={exp}");
    }
}
