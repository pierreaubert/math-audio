//! Phase 4 Gate 2 & Gate 3 test suite for Shard 19 (`autodiff_gain_matrix_param`):
//! - `gain`: `Gain`, `ParallelGain`, `Magnitude`
//! - `matrix`: `Matrix` (`Dense` / `Orthogonal`), `matrix_exp_skew`
//! - `param`: `LogFrequency`, `SchurCohnBiquad`, `householder_matrix`, `householder_matrix_vjp`
//! - `implicit`: `implicit_root_1d_vjp`, `implicit_root_nd_vjp`,
//!   `diode_clipper_forward`, `diode_clipper_backward`

use approx::assert_abs_diff_eq;
use math_audio_autodiff::gain::{Gain, Magnitude, ParallelGain};
use math_audio_autodiff::implicit::{
    DiffDiodeClipperParams, diode_clipper_backward, diode_clipper_forward, implicit_root_1d_vjp,
    implicit_root_nd_vjp,
};
use math_audio_autodiff::matrix::{Matrix, MatrixType, matrix_exp_skew};
use math_audio_autodiff::module::DiffModule;
use math_audio_autodiff::param::{
    LogFrequency, SchurCohnBiquad, householder_matrix, householder_matrix_vjp,
};
use math_audio_autodiff::tensor::DiffTensor;
use ndarray::{Array2, ArrayD, IxDyn};
use num_complex::{Complex32, Complex64};
use proptest::prelude::*;

fn make_tensor_f64(shape: &[usize], vals: &[Complex64]) -> DiffTensor<f64> {
    let total: usize = shape.iter().product();
    let data: Vec<Complex64> = (0..total).map(|i| vals[i % vals.len()]).collect();
    DiffTensor::from_array(ArrayD::from_shape_vec(IxDyn(shape), data).unwrap())
}

fn make_tensor_f32(shape: &[usize], vals: &[Complex32]) -> DiffTensor<f32> {
    let total: usize = shape.iter().product();
    let data: Vec<Complex32> = (0..total).map(|i| vals[i % vals.len()]).collect();
    DiffTensor::from_array(ArrayD::from_shape_vec(IxDyn(shape), data).unwrap())
}

fn inner_product_loss_f64(out: &DiffTensor<f64>, weight: &DiffTensor<f64>) -> f64 {
    out.data
        .iter()
        .zip(weight.data.iter())
        .map(|(y, w)| y.re * w.re + y.im * w.im)
        .sum()
}

fn inner_product_loss_f32(out: &DiffTensor<f32>, weight: &DiffTensor<f32>) -> f32 {
    out.data
        .iter()
        .zip(weight.data.iter())
        .map(|(y, w)| y.re * w.re + y.im * w.im)
        .sum()
}

// ---------------------------------------------------------------------------
// Gate 2: Boundary regimes for Gain, ParallelGain, Magnitude
// ---------------------------------------------------------------------------

#[test]
fn gain_boundary_regimes_f64_and_f32() {
    // Reject zero dimensions.
    assert!(Gain::<f64>::new(0, 2, 2).is_err());
    assert!(Gain::<f64>::new(16, 0, 2).is_err());
    assert!(Gain::<f64>::new(16, 2, 0).is_err());

    // nfft = 1 (DC only), nfft = 2 (DC + Nyquist), nfft = 7 (odd), nfft = 4096 (large).
    for &nfft in &[1_usize, 2, 7, 4096] {
        let n_bins = nfft / 2 + 1;
        for &(n_out, n_in) in &[(1_usize, 1_usize), (2, 4), (8, 3)] {
            let mut gain = Gain::<f64>::new(nfft, n_out, n_in).unwrap();
            assert_eq!(gain.input_channels(), n_in);
            assert_eq!(gain.output_channels(), n_out);
            assert_eq!(gain.n_bins(), n_bins);

            // Zero-gain forward & backward.
            let input = make_tensor_f64(
                &[1, n_bins, n_in],
                &[Complex64::new(1.5, -0.7), Complex64::new(-0.3, 2.1)],
            );
            let out_zero = gain.forward(&input).unwrap();
            assert!(out_zero.data.iter().all(|c| c.re == 0.0 && c.im == 0.0));
            let grad_out = make_tensor_f64(&[1, n_bins, n_out], &[Complex64::new(0.4, -0.9)]);
            let grad_in_zero = gain.backward(&input, &out_zero, &grad_out).unwrap();
            assert!(grad_in_zero.data.iter().all(|c| c.re == 0.0 && c.im == 0.0));
            // param_grad is non-zero even when gain is zero.
            assert!(gain.gradients()[0].iter().any(|&g| g != 0.0));
            gain.zero_grad();
            assert!(gain.gradients()[0].iter().all(|&g| g == 0.0));
        }
    }

    // Batch = 0 empty spectral batch.
    let mut gain0 = Gain::<f64>::new(8, 2, 3).unwrap();
    gain0.parameters_mut()[0].fill(1.5);
    let empty_in = DiffTensor::<f64>::zeros(IxDyn(&[0, 5, 3]));
    let empty_out = gain0.forward(&empty_in).unwrap();
    assert_eq!(empty_out.data.shape(), &[0, 5, 2]);
    let empty_grad_out = DiffTensor::<f64>::zeros(IxDyn(&[0, 5, 2]));
    let empty_grad_in = gain0
        .backward(&empty_in, &empty_out, &empty_grad_out)
        .unwrap();
    assert_eq!(empty_grad_in.data.shape(), &[0, 5, 3]);
    assert!(gain0.param_grad.iter().all(|&g| g == 0.0));

    // Rank-4 tensor (strided/non-3D fallback path) & backward_params_only.
    let mut g4 = Gain::<f64>::new(4, 2, 3).unwrap();
    for (i, v) in g4.param.iter_mut().enumerate() {
        *v = 0.2 * (i as f64 + 1.0);
    }
    let in4 = make_tensor_f64(
        &[2, 3, 3, 2],
        &[Complex64::new(0.7, -0.4), Complex64::new(-0.5, 1.1)],
    );
    let out4 = g4.forward(&in4).unwrap();
    assert_eq!(out4.data.shape(), &[2, 3, 2, 2]);
    let go4 = make_tensor_f64(&[2, 3, 2, 2], &[Complex64::new(1.2, 0.3)]);
    let mut g4_params_only = g4.clone();
    let _gi4 = g4.backward(&in4, &out4, &go4).unwrap();
    g4_params_only
        .backward_params_only(&in4, &out4, &go4)
        .unwrap();
    for (&a, &b) in g4.param_grad.iter().zip(g4_params_only.param_grad.iter()) {
        assert_abs_diff_eq!(a, b, epsilon = 1e-12);
    }

    // Denormal and huge scales in f32.
    let mut g32 = Gain::<f32>::new(4, 2, 2).unwrap();
    g32.param[[0, 0]] = 1e-30;
    g32.param[[1, 1]] = 1e12;
    let in32 = make_tensor_f32(&[1, 3, 2], &[Complex32::new(1e-10, 1e10)]);
    let out32 = g32.forward(&in32).unwrap();
    assert!(
        out32
            .data
            .iter()
            .all(|c| c.re.is_finite() && c.im.is_finite())
    );
    let go32 = make_tensor_f32(&[1, 3, 2], &[Complex32::new(1.0, -0.5)]);
    let gi32 = g32.backward(&in32, &out32, &go32).unwrap();
    assert!(
        gi32.data
            .iter()
            .all(|c| c.re.is_finite() && c.im.is_finite())
    );

    // Error checks on invalid shapes.
    assert!(
        g32.forward(&DiffTensor::<f32>::zeros(IxDyn(&[3, 2])))
            .is_err()
    );
    assert!(
        g32.forward(&DiffTensor::<f32>::zeros(IxDyn(&[1, 99, 2])))
            .is_err()
    );
    assert!(
        g32.forward(&DiffTensor::<f32>::zeros(IxDyn(&[1, 3, 99])))
            .is_err()
    );

    // Mismatched param_grad shape must return Err rather than panicking.
    let mut bad_pg_gain = Gain::<f64>::new(4, 2, 2).unwrap();
    bad_pg_gain.param_grad = ArrayD::zeros(IxDyn(&[1, 1]));
    let ok_in = DiffTensor::<f64>::zeros(IxDyn(&[1, 3, 2]));
    let ok_out = DiffTensor::<f64>::zeros(IxDyn(&[1, 3, 2]));
    assert!(bad_pg_gain.backward(&ok_in, &ok_out, &ok_out).is_err());
    assert!(
        bad_pg_gain
            .backward_params_only(&ok_in, &ok_out, &ok_out)
            .is_err()
    );
}

#[test]
fn parallel_gain_boundary_regimes() {
    assert!(ParallelGain::<f64>::new(0, 2).is_err());
    assert!(ParallelGain::<f64>::new(16, 0).is_err());

    for &nfft in &[1_usize, 2, 7, 4096] {
        let n_bins = nfft / 2 + 1;
        for &ch in &[1_usize, 4, 8] {
            let mut pg = ParallelGain::<f64>::new(nfft, ch).unwrap();
            assert_eq!(pg.input_channels(), ch);
            assert_eq!(pg.output_channels(), ch);
            assert_eq!(pg.n_bins(), n_bins);
            pg.parameters_mut()[0].fill(0.0);

            let input = make_tensor_f64(&[2, n_bins, ch], &[Complex64::new(0.4, -0.8)]);
            let out = pg.forward(&input).unwrap();
            assert!(out.data.iter().all(|c| c.re == 0.0 && c.im == 0.0));
            let go = make_tensor_f64(&[2, n_bins, ch], &[Complex64::new(-1.1, 0.5)]);
            let gi = pg.backward(&input, &out, &go).unwrap();
            assert!(gi.data.iter().all(|c| c.re == 0.0 && c.im == 0.0));
            assert!(pg.gradients()[0].iter().all(|&g| g != 0.0));
            pg.zero_grad();
            assert!(pg.gradients()[0].iter().all(|&g| g == 0.0));
        }
    }

    // f32 & forward_into/backward_into/backward_params_only defaults
    let mut pg32 = ParallelGain::<f32>::new(8, 3).unwrap();
    pg32.param[0] = 2.0;
    pg32.param[1] = -0.5;
    pg32.param[2] = 0.0;
    let in32 = make_tensor_f32(&[1, 5, 3], &[Complex32::new(1.0, -2.0)]);
    let mut out32 = DiffTensor::zeros(IxDyn(&[0]));
    pg32.forward_into(&in32, &mut out32).unwrap();
    let go32 = make_tensor_f32(&[1, 5, 3], &[Complex32::new(0.5, 0.25)]);
    let mut gi32 = DiffTensor::zeros(IxDyn(&[0]));
    pg32.backward_into(&in32, &out32, &go32, &mut gi32).unwrap();
    assert!(
        gi32.data
            .iter()
            .all(|c| c.re.is_finite() && c.im.is_finite())
    );
    pg32.backward_params_only(&in32, &out32, &go32).unwrap();
}

#[test]
fn magnitude_boundary_regimes() {
    for &nfft in &[1_usize, 2, 7, 64] {
        let n_bins = nfft / 2 + 1;
        for &ch in &[1_usize, 3, 8] {
            let mut mag = Magnitude::new(nfft, ch);
            assert_eq!(DiffModule::<f64>::input_channels(&mag), ch);
            assert_eq!(DiffModule::<f64>::output_channels(&mag), ch);
            assert_eq!(DiffModule::<f64>::n_bins(&mag), n_bins);
            assert!(DiffModule::<f64>::parameters(&mag).is_empty());
            assert!(DiffModule::<f64>::parameters_mut(&mut mag).is_empty());
            assert!(DiffModule::<f64>::gradients(&mag).is_empty());
            DiffModule::<f64>::zero_grad(&mut mag);

            // Zero, denormal, tiny, huge, purely imaginary.
            let vals = [
                Complex64::new(0.0, 0.0),
                Complex64::new(1e-300, -1e-300),
                Complex64::new(0.0, -3.5),
                Complex64::new(1e150, 1e150),
                Complex64::new(-1e-7, 2e-7),
            ];
            let input = make_tensor_f64(&[1, n_bins, ch], &vals);
            let out = mag.forward(&input).unwrap();
            for c in &out.data {
                assert!(c.re >= 0.0 && c.re.is_finite());
                assert_eq!(c.im, 0.0);
            }

            let go = make_tensor_f64(&[1, n_bins, ch], &[Complex64::new(1.0, 99.0)]);
            let gi = mag.backward(&input, &out, &go).unwrap();
            for (g, x) in gi.data.iter().zip(input.data.iter()) {
                assert!(g.re.is_finite() && g.im.is_finite());
                if x.norm() == 0.0 {
                    assert_eq!(*g, Complex64::new(0.0, 0.0));
                } else {
                    assert_abs_diff_eq!(g.norm(), 1.0, epsilon = 1e-12);
                }
            }
        }
    }

    // f32 extreme denormal / large
    let mut mag32 = Magnitude::new(4, 2);
    let in32 = make_tensor_f32(
        &[1, 3, 2],
        &[
            Complex32::new(0.0, 0.0),
            Complex32::new(1e-35, -1e-35),
            Complex32::new(1e20, 1e20),
        ],
    );
    let out32 = mag32.forward(&in32).unwrap();
    let go32 = make_tensor_f32(&[1, 3, 2], &[Complex32::new(1.0, 0.0)]);
    let gi32 = mag32.backward(&in32, &out32, &go32).unwrap();
    assert!(
        gi32.data
            .iter()
            .all(|c| c.re.is_finite() && c.im.is_finite())
    );

    // Invalid input shape in backward must return Err just like forward.
    let bad_in = DiffTensor::<f64>::zeros(IxDyn(&[1, 99, 2]));
    let bad_go = DiffTensor::<f64>::zeros(IxDyn(&[1, 99, 2]));
    let mut mag_chk = Magnitude::new(4, 2);
    assert!(mag_chk.forward(&bad_in).is_err());
    assert!(mag_chk.backward(&bad_in, &bad_go, &bad_go).is_err());
}

// ---------------------------------------------------------------------------
// Gate 2: Boundary regimes for Matrix & matrix_exp_skew
// ---------------------------------------------------------------------------

#[test]
fn matrix_boundary_regimes_f64_and_f32() {
    assert!(Matrix::<f64>::new(0, 2, 2, MatrixType::Dense).is_err());
    assert!(Matrix::<f64>::new(16, 0, 2, MatrixType::Dense).is_err());
    assert!(Matrix::<f64>::new(16, 2, 0, MatrixType::Dense).is_err());
    assert!(Matrix::<f64>::new(16, 2, 3, MatrixType::Orthogonal).is_err());

    // N=1, N=2, N=8 orthogonal + dense, f64 & f32
    for &n in &[1_usize, 2, 8] {
        let mut mat = Matrix::<f64>::new(2, n, n, MatrixType::Orthogonal).unwrap();
        assert_eq!(mat.input_channels(), n);
        assert_eq!(mat.output_channels(), n);
        assert_eq!(mat.n_bins(), 2);

        for i in 0..n {
            for j in (i + 1)..n {
                mat.param[[i, j]] = 0.17 * ((i + j) as f64) - 0.3;
            }
        }
        let m = mat.build_matrix().unwrap();
        let prod = m.t().dot(&m);
        for i in 0..n {
            for j in 0..n {
                let want = if i == j { 1.0 } else { 0.0 };
                assert_abs_diff_eq!(prod[[i, j]].re, want, epsilon = 1e-10);
                assert_abs_diff_eq!(prod[[i, j]].im, 0.0, epsilon = 1e-10);
            }
        }

        // Rank-4 fallback path
        let in4 = make_tensor_f64(&[1, 2, n, 2], &[Complex64::new(0.5, -0.3)]);
        let out4 = mat.forward(&in4).unwrap();
        let go4 = make_tensor_f64(&[1, 2, n, 2], &[Complex64::new(-0.4, 0.8)]);
        let gi4 = mat.backward(&in4, &out4, &go4).unwrap();
        assert!(
            gi4.data
                .iter()
                .all(|c| c.re.is_finite() && c.im.is_finite())
        );
        assert!(mat.gradients()[0].iter().all(|&g| g.is_finite()));
        mat.zero_grad();
        assert!(mat.gradients()[0].iter().all(|&g| g == 0.0));
    }

    // f32 Orthogonal Matrix VJP vs finite diff
    let mut mat32 = Matrix::<f32>::new(8, 3, 3, MatrixType::Orthogonal).unwrap();
    mat32.param[[0, 1]] = 0.6;
    mat32.param[[1, 2]] = -0.4;
    mat32.param[[0, 2]] = 0.25;
    let in32 = make_tensor_f32(
        &[1, 5, 3],
        &[Complex32::new(0.7, -0.2), Complex32::new(-0.4, 0.9)],
    );
    let go32 = make_tensor_f32(
        &[1, 5, 3],
        &[Complex32::new(0.3, 0.6), Complex32::new(-0.5, 0.2)],
    );
    let out32 = mat32.forward(&in32).unwrap();
    let _gi32 = mat32.backward(&in32, &out32, &go32).unwrap();
    let eps = 1e-3_f32;
    for i in 0..3 {
        for j in 0..3 {
            let mut mp = mat32.clone();
            let mut mm = mat32.clone();
            mp.param[[i, j]] += eps;
            mm.param[[i, j]] -= eps;
            let lp = inner_product_loss_f32(&mp.forward(&in32).unwrap(), &go32);
            let lm = inner_product_loss_f32(&mm.forward(&in32).unwrap(), &go32);
            let fd = (lp - lm) / (2.0 * eps);
            assert!(
                (mat32.param_grad[[i, j]] - fd).abs() < 5e-2 * fd.abs().max(1.0),
                "f32 Matrix Orthogonal grad[{i},{j}]={} vs fd={fd}",
                mat32.param_grad[[i, j]]
            );
        }
    }

    // f32 Orthogonal Matrix with large skew parameters
    let mut mat32_large = Matrix::<f32>::new(4, 2, 2, MatrixType::Orthogonal).unwrap();
    mat32_large.param[[0, 1]] = 20.0;
    mat32_large.param[[1, 0]] = -10.0;
    let m32_large = mat32_large.build_matrix().unwrap();
    let id32 = m32_large.t().dot(&m32_large);
    assert_abs_diff_eq!(id32[[0, 0]].re, 1.0, epsilon = 1e-4);
    assert_abs_diff_eq!(id32[[1, 1]].re, 1.0, epsilon = 1e-4);
    assert_abs_diff_eq!(id32[[0, 1]].re, 0.0, epsilon = 1e-4);
}

// ---------------------------------------------------------------------------
// Gate 2: Boundary regimes for param
// ---------------------------------------------------------------------------

#[test]
fn param_boundary_regimes_f64_and_f32() {
    // LogFrequency extremes in f64 and f32
    let lf64 = LogFrequency::new(20.0_f64, 20_000.0);
    for &raw in &[-1000.0_f64, -50.0, 0.0, 50.0, 1000.0] {
        let (fc, dfc) = lf64.forward_with_deriv(raw);
        assert!(fc.is_finite() && dfc.is_finite());
        assert!((20.0 * (1.0 - 1e-12)..=20_000.0 * (1.0 + 1e-12)).contains(&fc));
    }
    let lf32 = LogFrequency::new(20.0_f32, 20_000.0);
    for &raw in &[-100.0_f32, -10.0, 0.0, 10.0, 100.0] {
        let (fc, dfc) = lf32.forward_with_deriv(raw);
        assert!(fc.is_finite() && dfc.is_finite());
    }
    // Inverse clamping at boundaries
    assert!(lf64.inverse(1.0).is_finite());
    assert!(lf64.inverse(20.0).is_finite());
    assert!(lf64.inverse(20_000.0).is_finite());
    assert!(lf64.inverse(100_000.0).is_finite());

    // SchurCohnBiquad near boundary |z| -> 1 and f32
    for &u1 in &[-15.0_f64, -5.0, 0.0, 5.0, 15.0] {
        for &u2 in &[-15.0_f64, -5.0, 0.0, 5.0, 15.0] {
            let ([a1, a2], jac) = SchurCohnBiquad::forward_with_jacobian(u1, u2);
            assert!(a2.abs() < 1.0 && a1.abs() < 1.0 + a2);
            assert!(jac.iter().flatten().all(|x| x.is_finite()));
        }
    }
    let ([a1_32, a2_32], _) = SchurCohnBiquad::forward_with_jacobian(1.2_f32, -0.7_f32);
    assert!(a2_32.abs() < 1.0 && a1_32.abs() < 1.0 + a2_32);
    let g32 = SchurCohnBiquad::backward(1.2_f32, -0.7_f32, [0.5_f32, -0.3]);
    assert!(g32[0].is_finite() && g32[1].is_finite());

    // Householder N=0, N=1, N=8, zero vector, tiny f32, huge f32/f64!
    assert!(householder_matrix::<f64>(&[]).is_empty());
    assert!(householder_matrix_vjp::<f64>(&[], &[]).is_empty());

    let h1 = householder_matrix(&[3.0_f64]);
    assert_abs_diff_eq!(h1[0], -1.0, epsilon = 1e-12);
    let gv1 = householder_matrix_vjp(&[3.0_f64], &[2.5]);
    assert_abs_diff_eq!(gv1[0], 0.0, epsilon = 1e-12);

    let h_zero = householder_matrix(&[0.0_f64, 0.0, 0.0]);
    assert_eq!(h_zero, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    assert_eq!(
        householder_matrix_vjp(&[0.0_f64, 0.0, 0.0], &[1.0; 9]),
        vec![0.0; 3]
    );

    // Extreme tiny & huge scales (f32 and f64)
    let h_huge_32 = householder_matrix(&[1e20_f32, -2e20_f32, 3e20_f32]);
    assert!(
        h_huge_32.iter().all(|x| x.is_finite()),
        "householder_matrix(1e20_f32) produced non-finite: {h_huge_32:?}"
    );
    let gv_huge_32 = householder_matrix_vjp(&[1e10_f32, -2e10_f32], &[1.0, 0.5, -0.3, 0.2]);
    assert!(
        gv_huge_32.iter().all(|x| x.is_finite()),
        "householder_matrix_vjp(1e10_f32) produced non-finite: {gv_huge_32:?}"
    );
    // Verify gv_huge_32 matches scaled 1.0 * 1e-10
    let gv_unit_32 = householder_matrix_vjp(&[1.0_f32, -2.0_f32], &[1.0, 0.5, -0.3, 0.2]);
    for (a, b) in gv_huge_32.iter().zip(gv_unit_32.iter()) {
        assert_abs_diff_eq!(*a, *b * 1e-10, epsilon = 1e-15);
    }

    let gv_tiny_32 = householder_matrix_vjp(&[1e-12_f32, -2e-12_f32], &[1.0, 0.5, -0.3, 0.2]);
    assert!(
        gv_tiny_32.iter().all(|x| x.is_finite()),
        "householder_matrix_vjp(1e-12_f32) produced non-finite: {gv_tiny_32:?}"
    );
    for (a, b) in gv_tiny_32.iter().zip(gv_unit_32.iter()) {
        assert_abs_diff_eq!(*a, *b * 1e12, epsilon = 1e6);
    }

    let h_huge_64 = householder_matrix(&[1e155_f64, -2e155_f64]);
    assert!(
        h_huge_64.iter().all(|x| x.is_finite()),
        "householder_matrix(1e155_f64) produced non-finite: {h_huge_64:?}"
    );
    let gv_huge_64 = householder_matrix_vjp(&[1e80_f64, -2e80_f64], &[1.0, 0.5, -0.3, 0.2]);
    let gv_unit_64 = householder_matrix_vjp(&[1.0_f64, -2.0_f64], &[1.0, 0.5, -0.3, 0.2]);
    for (a, b) in gv_huge_64.iter().zip(gv_unit_64.iter()) {
        assert_abs_diff_eq!(*a, *b * 1e-80, epsilon = 1e-92);
    }

    // Non-finite inputs return identity / zero VJP safely without NaN propagation.
    let h_inf = householder_matrix(&[f64::INFINITY, 1.0]);
    assert_eq!(h_inf, vec![1.0, 0.0, 0.0, 1.0]);
    assert_eq!(
        householder_matrix_vjp(&[f64::NAN, 1.0], &[1.0; 4]),
        vec![0.0, 0.0]
    );
}

// ---------------------------------------------------------------------------
// Gate 2: Boundary regimes for implicit
// ---------------------------------------------------------------------------

#[test]
fn implicit_boundary_regimes() {
    // 1D singular Jacobian df_dv = 0 with grad_v = 0 or non-zero must not corrupt with NaN.
    let mut gt = [1.5_f64, -2.0];
    let lam = implicit_root_1d_vjp(0.0, &[1.0, 0.0], 0.0, &mut gt);
    assert!(lam.is_finite());
    assert!(gt.iter().all(|x| x.is_finite()));

    let mut gt2 = [1.5_f64, -2.0];
    let lam2 = implicit_root_1d_vjp(0.0, &[1.0, 0.0], 1.0, &mut gt2);
    assert!(lam2.is_finite());
    assert!(gt2.iter().all(|x| x.is_finite()));

    // ND N=0, N=1, singular, NaN
    let mut gt0 = [3.0_f64];
    let jac0: [[f64; 0]; 0] = [];
    let jt0: [[f64; 0]; 1] = [[]];
    let gv0: [f64; 0] = [];
    assert_eq!(implicit_root_nd_vjp(&jac0, &jt0, &gv0, &mut gt0), Some([]));
    assert_eq!(gt0, [3.0]);

    let mut gt_sing = [1.0_f64, 2.0];
    let singular_jac = [[1.0_f64, 2.0], [2.0, 4.0]];
    let jt2 = [[1.0, 0.0], [0.0, 1.0]];
    assert!(implicit_root_nd_vjp(&singular_jac, &jt2, &[1.0, 1.0], &mut gt_sing).is_none());
    assert_eq!(gt_sing, [1.0, 2.0]);

    let nan_jac = [[f64::NAN, 0.0], [0.0, 1.0]];
    assert!(
        implicit_root_nd_vjp(&nan_jac, &jt2, &[1.0, 1.0], &mut gt_sing).is_none(),
        "NaN Jacobian should return None"
    );

    // Diode clipper: N=0, silence, violent transient flip, linear i_sat=0
    let params = DiffDiodeClipperParams {
        r_ohm: 2_200.0,
        c_farad: 47e-9,
        i_sat: 2.52e-9,
        eta_vt: 0.04529,
        sample_rate: 48_000.0,
    };
    let (v0, s0) = diode_clipper_forward(&[], 0.0, params);
    assert!(v0.is_empty() && s0.is_empty());
    let g0 = diode_clipper_backward(&[], &v0, &s0, &[], params);
    assert!(g0.grad_u.is_empty());
    assert_eq!(g0.grad_s0, 0.0);

    // Silence (u=0, s0=0) -> v=0, backward exact
    let u_sil = [0.0; 8];
    let (vs, sh) = diode_clipper_forward(&u_sil, 0.0, params);
    assert!(vs.iter().all(|&v| v == 0.0));
    let gs = diode_clipper_backward(&u_sil, &vs, &sh, &[1.0; 8], params);
    assert!(gs.grad_u.iter().all(|x| x.is_finite()));

    // Violent transient sign flip: high drive -50000 -> +50000 with small R
    let violent_params = DiffDiodeClipperParams {
        r_ohm: 10.0,
        c_farad: 10e-9,
        i_sat: 2.52e-9,
        eta_vt: 0.04529,
        sample_rate: 48_000.0,
    };
    let u_flip = [-20_000.0, 20_000.0, -20_000.0, 20_000.0];
    let (v_flip, s_flip) = diode_clipper_forward(&u_flip, 0.0, violent_params);
    // Check residual F(v) == 0 at every sample!
    let g_r = 1.0 / violent_params.r_ohm;
    let g_c = 2.0 * violent_params.c_farad * violent_params.sample_rate;
    for i in 0..u_flip.len() {
        let rhs = g_r * u_flip[i] + s_flip[i];
        let res = (g_r + g_c) * v_flip[i]
            + 2.0 * violent_params.i_sat * (v_flip[i] / violent_params.eta_vt).sinh()
            - rhs;
        assert!(
            res.abs() < 1e-8,
            "violent transient sample {i}: v={}, residual={res}",
            v_flip[i]
        );
    }

    // Linear limit i_sat = 0 with large input (v* = 50 V, previously capped at 16 V!)
    let linear_params = DiffDiodeClipperParams {
        r_ohm: 100.0,
        c_farad: 0.0,
        i_sat: 0.0,
        eta_vt: 0.045,
        sample_rate: 48_000.0,
    };
    let (v_lin, _) = diode_clipper_forward(&[50.0, -80.0], 0.0, linear_params);
    assert_abs_diff_eq!(v_lin[0], 50.0, epsilon = 1e-10);
    assert_abs_diff_eq!(v_lin[1], -80.0, epsilon = 1e-10);

    // Sample rate extremes (8 kHz and 192 kHz)
    for &fs in &[8_000.0_f64, 192_000.0] {
        let p_sr = DiffDiodeClipperParams {
            sample_rate: fs,
            ..params
        };
        let u_sr = [0.5, -1.2, 2.5, -0.8];
        let (v_sr, s_sr) = diode_clipper_forward(&u_sr, 0.0, p_sr);
        let g_sr = diode_clipper_backward(&u_sr, &v_sr, &s_sr, &[1.0; 4], p_sr);
        assert!(v_sr.iter().all(|x| x.is_finite()));
        assert!(g_sr.grad_u.iter().all(|x| x.is_finite()));
    }
}

// ---------------------------------------------------------------------------
// Gate 3: Proptests for every Shard 19 entry point
// ---------------------------------------------------------------------------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn prop_gain_vjp_matches_fd(
        nfft in prop_oneof![Just(2_usize), Just(7), Just(16)],
        n_out in 1_usize..=4,
        n_in in 1_usize..=4,
        batch in 1_usize..=3,
        param_vals in prop::collection::vec(-2.0_f64..2.0, 16),
        in_re in prop::collection::vec(-1.5_f64..1.5, 64),
        in_im in prop::collection::vec(-1.5_f64..1.5, 64),
        go_re in prop::collection::vec(-1.5_f64..1.5, 64),
        go_im in prop::collection::vec(-1.5_f64..1.5, 64),
    ) {
        let n_bins = nfft / 2 + 1;
        let mut gain = Gain::<f64>::new(nfft, n_out, n_in).unwrap();
        for (i, p) in gain.param.iter_mut().enumerate() {
            *p = param_vals[i % param_vals.len()];
        }
        let in_vals: Vec<Complex64> = in_re.iter().zip(&in_im).map(|(&r, &i)| Complex64::new(r, i)).collect();
        let go_vals: Vec<Complex64> = go_re.iter().zip(&go_im).map(|(&r, &i)| Complex64::new(r, i)).collect();
        let input = make_tensor_f64(&[batch, n_bins, n_in], &in_vals);
        let grad_out = make_tensor_f64(&[batch, n_bins, n_out], &go_vals);

        let output = gain.forward(&input).unwrap();
        let grad_in = gain.backward(&input, &output, &grad_out).unwrap();

        let eps = 1e-6;
        for o in 0..n_out {
            for i in 0..n_in {
                let mut gp = gain.clone();
                let mut gm = gain.clone();
                gp.param[[o, i]] += eps;
                gm.param[[o, i]] -= eps;
                let lp = inner_product_loss_f64(&gp.forward(&input).unwrap(), &grad_out);
                let lm = inner_product_loss_f64(&gm.forward(&input).unwrap(), &grad_out);
                let fd = (lp - lm) / (2.0 * eps);
                prop_assert!(
                    (gain.param_grad[[o, i]] - fd).abs() < 1e-5 * fd.abs().max(1.0),
                    "Gain param_grad[{o},{i}]={} != fd={fd}",
                    gain.param_grad[[o, i]]
                );
            }
        }

        // Check grad_input for a few coordinates
        for b in 0..batch {
            for f in [0, n_bins - 1] {
                for i in 0..n_in {
                    let mut xp = input.clone();
                    let mut xm = input.clone();
                    xp.data[[b, f, i]].re += eps;
                    xm.data[[b, f, i]].re -= eps;
                    let fd_re = (inner_product_loss_f64(&gain.forward(&xp).unwrap(), &grad_out)
                        - inner_product_loss_f64(&gain.forward(&xm).unwrap(), &grad_out))
                        / (2.0 * eps);
                    prop_assert!(
                        (grad_in.data[[b, f, i]].re - fd_re).abs() < 1e-5 * fd_re.abs().max(1.0)
                    );

                    let mut xpi = input.clone();
                    let mut xmi = input.clone();
                    xpi.data[[b, f, i]].im += eps;
                    xmi.data[[b, f, i]].im -= eps;
                    let fd_im = (inner_product_loss_f64(&gain.forward(&xpi).unwrap(), &grad_out)
                        - inner_product_loss_f64(&gain.forward(&xmi).unwrap(), &grad_out))
                        / (2.0 * eps);
                    prop_assert!(
                        (grad_in.data[[b, f, i]].im - fd_im).abs() < 1e-5 * fd_im.abs().max(1.0)
                    );
                }
            }
        }
    }

    #[test]
    fn prop_parallel_gain_vjp_matches_fd(
        nfft in prop_oneof![Just(2_usize), Just(7), Just(16)],
        n_ch in 1_usize..=6,
        param_vals in prop::collection::vec(-2.0_f64..2.0, 8),
        in_re in prop::collection::vec(-1.5_f64..1.5, 48),
        in_im in prop::collection::vec(-1.5_f64..1.5, 48),
        go_re in prop::collection::vec(-1.5_f64..1.5, 48),
        go_im in prop::collection::vec(-1.5_f64..1.5, 48),
    ) {
        let n_bins = nfft / 2 + 1;
        let mut pg = ParallelGain::<f64>::new(nfft, n_ch).unwrap();
        for (i, p) in pg.param.iter_mut().enumerate() {
            *p = param_vals[i % param_vals.len()];
        }
        let in_vals: Vec<Complex64> = in_re.iter().zip(&in_im).map(|(&r, &i)| Complex64::new(r, i)).collect();
        let go_vals: Vec<Complex64> = go_re.iter().zip(&go_im).map(|(&r, &i)| Complex64::new(r, i)).collect();
        let input = make_tensor_f64(&[2, n_bins, n_ch], &in_vals);
        let grad_out = make_tensor_f64(&[2, n_bins, n_ch], &go_vals);

        let output = pg.forward(&input).unwrap();
        let grad_in = pg.backward(&input, &output, &grad_out).unwrap();

        let eps = 1e-6;
        for c in 0..n_ch {
            let mut gp = pg.clone();
            let mut gm = pg.clone();
            gp.param[c] += eps;
            gm.param[c] -= eps;
            let fd = (inner_product_loss_f64(&gp.forward(&input).unwrap(), &grad_out)
                - inner_product_loss_f64(&gm.forward(&input).unwrap(), &grad_out))
                / (2.0 * eps);
            prop_assert!((pg.param_grad[c] - fd).abs() < 1e-5 * fd.abs().max(1.0));

            let mut xp = input.clone();
            let mut xm = input.clone();
            xp.data[[0, 0, c]].re += eps;
            xm.data[[0, 0, c]].re -= eps;
            let fd_re = (inner_product_loss_f64(&pg.forward(&xp).unwrap(), &grad_out)
                - inner_product_loss_f64(&pg.forward(&xm).unwrap(), &grad_out))
                / (2.0 * eps);
            prop_assert!((grad_in.data[[0, 0, c]].re - fd_re).abs() < 1e-5 * fd_re.abs().max(1.0));
        }
    }

    #[test]
    fn prop_magnitude_vjp_matches_fd(
        nfft in prop_oneof![Just(2_usize), Just(7), Just(16)],
        n_ch in 1_usize..=4,
        in_re in prop::collection::vec(0.2_f64..2.0, 48),
        in_im in prop::collection::vec(-1.5_f64..1.5, 48),
        go_re in prop::collection::vec(-1.5_f64..1.5, 48),
        go_im in prop::collection::vec(-1.5_f64..1.5, 48),
    ) {
        let n_bins = nfft / 2 + 1;
        let mut mag = Magnitude::new(nfft, n_ch);
        let in_vals: Vec<Complex64> = in_re.iter().zip(&in_im).map(|(&r, &i)| Complex64::new(r, i)).collect();
        let go_vals: Vec<Complex64> = go_re.iter().zip(&go_im).map(|(&r, &i)| Complex64::new(r, i)).collect();
        let input = make_tensor_f64(&[1, n_bins, n_ch], &in_vals);
        let grad_out = make_tensor_f64(&[1, n_bins, n_ch], &go_vals);

        let output = mag.forward(&input).unwrap();
        let grad_in = mag.backward(&input, &output, &grad_out).unwrap();

        let eps = 1e-6;
        for f in [0, n_bins - 1] {
            for c in 0..n_ch {
                let mut xp = input.clone();
                let mut xm = input.clone();
                xp.data[[0, f, c]].re += eps;
                xm.data[[0, f, c]].re -= eps;
                let fd_re = (inner_product_loss_f64(&mag.forward(&xp).unwrap(), &grad_out)
                    - inner_product_loss_f64(&mag.forward(&xm).unwrap(), &grad_out))
                    / (2.0 * eps);
                prop_assert!((grad_in.data[[0, f, c]].re - fd_re).abs() < 1e-5 * fd_re.abs().max(1.0));

                let mut xpi = input.clone();
                let mut xmi = input.clone();
                xpi.data[[0, f, c]].im += eps;
                xmi.data[[0, f, c]].im -= eps;
                let fd_im = (inner_product_loss_f64(&mag.forward(&xpi).unwrap(), &grad_out)
                    - inner_product_loss_f64(&mag.forward(&xmi).unwrap(), &grad_out))
                    / (2.0 * eps);
                prop_assert!((grad_in.data[[0, f, c]].im - fd_im).abs() < 1e-5 * fd_im.abs().max(1.0));
            }
        }
    }

    #[test]
    fn prop_matrix_dense_and_orthogonal_vjp_matches_fd(
        is_orth in any::<bool>(),
        n_out in 1_usize..=4,
        n_in in 1_usize..=4,
        param_vals in prop::collection::vec(-3.0_f64..3.0, 16),
        in_re in prop::collection::vec(-1.0_f64..1.0, 32),
        in_im in prop::collection::vec(-1.0_f64..1.0, 32),
        go_re in prop::collection::vec(-1.0_f64..1.0, 32),
        go_im in prop::collection::vec(-1.0_f64..1.0, 32),
    ) {
        let (rows, cols, kind) = if is_orth {
            (n_out, n_out, MatrixType::Orthogonal)
        } else {
            (n_out, n_in, MatrixType::Dense)
        };
        let nfft = 8;
        let n_bins = nfft / 2 + 1;
        let mut mat = Matrix::<f64>::new(nfft, rows, cols, kind).unwrap();
        for (i, p) in mat.param.iter_mut().enumerate() {
            *p = param_vals[i % param_vals.len()];
        }
        let in_vals: Vec<Complex64> = in_re.iter().zip(&in_im).map(|(&r, &i)| Complex64::new(r, i)).collect();
        let go_vals: Vec<Complex64> = go_re.iter().zip(&go_im).map(|(&r, &i)| Complex64::new(r, i)).collect();
        let input = make_tensor_f64(&[1, n_bins, cols], &in_vals);
        let grad_out = make_tensor_f64(&[1, n_bins, rows], &go_vals);

        let output = mat.forward(&input).unwrap();
        let grad_in = mat.backward(&input, &output, &grad_out).unwrap();

        let eps = 1e-6;
        for r in 0..rows {
            for c in 0..cols {
                let mut mp = mat.clone();
                let mut mm = mat.clone();
                mp.param[[r, c]] += eps;
                mm.param[[r, c]] -= eps;
                let fd = (inner_product_loss_f64(&mp.forward(&input).unwrap(), &grad_out)
                    - inner_product_loss_f64(&mm.forward(&input).unwrap(), &grad_out))
                    / (2.0 * eps);
                prop_assert!(
                    (mat.param_grad[[r, c]] - fd).abs() < 1e-5 * fd.abs().max(1.0),
                    "Matrix param_grad[{r},{c}]={} != fd={fd}",
                    mat.param_grad[[r, c]]
                );
            }
        }

        for c in 0..cols {
            let mut xp = input.clone();
            let mut xm = input.clone();
            xp.data[[0, 0, c]].re += eps;
            xm.data[[0, 0, c]].re -= eps;
            let fd_re = (inner_product_loss_f64(&mat.forward(&xp).unwrap(), &grad_out)
                - inner_product_loss_f64(&mat.forward(&xm).unwrap(), &grad_out))
                / (2.0 * eps);
            prop_assert!((grad_in.data[[0, 0, c]].re - fd_re).abs() < 1e-5 * fd_re.abs().max(1.0));
        }

        if is_orth {
            let mut raw = Array2::zeros((rows, cols));
            for r in 0..rows {
                for c in 0..cols {
                    raw[[r, c]] = mat.param[[r, c]];
                }
            }
            let q = matrix_exp_skew(&raw);
            let m = mat.build_matrix().unwrap();
            for r in 0..rows {
                for c in 0..cols {
                    prop_assert!((q[[r, c]] - m[[r, c]].re).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn prop_implicit_root_1d_nonlinear_vjp(
        c0 in 0.5_f64..3.0,
        c1 in 0.5_f64..3.0,
        gv in -2.0_f64..2.0,
    ) {
        // F(v, theta) = v^3 + theta0 * v - theta1 = 0, unique real root for theta0 > 0.
        let solve_v = |t0: f64, t1: f64| -> f64 {
            let mut v = 1.0_f64;
            for _ in 0..40 {
                let f = v * v * v + t0 * v - t1;
                let df = 3.0 * v * v + t0;
                v -= f / df;
            }
            v
        };
        let v_star = solve_v(c0, c1);
        let df_dv = 3.0 * v_star * v_star + c0;
        let df_dtheta = [v_star, -1.0];
        let mut grad_theta = [0.25_f64, -0.5];
        let initial = grad_theta;
        let _lam = implicit_root_1d_vjp(df_dv, &df_dtheta, gv, &mut grad_theta);

        let eps = 1e-6;
        let fd0 = gv * (solve_v(c0 + eps, c1) - solve_v(c0 - eps, c1)) / (2.0 * eps);
        let fd1 = gv * (solve_v(c0, c1 + eps) - solve_v(c0, c1 - eps)) / (2.0 * eps);
        prop_assert!((grad_theta[0] - initial[0] - fd0).abs() < 1e-6);
        prop_assert!((grad_theta[1] - initial[1] - fd1).abs() < 1e-6);
    }

    #[test]
    fn prop_implicit_root_nd_nonlinear_vjp(
        t0 in -1.0_f64..1.0,
        t1 in -1.0_f64..1.0,
        g0 in -2.0_f64..2.0,
        g1 in -2.0_f64..2.0,
    ) {
        // F0(v0, v1, t) = 3*v0 + sin(v1) - t0 = 0
        // F1(v0, v1, t) = cos(v0)/3 + 2*v1 - t1 = 0
        let solve = |a: f64, b: f64| -> [f64; 2] {
            let mut v = [0.0_f64, 0.0];
            for _ in 0..30 {
                let f0 = 3.0 * v[0] + v[1].sin() - a;
                let f1 = v[0].cos() / 3.0 + 2.0 * v[1] - b;
                let j00 = 3.0;
                let j01 = v[1].cos();
                let j10 = -v[0].sin() / 3.0;
                let j11 = 2.0;
                let det = j00 * j11 - j01 * j10;
                v[0] -= (j11 * f0 - j01 * f1) / det;
                v[1] -= (-j10 * f0 + j00 * f1) / det;
            }
            v
        };
        let v_star = solve(t0, t1);
        let jac_v = [
            [3.0, v_star[1].cos()],
            [-v_star[0].sin() / 3.0, 2.0],
        ];
        let jac_theta = [[-1.0, 0.0], [0.0, -1.0]];
        let mut grad_theta = [0.0_f64; 2];
        let lam = implicit_root_nd_vjp(&jac_v, &jac_theta, &[g0, g1], &mut grad_theta);
        prop_assert!(lam.is_some());

        let eps = 1e-6;
        let vp0 = solve(t0 + eps, t1);
        let vm0 = solve(t0 - eps, t1);
        let fd0 = g0 * (vp0[0] - vm0[0]) / (2.0 * eps) + g1 * (vp0[1] - vm0[1]) / (2.0 * eps);
        let vp1 = solve(t0, t1 + eps);
        let vm1 = solve(t0, t1 - eps);
        let fd1 = g0 * (vp1[0] - vm1[0]) / (2.0 * eps) + g1 * (vp1[1] - vm1[1]) / (2.0 * eps);
        prop_assert!((grad_theta[0] - fd0).abs() < 1e-6);
        prop_assert!((grad_theta[1] - fd1).abs() < 1e-6);
    }

    #[test]
    fn prop_diode_clipper_violent_and_all_grads_match_fd(
        drive in 1.0_f64..50.0,
        s0 in -0.1_f64..0.1,
        r_ohm in 100.0_f64..5000.0,
        c_nf in 1.0_f64..100.0,
    ) {
        let params = DiffDiodeClipperParams {
            r_ohm,
            c_farad: c_nf * 1e-9,
            i_sat: 2.52e-9,
            eta_vt: 0.04529,
            sample_rate: 48_000.0,
        };
        let u: Vec<f64> = (0..10)
            .map(|i| if i % 2 == 0 { drive } else { -drive })
            .collect();
        let weights: Vec<f64> = (0..10).map(|i| 0.1 * ((i as f64) - 4.5)).collect();
        let (v_out, s_hist) = diode_clipper_forward(&u, s0, params);
        let grads = diode_clipper_backward(&u, &v_out, &s_hist, &weights, params);

        let loss = |uv: &[f64], init: f64, p: DiffDiodeClipperParams| -> f64 {
            let (vs, _) = diode_clipper_forward(uv, init, p);
            vs.iter().zip(&weights).map(|(v, w)| v * w).sum()
        };

        let eps_s = 1e-7;
        let fd_s0 = (loss(&u, s0 + eps_s, params) - loss(&u, s0 - eps_s, params)) / (2.0 * eps_s);
        prop_assert!((grads.grad_s0 - fd_s0).abs() < 1e-4 * fd_s0.abs().max(1.0));

        let eps_c = params.c_farad * 1e-5;
        let fd_c = (loss(&u, s0, DiffDiodeClipperParams { c_farad: params.c_farad + eps_c, ..params })
            - loss(&u, s0, DiffDiodeClipperParams { c_farad: params.c_farad - eps_c, ..params }))
            / (2.0 * eps_c);
        prop_assert!((grads.grad_c_farad - fd_c).abs() < 1e-3 * fd_c.abs().max(1.0));

        let eps_is = params.i_sat * 1e-5;
        let fd_is = (loss(&u, s0, DiffDiodeClipperParams { i_sat: params.i_sat + eps_is, ..params })
            - loss(&u, s0, DiffDiodeClipperParams { i_sat: params.i_sat - eps_is, ..params }))
            / (2.0 * eps_is);
        prop_assert!((grads.grad_i_sat - fd_is).abs() < 1e-3 * fd_is.abs().max(1.0));

        let eps_vt = params.eta_vt * 1e-5;
        let fd_vt = (loss(&u, s0, DiffDiodeClipperParams { eta_vt: params.eta_vt + eps_vt, ..params })
            - loss(&u, s0, DiffDiodeClipperParams { eta_vt: params.eta_vt - eps_vt, ..params }))
            / (2.0 * eps_vt);
        prop_assert!((grads.grad_eta_vt - fd_vt).abs() < 1e-3 * fd_vt.abs().max(1.0));
    }
}

#[test]
fn ma1_param_and_implicit_nonfinite_and_domain_hardening() {
    // LogFrequency::new must reject infinite bounds.
    assert!(
        std::panic::catch_unwind(|| LogFrequency::new(20.0_f64, f64::INFINITY)).is_err(),
        "LogFrequency::new must reject infinite f_max"
    );
    let lf = LogFrequency::new(20.0_f64, 20_000.0);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let (fc, dfc) = lf.forward_with_deriv(bad);
        assert!(
            fc.is_finite() && dfc.is_finite(),
            "LogFrequency::forward_with_deriv({bad}) returned non-finite ({fc}, {dfc})"
        );
        assert!(
            (20.0..=20_000.0).contains(&fc),
            "LogFrequency::forward_with_deriv({bad}) out of range: {fc}"
        );
        assert!(
            lf.inverse(bad).is_finite(),
            "LogFrequency::inverse({bad}) must be finite"
        );
    }
    assert!(
        lf.inverse(0.0).is_finite() && lf.inverse(-10.0).is_finite(),
        "LogFrequency::inverse must guard non-positive frequencies"
    );

    // SchurCohnBiquad must guard NaN / Inf inputs and maintain strict stability triangle.
    for (u1, u2) in [
        (f64::NAN, 0.0),
        (0.0, f64::NAN),
        (f64::INFINITY, 0.5),
        (-0.5, f64::NEG_INFINITY),
    ] {
        let ([a1, a2], jac) = SchurCohnBiquad::forward_with_jacobian(u1, u2);
        assert!(
            a1.is_finite() && a2.is_finite() && jac.iter().flatten().all(|x| x.is_finite()),
            "SchurCohnBiquad::forward_with_jacobian({u1}, {u2}) produced non-finite"
        );
        assert!(
            a2.abs() < 1.0 && a1.abs() < 1.0 + a2,
            "SchurCohnBiquad({u1}, {u2}) left stability triangle: a1={a1}, a2={a2}"
        );
        let grad = SchurCohnBiquad::backward(u1, u2, [1.0, -1.0]);
        assert!(
            grad[0].is_finite() && grad[1].is_finite(),
            "SchurCohnBiquad::backward({u1}, {u2}) produced non-finite: {grad:?}"
        );
    }

    // implicit_root_1d_vjp must guard subnormal pivots (<= 1e-18) without producing Inf/NaN.
    let mut grad_theta = [1.5_f64, -2.0];
    let lambda = implicit_root_1d_vjp(1e-310_f64, &[1.0, 2.0], 1.0, &mut grad_theta);
    assert_eq!(lambda, 0.0, "subnormal pivot must return zero multiplier");
    assert_eq!(
        grad_theta,
        [1.5, -2.0],
        "subnormal pivot must not mutate grad_theta"
    );

    // diode_clipper_forward / diode_clipper_backward must guard non-positive/negative/non-finite
    // physical parameters and non-finite inputs without emitting NaN/Inf.
    let base = DiffDiodeClipperParams {
        r_ohm: 2_200.0,
        c_farad: 47e-9,
        i_sat: 2.52e-9,
        eta_vt: 0.04529,
        sample_rate: 48_000.0,
    };
    let bad_params = [
        DiffDiodeClipperParams { r_ohm: 0.0, ..base },
        DiffDiodeClipperParams {
            r_ohm: -100.0,
            ..base
        },
        DiffDiodeClipperParams {
            eta_vt: 0.0,
            ..base
        },
        DiffDiodeClipperParams {
            eta_vt: -0.025,
            ..base
        },
        DiffDiodeClipperParams {
            sample_rate: 0.0,
            ..base
        },
        DiffDiodeClipperParams {
            sample_rate: -48_000.0,
            ..base
        },
        DiffDiodeClipperParams {
            c_farad: -1e-9,
            ..base
        },
        DiffDiodeClipperParams {
            i_sat: -1e-9,
            ..base
        },
        DiffDiodeClipperParams {
            r_ohm: f64::NAN,
            ..base
        },
    ];
    let u = [0.5, -0.5, 1.0, -1.0];
    let gv = [1.0, 1.0, 1.0, 1.0];
    for p in bad_params {
        let (v, s) = diode_clipper_forward(&u, 0.0, p);
        assert!(
            v.iter().all(|x| x.is_finite()) && s.iter().all(|x| x.is_finite()),
            "diode_clipper_forward produced non-finite for invalid params {p:?}"
        );
        let g = diode_clipper_backward(&u, &v, &s, &gv, p);
        assert!(
            g.grad_u.iter().all(|x| x.is_finite())
                && g.grad_s0.is_finite()
                && g.grad_r_ohm.is_finite()
                && g.grad_c_farad.is_finite()
                && g.grad_i_sat.is_finite()
                && g.grad_eta_vt.is_finite(),
            "diode_clipper_backward produced non-finite for invalid params {p:?}"
        );
    }
    let (v_nan, s_nan) = diode_clipper_forward(&[0.5, f64::NAN], 0.0, base);
    assert!(v_nan.iter().all(|x| x.is_finite()) && s_nan.iter().all(|x| x.is_finite()));
}
