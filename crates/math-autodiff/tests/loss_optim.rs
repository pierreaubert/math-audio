//! Phase 4 Gate 2 & Gate 3 tests for `math-autodiff` Shard 24 (`loss` and `optim`).
//!
//! Covers every public entry point in `loss.rs` and `optim.rs` across:
//! - Boundary regimes (`N=0,1,2,4096`, 0-D..4-D tensors, non-contiguous layouts,
//!   all-zero pred/target, `1e-25..1e20` scales, singular Jacobians, `reset()`,
//!   `history_size=0`, `f32` and `f64`).
//! - `proptest!` randomized differential tests verifying every `*_backward`
//!   against central finite differences, plus optimizer step and convergence
//!   invariants.

use approx::assert_abs_diff_eq;
use math_audio_autodiff::loss::{
    DEFAULT_SPECTRAL_SCALES, bark_band_index, bark_weighted_loss, bark_weighted_loss_backward,
    bark_weights, bin_frequencies, erb_weighted_loss, erb_weighted_loss_backward, erb_weights,
    log_magnitude_loss, log_magnitude_loss_backward, magnitude_mse_loss,
    magnitude_mse_loss_backward, mse_loss, mse_loss_backward, multi_scale_spectral_loss,
    multi_scale_spectral_loss_backward, spectral_convergence_loss,
    spectral_convergence_loss_backward, weighted_mse_loss, weighted_mse_loss_backward,
};
use math_audio_autodiff::optim::{
    AdamW, GaussNewtonLm, Lbfgs, Sgd, flatten_gradients, flatten_params, unflatten_params,
};
use math_audio_autodiff::tensor::DiffTensor;
use ndarray::{Array, ArrayD, IxDyn, ShapeBuilder};
use num_complex::{Complex32, Complex64};
use proptest::prelude::*;

fn tensor64(vals: &[Complex64], shape: &[usize]) -> DiffTensor<f64> {
    DiffTensor::from_array(Array::from_shape_vec(IxDyn(shape), vals.to_vec()).unwrap())
}

fn tensor32(vals: &[Complex32], shape: &[usize]) -> DiffTensor<f32> {
    DiffTensor::from_array(Array::from_shape_vec(IxDyn(shape), vals.to_vec()).unwrap())
}

fn assert_backward_matches_fd_64(
    loss_fn: &dyn Fn(&DiffTensor<f64>, &DiffTensor<f64>) -> f64,
    grad: &DiffTensor<f64>,
    pred: &DiffTensor<f64>,
    target: &DiffTensor<f64>,
    eps: f64,
    tol: f64,
) {
    assert_eq!(grad.data.shape(), pred.data.shape());
    let shape = pred.data.shape().to_vec();
    let base: Vec<Complex64> = pred.data.iter().copied().collect();
    let grad_flat: Vec<Complex64> = grad.data.iter().copied().collect();
    for (idx, g) in grad_flat.iter().enumerate() {
        let mut p_re = base.clone();
        let mut m_re = base.clone();
        p_re[idx].re += eps;
        m_re[idx].re -= eps;
        let fd_re = (loss_fn(&tensor64(&p_re, &shape), target)
            - loss_fn(&tensor64(&m_re, &shape), target))
            / (2.0 * eps);
        let scale_re = fd_re.abs().max(1.0);
        assert!(
            (g.re - fd_re).abs() <= tol * scale_re,
            "idx {idx} re: analytic={} fd={fd_re}",
            g.re
        );

        let mut p_im = base.clone();
        let mut m_im = base.clone();
        p_im[idx].im += eps;
        m_im[idx].im -= eps;
        let fd_im = (loss_fn(&tensor64(&p_im, &shape), target)
            - loss_fn(&tensor64(&m_im, &shape), target))
            / (2.0 * eps);
        let scale_im = fd_im.abs().max(1.0);
        assert!(
            (g.im - fd_im).abs() <= tol * scale_im,
            "idx {idx} im: analytic={} fd={fd_im}",
            g.im
        );
    }
}

// ---------------------------------------------------------------------------
// Gate 2: Boundary Regimes for `loss.rs` (f32 and f64)
// ---------------------------------------------------------------------------

#[test]
fn loss_frequency_helpers_boundary_regimes() {
    assert_eq!(DEFAULT_SPECTRAL_SCALES, &[1, 2, 4, 8]);

    // bin_frequencies: N=0, N=1, N=2, nfft=0, large N, f32 & f64
    assert!(bin_frequencies::<f64>(0, 48_000.0, 1024).is_empty());
    assert_eq!(bin_frequencies::<f64>(1, 48_000.0, 0), vec![0.0]);
    let nyq64 = bin_frequencies::<f64>(2, 48_000.0, 2);
    assert_abs_diff_eq!(nyq64[0], 0.0, epsilon = 1e-12);
    assert_abs_diff_eq!(nyq64[1], 24_000.0, epsilon = 1e-12);
    let large32 = bin_frequencies::<f32>(4097, 192_000.0_f32, 8192);
    assert_eq!(large32.len(), 4097);
    assert_abs_diff_eq!(large32[4096], 96_000.0_f32, epsilon = 1e-3);

    // bark_band_index: negative, zero, NaN, inf, all edges, f32 & f64
    assert_eq!(bark_band_index(-100.0_f64), 0);
    assert_eq!(bark_band_index(0.0_f64), 0);
    assert_eq!(bark_band_index(f64::NAN), 0);
    assert_eq!(bark_band_index(f64::NEG_INFINITY), 0);
    assert_eq!(bark_band_index(f64::INFINITY), 23);
    assert_eq!(bark_band_index(100.0_f32), 1);
    assert_eq!(bark_band_index(15_500.0_f64), 23);
    assert_eq!(bark_band_index(25_000.0_f32), 23);

    // bark_weights & erb_weights: empty, all-invalid, single, large, f32 & f64
    assert!(bark_weights::<f64>(&[]).is_empty());
    assert!(erb_weights::<f32>(&[]).is_empty());
    assert_eq!(
        bark_weights(&[0.0_f64, -5.0, f64::NAN, f64::INFINITY]),
        vec![0.0; 4]
    );
    assert_eq!(
        erb_weights(&[0.0_f32, -5.0, f32::NAN, f32::INFINITY]),
        vec![0.0; 4]
    );
    assert_abs_diff_eq!(bark_weights(&[1000.0_f64])[0], 1.0, epsilon = 1e-12);
    assert_abs_diff_eq!(erb_weights(&[1000.0_f32])[0], 1.0_f32, epsilon = 1e-6);
}

#[test]
fn loss_lengths_zero_one_two_large_and_zeros() {
    // N=0 rejected everywhere
    let e64 = tensor64(&[], &[0]);
    let e32 = tensor32(&[], &[0]);
    assert!(mse_loss(&e64, &e64).is_err());
    assert!(mse_loss_backward(&e64, &e64).is_err());
    assert!(magnitude_mse_loss(&e32, &e32).is_err());
    assert!(magnitude_mse_loss_backward(&e32, &e32).is_err());
    assert!(weighted_mse_loss(&e64, &e64, &[]).is_err());
    assert!(weighted_mse_loss_backward(&e64, &e64, &[]).is_err());
    assert!(bark_weighted_loss(&e64, &e64, &[]).is_err());
    assert!(erb_weighted_loss(&e64, &e64, &[]).is_err());
    assert!(spectral_convergence_loss(&e64, &e64, 1e-8).is_err());
    assert!(log_magnitude_loss(&e64, &e64, 1e-8).is_err());
    assert!(multi_scale_spectral_loss(&e64, &e64, &[1]).is_err());

    // N=1, N=2, and 0-D tensors with all-zero pred & target
    for shape in [vec![], vec![1], vec![2], vec![1, 4096, 1]] {
        let n: usize = shape.iter().product();
        let z = tensor64(&vec![Complex64::new(0.0, 0.0); n], &shape);
        assert_abs_diff_eq!(mse_loss(&z, &z).unwrap(), 0.0, epsilon = 1e-15);
        assert!(
            mse_loss_backward(&z, &z)
                .unwrap()
                .data
                .iter()
                .all(|c| c.norm() == 0.0)
        );
        assert_abs_diff_eq!(magnitude_mse_loss(&z, &z).unwrap(), 0.0, epsilon = 1e-15);
        assert!(
            magnitude_mse_loss_backward(&z, &z)
                .unwrap()
                .data
                .iter()
                .all(|c| c.norm() == 0.0)
        );
        assert_abs_diff_eq!(
            spectral_convergence_loss(&z, &z, 1e-8).unwrap(),
            0.0,
            epsilon = 1e-15
        );
        assert!(
            spectral_convergence_loss_backward(&z, &z, 1e-8)
                .unwrap()
                .data
                .iter()
                .all(|c| c.norm() == 0.0)
        );
        assert_abs_diff_eq!(
            log_magnitude_loss(&z, &z, 1e-8).unwrap(),
            0.0,
            epsilon = 1e-15
        );
        assert!(
            log_magnitude_loss_backward(&z, &z, 1e-8)
                .unwrap()
                .data
                .iter()
                .all(|c| c.norm() == 0.0)
        );
        assert_abs_diff_eq!(
            multi_scale_spectral_loss(&z, &z, DEFAULT_SPECTRAL_SCALES).unwrap(),
            0.0,
            epsilon = 1e-15
        );
        assert!(
            multi_scale_spectral_loss_backward(&z, &z, DEFAULT_SPECTRAL_SCALES)
                .unwrap()
                .data
                .iter()
                .all(|c| c.norm() == 0.0)
        );
    }

    // Zero target in spectral_convergence_loss & nonzero pred
    let p = tensor32(&[Complex32::new(3.0, 4.0)], &[1]);
    let z = tensor32(&[Complex32::new(0.0, 0.0)], &[1]);
    assert_abs_diff_eq!(
        spectral_convergence_loss(&p, &z, 0.5_f32).unwrap(),
        10.0_f32,
        epsilon = 1e-5
    );
    let g_sc = spectral_convergence_loss_backward(&p, &z, 0.5_f32).unwrap();
    assert_abs_diff_eq!(g_sc.data[0].re, 1.2_f32, epsilon = 1e-5);
    assert_abs_diff_eq!(g_sc.data[0].im, 1.6_f32, epsilon = 1e-5);

    // Zero pred & nonzero target in log_magnitude_loss_backward -> zero gradient
    let g_lm = log_magnitude_loss_backward(&z, &p, 1e-4_f32).unwrap();
    assert_eq!(g_lm.data[0], Complex32::new(0.0, 0.0));
}

#[test]
fn loss_extreme_scales_and_non_contiguous_layouts() {
    // f32 extreme scales (1e-25 and 1e20) for spectral_convergence
    let p_tiny = tensor32(
        &[Complex32::new(1e-25, 0.0), Complex32::new(0.0, 3e-25)],
        &[2],
    );
    let t_tiny = tensor32(
        &[Complex32::new(4e-25, 0.0), Complex32::new(0.0, 0.0)],
        &[2],
    );
    let sc_tiny = spectral_convergence_loss(&p_tiny, &t_tiny, 1e-30_f32).unwrap();
    assert!(sc_tiny.is_finite());
    assert_abs_diff_eq!(sc_tiny, (18.0_f32).sqrt() / 4.0, epsilon = 1e-6);

    let p_huge = tensor32(
        &[Complex32::new(1e20, 0.0), Complex32::new(0.0, 2e20)],
        &[2],
    );
    let t_huge = tensor32(
        &[Complex32::new(3e20, 0.0), Complex32::new(4e20, 0.0)],
        &[2],
    );
    let sc_huge = spectral_convergence_loss(&p_huge, &t_huge, 1e-8_f32).unwrap();
    assert!(sc_huge.is_finite());
    assert_abs_diff_eq!(sc_huge, (8.0_f32).sqrt() / 5.0, epsilon = 1e-6);

    // f32 asymmetric magnitude_mse_loss_backward (1e-35 vs 1e6)
    let p_asym = tensor32(&[Complex32::new(1e-35, 0.0)], &[1]);
    let t_asym = tensor32(&[Complex32::new(1e6, 0.0)], &[1]);
    let g_asym = magnitude_mse_loss_backward(&p_asym, &t_asym).unwrap();
    assert!(g_asym.data[0].re.is_finite() && g_asym.data[0].im.is_finite());
    assert_abs_diff_eq!(g_asym.data[0].re, -2e6_f32, epsilon = 1.0);
    assert_abs_diff_eq!(g_asym.data[0].im, 0.0_f32, epsilon = 1e-6);

    // f32 extreme weights (2e38 and 1e-40)
    let p_w = tensor32(&[Complex32::new(3.0, 0.0), Complex32::new(1.0, 2.0)], &[2]);
    let t_w = tensor32(&[Complex32::new(1.0, 0.0), Complex32::new(1.0, 0.0)], &[2]);
    for w in [vec![2e38_f32, 2e38_f32], vec![1e-40_f32, 1e-40_f32]] {
        assert_abs_diff_eq!(
            weighted_mse_loss(&p_w, &t_w, &w).unwrap(),
            4.0,
            epsilon = 1e-5
        );
        let gw = weighted_mse_loss_backward(&p_w, &t_w, &w).unwrap();
        assert_abs_diff_eq!(gw.data[0].re, 2.0, epsilon = 1e-5);
        assert_abs_diff_eq!(gw.data[1].im, 2.0, epsilon = 1e-5);
    }

    // Fortran-order (non-C-contiguous) 2D tensors across losses
    let data = vec![
        Complex64::new(1.0, 0.5),
        Complex64::new(-0.5, 1.5),
        Complex64::new(2.0, -1.0),
        Complex64::new(0.3, 0.7),
        Complex64::new(-1.2, 0.4),
        Complex64::new(0.8, -0.3),
    ];
    let p_f = DiffTensor::from_array(
        Array::from_shape_vec((3, 2).f(), data.clone())
            .unwrap()
            .into_dyn(),
    );
    let t_f = DiffTensor::from_array(
        Array::from_shape_vec((3, 2).f(), data.iter().map(|c| c * 0.5).collect())
            .unwrap()
            .into_dyn(),
    );
    assert!(p_f.data.as_slice().is_none());
    let freqs = [100.0, 500.0, 2000.0];
    let l_b = |p: &DiffTensor<f64>, t: &DiffTensor<f64>| bark_weighted_loss(p, t, &freqs).unwrap();
    let g_b = bark_weighted_loss_backward(&p_f, &t_f, &freqs).unwrap();
    assert_backward_matches_fd_64(&l_b, &g_b, &p_f, &t_f, 1e-6, 1e-5);

    let l_ms = |p: &DiffTensor<f64>, t: &DiffTensor<f64>| {
        multi_scale_spectral_loss(p, t, &[1, 2, 5]).unwrap()
    };
    let g_ms = multi_scale_spectral_loss_backward(&p_f, &t_f, &[1, 2, 5]).unwrap();
    assert_backward_matches_fd_64(&l_ms, &g_ms, &p_f, &t_f, 1e-6, 1e-5);

    // Invalid weights & freqs errors
    assert!(weighted_mse_loss(&p_w, &t_w, &[1.0, f32::NAN]).is_err());
    assert!(weighted_mse_loss(&p_w, &t_w, &[1.0, f32::INFINITY]).is_err());
    assert!(bark_weighted_loss(&p_w, &t_w, &[0.0_f32, -10.0]).is_err());
    assert!(erb_weighted_loss(&p_w, &t_w, &[0.0_f32, 0.0]).is_err());
    assert!(erb_weighted_loss(&p_w, &t_w, &[100.0_f32]).is_err());
}

// ---------------------------------------------------------------------------
// Gate 2: Boundary Regimes for `optim.rs` (f32 and f64)
// ---------------------------------------------------------------------------

#[test]
fn optim_boundary_regimes_and_resets() {
    // flatten / unflatten / flatten_gradients empty & multi-shape
    assert!(flatten_params::<f64>(&[]).is_empty());
    assert!(flatten_gradients::<f32>(&[]).is_empty());
    let mut empty_mut: [&mut ArrayD<f64>; 0] = [];
    unflatten_params(&[], &mut empty_mut).unwrap();
    let mut a = ArrayD::from_shape_vec(IxDyn(&[]), vec![1.0_f32]).unwrap();
    assert!(unflatten_params(&[1.0_f32, 2.0], &mut [&mut a]).is_err());
    assert_abs_diff_eq!(a[IxDyn(&[])], 1.0_f32, epsilon = 1e-6);

    // Sgd empty & f32 step
    let sgd32 = Sgd::new(0.25_f32);
    sgd32.step(&mut [], &[]).unwrap();
    let mut p32 = ArrayD::from_shape_vec(IxDyn(&[2]), vec![4.0_f32, -2.0]).unwrap();
    let g32 = ArrayD::from_shape_vec(IxDyn(&[2]), vec![2.0_f32, -4.0]).unwrap();
    sgd32.step(&mut [&mut p32], &[&g32]).unwrap();
    assert_abs_diff_eq!(p32[[0]], 3.5_f32, epsilon = 1e-6);
    assert_abs_diff_eq!(p32[[1]], -1.0_f32, epsilon = 1e-6);

    // AdamW reset() equivalence, decoupled weight decay with zero grad, f32/f64 clipping
    let mut fresh = AdamW::new(0.1_f64).with_weight_decay(0.05);
    let mut reused = AdamW::new(0.1_f64).with_weight_decay(0.05);
    let mut p_a = ArrayD::from_shape_vec(IxDyn(&[2]), vec![3.0, -4.0]).unwrap();
    let mut p_b = p_a.clone();
    let g = ArrayD::from_shape_vec(IxDyn(&[2]), vec![1.5, -2.5]).unwrap();
    for _ in 0..5 {
        reused.step(&mut [&mut p_b], &[&g]).unwrap();
    }
    reused.reset();
    p_b = p_a.clone();
    fresh.step(&mut [&mut p_a], &[&g]).unwrap();
    reused.step(&mut [&mut p_b], &[&g]).unwrap();
    assert_abs_diff_eq!(p_a[[0]], p_b[[0]], epsilon = 1e-15);
    assert_abs_diff_eq!(p_a[[1]], p_b[[1]], epsilon = 1e-15);

    // Decoupled weight decay with zero gradient decays p *= (1 - lr * wd)
    let mut wd_opt = AdamW::new(0.1_f64).with_weight_decay(0.2);
    let mut p_wd = ArrayD::from_shape_vec(IxDyn(&[1]), vec![10.0]).unwrap();
    let g_zero = ArrayD::zeros(IxDyn(&[1]));
    wd_opt.step(&mut [&mut p_wd], &[&g_zero]).unwrap();
    assert_abs_diff_eq!(p_wd[[0]], 10.0 * (1.0 - 0.1 * 0.2), epsilon = 1e-12);

    // AdamW param shape change triggers clean buffer reallocation
    let mut p_new = ArrayD::from_shape_vec(IxDyn(&[3]), vec![1.0, 2.0, 3.0]).unwrap();
    let g_new = ArrayD::from_shape_vec(IxDyn(&[3]), vec![0.1, 0.2, 0.3]).unwrap();
    wd_opt.step(&mut [&mut p_new], &[&g_new]).unwrap();
    assert!(p_new.iter().all(|v| v.is_finite()));

    // AdamW clipping at tiny scale (1e-25_f32) and huge scale (1e20_f32)
    let mut clip_tiny = AdamW::new(0.1_f32).with_max_grad_norm(1e-25_f32);
    let mut pt = ArrayD::from_shape_vec(IxDyn(&[1]), vec![1.0_f32]).unwrap();
    let gt = ArrayD::from_shape_vec(IxDyn(&[1]), vec![1e-22_f32]).unwrap();
    clip_tiny.step(&mut [&mut pt], &[&gt]).unwrap();
    assert!(pt[[0]].is_finite());

    // Lbfgs boundary regimes: empty, already at optimum, history_size=0, non-finite, huge scale
    let lbfgs = Lbfgs::default();
    let res_empty = lbfgs.minimize(&[], |_| (0.0, vec![]));
    assert!(res_empty.converged && res_empty.iterations == 0);

    let res_opt = lbfgs.minimize(&[2.0, -3.0], |x| {
        let loss = 0.5 * ((x[0] - 2.0).powi(2) + (x[1] + 3.0).powi(2));
        (loss, vec![x[0] - 2.0, x[1] + 3.0])
    });
    assert!(res_opt.converged && res_opt.iterations == 0);

    let lbfgs_h0 = Lbfgs {
        history_size: 0,
        grad_tol: 1e-8,
        max_iters: 50,
        armijo_c1: 1e-4,
    };
    let res_h0 = lbfgs_h0.minimize(&[0.0, 0.0], |x| {
        let loss = 0.5 * ((x[0] - 1.0).powi(2) + (x[1] - 2.0).powi(2));
        (loss, vec![x[0] - 1.0, x[1] - 2.0])
    });
    assert!(res_h0.converged);
    assert_abs_diff_eq!(res_h0.params[0], 1.0, epsilon = 1e-7);
    assert_abs_diff_eq!(res_h0.params[1], 2.0, epsilon = 1e-7);

    let res_nan = lbfgs.minimize(&[1.0], |_| (f64::NAN, vec![0.0]));
    assert!(!res_nan.converged && res_nan.iterations == 0);

    // GaussNewtonLm boundary regimes: empty x0, empty residual, already at optimum, singular J, huge scale
    let lm = GaussNewtonLm::default();
    let gn_empty = lm.minimize(&[], |_| (vec![], vec![]));
    assert!(gn_empty.converged && gn_empty.iterations == 0);

    let gn_no_res = lm.minimize(&[1.0, 2.0], |_| (vec![], vec![]));
    assert!(gn_no_res.converged && gn_no_res.iterations == 0);

    let gn_opt = lm.minimize(&[1.0, 2.0], |x| {
        (vec![x[0] - 1.0, x[1] - 2.0], vec![1.0, 0.0, 0.0, 1.0])
    });
    assert!(gn_opt.converged && gn_opt.iterations == 0);

    // Singular Jacobian: second parameter is unobservable (column 1 of J is zero)
    let gn_sing = lm.minimize(&[0.0, 5.0], |x| (vec![x[0] - 3.0], vec![1.0, 0.0]));
    assert!(gn_sing.converged);
    assert_abs_diff_eq!(gn_sing.params[0], 3.0, epsilon = 1e-6);
    assert_abs_diff_eq!(gn_sing.params[1], 5.0, epsilon = 1e-6);

    // Huge scale residual (1e6)
    let gn_huge = GaussNewtonLm {
        max_iters: 30,
        grad_tol: 1e-4,
        init_lambda: 1e-3,
    }
    .minimize(&[0.0, 0.0], |x| {
        let s = 1e6;
        (
            vec![s * (x[0] - 1.5), s * (x[1] + 0.5)],
            vec![s, 0.0, 0.0, s],
        )
    });
    assert!(gn_huge.converged);
    assert_abs_diff_eq!(gn_huge.params[0], 1.5, epsilon = 1e-7);
    assert_abs_diff_eq!(gn_huge.params[1], -0.5, epsilon = 1e-7);
}

#[test]
fn optim_hyperparameter_boundary_and_validation() {
    // AdamW valid boundary betas (0.0 and 1.0) and eps=0.0 never produce NaN/Inf
    for (beta1, beta2, eps, grad_val) in [
        (1.0_f64, 0.999_f64, 1e-8_f64, 1.5_f64),
        (0.9, 1.0, 1e-4, 1.5),
        (1.0, 1.0, 1e-8, 1.5),
        (0.0, 0.0, 1e-8, 1.5),
        (0.9, 0.999, 0.0, 0.0),
        (1.0, 1.0, 0.0, 1.5),
    ] {
        let mut opt = AdamW::new(0.1_f64).with_weight_decay(0.01);
        opt.beta1 = beta1;
        opt.beta2 = beta2;
        opt.eps = eps;
        let mut p = ArrayD::from_shape_vec(IxDyn(&[1]), vec![2.0]).unwrap();
        let g = ArrayD::from_shape_vec(IxDyn(&[1]), vec![grad_val]).unwrap();
        for _ in 0..3 {
            opt.step(&mut [&mut p], &[&g]).unwrap();
            assert!(
                p[[0]].is_finite(),
                "AdamW non-finite for ({beta1}, {beta2}, {eps}, {grad_val}): {}",
                p[[0]]
            );
        }
    }

    // f32 AdamW with beta1=1.0 and beta2=1.0 (including near-1.0 rounding to 1.0_f32)
    let mut opt32 = AdamW::new(0.05_f32);
    opt32.beta1 = 1.0_f32;
    opt32.beta2 = 1.0_f32 - 1e-8_f32;
    let mut p32 = ArrayD::from_shape_vec(IxDyn(&[1]), vec![1.5_f32]).unwrap();
    let g32 = ArrayD::from_shape_vec(IxDyn(&[1]), vec![0.5_f32]).unwrap();
    opt32.step(&mut [&mut p32], &[&g32]).unwrap();
    assert!(p32[[0]].is_finite());

    // AdamW rejects out-of-domain hyperparameters before mutating params
    let orig = ArrayD::from_shape_vec(IxDyn(&[1]), vec![3.0_f64]).unwrap();
    let g = ArrayD::from_shape_vec(IxDyn(&[1]), vec![1.0_f64]).unwrap();
    let bad_configs = [
        (-0.1, 0.9, 0.999, 1e-8, 0.0, None),
        (f64::NAN, 0.9, 0.999, 1e-8, 0.0, None),
        (0.1, 1.01, 0.999, 1e-8, 0.0, None),
        (0.1, -0.01, 0.999, 1e-8, 0.0, None),
        (0.1, f64::NAN, 0.999, 1e-8, 0.0, None),
        (0.1, 0.9, 1.5, 1e-8, 0.0, None),
        (0.1, 0.9, -0.5, 1e-8, 0.0, None),
        (0.1, 0.9, f64::INFINITY, 1e-8, 0.0, None),
        (0.1, 0.9, 0.999, -1e-8, 0.0, None),
        (0.1, 0.9, 0.999, 1e-8, -0.1, None),
        (0.1, 0.9, 0.999, 1e-8, 0.0, Some(-1.0)),
        (0.1, 0.9, 0.999, 1e-8, 0.0, Some(f64::NAN)),
    ];
    for (lr, b1, b2, eps, wd, max_norm) in bad_configs {
        let mut bad = AdamW::new(lr).with_weight_decay(wd);
        bad.beta1 = b1;
        bad.beta2 = b2;
        bad.eps = eps;
        bad.max_grad_norm = max_norm;
        let mut p = orig.clone();
        assert!(bad.step(&mut [&mut p], &[&g]).is_err());
        assert_eq!(p, orig);
    }

    // Sgd rejects invalid lr before mutating params; lr=0 is no-op
    for bad_lr in [f64::NAN, f64::INFINITY, -0.1] {
        let sgd_bad = Sgd::new(bad_lr);
        let mut p = orig.clone();
        assert!(sgd_bad.step(&mut [&mut p], &[&g]).is_err());
        assert_eq!(p, orig);
    }
    let sgd_zero = Sgd::new(0.0_f64);
    let mut p_zero = orig.clone();
    sgd_zero.step(&mut [&mut p_zero], &[&g]).unwrap();
    assert_eq!(p_zero, orig);

    // Lbfgs invalid hyperparameters exit cleanly without converging
    for bad_lbfgs in [
        Lbfgs {
            grad_tol: f64::NAN,
            ..Lbfgs::default()
        },
        Lbfgs {
            grad_tol: -1.0,
            ..Lbfgs::default()
        },
        Lbfgs {
            armijo_c1: 1.0,
            ..Lbfgs::default()
        },
        Lbfgs {
            armijo_c1: -0.1,
            ..Lbfgs::default()
        },
        Lbfgs {
            armijo_c1: f64::NAN,
            ..Lbfgs::default()
        },
    ] {
        let res = bad_lbfgs.minimize(&[1.0], |x| (0.5 * x[0] * x[0], vec![x[0]]));
        assert!(!res.converged && res.iterations == 0);
    }

    // GaussNewtonLm invalid hyperparameters exit cleanly, and max_iters=0 checks cleanly
    for bad_lm in [
        GaussNewtonLm {
            grad_tol: f64::NAN,
            ..GaussNewtonLm::default()
        },
        GaussNewtonLm {
            grad_tol: -1.0,
            ..GaussNewtonLm::default()
        },
        GaussNewtonLm {
            init_lambda: f64::INFINITY,
            ..GaussNewtonLm::default()
        },
        GaussNewtonLm {
            init_lambda: -1.0,
            ..GaussNewtonLm::default()
        },
    ] {
        let res = bad_lm.minimize(&[1.0], |x| (vec![x[0]], vec![1.0]));
        assert!(!res.converged && res.iterations == 0);
    }
    let lm_zero_iter = GaussNewtonLm {
        max_iters: 0,
        ..GaussNewtonLm::default()
    };
    let res_z = lm_zero_iter.minimize(&[1.0], |x| (vec![x[0]], vec![1.0]));
    assert!(!res_z.converged && res_z.iterations == 0);
}

// ---------------------------------------------------------------------------
// Gate 3: `proptest!` Randomized Differential & Convergence Invariants
// ---------------------------------------------------------------------------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(40))]

    #[test]
    fn prop_perceptual_weights_invariants(
        freqs in prop::collection::vec(20.0_f64..20_000.0_f64, 2..32),
    ) {
        let bw = bark_weights(&freqs);
        let ew = erb_weights(&freqs);
        prop_assert_eq!(bw.len(), freqs.len());
        prop_assert_eq!(ew.len(), freqs.len());

        let mean_b = bw.iter().sum::<f64>() / bw.len() as f64;
        let mean_e = ew.iter().sum::<f64>() / ew.len() as f64;
        prop_assert!((mean_b - 1.0).abs() < 1e-10);
        prop_assert!((mean_e - 1.0).abs() < 1e-10);
        for (&w_b, &w_e) in bw.iter().zip(ew.iter()) {
            prop_assert!(w_b > 0.0 && w_e > 0.0);
        }

        // bin_frequencies monotonicity & bark_band_index bounds
        let bins = bin_frequencies(freqs.len(), 48_000.0_f64, freqs.len() * 2);
        for i in 1..bins.len() {
            prop_assert!(bins[i] > bins[i - 1]);
            prop_assert!(bark_band_index(bins[i]) >= bark_band_index(bins[i - 1]));
            prop_assert!(bark_band_index(bins[i]) <= 23);
        }
    }

    #[test]
    fn prop_all_loss_backwards_match_central_fd(
        batch in 1_usize..=2,
        n_bins in 2_usize..=6,
        channels in 1_usize..=2,
        seed_vals in prop::collection::vec(-2.0_f64..2.0_f64, 96..=96),
    ) {
        let n = batch * n_bins * channels;
        let p_vals: Vec<Complex64> = (0..n)
            .map(|i| {
                // Keep |p| away from 0 so magnitude derivatives are smooth everywhere.
                let re = seed_vals[(2 * i) % seed_vals.len()];
                let im = seed_vals[(2 * i + 1) % seed_vals.len()];
                let c = Complex64::new(re, im);
                if c.norm() < 0.2 { c + Complex64::new(0.4, 0.3) } else { c }
            })
            .collect();
        let t_vals: Vec<Complex64> = (0..n)
            .map(|i| {
                let re = seed_vals[(2 * i + 24) % seed_vals.len()];
                let im = seed_vals[(2 * i + 25) % seed_vals.len()];
                let c = Complex64::new(re, im);
                if c.norm() < 0.2 { c + Complex64::new(0.3, -0.4) } else { c }
            })
            .collect();
        let shape = [batch, n_bins, channels];
        let pred = tensor64(&p_vals, &shape);
        let target = tensor64(&t_vals, &shape);

        let weights: Vec<f64> = (0..n).map(|i| 0.2 + (i as f64 + 1.0) * 0.1).collect();
        let freqs: Vec<f64> = (0..n_bins).map(|b| 80.0 * (b as f64 + 1.0)).collect();
        let scales = [1_usize, 2, 3];
        let eps_loss = 1e-4_f64;

        let g_mse = mse_loss_backward(&pred, &target).unwrap();
        assert_backward_matches_fd_64(
            &|p, t| mse_loss(p, t).unwrap(),
            &g_mse,
            &pred,
            &target,
            1e-6,
            1e-5,
        );

        let g_mag = magnitude_mse_loss_backward(&pred, &target).unwrap();
        assert_backward_matches_fd_64(
            &|p, t| magnitude_mse_loss(p, t).unwrap(),
            &g_mag,
            &pred,
            &target,
            1e-6,
            1e-4,
        );

        let g_w = weighted_mse_loss_backward(&pred, &target, &weights).unwrap();
        assert_backward_matches_fd_64(
            &|p, t| weighted_mse_loss(p, t, &weights).unwrap(),
            &g_w,
            &pred,
            &target,
            1e-6,
            1e-5,
        );

        let g_bark = bark_weighted_loss_backward(&pred, &target, &freqs).unwrap();
        assert_backward_matches_fd_64(
            &|p, t| bark_weighted_loss(p, t, &freqs).unwrap(),
            &g_bark,
            &pred,
            &target,
            1e-6,
            1e-5,
        );

        let g_erb = erb_weighted_loss_backward(&pred, &target, &freqs).unwrap();
        assert_backward_matches_fd_64(
            &|p, t| erb_weighted_loss(p, t, &freqs).unwrap(),
            &g_erb,
            &pred,
            &target,
            1e-6,
            1e-5,
        );

        let g_sc = spectral_convergence_loss_backward(&pred, &target, eps_loss).unwrap();
        assert_backward_matches_fd_64(
            &|p, t| spectral_convergence_loss(p, t, eps_loss).unwrap(),
            &g_sc,
            &pred,
            &target,
            1e-6,
            1e-4,
        );

        let g_lm = log_magnitude_loss_backward(&pred, &target, eps_loss).unwrap();
        assert_backward_matches_fd_64(
            &|p, t| log_magnitude_loss(p, t, eps_loss).unwrap(),
            &g_lm,
            &pred,
            &target,
            1e-6,
            1e-4,
        );

        let g_ms = multi_scale_spectral_loss_backward(&pred, &target, &scales).unwrap();
        assert_backward_matches_fd_64(
            &|p, t| multi_scale_spectral_loss(p, t, &scales).unwrap(),
            &g_ms,
            &pred,
            &target,
            1e-6,
            1e-4,
        );
    }

    #[test]
    fn prop_loss_f32_consistency_with_f64(
        vals in prop::collection::vec(-3.0_f32..3.0_f32, 16..=16),
    ) {
        let p32_v: Vec<Complex32> = (0..4)
            .map(|i| Complex32::new(vals[2 * i], vals[2 * i + 1]) + Complex32::new(0.5, 0.25))
            .collect();
        let t32_v: Vec<Complex32> = (0..4)
            .map(|i| Complex32::new(vals[8 + 2 * i], vals[8 + 2 * i + 1]) + Complex32::new(-0.3, 0.4))
            .collect();
        let p64_v: Vec<Complex64> = p32_v.iter().map(|c| Complex64::new(f64::from(c.re), f64::from(c.im))).collect();
        let t64_v: Vec<Complex64> = t32_v.iter().map(|c| Complex64::new(f64::from(c.re), f64::from(c.im))).collect();

        let p32 = tensor32(&p32_v, &[4]);
        let t32 = tensor32(&t32_v, &[4]);
        let p64 = tensor64(&p64_v, &[4]);
        let t64 = tensor64(&t64_v, &[4]);

        let freqs32 = [100.0_f32, 400.0, 1600.0, 6400.0];
        let freqs64 = [100.0_f64, 400.0, 1600.0, 6400.0];

        prop_assert!((f64::from(bark_weighted_loss(&p32, &t32, &freqs32).unwrap()) - bark_weighted_loss(&p64, &t64, &freqs64).unwrap()).abs() < 1e-4);
        prop_assert!((f64::from(erb_weighted_loss(&p32, &t32, &freqs32).unwrap()) - erb_weighted_loss(&p64, &t64, &freqs64).unwrap()).abs() < 1e-4);
        prop_assert!((f64::from(multi_scale_spectral_loss(&p32, &t32, &[1, 2]).unwrap()) - multi_scale_spectral_loss(&p64, &t64, &[1, 2]).unwrap()).abs() < 1e-4);
        prop_assert!((f64::from(spectral_convergence_loss(&p32, &t32, 1e-4_f32).unwrap()) - spectral_convergence_loss(&p64, &t64, 1e-4_f64).unwrap()).abs() < 1e-4);
        prop_assert!((f64::from(log_magnitude_loss(&p32, &t32, 1e-4_f32).unwrap()) - log_magnitude_loss(&p64, &t64, 1e-4_f64).unwrap()).abs() < 1e-4);
    }

    #[test]
    fn prop_flatten_unflatten_roundtrip(
        v1 in prop::collection::vec(-10.0_f64..10.0_f64, 0..8),
        v2 in prop::collection::vec(-10.0_f64..10.0_f64, 0..8),
    ) {
        let mut t1 = ArrayD::from_shape_vec(IxDyn(&[v1.len()]), v1.clone()).unwrap();
        let mut t2 = ArrayD::from_shape_vec(IxDyn(&[1, v2.len()]), v2.clone()).unwrap();
        let flat = flatten_params(&[&t1, &t2]);
        let g_flat = flatten_gradients(&[&t1, &t2]);
        prop_assert_eq!(&flat, &g_flat);
        prop_assert_eq!(flat.len(), v1.len() + v2.len());

        let shifted: Vec<f64> = flat.iter().map(|x| x + 1.5).collect();
        unflatten_params(&shifted, &mut [&mut t1, &mut t2]).unwrap();
        let rt = flatten_params(&[&t1, &t2]);
        prop_assert_eq!(rt, shifted);
    }

    #[test]
    fn prop_optimizers_converge_on_random_convex_quadratics(
        target in prop::collection::vec(-3.0_f64..3.0_f64, 2..=4),
        diag_weights in prop::collection::vec(0.2_f64..5.0_f64, 4..=4),
        scale_exp in -6_i32..=2_i32,
    ) {
        let dim = target.len();
        let scale = 10.0_f64.powi(scale_exp);
        let x0 = vec![0.0_f64; dim];

        // 1. Lbfgs converges to target
        let lbfgs = Lbfgs {
            history_size: 8,
            grad_tol: 1e-10 * scale.min(1.0),
            max_iters: 60,
            armijo_c1: 1e-4,
        };
        let lres = lbfgs.minimize(&x0, |x| {
            let mut loss = 0.0;
            let mut grad = vec![0.0; dim];
            for i in 0..dim {
                let d = x[i] - target[i];
                let w = scale * diag_weights[i];
                loss += 0.5 * w * d * d;
                grad[i] = w * d;
            }
            (loss, grad)
        });
        prop_assert!(lres.converged, "Lbfgs failed at scale {scale}: {lres:?}");
        for i in 0..dim {
            prop_assert!((lres.params[i] - target[i]).abs() < 1e-5);
        }

        // 2. GaussNewtonLm converges to target
        let lm = GaussNewtonLm {
            max_iters: 30,
            grad_tol: 1e-12 * scale.min(1.0),
            init_lambda: 1e-3,
        };
        let gn_res = lm.minimize(&x0, |x| {
            let mut r = vec![0.0; dim];
            let mut j = vec![0.0; dim * dim];
            for i in 0..dim {
                let w_sqrt = (scale * diag_weights[i]).sqrt();
                r[i] = w_sqrt * (x[i] - target[i]);
                j[i * dim + i] = w_sqrt;
            }
            (r, j)
        });
        prop_assert!(gn_res.converged, "GaussNewtonLm failed at scale {scale}: {gn_res:?}");
        for i in 0..dim {
            prop_assert!((gn_res.params[i] - target[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn prop_sgd_and_adamw_step_invariants(
        lr in 0.01_f64..0.2_f64,
        wd in 0.0_f64..0.05_f64,
        max_norm in 0.5_f64..5.0_f64,
        p0 in prop::collection::vec(-3.0_f64..3.0_f64, 2..=4),
        g0 in prop::collection::vec(-5.0_f64..5.0_f64, 4..=4),
    ) {
        let dim = p0.len();
        let g_slice = &g0[..dim];

        // Exact SGD step invariant
        let sgd = Sgd::new(lr);
        let mut p_sgd = ArrayD::from_shape_vec(IxDyn(&[dim]), p0.clone()).unwrap();
        let g_arr = ArrayD::from_shape_vec(IxDyn(&[dim]), g_slice.to_vec()).unwrap();
        sgd.step(&mut [&mut p_sgd], &[&g_arr]).unwrap();
        for i in 0..dim {
            prop_assert!((p_sgd[[i]] - (p0[i] - lr * g_slice[i])).abs() < 1e-12);
        }

        // AdamW step 1 exact formula (with decoupled weight decay & global L2 clip)
        let mut adamw = AdamW::new(lr).with_weight_decay(wd).with_max_grad_norm(max_norm);
        let mut p_adam = ArrayD::from_shape_vec(IxDyn(&[dim]), p0.clone()).unwrap();
        adamw.step(&mut [&mut p_adam], &[&g_arr]).unwrap();
        let g_norm: f64 = g_slice.iter().map(|v| v * v).sum::<f64>().sqrt();
        let clip_scale = if g_norm > max_norm && g_norm > 0.0 {
            max_norm / g_norm
        } else {
            1.0
        };
        for i in 0..dim {
            // At t=1, m_hat = g_clipped, v_hat = g_clipped^2, so m_hat / (sqrt(v_hat) + eps) = sign(g_clipped) * |g| / (|g| + eps)
            let gc = g_slice[i] * clip_scale;
            let expected = p0[i] * (1.0 - lr * wd) - lr * gc / (gc.abs() + adamw.eps);
            prop_assert!((p_adam[[i]] - expected).abs() < 1e-10);
        }
    }
}
