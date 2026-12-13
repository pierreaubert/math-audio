//! Metamorphic & gradient-consistency property tests for `math-autodiff`.
//!
//! Actively probes analytical gradients against central finite differences:
//! - `LogFrequency::forward_with_deriv` & `inverse` roundtrip.
//! - `SchurCohnBiquad::forward_with_jacobian` & `backward` (and Schur-Cohn stability).
//! - `householder_matrix` orthogonality (`H^T H == I`, `H == H^T`) & `householder_matrix_vjp`.
//! - `matrix_exp_skew` orthogonality (`exp(A)^T exp(A) == I`).
//! - `ltv_one_pole_forward` / `ltv_one_pole_backward` adjoint vs finite diff.
//! - `diode_clipper_forward` / `diode_clipper_backward` implicit VJP vs finite diff.
//! - `loss` backward functions (`mse_loss`, `magnitude_mse_loss`, `log_magnitude_loss`,
//!   `spectral_convergence_loss`) vs finite diff.

use math_audio_autodiff::implicit::{
    DiffDiodeClipperParams, diode_clipper_backward, diode_clipper_forward,
};
use math_audio_autodiff::loss::{
    log_magnitude_loss, log_magnitude_loss_backward, magnitude_mse_loss,
    magnitude_mse_loss_backward, mse_loss, mse_loss_backward, spectral_convergence_loss,
    spectral_convergence_loss_backward,
};
use math_audio_autodiff::matrix::matrix_exp_skew;
use math_audio_autodiff::param::{
    LogFrequency, SchurCohnBiquad, householder_matrix, householder_matrix_vjp,
};
use math_audio_autodiff::tensor::DiffTensor;
use math_audio_autodiff::time_iir::{ltv_one_pole_backward, ltv_one_pole_forward};
use ndarray::{Array, Array2, IxDyn};
use num_complex::Complex64;
use proptest::prelude::*;

fn complex_tensor(values: &[Complex64]) -> DiffTensor<f64> {
    let arr = Array::from_shape_vec(IxDyn(&[values.len()]), values.to_vec()).unwrap();
    DiffTensor::from_array(arr)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// LOG-FREQ: `inverse(forward(raw)) == raw` and derivative matches finite diff.
    #[test]
    fn log_frequency_roundtrip_and_deriv(raw in -4.0_f64..4.0_f64) {
        let lf = LogFrequency::new(20.0_f64, 20_000.0_f64);
        let (fc, dfc) = lf.forward_with_deriv(raw);
        prop_assert!(fc > 20.0 && fc < 20_000.0);
        let rt = lf.inverse(fc);
        prop_assert!((rt - raw).abs() < 1e-8, "LogFrequency roundtrip: {raw} -> {fc} -> {rt}");

        let eps = 1e-6;
        let fd = (lf.forward_with_deriv(raw + eps).0 - lf.forward_with_deriv(raw - eps).0) / (2.0 * eps);
        prop_assert!(
            (dfc - fd).abs() <= 1e-5 * fd.abs().max(1.0),
            "LogFrequency deriv {dfc} != fd {fd}"
        );
    }

    /// SCHUR-COHN BIQUAD: Always strictly inside stability triangle (`|a2| < 1`,
    /// `|a1| < 1 + a2`) and VJP matches central finite differences.
    #[test]
    fn schur_cohn_stability_and_vjp(
        u1 in -3.0_f64..3.0_f64,
        u2 in -3.0_f64..3.0_f64,
        ga1 in -2.0_f64..2.0_f64,
        ga2 in -2.0_f64..2.0_f64,
    ) {
        let ([a1, a2], _jac) = SchurCohnBiquad::forward_with_jacobian(u1, u2);
        prop_assert!(a2.abs() < 1.0 && a1.abs() < 1.0 + a2, "unstable Schur-Cohn: a1={a1}, a2={a2}");

        let [gu1, gu2] = SchurCohnBiquad::backward(u1, u2, [ga1, ga2]);
        let eps = 1e-6;
        let f = |x1: f64, x2: f64| {
            let ([y1, y2], _) = SchurCohnBiquad::forward_with_jacobian(x1, x2);
            ga1 * y1 + ga2 * y2
        };
        let fd1 = (f(u1 + eps, u2) - f(u1 - eps, u2)) / (2.0 * eps);
        let fd2 = (f(u1, u2 + eps) - f(u1, u2 - eps)) / (2.0 * eps);
        prop_assert!((gu1 - fd1).abs() < 1e-6, "SchurCohn gu1={gu1} != fd1={fd1}");
        prop_assert!((gu2 - fd2).abs() < 1e-6, "SchurCohn gu2={gu2} != fd2={fd2}");
    }

    /// HOUSEHOLDER: Orthogonal (`H^T H == I`), symmetric (`H == H^T`), and VJP
    /// matches central finite differences.
    #[test]
    fn householder_orthogonality_and_vjp(
        v in prop::collection::vec(-2.0_f64..2.0_f64, 2..6),
        grad_seed in prop::collection::vec(-1.0_f64..1.0_f64, 25..26),
    ) {
        let norm_sq: f64 = v.iter().map(|x| x * x).sum();
        if norm_sq < 1e-4 {
            return Ok(());
        }
        let n = v.len();
        let h = householder_matrix(&v);
        prop_assert_eq!(h.len(), n * n);
        for i in 0..n {
            for j in 0..n {
                prop_assert!((h[i * n + j] - h[j * n + i]).abs() < 1e-12, "not symmetric");
                let dot: f64 = (0..n).map(|k| h[i * n + k] * h[j * n + k]).sum();
                let want = if i == j { 1.0 } else { 0.0 };
                prop_assert!((dot - want).abs() < 1e-10, "H^T H [{i},{j}] = {dot} != {want}");
            }
        }
        let grad_h: Vec<f64> = (0..n * n).map(|k| grad_seed[k % grad_seed.len()]).collect();
        let gv = householder_matrix_vjp(&v, &grad_h);
        let eps = 1e-6;
        for idx in 0..n {
            let mut vp = v.clone();
            let mut vm = v.clone();
            vp[idx] += eps;
            vm[idx] -= eps;
            let hp = householder_matrix(&vp);
            let hm = householder_matrix(&vm);
            let lp: f64 = hp.iter().zip(&grad_h).map(|(a, b)| a * b).sum();
            let lm: f64 = hm.iter().zip(&grad_h).map(|(a, b)| a * b).sum();
            let fd = (lp - lm) / (2.0 * eps);
            prop_assert!(
                (gv[idx] - fd).abs() <= 1e-5 * fd.abs().max(1.0),
                "householder_matrix_vjp[{idx}]={} != fd={fd}",
                gv[idx]
            );
        }
    }

    /// MATRIX EXPONENTIAL OF SKEW-SYMMETRIC: `exp(skew(raw))` is orthogonal (`Q^T Q == I`).
    #[test]
    fn matrix_exp_skew_is_orthogonal(
        vals in prop::collection::vec(-2.0_f64..2.0_f64, 9..=9),
    ) {
        let raw = Array2::from_shape_vec((3, 3), vals).unwrap();
        let q = matrix_exp_skew(&raw);
        let qtq = q.t().dot(&q);
        for i in 0..3 {
            for j in 0..3 {
                let want = if i == j { 1.0 } else { 0.0 };
                prop_assert!(
                    (qtq[(i, j)] - want).abs() < 1e-10,
                    "exp(skew)^T exp(skew) [{i},{j}] = {} != {want}",
                    qtq[(i, j)]
                );
            }
        }
    }

    /// LTV ONE-POLE ADJOINT: Analytical gradients match finite differences.
    #[test]
    fn ltv_one_pole_adjoint_matches_fd(
        b in prop::collection::vec(-1.0_f64..1.0_f64, 8..16),
        a_raw in prop::collection::vec(-0.8_f64..0.8_f64, 8..16),
        s0 in -0.5_f64..0.5_f64,
    ) {
        let len = b.len().min(a_raw.len());
        let b = &b[..len];
        let a = &a_raw[..len];
        let s = ltv_one_pole_forward(a, b, s0);
        let grad_s: Vec<f64> = (0..len).map(|i| (i as f64 + 1.0) * 0.1).collect();
        let grads = ltv_one_pole_backward(a, &s, s0, &grad_s);

        let eps = 1e-6;
        for idx in 0..len {
            let mut ap = a.to_vec();
            let mut am = a.to_vec();
            ap[idx] += eps;
            am[idx] -= eps;
            let sp = ltv_one_pole_forward(&ap, b, s0);
            let sm = ltv_one_pole_forward(&am, b, s0);
            let lp: f64 = sp.iter().zip(&grad_s).map(|(u, g)| u * g).sum();
            let lm: f64 = sm.iter().zip(&grad_s).map(|(u, g)| u * g).sum();
            let fd = (lp - lm) / (2.0 * eps);
            prop_assert!(
                (grads.grad_a[idx] - fd).abs() <= 1e-5 * fd.abs().max(1.0),
                "ltv_one_pole grad_a[{idx}]={} != fd={fd}",
                grads.grad_a[idx]
            );
        }
    }

    /// IMPLICIT DIODE CLIPPER VJP: Analytical implicit gradients match finite diff.
    #[test]
    fn diode_clipper_implicit_vjp_matches_fd(
        drive in 0.5_f64..2.0_f64,
        r_ohm in 1_000.0_f64..5_000.0_f64,
    ) {
        let u: Vec<f64> = (0..12)
            .map(|i| drive * (0.4 * i as f64).sin())
            .collect();
        let params = DiffDiodeClipperParams {
            r_ohm,
            c_farad: 10e-9,
            i_sat: 2.52e-9,
            eta_vt: 0.045,
            sample_rate: 48_000.0,
        };
        let (v_out, s_hist) = diode_clipper_forward(&u, 0.0, params);
        let grad_v: Vec<f64> = (0..u.len()).map(|i| 0.1 * (i as f64 - 5.0)).collect();
        let grads = diode_clipper_backward(&u, &v_out, &s_hist, &grad_v, params);

        let eps = r_ohm * 1e-6;
        let (vp, _) = diode_clipper_forward(&u, 0.0, DiffDiodeClipperParams { r_ohm: r_ohm + eps, ..params });
        let (vm, _) = diode_clipper_forward(&u, 0.0, DiffDiodeClipperParams { r_ohm: r_ohm - eps, ..params });
        let lp: f64 = vp.iter().zip(&grad_v).map(|(v, g)| v * g).sum();
        let lm: f64 = vm.iter().zip(&grad_v).map(|(v, g)| v * g).sum();
        let fd_r = (lp - lm) / (2.0 * eps);
        prop_assert!(
            (grads.grad_r_ohm - fd_r).abs() <= 1e-4 * fd_r.abs().max(1e-6),
            "diode_clipper grad_r_ohm={} != fd={fd_r}",
            grads.grad_r_ohm
        );
    }

    /// SPECTRAL LOSS GRADIENTS: Complex Wirtinger backward matches finite differences.
    #[test]
    fn spectral_loss_backwards_match_fd(
        re_p in prop::collection::vec(0.2_f64..2.0_f64, 4..8),
        im_p in prop::collection::vec(-1.0_f64..1.0_f64, 4..8),
        re_t in prop::collection::vec(0.2_f64..2.0_f64, 4..8),
        im_t in prop::collection::vec(-1.0_f64..1.0_f64, 4..8),
    ) {
        let n = re_p.len().min(im_p.len()).min(re_t.len()).min(im_t.len());
        let pred_v: Vec<Complex64> = (0..n).map(|i| Complex64::new(re_p[i], im_p[i])).collect();
        let targ_v: Vec<Complex64> = (0..n).map(|i| Complex64::new(re_t[i], im_t[i])).collect();
        let pred = complex_tensor(&pred_v);
        let targ = complex_tensor(&targ_v);
        let eps = 1e-6;

        let g_mse = mse_loss_backward(&pred, &targ).unwrap();
        let g_mag = magnitude_mse_loss_backward(&pred, &targ).unwrap();
        let g_log = log_magnitude_loss_backward(&pred, &targ, 1e-6).unwrap();
        let g_sc = spectral_convergence_loss_backward(&pred, &targ, 1e-8).unwrap();

        for i in 0..n {
            let mut pr = pred_v.clone();
            let mut mr = pred_v.clone();
            pr[i].re += eps;
            mr[i].re -= eps;
            let mut pi = pred_v.clone();
            let mut mi = pred_v.clone();
            pi[i].im += eps;
            mi[i].im -= eps;
            let (tpr, tmr, tpi, tmi) = (
                complex_tensor(&pr),
                complex_tensor(&mr),
                complex_tensor(&pi),
                complex_tensor(&mi),
            );

            let fd_mse_re = (mse_loss(&tpr, &targ).unwrap() - mse_loss(&tmr, &targ).unwrap()) / (2.0 * eps);
            let fd_mse_im = (mse_loss(&tpi, &targ).unwrap() - mse_loss(&tmi, &targ).unwrap()) / (2.0 * eps);
            prop_assert!((g_mse.data[i].re - fd_mse_re).abs() < 1e-5 && (g_mse.data[i].im - fd_mse_im).abs() < 1e-5);

            let fd_mag_re = (magnitude_mse_loss(&tpr, &targ).unwrap() - magnitude_mse_loss(&tmr, &targ).unwrap()) / (2.0 * eps);
            let fd_mag_im = (magnitude_mse_loss(&tpi, &targ).unwrap() - magnitude_mse_loss(&tmi, &targ).unwrap()) / (2.0 * eps);
            prop_assert!((g_mag.data[i].re - fd_mag_re).abs() < 1e-4 && (g_mag.data[i].im - fd_mag_im).abs() < 1e-4);

            let fd_log_re = (log_magnitude_loss(&tpr, &targ, 1e-6).unwrap() - log_magnitude_loss(&tmr, &targ, 1e-6).unwrap()) / (2.0 * eps);
            let fd_log_im = (log_magnitude_loss(&tpi, &targ, 1e-6).unwrap() - log_magnitude_loss(&tmi, &targ, 1e-6).unwrap()) / (2.0 * eps);
            prop_assert!((g_log.data[i].re - fd_log_re).abs() < 1e-4 && (g_log.data[i].im - fd_log_im).abs() < 1e-4);

            let fd_sc_re = (spectral_convergence_loss(&tpr, &targ, 1e-8).unwrap() - spectral_convergence_loss(&tmr, &targ, 1e-8).unwrap()) / (2.0 * eps);
            let fd_sc_im = (spectral_convergence_loss(&tpi, &targ, 1e-8).unwrap() - spectral_convergence_loss(&tmi, &targ, 1e-8).unwrap()) / (2.0 * eps);
            prop_assert!((g_sc.data[i].re - fd_sc_re).abs() < 1e-4 && (g_sc.data[i].im - fd_sc_im).abs() < 1e-4);
        }
    }
}
