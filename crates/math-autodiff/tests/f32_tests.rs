use approx::assert_abs_diff_eq;
use math_audio_autodiff::{
    delay::Delay, fft::Fft, gain::Gain, iir::biquad::Biquad, loss::mse_loss, module::DiffModule,
    system::Series, tensor::DiffTensor,
};
use math_audio_iir_fir::BiquadFilterType;
use ndarray::Array3;
use num_complex::Complex;

fn spectrum_fixture_f32(nfft: usize, channels: usize) -> DiffTensor<f32> {
    DiffTensor::from_array(
        Array3::from_shape_fn((1, nfft / 2 + 1, channels), |(_, f, c)| {
            Complex::new(f as f32 * 0.01 + c as f32, f as f32 * 0.001)
        })
        .into_dyn(),
    )
}

fn spectrum_fixture_f64(nfft: usize, channels: usize) -> DiffTensor<f64> {
    DiffTensor::from_array(
        Array3::from_shape_fn((1, nfft / 2 + 1, channels), |(_, f, c)| {
            Complex::new(f as f64 * 0.01 + c as f64, f as f64 * 0.001)
        })
        .into_dyn(),
    )
}

fn assert_spectra_close(actual: &DiffTensor<f32>, expected: &DiffTensor<f64>, eps: f32) {
    assert_eq!(actual.data.shape(), expected.data.shape());
    for (a, e) in actual.data.iter().zip(expected.data.iter()) {
        assert_abs_diff_eq!(a.re, e.re as f32, epsilon = eps);
        assert_abs_diff_eq!(a.im, e.im as f32, epsilon = eps);
    }
}

#[test]
fn gain_f32_matches_f64() {
    let mut gain32 = Gain::<f32>::new(64, 2, 2).unwrap();
    let mut gain64 = Gain::<f64>::new(64, 2, 2).unwrap();
    gain32.parameters_mut()[0].fill(0.5);
    gain64.parameters_mut()[0].fill(0.5);
    let in32 = spectrum_fixture_f32(64, 2);
    let in64 = spectrum_fixture_f64(64, 2);
    let out32 = gain32.forward(&in32).unwrap();
    let out64 = gain64.forward(&in64).unwrap();
    assert_spectra_close(&out32, &out64, 1e-4);

    let grad32 = DiffTensor::from_array(out32.data.clone());
    let grad64 = DiffTensor::from_array(out64.data.clone());
    let back32 = gain32.backward(&in32, &out32, &grad32).unwrap();
    let back64 = gain64.backward(&in64, &out64, &grad64).unwrap();
    assert_spectra_close(&back32, &back64, 1e-3);
}

#[test]
fn delay_f32_matches_f64() {
    let mut delay32 = Delay::<f32>::new(64, 2, 2, 0.0).unwrap();
    let mut delay64 = Delay::<f64>::new(64, 2, 2, 0.0).unwrap();
    delay32.parameters_mut()[0].fill(0.25);
    delay64.parameters_mut()[0].fill(0.25);
    let in32 = spectrum_fixture_f32(64, 2);
    let in64 = spectrum_fixture_f64(64, 2);
    let out32 = delay32.forward(&in32).unwrap();
    let out64 = delay64.forward(&in64).unwrap();
    assert_spectra_close(&out32, &out64, 1e-3);

    let grad32 = DiffTensor::from_array(out32.data.clone());
    let grad64 = DiffTensor::from_array(out64.data.clone());
    let back32 = delay32.backward(&in32, &out32, &grad32).unwrap();
    let back64 = delay64.backward(&in64, &out64, &grad64).unwrap();
    assert_spectra_close(&back32, &back64, 1e-2);
}

#[test]
fn series_f32_end_to_end() {
    let mut gain32 = Gain::<f32>::new(64, 2, 2).unwrap();
    gain32.parameters_mut()[0].fill(0.5);
    let delay32 = Delay::<f32>::new(64, 2, 2, 0.0).unwrap();
    let modules: Vec<Box<dyn DiffModule<f32>>> = vec![Box::new(gain32), Box::new(delay32)];
    let mut series32 = Series::new(modules).unwrap();

    let mut gain64 = Gain::<f64>::new(64, 2, 2).unwrap();
    gain64.parameters_mut()[0].fill(0.5);
    let delay64 = Delay::<f64>::new(64, 2, 2, 0.0).unwrap();
    let modules64: Vec<Box<dyn DiffModule<f64>>> = vec![Box::new(gain64), Box::new(delay64)];
    let mut series64 = Series::new(modules64).unwrap();

    let in32 = spectrum_fixture_f32(64, 2);
    let in64 = spectrum_fixture_f64(64, 2);
    let out32 = series32.forward(&in32).unwrap();
    let out64 = series64.forward(&in64).unwrap();
    assert_spectra_close(&out32, &out64, 1e-3);

    let grad32 = DiffTensor::from_array(out32.data.clone());
    let grad64 = DiffTensor::from_array(out64.data.clone());
    let back32 = series32.backward(&in32, &out32, &grad32).unwrap();
    let back64 = series64.backward(&in64, &out64, &grad64).unwrap();
    assert_spectra_close(&back32, &back64, 1e-2);
}

#[test]
fn fft_f32_roundtrip_matches_f64() {
    let fft32 = Fft::<f32>::with_channels(64, 1);
    let fft64 = Fft::<f64>::with_channels(64, 1);
    let time32 = DiffTensor::from_array(
        Array3::from_shape_fn((1, 64, 1), |(_, t, _)| {
            Complex::new((t as f32 * 0.1).sin(), 0.0)
        })
        .into_dyn(),
    );
    let time64 = DiffTensor::from_array(
        Array3::from_shape_fn((1, 64, 1), |(_, t, _)| {
            Complex::new((t as f64 * 0.1).sin(), 0.0)
        })
        .into_dyn(),
    );
    let spec32 = fft32.forward(&time32).unwrap();
    let spec64 = fft64.forward(&time64).unwrap();
    assert_spectra_close(&spec32, &spec64, 1e-3);
}

#[test]
fn biquad_f32_matches_f64() {
    let biquad32 =
        Biquad::<f32>::new(64, 48_000.0, 1, BiquadFilterType::Lowpass, 1, 1, 60.0).unwrap();
    let biquad64 =
        Biquad::<f64>::new(64, 48_000.0, 1, BiquadFilterType::Lowpass, 1, 1, 60.0).unwrap();
    let in32 = spectrum_fixture_f32(64, 1);
    let in64 = spectrum_fixture_f64(64, 1);
    let out32 = biquad32.forward(&in32).unwrap();
    let out64 = biquad64.forward(&in64).unwrap();
    assert_spectra_close(&out32, &out64, 1e-2);
}

#[test]
fn mse_loss_f32_matches_f64() {
    let pred32 = spectrum_fixture_f32(64, 2);
    let target32 = spectrum_fixture_f32(64, 2);
    let pred64 = spectrum_fixture_f64(64, 2);
    let target64 = spectrum_fixture_f64(64, 2);
    let loss32 = mse_loss(&pred32, &target32).unwrap();
    let loss64 = mse_loss(&pred64, &target64).unwrap();
    assert_abs_diff_eq!(loss32, loss64 as f32, epsilon = 1e-4);
}

#[test]
fn ma4_f32_backward_jacobians_match_central_fd() {
    use math_audio_autodiff::delay::ParallelDelay;
    use math_audio_autodiff::gain::{Magnitude, ParallelGain};
    use math_audio_autodiff::loss::{
        bark_weighted_loss, bark_weighted_loss_backward, bin_frequencies, erb_weighted_loss,
        erb_weighted_loss_backward, log_magnitude_loss, log_magnitude_loss_backward,
        multi_scale_spectral_loss, multi_scale_spectral_loss_backward, spectral_convergence_loss,
        spectral_convergence_loss_backward,
    };
    use math_audio_autodiff::matrix::{Matrix, MatrixType};
    use math_audio_autodiff::time_iir::{
        BiquadCoeffs, biquad_backward_tdf2, biquad_forward_tdf2, ltv_one_pole_backward,
        ltv_one_pole_forward, sos_backward_tdf2, sos_forward_tdf2,
    };

    let nfft = 32;
    let n_bins = nfft / 2 + 1;
    let input = DiffTensor::from_array(
        Array3::from_shape_fn((1, n_bins, 2), |(_, k, c)| {
            Complex::new(
                0.6 + 0.1 * (k as f32 * 0.3 + c as f32).cos(),
                0.25 * (k as f32 * 0.2 - c as f32).sin(),
            )
        })
        .into_dyn(),
    );
    let weights = DiffTensor::from_array(
        Array3::from_shape_fn((1, n_bins, 2), |(_, k, c)| {
            Complex::new(
                0.4 + 0.05 * k as f32 - 0.1 * c as f32,
                0.2 - 0.03 * k as f32 + 0.08 * c as f32,
            )
        })
        .into_dyn(),
    );
    let inner = |a: &DiffTensor<f32>, b: &DiffTensor<f32>| -> f32 {
        a.data
            .iter()
            .zip(b.data.iter())
            .map(|(x, y)| x.re * y.re + x.im * y.im)
            .sum()
    };
    let eps = 1e-3_f32;

    // 1. Matrix<f32> Orthogonal
    {
        let mut mat = Matrix::<f32>::new(nfft, 2, 2, MatrixType::Orthogonal).unwrap();
        mat.param[[0, 1]] = 0.4;
        mat.param[[1, 0]] = -0.25;
        let out = mat.forward(&input).unwrap();
        mat.zero_grad();
        let gin = mat.backward(&input, &out, &weights).unwrap();
        let pgrad = mat.gradients()[0].clone();
        for o in 0..2 {
            for i in 0..2 {
                let orig = mat.param[[o, i]];
                mat.param[[o, i]] = orig + eps;
                let lp = inner(&mat.forward(&input).unwrap(), &weights);
                mat.param[[o, i]] = orig - eps;
                let lm = inner(&mat.forward(&input).unwrap(), &weights);
                mat.param[[o, i]] = orig;
                let fd = (lp - lm) / (2.0 * eps);
                assert!(
                    (pgrad[[o, i]] - fd).abs() <= 5e-2 * fd.abs().max(1.0),
                    "Matrix Orthogonal f32 param[{o},{i}]: ana={} fd={fd}",
                    pgrad[[o, i]]
                );
            }
        }
        assert!(
            gin.data
                .iter()
                .all(|c| c.re.is_finite() && c.im.is_finite())
        );
    }

    // 2. ParallelGain<f32>
    {
        let mut pg = ParallelGain::<f32>::new(nfft, 2).unwrap();
        pg.param[0] = 0.7;
        pg.param[1] = -1.2;
        let out = pg.forward(&input).unwrap();
        pg.zero_grad();
        let gin = pg.backward(&input, &out, &weights).unwrap();
        let pgrad = pg.gradients()[0].clone();
        for c in 0..2 {
            let orig = pg.param[c];
            pg.param[c] = orig + eps;
            let lp = inner(&pg.forward(&input).unwrap(), &weights);
            pg.param[c] = orig - eps;
            let lm = inner(&pg.forward(&input).unwrap(), &weights);
            pg.param[c] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            assert!(
                (pgrad[c] - fd).abs() <= 5e-2 * fd.abs().max(1.0),
                "ParallelGain f32 param[{c}]: ana={} fd={fd}",
                pgrad[c]
            );
        }
        assert!(
            gin.data
                .iter()
                .all(|c| c.re.is_finite() && c.im.is_finite())
        );
    }

    // 3. ParallelDelay<f32>
    {
        let mut pd = ParallelDelay::<f32>::new(nfft, 2, 0.5).unwrap();
        pd.param[0] = 0.3;
        pd.param[1] = -0.2;
        let out = pd.forward(&input).unwrap();
        pd.zero_grad();
        let gin = pd.backward(&input, &out, &weights).unwrap();
        let pgrad = pd.gradients()[0].clone();
        for c in 0..2 {
            let orig = pd.param[c];
            pd.param[c] = orig + eps;
            let lp = inner(&pd.forward(&input).unwrap(), &weights);
            pd.param[c] = orig - eps;
            let lm = inner(&pd.forward(&input).unwrap(), &weights);
            pd.param[c] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            assert!(
                (pgrad[c] - fd).abs() <= 5e-2 * fd.abs().max(1.0),
                "ParallelDelay f32 param[{c}]: ana={} fd={fd}",
                pgrad[c]
            );
        }
        assert!(
            gin.data
                .iter()
                .all(|c| c.re.is_finite() && c.im.is_finite())
        );
    }

    // 4. Magnitude in f32
    {
        let mut mag = Magnitude::new(nfft, 2);
        let real_w = DiffTensor::from_array(weights.data.mapv(|z| Complex::new(z.re, 0.0)));
        let out = mag.forward(&input).unwrap();
        let gin = mag.backward(&input, &out, &real_w).unwrap();
        for k in [0, 4, n_bins - 1] {
            let mut xp = input.clone();
            let mut xm = input.clone();
            xp.data[[0, k, 0]].re += eps;
            xm.data[[0, k, 0]].re -= eps;
            let lp = inner(&mag.forward(&xp).unwrap(), &real_w);
            let lm = inner(&mag.forward(&xm).unwrap(), &real_w);
            let fd = (lp - lm) / (2.0 * eps);
            assert!(
                (gin.data[[0, k, 0]].re - fd).abs() <= 5e-2 * fd.abs().max(1.0),
                "Magnitude f32 grad[{k}]: ana={} fd={fd}",
                gin.data[[0, k, 0]].re
            );
        }
    }

    // 5. time_iir in f32: biquad_tdf2, sos_tdf2, ltv_one_pole
    {
        let x = [0.4_f32, -0.6, 0.5, 0.2, -0.3, 0.7, -0.1, 0.3];
        let w = [0.3_f32, -0.4, 0.6, -0.2, 0.5, 0.1, -0.7, 0.4];
        let c = BiquadCoeffs {
            b: [0.25_f32, 0.5, 0.25],
            a: [-0.4_f32, 0.18],
        };
        let init = [0.05_f32, -0.04];
        let (y, _) = biquad_forward_tdf2(&x, c, init);
        let g = biquad_backward_tdf2(&x, &y, &w, c, [0.1, -0.2]);
        let loss = |b0: f32| -> f32 {
            let mut cc = c;
            cc.b[0] = b0;
            let (yy, st) = biquad_forward_tdf2(&x, cc, init);
            yy.iter().zip(&w).map(|(u, v)| u * v).sum::<f32>() + 0.1 * st[0] - 0.2 * st[1]
        };
        let fd_b0 = (loss(c.b[0] + eps) - loss(c.b[0] - eps)) / (2.0 * eps);
        assert!((g.grad_b[0] - fd_b0).abs() <= 5e-2 * fd_b0.abs().max(1.0));

        let sections = [
            c,
            BiquadCoeffs {
                b: [0.3_f32, 0.2, 0.1],
                a: [-0.2_f32, 0.1],
            },
        ];
        let inits = [init, [-0.02_f32, 0.03]];
        let (stages, _) = sos_forward_tdf2(&x, &sections, &inits);
        let sg = sos_backward_tdf2(&x, &stages, &w, &sections, &[[0.0; 2]; 2]);
        assert!(sg.grad_x.iter().all(|v| v.is_finite()));

        let a_ltv = [0.3_f32, -0.4, 0.5, 0.2, -0.3, 0.4, 0.1, -0.2];
        let s_ltv = ltv_one_pole_forward(&a_ltv, &x, 0.1_f32);
        let lg = ltv_one_pole_backward(&a_ltv, &s_ltv, 0.1_f32, &w);
        assert!(lg.grad_a.iter().all(|v| v.is_finite()));
        assert!(lg.grad_b.iter().all(|v| v.is_finite()));
    }

    // 6. Perceptual and multi-scale spectral losses in f32
    {
        let target = DiffTensor::from_array(
            Array3::from_shape_fn((1, n_bins, 2), |(_, k, c)| {
                Complex::new(
                    0.5 + 0.12 * (k as f32 * 0.25 - c as f32).sin(),
                    0.15 * (k as f32 * 0.35 + c as f32).cos(),
                )
            })
            .into_dyn(),
        );
        let check_loss_fd =
            |name: &str, f: &dyn Fn(&DiffTensor<f32>) -> f32, grad: &DiffTensor<f32>| {
                for k in [1, 5, 11] {
                    let mut xp = input.clone();
                    let mut xm = input.clone();
                    xp.data[[0, k, 0]].re += eps;
                    xm.data[[0, k, 0]].re -= eps;
                    let fd = (f(&xp) - f(&xm)) / (2.0 * eps);
                    let ana = grad.data[[0, k, 0]].re;
                    assert!(
                        (ana - fd).abs() <= 5e-2 * fd.abs().max(1.0),
                        "{name} f32 grad[{k}]: ana={ana} fd={fd}"
                    );
                }
            };

        let freqs = bin_frequencies(n_bins, 48_000.0_f32, nfft);
        let g_bark = bark_weighted_loss_backward(&input, &target, &freqs).unwrap();
        check_loss_fd(
            "bark_weighted_loss",
            &|p| bark_weighted_loss(p, &target, &freqs).unwrap(),
            &g_bark,
        );

        let g_erb = erb_weighted_loss_backward(&input, &target, &freqs).unwrap();
        check_loss_fd(
            "erb_weighted_loss",
            &|p| erb_weighted_loss(p, &target, &freqs).unwrap(),
            &g_erb,
        );

        let g_sc = spectral_convergence_loss_backward(&input, &target, 1e-6_f32).unwrap();
        check_loss_fd(
            "spectral_convergence_loss",
            &|p| spectral_convergence_loss(p, &target, 1e-6_f32).unwrap(),
            &g_sc,
        );

        let g_log = log_magnitude_loss_backward(&input, &target, 1e-4_f32).unwrap();
        check_loss_fd(
            "log_magnitude_loss",
            &|p| log_magnitude_loss(p, &target, 1e-4_f32).unwrap(),
            &g_log,
        );

        let g_ms = multi_scale_spectral_loss_backward(&input, &target, &[1, 2, 4]).unwrap();
        check_loss_fd(
            "multi_scale_spectral_loss",
            &|p| multi_scale_spectral_loss(p, &target, &[1, 2, 4]).unwrap(),
            &g_ms,
        );
    }
}
