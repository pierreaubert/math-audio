use math_audio_autodiff::delay::Delay;
use math_audio_autodiff::fft::Fft;
use math_audio_autodiff::gain::{Gain, Magnitude};
use math_audio_autodiff::graph::Graph;
use math_audio_autodiff::iir::biquad::Biquad;
use math_audio_autodiff::recursion::Recursion;
use math_audio_autodiff::tensor::DiffTensor;
use math_audio_iir_fir::BiquadFilterType;
use ndarray::Array3;
use num_complex::{Complex32, Complex64};

fn real_time_fixture_f64(nfft: usize, channels: usize) -> DiffTensor<f64> {
    DiffTensor::from_array(
        Array3::from_shape_fn((1, nfft, channels), |(_, t, c)| {
            let phase = (t as f64) * 0.23 + (c as f64) * 0.7;
            Complex64::new(phase.sin() + 0.3 * (2.1 * phase).cos(), 0.0)
        })
        .into_dyn(),
    )
}

fn spectrum_fixture_f64(nfft: usize, channels: usize) -> DiffTensor<f64> {
    let n_bins = nfft / 2 + 1;
    DiffTensor::from_array(
        Array3::from_shape_fn((1, n_bins, channels), |(_, k, c)| {
            let re = ((k as f64) * 0.31 + (c as f64) * 1.1).cos();
            let im = if k == 0 || (nfft.is_multiple_of(2) && k == nfft / 2) {
                0.0
            } else {
                ((k as f64) * 0.19 - (c as f64) * 0.4).sin()
            };
            Complex64::new(re, im)
        })
        .into_dyn(),
    )
}

fn spectrum_fixture_f32(nfft: usize, channels: usize) -> DiffTensor<f32> {
    let x64 = spectrum_fixture_f64(nfft, channels);
    DiffTensor::from_array(x64.data.mapv(|z| Complex32::new(z.re as f32, z.im as f32)))
}

fn real_inner_product_f64(a: &DiffTensor<f64>, b: &DiffTensor<f64>) -> f64 {
    a.data
        .iter()
        .zip(b.data.iter())
        .map(|(x, y)| x.re * y.re + x.im * y.im)
        .sum()
}

fn real_inner_product_f32(a: &DiffTensor<f32>, b: &DiffTensor<f32>) -> f32 {
    a.data
        .iter()
        .zip(b.data.iter())
        .map(|(x, y)| x.re * y.re + x.im * y.im)
        .sum()
}

/// Rule MA-4: central finite-difference Jacobian verification for a multi-branch
/// `Graph<f64>` DAG combining `Fft` (parameterless ancestor), `Biquad`, `Delay`,
/// `Recursion`, `Gain`, `Add`, and `Magnitude`, plus `skip_non_trainable` parity.
#[test]
fn graph_multibranch_dag_f64_jacobian_and_skip_non_trainable() {
    let nfft = 16;
    let n_bins = nfft / 2 + 1;
    let ch = 2;

    let build_graph = || {
        let mut g = Graph::<f64>::new();
        let inp = g.add_input();
        let fft_node = g.add_module(inp, Box::new(Fft::<f64>::with_channels(nfft, ch)));

        // Branch A: Biquad -> Delay
        let mut bq =
            Biquad::<f64>::new(nfft, 48_000.0, 1, BiquadFilterType::Peak, ch, ch, 12.0).unwrap();
        for o in 0..ch {
            for i in 0..ch {
                bq.param[[0, 0, o, i]] = -0.3 + 0.15 * (o + i) as f64;
                bq.param[[0, 1, o, i]] = 0.2 - 0.1 * o as f64;
                bq.param[[0, 2, o, i]] = 0.4 * if o == i { 1.0 } else { -0.5 };
            }
        }
        let n_bq = g.add_module(fft_node, Box::new(bq));

        let mut del = Delay::<f64>::new(nfft, ch, ch, 0.5).unwrap();
        del.param[[0, 0]] = 0.3;
        del.param[[0, 1]] = -0.2;
        del.param[[1, 0]] = 0.1;
        del.param[[1, 1]] = 0.4;
        let n_del = g.add_module(n_bq, Box::new(del));

        // Branch B: Recursion(Gain, 0.2*Gain)
        let mut ff = Gain::<f64>::new(nfft, ch, ch).unwrap();
        ff.param[[0, 0]] = 0.6;
        ff.param[[0, 1]] = -0.15;
        ff.param[[1, 0]] = 0.2;
        ff.param[[1, 1]] = 0.5;
        let mut fb = Gain::<f64>::new(nfft, ch, ch).unwrap();
        fb.param[[0, 0]] = 0.25;
        fb.param[[0, 1]] = 0.05;
        fb.param[[1, 0]] = -0.08;
        fb.param[[1, 1]] = 0.2;
        let rec = Recursion::new(Box::new(ff), Box::new(fb)).unwrap();
        let n_rec = g.add_module(fft_node, Box::new(rec));

        // Shared sum + Magnitude
        let n_sum = g.add_sum(n_del, n_rec);
        let n_out = g.add_module(n_sum, Box::new(Magnitude::new(nfft, ch)));
        (g, inp, fft_node, n_out)
    };

    let x_time = real_time_fixture_f64(nfft, ch);
    let weights = DiffTensor::from_array(
        Array3::from_shape_fn((1, n_bins, ch), |(_, k, c)| {
            Complex64::new(0.4 + 0.1 * k as f64 - 0.2 * c as f64, 0.0)
        })
        .into_dyn(),
    );

    // Run full backward (skip_non_trainable = false)
    let (mut g_full, inp, _fft_node, out_id) = build_graph();
    let y_full = g_full.forward(&[(inp, x_time.clone())], out_id).unwrap();
    g_full.zero_grad();
    let grads_full = g_full.backward(out_id, &weights, false).unwrap();
    let pgrads_full: Vec<Vec<f64>> = g_full
        .gradients()
        .into_iter()
        .map(|a| a.iter().copied().collect())
        .collect();

    // Run pruned backward (skip_non_trainable = true)
    let (mut g_skip, inp_s, fft_s, out_s) = build_graph();
    let y_skip = g_skip.forward(&[(inp_s, x_time.clone())], out_s).unwrap();
    assert_eq!(y_full.data, y_skip.data);
    g_skip.zero_grad();
    let grads_skip = g_skip.backward(out_s, &weights, true).unwrap();
    assert!(
        grads_skip[inp_s.0].is_none(),
        "skip_non_trainable=true must skip parameterless input ancestor"
    );
    assert!(
        grads_skip[fft_s.0].is_none(),
        "skip_non_trainable=true uses backward_params_only when source has no trainable ancestors"
    );
    let pgrads_skip: Vec<Vec<f64>> = g_skip
        .gradients()
        .into_iter()
        .map(|a| a.iter().copied().collect())
        .collect();
    assert_eq!(pgrads_full.len(), pgrads_skip.len());
    for (a, b) in pgrads_full.iter().zip(pgrads_skip.iter()) {
        for (va, vb) in a.iter().zip(b.iter()) {
            assert!(
                (va - vb).abs() < 1e-12,
                "skip_non_trainable mismatch: {va} vs {vb}"
            );
        }
    }

    // Central FD check for every trainable parameter in the DAG
    let eps = 1e-6;
    for (t_idx, tensor_grads) in pgrads_full.iter().enumerate() {
        for (p_idx, &ana) in tensor_grads.iter().enumerate() {
            let orig = g_full.parameters()[t_idx].as_slice().unwrap()[p_idx];
            g_full.parameters_mut()[t_idx].as_slice_mut().unwrap()[p_idx] = orig + eps;
            let yp = g_full.forward(&[(inp, x_time.clone())], out_id).unwrap();
            let lp = real_inner_product_f64(&yp, &weights);

            g_full.parameters_mut()[t_idx].as_slice_mut().unwrap()[p_idx] = orig - eps;
            let ym = g_full.forward(&[(inp, x_time.clone())], out_id).unwrap();
            let lm = real_inner_product_f64(&ym, &weights);

            g_full.parameters_mut()[t_idx].as_slice_mut().unwrap()[p_idx] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            assert!(
                (ana - fd).abs() <= 1e-5 * fd.abs().max(1.0),
                "param[{t_idx}][{p_idx}]: ana={ana}, fd={fd}"
            );
        }
    }

    // Central FD check for input time-domain samples
    let g_inp = grads_full[inp.0]
        .as_ref()
        .expect("full backward computes input grad");
    for t in [0, 3, 7, 15] {
        for c in 0..ch {
            let mut xp = x_time.clone();
            let mut xm = x_time.clone();
            xp.data[[0, t, c]].re += eps;
            xm.data[[0, t, c]].re -= eps;
            let lp =
                real_inner_product_f64(&g_full.forward(&[(inp, xp)], out_id).unwrap(), &weights);
            let lm =
                real_inner_product_f64(&g_full.forward(&[(inp, xm)], out_id).unwrap(), &weights);
            let fd = (lp - lm) / (2.0 * eps);
            let ana = g_inp.data[[0, t, c]].re;
            assert!(
                (ana - fd).abs() <= 1e-5 * fd.abs().max(1.0),
                "input_grad[0,{t},{c}]: ana={ana}, fd={fd}"
            );
        }
    }
}

/// Rule MA-4: central finite-difference Jacobian verification for `Graph<f32>`
/// multi-branch DAG with `Biquad<f32>`, `Delay<f32>`, `Gain<f32>`, and `Magnitude`.
#[test]
fn graph_multibranch_dag_f32_jacobian_matches_fd() {
    let nfft = 16;
    let n_bins = nfft / 2 + 1;
    let ch = 2;

    let mut g = Graph::<f32>::new();
    let inp = g.add_input();

    let mut bq =
        Biquad::<f32>::new(nfft, 48_000.0, 1, BiquadFilterType::Lowpass, ch, ch, 12.0).unwrap();
    bq.param.fill(0.2_f32);
    let n_bq = g.add_module(inp, Box::new(bq));

    let mut del = Delay::<f32>::new(nfft, ch, ch, 0.5).unwrap();
    del.param.fill(0.15_f32);
    let n_del = g.add_module(inp, Box::new(del));

    let n_sum = g.add_sum(n_bq, n_del);
    let mut gain = Gain::<f32>::new(nfft, ch, ch).unwrap();
    gain.param[[0, 0]] = 0.7;
    gain.param[[0, 1]] = -0.2;
    gain.param[[1, 0]] = 0.3;
    gain.param[[1, 1]] = 0.8;
    let n_gain = g.add_module(n_sum, Box::new(gain));
    let out_id = g.add_module(n_gain, Box::new(Magnitude::new(nfft, ch)));

    let x = spectrum_fixture_f32(nfft, ch);
    let weights = DiffTensor::from_array(
        Array3::from_shape_fn((1, n_bins, ch), |(_, k, c)| {
            Complex32::new(0.5 + 0.05 * k as f32 - 0.1 * c as f32, 0.0)
        })
        .into_dyn(),
    );

    let _y = g.forward(&[(inp, x.clone())], out_id).unwrap();
    g.zero_grad();
    let grads = g.backward(out_id, &weights, false).unwrap();
    let pgrads: Vec<Vec<f32>> = g
        .gradients()
        .into_iter()
        .map(|a| a.iter().copied().collect())
        .collect();

    let eps = 1e-3_f32;
    for (t_idx, tensor_grads) in pgrads.iter().enumerate() {
        for (p_idx, &ana) in tensor_grads.iter().enumerate() {
            let orig = g.parameters()[t_idx].as_slice().unwrap()[p_idx];
            g.parameters_mut()[t_idx].as_slice_mut().unwrap()[p_idx] = orig + eps;
            let lp =
                real_inner_product_f32(&g.forward(&[(inp, x.clone())], out_id).unwrap(), &weights);

            g.parameters_mut()[t_idx].as_slice_mut().unwrap()[p_idx] = orig - eps;
            let lm =
                real_inner_product_f32(&g.forward(&[(inp, x.clone())], out_id).unwrap(), &weights);

            g.parameters_mut()[t_idx].as_slice_mut().unwrap()[p_idx] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            assert!(
                (ana - fd).abs() <= 5e-2 * fd.abs().max(1.0),
                "f32 param[{t_idx}][{p_idx}]: ana={ana}, fd={fd}"
            );
        }
    }

    let g_inp = grads[inp.0].as_ref().expect("input grad");
    assert!(
        g_inp
            .data
            .iter()
            .all(|c| c.re.is_finite() && c.im.is_finite())
    );
    for k in [0, 3, n_bins - 1] {
        let mut xp = x.clone();
        let mut xm = x.clone();
        xp.data[[0, k, 0]].re += eps;
        xm.data[[0, k, 0]].re -= eps;
        let lp = real_inner_product_f32(&g.forward(&[(inp, xp)], out_id).unwrap(), &weights);
        let lm = real_inner_product_f32(&g.forward(&[(inp, xm)], out_id).unwrap(), &weights);
        let fd = (lp - lm) / (2.0 * eps);
        let ana = g_inp.data[[0, k, 0]].re;
        assert!(
            (ana - fd).abs() <= 5e-2 * fd.abs().max(1.0),
            "f32 input_grad[0,{k},0].re: ana={ana}, fd={fd}"
        );
    }
}
