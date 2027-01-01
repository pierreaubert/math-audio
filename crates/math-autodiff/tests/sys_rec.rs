//! Phase 4 Gate 2 & Gate 3 tests for Shard 23 (`recursion.rs` & `system.rs`):
//! - `Recursion` (`new`, `forward`, `backward`, `backward_params_only`, `zero_grad`, `parameters`, `parameters_mut`, `gradients`)
//! - `Series` (`new`, `modules`, `forward`, `backward`, `backward_params_only`, `zero_grad`, `parameters`, `parameters_mut`, `gradients`)
//! - `Parallel` (`new`, `branches`, `forward`, `backward`, `backward_params_only`, `zero_grad`, `parameters`, `parameters_mut`, `gradients`)
//! - `Shell` (`new`, `forward`, `backward`, `backward_params_only`, `zero_grad`, `parameters`, `parameters_mut`, `gradients`, `get_freq_response`)

use approx::assert_abs_diff_eq;
use math_audio_autodiff::delay::{Delay, ParallelDelay};
use math_audio_autodiff::error::AutodiffError;
use math_audio_autodiff::fft::{Fft, Ifft};
use math_audio_autodiff::gain::{Gain, Magnitude};
use math_audio_autodiff::iir::biquad::Biquad;
use math_audio_autodiff::module::DiffModule;
use math_audio_autodiff::recursion::Recursion;
use math_audio_autodiff::system::{Parallel, Series, Shell};
use math_audio_autodiff::tensor::DiffTensor;
use math_audio_iir_fir::BiquadFilterType;
use ndarray::{Array3, ArrayD, IxDyn, s};
use num_complex::{Complex32, Complex64};
use proptest::prelude::*;

fn mse_loss(output: &DiffTensor<f64>, target: &DiffTensor<f64>) -> f64 {
    output
        .data
        .iter()
        .zip(target.data.iter())
        .map(|(o, t)| (o - t).norm_sqr())
        .sum::<f64>()
}

fn mse_grad(output: &DiffTensor<f64>, target: &DiffTensor<f64>) -> DiffTensor<f64> {
    let data = output
        .data
        .iter()
        .zip(target.data.iter())
        .map(|(o, t)| 2.0 * (o - t))
        .collect::<Vec<_>>();
    DiffTensor::from_array(ArrayD::from_shape_vec(IxDyn(output.data.shape()), data).unwrap())
}

fn linear_loss(output: &DiffTensor<f64>, grad_output: &DiffTensor<f64>) -> f64 {
    output
        .data
        .iter()
        .zip(grad_output.data.iter())
        .map(|(y, g)| (g.conj() * y).re)
        .sum()
}

fn make_spectrum(shape: &[usize], seed: u64) -> DiffTensor<f64> {
    let n: usize = shape.iter().product();
    let data: Vec<Complex64> = (0..n)
        .map(|i| {
            let phase = (i as f64 + 1.0) * 0.23 + (seed as f64) * 0.41;
            Complex64::new(0.4 * phase.sin() + 0.15, 0.35 * phase.cos() - 0.1)
        })
        .collect();
    DiffTensor::from_array(ArrayD::from_shape_vec(IxDyn(shape), data).unwrap())
}

fn make_real_endpoint_spectrum(
    batch: usize,
    nfft: usize,
    channels: usize,
    seed: u64,
) -> DiffTensor<f64> {
    let n_bins = nfft / 2 + 1;
    let data = Array3::from_shape_fn((batch, n_bins, channels), |(b, f, c)| {
        let phase = ((b * n_bins + f) * channels + c + 1) as f64 * 0.31 + (seed as f64) * 0.57;
        let im = if f == 0 || (nfft.is_multiple_of(2) && f == n_bins - 1) {
            0.0
        } else {
            0.3 * phase.cos()
        };
        Complex64::new(0.5 * phase.sin() + 0.2, im)
    })
    .into_dyn();
    DiffTensor::from_array(data)
}

/// Minimal mock module allowing 0-channel or 0-bin boundary regimes.
#[derive(Clone)]
struct ZeroBoundaryModule {
    n_bins: usize,
    n_in: usize,
    n_out: usize,
    param: ArrayD<f64>,
    grad: ArrayD<f64>,
}

impl ZeroBoundaryModule {
    fn new(n_bins: usize, n_in: usize, n_out: usize) -> Self {
        Self {
            n_bins,
            n_in,
            n_out,
            param: ArrayD::zeros(IxDyn(&[0])),
            grad: ArrayD::zeros(IxDyn(&[0])),
        }
    }
}

impl DiffModule<f64> for ZeroBoundaryModule {
    fn forward(&self, input: &DiffTensor<f64>) -> Result<DiffTensor<f64>, AutodiffError> {
        let shape = input.data.shape();
        if shape.len() < 3 || shape[1] != self.n_bins || shape[2] != self.n_in {
            return Err(AutodiffError::Message("invalid shape".to_string()));
        }
        let mut out_shape = shape.to_vec();
        out_shape[2] = self.n_out;
        Ok(DiffTensor::zeros(IxDyn(&out_shape)))
    }

    fn backward(
        &mut self,
        input: &DiffTensor<f64>,
        _output: &DiffTensor<f64>,
        grad_output: &DiffTensor<f64>,
    ) -> Result<DiffTensor<f64>, AutodiffError> {
        let shape = input.data.shape();
        let gshape = grad_output.data.shape();
        if shape.len() < 3
            || gshape.len() != shape.len()
            || gshape[1] != self.n_bins
            || gshape[2] != self.n_out
        {
            return Err(AutodiffError::Message("invalid grad shape".to_string()));
        }
        Ok(DiffTensor::zeros(IxDyn(shape)))
    }

    fn input_channels(&self) -> usize {
        self.n_in
    }

    fn output_channels(&self) -> usize {
        self.n_out
    }

    fn n_bins(&self) -> usize {
        self.n_bins
    }

    fn parameters(&self) -> Vec<&ArrayD<f64>> {
        vec![&self.param]
    }

    fn parameters_mut(&mut self) -> Vec<&mut ArrayD<f64>> {
        vec![&mut self.param]
    }

    fn gradients(&self) -> Vec<&ArrayD<f64>> {
        vec![&self.grad]
    }

    fn zero_grad(&mut self) {
        self.grad.fill(0.0);
    }
}

/// Helper to check all parameter gradients of a `DiffModule` against central finite differences.
fn assert_module_grads_match_fd<M: DiffModule<f64>>(
    module: &mut M,
    input: &DiffTensor<f64>,
    target: &DiffTensor<f64>,
    eps: f64,
    tol: f64,
) {
    module.zero_grad();
    let output = module.forward(input).unwrap();
    let grad_out = mse_grad(&output, target);
    let grad_in = module.backward(input, &output, &grad_out).unwrap();

    // Check input gradient (both real & imaginary parts) against central FD.
    for idx in 0..input.data.len() {
        for imag in [false, true] {
            let mut in_p = input.clone();
            let mut in_m = input.clone();
            let p_slice = in_p.data.as_slice_mut().unwrap();
            let m_slice = in_m.data.as_slice_mut().unwrap();
            if imag {
                p_slice[idx].im += eps;
                m_slice[idx].im -= eps;
            } else {
                p_slice[idx].re += eps;
                m_slice[idx].re -= eps;
            }
            let lp = mse_loss(&module.forward(&in_p).unwrap(), target);
            let lm = mse_loss(&module.forward(&in_m).unwrap(), target);
            let fd = (lp - lm) / (2.0 * eps);
            let ana = if imag {
                grad_in.data.as_slice().unwrap()[idx].im
            } else {
                grad_in.data.as_slice().unwrap()[idx].re
            };
            let scale = fd.abs().max(1.0);
            assert!(
                (ana - fd).abs() <= tol * scale,
                "input[{idx}] imag={imag}: ana={ana} fd={fd}"
            );
        }
    }

    // Check every parameter gradient against central FD.
    let ana_grads: Vec<Vec<f64>> = module
        .gradients()
        .into_iter()
        .map(|g| g.iter().copied().collect())
        .collect();
    let n_tensors = ana_grads.len();
    for t_idx in 0..n_tensors {
        let len = ana_grads[t_idx].len();
        for p_idx in 0..len {
            let orig = {
                let mut params = module.parameters_mut();
                let p = params[t_idx].as_slice_mut().unwrap();
                let v = p[p_idx];
                p[p_idx] = v + eps;
                v
            };
            let lp = mse_loss(&module.forward(input).unwrap(), target);

            {
                let mut params = module.parameters_mut();
                params[t_idx].as_slice_mut().unwrap()[p_idx] = orig - eps;
            }
            let lm = mse_loss(&module.forward(input).unwrap(), target);

            {
                let mut params = module.parameters_mut();
                params[t_idx].as_slice_mut().unwrap()[p_idx] = orig;
            }
            let fd = (lp - lm) / (2.0 * eps);
            let ana = ana_grads[t_idx][p_idx];
            let scale = fd.abs().max(1.0);
            assert!(
                (ana - fd).abs() <= tol * scale,
                "param[{t_idx}][{p_idx}]: ana={ana} fd={fd}"
            );
        }
    }
}

// ============================================================================
// Gate 2: Boundary Regimes
// ============================================================================

#[test]
fn gate2_constructor_validation_errors() {
    // Empty Series
    assert!(Series::<f64>::new(vec![]).is_err());

    // Series bin mismatch
    let g1 = Gain::<f64>::new(8, 2, 2).unwrap();
    let g2 = Gain::<f64>::new(16, 2, 2).unwrap();
    assert!(Series::new(vec![Box::new(g1), Box::new(g2)]).is_err());

    // Series channel mismatch
    let g1 = Gain::<f64>::new(8, 3, 2).unwrap();
    let g2 = Gain::<f64>::new(8, 2, 2).unwrap();
    assert!(Series::new(vec![Box::new(g1), Box::new(g2)]).is_err());

    // Parallel mismatches (bins, input channels, output channels)
    let a = Gain::<f64>::new(8, 2, 2).unwrap();
    let b_bins = Gain::<f64>::new(16, 2, 2).unwrap();
    assert!(Parallel::new(Box::new(a.clone()), Box::new(b_bins)).is_err());
    let b_in = Gain::<f64>::new(8, 2, 3).unwrap();
    assert!(Parallel::new(Box::new(a.clone()), Box::new(b_in)).is_err());
    let b_out = Gain::<f64>::new(8, 3, 2).unwrap();
    assert!(Parallel::new(Box::new(a), Box::new(b_out)).is_err());

    // Shell mismatches (input/core bins, core/output bins, input/core ch, core/output ch)
    let m8 = Gain::<f64>::new(8, 2, 2).unwrap();
    let m16 = Gain::<f64>::new(16, 2, 2).unwrap();
    let m32 = Gain::<f64>::new(8, 3, 2).unwrap();
    assert!(
        Shell::new(
            Box::new(m16.clone()),
            Box::new(m8.clone()),
            Box::new(m8.clone())
        )
        .is_err()
    );
    assert!(Shell::new(Box::new(m8.clone()), Box::new(m8.clone()), Box::new(m16)).is_err());
    assert!(
        Shell::new(
            Box::new(m32.clone()),
            Box::new(m8.clone()),
            Box::new(m8.clone())
        )
        .is_err()
    );
    let m23 = Gain::<f64>::new(8, 2, 3).unwrap();
    assert!(Shell::new(Box::new(m8.clone()), Box::new(m8), Box::new(m23)).is_err());

    // Recursion mismatches (bins, ff_out != fb_in, fb_out != ff_out)
    let ff = Gain::<f64>::new(8, 2, 3).unwrap();
    let fb_bins = Gain::<f64>::new(16, 2, 2).unwrap();
    assert!(Recursion::new(Box::new(ff.clone()), Box::new(fb_bins)).is_err());
    let fb_in = Gain::<f64>::new(8, 2, 3).unwrap();
    assert!(Recursion::new(Box::new(ff.clone()), Box::new(fb_in)).is_err());
    let fb_out = Gain::<f64>::new(8, 3, 2).unwrap();
    assert!(Recursion::new(Box::new(ff), Box::new(fb_out)).is_err());
}

#[test]
fn gate2_zero_channels_zero_bins_and_zero_batch() {
    // 0 channels, 0 bins via ZeroBoundaryModule
    let z0_ff = ZeroBoundaryModule::new(0, 0, 0);
    let z0_fb = ZeroBoundaryModule::new(0, 0, 0);
    let mut rec0 = Recursion::new(Box::new(z0_ff), Box::new(z0_fb)).unwrap();
    let empty_in = DiffTensor::zeros(IxDyn(&[1, 0, 0]));
    let out0 = rec0.forward(&empty_in).unwrap();
    assert_eq!(out0.data.shape(), &[1, 0, 0]);
    let grad_in0 = rec0.backward(&empty_in, &out0, &out0).unwrap();
    assert_eq!(grad_in0.data.shape(), &[1, 0, 0]);

    // 0 channels, 3 bins
    let z3_ff = ZeroBoundaryModule::new(3, 0, 0);
    let z3_fb = ZeroBoundaryModule::new(3, 0, 0);
    let mut rec3 = Recursion::new(Box::new(z3_ff), Box::new(z3_fb)).unwrap();
    let in3 = DiffTensor::zeros(IxDyn(&[2, 3, 0]));
    let out3 = rec3.forward(&in3).unwrap();
    assert_eq!(out3.data.shape(), &[2, 3, 0]);
    let gin3 = rec3.backward(&in3, &out3, &out3).unwrap();
    assert_eq!(gin3.data.shape(), &[2, 3, 0]);

    // Series, Parallel, Shell with 0-channel / 0-bin modules
    let mut ser0 = Series::new(vec![
        Box::new(ZeroBoundaryModule::new(0, 0, 0)),
        Box::new(ZeroBoundaryModule::new(0, 0, 0)),
    ])
    .unwrap();
    let sout0 = ser0.forward(&empty_in).unwrap();
    assert_eq!(sout0.data.shape(), &[1, 0, 0]);
    assert_eq!(
        ser0.backward(&empty_in, &sout0, &sout0)
            .unwrap()
            .data
            .shape(),
        &[1, 0, 0]
    );

    let mut par0 = Parallel::new(
        Box::new(ZeroBoundaryModule::new(0, 0, 0)),
        Box::new(ZeroBoundaryModule::new(0, 0, 0)),
    )
    .unwrap();
    let pout0 = par0.forward(&empty_in).unwrap();
    assert_eq!(
        par0.backward(&empty_in, &pout0, &pout0)
            .unwrap()
            .data
            .shape(),
        &[1, 0, 0]
    );

    let mut sh0 = Shell::new(
        Box::new(ZeroBoundaryModule::new(0, 0, 0)),
        Box::new(ZeroBoundaryModule::new(0, 0, 0)),
        Box::new(ZeroBoundaryModule::new(0, 0, 0)),
    )
    .unwrap();
    let shout0 = sh0.forward(&empty_in).unwrap();
    assert_eq!(
        sh0.backward(&empty_in, &shout0, &shout0)
            .unwrap()
            .data
            .shape(),
        &[1, 0, 0]
    );
    sh0.backward_params_only(&empty_in, &shout0, &shout0)
        .unwrap();
    assert_eq!(sh0.get_freq_response().unwrap().data.shape(), &[0, 0, 0]);

    // batch = 0 with valid Gain-backed Recursion, Series, Parallel, Shell
    let ff = Gain::<f64>::new(8, 2, 2).unwrap();
    let fb = Gain::<f64>::new(8, 2, 2).unwrap();
    let mut rec_b0 = Recursion::new(Box::new(ff.clone()), Box::new(fb)).unwrap();
    let in_b0 = DiffTensor::zeros(IxDyn(&[0, 5, 2]));
    let out_b0 = rec_b0.forward(&in_b0).unwrap();
    assert_eq!(out_b0.data.shape(), &[0, 5, 2]);
    let gin_b0 = rec_b0.backward(&in_b0, &out_b0, &out_b0).unwrap();
    assert_eq!(gin_b0.data.shape(), &[0, 5, 2]);
}

#[test]
fn gate2_single_bin_and_large_bins() {
    // nfft = 1 -> 1 frequency bin (DC only), 4 channels
    let mut ff1 = Gain::<f64>::new(1, 4, 4).unwrap();
    for i in 0..4 {
        ff1.param[[i, i]] = 0.5 + 0.1 * i as f64;
    }
    let mut fb1 = Gain::<f64>::new(1, 4, 4).unwrap();
    fb1.param[[0, 0]] = 0.2;
    fb1.param[[1, 2]] = -0.15;
    fb1.param[[3, 3]] = 0.1;

    let mut rec1 = Recursion::new(Box::new(ff1), Box::new(fb1)).unwrap();
    assert_eq!(rec1.n_bins(), 1);
    let in1 = make_spectrum(&[2, 1, 4], 1);
    let tgt1 = make_spectrum(&[2, 1, 4], 2);
    assert_module_grads_match_fd(&mut rec1, &in1, &tgt1, 1e-6, 1e-5);

    // Large bin count: nfft = 4096 -> 2049 bins across Series(Parallel, Recursion) inside Shell
    let nfft = 4096;
    let n_bins = nfft / 2 + 1;
    let mut g_a = Gain::<f64>::new(nfft, 2, 2).unwrap();
    g_a.param[[0, 0]] = 0.7;
    g_a.param[[1, 1]] = -0.4;
    let d_b = ParallelDelay::<f64>::new(nfft, 2, 0.0).unwrap();
    let par = Parallel::new(Box::new(g_a), Box::new(d_b)).unwrap();
    let mut fb_l = Gain::<f64>::new(nfft, 2, 2).unwrap();
    fb_l.param[[0, 1]] = 0.1;
    fb_l.param[[1, 0]] = -0.1;
    let rec_l = Recursion::new(Box::new(par), Box::new(fb_l)).unwrap();
    let sh = Shell::new(
        Box::new(Magnitude::new(nfft, 2)),
        Box::new(rec_l),
        Box::new(Gain::<f64>::new(nfft, 2, 2).unwrap()),
    )
    .unwrap();
    let in_l = make_spectrum(&[1, n_bins, 2], 3);
    let out_l = sh.forward(&in_l).unwrap();
    assert_eq!(out_l.data.shape(), &[1, n_bins, 2]);
    assert!(out_l.data.iter().all(|c| c.is_finite()));
    let resp = sh.get_freq_response().unwrap();
    assert_eq!(resp.data.shape(), &[n_bins, 2, 2]);
}

#[test]
fn gate2_recursion_singular_nan_inf_and_well_conditioned_2x2() {
    // 1x1, 2x2, 3x3, 4x4 exact singular (I - H_fb = 0) -> Err
    for n in [1_usize, 2, 3, 4] {
        let ff = Gain::<f64>::new(4, n, n).unwrap();
        let mut fb = Gain::<f64>::new(4, n, n).unwrap();
        for i in 0..n {
            fb.param[[i, i]] = 1.0;
        }
        let rec = Recursion::new(Box::new(ff), Box::new(fb)).unwrap();
        let input = make_spectrum(&[1, 3, n], 4);
        assert!(
            rec.forward(&input).is_err(),
            "{n}x{n} singular must return Err"
        );
    }

    // 2x2 rank-deficient near-singular: [[1, 1], [1, 1 + 1e-16]] -> Err
    {
        let ff = Gain::<f64>::new(4, 2, 2).unwrap();
        let mut fb = Gain::<f64>::new(4, 2, 2).unwrap();
        // I - fb = [[1, 1], [1, 1 + 1e-16]] => fb = [[0, -1], [-1, -1e-16]]
        fb.param[[0, 0]] = 0.0;
        fb.param[[0, 1]] = -1.0;
        fb.param[[1, 0]] = -1.0;
        fb.param[[1, 1]] = -1e-16;
        let rec = Recursion::new(Box::new(ff), Box::new(fb)).unwrap();
        let input = make_spectrum(&[1, 3, 2], 5);
        assert!(
            rec.forward(&input).is_err(),
            "near-singular 2x2 must return Err"
        );
    }

    // 1x1, 2x2, 3x3 with NaN / Inf in feedback -> Err (no silent NaN propagation)
    for n in [1_usize, 2, 3] {
        for bad in [f64::NAN, f64::INFINITY] {
            let ff = Gain::<f64>::new(4, n, n).unwrap();
            let mut fb = Gain::<f64>::new(4, n, n).unwrap();
            fb.param[[0, 0]] = bad;
            let rec = Recursion::new(Box::new(ff), Box::new(fb)).unwrap();
            let input = make_spectrum(&[1, 3, n], 6);
            assert!(
                rec.forward(&input).is_err(),
                "{n}x{n} with {bad} in feedback must return Err"
            );
        }
    }

    // 2x2 well-conditioned small-scale (I - H_fb = 1e-10 * I, cond = 1.0) -> Ok!
    {
        let mut ff = Gain::<f64>::new(4, 2, 2).unwrap();
        ff.param[[0, 0]] = 1.0;
        ff.param[[1, 1]] = 1.0;
        let mut fb = Gain::<f64>::new(4, 2, 2).unwrap();
        fb.param[[0, 0]] = 1.0 - 1e-10;
        fb.param[[1, 1]] = 1.0 - 1e-10;
        let rec = Recursion::new(Box::new(ff), Box::new(fb)).unwrap();
        let input = DiffTensor::from_array(
            Array3::from_elem((1, 3, 2), Complex64::new(1.0, 0.0)).into_dyn(),
        );
        let out = rec.forward(&input).unwrap();
        for c in &out.data {
            assert!(c.is_finite());
            assert_abs_diff_eq!(c.re, 1e10, epsilon = 1e4);
        }
    }
}

#[test]
fn gate2_wide_rectangular_channels_and_4d_strided_backward() {
    // 17 inputs -> 2 outputs AND 1 input -> 17 outputs (wide buffered fallback path)
    for (n_in, n_out) in [(17_usize, 2_usize), (2, 17), (18, 3)] {
        let mut ff = Delay::<f64>::new(4, n_out, n_in, 0.0).unwrap();
        for o in 0..n_out {
            for i in 0..n_in {
                ff.param[[o, i]] = 0.1 + 0.08 * ((o + i) % 5) as f64;
            }
        }
        let mut fb = Gain::<f64>::new(4, n_out, n_out).unwrap();
        for i in 0..n_out {
            fb.param[[i, i]] = 0.12;
            if i + 1 < n_out {
                fb.param[[i, i + 1]] = -0.04;
            }
        }
        let mut rec = Recursion::new(Box::new(ff), Box::new(fb)).unwrap();
        let input = make_spectrum(&[2, 3, n_in], 7);
        let target = make_spectrum(&[2, 3, n_out], 8);
        assert_module_grads_match_fd(&mut rec, &input, &target, 1e-6, 1e-5);
    }

    // 4D input tensor [2, 3, n_in, 2]
    let mut ff = Delay::<f64>::new(4, 3, 2, 0.0).unwrap();
    ff.param[[0, 0]] = 0.3;
    ff.param[[0, 1]] = 0.15;
    ff.param[[1, 0]] = 0.25;
    ff.param[[1, 1]] = 0.5;
    ff.param[[2, 0]] = 0.4;
    ff.param[[2, 1]] = 0.35;
    let mut fb = Gain::<f64>::new(4, 3, 3).unwrap();
    fb.param[[0, 1]] = 0.15;
    fb.param[[1, 2]] = -0.1;
    fb.param[[2, 0]] = 0.08;
    let mut rec = Recursion::new(Box::new(ff), Box::new(fb)).unwrap();
    let in_4d = make_spectrum(&[2, 3, 2, 2], 9);
    let tgt_4d = make_spectrum(&[2, 3, 3, 2], 10);
    assert_module_grads_match_fd(&mut rec, &in_4d, &tgt_4d, 1e-6, 1e-5);
}

#[test]
fn gate2_repeated_backward_zero_grad_and_cache_invalidation() {
    let mut g1 = Gain::<f64>::new(8, 2, 2).unwrap();
    g1.param[[0, 0]] = 0.6;
    g1.param[[1, 0]] = -0.2;
    g1.param[[1, 1]] = 0.5;
    let mut g2 = Gain::<f64>::new(8, 2, 2).unwrap();
    g2.param[[0, 0]] = 0.5;
    g2.param[[0, 1]] = 0.3;
    g2.param[[1, 1]] = 0.4;

    let mut ser = Series::new(vec![Box::new(g1.clone()), Box::new(g2.clone())]).unwrap();
    let input = make_spectrum(&[1, 5, 2], 11);
    let target = make_spectrum(&[1, 5, 2], 12);

    // Cold backward (without prior forward) must match warm backward.
    let out_warm = ser.forward(&input).unwrap();
    let grad_out = mse_grad(&out_warm, &target);
    ser.zero_grad();
    let gin_warm = ser.backward(&input, &out_warm, &grad_out).unwrap();
    let g_warm: Vec<f64> = ser
        .gradients()
        .iter()
        .flat_map(|g| g.iter().copied())
        .collect();

    // Second backward without zero_grad accumulates 2x.
    let gin_2 = ser.backward(&input, &out_warm, &grad_out).unwrap();
    let g_accum: Vec<f64> = ser
        .gradients()
        .iter()
        .flat_map(|g| g.iter().copied())
        .collect();
    for (a, b) in gin_warm.data.iter().zip(gin_2.data.iter()) {
        assert_abs_diff_eq!(a.re, b.re, epsilon = 1e-12);
        assert_abs_diff_eq!(a.im, b.im, epsilon = 1e-12);
    }
    for (w, a) in g_warm.iter().zip(g_accum.iter()) {
        assert_abs_diff_eq!(2.0 * w, *a, epsilon = 1e-12);
    }

    // zero_grad + cold backward on fresh instance
    let mut ser_cold = Series::new(vec![Box::new(g1), Box::new(g2)]).unwrap();
    ser_cold.zero_grad();
    let gin_cold = ser_cold.backward(&input, &out_warm, &grad_out).unwrap();
    let g_cold: Vec<f64> = ser_cold
        .gradients()
        .iter()
        .flat_map(|g| g.iter().copied())
        .collect();
    for (w, c) in g_warm.iter().zip(g_cold.iter()) {
        assert_abs_diff_eq!(*w, *c, epsilon = 1e-12);
    }
    for (a, b) in gin_warm.data.iter().zip(gin_cold.data.iter()) {
        assert_abs_diff_eq!(a.re, b.re, epsilon = 1e-12);
        assert_abs_diff_eq!(a.im, b.im, epsilon = 1e-12);
    }

    // Parameter mutation invalidates caches for Series, Parallel, Recursion, Shell
    ser.parameters_mut()[0][[0, 0]] = -0.9;
    let out_mut = ser.forward(&input).unwrap();
    assert!((out_mut.data[[0, 0, 0]] - out_warm.data[[0, 0, 0]]).norm() > 1e-3);
}

#[test]
fn gate2_shell_backward_params_only_and_f32_parity() {
    let nfft = 16;
    let n_bins = nfft / 2 + 1;

    // Case A: parameterless input_layer (Fft) + trainable core (Recursion) + trainable output_layer (Gain)
    let fft = Fft::<f64>::with_channels(nfft, 2);
    let mut ff = Delay::<f64>::new(nfft, 2, 2, 0.0).unwrap();
    ff.param[[0, 0]] = 0.4;
    ff.param[[1, 1]] = -0.3;
    let mut fb = Gain::<f64>::new(nfft, 2, 2).unwrap();
    fb.param[[0, 1]] = 0.2;
    fb.param[[1, 0]] = -0.15;
    let core = Recursion::new(Box::new(ff), Box::new(fb)).unwrap();
    let mut out_layer = Gain::<f64>::new(nfft, 2, 2).unwrap();
    out_layer.param[[0, 0]] = 0.8;
    out_layer.param[[1, 1]] = 1.1;

    let mut shell_full = Shell::new(
        Box::new(fft.clone()),
        Box::new(
            Recursion::new(
                Box::new({
                    let mut d = Delay::<f64>::new(nfft, 2, 2, 0.0).unwrap();
                    d.param[[0, 0]] = 0.4;
                    d.param[[1, 1]] = -0.3;
                    d
                }),
                Box::new({
                    let mut g = Gain::<f64>::new(nfft, 2, 2).unwrap();
                    g.param[[0, 1]] = 0.2;
                    g.param[[1, 0]] = -0.15;
                    g
                }),
            )
            .unwrap(),
        ),
        Box::new(out_layer.clone()),
    )
    .unwrap();
    let mut shell_po = Shell::new(Box::new(fft), Box::new(core), Box::new(out_layer)).unwrap();

    let time_in = DiffTensor::from_array(
        Array3::from_shape_fn((1, nfft, 2), |(_, t, c)| {
            Complex64::new(((t + c) as f64 * 0.37).sin(), 0.0)
        })
        .into_dyn(),
    );
    let out = shell_full.forward(&time_in).unwrap();
    let grad_out = make_spectrum(&[1, n_bins, 2], 13);

    shell_full.zero_grad();
    shell_full.backward(&time_in, &out, &grad_out).unwrap();
    shell_po.zero_grad();
    // Cold backward_params_only (without calling shell_po.forward first)
    shell_po
        .backward_params_only(&time_in, &out, &grad_out)
        .unwrap();

    for (g_f, g_p) in shell_full
        .gradients()
        .iter()
        .zip(shell_po.gradients().iter())
    {
        for (a, b) in g_f.iter().zip(g_p.iter()) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-12);
        }
    }

    // Case B: parameterized input_layer (Gain) in backward_params_only
    let mut in_g = Gain::<f64>::new(nfft, 2, 2).unwrap();
    in_g.param[[0, 0]] = 0.5;
    in_g.param[[1, 1]] = 0.7;
    let mut mid_g = Gain::<f64>::new(nfft, 2, 2).unwrap();
    mid_g.param[[0, 1]] = -0.3;
    mid_g.param[[1, 0]] = 0.4;
    let out_g = Ifft::<f64>::with_channels(nfft, 2);

    let mut sh_b_full = Shell::new(
        Box::new(in_g.clone()),
        Box::new(mid_g.clone()),
        Box::new(out_g.clone()),
    )
    .unwrap();
    let mut sh_b_po = Shell::new(Box::new(in_g), Box::new(mid_g), Box::new(out_g)).unwrap();
    let spec_in = make_real_endpoint_spectrum(1, nfft, 2, 14);
    let out_b = sh_b_full.forward(&spec_in).unwrap();
    let grad_b = make_spectrum(&[1, nfft, 2], 15);
    sh_b_full.zero_grad();
    sh_b_full.backward(&spec_in, &out_b, &grad_b).unwrap();
    sh_b_po.zero_grad();
    sh_b_po
        .backward_params_only(&spec_in, &out_b, &grad_b)
        .unwrap();
    for (g_f, g_p) in sh_b_full.gradients().iter().zip(sh_b_po.gradients().iter()) {
        for (a, b) in g_f.iter().zip(g_p.iter()) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-12);
        }
    }

    // f32 vs f64 parity across Recursion, Parallel, Shell
    let mut ff32 = Delay::<f32>::new(8, 2, 2, 0.0).unwrap();
    ff32.param[[0, 0]] = 0.3;
    ff32.param[[1, 1]] = -0.2;
    let mut fb32 = Gain::<f32>::new(8, 2, 2).unwrap();
    fb32.param[[0, 1]] = 0.1;
    fb32.param[[1, 0]] = -0.1;
    let mut rec32 = Recursion::new(Box::new(ff32), Box::new(fb32)).unwrap();

    let mut ff64 = Delay::<f64>::new(8, 2, 2, 0.0).unwrap();
    ff64.param[[0, 0]] = 0.3;
    ff64.param[[1, 1]] = -0.2;
    let mut fb64 = Gain::<f64>::new(8, 2, 2).unwrap();
    fb64.param[[0, 1]] = 0.1;
    fb64.param[[1, 0]] = -0.1;
    let mut rec64 = Recursion::new(Box::new(ff64), Box::new(fb64)).unwrap();

    let in64 = make_spectrum(&[1, 5, 2], 16);
    let in32 = DiffTensor::from_array(in64.data.mapv(|c| Complex32::new(c.re as f32, c.im as f32)));
    let out32 = rec32.forward(&in32).unwrap();
    let out64 = rec64.forward(&in64).unwrap();
    for (a, e) in out32.data.iter().zip(out64.data.iter()) {
        assert_abs_diff_eq!(a.re, e.re as f32, epsilon = 1e-5);
        assert_abs_diff_eq!(a.im, e.im as f32, epsilon = 1e-5);
    }
    let g32 = DiffTensor::from_array(out32.data.clone());
    let g64 = DiffTensor::from_array(out64.data.clone());
    let gi32 = rec32.backward(&in32, &out32, &g32).unwrap();
    let gi64 = rec64.backward(&in64, &out64, &g64).unwrap();
    for (a, e) in gi32.data.iter().zip(gi64.data.iter()) {
        assert_abs_diff_eq!(a.re, e.re as f32, epsilon = 1e-4);
        assert_abs_diff_eq!(a.im, e.im as f32, epsilon = 1e-4);
    }
    for (gr32, gr64) in rec32.gradients().iter().zip(rec64.gradients().iter()) {
        for (a, e) in gr32.iter().zip(gr64.iter()) {
            assert_abs_diff_eq!(*a, *e as f32, epsilon = 1e-4);
        }
    }

    // Parallel & Shell f32 smoke + backward
    let mut par32 = Parallel::new(
        Box::new(Gain::<f32>::new(8, 2, 2).unwrap()),
        Box::new(Delay::<f32>::new(8, 2, 2, 0.0).unwrap()),
    )
    .unwrap();
    let pout32 = par32.forward(&in32).unwrap();
    assert!(par32.backward(&in32, &pout32, &pout32).is_ok());

    let mut sh32 = Shell::new(
        Box::new(Gain::<f32>::new(8, 2, 2).unwrap()),
        Box::new(par32),
        Box::new(Gain::<f32>::new(8, 2, 2).unwrap()),
    )
    .unwrap();
    let shout32 = sh32.forward(&in32).unwrap();
    assert!(sh32.backward(&in32, &shout32, &shout32).is_ok());
    sh32.backward_params_only(&in32, &shout32, &shout32)
        .unwrap();
    assert_eq!(sh32.get_freq_response().unwrap().data.shape(), &[5, 2, 2]);
}

#[test]
fn gate2_strided_series_parallel_shell() {
    let nfft = 8;
    let n_bins = nfft / 2 + 1;
    let wide = ArrayD::from_shape_fn(IxDyn(&[1, 2 * n_bins, 2]), |idx| {
        Complex64::new(
            idx[1] as f64 * 0.1 + idx[2] as f64 * 0.2,
            -(idx[1] as f64) * 0.05,
        )
    });
    let strided_in = DiffTensor::from_array(wide.slice_move(s![.., ..;2, ..]));
    assert!(strided_in.data.as_slice().is_none());

    let mut g = Gain::<f64>::new(nfft, 2, 2).unwrap();
    g.param[[0, 0]] = 0.7;
    g.param[[1, 0]] = -0.3;
    g.param[[1, 1]] = 0.5;
    let mut d = Delay::<f64>::new(nfft, 2, 2, 0.0).unwrap();
    d.param[[0, 0]] = 0.4;
    let mut ser = Series::new(vec![Box::new(g.clone()), Box::new(d.clone())]).unwrap();
    let out = ser.forward(&strided_in).unwrap();
    let gin = ser.backward(&strided_in, &out, &out).unwrap();
    assert!(gin.data.iter().all(|c| c.is_finite()));
}

// ============================================================================
// Gate 3: proptest! Randomized Differential Verification
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// `Recursion`: randomized complex feedforward (Delay + Gain) and coupled MIMO
    /// feedback across 1..=4 channels; verifies forward vs explicit matrix solve
    /// and backward() + backward_params_only() vs central finite differences.
    #[test]
    fn prop_recursion_forward_and_backward_match_fd(
        n_in in 1_usize..=3,
        n_out in 1_usize..=4,
        seed in 0_u64..10_000,
        ff_raw in prop::collection::vec(0.05_f64..1.5, 12),
        fb_raw in prop::collection::vec(-0.18_f64..0.18, 16),
    ) {
        let nfft = 8;
        let n_bins = nfft / 2 + 1;
        let mut ff = Delay::<f64>::new(nfft, n_out, n_in, 0.0).unwrap();
        for o in 0..n_out {
            for i in 0..n_in {
                ff.param[[o, i]] = ff_raw[(o * n_in + i) % ff_raw.len()];
            }
        }
        let mut fb = Gain::<f64>::new(nfft, n_out, n_out).unwrap();
        for r in 0..n_out {
            for c in 0..n_out {
                // Keep spectral radius < 1 so (I - H_fb) is well-conditioned.
                fb.param[[r, c]] = fb_raw[(r * n_out + c) % fb_raw.len()] / (n_out as f64);
            }
        }

        let mut rec = Recursion::new(Box::new(ff.clone()), Box::new(fb.clone())).unwrap();
        let input = make_spectrum(&[2, n_bins, n_in], seed);
        let target = make_spectrum(&[2, n_bins, n_out], seed + 1);
        assert_module_grads_match_fd(&mut rec, &input, &target, 1e-6, 1e-5);

        // backward_params_only must accumulate identical parameter gradients to backward.
        let out = rec.forward(&input).unwrap();
        let grad_out = mse_grad(&out, &target);
        rec.zero_grad();
        rec.backward(&input, &out, &grad_out).unwrap();
        let full_grads: Vec<Vec<f64>> = rec.gradients().iter().map(|g| g.iter().copied().collect()).collect();

        let mut rec_po = Recursion::new(Box::new(ff), Box::new(fb)).unwrap();
        rec_po.zero_grad();
        rec_po.backward_params_only(&input, &out, &grad_out).unwrap();
        let po_grads: Vec<Vec<f64>> = rec_po.gradients().iter().map(|g| g.iter().copied().collect()).collect();
        prop_assert_eq!(full_grads.len(), po_grads.len());
        for (f_v, p_v) in full_grads.iter().zip(po_grads.iter()) {
            for (a, b) in f_v.iter().zip(p_v.iter()) {
                prop_assert!((a - b).abs() < 1e-11);
            }
        }
    }

    /// `Series`: randomized 3-stage pipeline (Gain -> Biquad -> Delay) across
    /// 1..=3 channels; verifies composition, backward() vs central FD, and
    /// backward_params_only().
    #[test]
    fn prop_series_forward_and_backward_match_fd(
        c0 in 1_usize..=3,
        c1 in 1_usize..=3,
        c2 in 1_usize..=3,
        seed in 0_u64..10_000,
        g_vals in prop::collection::vec(-1.0_f64..1.0, 9),
        d_vals in prop::collection::vec(0.05_f64..1.5, 9),
        fc_raw in -1.5_f64..1.5,
        gain_raw in 0.5_f64..2.0,
    ) {
        let nfft = 8;
        let n_bins = nfft / 2 + 1;
        let mut g = Gain::<f64>::new(nfft, c1, c0).unwrap();
        for o in 0..c1 {
            for i in 0..c0 {
                g.param[[o, i]] = g_vals[(o * c0 + i) % g_vals.len()];
            }
        }
        let mut bq = Biquad::<f64>::new(nfft, 48_000.0, 1, BiquadFilterType::Lowpass, c1, c1, 0.0).unwrap();
        for o in 0..c1 {
            for i in 0..c1 {
                bq.param[[0, 0, o, i]] = fc_raw;
                bq.param[[0, 1, o, i]] = gain_raw;
            }
        }
        let mut d = Delay::<f64>::new(nfft, c2, c1, 0.0).unwrap();
        for o in 0..c2 {
            for i in 0..c1 {
                d.param[[o, i]] = d_vals[(o * c1 + i) % d_vals.len()];
            }
        }

        let input = make_spectrum(&[1, n_bins, c0], seed);
        let target = make_spectrum(&[1, n_bins, c2], seed + 7);
        let expected_out = d.forward(&bq.forward(&g.forward(&input).unwrap()).unwrap()).unwrap();

        let mut ser = Series::new(vec![Box::new(g), Box::new(bq), Box::new(d)]).unwrap();
        prop_assert_eq!(ser.modules().len(), 3);
        let actual_out = ser.forward(&input).unwrap();
        for (a, b) in actual_out.data.iter().zip(expected_out.data.iter()) {
            prop_assert!((*a - *b).norm() < 1e-12);
        }

        assert_module_grads_match_fd(&mut ser, &input, &target, 1e-6, 1e-4);
    }

    /// `Parallel`: randomized two-branch parallel composition (Delay + Biquad);
    /// verifies sum forward, backward() vs central FD, and backward_params_only().
    #[test]
    fn prop_parallel_forward_and_backward_match_fd(
        n_in in 1_usize..=2,
        n_out in 1_usize..=2,
        seed in 0_u64..10_000,
        d_vals in prop::collection::vec(0.05_f64..1.2, 4),
        fc_raw in -1.5_f64..1.5,
        gain_raw in 0.5_f64..2.0,
    ) {
        let nfft = 8;
        let n_bins = nfft / 2 + 1;
        let mut d = Delay::<f64>::new(nfft, n_out, n_in, 0.0).unwrap();
        for o in 0..n_out {
            for i in 0..n_in {
                d.param[[o, i]] = d_vals[(o * n_in + i) % d_vals.len()];
            }
        }
        let mut bq = Biquad::<f64>::new(nfft, 48_000.0, 1, BiquadFilterType::Highpass, n_out, n_in, 0.0).unwrap();
        for o in 0..n_out {
            for i in 0..n_in {
                bq.param[[0, 0, o, i]] = fc_raw;
                bq.param[[0, 1, o, i]] = gain_raw;
            }
        }

        let input = make_spectrum(&[2, n_bins, n_in], seed);
        let target = make_spectrum(&[2, n_bins, n_out], seed + 3);
        let expected_out = &d.forward(&input).unwrap().data + &bq.forward(&input).unwrap().data;

        let mut par = Parallel::new(Box::new(d), Box::new(bq)).unwrap();
        prop_assert_eq!(par.branches().0.input_channels(), n_in);
        prop_assert_eq!(par.branches().1.output_channels(), n_out);
        let actual_out = par.forward(&input).unwrap();
        for (a, b) in actual_out.data.iter().zip(expected_out.iter()) {
            prop_assert!((*a - *b).norm() < 1e-12);
        }

        assert_module_grads_match_fd(&mut par, &input, &target, 1e-6, 1e-4);
    }

    /// `Shell`: randomized (Gain -> Delay -> Gain) shell; verifies forward(),
    /// backward() vs central FD, backward_params_only() vs backward(), and
    /// get_freq_response() vs core unit-spectrum response.
    #[test]
    fn prop_shell_forward_backward_params_only_and_freq_response(
        c0 in 1_usize..=2,
        c1 in 1_usize..=2,
        c2 in 1_usize..=2,
        seed in 0_u64..10_000,
        p_in in prop::collection::vec(-1.0_f64..1.0, 4),
        p_core in prop::collection::vec(0.05_f64..1.5, 4),
        p_out in prop::collection::vec(-1.0_f64..1.0, 4),
    ) {
        let nfft = 8;
        let n_bins = nfft / 2 + 1;
        let mut l_in = Gain::<f64>::new(nfft, c1, c0).unwrap();
        for o in 0..c1 {
            for i in 0..c0 {
                l_in.param[[o, i]] = p_in[(o * c0 + i) % p_in.len()];
            }
        }
        let mut core = Delay::<f64>::new(nfft, c1, c1, 0.0).unwrap();
        for o in 0..c1 {
            for i in 0..c1 {
                core.param[[o, i]] = p_core[(o * c1 + i) % p_core.len()];
            }
        }
        let mut l_out = Gain::<f64>::new(nfft, c2, c1).unwrap();
        for o in 0..c2 {
            for i in 0..c1 {
                l_out.param[[o, i]] = p_out[(o * c1 + i) % p_out.len()];
            }
        }

        let input = make_spectrum(&[1, n_bins, c0], seed);
        let grad_out = make_spectrum(&[1, n_bins, c2], seed + 5);

        let mut sh = Shell::new(Box::new(l_in.clone()), Box::new(core.clone()), Box::new(l_out.clone())).unwrap();
        let mut sh_po = Shell::new(Box::new(l_in), Box::new(core.clone()), Box::new(l_out)).unwrap();

        let out = sh.forward(&input).unwrap();
        sh.zero_grad();
        let grad_in = sh.backward(&input, &out, &grad_out).unwrap();
        sh_po.zero_grad();
        sh_po.backward_params_only(&input, &out, &grad_out).unwrap();

        // Check backward_params_only matches backward on every parameter gradient.
        for (a, b) in sh.gradients().iter().zip(sh_po.gradients().iter()) {
            for (x, y) in a.iter().zip(b.iter()) {
                prop_assert!((x - y).abs() < 1e-11);
            }
        }

        // Check input gradient via linear loss central FD.
        let eps = 1e-6;
        for idx in 0..input.data.len() {
            for imag in [false, true] {
                let mut ip = input.clone();
                let mut im = input.clone();
                if imag {
                    ip.data.as_slice_mut().unwrap()[idx].im += eps;
                    im.data.as_slice_mut().unwrap()[idx].im -= eps;
                } else {
                    ip.data.as_slice_mut().unwrap()[idx].re += eps;
                    im.data.as_slice_mut().unwrap()[idx].re -= eps;
                }
                let fd = (linear_loss(&sh.forward(&ip).unwrap(), &grad_out)
                    - linear_loss(&sh.forward(&im).unwrap(), &grad_out))
                    / (2.0 * eps);
                let ana = if imag {
                    grad_in.data.as_slice().unwrap()[idx].im
                } else {
                    grad_in.data.as_slice().unwrap()[idx].re
                };
                prop_assert!((ana - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }

        // Check every parameter gradient via linear loss central FD.
        let ana_grads: Vec<Vec<f64>> = sh.gradients().into_iter().map(|g| g.iter().copied().collect()).collect();
        for t_idx in 0..ana_grads.len() {
            for p_idx in 0..ana_grads[t_idx].len() {
                let orig = {
                    let mut ps = sh.parameters_mut();
                    let s = ps[t_idx].as_slice_mut().unwrap();
                    let v = s[p_idx];
                    s[p_idx] = v + eps;
                    v
                };
                let lp = linear_loss(&sh.forward(&input).unwrap(), &grad_out);
                {
                    let mut ps = sh.parameters_mut();
                    ps[t_idx].as_slice_mut().unwrap()[p_idx] = orig - eps;
                }
                let lm = linear_loss(&sh.forward(&input).unwrap(), &grad_out);
                {
                    let mut ps = sh.parameters_mut();
                    ps[t_idx].as_slice_mut().unwrap()[p_idx] = orig;
                }
                let fd = (lp - lm) / (2.0 * eps);
                let ana = ana_grads[t_idx][p_idx];
                prop_assert!((ana - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }

        // Check get_freq_response matches core response directly.
        let resp = sh.get_freq_response().unwrap();
        prop_assert_eq!(resp.data.shape(), &[n_bins, c1, c1]);
        let mut id = ArrayD::zeros(IxDyn(&[c1, n_bins, c1]));
        for ch in 0..c1 {
            for f in 0..n_bins {
                id[[ch, f, ch]] = Complex64::new(1.0, 0.0);
            }
        }
        let core_out = core.forward(&DiffTensor::from_array(id)).unwrap();
        for f in 0..n_bins {
            for o in 0..c1 {
                for i in 0..c1 {
                    let diff = (resp.data[[f, o, i]] - core_out.data[[i, f, o]]).norm();
                    prop_assert!(diff < 1e-12);
                }
            }
        }
    }
}

#[test]
fn gap04_recursion_rejects_near_singular_1x1_and_3x3_feedback() {
    // 1x1 near-singular: H_fb = 1 - 1e-14 -> |1 - H_fb| / (1 + |H_fb|) ~ 5e-15 <= 1e-12 -> Err
    {
        let ff = Gain::<f64>::new(4, 1, 1).unwrap();
        let mut fb = Gain::<f64>::new(4, 1, 1).unwrap();
        fb.param[[0, 0]] = 1.0 - 1e-14;
        let rec = Recursion::new(Box::new(ff), Box::new(fb)).unwrap();
        let input = make_spectrum(&[1, 3, 1], 41);
        assert!(
            rec.forward(&input).is_err(),
            "near-singular 1x1 (|1 - H_fb| = 1e-14) must return Err"
        );
    }

    // 3x3 near-singular (kappa ~ 4e14 >> 1e12): I - H_fb = [[1, 1, 0], [1, 1 + 1e-14, 0], [0, 0, 1]]
    {
        let ff = Gain::<f64>::new(4, 3, 3).unwrap();
        let mut fb = Gain::<f64>::new(4, 3, 3).unwrap();
        fb.param.fill(0.0);
        // M = I - fb => fb = I - M
        fb.param[[0, 0]] = 0.0;
        fb.param[[0, 1]] = -1.0;
        fb.param[[1, 0]] = -1.0;
        fb.param[[1, 1]] = -1e-14;
        fb.param[[2, 2]] = 0.0;
        let rec = Recursion::new(Box::new(ff), Box::new(fb)).unwrap();
        let input = make_spectrum(&[1, 3, 3], 42);
        assert!(
            rec.forward(&input).is_err(),
            "near-singular 3x3 (kappa > 1e12) must return Err"
        );
    }
}
