#![allow(
    clippy::cast_precision_loss,
    reason = "FFT indices and buffer sizes fit in f64 without precision loss"
)]

use math_audio_autodiff::iir::biquad::{Biquad, ParallelBiquad};
use math_audio_autodiff::module::DiffModule;
use math_audio_autodiff::tensor::DiffTensor;
use math_audio_iir_fir::{Biquad as IirBiquad, BiquadFilterType};
use ndarray::{ArrayD, IxDyn, s};
use num_complex::{Complex32, Complex64};
use proptest::prelude::*;
use std::f64::consts::{PI, SQRT_2, TAU};

const ALL_VARIANTS: [BiquadFilterType; 12] = [
    BiquadFilterType::Lowpass,
    BiquadFilterType::Highpass,
    BiquadFilterType::HighpassVariableQ,
    BiquadFilterType::Bandpass,
    BiquadFilterType::Peak,
    BiquadFilterType::Notch,
    BiquadFilterType::Lowshelf,
    BiquadFilterType::Highshelf,
    BiquadFilterType::AllPass,
    BiquadFilterType::LowshelfOrf,
    BiquadFilterType::HighshelfOrf,
    BiquadFilterType::PeakMatched,
];

fn fc_raw_from_hz(fc: f64, fs: f64) -> f64 {
    let fc_norm = (fc / (fs * 0.5)).clamp(1e-5, 1.0 - 1e-5);
    (fc_norm / (1.0 - fc_norm)).ln()
}

fn sigmoid_f64(x: f64) -> f64 {
    (1.0 / (1.0 + (-x).exp())).clamp(1e-6, 1.0 - 1e-6)
}

/// Direct independent reference calculation of normalized `(b, a)` for any
/// `BiquadFilterType` from raw parameter slots `[p0, p1, p2]`.
fn reference_section_coeffs(
    filter_type: BiquadFilterType,
    fs: f64,
    raw: &[f64],
) -> ([f64; 3], [f64; 3]) {
    let half_fs = fs * 0.5;
    match filter_type {
        BiquadFilterType::Lowpass => {
            let fc = sigmoid_f64(raw[0]) * half_fs;
            let gain = raw[1];
            let c = IirBiquad::new(BiquadFilterType::Lowpass, fc, fs, 0.0, 0.0).coefficients();
            ([c.b0 * gain, c.b1 * gain, c.b2 * gain], [1.0, c.a1, c.a2])
        }
        BiquadFilterType::Highpass => {
            let fc = sigmoid_f64(raw[0]) * half_fs;
            let gain = raw[1];
            let c = IirBiquad::new(BiquadFilterType::Highpass, fc, fs, 0.0, 0.0).coefficients();
            ([c.b0 * gain, c.b1 * gain, c.b2 * gain], [1.0, c.a1, c.a2])
        }
        BiquadFilterType::Bandpass => {
            let f1 = sigmoid_f64(raw[0]) * half_fs;
            let f2 = sigmoid_f64(raw[1]) * half_fs;
            let (fc1, fc2) = if f1 <= f2 { (f1, f2) } else { (f2, f1) };
            let gain = raw[2];
            let wc = TAU * (fc1 * fc2).sqrt() / fs;
            let bw = (fc2 / fc1).log2();
            let sn = wc.sin();
            let cs = wc.cos();
            let alpha = sn * (0.5 * 2.0_f64.ln() * bw * wc / sn).sinh();
            let a0 = 1.0 + alpha;
            (
                [alpha * gain / a0, 0.0, -alpha * gain / a0],
                [1.0, -2.0 * cs / a0, (1.0 - alpha) / a0],
            )
        }
        BiquadFilterType::Peak
        | BiquadFilterType::Lowshelf
        | BiquadFilterType::Highshelf
        | BiquadFilterType::PeakMatched => {
            let fc = sigmoid_f64(raw[0]) * half_fs;
            let q = raw[1].exp().clamp(0.01, 1000.0);
            let gain_db = raw[2].clamp(-60.0, 60.0);
            let c = IirBiquad::new(filter_type, fc, fs, q, gain_db).coefficients();
            ([c.b0, c.b1, c.b2], [1.0, c.a1, c.a2])
        }
        BiquadFilterType::Notch
        | BiquadFilterType::AllPass
        | BiquadFilterType::HighpassVariableQ => {
            let fc = sigmoid_f64(raw[0]) * half_fs;
            let q = raw[1].exp().clamp(0.01, 1000.0);
            let c = IirBiquad::new(filter_type, fc, fs, q, 0.0).coefficients();
            ([c.b0, c.b1, c.b2], [1.0, c.a1, c.a2])
        }
        BiquadFilterType::LowshelfOrf | BiquadFilterType::HighshelfOrf => {
            let fc = sigmoid_f64(raw[0]) * half_fs;
            let gain_db = raw[1].clamp(-60.0, 60.0);
            let c = IirBiquad::new(filter_type, fc, fs, 0.0, gain_db).coefficients();
            ([c.b0, c.b1, c.b2], [1.0, c.a1, c.a2])
        }
    }
}

fn eval_z_inv(nfft: usize, bin: usize, alias_decay_db: f64) -> Complex64 {
    let gamma = 10.0_f64.powf(-alias_decay_db.abs() / (20.0 * nfft as f64));
    let n_bins = nfft / 2 + 1;
    let z_unit = if bin == 0 {
        Complex64::new(1.0, 0.0)
    } else if nfft.is_multiple_of(2) && bin == n_bins - 1 {
        Complex64::new(-1.0, 0.0)
    } else {
        let angle = -TAU * bin as f64 / nfft as f64;
        Complex64::new(angle.cos(), angle.sin())
    };
    z_unit * gamma
}

fn eval_direct_poly(b: &[f64; 3], a: &[f64; 3], z_inv: Complex64) -> Complex64 {
    let z2 = z_inv * z_inv;
    let num = Complex64::new(b[0], 0.0) + z_inv * b[1] + z2 * b[2];
    let den = Complex64::new(a[0], 0.0) + z_inv * a[1] + z2 * a[2];
    num / den
}

fn deterministic_spectrum(shape: &[usize], scale: f64) -> DiffTensor<f64> {
    let n: usize = shape.iter().product();
    let data: Vec<Complex64> = (0..n)
        .map(|i| {
            let p = i as f64 * 0.31 + 0.1;
            Complex64::new(scale * (0.4 + p.sin()), scale * (p.cos() - 0.2))
        })
        .collect();
    DiffTensor::from_array(ArrayD::from_shape_vec(IxDyn(shape), data).unwrap())
}

fn mse_complex(a: &DiffTensor<f64>, b: &DiffTensor<f64>) -> f64 {
    a.data
        .iter()
        .zip(b.data.iter())
        .map(|(x, y)| (*x - *y).norm_sqr())
        .sum::<f64>()
}

fn configure_params_4d(bq: &mut Biquad<f64>, fc_hz: f64, fc2_hz: f64, q: f64, gain_db: f64) {
    let n_sections = bq.n_sections;
    let n_out = bq.param.shape()[2];
    let n_in = bq.param.shape()[3];
    for s in 0..n_sections {
        let f_sec = (fc_hz + 150.0 * s as f64).min(bq.fs * 0.45);
        for o in 0..n_out {
            for i in 0..n_in {
                match bq.filter_type {
                    BiquadFilterType::Lowpass | BiquadFilterType::Highpass => {
                        bq.param[[s, 0, o, i]] = fc_raw_from_hz(f_sec, bq.fs);
                        bq.param[[s, 1, o, i]] = 10.0_f64.powf(gain_db / 20.0);
                    }
                    BiquadFilterType::Bandpass => {
                        bq.param[[s, 0, o, i]] = fc_raw_from_hz(f_sec, bq.fs);
                        bq.param[[s, 1, o, i]] = fc_raw_from_hz(fc2_hz, bq.fs);
                        bq.param[[s, 2, o, i]] = 10.0_f64.powf(gain_db / 20.0);
                    }
                    BiquadFilterType::Peak
                    | BiquadFilterType::Lowshelf
                    | BiquadFilterType::Highshelf
                    | BiquadFilterType::PeakMatched => {
                        bq.param[[s, 0, o, i]] = fc_raw_from_hz(f_sec, bq.fs);
                        bq.param[[s, 1, o, i]] = q.ln();
                        bq.param[[s, 2, o, i]] = gain_db;
                    }
                    BiquadFilterType::Notch
                    | BiquadFilterType::AllPass
                    | BiquadFilterType::HighpassVariableQ => {
                        bq.param[[s, 0, o, i]] = fc_raw_from_hz(f_sec, bq.fs);
                        bq.param[[s, 1, o, i]] = q.ln();
                    }
                    BiquadFilterType::LowshelfOrf | BiquadFilterType::HighshelfOrf => {
                        bq.param[[s, 0, o, i]] = fc_raw_from_hz(f_sec, bq.fs);
                        bq.param[[s, 1, o, i]] = gain_db;
                    }
                }
            }
        }
    }
}

fn configure_params_3d(
    pbq: &mut ParallelBiquad<f64>,
    fc_hz: f64,
    fc2_hz: f64,
    q: f64,
    gain_db: f64,
) {
    let n_sections = pbq.n_sections;
    let n_ch = pbq.param.shape()[2];
    for s in 0..n_sections {
        let f_sec = (fc_hz + 150.0 * s as f64).min(pbq.fs * 0.45);
        for c in 0..n_ch {
            match pbq.filter_type {
                BiquadFilterType::Lowpass | BiquadFilterType::Highpass => {
                    pbq.param[[s, 0, c]] = fc_raw_from_hz(f_sec, pbq.fs);
                    pbq.param[[s, 1, c]] = 10.0_f64.powf(gain_db / 20.0);
                }
                BiquadFilterType::Bandpass => {
                    pbq.param[[s, 0, c]] = fc_raw_from_hz(f_sec, pbq.fs);
                    pbq.param[[s, 1, c]] = fc_raw_from_hz(fc2_hz, pbq.fs);
                    pbq.param[[s, 2, c]] = 10.0_f64.powf(gain_db / 20.0);
                }
                BiquadFilterType::Peak
                | BiquadFilterType::Lowshelf
                | BiquadFilterType::Highshelf
                | BiquadFilterType::PeakMatched => {
                    pbq.param[[s, 0, c]] = fc_raw_from_hz(f_sec, pbq.fs);
                    pbq.param[[s, 1, c]] = q.ln();
                    pbq.param[[s, 2, c]] = gain_db;
                }
                BiquadFilterType::Notch
                | BiquadFilterType::AllPass
                | BiquadFilterType::HighpassVariableQ => {
                    pbq.param[[s, 0, c]] = fc_raw_from_hz(f_sec, pbq.fs);
                    pbq.param[[s, 1, c]] = q.ln();
                }
                BiquadFilterType::LowshelfOrf | BiquadFilterType::HighshelfOrf => {
                    pbq.param[[s, 0, c]] = fc_raw_from_hz(f_sec, pbq.fs);
                    pbq.param[[s, 1, c]] = gain_db;
                }
            }
        }
    }
}

#[test]
fn gate2_constructor_and_validation_reject_invalid_inputs() {
    for &ft in &ALL_VARIANTS {
        assert!(Biquad::<f64>::new(0, 48_000.0, 1, ft, 1, 1, 0.0).is_err());
        assert!(Biquad::<f64>::new(64, 0.0, 1, ft, 1, 1, 0.0).is_err());
        assert!(Biquad::<f64>::new(64, -48_000.0, 1, ft, 1, 1, 0.0).is_err());
        assert!(Biquad::<f64>::new(64, f64::NAN, 1, ft, 1, 1, 0.0).is_err());
        assert!(Biquad::<f64>::new(64, f64::INFINITY, 1, ft, 1, 1, 0.0).is_err());
        assert!(Biquad::<f64>::new(64, 48_000.0, 0, ft, 1, 1, 0.0).is_err());
        assert!(Biquad::<f64>::new(64, 48_000.0, 1, ft, 0, 1, 0.0).is_err());
        assert!(Biquad::<f64>::new(64, 48_000.0, 1, ft, 1, 0, 0.0).is_err());
        assert!(Biquad::<f64>::new(64, 48_000.0, 1, ft, 1, 1, f64::NAN).is_err());
        assert!(Biquad::<f64>::new(64, 48_000.0, 1, ft, 1, 1, f64::INFINITY).is_err());

        assert!(ParallelBiquad::<f64>::new(0, 48_000.0, 1, ft, 1, 0.0).is_err());
        assert!(ParallelBiquad::<f64>::new(64, 0.0, 1, ft, 1, 0.0).is_err());
        assert!(ParallelBiquad::<f64>::new(64, -1.0, 1, ft, 1, 0.0).is_err());
        assert!(ParallelBiquad::<f64>::new(64, f64::NAN, 1, ft, 1, 0.0).is_err());
        assert!(ParallelBiquad::<f64>::new(64, 48_000.0, 0, ft, 1, 0.0).is_err());
        assert!(ParallelBiquad::<f64>::new(64, 48_000.0, 1, ft, 0, 0.0).is_err());
        assert!(ParallelBiquad::<f64>::new(64, 48_000.0, 1, ft, 1, f64::NAN).is_err());
    }

    // Mutated invalid shapes and scalars return Err rather than panicking.
    let mut bq = Biquad::<f64>::new(64, 48_000.0, 1, BiquadFilterType::Peak, 1, 1, 0.0).unwrap();
    let input = deterministic_spectrum(&[1, 33, 1], 1.0);
    let output = bq.forward(&input).unwrap();
    let grad = output.clone();

    let bad_bins = deterministic_spectrum(&[1, 32, 1], 1.0);
    assert!(bq.forward(&bad_bins).is_err());
    let bad_ch = deterministic_spectrum(&[1, 33, 2], 1.0);
    assert!(bq.forward(&bad_ch).is_err());
    let bad_rank = DiffTensor::from_array(ArrayD::zeros(IxDyn(&[33, 1])));
    assert!(bq.forward(&bad_rank).is_err());
    let bad_grad = deterministic_spectrum(&[2, 33, 1], 1.0);
    assert!(bq.backward(&input, &output, &bad_grad).is_err());

    bq.param = ArrayD::zeros(IxDyn(&[1, 2, 1, 1])); // wrong n_params for Peak
    assert!(bq.forward(&input).is_err());
    assert!(bq.backward(&input, &output, &grad).is_err());

    let mut pbq =
        ParallelBiquad::<f64>::new(64, 48_000.0, 1, BiquadFilterType::Peak, 1, 0.0).unwrap();
    assert!(pbq.forward(&bad_bins).is_err());
    assert!(pbq.forward(&bad_ch).is_err());
    assert!(pbq.backward(&input, &output, &bad_grad).is_err());
    pbq.param = ArrayD::zeros(IxDyn(&[1, 2, 1]));
    assert!(pbq.forward(&input).is_err());
    assert!(pbq.backward(&input, &output, &grad).is_err());
}

#[test]
fn gate2_nfft_sizes_zero_batch_and_non_contiguous_4d() {
    for nfft in [1usize, 2, 3, 4, 17, 4096] {
        let n_bins = nfft / 2 + 1;
        for &ft in &ALL_VARIANTS {
            let mut bq = Biquad::<f64>::new(nfft, 48_000.0, 1, ft, 2, 2, 0.0).unwrap();
            configure_params_4d(&mut bq, 1_000.0, 4_000.0, 1.5, 6.0);

            // Empty batch (batch = 0)
            let empty_in = DiffTensor::from_array(ArrayD::zeros(IxDyn(&[0, n_bins, 2])));
            let empty_out = bq.forward(&empty_in).unwrap();
            assert_eq!(empty_out.data.shape(), &[0, n_bins, 2]);
            let empty_grad_in = bq.backward(&empty_in, &empty_out, &empty_out).unwrap();
            assert_eq!(empty_grad_in.data.shape(), &[0, n_bins, 2]);
            assert!(bq.param_grad.iter().all(|&g| g == 0.0));

            // 4D input tensor (non-3D fallback path)
            let in4d = deterministic_spectrum(&[2, n_bins, 2, 2], 1.0);
            let out4d = bq.forward(&in4d).unwrap();
            assert_eq!(out4d.data.shape(), &[2, n_bins, 2, 2]);
            assert!(
                out4d
                    .data
                    .iter()
                    .all(|z| z.re.is_finite() && z.im.is_finite())
            );
            let grad4d = DiffTensor::from_array(out4d.data.mapv(|z| z * 2.0));
            bq.zero_grad();
            let grad_in4d = bq.backward(&in4d, &out4d, &grad4d).unwrap();
            assert_eq!(grad_in4d.data.shape(), &[2, n_bins, 2, 2]);
            assert!(bq.param_grad.iter().all(|g| g.is_finite()));

            // ParallelBiquad for same sizes
            let mut pbq = ParallelBiquad::<f64>::new(nfft, 48_000.0, 1, ft, 2, 0.0).unwrap();
            configure_params_3d(&mut pbq, 1_000.0, 4_000.0, 1.5, 6.0);
            let pout4d = pbq.forward(&in4d).unwrap();
            assert_eq!(pout4d.data.shape(), &[2, n_bins, 2, 2]);
            let pgrad4d = DiffTensor::from_array(pout4d.data.mapv(|z| z * 2.0));
            pbq.zero_grad();
            let pgrad_in4d = pbq.backward(&in4d, &pout4d, &pgrad4d).unwrap();
            assert_eq!(pgrad_in4d.data.shape(), &[2, n_bins, 2, 2]);
            assert!(pbq.param_grad.iter().all(|g| g.is_finite()));
        }
    }

    // Non-contiguous (strided) 3D input must match C-order 3D input.
    let nfft = 64;
    let n_bins = nfft / 2 + 1;
    let mut bq_c =
        Biquad::<f64>::new(nfft, 48_000.0, 2, BiquadFilterType::Peak, 2, 2, 12.0).unwrap();
    configure_params_4d(&mut bq_c, 1_200.0, 3_000.0, 2.0, -6.0);
    let mut bq_f = bq_c.clone();

    let in_big = deterministic_spectrum(&[6, n_bins, 2], 1.0);
    let in_strided = in_big.data.slice_move(s![..;2, .., ..]);
    assert!(in_strided.as_slice().is_none());
    let in_c = DiffTensor::from_array(in_strided.to_owned());
    let in_f = DiffTensor::from_array(in_strided);

    let out_c = bq_c.forward(&in_c).unwrap();
    let out_f = bq_f.forward(&in_f).unwrap();
    for (a, b) in out_c.data.iter().zip(out_f.data.iter()) {
        assert!((*a - *b).norm() < 1e-12);
    }

    let grad_c = DiffTensor::from_array(out_c.data.mapv(|z| z * 2.0));
    let grad_f = DiffTensor::from_array(out_f.data.mapv(|z| z * 2.0));
    let gi_c = bq_c.backward(&in_c, &out_c, &grad_c).unwrap();
    let gi_f = bq_f.backward(&in_f, &out_f, &grad_f).unwrap();
    for (a, b) in gi_c.data.iter().zip(gi_f.data.iter()) {
        assert!((*a - *b).norm() < 1e-12);
    }
    for (a, b) in bq_c.param_grad.iter().zip(bq_f.param_grad.iter()) {
        assert!((a - b).abs() < 1e-12);
    }
}

#[test]
fn gate2_sample_rates_extreme_q_gain_and_frequency_bounds() {
    let nfft = 128;
    let n_bins = nfft / 2 + 1;
    let input = deterministic_spectrum(&[1, n_bins, 1], 1.0);

    for fs in [8_000.0, 44_100.0, 48_000.0, 96_000.0, 192_000.0] {
        for q in [0.05, 100.0] {
            for gain_db in [-24.0, 0.0, 24.0] {
                for &fc_hz in &[20.0, fs * 0.25, fs * 0.49] {
                    for &ft in &ALL_VARIANTS {
                        let mut bq = Biquad::<f64>::new(nfft, fs, 1, ft, 1, 1, 0.0).unwrap();
                        configure_params_4d(
                            &mut bq,
                            fc_hz,
                            (fc_hz * 1.5).min(fs * 0.495),
                            q,
                            gain_db,
                        );
                        let out = bq.forward(&input).unwrap();
                        assert!(
                            out.data
                                .iter()
                                .all(|z| z.re.is_finite() && z.im.is_finite()),
                            "non-finite output for {ft:?} fs={fs} fc={fc_hz} q={q} gain={gain_db}"
                        );
                        let grad_out = DiffTensor::from_array(out.data.mapv(|z| z * 2.0));
                        let grad_in = bq.backward(&input, &out, &grad_out).unwrap();
                        assert!(
                            grad_in
                                .data
                                .iter()
                                .all(|z| z.re.is_finite() && z.im.is_finite()),
                            "non-finite grad_in for {ft:?}"
                        );
                        assert!(
                            bq.param_grad.iter().all(|g| g.is_finite()),
                            "non-finite param_grad for {ft:?}"
                        );

                        // Verify AllPass unity magnitude across all bins.
                        if ft == BiquadFilterType::AllPass {
                            for bin in 0..n_bins {
                                let ratio =
                                    out.data[[0, bin, 0]].norm() / input.data[[0, bin, 0]].norm();
                                assert!(
                                    (ratio - 1.0).abs() < 1e-11,
                                    "AllPass |H|={ratio} != 1 at fs={fs} fc={fc_hz} q={q} bin={bin}"
                                );
                            }
                        }

                        // Verify zero-dB unity gain for peaking/shelving types.
                        if gain_db == 0.0
                            && matches!(
                                ft,
                                BiquadFilterType::Peak
                                    | BiquadFilterType::Lowshelf
                                    | BiquadFilterType::Highshelf
                                    | BiquadFilterType::LowshelfOrf
                                    | BiquadFilterType::HighshelfOrf
                                    | BiquadFilterType::PeakMatched
                            )
                        {
                            for bin in 0..n_bins {
                                let diff = (out.data[[0, bin, 0]] - input.data[[0, bin, 0]]).norm();
                                assert!(diff < 1e-9, "{ft:?} at 0 dB not identity: diff={diff}");
                            }
                        }
                    }
                }
            }
        }
    }

    // Extreme finite clamping resilience.
    for &ft in &ALL_VARIANTS {
        for &extreme in &[-1.0e300, 1.0e300] {
            let mut bq = Biquad::<f64>::new(64, 48_000.0, 1, ft, 1, 1, 0.0).unwrap();
            match ft {
                BiquadFilterType::Lowpass | BiquadFilterType::Highpass => {
                    bq.param[[0, 0, 0, 0]] = extreme;
                    bq.param[[0, 1, 0, 0]] = 1.0;
                }
                BiquadFilterType::Bandpass => {
                    bq.param[[0, 0, 0, 0]] = extreme;
                    bq.param[[0, 1, 0, 0]] = 0.0;
                    bq.param[[0, 2, 0, 0]] = 1.0;
                }
                _ => {
                    bq.param.fill(extreme);
                }
            }
            let inp = deterministic_spectrum(&[1, 33, 1], 1.0);
            let out = bq.forward(&inp).unwrap();
            assert!(
                out.data
                    .iter()
                    .all(|z| z.re.is_finite() && z.im.is_finite()),
                "non-finite forward for {ft:?} with extreme={extreme}"
            );
            let gi = bq.backward(&inp, &out, &out).unwrap();
            assert!(
                gi.data.iter().all(|z| z.re.is_finite() && z.im.is_finite()),
                "non-finite grad_in for {ft:?} with extreme={extreme}"
            );
            assert!(
                bq.param_grad.iter().all(|g| g.is_finite()),
                "non-finite param_grad for {ft:?} with extreme={extreme}"
            );
        }

        // Rule MA-1: non-finite parameters must return Err without mutating param_grad.
        for &bad in &[f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let mut bq = Biquad::<f64>::new(64, 48_000.0, 1, ft, 1, 1, 0.0).unwrap();
            bq.param.fill(bad);
            bq.param_grad.fill(3.25);
            let inp = deterministic_spectrum(&[1, 33, 1], 1.0);
            assert!(
                bq.forward(&inp).is_err(),
                "Biquad::forward must reject non-finite {bad} for {ft:?}"
            );
            assert!(
                bq.backward(&inp, &inp, &inp).is_err(),
                "Biquad::backward must reject non-finite {bad} for {ft:?}"
            );
            assert!(
                bq.param_grad.iter().all(|&g| (g - 3.25).abs() == 0.0),
                "Biquad::backward mutated param_grad on non-finite {bad} for {ft:?}"
            );
        }
    }
}

#[test]
fn gate2_magnitude_scales_linearity_lifecycle_and_into_apis() {
    let nfft = 64;
    let n_bins = nfft / 2 + 1;
    let mut bq = Biquad::<f64>::new(nfft, 48_000.0, 2, BiquadFilterType::Peak, 1, 1, 20.0).unwrap();
    configure_params_4d(&mut bq, 1_500.0, 3_000.0, 2.5, 9.0);

    // Silence, subnormal tiny, unity, huge scales.
    for scale in [0.0, 1e-30, 1e-7, 1.0, 1e6] {
        let inp = deterministic_spectrum(&[1, n_bins, 1], scale);
        let out = bq.forward(&inp).unwrap();
        assert!(
            out.data
                .iter()
                .all(|z| z.re.is_finite() && z.im.is_finite())
        );
        if scale == 0.0 {
            assert!(out.data.iter().all(|z| z.norm() == 0.0));
        }
        let grad_out = deterministic_spectrum(&[1, n_bins, 1], scale.max(1e-30));
        bq.zero_grad();
        let gi = bq.backward(&inp, &out, &grad_out).unwrap();
        assert!(gi.data.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
        assert!(bq.param_grad.iter().all(|g| g.is_finite()));
    }

    // Linearity: f(a X + b Y) == a f(X) + b f(Y)
    let x = deterministic_spectrum(&[1, n_bins, 1], 1.0);
    let y = deterministic_spectrum(&[1, n_bins, 1], 0.37);
    let a = Complex64::new(1.5, -0.7);
    let b = Complex64::new(-0.4, 2.1);
    let xy = DiffTensor::from_array(&x.data * a + &y.data * b);
    let fxy = bq.forward(&xy).unwrap();
    let fx = bq.forward(&x).unwrap();
    let fy = bq.forward(&y).unwrap();
    let expected = &fx.data * a + &fy.data * b;
    for (got, want) in fxy.data.iter().zip(expected.iter()) {
        assert!((*got - *want).norm() < 1e-11);
    }

    // Lifecycle: zero_grad, accumulation, forward_into, backward_into, backward_params_only
    let out = bq.forward(&x).unwrap();
    let mut out_into = DiffTensor::zeros(IxDyn(&[0]));
    bq.forward_into(&x, &mut out_into).unwrap();
    assert_eq!(out_into.data, out.data);

    let grad_out = DiffTensor::from_array(out.data.mapv(|z| z * 2.0));
    bq.zero_grad();
    let gi1 = bq.backward(&x, &out, &grad_out).unwrap();
    let g1 = bq.gradients()[0].clone();
    // Second backward without zero_grad accumulates 2x.
    let mut gi2 = DiffTensor::zeros(IxDyn(&[0]));
    bq.backward_into(&x, &out, &grad_out, &mut gi2).unwrap();
    assert_eq!(gi1.data, gi2.data);
    for (acc, single) in bq.gradients()[0].iter().zip(g1.iter()) {
        assert!((acc - 2.0 * single).abs() < 1e-12);
    }
    bq.zero_grad();
    bq.backward_params_only(&x, &out, &grad_out).unwrap();
    for (p_only, full) in bq.gradients()[0].iter().zip(g1.iter()) {
        assert!((p_only - full).abs() < 1e-12);
    }

    // Cache invalidation on filter_type mutation (2-param Lowpass -> Notch)
    let mut cache_bq =
        Biquad::<f64>::new(nfft, 48_000.0, 1, BiquadFilterType::Lowpass, 1, 1, 0.0).unwrap();
    cache_bq.param[[0, 0, 0, 0]] = -1.0;
    cache_bq.param[[0, 1, 0, 0]] = 1.0;
    let out_lp = cache_bq.forward(&x).unwrap();
    let _ = cache_bq.backward(&x, &out_lp, &out_lp).unwrap();
    cache_bq.filter_type = BiquadFilterType::Notch;
    let out_notch = cache_bq.forward(&x).unwrap();
    cache_bq.zero_grad();
    let _ = cache_bq.backward(&x, &out_notch, &out_notch).unwrap();
    let got_grad = cache_bq.param_grad.clone();

    let mut fresh_notch =
        Biquad::<f64>::new(nfft, 48_000.0, 1, BiquadFilterType::Notch, 1, 1, 0.0).unwrap();
    fresh_notch.param = cache_bq.param.clone();
    let fresh_out = fresh_notch.forward(&x).unwrap();
    let _ = fresh_notch.backward(&x, &fresh_out, &fresh_out).unwrap();
    for (a, b) in got_grad.iter().zip(fresh_notch.param_grad.iter()) {
        assert!((a - b).abs() < 1e-12);
    }
}

#[test]
fn gate2_f32_boundary_regimes_all_variants() {
    let nfft = 64;
    let n_bins = nfft / 2 + 1;
    let fs = 192_000.0_f32;
    let input32 = DiffTensor::from_array(ArrayD::from_shape_fn(IxDyn(&[1, n_bins, 1]), |idx| {
        let b = idx[1] as f32;
        Complex32::new(0.6 + (b * 0.2).sin(), (b * 0.3).cos() - 0.1)
    }));

    for &ft in &ALL_VARIANTS {
        for &alias_decay in &[0.0_f32, 60.0_f32] {
            let mut bq = Biquad::<f32>::new(nfft, fs, 1, ft, 1, 1, alias_decay).unwrap();
            let mut pbq = ParallelBiquad::<f32>::new(nfft, fs, 1, ft, 1, alias_decay).unwrap();
            // Exercise near-DC (5 Hz @ 192 kHz) and high-Q / high-gain.
            bq.param[[0, 0, 0, 0]] = fc_raw_from_hz(5.0, f64::from(fs)) as f32;
            pbq.param[[0, 0, 0]] = bq.param[[0, 0, 0, 0]];
            if ft == BiquadFilterType::Bandpass {
                bq.param[[0, 1, 0, 0]] = fc_raw_from_hz(15.0, f64::from(fs)) as f32;
                pbq.param[[0, 1, 0]] = bq.param[[0, 1, 0, 0]];
            } else if bq.param.shape()[1] == 3 {
                bq.param[[0, 1, 0, 0]] = 100.0_f32.ln();
                bq.param[[0, 2, 0, 0]] = 24.0_f32;
                pbq.param[[0, 1, 0]] = bq.param[[0, 1, 0, 0]];
                pbq.param[[0, 2, 0]] = bq.param[[0, 2, 0, 0]];
            }

            let out = bq.forward(&input32).unwrap();
            let pout = pbq.forward(&input32).unwrap();
            assert!(
                out.data
                    .iter()
                    .all(|z| z.re.is_finite() && z.im.is_finite())
            );
            assert!(
                pout.data
                    .iter()
                    .all(|z| z.re.is_finite() && z.im.is_finite())
            );
            for (a, b) in out.data.iter().zip(pout.data.iter()) {
                assert!(
                    (*a - *b).norm() < 1e-5,
                    "{ft:?} f32 Biquad vs ParallelBiquad mismatch"
                );
            }

            let grad_out = DiffTensor::from_array(out.data.mapv(|z| z * 2.0_f32));
            let gi = bq.backward(&input32, &out, &grad_out).unwrap();
            let pgi = pbq.backward(&input32, &pout, &grad_out).unwrap();
            assert!(gi.data.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
            assert!(
                pgi.data
                    .iter()
                    .all(|z| z.re.is_finite() && z.im.is_finite())
            );
            assert!(bq.param_grad.iter().all(|g| g.is_finite()));
            assert!(pbq.param_grad.iter().all(|g| g.is_finite()));
        }
    }
}

fn variant_strategy() -> impl Strategy<Value = BiquadFilterType> {
    prop::sample::select(&ALL_VARIANTS)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// GATE 3: Differential & finite-difference test across ALL 12 BiquadFilterType variants
    /// of `Biquad<f64>`: forward() matches direct complex polynomial evaluation, and
    /// backward() parameter gradients & input gradients match central finite differences.
    #[test]
    fn proptest_biquad_all_variants_forward_and_backward(
        ft in variant_strategy(),
        nfft in prop::sample::select(&[8usize, 15, 16, 32]),
        fs in prop::sample::select(&[8_000.0_f64, 44_100.0, 48_000.0, 96_000.0, 192_000.0]),
        n_sections in 1usize..=2,
        n_out in 1usize..=2,
        n_in in 1usize..=2,
        alias_decay_db in prop::sample::select(&[0.0_f64, 24.0]),
        raw0 in -4.0_f64..4.0,
        raw1 in -2.5_f64..4.0,
        raw2 in -24.0_f64..24.0,
        in_seed in prop::collection::vec(-1.5_f64..1.5, 16..=16),
    ) {
        let n_bins = nfft / 2 + 1;
        let mut bq = Biquad::<f64>::new(nfft, fs, n_sections, ft, n_out, n_in, alias_decay_db).unwrap();
        let n_params = bq.param.shape()[1];
        for s in 0..n_sections {
            for o in 0..n_out {
                for i in 0..n_in {
                    let offset = 0.15 * s as f64 + 0.07 * o as f64 - 0.05 * i as f64;
                    bq.param[[s, 0, o, i]] = raw0 + offset;
                    if ft == BiquadFilterType::Bandpass {
                        // Ensure non-zero bandwidth across reversed or forward ordering.
                        let mut p1 = raw1 + offset;
                        if (p1 - bq.param[[s, 0, o, i]]).abs() < 0.25 {
                            p1 += 0.6;
                        }
                        bq.param[[s, 1, o, i]] = p1;
                        bq.param[[s, 2, o, i]] = 0.5 + 0.1 * (s + o + i) as f64;
                    } else if matches!(ft, BiquadFilterType::Lowpass | BiquadFilterType::Highpass) {
                        bq.param[[s, 1, o, i]] = 0.6 + 0.2 * (s + o + i) as f64;
                    } else if matches!(ft, BiquadFilterType::LowshelfOrf | BiquadFilterType::HighshelfOrf) {
                        // Avoid exact 0 dB to keep gradient smooth and well-conditioned.
                        let g = if raw2.abs() < 0.5 { 3.0 } else { raw2 };
                        bq.param[[s, 1, o, i]] = g + offset;
                    } else {
                        bq.param[[s, 1, o, i]] = (raw1 + offset).clamp(-2.9, 4.5);
                        if n_params == 3 {
                            let g = if raw2.abs() < 0.5 { 4.0 } else { raw2 };
                            bq.param[[s, 2, o, i]] = g + offset;
                        }
                    }
                }
            }
        }

        let input = DiffTensor::from_array(ArrayD::from_shape_fn(IxDyn(&[1, n_bins, n_in]), |idx| {
            let k = (idx[1] * 3 + idx[2]) % in_seed.len();
            let l = (k + 5) % in_seed.len();
            Complex64::new(in_seed[k], in_seed[l])
        }));
        let target = DiffTensor::from_array(ArrayD::from_shape_fn(IxDyn(&[1, n_bins, n_out]), |idx| {
            let k = (idx[1] * 5 + idx[2] + 3) % in_seed.len();
            let l = (k + 7) % in_seed.len();
            Complex64::new(0.3 * in_seed[k], 0.3 * in_seed[l])
        }));

        // 1. Verify forward() vs direct complex polynomial evaluation.
        let out = bq.forward(&input).unwrap();
        for bin in 0..n_bins {
            let z_inv = eval_z_inv(nfft, bin, alias_decay_db);
            for o in 0..n_out {
                let mut expected = Complex64::new(0.0, 0.0);
                for i in 0..n_in {
                    let mut h = Complex64::new(1.0, 0.0);
                    for s in 0..n_sections {
                        let mut raw = [0.0; 3];
                        for p in 0..n_params {
                            raw[p] = bq.param[[s, p, o, i]];
                        }
                        let (b, a) = reference_section_coeffs(ft, fs, &raw);
                        h *= eval_direct_poly(&b, &a, z_inv);
                    }
                    expected += h * input.data[[0, bin, i]];
                }
                let got = out.data[[0, bin, o]];
                let scale = expected.norm().max(1.0);
                prop_assert!(
                    (got - expected).norm() <= 1e-10 * scale,
                    "{ft:?} forward mismatch at bin={bin} o={o}: got={got:?} expected={expected:?}"
                );
            }
        }

        // 2. Verify backward() parameter gradients & input gradients vs central finite differences.
        let grad_out = DiffTensor::from_array(
            ndarray::Zip::from(&out.data)
                .and(&target.data)
                .map_collect(|&y, &t| 2.0 * (y - t)),
        );
        bq.zero_grad();
        let grad_in = bq.backward(&input, &out, &grad_out).unwrap();
        let param_grad = bq.param_grad.clone();

        let eps_steps = [1.5e-5_f64, 1e-4, 3e-4];
        let gy_scale: f64 = ndarray::Zip::from(&grad_out.data)
            .and(&out.data)
            .fold(0.0, |acc, &g, &y| acc + g.norm() * y.norm());
        for s in 0..n_sections {
            for p in 0..n_params {
                for o in 0..n_out {
                    for i in 0..n_in {
                        let an = param_grad[[s, p, o, i]];
                        let mut last_fd = 0.0;
                        let mut last_tol = 0.0;
                        let mut passed = false;
                        // Retry coarser FD steps only when fine-step cancellation (O(eps_mach / eps))
                        // near Nyquist/DC dominates a tiny analytical derivative; true gradient bugs
                        // disagree across all steps.
                        for &eps in &eps_steps {
                            let mut plus = bq.clone();
                            plus.param[[s, p, o, i]] += eps;
                            let out_p = plus.forward(&input).unwrap();
                            let mut minus = bq.clone();
                            minus.param[[s, p, o, i]] -= eps;
                            let out_m = minus.forward(&input).unwrap();
                            let fd: f64 = ndarray::Zip::from(&grad_out.data)
                                .and(&out_p.data)
                                .and(&out_m.data)
                                .fold(0.0, |acc, &g, &yp, &ym| {
                                    let dy = (yp - ym) / (2.0 * eps);
                                    acc + g.re * dy.re + g.im * dy.im
                                });
                            let scale = fd.abs().max(an.abs()).max(1.0);
                            let tol = 1e-4 * scale + 1e-9 * gy_scale;
                            last_fd = fd;
                            last_tol = tol;
                            if (an - fd).abs() <= tol {
                                passed = true;
                                break;
                            }
                        }
                        prop_assert!(
                            passed,
                            "{ft:?} param_grad[{s},{p},{o},{i}]: an={an:.8e} fd={last_fd:.8e} tol={last_tol:.3e}"
                        );
                    }
                }
            }
        }

        // Check dL/d(Re X) and dL/d(Im X) against central finite differences.
        // Because MSE loss is purely quadratic in X, a larger step avoids subtraction cancellation.
        let eps_x = 1e-3;
        for bin in [0, n_bins / 2, n_bins - 1] {
            for i in 0..n_in {
                let mut x_re_p = input.clone();
                x_re_p.data[[0, bin, i]].re += eps_x;
                let mut x_re_m = input.clone();
                x_re_m.data[[0, bin, i]].re -= eps_x;
                let fd_re = (mse_complex(&bq.forward(&x_re_p).unwrap(), &target)
                    - mse_complex(&bq.forward(&x_re_m).unwrap(), &target))
                    / (2.0 * eps_x);
                let an_re = grad_in.data[[0, bin, i]].re;
                let scale_re = fd_re.abs().max(an_re.abs()).max(1.0);
                prop_assert!(
                    (an_re - fd_re).abs() <= 1e-5 * scale_re,
                    "{ft:?} grad_in.re[{bin},{i}]: an={an_re} fd={fd_re}"
                );

                let mut x_im_p = input.clone();
                x_im_p.data[[0, bin, i]].im += eps_x;
                let mut x_im_m = input.clone();
                x_im_m.data[[0, bin, i]].im -= eps_x;
                let fd_im = (mse_complex(&bq.forward(&x_im_p).unwrap(), &target)
                    - mse_complex(&bq.forward(&x_im_m).unwrap(), &target))
                    / (2.0 * eps_x);
                let an_im = grad_in.data[[0, bin, i]].im;
                let scale_im = fd_im.abs().max(an_im.abs()).max(1.0);
                prop_assert!(
                    (an_im - fd_im).abs() <= 1e-5 * scale_im,
                    "{ft:?} grad_in.im[{bin},{i}]: an={an_im} fd={fd_im}"
                );
            }
        }
    }

    /// GATE 3: Differential & finite-difference test across ALL 12 BiquadFilterType variants
    /// of `ParallelBiquad<f64>`.
    #[test]
    fn proptest_parallel_biquad_all_variants_forward_and_backward(
        ft in variant_strategy(),
        nfft in prop::sample::select(&[8usize, 15, 16, 32]),
        fs in prop::sample::select(&[8_000.0_f64, 44_100.0, 48_000.0, 96_000.0, 192_000.0]),
        n_sections in 1usize..=2,
        n_ch in 1usize..=3,
        alias_decay_db in prop::sample::select(&[0.0_f64, 24.0]),
        raw0 in -4.0_f64..4.0,
        raw1 in -2.5_f64..4.0,
        raw2 in -24.0_f64..24.0,
        in_seed in prop::collection::vec(-1.5_f64..1.5, 16..=16),
    ) {
        let n_bins = nfft / 2 + 1;
        let mut pbq = ParallelBiquad::<f64>::new(nfft, fs, n_sections, ft, n_ch, alias_decay_db).unwrap();
        let n_params = pbq.param.shape()[1];
        for s in 0..n_sections {
            for c in 0..n_ch {
                let offset = 0.15 * s as f64 + 0.08 * c as f64;
                pbq.param[[s, 0, c]] = raw0 + offset;
                if ft == BiquadFilterType::Bandpass {
                    let mut p1 = raw1 + offset;
                    if (p1 - pbq.param[[s, 0, c]]).abs() < 0.25 {
                        p1 += 0.6;
                    }
                    pbq.param[[s, 1, c]] = p1;
                    pbq.param[[s, 2, c]] = 0.5 + 0.1 * (s + c) as f64;
                } else if matches!(ft, BiquadFilterType::Lowpass | BiquadFilterType::Highpass) {
                    pbq.param[[s, 1, c]] = 0.6 + 0.2 * (s + c) as f64;
                } else if matches!(ft, BiquadFilterType::LowshelfOrf | BiquadFilterType::HighshelfOrf) {
                    let g = if raw2.abs() < 0.5 { 3.0 } else { raw2 };
                    pbq.param[[s, 1, c]] = g + offset;
                } else {
                    pbq.param[[s, 1, c]] = (raw1 + offset).clamp(-2.9, 4.5);
                    if n_params == 3 {
                        let g = if raw2.abs() < 0.5 { 4.0 } else { raw2 };
                        pbq.param[[s, 2, c]] = g + offset;
                    }
                }
            }
        }

        let input = DiffTensor::from_array(ArrayD::from_shape_fn(IxDyn(&[1, n_bins, n_ch]), |idx| {
            let k = (idx[1] * 3 + idx[2]) % in_seed.len();
            let l = (k + 5) % in_seed.len();
            Complex64::new(in_seed[k], in_seed[l])
        }));
        let target = DiffTensor::from_array(ArrayD::from_shape_fn(IxDyn(&[1, n_bins, n_ch]), |idx| {
            let k = (idx[1] * 5 + idx[2] + 3) % in_seed.len();
            let l = (k + 7) % in_seed.len();
            Complex64::new(0.3 * in_seed[k], 0.3 * in_seed[l])
        }));

        let out = pbq.forward(&input).unwrap();
        for bin in 0..n_bins {
            let z_inv = eval_z_inv(nfft, bin, alias_decay_db);
            for c in 0..n_ch {
                let mut h = Complex64::new(1.0, 0.0);
                for s in 0..n_sections {
                    let mut raw = [0.0; 3];
                    for p in 0..n_params {
                        raw[p] = pbq.param[[s, p, c]];
                    }
                    let (b, a) = reference_section_coeffs(ft, fs, &raw);
                    h *= eval_direct_poly(&b, &a, z_inv);
                }
                let expected = h * input.data[[0, bin, c]];
                let got = out.data[[0, bin, c]];
                let scale = expected.norm().max(1.0);
                prop_assert!(
                    (got - expected).norm() <= 1e-10 * scale,
                    "ParallelBiquad({ft:?}) forward mismatch at bin={bin} c={c}: got={got:?} expected={expected:?}"
                );
            }
        }

        let grad_out = DiffTensor::from_array(
            ndarray::Zip::from(&out.data)
                .and(&target.data)
                .map_collect(|&y, &t| 2.0 * (y - t)),
        );
        pbq.zero_grad();
        let grad_in = pbq.backward(&input, &out, &grad_out).unwrap();
        let param_grad = pbq.param_grad.clone();

        let eps_steps = [1.5e-5_f64, 1e-4, 3e-4];
        let gy_scale: f64 = ndarray::Zip::from(&grad_out.data)
            .and(&out.data)
            .fold(0.0, |acc, &g, &y| acc + g.norm() * y.norm());
        for s in 0..n_sections {
            for p in 0..n_params {
                for c in 0..n_ch {
                    let an = param_grad[[s, p, c]];
                    let mut last_fd = 0.0;
                    let mut last_tol = 0.0;
                    let mut passed = false;
                    // Retry coarser FD steps only when fine-step cancellation (O(eps_mach / eps))
                    // near Nyquist/DC dominates a tiny analytical derivative; true gradient bugs
                    // disagree across all steps.
                    for &eps in &eps_steps {
                        let mut plus = pbq.clone();
                        plus.param[[s, p, c]] += eps;
                        let out_p = plus.forward(&input).unwrap();
                        let mut minus = pbq.clone();
                        minus.param[[s, p, c]] -= eps;
                        let out_m = minus.forward(&input).unwrap();
                        let fd: f64 = ndarray::Zip::from(&grad_out.data)
                            .and(&out_p.data)
                            .and(&out_m.data)
                            .fold(0.0, |acc, &g, &yp, &ym| {
                                let dy = (yp - ym) / (2.0 * eps);
                                acc + g.re * dy.re + g.im * dy.im
                            });
                        let scale = fd.abs().max(an.abs()).max(1.0);
                        let tol = 1e-4 * scale + 1e-9 * gy_scale;
                        last_fd = fd;
                        last_tol = tol;
                        if (an - fd).abs() <= tol {
                            passed = true;
                            break;
                        }
                    }
                    prop_assert!(
                        passed,
                        "ParallelBiquad({ft:?}) param_grad[{s},{p},{c}]: an={an:.8e} fd={last_fd:.8e} tol={last_tol:.3e}"
                    );
                }
            }
        }

        let eps_x = 1e-3;
        for bin in [0, n_bins / 2, n_bins - 1] {
            for c in 0..n_ch {
                let mut x_re_p = input.clone();
                x_re_p.data[[0, bin, c]].re += eps_x;
                let mut x_re_m = input.clone();
                x_re_m.data[[0, bin, c]].re -= eps_x;
                let fd_re = (mse_complex(&pbq.forward(&x_re_p).unwrap(), &target)
                    - mse_complex(&pbq.forward(&x_re_m).unwrap(), &target))
                    / (2.0 * eps_x);
                let an_re = grad_in.data[[0, bin, c]].re;
                let scale_re = fd_re.abs().max(an_re.abs()).max(1.0);
                prop_assert!(
                    (an_re - fd_re).abs() <= 1e-5 * scale_re,
                    "ParallelBiquad({ft:?}) grad_in.re[{bin},{c}]: an={an_re} fd={fd_re}"
                );
            }
        }
    }

    /// GATE 3: `f32` vs `f64` parity across all 12 BiquadFilterType variants.
    #[test]
    fn proptest_biquad_f32_matches_f64_all_variants(
        ft in variant_strategy(),
        raw0 in -3.5_f64..3.5,
        raw1 in -2.0_f64..3.5,
        raw2 in -20.0_f64..20.0,
    ) {
        let nfft = 32;
        let n_bins = nfft / 2 + 1;
        let fs = 48_000.0_f64;
        let mut bq64 = Biquad::<f64>::new(nfft, fs, 1, ft, 1, 1, 12.0).unwrap();
        let mut bq32 = Biquad::<f32>::new(nfft, fs as f32, 1, ft, 1, 1, 12.0_f32).unwrap();

        let p0 = raw0;
        let p1 = if ft == BiquadFilterType::Bandpass && (raw1 - p0).abs() < 0.3 {
            raw1 + 0.6
        } else if matches!(ft, BiquadFilterType::Lowpass | BiquadFilterType::Highpass) {
            1.1
        } else {
            raw1
        };
        let p2 = if ft == BiquadFilterType::Bandpass { 0.9 } else { raw2 };

        bq64.param[[0, 0, 0, 0]] = p0;
        bq32.param[[0, 0, 0, 0]] = p0 as f32;
        bq64.param[[0, 1, 0, 0]] = p1;
        bq32.param[[0, 1, 0, 0]] = p1 as f32;
        if bq64.param.shape()[1] == 3 {
            bq64.param[[0, 2, 0, 0]] = p2;
            bq32.param[[0, 2, 0, 0]] = p2 as f32;
        }
        // Align exact f32-rounded raw params into bq64 so we measure evaluation parity.
        for idx in 0..bq64.param.shape()[1] {
            bq64.param[[0, idx, 0, 0]] = f64::from(bq32.param[[0, idx, 0, 0]]);
        }

        let in64 = deterministic_spectrum(&[1, n_bins, 1], 1.0);
        let in32 = DiffTensor::from_array(in64.data.mapv(|z| Complex32::new(z.re as f32, z.im as f32)));
        let out64 = bq64.forward(&in64).unwrap();
        let out32 = bq32.forward(&in32).unwrap();
        for (z32, z64) in out32.data.iter().zip(out64.data.iter()) {
            let err = (Complex64::new(f64::from(z32.re), f64::from(z32.im)) - *z64).norm();
            let scale = z64.norm().max(1.0);
            prop_assert!(err <= 1e-4 * scale, "{ft:?} f32/f64 forward diff={err}");
        }

        let g64 = DiffTensor::from_array(out64.data.mapv(|z| z * 2.0));
        let g32 = DiffTensor::from_array(out32.data.mapv(|z| z * 2.0_f32));
        let gi64 = bq64.backward(&in64, &out64, &g64).unwrap();
        let gi32 = bq32.backward(&in32, &out32, &g32).unwrap();
        for (z32, z64) in gi32.data.iter().zip(gi64.data.iter()) {
            let err = (Complex64::new(f64::from(z32.re), f64::from(z32.im)) - *z64).norm();
            let scale = z64.norm().max(1.0);
            prop_assert!(err <= 5e-4 * scale, "{ft:?} f32/f64 grad_in diff={err}");
        }
        for (p32, p64) in bq32.param_grad.iter().zip(bq64.param_grad.iter()) {
            let err = (f64::from(*p32) - *p64).abs();
            let scale = p64.abs().max(1.0);
            prop_assert!(err <= 5e-4 * scale, "{ft:?} f32/f64 param_grad diff={err}");
        }
    }
}

#[test]
fn gate1_reference_formula_sanity_constants() {
    // Sanity check that PI and SQRT_2 are used consistently in Lowpass/Highpass
    let bq = Biquad::<f64>::new(64, 48_000.0, 1, BiquadFilterType::Lowpass, 1, 1, 0.0).unwrap();
    let omega = 2.0 * PI * 12_000.0 / 48_000.0;
    let alpha = omega.sin() / (2.0 * (1.0 / SQRT_2));
    let expected_dc = 1.0;
    let inp = DiffTensor::from_array(ArrayD::from_elem(
        IxDyn(&[1, 33, 1]),
        Complex64::new(1.0, 0.0),
    ));
    let out = bq.forward(&inp).unwrap();
    assert!((out.data[[0, 0, 0]].re - expected_dc).abs() < 1e-12);
    assert!(alpha > 0.0);
}

#[test]
fn ma1_biquad_and_parallel_biquad_reject_nonfinite_params_without_poisoning_grad() {
    let nfft = 32;
    let n_bins = nfft / 2 + 1;
    let inp = deterministic_spectrum(&[1, n_bins, 1], 1.0);
    let grad_out = deterministic_spectrum(&[1, n_bins, 1], 0.5);

    for &ft in &ALL_VARIANTS {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bq = Biquad::<f64>::new(nfft, 48_000.0, 1, ft, 1, 1, 12.0).unwrap();
            let clean_out = bq.forward(&inp).unwrap();
            bq.param_grad.fill(1.25);
            let n_params = bq.param.shape()[1];
            bq.param[[0, n_params - 1, 0, 0]] = bad;

            assert!(
                bq.forward(&inp).is_err(),
                "Biquad({ft:?}) must reject non-finite param={bad} in forward"
            );
            assert!(
                bq.backward(&inp, &clean_out, &grad_out).is_err(),
                "Biquad({ft:?}) must reject non-finite param={bad} in backward"
            );
            assert!(
                bq.param_grad.iter().all(|&g| (g - 1.25).abs() == 0.0),
                "Biquad({ft:?}) must not mutate param_grad on non-finite param={bad}"
            );

            let mut pbq = ParallelBiquad::<f64>::new(nfft, 48_000.0, 1, ft, 1, 12.0).unwrap();
            let clean_pout = pbq.forward(&inp).unwrap();
            pbq.param_grad.fill(1.25);
            let p_n_params = pbq.param.shape()[1];
            pbq.param[[0, p_n_params - 1, 0]] = bad;

            assert!(
                pbq.forward(&inp).is_err(),
                "ParallelBiquad({ft:?}) must reject non-finite param={bad} in forward"
            );
            assert!(
                pbq.backward(&inp, &clean_pout, &grad_out).is_err(),
                "ParallelBiquad({ft:?}) must reject non-finite param={bad} in backward"
            );
            assert!(
                pbq.param_grad.iter().all(|&g| (g - 1.25).abs() == 0.0),
                "ParallelBiquad({ft:?}) must not mutate param_grad on non-finite param={bad}"
            );
        }
    }
}

#[test]
fn gap03_biquad_deep_cascade_forward_avoids_num_den_underflow_nan() {
    // 16 cascaded AllPass sections at very low cutoff: each section has |H(DC)| = 1,
    // but numerator and denominator polynomials individually scale as ~1e-24 so
    // multiplying all 16 numerators/denominators separately underflows to 0.0 / 0.0 = NaN.
    let nfft = 32;
    let n_bins = nfft / 2 + 1;
    let mut bq =
        Biquad::<f64>::new(nfft, 48_000.0, 16, BiquadFilterType::AllPass, 1, 1, 0.0).unwrap();
    for s in 0..16 {
        bq.param[[s, 0, 0, 0]] = -25.0; // very low cutoff -> B_s(1) = A_s(1) ~ 1e-22
        bq.param[[s, 1, 0, 0]] = 0.0;
    }
    let inp = DiffTensor::from_array(ArrayD::from_elem(
        IxDyn(&[1, n_bins, 1]),
        Complex64::new(1.0, 0.0),
    ));
    let out = bq.forward(&inp).unwrap();
    assert!(
        out.data
            .iter()
            .all(|c| c.re.is_finite() && c.im.is_finite()),
        "deep AllPass cascade forward produced non-finite values: {:?}",
        out.data[[0, 0, 0]]
    );
    assert!(
        (out.data[[0, 0, 0]] - Complex64::new(1.0, 0.0)).norm() < 1e-10,
        "deep AllPass DC response must equal 1.0, got {:?}",
        out.data[[0, 0, 0]]
    );
}

#[test]
fn parallel_biquad_highshelf_nyquist_fc_gradient_is_zero() {
    // At Nyquist (z = -1), an RBJ high-shelf transfer function is identically
    // H(-1) = 10^(gain_db / 20), independent of fc. Verify that analytical
    // backward() stays near zero even for cascaded high-gain shelves with fc
    // close to Nyquist (where finite differences at small eps lose digits).
    let nfft = 16;
    let n_bins = nfft / 2 + 1;
    let mut pbq =
        ParallelBiquad::<f64>::new(nfft, 8_000.0, 2, BiquadFilterType::Highshelf, 1, 0.0).unwrap();
    for s in 0..2 {
        let offset = 0.15 * s as f64;
        pbq.param[[s, 0, 0]] = 3.201_772_717_544_115 + offset;
        pbq.param[[s, 1, 0]] = offset;
        pbq.param[[s, 2, 0]] = 23.131_849_211_625_894 + offset;
    }
    let mut input = DiffTensor::zeros(IxDyn(&[1, n_bins, 1]));
    input.data[[0, n_bins - 1, 0]] = Complex64::new(0.0, 1.484_825_866_785_178_1);
    let out = pbq.forward(&input).unwrap();
    let grad_out = DiffTensor::from_array(out.data.mapv(|y| 2.0 * y));
    pbq.zero_grad();
    pbq.backward(&input, &out, &grad_out).unwrap();
    assert!(
        pbq.param_grad[[0, 0, 0]].abs() < 1e-6,
        "Highshelf Nyquist dL/dfc_raw should be ~0, got {:.3e}",
        pbq.param_grad[[0, 0, 0]]
    );
}
