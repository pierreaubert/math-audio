use criterion::{Criterion, criterion_group, criterion_main};
use math_audio_autodiff::{
    delay::Delay,
    fft::Fft,
    gain::{Gain, Magnitude},
    graph::Graph,
    iir::{biquad::Biquad, sos_filter::SosFilter},
    loss::{magnitude_mse_loss, magnitude_mse_loss_backward, mse_loss, mse_loss_backward},
    module::DiffModule,
    recursion::Recursion,
    system::{Series, Shell},
    tensor::DiffTensor,
};
use math_audio_iir_fir::BiquadFilterType;
use ndarray::{Array3, IxDyn};
use num_complex::Complex;
use std::hint::black_box;

fn time_fixture(nfft: usize, channels: usize) -> DiffTensor<f64> {
    DiffTensor::from_array(
        Array3::from_shape_fn((1, nfft, channels), |(_, sample, ch)| {
            Complex::new((sample as f64 * 0.01 + ch as f64 * 0.1).sin(), 0.0)
        })
        .into_dyn(),
    )
}

fn spectrum_fixture(nfft: usize, channels: usize) -> Option<DiffTensor<f64>> {
    let fft = Fft::try_with_channels(nfft, channels).ok()?;
    let input = time_fixture(nfft, channels);
    fft.forward(&input).ok()
}

fn fft_forward_benchmark(c: &mut Criterion) {
    const NFFT: usize = 8192;
    let Ok(fft) = Fft::try_with_channels(NFFT, 1) else {
        return;
    };
    let input = time_fixture(NFFT, 1);

    c.bench_function("fft forward", |b| {
        b.iter(|| black_box(fft.forward(black_box(&input)).is_ok()))
    });

    let mut out = DiffTensor::zeros(IxDyn(&[]));
    if fft.forward_into(&input, &mut out).is_ok() {
        c.bench_function("fft forward_into (steady state)", |b| {
            b.iter(|| {
                let ok = fft
                    .forward_into(black_box(&input), black_box(&mut out))
                    .is_ok();
                black_box((ok, out.data[[0, 0, 0]]))
            })
        });
    }
}

fn fft_backward_benchmark(c: &mut Criterion) {
    const NFFT: usize = 8192;
    let Ok(mut fft) = Fft::try_with_channels(NFFT, 1) else {
        return;
    };
    let input = time_fixture(NFFT, 1);
    let Ok(output) = fft.forward(&input) else {
        return;
    };
    let grad_output = DiffTensor::from_array(output.data.clone());

    c.bench_function("fft backward", |b| {
        b.iter(|| {
            black_box(
                fft.backward(
                    black_box(&input),
                    black_box(&output),
                    black_box(&grad_output),
                )
                .is_ok(),
            )
        })
    });

    let mut grad_input = DiffTensor::zeros(IxDyn(&[]));
    if fft
        .backward_into(&input, &output, &grad_output, &mut grad_input)
        .is_ok()
    {
        c.bench_function("fft backward_into (steady state)", |b| {
            b.iter(|| {
                let ok = fft
                    .backward_into(
                        black_box(&input),
                        black_box(&output),
                        black_box(&grad_output),
                        black_box(&mut grad_input),
                    )
                    .is_ok();
                black_box((ok, grad_input.data[[0, 0, 0]]))
            })
        });
    }
}

fn biquad_forward_benchmark(c: &mut Criterion) {
    const NFFT: usize = 8192;
    let Ok(biquad) = Biquad::new(NFFT, 48_000.0, 2, BiquadFilterType::Highpass, 1, 1, 30.0) else {
        return;
    };
    let Some(spectrum) = spectrum_fixture(NFFT, 1) else {
        return;
    };

    c.bench_function("biquad forward", |b| {
        b.iter(|| black_box(biquad.forward(black_box(&spectrum)).is_ok()))
    });

    let mut out = DiffTensor::zeros(IxDyn(&[]));
    if biquad.forward_into(&spectrum, &mut out).is_ok() {
        c.bench_function("biquad forward_into (steady state)", |b| {
            b.iter(|| {
                let ok = biquad
                    .forward_into(black_box(&spectrum), black_box(&mut out))
                    .is_ok();
                black_box((ok, out.data[[0, 0, 0]]))
            })
        });
    }
}

fn biquad_backward_benchmark(c: &mut Criterion) {
    const NFFT: usize = 8192;
    let Ok(mut biquad) = Biquad::new(NFFT, 48_000.0, 2, BiquadFilterType::Highpass, 1, 1, 30.0)
    else {
        return;
    };
    let Some(spectrum) = spectrum_fixture(NFFT, 1) else {
        return;
    };
    let Ok(output) = biquad.forward(&spectrum) else {
        return;
    };
    let grad_output = DiffTensor::from_array(output.data.clone());

    c.bench_function("biquad backward", |b| {
        b.iter(|| {
            biquad.zero_grad();
            black_box(
                biquad
                    .backward(
                        black_box(&spectrum),
                        black_box(&output),
                        black_box(&grad_output),
                    )
                    .is_ok(),
            )
        })
    });

    let mut grad_input = DiffTensor::zeros(IxDyn(&[]));
    if biquad
        .backward_into(&spectrum, &output, &grad_output, &mut grad_input)
        .is_ok()
    {
        c.bench_function("biquad backward_into (steady state)", |b| {
            b.iter(|| {
                biquad.zero_grad();
                let ok = biquad
                    .backward_into(
                        black_box(&spectrum),
                        black_box(&output),
                        black_box(&grad_output),
                        black_box(&mut grad_input),
                    )
                    .is_ok();
                black_box((ok, grad_input.data[[0, 0, 0]]))
            })
        });
    }
}

fn sos_into_benchmark(c: &mut Criterion) {
    const NFFT: usize = 8192;
    let Ok(mut sos) = SosFilter::<f64>::new(NFFT, 4, 2, 2, 30.0) else {
        return;
    };
    let Some(spectrum) = spectrum_fixture(NFFT, 2) else {
        return;
    };
    let mut out = DiffTensor::zeros(IxDyn(&[]));
    if sos.forward_into(&spectrum, &mut out).is_err() {
        return;
    }
    let grad_output = DiffTensor::from_array(out.data.clone());
    let mut grad_input = DiffTensor::zeros(IxDyn(&[]));
    if sos
        .backward_into(&spectrum, &out, &grad_output, &mut grad_input)
        .is_err()
    {
        return;
    }

    c.bench_function("sos forward_into (steady state)", |b| {
        b.iter(|| {
            let ok = sos
                .forward_into(black_box(&spectrum), black_box(&mut out))
                .is_ok();
            black_box((ok, out.data[[0, 0, 0]]))
        })
    });
    c.bench_function("sos backward_into (steady state)", |b| {
        b.iter(|| {
            sos.zero_grad();
            let ok = sos
                .backward_into(
                    black_box(&spectrum),
                    black_box(&out),
                    black_box(&grad_output),
                    black_box(&mut grad_input),
                )
                .is_ok();
            black_box((ok, grad_input.data[[0, 0, 0]]))
        })
    });
}

fn recursion_fixture(nfft: usize) -> Option<(Recursion, DiffTensor<f64>)> {
    let mut feedforward = Gain::new(nfft, 2, 2).ok()?;
    let mut feedback = Gain::new(nfft, 2, 2).ok()?;
    for channel in 0..2 {
        feedforward.param[[channel, channel]] = 1.0;
        feedback.param[[channel, channel]] = 0.1;
    }
    let recursion = Recursion::new(Box::new(feedforward), Box::new(feedback)).ok()?;
    let input = DiffTensor::from_array(Array3::from_elem(
        (1, nfft / 2 + 1, 2),
        Complex::new(1.0, 0.0),
    ));
    Some((recursion, input))
}

fn recursion_forward_benchmark(c: &mut Criterion) {
    const NFFT: usize = 1024;
    let Some((recursion, input)) = recursion_fixture(NFFT) else {
        return;
    };
    c.bench_function("recursion forward", |b| {
        b.iter(|| black_box(recursion.forward(black_box(&input)).is_ok()))
    });

    let mut out = DiffTensor::zeros(IxDyn(&[]));
    if recursion.forward_into(&input, &mut out).is_ok() {
        c.bench_function("recursion forward_into (steady state)", |b| {
            b.iter(|| {
                let ok = recursion
                    .forward_into(black_box(&input), black_box(&mut out))
                    .is_ok();
                black_box((ok, out.data[[0, 0, 0]]))
            })
        });
    }
}

fn recursion_backward_benchmark(c: &mut Criterion) {
    const NFFT: usize = 1024;
    let Some((mut recursion, input)) = recursion_fixture(NFFT) else {
        return;
    };
    let Ok(output) = recursion.forward(&input) else {
        return;
    };
    let grad_output = DiffTensor::from_array(output.data.clone());
    c.bench_function("recursion backward", |b| {
        b.iter(|| {
            recursion.zero_grad();
            black_box(
                recursion
                    .backward(
                        black_box(&input),
                        black_box(&output),
                        black_box(&grad_output),
                    )
                    .is_ok(),
            )
        })
    });

    let mut grad_input = DiffTensor::zeros(IxDyn(&[]));
    if recursion
        .backward_into(&input, &output, &grad_output, &mut grad_input)
        .is_ok()
    {
        c.bench_function("recursion backward_into (steady state)", |b| {
            b.iter(|| {
                recursion.zero_grad();
                let ok = recursion
                    .backward_into(
                        black_box(&input),
                        black_box(&output),
                        black_box(&grad_output),
                        black_box(&mut grad_input),
                    )
                    .is_ok();
                black_box((ok, grad_input.data[[0, 0, 0]]))
            })
        });
    }
}

fn gain_forward_benchmark(c: &mut Criterion) {
    const NFFT: usize = 8192;
    let Ok(gain) = Gain::new(NFFT, 2, 2) else {
        return;
    };
    let Some(spectrum) = spectrum_fixture(NFFT, 2) else {
        return;
    };
    c.bench_function("gain forward", |b| {
        b.iter(|| black_box(gain.forward(black_box(&spectrum)).is_ok()))
    });
}

fn gain_backward_benchmark(c: &mut Criterion) {
    const NFFT: usize = 8192;
    let Ok(mut gain) = Gain::new(NFFT, 2, 2) else {
        return;
    };
    let Some(spectrum) = spectrum_fixture(NFFT, 2) else {
        return;
    };
    let Ok(output) = gain.forward(&spectrum) else {
        return;
    };
    let grad_output = DiffTensor::from_array(output.data.clone());
    c.bench_function("gain backward", |b| {
        b.iter(|| {
            gain.zero_grad();
            black_box(
                gain.backward(
                    black_box(&spectrum),
                    black_box(&output),
                    black_box(&grad_output),
                )
                .is_ok(),
            )
        })
    });
}

fn delay_forward_benchmark(c: &mut Criterion) {
    const NFFT: usize = 8192;
    let Ok(delay) = Delay::new(NFFT, 2, 2, 0.0) else {
        return;
    };
    let Some(spectrum) = spectrum_fixture(NFFT, 2) else {
        return;
    };
    c.bench_function("delay forward", |b| {
        b.iter(|| black_box(delay.forward(black_box(&spectrum)).is_ok()))
    });
}

fn into_api_benchmark(c: &mut Criterion) {
    const NFFT: usize = 8192;
    let Ok(gain) = Gain::new(NFFT, 2, 2) else {
        return;
    };
    let Ok(delay) = Delay::new(NFFT, 2, 2, 0.0) else {
        return;
    };
    let Some(spectrum) = spectrum_fixture(NFFT, 2) else {
        return;
    };
    let Ok(mut out) = gain.forward(&spectrum) else {
        return;
    };
    c.bench_function("gain forward_into (reused buffer)", |b| {
        b.iter(|| {
            let ok = gain
                .forward_into(black_box(&spectrum), black_box(&mut out))
                .is_ok();
            black_box((ok, out.data[[0, 0, 0]]))
        })
    });
    let Ok(mut dout) = delay.forward(&spectrum) else {
        return;
    };
    c.bench_function("delay forward_into (reused buffer)", |b| {
        b.iter(|| {
            let ok = delay
                .forward_into(black_box(&spectrum), black_box(&mut dout))
                .is_ok();
            black_box((ok, dout.data[[0, 0, 0]]))
        })
    });
}

fn delay_backward_benchmark(c: &mut Criterion) {
    const NFFT: usize = 8192;
    let Ok(mut delay) = Delay::new(NFFT, 2, 2, 0.0) else {
        return;
    };
    let Some(spectrum) = spectrum_fixture(NFFT, 2) else {
        return;
    };
    let Ok(output) = delay.forward(&spectrum) else {
        return;
    };
    let grad_output = DiffTensor::from_array(output.data.clone());
    c.bench_function("delay backward", |b| {
        b.iter(|| {
            delay.zero_grad();
            black_box(
                delay
                    .backward(
                        black_box(&spectrum),
                        black_box(&output),
                        black_box(&grad_output),
                    )
                    .is_ok(),
            )
        })
    });
}

fn series_fixture(nfft: usize) -> Option<(Series, DiffTensor<f64>)> {
    let gain = Gain::new(nfft, 2, 2).ok()?;
    let delay = Delay::new(nfft, 2, 2, 0.0).ok()?;
    let series = Series::new(vec![Box::new(gain), Box::new(delay)]).ok()?;
    Some((series, spectrum_fixture(nfft, 2)?))
}

fn series_forward_benchmark(c: &mut Criterion) {
    const NFFT: usize = 8192;
    let Some((series, spectrum)) = series_fixture(NFFT) else {
        return;
    };
    c.bench_function("series forward", |b| {
        b.iter(|| black_box(series.forward(black_box(&spectrum)).is_ok()))
    });
}

fn series_backward_benchmark(c: &mut Criterion) {
    const NFFT: usize = 8192;
    let Some((mut series, spectrum)) = series_fixture(NFFT) else {
        return;
    };
    let Ok(output) = series.forward(&spectrum) else {
        return;
    };
    let grad_output = DiffTensor::from_array(output.data.clone());
    c.bench_function("series backward", |b| {
        b.iter(|| {
            series.zero_grad();
            black_box(
                series
                    .backward(
                        black_box(&spectrum),
                        black_box(&output),
                        black_box(&grad_output),
                    )
                    .is_ok(),
            )
        })
    });
}

fn shell_and_graph_into_benchmark(c: &mut Criterion) {
    const NFFT: usize = 2048;
    let Ok(fft) = Fft::<f64>::try_with_channels(NFFT, 1) else {
        return;
    };
    let Ok(biquad) = Biquad::<f64>::new(NFFT, 48_000.0, 2, BiquadFilterType::Peak, 1, 1, 30.0)
    else {
        return;
    };
    let Ok(mag) = Magnitude::try_new(NFFT, 1) else {
        return;
    };
    let Ok(mut shell) = Shell::new(Box::new(fft), Box::new(biquad), Box::new(mag)) else {
        return;
    };
    let input = time_fixture(NFFT, 1);
    let mut out = DiffTensor::zeros(IxDyn(&[]));
    if shell.forward_into(&input, &mut out).is_err() {
        return;
    }
    let grad_out = DiffTensor::from_array(out.data.clone());
    let mut grad_in = DiffTensor::zeros(IxDyn(&[]));
    if shell
        .backward_into(&input, &out, &grad_out, &mut grad_in)
        .is_err()
    {
        return;
    }

    c.bench_function("shell forward_into (steady state)", |b| {
        b.iter(|| {
            let ok = shell
                .forward_into(black_box(&input), black_box(&mut out))
                .is_ok();
            black_box((ok, out.data[[0, 0, 0]]))
        })
    });
    c.bench_function("shell backward_into (steady state)", |b| {
        b.iter(|| {
            shell.zero_grad();
            let ok = shell
                .backward_into(
                    black_box(&input),
                    black_box(&out),
                    black_box(&grad_out),
                    black_box(&mut grad_in),
                )
                .is_ok();
            black_box((ok, grad_in.data[[0, 0, 0]]))
        })
    });

    // Multi-branch Graph<f64>
    let Ok(g_fft_mod) = Fft::<f64>::try_with_channels(NFFT, 1) else {
        return;
    };
    let Ok(g_bq_mod) = Biquad::<f64>::new(NFFT, 48_000.0, 2, BiquadFilterType::Peak, 1, 1, 30.0)
    else {
        return;
    };
    let Ok(g_dly_mod) = Delay::<f64>::new(NFFT, 1, 1, 0.5) else {
        return;
    };
    let Ok(g_mag_mod) = Magnitude::try_new(NFFT, 1) else {
        return;
    };
    let mut graph = Graph::<f64>::new();
    let n_in = graph.add_input();
    let n_fft = graph.add_module(n_in, Box::new(g_fft_mod));
    let n_bq = graph.add_module(n_fft, Box::new(g_bq_mod));
    let n_dly = graph.add_module(n_fft, Box::new(g_dly_mod));
    let n_sum = graph.add_sum(n_bq, n_dly);
    let n_out = graph.add_module(n_sum, Box::new(g_mag_mod));

    let mut g_out = DiffTensor::zeros(IxDyn(&[]));
    if graph
        .forward_into(&[(n_in, &input)], n_out, &mut g_out)
        .is_err()
    {
        return;
    }
    let g_grad_out = DiffTensor::from_array(g_out.data.clone());
    if graph.backward_into(n_out, &g_grad_out, false).is_err() {
        return;
    }

    c.bench_function("graph forward_into (steady state)", |b| {
        b.iter(|| {
            let ok = graph
                .forward_into(black_box(&[(n_in, &input)]), n_out, black_box(&mut g_out))
                .is_ok();
            black_box((ok, g_out.data[[0, 0, 0]]))
        })
    });
    c.bench_function("graph backward_into (steady state)", |b| {
        b.iter(|| {
            graph.zero_grad();
            let ok = graph
                .backward_into(n_out, black_box(&g_grad_out), false)
                .is_ok();
            black_box(ok)
        })
    });
}

fn loss_forward_benchmark(c: &mut Criterion) {
    const NFFT: usize = 8192;
    let Some(pred) = spectrum_fixture(NFFT, 2) else {
        return;
    };
    let Some(target) = spectrum_fixture(NFFT, 2) else {
        return;
    };
    c.bench_function("mse loss forward", |b| {
        b.iter(|| black_box(mse_loss(black_box(&pred), black_box(&target)).is_ok()))
    });
    c.bench_function("magnitude mse loss forward", |b| {
        b.iter(|| black_box(magnitude_mse_loss(black_box(&pred), black_box(&target)).is_ok()))
    });
}

fn loss_backward_benchmark(c: &mut Criterion) {
    const NFFT: usize = 8192;
    let Some(pred) = spectrum_fixture(NFFT, 2) else {
        return;
    };
    let Some(target) = spectrum_fixture(NFFT, 2) else {
        return;
    };
    c.bench_function("mse loss backward", |b| {
        b.iter(|| black_box(mse_loss_backward(black_box(&pred), black_box(&target)).is_ok()))
    });
    c.bench_function("magnitude mse loss backward", |b| {
        b.iter(|| {
            black_box(magnitude_mse_loss_backward(black_box(&pred), black_box(&target)).is_ok())
        })
    });
}

criterion_group!(
    benches,
    fft_forward_benchmark,
    fft_backward_benchmark,
    biquad_forward_benchmark,
    biquad_backward_benchmark,
    sos_into_benchmark,
    recursion_forward_benchmark,
    recursion_backward_benchmark,
    gain_forward_benchmark,
    gain_backward_benchmark,
    into_api_benchmark,
    delay_forward_benchmark,
    delay_backward_benchmark,
    series_forward_benchmark,
    series_backward_benchmark,
    shell_and_graph_into_benchmark,
    loss_forward_benchmark,
    loss_backward_benchmark
);
criterion_main!(benches);
