use math_audio_autodiff::{
    delay::{Delay, ParallelDelay},
    fft::{Fft, FftAntiAlias, Ifft, IfftAntiAlias},
    gain::{Gain, Magnitude, ParallelGain},
    graph::Graph,
    iir::{
        biquad::{Biquad, ParallelBiquad},
        geq::GraphicEq,
        peq::{ParametricEq, PeqBandType},
        sos_filter::SosFilter,
        svf::{SvFilter, SvfType},
    },
    implicit::{DiffDiodeClipperParams, diode_clipper_backward_into, diode_clipper_forward_into},
    matrix::{Matrix, MatrixType},
    module::DiffModule,
    recursion::Recursion,
    system::{Parallel, Series, Shell},
    tensor::DiffTensor,
    time_iir::{
        BiquadCoeffs, biquad_backward_tdf2_into, biquad_forward_tdf2_into,
        ltv_one_pole_backward_into, ltv_one_pole_forward_into,
    },
};
use math_audio_iir_fir::BiquadFilterType;
use ndarray::{Array3, IxDyn};
use num_complex::Complex;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static TEST_SERIAL_LOCK: Mutex<()> = Mutex::new(());

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn count_allocs<R>(f: impl FnOnce() -> R) -> (R, usize) {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    let result = f();
    TRACKING.store(false, Ordering::SeqCst);
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    (result, count)
}

fn spectrum_fixture(nfft: usize, channels: usize) -> DiffTensor<f64> {
    DiffTensor::from_array(
        Array3::from_shape_fn((1, nfft / 2 + 1, channels), |(_, f, c)| {
            let im = if f == 0 || (nfft.is_multiple_of(2) && f == nfft / 2) {
                0.0
            } else {
                f as f64 * 0.001 + 0.05
            };
            Complex::new(f as f64 * 0.01 + c as f64 + 0.2, im)
        })
        .into_dyn(),
    )
}

fn time_fixture(nfft: usize, channels: usize) -> DiffTensor<f64> {
    DiffTensor::from_array(
        Array3::from_shape_fn((1, nfft, channels), |(_, t, c)| {
            Complex::new(((t as f64) * 0.17 + c as f64).sin(), 0.0)
        })
        .into_dyn(),
    )
}

#[test]
fn gain_forward_into_matches_forward_and_reuses_buffer() {
    let _guard = TEST_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gain = Gain::new(64, 2, 2).unwrap();
    let input = spectrum_fixture(64, 2);
    let expected = gain.forward(&input).unwrap();

    let mut out = DiffTensor::zeros(IxDyn(&[0]));
    gain.forward_into(&input, &mut out).unwrap();
    assert_eq!(out.data, expected.data);

    // Second call with a correctly shaped buffer must not reallocate.
    let ptr_before = out.data.as_ptr();
    gain.forward_into(&input, &mut out).unwrap();
    assert_eq!(out.data.shape(), expected.data.shape());
    assert_eq!(out.data.as_ptr(), ptr_before);
    assert_eq!(out.data, expected.data);
}

#[test]
fn gain_backward_into_matches_backward() {
    let _guard = TEST_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut via_owned = Gain::new(64, 2, 2).unwrap();
    let mut via_into = Gain::new(64, 2, 2).unwrap();
    let input = spectrum_fixture(64, 2);
    let output = via_owned.forward(&input).unwrap();
    let grad_output = DiffTensor::from_array(output.data.clone());

    let expected = via_owned.backward(&input, &output, &grad_output).unwrap();
    let mut grad_input = DiffTensor::zeros(IxDyn(&[0]));
    via_into
        .backward_into(&input, &output, &grad_output, &mut grad_input)
        .unwrap();
    assert_eq!(grad_input.data, expected.data);
    assert_eq!(via_into.gradients()[0], via_owned.gradients()[0]);
}

#[test]
fn delay_forward_into_matches_forward_and_reuses_buffer() {
    let _guard = TEST_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let delay = Delay::new(64, 2, 2, 0.0).unwrap();
    let input = spectrum_fixture(64, 2);
    let expected = delay.forward(&input).unwrap();

    let mut out = DiffTensor::zeros(IxDyn(&[0]));
    delay.forward_into(&input, &mut out).unwrap();
    assert_eq!(out.data, expected.data);

    let ptr_before = out.data.as_ptr();
    delay.forward_into(&input, &mut out).unwrap();
    assert_eq!(out.data.shape(), expected.data.shape());
    assert_eq!(out.data.as_ptr(), ptr_before);
    assert_eq!(out.data, expected.data);
}

#[test]
fn delay_backward_into_matches_backward() {
    let _guard = TEST_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut via_owned = Delay::new(64, 2, 2, 0.0).unwrap();
    let mut via_into = Delay::new(64, 2, 2, 0.0).unwrap();
    let input = spectrum_fixture(64, 2);
    let output = via_owned.forward(&input).unwrap();
    let grad_output = DiffTensor::from_array(output.data.clone());

    let expected = via_owned.backward(&input, &output, &grad_output).unwrap();
    let mut grad_input = DiffTensor::zeros(IxDyn(&[0]));
    via_into
        .backward_into(&input, &output, &grad_output, &mut grad_input)
        .unwrap();
    assert_eq!(grad_input.data, expected.data);
    assert_eq!(via_into.gradients()[0], via_owned.gradients()[0]);
}

#[test]
fn into_apis_resize_wrong_shaped_buffers() {
    let _guard = TEST_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gain = Gain::new(64, 2, 2).unwrap();
    let input = spectrum_fixture(64, 2);
    let expected = gain.forward(&input).unwrap();

    // Deliberately wrong shape: must be resized, not just overwritten.
    let mut out = DiffTensor::from_array(Array3::ones((1, 3, 2)).into_dyn());
    gain.forward_into(&input, &mut out).unwrap();
    assert_eq!(out.data.shape(), expected.data.shape());
    assert_eq!(out.data, expected.data);
}

fn assert_zero_alloc_steady_state(
    name: &str,
    module: &mut dyn DiffModule<f64>,
    input: &DiffTensor<f64>,
) {
    let mut out = DiffTensor::zeros(IxDyn(&[0]));
    let mut grad_in = DiffTensor::zeros(IxDyn(&[0]));

    // Warm-up pass (sizes buffers, caches plans/bases/workspaces).
    module.forward_into(input, &mut out).unwrap();
    let grad_out = DiffTensor::from_array(out.data.clone());
    module.zero_grad();
    module
        .backward_into(input, &out, &grad_out, &mut grad_in)
        .unwrap();
    module.zero_grad();
    module.backward_params_only(input, &out, &grad_out).unwrap();

    // Steady-state measurement: must perform 0 heap allocations.
    let (res_fwd, allocs_fwd) = count_allocs(|| module.forward_into(input, &mut out));
    res_fwd.unwrap();
    assert_eq!(
        allocs_fwd, 0,
        "{name}::forward_into allocated {allocs_fwd} times in steady state"
    );

    module.zero_grad();
    let (res_bwd, allocs_bwd) =
        count_allocs(|| module.backward_into(input, &out, &grad_out, &mut grad_in));
    res_bwd.unwrap();
    assert_eq!(
        allocs_bwd, 0,
        "{name}::backward_into allocated {allocs_bwd} times in steady state"
    );

    module.zero_grad();
    let (res_bp, allocs_bp) = count_allocs(|| module.backward_params_only(input, &out, &grad_out));
    res_bp.unwrap();
    assert_eq!(
        allocs_bp, 0,
        "{name}::backward_params_only allocated {allocs_bp} times in steady state"
    );
}

#[test]
fn zero_alloc_steady_state_all_diff_modules() {
    let _guard = TEST_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let nfft = 32;
    let ch = 2;
    let spec_in = spectrum_fixture(nfft, ch);
    let time_in = time_fixture(nfft, ch);

    assert_zero_alloc_steady_state("Fft", &mut Fft::<f64>::with_channels(nfft, ch), &time_in);
    assert_zero_alloc_steady_state("Ifft", &mut Ifft::<f64>::with_channels(nfft, ch), &spec_in);
    assert_zero_alloc_steady_state(
        "FftAntiAlias",
        &mut FftAntiAlias::<f64>::with_channels(nfft, ch, 12.0),
        &time_in,
    );
    assert_zero_alloc_steady_state(
        "IfftAntiAlias",
        &mut IfftAntiAlias::<f64>::with_channels(nfft, ch, 12.0),
        &spec_in,
    );
    assert_zero_alloc_steady_state(
        "Gain",
        &mut Gain::<f64>::new(nfft, ch, ch).unwrap(),
        &spec_in,
    );
    assert_zero_alloc_steady_state(
        "ParallelGain",
        &mut ParallelGain::<f64>::new(nfft, ch).unwrap(),
        &spec_in,
    );
    assert_zero_alloc_steady_state("Magnitude", &mut Magnitude::new(nfft, ch), &spec_in);
    assert_zero_alloc_steady_state(
        "Delay",
        &mut Delay::<f64>::new(nfft, ch, ch, 0.5).unwrap(),
        &spec_in,
    );
    assert_zero_alloc_steady_state(
        "ParallelDelay",
        &mut ParallelDelay::<f64>::new(nfft, ch, 0.5).unwrap(),
        &spec_in,
    );
    assert_zero_alloc_steady_state(
        "Matrix(Dense)",
        &mut Matrix::<f64>::new(nfft, ch, ch, MatrixType::Dense).unwrap(),
        &spec_in,
    );
    assert_zero_alloc_steady_state(
        "Matrix(Orthogonal)",
        &mut Matrix::<f64>::new(nfft, ch, ch, MatrixType::Orthogonal).unwrap(),
        &spec_in,
    );
    assert_zero_alloc_steady_state(
        "Biquad",
        &mut Biquad::<f64>::new(nfft, 48_000.0, 2, BiquadFilterType::Peak, ch, ch, 12.0).unwrap(),
        &spec_in,
    );
    assert_zero_alloc_steady_state(
        "ParallelBiquad",
        &mut ParallelBiquad::<f64>::new(nfft, 48_000.0, 2, BiquadFilterType::Peak, ch, 12.0)
            .unwrap(),
        &spec_in,
    );
    assert_zero_alloc_steady_state(
        "SosFilter",
        &mut SosFilter::<f64>::new(nfft, 2, ch, ch, 12.0).unwrap(),
        &spec_in,
    );
    assert_zero_alloc_steady_state(
        "SvFilter",
        &mut SvFilter::<f64>::new(nfft, 48_000.0, ch, ch, SvfType::Peak, 12.0).unwrap(),
        &spec_in,
    );
    assert_zero_alloc_steady_state(
        "GraphicEq",
        &mut GraphicEq::<f64>::new(nfft, 48_000.0, 10, ch, 12.0).unwrap(),
        &spec_in,
    );
    assert_zero_alloc_steady_state(
        "ParametricEq",
        &mut ParametricEq::<f64>::new(nfft, 48_000.0, 3, ch, PeqBandType::Peak, 12.0).unwrap(),
        &spec_in,
    );

    // Recursion, Series, Parallel
    let ff = Gain::<f64>::new(nfft, ch, ch).unwrap();
    let mut fb = Gain::<f64>::new(nfft, ch, ch).unwrap();
    fb.param.fill(0.15);
    assert_zero_alloc_steady_state(
        "Recursion",
        &mut Recursion::new(Box::new(ff), Box::new(fb)).unwrap(),
        &spec_in,
    );

    let mut series = Series::new(vec![
        Box::new(Gain::<f64>::new(nfft, ch, ch).unwrap()),
        Box::new(Delay::<f64>::new(nfft, ch, ch, 0.5).unwrap()),
    ])
    .unwrap();
    assert_zero_alloc_steady_state("Series", &mut series, &spec_in);

    let mut parallel = Parallel::new(
        Box::new(Gain::<f64>::new(nfft, ch, ch).unwrap()),
        Box::new(Delay::<f64>::new(nfft, ch, ch, 0.5).unwrap()),
    )
    .unwrap();
    assert_zero_alloc_steady_state("Parallel", &mut parallel, &spec_in);

    // Shell (implementing DiffModule<T>)
    let mut shell = Shell::new(
        Box::new(Fft::<f64>::with_channels(nfft, ch)),
        Box::new(
            Biquad::<f64>::new(nfft, 48_000.0, 2, BiquadFilterType::Peak, ch, ch, 12.0).unwrap(),
        ),
        Box::new(Magnitude::new(nfft, ch)),
    )
    .unwrap();
    assert_zero_alloc_steady_state("Shell", &mut shell, &time_in);

    // Graph<f64> multi-branch DAG steady-state zero-alloc
    let mut graph = Graph::<f64>::new();
    let g_in = graph.add_input();
    let g_fft = graph.add_module(g_in, Box::new(Fft::<f64>::with_channels(nfft, ch)));
    let g_bq = graph.add_module(
        g_fft,
        Box::new(
            Biquad::<f64>::new(nfft, 48_000.0, 1, BiquadFilterType::Peak, ch, ch, 12.0).unwrap(),
        ),
    );
    let g_dly = graph.add_module(
        g_fft,
        Box::new(Delay::<f64>::new(nfft, ch, ch, 0.5).unwrap()),
    );
    let g_sum = graph.add_sum(g_bq, g_dly);
    let g_out = graph.add_module(g_sum, Box::new(Magnitude::new(nfft, ch)));

    let mut graph_out = DiffTensor::zeros(IxDyn(&[0]));
    graph
        .forward_into(&[(g_in, &time_in)], g_out, &mut graph_out)
        .unwrap();
    let graph_grad = DiffTensor::from_array(graph_out.data.clone());
    graph.zero_grad();
    graph.backward_into(g_out, &graph_grad, false).unwrap();
    graph.zero_grad();
    graph.backward_params_only(g_out, &graph_grad).unwrap();

    let (res_gf, allocs_gf) =
        count_allocs(|| graph.forward_into(&[(g_in, &time_in)], g_out, &mut graph_out));
    res_gf.unwrap();
    assert_eq!(
        allocs_gf, 0,
        "Graph::forward_into allocated {allocs_gf} times"
    );

    graph.zero_grad();
    let (res_gb, allocs_gb) = count_allocs(|| graph.backward_into(g_out, &graph_grad, false));
    res_gb.unwrap();
    assert_eq!(
        allocs_gb, 0,
        "Graph::backward_into allocated {allocs_gb} times"
    );

    graph.zero_grad();
    let (res_gbp, allocs_gbp) = count_allocs(|| graph.backward_params_only(g_out, &graph_grad));
    res_gbp.unwrap();
    assert_eq!(
        allocs_gbp, 0,
        "Graph::backward_params_only allocated {allocs_gbp} times"
    );

    // time_iir zero-allocation *_into slice kernels
    let n = 128;
    let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.13).sin()).collect();
    let grad_y: Vec<f64> = (0..n).map(|i| (i as f64 * 0.07).cos()).collect();
    let mut y = vec![0.0_f64; n];
    let mut grad_x = vec![0.0_f64; n];
    let coeffs = BiquadCoeffs {
        b: [0.25, 0.5, 0.25],
        a: [-0.4, 0.15],
    };
    biquad_forward_tdf2_into(&x, coeffs, [0.0, 0.0], &mut y).unwrap();
    biquad_backward_tdf2_into(&x, &y, &grad_y, coeffs, [0.0, 0.0], &mut grad_x).unwrap();

    let (r_bf, a_bf) = count_allocs(|| biquad_forward_tdf2_into(&x, coeffs, [0.0, 0.0], &mut y));
    r_bf.unwrap();
    assert_eq!(a_bf, 0, "biquad_forward_tdf2_into allocated {a_bf} times");
    let (r_bb, a_bb) = count_allocs(|| {
        biquad_backward_tdf2_into(&x, &y, &grad_y, coeffs, [0.0, 0.0], &mut grad_x)
    });
    r_bb.unwrap();
    assert_eq!(a_bb, 0, "biquad_backward_tdf2_into allocated {a_bb} times");

    let a_seq = vec![0.8_f64; n];
    let mut grad_a = vec![0.0_f64; n];
    let mut grad_b = vec![0.0_f64; n];
    ltv_one_pole_forward_into(&a_seq, &x, 0.0, &mut y).unwrap();
    ltv_one_pole_backward_into(&a_seq, &y, 0.0, &grad_y, &mut grad_a, &mut grad_b).unwrap();

    let (r_lf, a_lf) = count_allocs(|| ltv_one_pole_forward_into(&a_seq, &x, 0.0, &mut y));
    r_lf.unwrap();
    assert_eq!(a_lf, 0, "ltv_one_pole_forward_into allocated {a_lf} times");
    let (r_lb, a_lb) = count_allocs(|| {
        ltv_one_pole_backward_into(&a_seq, &y, 0.0, &grad_y, &mut grad_a, &mut grad_b)
    });
    r_lb.unwrap();
    assert_eq!(a_lb, 0, "ltv_one_pole_backward_into allocated {a_lb} times");

    // implicit::diode_clipper zero-allocation *_into slice kernels
    let dp = DiffDiodeClipperParams {
        r_ohm: 2_200.0,
        c_farad: 10e-9,
        i_sat: 2.52e-9,
        eta_vt: 1.752 * 0.02585,
        sample_rate: 48_000.0,
    };
    let mut v_out = vec![0.0_f64; n];
    let mut s_out = vec![0.0_f64; n];
    let mut grad_u = vec![0.0_f64; n];
    diode_clipper_forward_into(&x, 0.0, dp, &mut v_out, &mut s_out).unwrap();
    diode_clipper_backward_into(&x, &v_out, &s_out, &grad_y, dp, &mut grad_u).unwrap();

    let (r_df, a_df) =
        count_allocs(|| diode_clipper_forward_into(&x, 0.0, dp, &mut v_out, &mut s_out));
    r_df.unwrap();
    assert_eq!(a_df, 0, "diode_clipper_forward_into allocated {a_df} times");
    let (r_db, a_db) =
        count_allocs(|| diode_clipper_backward_into(&x, &v_out, &s_out, &grad_y, dp, &mut grad_u));
    r_db.unwrap();
    assert_eq!(
        a_db, 0,
        "diode_clipper_backward_into allocated {a_db} times"
    );
}
