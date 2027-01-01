//! Non-Wolfram systems QA gates guarding against the systemic bugs found in
//! the 2026-12 workspace audit (`math-autodiff`, `math-optimisation`, `math-rir`).

use math_audio_autodiff::delay::Delay;
use math_audio_autodiff::fft::{Fft, FftAntiAlias, Ifft, IfftAntiAlias};
use math_audio_autodiff::module::DiffModule;
use math_audio_autodiff::tensor::DiffTensor;
use math_audio_optimisation::cobyla::{CobylaConfig, CobylaRhoBegin, CobylaStopTols, cobyla};
use math_audio_optimisation::{
    DEConfigBuilder, LMConfig, Strategy, differential_evolution, levenberg_marquardt,
};
use math_rir::{MultiSlopeConfig, SsirConfig, analyze_rir, estimate_multi_slope_decay};
use ndarray::{Array1, ArrayD, IxDyn};
use num_complex::Complex64;

#[test]
fn autodiff_fft_antialias_roundtrip_and_delay_pipeline() {
    let nfft = 32usize;
    let decay_db = 20.0_f64;

    // 1. Full-vector FftAntiAlias -> IfftAntiAlias round-trip (t = 0..N-1).
    let fft_aa = FftAntiAlias::<f64>::new(nfft, decay_db);
    let ifft_aa = IfftAntiAlias::<f64>::new(nfft, decay_db);

    let x_data = ArrayD::from_shape_fn(IxDyn(&[1, nfft, 1]), |idx| {
        let t = idx[1] as f64;
        Complex64::new((0.37 * t).sin() + 0.5 * (0.19 * t).cos(), 0.0)
    });
    let x = DiffTensor::from_array(x_data.clone());
    let spec = fft_aa.forward(&x).unwrap();
    let rec = ifft_aa.forward(&spec).unwrap();

    for t in 0..nfft {
        let err = (rec.data[[0, t, 0]].re - x_data[[0, t, 0]].re).abs();
        assert!(
            err < 1e-10,
            "FftAntiAlias -> IfftAntiAlias round-trip failed at sample {t}: err={err:.3e}"
        );
    }

    // 2. End-to-end Fft -> Delay(tau = 4.0) -> Ifft integer impulse shift.
    let fft = Fft::<f64>::new(nfft);
    let ifft = Ifft::<f64>::new(nfft);
    let delay = Delay::<f64>::new(nfft, 1, 1, 4.0).unwrap();

    let mut imp_data = ArrayD::from_elem(IxDyn(&[1, nfft, 1]), Complex64::new(0.0, 0.0));
    imp_data[[0, 2, 0]] = Complex64::new(1.0, 0.0);
    let imp = DiffTensor::from_array(imp_data);
    let shifted = ifft
        .forward(&delay.forward(&fft.forward(&imp).unwrap()).unwrap())
        .unwrap();

    for t in 0..nfft {
        let expected = if t == 6 { 1.0 } else { 0.0 };
        let err = (shifted.data[[0, t, 0]].re - expected).abs();
        assert!(
            err < 1e-11,
            "Fft -> Delay(4) -> Ifft mismatch at sample {t}: got {}, expected {expected}",
            shifted.data[[0, t, 0]].re
        );
    }
}

#[test]
fn autodiff_delay_sign_flip_cache_invariance() {
    let nfft = 16usize;
    let n_bins = nfft / 2 + 1;
    let mut delay = Delay::<f64>::new(nfft, 1, 1, 1.0).unwrap();
    let x = DiffTensor::from_array(ArrayD::from_elem(
        IxDyn(&[1, n_bins, 1]),
        Complex64::new(1.0, 0.0),
    ));

    delay.param[[0, 0]] = 2.0;
    let y_pos = delay.forward(&x).unwrap();

    // Flipping the parameter sign must invalidate the response cache.
    delay.param[[0, 0]] = -2.0;
    let y_neg = delay.forward(&x).unwrap();

    let diff = (y_pos.data[[0, 3, 0]] - y_neg.data[[0, 3, 0]]).norm();
    assert!(
        diff > 0.1,
        "Delay response cache failed to invalidate on sign flip (diff={diff:.3e})"
    );
}

#[test]
fn optimisation_cobyla_negative_objective_and_lm_active_bound_and_lshade() {
    // 1. COBYLA on a strictly negative objective must not terminate after 1 eval.
    let obj = |x: &Array1<f64>| (x[0] - 1.0).powi(2) + (x[1] + 2.0).powi(2) - 100.0;
    let cfg = CobylaConfig {
        x0: Array1::from(vec![0.0, 0.0]),
        bounds: vec![(-5.0, 5.0), (-5.0, 5.0)],
        rho_begin: CobylaRhoBegin::All(1.0),
        stop_tol: CobylaStopTols::default(),
        maxeval: 400,
    };
    let report = cobyla(&obj, &[], cfg).expect("cobyla should succeed");
    assert!(
        report.nfev > 5 && report.fun < -99.9,
        "COBYLA failed on negative objective: nfev={}, fun={}",
        report.nfev,
        report.fun
    );

    // 2. Levenberg-Marquardt with active box constraints must converge onto boundary.
    let res = |x: &Array1<f64>| Array1::from(vec![x[0] - 3.0, x[1] + 4.0]);
    let lm_cfg = LMConfig {
        maxiter: 100,
        maxeval: None,
        tol: 1e-10,
        atol: 1e-10,
        lambda_init: 1.0,
        jacobian_epsilon: 1e-8,
        jacobian: None,
        x0: Array1::from(vec![0.2, 0.5]),
        weights: None,
        disp: false,
        callback: None,
    };
    let lm = levenberg_marquardt(&res, &[(0.0, 1.0), (-2.0, 2.0)], lm_cfg)
        .expect("LM should converge on active bounds");
    assert!(
        (lm.x[0] - 1.0).abs() < 1e-4 && (lm.x[1] + 2.0).abs() < 1e-4,
        "LM failed to reach active bound (1, -2): got {:?}",
        lm.x
    );

    // 3. L-SHADE (with SHADE adaptive_state) converges on 3D sphere.
    let sphere = |x: &Array1<f64>| x.iter().map(|v| v * v).sum::<f64>();
    let de_cfg = DEConfigBuilder::new()
        .strategy(Strategy::LShadeBin)
        .popsize(12)
        .maxiter(80)
        .seed(42)
        .build()
        .expect("valid L-SHADE config");
    let de =
        differential_evolution(&sphere, &[(-5.0, 5.0); 3], de_cfg).expect("L-SHADE should succeed");
    assert!(
        de.fun < 1e-4,
        "L-SHADE failed to converge on 3D sphere: fun={:.3e}",
        de.fun
    );
}

#[test]
fn rir_mixing_time_diffuse_tail_and_multi_slope_decay() {
    let fs = 48_000.0_f64;

    // 1. Direct sound + sparse early reflections + diffuse Gaussian tail at 20 ms.
    //    Abel & Huang normalized echo density must detect mixing before the 50 ms fallback.
    let n = (0.3 * fs) as usize;
    let mut rir = vec![0.0_f32; n];
    rir[100] = 1.0;
    rir[300] = 0.25;
    rir[550] = -0.18;
    // Deterministic Box-Muller Gaussian diffuse tail starting at 20 ms (~960 samples).
    let tail_start = (0.020 * fs) as usize;
    let mut state: u64 = 0x1234_5678_9abc_def0;
    let mut next_u01 = || -> f64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    };
    for (i, sample) in rir.iter_mut().enumerate().skip(tail_start) {
        let u1 = next_u01().max(1e-12);
        let u2 = next_u01();
        let g = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        let t = (i - tail_start) as f64 / fs;
        let env = (-6.907755 * t / 0.4).exp();
        *sample = (0.05 * env * g) as f32;
    }
    let ssir = analyze_rir(&rir, &SsirConfig::new(fs));
    let tm_ms = ssir.mixing_time_ms();
    assert!(
        tm_ms > 10.0 && tm_ms < 40.0,
        "Abel-Huang mixing time should trigger near 20 ms transition, got {tm_ms:.2} ms"
    );

    // 2. Multi-slope decay estimator on a clean double-slope exponential energy decay.
    let len = (1.5 * fs) as usize;
    let mut double_slope = vec![0.0_f32; len];
    let tau1 = 0.2 / (6.0 * 10.0_f64.ln());
    let tau2 = 1.2 / (6.0 * 10.0_f64.ln());
    for (i, s) in double_slope.iter_mut().enumerate() {
        let t = i as f64 / fs;
        // Energy = e^{-t/tau1} + 0.05 * e^{-t/tau2} -> amplitude = sqrt(energy)
        let e = (-t / tau1).exp() + 0.05 * (-t / tau2).exp();
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        *s = (sign * e.sqrt()) as f32;
    }
    let ms = estimate_multi_slope_decay(&double_slope, fs, &MultiSlopeConfig::default());
    assert!(
        ms.slopes.len() >= 2,
        "estimate_multi_slope_decay should resolve >= 2 slopes, got {:?}",
        ms.slopes
    );
}
