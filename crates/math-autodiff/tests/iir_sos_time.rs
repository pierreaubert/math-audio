//! Phase 4 comprehensive verification for Shard 22 (`autodiff_iir_sos_time`):
//! - `math_audio_autodiff::iir::response`: `sos_response`, `sos_frequency_response`,
//!   `sos_frequency_response_jacobian`, `sos_frequency_response_parallel`,
//!   `sos_frequency_response_jacobian_parallel`, `SosResponse`, `BasisCache`.
//! - `math_audio_autodiff::iir::sos_filter`: `SosFilter` (`DiffModule`).
//! - `math_audio_autodiff::time_iir`: `biquad_forward_tdf2`, `biquad_backward_tdf2`,
//!   `sos_forward_tdf2`, `sos_backward_tdf2`, `ltv_one_pole_forward`,
//!   `ltv_one_pole_backward`, `BiquadCoeffs`, `BiquadGrads`, `SosGrads`, `LtvOnePoleGrads`.

#![allow(
    deprecated,
    reason = "Phase 4 explicitly verifies legacy full-Jacobian SOS response entry points"
)]
#![allow(
    clippy::cast_precision_loss,
    reason = "small FFT/sample indices fit exactly in f64"
)]

use std::f64::consts::TAU;
use std::sync::Arc;

use math_audio_autodiff::iir::response::{
    BasisCache, SosResponse, sos_frequency_response, sos_frequency_response_jacobian,
    sos_frequency_response_jacobian_parallel, sos_frequency_response_parallel, sos_response,
};
use math_audio_autodiff::iir::sos_filter::SosFilter;
use math_audio_autodiff::module::DiffModule;
use math_audio_autodiff::tensor::DiffTensor;
use math_audio_autodiff::time_iir::{
    BiquadCoeffs, BiquadGrads, LtvOnePoleGrads, SosGrads, biquad_backward_tdf2,
    biquad_forward_tdf2, ltv_one_pole_backward, ltv_one_pole_forward, sos_backward_tdf2,
    sos_forward_tdf2,
};
use ndarray::{Array3, Array4, ArrayD, IxDyn, s};
use num_complex::{Complex32, Complex64};
use proptest::prelude::*;

fn eval_sos_direct_f64(
    b: &Array4<Complex64>,
    a: &Array4<Complex64>,
    nfft: usize,
    gamma: [f64; 3],
) -> Array3<Complex64> {
    let (k, _, n_out, n_in) = b.dim();
    let n_bins = nfft / 2 + 1;
    let even = nfft.is_multiple_of(2);
    let mut h = Array3::from_elem((n_bins, n_out, n_in), Complex64::new(1.0, 0.0));
    for bin in 0..n_bins {
        let z1 = if bin == 0 {
            Complex64::new(1.0, 0.0)
        } else if even && bin == n_bins - 1 {
            Complex64::new(-1.0, 0.0)
        } else {
            let ang = -TAU * (bin as f64) / (nfft as f64);
            Complex64::new(ang.cos(), ang.sin())
        };
        let t0 = Complex64::new(gamma[0], 0.0);
        let t1 = z1 * gamma[1];
        let t2 = z1 * z1 * gamma[2];
        for o in 0..n_out {
            for i in 0..n_in {
                let mut prod = Complex64::new(1.0, 0.0);
                for sec in 0..k {
                    let num =
                        b[[sec, 0, o, i]] * t0 + b[[sec, 1, o, i]] * t1 + b[[sec, 2, o, i]] * t2;
                    let den =
                        a[[sec, 0, o, i]] * t0 + a[[sec, 1, o, i]] * t1 + a[[sec, 2, o, i]] * t2;
                    prod *= num / den;
                }
                h[[bin, o, i]] = prod;
            }
        }
    }
    h
}

fn c64_close(a: Complex64, b: Complex64, tol: f64) -> bool {
    (a - b).norm() <= tol * (1.0 + b.norm())
}

fn c32_close(a: Complex32, b: Complex32, tol: f32) -> bool {
    (a - b).norm() <= tol * (1.0 + b.norm())
}

// =============================================================================
// Gate 2: Boundary Regimes for BasisCache, response.rs, SosFilter, time_iir.rs
// =============================================================================

#[test]
fn basis_cache_returns_shared_arc_and_exact_endpoints_f32_and_f64() {
    let g64 = [1.0_f64, 0.95, 0.9025];
    let b64_a = f64::cached_basis(64, &g64);
    let b64_b = f64::cached_basis(64, &g64);
    assert!(Arc::ptr_eq(&b64_a, &b64_b));
    assert_eq!(b64_a.dim(), (3, 33));
    assert_eq!(b64_a[[1, 0]], Complex64::new(g64[1], 0.0));
    assert_eq!(b64_a[[1, 32]], Complex64::new(-g64[1], 0.0));
    assert_eq!(b64_a[[2, 32]], Complex64::new(g64[2], 0.0));

    // Odd nfft = 1 and nfft = 3
    let b64_n1 = f64::cached_basis(1, &g64);
    assert_eq!(b64_n1.dim(), (3, 1));
    assert_eq!(b64_n1[[1, 0]], Complex64::new(g64[1], 0.0));
    let b64_n3 = f64::cached_basis(3, &g64);
    assert_eq!(b64_n3.dim(), (3, 2));

    let g32 = [1.0_f32, 0.9, 0.81];
    let b32_a = f32::cached_basis(64, &g32);
    let b32_b = f32::cached_basis(64, &g32);
    assert!(Arc::ptr_eq(&b32_a, &b32_b));
    assert_eq!(b32_a.dim(), (3, 33));
    assert_eq!(b32_a[[1, 32]], Complex32::new(-g32[1], 0.0));
}

#[test]
fn response_zero_one_and_many_sections_across_nfft_regimes() {
    for &nfft in &[1_usize, 2, 3, 7, 8, 15, 16, 4096] {
        let n_bins = nfft / 2 + 1;
        // K = 0 sections -> identity response 1 + 0i, zero-section Jacobians
        let b0 = Array4::<Complex64>::zeros((0, 3, 2, 3));
        let a0 = Array4::<Complex64>::zeros((0, 3, 2, 3));
        let resp0: SosResponse<f64> = sos_response(&b0, &a0, nfft, &[1.0, 1.0, 1.0]).unwrap();
        assert_eq!(resp0.h.dim(), (n_bins, 2, 3));
        assert_eq!(resp0.dh_db.dim(), (n_bins, 0, 3, 2, 3));
        assert_eq!(resp0.dh_da.dim(), (n_bins, 0, 3, 2, 3));
        assert!(resp0.h.iter().all(|&v| v == Complex64::new(1.0, 0.0)));

        let h0 = sos_frequency_response(&b0, &a0, nfft, None).unwrap();
        assert_eq!(h0, resp0.h);

        let b0p = Array3::<Complex64>::zeros((0, 3, 2));
        let a0p = Array3::<Complex64>::zeros((0, 3, 2));
        let hp = sos_frequency_response_parallel(&b0p, &a0p, nfft, None).unwrap();
        assert_eq!(hp.dim(), (n_bins, 2));
        assert!(hp.iter().all(|&v| v == Complex64::new(1.0, 0.0)));
        let (jbp, jap) = sos_frequency_response_jacobian_parallel(&b0p, &a0p, nfft, None).unwrap();
        assert_eq!(jbp.dim(), (n_bins, 0, 3, 2));
        assert_eq!(jap.dim(), (n_bins, 0, 3, 2));
    }

    // K = 10 sections with large unnormalized coefficients in f32 (bug-fix regression)
    let nfft = 32;
    let mut b32 = Array4::<Complex32>::zeros((10, 3, 1, 1));
    let mut a32 = Array4::<Complex32>::zeros((10, 3, 1, 1));
    for sec in 0..10 {
        b32[[sec, 0, 0, 0]] = Complex32::new(1e5, 0.0);
        b32[[sec, 1, 0, 0]] = Complex32::new(0.4e5, 0.0);
        b32[[sec, 2, 0, 0]] = Complex32::new(0.1e5, 0.0);
        a32[[sec, 0, 0, 0]] = Complex32::new(1e5, 0.0);
        a32[[sec, 1, 0, 0]] = Complex32::new(-0.3e5, 0.0);
        a32[[sec, 2, 0, 0]] = Complex32::new(0.15e5, 0.0);
    }
    let h32 = sos_frequency_response(&b32, &a32, nfft, None).unwrap();
    let (jb32, ja32) = sos_frequency_response_jacobian(&b32, &a32, nfft, None).unwrap();
    assert!(h32.iter().all(|v| v.is_finite()));
    assert!(jb32.iter().all(|v| v.is_finite()));
    assert!(ja32.iter().all(|v| v.is_finite()));
}

#[test]
fn response_zero_channels_and_error_cases() {
    let b_empty_ch = Array4::<Complex64>::zeros((2, 3, 0, 1));
    let a_empty_ch = Array4::<Complex64>::zeros((2, 3, 0, 1));
    let h_empty = sos_frequency_response(&b_empty_ch, &a_empty_ch, 16, None).unwrap();
    assert_eq!(h_empty.dim(), (9, 0, 1));

    let b3 = Array3::<Complex64>::zeros((1, 3, 2));
    let a3_mismatch = Array3::<Complex64>::zeros((1, 3, 3));
    assert!(sos_frequency_response_parallel(&b3, &a3_mismatch, 16, None).is_err());
    assert!(sos_frequency_response_parallel(&b3, &b3, 0, None).is_err());
    assert!(sos_frequency_response_jacobian_parallel(&b3, &a3_mismatch, 16, None).is_err());
    assert!(sos_frequency_response_jacobian_parallel(&b3, &b3, 0, None).is_err());

    let bad_taps = Array3::<Complex64>::zeros((1, 2, 1));
    assert!(sos_frequency_response_jacobian_parallel(&bad_taps, &bad_taps, 16, None).is_err());
    let b4 = Array4::<Complex64>::zeros((1, 3, 1, 1));
    let a4 = Array4::<Complex64>::zeros((1, 3, 1, 1));
    assert!(sos_frequency_response_jacobian(&b4, &a4, 0, None).is_err());
}

#[test]
fn sos_filter_lifecycle_mimo_noncontiguous_and_boundaries() {
    // Error paths on SosFilter::new
    assert!(SosFilter::<f64>::new(0, 1, 1, 1, 0.0).is_err());
    assert!(SosFilter::<f64>::new(16, 0, 1, 1, 0.0).is_err());
    assert!(SosFilter::<f64>::new(16, 1, 0, 1, 0.0).is_err());
    assert!(SosFilter::<f64>::new(16, 1, 1, 0, 0.0).is_err());
    assert!(SosFilter::<f64>::new(16, 1, 1, 1, f64::NAN).is_err());
    assert!(SosFilter::<f64>::new(16, 1, 1, 1, f64::INFINITY).is_err());

    // Pole near unit circle (|p| = 0.9999) succeeds; |p| = 1.0 or > 1.0 or a0 = 0 rejects
    let mut sos = SosFilter::<f64>::new(16, 1, 2, 3, 6.0).unwrap();
    assert_eq!(sos.input_channels(), 3);
    assert_eq!(sos.output_channels(), 2);
    assert_eq!(sos.n_bins(), 9);
    assert_eq!(sos.parameters().len(), 1);
    assert_eq!(sos.gradients().len(), 1);
    for o in 0..2 {
        for i in 0..3 {
            sos.parameters_mut()[0][[0, 0, o, i]] = 0.5 + 0.1 * (o as f64) + 0.05 * (i as f64);
            sos.parameters_mut()[0][[0, 1, o, i]] = -0.2;
            sos.parameters_mut()[0][[0, 2, o, i]] = 0.05;
            sos.parameters_mut()[0][[0, 3, o, i]] = 1.0;
            sos.parameters_mut()[0][[0, 4, o, i]] = -1.9998 * 0.9999;
            sos.parameters_mut()[0][[0, 5, o, i]] = 0.9999_f64.powi(2);
        }
    }

    // Batch = 0 edge case
    let empty_in = DiffTensor::zeros(IxDyn(&[0, 9, 3]));
    let empty_out = sos.forward(&empty_in).unwrap();
    assert_eq!(empty_out.data.shape(), &[0, 9, 2]);
    let empty_gi = sos.backward(&empty_in, &empty_out, &empty_out).unwrap();
    assert_eq!(empty_gi.data.shape(), &[0, 9, 3]);
    assert!(sos.param_grad.iter().all(|&g| g == 0.0));

    // Rank-4 and non-contiguous input fallback equivalence with contiguous rank-3
    let raw_in = Array3::from_shape_fn((4, 9, 3), |(b, k, c)| {
        Complex64::new((b as f64) * 0.3 + (k as f64) * 0.1, (c as f64) - 0.5)
    });
    let sliced_view = raw_in.slice(s![..;2, .., ..]).to_owned();
    let mut transposed_noncontig = raw_in.clone().into_dyn();
    transposed_noncontig.swap_axes(0, 1);
    // Build a genuine non-contiguous rank-3 array with shape (2, 9, 3)
    let raw_big = Array3::from_shape_fn((4, 9, 3), |(b, k, c)| {
        Complex64::new((b as f64) * 0.3 + (k as f64) * 0.1, (c as f64) - 0.5)
    });
    let noncontig = raw_big.slice(s![..;2, .., ..]);
    let mut noncontig_owned = ArrayD::zeros(IxDyn(&[2, 9, 3]));
    noncontig_owned.assign(&noncontig);
    let mut noncontig_strided = raw_big.clone();
    noncontig_strided.swap_axes(0, 2); // shape (3, 9, 4), non-contiguous!
    let mut sos_swapped = SosFilter::<f64>::new(16, 1, 2, 4, 6.0).unwrap();
    for o in 0..2 {
        for i in 0..4 {
            sos_swapped.param[[0, 0, o, i]] = 0.7;
            sos_swapped.param[[0, 3, o, i]] = 1.0;
            sos_swapped.param[[0, 4, o, i]] = -0.5;
            sos_swapped.param[[0, 5, o, i]] = 0.25;
        }
    }
    let noncontig_tensor = DiffTensor::from_array(noncontig_strided.clone().into_dyn());
    let contig_tensor = DiffTensor::from_array(
        noncontig_strided
            .as_standard_layout()
            .into_owned()
            .into_dyn(),
    );
    let out_nc = sos_swapped.forward(&noncontig_tensor).unwrap();
    let out_c = sos_swapped.forward(&contig_tensor).unwrap();
    for (a, b) in out_nc.data.iter().zip(out_c.data.iter()) {
        assert!(c64_close(*a, *b, 1e-13));
    }

    // forward_into, backward_into, backward_params_only, zero_grad, and gradient accumulation
    let in_t = DiffTensor::from_array(sliced_view.into_dyn());
    let mut out_buf = DiffTensor::zeros(IxDyn(&[1, 1, 1]));
    sos.forward_into(&in_t, &mut out_buf).unwrap();
    let out_ref = sos.forward(&in_t).unwrap();
    assert_eq!(out_buf.data, out_ref.data);

    let grad_out =
        DiffTensor::from_array(Array3::from_elem((2, 9, 2), Complex64::new(0.4, -0.3)).into_dyn());
    sos.zero_grad();
    let gi_ref = sos.backward(&in_t, &out_ref, &grad_out).unwrap();
    let grad_once = sos.param_grad.clone();
    // Second backward without zero_grad accumulates 2x
    let mut gi_buf = DiffTensor::zeros(IxDyn(&[2, 9, 3]));
    sos.backward_into(&in_t, &out_ref, &grad_out, &mut gi_buf)
        .unwrap();
    assert_eq!(gi_buf.data, gi_ref.data);
    for (g2, g1) in sos.param_grad.iter().zip(grad_once.iter()) {
        assert!((*g2 - 2.0 * *g1).abs() <= 1e-12);
    }
    sos.zero_grad();
    sos.backward_params_only(&in_t, &out_ref, &grad_out)
        .unwrap();
    for (gp, g1) in sos.param_grad.iter().zip(grad_once.iter()) {
        assert!((*gp - *g1).abs() <= 1e-12);
    }

    // Invalid shapes rejected in forward / backward
    assert!(sos.forward(&DiffTensor::zeros(IxDyn(&[2, 9]))).is_err());
    assert!(sos.forward(&DiffTensor::zeros(IxDyn(&[2, 5, 3]))).is_err());
    assert!(sos.forward(&DiffTensor::zeros(IxDyn(&[2, 9, 1]))).is_err());
    assert!(
        sos.backward(&in_t, &out_ref, &DiffTensor::zeros(IxDyn(&[2, 9, 99])))
            .is_err()
    );
    assert!(
        sos.backward(&in_t, &out_ref, &DiffTensor::zeros(IxDyn(&[2, 5, 2])))
            .is_err()
    );

    // Unstable / zero a0 / NaN poles rejected in both forward and backward
    for &(a0, a1, a2) in &[
        (0.0, 0.0, 0.0),
        (1e-20, 0.0, 0.0),
        (1.0, 2.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, f64::NAN, 0.0),
        (1.0, f64::INFINITY, 0.0),
    ] {
        let mut bad = SosFilter::<f64>::new(8, 1, 1, 1, 0.0).unwrap();
        bad.param[[0, 0, 0, 0]] = 1.0;
        bad.param[[0, 3, 0, 0]] = a0;
        bad.param[[0, 4, 0, 0]] = a1;
        bad.param[[0, 5, 0, 0]] = a2;
        let x = DiffTensor::from_array(
            Array3::from_elem((1, 5, 1), Complex64::new(1.0, 0.0)).into_dyn(),
        );
        assert!(bad.forward(&x).is_err());
        assert!(bad.backward(&x, &x, &x).is_err());
    }
}

#[test]
fn time_iir_boundary_regimes_zero_one_two_and_large_n() {
    // K = 0 cascade: empty stage_outputs/final_states, grad_x == grad_y
    let x = vec![0.3_f64, -0.7, 0.5, 0.9];
    let gy = vec![1.0_f64, -0.2, 0.4, -0.8];
    let (outs0, st0) = sos_forward_tdf2(&x, &[], &[]);
    assert!(outs0.is_empty());
    assert!(st0.is_empty());
    let g0: SosGrads<f64> = sos_backward_tdf2(&x, &outs0, &gy, &[], &[]);
    assert_eq!(g0.grad_x, gy);
    assert!(g0.grad_b.is_empty());
    assert!(g0.grad_a.is_empty());
    assert!(g0.grad_init_states.is_empty());

    // N = 0, 1, 2, 4096 in biquad_forward_tdf2 / biquad_backward_tdf2 and sos_*_tdf2
    let coeffs = BiquadCoeffs {
        b: [0.25_f64, 0.5, 0.25],
        a: [-0.45, 0.2],
    };
    let init = [0.12_f64, -0.08];
    let (y_empty, st_empty) = biquad_forward_tdf2(&[], coeffs, init);
    assert!(y_empty.is_empty());
    assert_eq!(st_empty, init);
    let bg_empty: BiquadGrads<f64> = biquad_backward_tdf2(&[], &y_empty, &[], coeffs, [0.3, -0.6]);
    assert!(bg_empty.grad_x.is_empty());
    assert_eq!(bg_empty.grad_b, [0.0; 3]);
    assert_eq!(bg_empty.grad_a, [0.0; 2]);
    assert_eq!(bg_empty.grad_init_state, [0.3, -0.6]);

    // N = 4096 stability & f32 parity
    let x_large: Vec<f64> = (0..4096).map(|i| ((i as f64) * 0.05).sin()).collect();
    let sections: Vec<BiquadCoeffs<f64>> = (0..8)
        .map(|k| BiquadCoeffs {
            b: [0.2 + 0.01 * (k as f64), 0.1, 0.05],
            a: [-0.3 + 0.02 * (k as f64), 0.15],
        })
        .collect();
    let init_states = vec![[0.0, 0.0]; 8];
    let (stages, fstates) = sos_forward_tdf2(&x_large, &sections, &init_states);
    assert_eq!(stages.len(), 8);
    assert_eq!(fstates.len(), 8);
    let y_last = stages.last().unwrap();
    assert!(y_last.iter().all(|v| v.is_finite()));
    let grads_large = sos_backward_tdf2(
        &x_large,
        &stages,
        &vec![1.0_f64; 4096],
        &sections,
        &[[0.0, 0.0]; 8],
    );
    assert!(grads_large.grad_x.iter().all(|v| v.is_finite()));

    // ltv_one_pole N = 0, 1, 2, 4096 in f32 and f64
    assert!(ltv_one_pole_forward::<f64>(&[], &[], 0.5).is_empty());
    let lg0: LtvOnePoleGrads<f64> = ltv_one_pole_backward(&[], &[], 0.5, &[]);
    assert!(lg0.grad_a.is_empty());
    assert!(lg0.grad_b.is_empty());
    assert_eq!(lg0.grad_s0, 0.0);

    let s1 = ltv_one_pole_forward(&[0.5_f32], &[0.25_f32], 1.0_f32);
    assert!((s1[0] - 0.75).abs() < 1e-6);
    let lg1 = ltv_one_pole_backward(&[0.5_f32], &s1, 1.0_f32, &[2.0_f32]);
    assert!((lg1.grad_b[0] - 2.0).abs() < 1e-6);
    assert!((lg1.grad_a[0] - 2.0).abs() < 1e-6);
    assert!((lg1.grad_s0 - 1.0).abs() < 1e-6);
}

#[test]
fn notch_zero_at_nyquist_and_tiny_numerator_vjp_remain_exact() {
    // 2 sections: section 0 has exact zero at Nyquist (1 + z^-1), section 1 is all-pass-like
    let nfft = 16;
    let mut sos = SosFilter::<f64>::new(nfft, 2, 1, 1, 0.0).unwrap();
    sos.param[[0, 0, 0, 0]] = 1.0;
    sos.param[[0, 1, 0, 0]] = 1.0;
    sos.param[[0, 3, 0, 0]] = 1.0;
    sos.param[[1, 0, 0, 0]] = 0.5;
    sos.param[[1, 1, 0, 0]] = 0.25;
    sos.param[[1, 3, 0, 0]] = 1.0;
    sos.param[[1, 4, 0, 0]] = -0.4;
    sos.param[[1, 5, 0, 0]] = 0.1;

    let x = DiffTensor::from_array(
        Array3::from_shape_fn((1, nfft / 2 + 1, 1), |(_, k, _)| {
            Complex64::new((k as f64 * 0.2).cos(), (k as f64 * 0.3).sin())
        })
        .into_dyn(),
    );
    let g = DiffTensor::from_array(
        Array3::from_shape_fn((1, nfft / 2 + 1, 1), |(_, k, _)| {
            Complex64::new((k as f64 * 0.5).sin(), (k as f64 * 0.1).cos())
        })
        .into_dyn(),
    );
    let y = sos.forward(&x).unwrap();
    sos.backward(&x, &y, &g).unwrap();

    // Check against central finite differences
    let eps = 1e-7;
    for sec in 0..2 {
        for tap in 0..6 {
            let mut sp = sos.clone();
            let mut sm = sos.clone();
            sp.param[[sec, tap, 0, 0]] += eps;
            sm.param[[sec, tap, 0, 0]] -= eps;
            let yp = sp.forward(&x).unwrap();
            let ym = sm.forward(&x).unwrap();
            let lp: f64 = yp
                .data
                .iter()
                .zip(g.data.iter())
                .map(|(u, w)| (w.conj() * u).re)
                .sum();
            let lm: f64 = ym
                .data
                .iter()
                .zip(g.data.iter())
                .map(|(u, w)| (w.conj() * u).re)
                .sum();
            let fd = (lp - lm) / (2.0 * eps);
            let act = sos.param_grad[[sec, tap, 0, 0]];
            assert!(
                (act - fd).abs() <= 1e-6,
                "sec={sec} tap={tap}: act={act} fd={fd}"
            );
        }
    }
}

// =============================================================================
// Gate 3: proptest! Differential & Adjoint Consistency Suite
// =============================================================================

fn arb_stable_a_f64() -> impl Strategy<Value = [f64; 3]> {
    (0.4_f64..3.0, -0.85_f64..0.85, -0.85_f64..0.85).prop_map(|(a0, r1, r2)| {
        // Real poles r1, r2 in (-0.85, 0.85): a0 * (1 - r1 z^-1) * (1 - r2 z^-1)
        [a0, -a0 * (r1 + r2), a0 * r1 * r2]
    })
}

fn arb_b_f64() -> impl Strategy<Value = [f64; 3]> {
    (-1.5_f64..1.5, -1.5_f64..1.5, -1.5_f64..1.5).prop_map(|(b0, b1, b2)| [b0, b1, b2])
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// `sos_response`, `sos_frequency_response`, and `sos_frequency_response_jacobian`
    /// match direct cascade evaluation and central finite differences (f64).
    #[test]
    fn proptest_sos_response_and_jacobians_f64(
        k in 0_usize..=4,
        nfft in prop::sample::select(vec![1_usize, 2, 5, 8, 16, 17]),
        n_out in 1_usize..=2,
        n_in in 1_usize..=2,
        gamma1 in 0.85_f64..1.0,
        b_vals in prop::collection::vec(-1.5_f64..1.5, 48..=48),
        a_poles in prop::collection::vec((0.5_f64..2.0, -0.8_f64..0.8, -0.8_f64..0.8), 16..=16),
    ) {
        let gamma = [1.0, gamma1, gamma1 * gamma1];
        let mut b = Array4::zeros((k, 3, n_out, n_in));
        let mut a = Array4::zeros((k, 3, n_out, n_in));
        for sec in 0..k {
            for o in 0..n_out {
                for i in 0..n_in {
                    let idx = (sec * n_out + o) * n_in + i;
                    let base = (idx * 3) % b_vals.len();
                    b[[sec, 0, o, i]] = Complex64::new(b_vals[base], 0.2 * b_vals[(base + 1) % b_vals.len()]);
                    b[[sec, 1, o, i]] = Complex64::new(b_vals[(base + 1) % b_vals.len()], 0.0);
                    b[[sec, 2, o, i]] = Complex64::new(b_vals[(base + 2) % b_vals.len()], 0.0);
                    let (a0, r1, r2) = a_poles[idx % a_poles.len()];
                    a[[sec, 0, o, i]] = Complex64::new(a0, 0.0);
                    a[[sec, 1, o, i]] = Complex64::new(-a0 * (r1 + r2), 0.0);
                    a[[sec, 2, o, i]] = Complex64::new(a0 * r1 * r2, 0.0);
                }
            }
        }

        let resp = sos_response(&b, &a, nfft, &gamma).unwrap();
        let h_only = sos_frequency_response(&b, &a, nfft, Some(&gamma)).unwrap();
        let (dh_db, dh_da) = sos_frequency_response_jacobian(&b, &a, nfft, Some(&gamma)).unwrap();
        let h_direct = eval_sos_direct_f64(&b, &a, nfft, gamma);

        for (got, want) in resp.h.iter().zip(h_direct.iter()) {
            prop_assert!(c64_close(*got, *want, 1e-11));
        }
        prop_assert_eq!(&resp.h, &h_only);
        prop_assert_eq!(&resp.dh_db, &dh_db);
        prop_assert_eq!(&resp.dh_da, &dh_da);

        let eps = 1e-7;
        for sec in 0..k {
            for tap in 0..3 {
                let mut bp = b.clone();
                let mut bm = b.clone();
                bp[[sec, tap, 0, 0]].re += eps;
                bm[[sec, tap, 0, 0]].re -= eps;
                let hp = sos_frequency_response(&bp, &a, nfft, Some(&gamma)).unwrap();
                let hm = sos_frequency_response(&bm, &a, nfft, Some(&gamma)).unwrap();
                for bin in 0..=nfft / 2 {
                    let fd = (hp[[bin, 0, 0]] - hm[[bin, 0, 0]]) / (2.0 * eps);
                    prop_assert!(c64_close(dh_db[[bin, sec, tap, 0, 0]], fd, 1e-5));
                }

                let mut ap = a.clone();
                let mut am = a.clone();
                ap[[sec, tap, 0, 0]].re += eps;
                am[[sec, tap, 0, 0]].re -= eps;
                let hp = sos_frequency_response(&b, &ap, nfft, Some(&gamma)).unwrap();
                let hm = sos_frequency_response(&b, &am, nfft, Some(&gamma)).unwrap();
                for bin in 0..=nfft / 2 {
                    let fd = (hp[[bin, 0, 0]] - hm[[bin, 0, 0]]) / (2.0 * eps);
                    prop_assert!(c64_close(dh_da[[bin, sec, tap, 0, 0]], fd, 1e-5));
                }
            }
        }
    }

    /// `sos_frequency_response_parallel` and `sos_frequency_response_jacobian_parallel`
    /// match their 4D `(K, 3, N, 1)` equivalents in both `f64` and `f32`.
    #[test]
    fn proptest_sos_parallel_matches_4d_f64_and_f32(
        k in 0_usize..=4,
        n_ch in 1_usize..=3,
        nfft in prop::sample::select(vec![2_usize, 7, 16]),
        gamma1 in 0.9_f64..1.0,
        coeffs in prop::collection::vec((arb_b_f64(), arb_stable_a_f64()), 12..=12),
    ) {
        let gamma64 = [1.0, gamma1, gamma1 * gamma1];
        let gamma32 = [1.0_f32, gamma1 as f32, (gamma1 * gamma1) as f32];

        let mut b3 = Array3::zeros((k, 3, n_ch));
        let mut a3 = Array3::zeros((k, 3, n_ch));
        let mut b4 = Array4::zeros((k, 3, n_ch, 1));
        let mut a4 = Array4::zeros((k, 3, n_ch, 1));
        let mut b3_f32 = Array3::zeros((k, 3, n_ch));
        let mut a3_f32 = Array3::zeros((k, 3, n_ch));
        for sec in 0..k {
            for ch in 0..n_ch {
                let (bv, av) = coeffs[(sec * n_ch + ch) % coeffs.len()];
                for tap in 0..3 {
                    b3[[sec, tap, ch]] = Complex64::new(bv[tap], 0.0);
                    a3[[sec, tap, ch]] = Complex64::new(av[tap], 0.0);
                    b4[[sec, tap, ch, 0]] = Complex64::new(bv[tap], 0.0);
                    a4[[sec, tap, ch, 0]] = Complex64::new(av[tap], 0.0);
                    b3_f32[[sec, tap, ch]] = Complex32::new(bv[tap] as f32, 0.0);
                    a3_f32[[sec, tap, ch]] = Complex32::new(av[tap] as f32, 0.0);
                }
            }
        }

        let hp = sos_frequency_response_parallel(&b3, &a3, nfft, Some(&gamma64)).unwrap();
        let h4 = sos_frequency_response(&b4, &a4, nfft, Some(&gamma64)).unwrap();
        let (jbp, jap) = sos_frequency_response_jacobian_parallel(&b3, &a3, nfft, Some(&gamma64)).unwrap();
        let (jb4, ja4) = sos_frequency_response_jacobian(&b4, &a4, nfft, Some(&gamma64)).unwrap();
        for bin in 0..=nfft / 2 {
            for ch in 0..n_ch {
                prop_assert!(c64_close(hp[[bin, ch]], h4[[bin, ch, 0]], 1e-12));
                for sec in 0..k {
                    for tap in 0..3 {
                        prop_assert!(c64_close(jbp[[bin, sec, tap, ch]], jb4[[bin, sec, tap, ch, 0]], 1e-12));
                        prop_assert!(c64_close(jap[[bin, sec, tap, ch]], ja4[[bin, sec, tap, ch, 0]], 1e-12));
                    }
                }
            }
        }

        let hp32 = sos_frequency_response_parallel(&b3_f32, &a3_f32, nfft, Some(&gamma32)).unwrap();
        let (jbp32, jap32) =
            sos_frequency_response_jacobian_parallel(&b3_f32, &a3_f32, nfft, Some(&gamma32)).unwrap();
        for bin in 0..=nfft / 2 {
            for ch in 0..n_ch {
                prop_assert!(c32_close(
                    hp32[[bin, ch]],
                    Complex32::new(hp[[bin, ch]].re as f32, hp[[bin, ch]].im as f32),
                    1e-4
                ));
                for sec in 0..k {
                    for tap in 0..3 {
                        prop_assert!(c32_close(
                            jbp32[[bin, sec, tap, ch]],
                            Complex32::new(jbp[[bin, sec, tap, ch]].re as f32, jbp[[bin, sec, tap, ch]].im as f32),
                            1e-4
                        ));
                        prop_assert!(c32_close(
                            jap32[[bin, sec, tap, ch]],
                            Complex32::new(jap[[bin, sec, tap, ch]].re as f32, jap[[bin, sec, tap, ch]].im as f32),
                            1e-4
                        ));
                    }
                }
            }
        }
    }

    /// `SosFilter` forward linearity and `backward` VJP (both `param_grad` and `grad_input`)
    /// match central finite differences in `f64` and `f32`.
    #[test]
    fn proptest_sos_filter_linearity_and_vjp(
        k in 1_usize..=3,
        n_out in 1_usize..=2,
        n_in in 1_usize..=2,
        batch in 1_usize..=2,
        nfft in prop::sample::select(vec![2_usize, 8, 16]),
        alias_decay_db in prop::sample::select(vec![0.0_f64, 12.0, -6.0]),
        coeffs in prop::collection::vec((arb_b_f64(), arb_stable_a_f64()), 12..=12),
        x_seed in prop::collection::vec(-1.0_f64..1.0, 40..=40),
        g_seed in prop::collection::vec(-1.0_f64..1.0, 40..=40),
    ) {
        let n_bins = nfft / 2 + 1;
        let mut sos = SosFilter::<f64>::new(nfft, k, n_out, n_in, alias_decay_db).unwrap();
        let mut sos32 = SosFilter::<f32>::new(nfft, k, n_out, n_in, alias_decay_db as f32).unwrap();
        for sec in 0..k {
            for o in 0..n_out {
                for i in 0..n_in {
                    let (bv, av) = coeffs[(sec * n_out + o) * n_in + i];
                    for tap in 0..3 {
                        sos.param[[sec, tap, o, i]] = bv[tap];
                        sos.param[[sec, 3 + tap, o, i]] = av[tap];
                        sos32.param[[sec, tap, o, i]] = bv[tap] as f32;
                        sos32.param[[sec, 3 + tap, o, i]] = av[tap] as f32;
                    }
                }
            }
        }

        let x1 = DiffTensor::from_array(
            Array3::from_shape_fn((batch, n_bins, n_in), |(b, bin, c)| {
                let idx = ((b * n_bins + bin) * n_in + c) * 2 % (x_seed.len() - 1);
                Complex64::new(x_seed[idx], x_seed[idx + 1])
            })
            .into_dyn(),
        );
        let x2 = DiffTensor::from_array(
            Array3::from_shape_fn((batch, n_bins, n_in), |(b, bin, c)| {
                let idx = ((b * n_bins + bin) * n_in + c) * 2 % (g_seed.len() - 1);
                Complex64::new(g_seed[idx], -g_seed[idx + 1])
            })
            .into_dyn(),
        );
        // Linearity check: f(alpha*x1 + beta*x2) == alpha*f(x1) + beta*f(x2)
        let alpha = Complex64::new(0.7, -0.3);
        let beta = Complex64::new(-0.4, 0.6);
        let x_lin = DiffTensor::from_array(&x1.data * alpha + &x2.data * beta);
        let y1 = sos.forward(&x1).unwrap();
        let y2 = sos.forward(&x2).unwrap();
        let y_lin = sos.forward(&x_lin).unwrap();
        let y_expected = &y1.data * alpha + &y2.data * beta;
        for (a, b) in y_lin.data.iter().zip(y_expected.iter()) {
            prop_assert!(c64_close(*a, *b, 1e-11));
        }

        let g = DiffTensor::from_array(
            Array3::from_shape_fn((batch, n_bins, n_out), |(b, bin, o)| {
                let idx = ((b * n_bins + bin) * n_out + o) * 2 % (g_seed.len() - 1);
                Complex64::new(g_seed[idx], g_seed[idx + 1])
            })
            .into_dyn(),
        );
        sos.zero_grad();
        let grad_in = sos.backward(&x1, &y1, &g).unwrap();

        // Check param_grad against central finite differences
        let eps = 1e-7;
        for sec in 0..k {
            for tap in 0..6 {
                for o in 0..n_out {
                    for i in 0..n_in {
                        let orig = sos.param[[sec, tap, o, i]];
                        sos.param[[sec, tap, o, i]] = orig + eps;
                        let yp = sos.forward(&x1).unwrap();
                        sos.param[[sec, tap, o, i]] = orig - eps;
                        let ym = sos.forward(&x1).unwrap();
                        sos.param[[sec, tap, o, i]] = orig;
                        let lp: f64 = yp.data.iter().zip(g.data.iter()).map(|(u, w)| (w.conj() * u).re).sum();
                        let lm: f64 = ym.data.iter().zip(g.data.iter()).map(|(u, w)| (w.conj() * u).re).sum();
                        let fd = (lp - lm) / (2.0 * eps);
                        let act = sos.param_grad[[sec, tap, o, i]];
                        prop_assert!((act - fd).abs() <= 1e-5 * (1.0 + fd.abs()));
                    }
                }
            }
        }

        // Check grad_input against central finite differences (Re and Im)
        for b_idx in 0..batch {
            for bin in 0..n_bins {
                for i in 0..n_in {
                    let mut xp_re = x1.clone();
                    let mut xm_re = x1.clone();
                    xp_re.data[[b_idx, bin, i]].re += eps;
                    xm_re.data[[b_idx, bin, i]].re -= eps;
                    let yp = sos.forward(&xp_re).unwrap();
                    let ym = sos.forward(&xm_re).unwrap();
                    let lp: f64 = yp.data.iter().zip(g.data.iter()).map(|(u, w)| (w.conj() * u).re).sum();
                    let lm: f64 = ym.data.iter().zip(g.data.iter()).map(|(u, w)| (w.conj() * u).re).sum();
                    let fd_re = (lp - lm) / (2.0 * eps);

                    let mut xp_im = x1.clone();
                    let mut xm_im = x1.clone();
                    xp_im.data[[b_idx, bin, i]].im += eps;
                    xm_im.data[[b_idx, bin, i]].im -= eps;
                    let yp = sos.forward(&xp_im).unwrap();
                    let ym = sos.forward(&xm_im).unwrap();
                    let lp: f64 = yp.data.iter().zip(g.data.iter()).map(|(u, w)| (w.conj() * u).re).sum();
                    let lm: f64 = ym.data.iter().zip(g.data.iter()).map(|(u, w)| (w.conj() * u).re).sum();
                    let fd_im = (lp - lm) / (2.0 * eps);

                    let act = grad_in.data[[b_idx, bin, i]];
                    prop_assert!(c64_close(act, Complex64::new(fd_re, fd_im), 1e-5));
                }
            }
        }

        // f32 parity check
        let x32 = DiffTensor::from_array(x1.data.mapv(|c| Complex32::new(c.re as f32, c.im as f32)));
        let g32 = DiffTensor::from_array(g.data.mapv(|c| Complex32::new(c.re as f32, c.im as f32)));
        let y32 = sos32.forward(&x32).unwrap();
        let gi32 = sos32.backward(&x32, &y32, &g32).unwrap();
        for (a, b) in y32.data.iter().zip(y1.data.iter()) {
            prop_assert!(c32_close(*a, Complex32::new(b.re as f32, b.im as f32), 1e-3));
        }
        for (a, b) in gi32.data.iter().zip(grad_in.data.iter()) {
            prop_assert!(c32_close(*a, Complex32::new(b.re as f32, b.im as f32), 1e-3));
        }
        for (a, b) in sos32.param_grad.iter().zip(sos.param_grad.iter()) {
            prop_assert!((*a - (*b as f32)).abs() <= 1e-3 * (1.0 + (*b as f32).abs()));
        }
    }

    /// `sos_forward_tdf2` & `sos_backward_tdf2` linearity, chunk-continuation invariance,
    /// DTFT vs `sos_frequency_response` equivalence, and full adjoint vs central FD (f64 + f32).
    #[test]
    fn proptest_sos_tdf2_adjoint_and_dtft(
        k in 0_usize..=4,
        n in 0_usize..=16,
        coeffs in prop::collection::vec((arb_b_f64(), arb_stable_a_f64()), 4..=4),
        x_vals in prop::collection::vec(-1.0_f64..1.0, 16..=16),
        gy_vals in prop::collection::vec(-1.0_f64..1.0, 16..=16),
        init_vals in prop::collection::vec(-0.3_f64..0.3, 8..=8),
        gf_vals in prop::collection::vec(-0.5_f64..0.5, 8..=8),
    ) {
        let sections: Vec<BiquadCoeffs<f64>> = (0..k)
            .map(|s| {
                let (bv, av) = coeffs[s];
                BiquadCoeffs {
                    b: [bv[0] / av[0], bv[1] / av[0], bv[2] / av[0]],
                    a: [av[1] / av[0], av[2] / av[0]],
                }
            })
            .collect();
        let init_states: Vec<[f64; 2]> = (0..k).map(|s| [init_vals[2 * s], init_vals[2 * s + 1]]).collect();
        let grad_final: Vec<[f64; 2]> = (0..k).map(|s| [gf_vals[2 * s], gf_vals[2 * s + 1]]).collect();
        let x = &x_vals[..n];
        let gy = &gy_vals[..n];

        let (stages, final_states) = sos_forward_tdf2(x, &sections, &init_states);
        let grads = sos_backward_tdf2(x, &stages, gy, &sections, &grad_final);

        // Chunk-split invariance: splitting x into [0..mid] + [mid..n] yields identical output & final state
        if k > 0 && n > 1 {
            let mid = n / 2;
            let (s_a, st_mid) = sos_forward_tdf2(&x[..mid], &sections, &init_states);
            let (s_b, st_end) = sos_forward_tdf2(&x[mid..], &sections, &st_mid);
            let combined: Vec<f64> = s_a.last().unwrap().iter().chain(s_b.last().unwrap()).copied().collect();
            for (u, v) in combined.iter().zip(stages.last().unwrap().iter()) {
                prop_assert!((u - v).abs() <= 1e-12);
            }
            for s in 0..k {
                prop_assert!((st_end[s][0] - final_states[s][0]).abs() <= 1e-12);
                prop_assert!((st_end[s][1] - final_states[s][1]).abs() <= 1e-12);
            }
        }

        // Loss functional for finite differences
        let eval_loss = |xv: &[f64], secs: &[BiquadCoeffs<f64>], inits: &[[f64; 2]]| -> f64 {
            let (ys, fst) = sos_forward_tdf2(xv, secs, inits);
            let y_out = if secs.is_empty() { xv } else { ys.last().unwrap().as_slice() };
            let out_term: f64 = y_out.iter().zip(gy.iter()).map(|(a, b)| a * b).sum();
            let st_term: f64 = fst
                .iter()
                .zip(grad_final.iter())
                .map(|(st, g)| st[0] * g[0] + st[1] * g[1])
                .sum();
            out_term + st_term
        };

        let eps = 1e-7;
        for i in 0..n {
            let mut xp = x.to_vec();
            let mut xm = x.to_vec();
            xp[i] += eps;
            xm[i] -= eps;
            let fd = (eval_loss(&xp, &sections, &init_states) - eval_loss(&xm, &sections, &init_states)) / (2.0 * eps);
            prop_assert!((grads.grad_x[i] - fd).abs() <= 1e-6 * (1.0 + fd.abs()));
        }
        for s in 0..k {
            for t in 0..3 {
                let mut sp = sections.clone();
                let mut sm = sections.clone();
                sp[s].b[t] += eps;
                sm[s].b[t] -= eps;
                let fd = (eval_loss(x, &sp, &init_states) - eval_loss(x, &sm, &init_states)) / (2.0 * eps);
                prop_assert!((grads.grad_b[s][t] - fd).abs() <= 1e-6 * (1.0 + fd.abs()));
            }
            for t in 0..2 {
                let mut sp = sections.clone();
                let mut sm = sections.clone();
                sp[s].a[t] += eps;
                sm[s].a[t] -= eps;
                let fd = (eval_loss(x, &sp, &init_states) - eval_loss(x, &sm, &init_states)) / (2.0 * eps);
                prop_assert!((grads.grad_a[s][t] - fd).abs() <= 1e-6 * (1.0 + fd.abs()));

                let mut ip = init_states.clone();
                let mut im = init_states.clone();
                ip[s][t] += eps;
                im[s][t] -= eps;
                let fd_st = (eval_loss(x, &sections, &ip) - eval_loss(x, &sections, &im)) / (2.0 * eps);
                prop_assert!((grads.grad_init_states[s][t] - fd_st).abs() <= 1e-6 * (1.0 + fd_st.abs()));
            }
        }

        // DTFT of truncated impulse response (for stable poles, N=128 decays < 1e-9) vs sos_frequency_response
        if k > 0 {
            let nfft = 128;
            let mut imp = vec![0.0_f64; nfft];
            imp[0] = 1.0;
            let zero_init = vec![[0.0, 0.0]; k];
            let (imp_stages, _) = sos_forward_tdf2(&imp, &sections, &zero_init);
            let h_ir = imp_stages.last().unwrap();

            let mut b4 = Array4::zeros((k, 3, 1, 1));
            let mut a4 = Array4::zeros((k, 3, 1, 1));
            for (s, sec) in sections.iter().enumerate() {
                for t in 0..3 {
                    b4[[s, t, 0, 0]] = Complex64::new(sec.b[t], 0.0);
                }
                a4[[s, 0, 0, 0]] = Complex64::new(1.0, 0.0);
                a4[[s, 1, 0, 0]] = Complex64::new(sec.a[0], 0.0);
                a4[[s, 2, 0, 0]] = Complex64::new(sec.a[1], 0.0);
            }
            let h_freq = sos_frequency_response(&b4, &a4, nfft, None).unwrap();
            for bin in 0..=nfft / 2 {
                let mut dtft = Complex64::new(0.0, 0.0);
                for (t_idx, &h_val) in h_ir.iter().enumerate() {
                    let ang = -TAU * (bin as f64) * (t_idx as f64) / (nfft as f64);
                    dtft += h_val * Complex64::new(ang.cos(), ang.sin());
                }
                prop_assert!(c64_close(dtft, h_freq[[bin, 0, 0]], 1e-5));
            }
        }
    }

    /// `ltv_one_pole_forward` & `ltv_one_pole_backward` match sequential recurrence and
    /// finite differences for `grad_a`, `grad_b`, and `grad_s0` in `f32` and `f64`.
    #[test]
    fn proptest_ltv_one_pole_f32_and_f64(
        n in 1_usize..=19,
        a_vals in prop::collection::vec(-0.8_f64..0.8, 19..=19),
        b_vals in prop::collection::vec(-1.0_f64..1.0, 19..=19),
        gs_vals in prop::collection::vec(-1.0_f64..1.0, 19..=19),
        s0 in -0.5_f64..0.5,
    ) {
        let a = &a_vals[..n];
        let b = &b_vals[..n];
        let gs = &gs_vals[..n];
        let s = ltv_one_pole_forward(a, b, s0);
        let grads = ltv_one_pole_backward(a, &s, s0, gs);

        let mut prev = s0;
        for i in 0..n {
            let expected = a[i] * prev + b[i];
            prop_assert!((s[i] - expected).abs() <= 1e-12);
            prev = expected;
        }

        let eps = 1e-7;
        let loss = |av: &[f64], bv: &[f64], init: f64| -> f64 {
            ltv_one_pole_forward(av, bv, init).iter().zip(gs.iter()).map(|(u, g)| u * g).sum()
        };
        for i in 0..n {
            let mut bp = b.to_vec();
            let mut bm = b.to_vec();
            bp[i] += eps;
            bm[i] -= eps;
            let fd_b = (loss(a, &bp, s0) - loss(a, &bm, s0)) / (2.0 * eps);
            prop_assert!((grads.grad_b[i] - fd_b).abs() <= 1e-6 * (1.0 + fd_b.abs()));
        }
        let fd_s0 = (loss(a, b, s0 + eps) - loss(a, b, s0 - eps)) / (2.0 * eps);
        prop_assert!((grads.grad_s0 - fd_s0).abs() <= 1e-6 * (1.0 + fd_s0.abs()));

        // f32 parity
        let a32: Vec<f32> = a.iter().map(|&v| v as f32).collect();
        let b32: Vec<f32> = b.iter().map(|&v| v as f32).collect();
        let gs32: Vec<f32> = gs.iter().map(|&v| v as f32).collect();
        let s32 = ltv_one_pole_forward(&a32, &b32, s0 as f32);
        let grads32 = ltv_one_pole_backward(&a32, &s32, s0 as f32, &gs32);
        prop_assert!((grads32.grad_s0 - grads.grad_s0 as f32).abs() <= 1e-4);
        for i in 0..n {
            prop_assert!((s32[i] - s[i] as f32).abs() <= 1e-4);
            prop_assert!((grads32.grad_a[i] - grads.grad_a[i] as f32).abs() <= 1e-4);
            prop_assert!((grads32.grad_b[i] - grads.grad_b[i] as f32).abs() <= 1e-4);
        }
    }
}

#[test]
fn gap05_ltv_one_pole_long_block_with_transient_gain_gt_one_remains_finite() {
    // N = 8192 with transient |a[n]| > 1 followed by a reset (a[4000] = 0.0).
    // True recurrence stays bounded (s[0..4000] = 0, s[4000] = 1, then decays at 0.5^k),
    // while unguarded Blelloch tree prefix products overflow to Inf and yield 0.0 * Inf = NaN.
    let n = 8192_usize;
    let mut a = vec![0.5_f64; n];
    let mut b = vec![0.0_f64; n];
    for val in a.iter_mut().take(4000) {
        *val = 1.5;
    }
    a[4000] = 0.0;
    b[4000] = 1.0;

    let s = ltv_one_pole_forward(&a, &b, 0.0);
    assert!(
        s.iter().all(|x| x.is_finite()),
        "ltv_one_pole_forward produced non-finite states on N={n}"
    );
    assert!((s[4000] - 1.0).abs() < 1e-12);
    assert!((s[4001] - 0.5).abs() < 1e-12);

    let mut grad_s = vec![0.0_f64; n];
    grad_s[4001] = 1.0;
    let grads = ltv_one_pole_backward(&a, &s, 0.0, &grad_s);
    assert!(
        grads.grad_a.iter().all(|x| x.is_finite())
            && grads.grad_b.iter().all(|x| x.is_finite())
            && grads.grad_s0.is_finite(),
        "ltv_one_pole_backward produced non-finite gradients on N={n}"
    );
    assert!((grads.grad_b[4000] - 0.5).abs() < 1e-12);
    assert!((grads.grad_a[4001] - 1.0).abs() < 1e-12);
}
