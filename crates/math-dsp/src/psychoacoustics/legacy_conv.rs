//! FFT-based time-domain linear convolution helpers for psychoacoustic probes and HRTF pairs.

#![forbid(unsafe_code)]

use num_complex::Complex64;
use rustfft::FftPlanner;
use std::cell::RefCell;

thread_local! {
    static FFT_PLANNER: RefCell<FftPlanner<f64>> = RefCell::new(FftPlanner::new());
}

/// Time-domain linear convolution via a single padded FFT.
///
/// Output length is `signal.len() + impulse.len() - 1`, matching the naive
/// direct-sum definition to within floating-point tolerance.
pub fn convolve_time_domain(signal: &[f64], impulse: &[f64]) -> Vec<f64> {
    if signal.is_empty() || impulse.is_empty() {
        return Vec::new();
    }
    let out_len = signal.len() + impulse.len() - 1;
    let fft_size = out_len.next_power_of_two();
    let (forward, inverse) = FFT_PLANNER.with(|planner| {
        let mut planner = planner.borrow_mut();
        (
            planner.plan_fft_forward(fft_size),
            planner.plan_fft_inverse(fft_size),
        )
    });
    let mut spectrum_signal = vec![Complex64::new(0.0, 0.0); fft_size];
    let mut spectrum_impulse = vec![Complex64::new(0.0, 0.0); fft_size];
    for (slot, &x) in spectrum_signal.iter_mut().zip(signal.iter()) {
        *slot = Complex64::new(x, 0.0);
    }
    for (slot, &h) in spectrum_impulse.iter_mut().zip(impulse.iter()) {
        *slot = Complex64::new(h, 0.0);
    }
    forward.process(&mut spectrum_signal);
    forward.process(&mut spectrum_impulse);
    for (x, &h) in spectrum_signal.iter_mut().zip(spectrum_impulse.iter()) {
        *x *= h;
    }
    inverse.process(&mut spectrum_signal);
    spectrum_signal.truncate(out_len);
    spectrum_signal
        .into_iter()
        .map(|value| value.re / fft_size as f64)
        .collect()
}

/// Convolve stereo input through a 2x2 HRTF/CTC matrix.
///
/// Returns `(left_ear, right_ear)` where:
/// `left_ear = left * h_ll + right * h_rl` and
/// `right_ear = left * h_lr + right * h_rr`.
pub fn convolve_stereo_hrtf(
    left: &[f64],
    right: &[f64],
    h_ll: &[f64],
    h_lr: &[f64],
    h_rl: &[f64],
    h_rr: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let ll = convolve_time_domain(left, h_ll);
    let rl = convolve_time_domain(right, h_rl);
    let lr = convolve_time_domain(left, h_lr);
    let rr = convolve_time_domain(right, h_rr);
    (sum_aligned(&ll, &rl), sum_aligned(&lr, &rr))
}

fn sum_aligned(a: &[f64], b: &[f64]) -> Vec<f64> {
    let n = a.len().max(b.len());
    let mut out = vec![0.0; n];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = a.get(i).copied().unwrap_or(0.0) + b.get(i).copied().unwrap_or(0.0);
    }
    out
}
