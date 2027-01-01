//! ECMA-418-2 53 half-Bark (`0.5..=26.5` Bark) 4th-order complex gammatone filterbank.

#![forbid(unsafe_code)]

use super::outer_middle_ear::ECMA_SAMPLE_RATE_HZ;
use num_complex::Complex64;
use rustfft::{Fft, FftPlanner};
use std::f64::consts::PI;
use std::sync::Arc;

/// Number of half-Bark bands in ECMA-418-2 (`z = 0.5, 1.0, ..., 26.5` Bark).
pub const ECMA_BAND_COUNT: usize = 53;

/// ECMA-418-2 Bark-to-Hz base frequency step `Delta f_0` (Hz).
pub const ECMA_DELTA_F0_HZ: f64 = 81.9289;

/// ECMA-418-2 Bark-to-Hz scaling constant `alpha`.
pub const ECMA_ALPHA: f64 = 0.1618;

/// Convert ECMA-418-2 Bark scale `z` to frequency in Hz:
/// `f_c(z) = (Delta f_0 / alpha) * sinh(alpha * z)`.
#[inline]
pub fn ecma_bark_to_hz(z: f64) -> f64 {
    if !z.is_finite() || z <= 0.0 {
        return 0.0;
    }
    (ECMA_DELTA_F0_HZ / ECMA_ALPHA) * (ECMA_ALPHA * z).sinh()
}

/// Convert frequency in Hz to ECMA-418-2 Bark scale `z`:
/// `z(f) = (1 / alpha) * asinh(alpha * f / Delta f_0)`.
#[inline]
pub fn ecma_hz_to_bark(freq_hz: f64) -> f64 {
    if !freq_hz.is_finite() || freq_hz <= 0.0 {
        return 0.0;
    }
    (1.0 / ECMA_ALPHA) * (ECMA_ALPHA * freq_hz / ECMA_DELTA_F0_HZ).asinh()
}

/// ECMA-418-2 critical bandwidth `Delta f(z) = Delta f_0 * cosh(alpha * z)` (Hz).
#[inline]
pub fn ecma_critical_bandwidth_hz(z: f64) -> f64 {
    if !z.is_finite() || z <= 0.0 {
        return ECMA_DELTA_F0_HZ;
    }
    ECMA_DELTA_F0_HZ * (ECMA_ALPHA * z.min(100.0)).cosh()
}

/// Return all 53 half-Bark center frequencies (`0.5..=26.5` Bark) in Hz.
pub fn ecma_band_center_freqs_hz() -> [f64; ECMA_BAND_COUNT] {
    std::array::from_fn(|k| ecma_bark_to_hz(0.5 * (k + 1) as f64))
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct GammatoneBandParams {
    pub fc_hz: f64,
    pub bw_hz: f64,
    pub one_minus_d: f64,
    pub pole: Complex64,
}

impl GammatoneBandParams {
    fn from_band_index(k: usize) -> Self {
        let bark_z = 0.5 * (k + 1) as f64;
        let fc_hz = ecma_bark_to_hz(bark_z);
        let bw_hz = ecma_critical_bandwidth_hz(bark_z);
        // 4th-order complex gammatone: ERB_4 = (5*pi/16) * b -> b = (16/(5*pi)) * bw_hz.
        let b_hz = (16.0 / (5.0 * PI)) * bw_hz;
        let d = (-2.0 * PI * b_hz / ECMA_SAMPLE_RATE_HZ).exp();
        let omega = 2.0 * PI * fc_hz / ECMA_SAMPLE_RATE_HZ;
        let pole = Complex64::new(d * omega.cos(), d * omega.sin());
        Self {
            fc_hz,
            bw_hz,
            one_minus_d: 1.0 - d,
            pole,
        }
    }
}

/// Minimum power-of-two FFT exponent (`2^12 = 4096`) for `(n + 2048).next_power_of_two()`.
const MIN_ANALYTIC_FFT_LOG2: usize = 12;
/// Maximum cached power-of-two slots (covers FFT sizes up to `2^31`).
const MAX_ANALYTIC_FFT_SLOTS: usize = 32;

type AnalyticFftPair = (Arc<dyn Fft<f64>>, Arc<dyn Fft<f64>>);

/// Pre-allocated 53-band 4th-order complex gammatone filterbank and FFT Hilbert workspace.
#[derive(Clone)]
pub struct GammatoneBankState {
    pub(crate) params: [GammatoneBandParams; ECMA_BAND_COUNT],
    stages: [[Complex64; 4]; ECMA_BAND_COUNT],
    analytic_fft_buf: Vec<Complex64>,
    fft_scratch: Vec<Complex64>,
    cached_fft_size: usize,
    /// Power-of-two forward/inverse FFT plan cache indexed by `fft_size.trailing_zeros()`.
    fft_plans: [Option<AnalyticFftPair>; MAX_ANALYTIC_FFT_SLOTS],
}

impl std::fmt::Debug for GammatoneBankState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GammatoneBankState")
            .field("bands", &ECMA_BAND_COUNT)
            .field("cached_fft_size", &self.cached_fft_size)
            .finish()
    }
}

impl Default for GammatoneBankState {
    fn default() -> Self {
        Self::new()
    }
}

impl GammatoneBankState {
    /// Construct a new 53-band gammatone filterbank at 48 kHz.
    pub fn new() -> Self {
        let params = std::array::from_fn(GammatoneBandParams::from_band_index);
        Self {
            params,
            stages: [[Complex64::new(0.0, 0.0); 4]; ECMA_BAND_COUNT],
            analytic_fft_buf: Vec::new(),
            fft_scratch: Vec::new(),
            cached_fft_size: 0,
            fft_plans: std::array::from_fn(|_| None),
        }
    }

    /// Pre-allocate FFT Hilbert workspace and power-of-two FFT plans for signals
    /// up to `max_samples_48k`.
    pub fn prepare(&mut self, max_samples_48k: usize) {
        if max_samples_48k == 0 {
            return;
        }
        let max_fft = (max_samples_48k + 2048).next_power_of_two();
        let max_log2 = (max_fft.trailing_zeros() as usize).min(MAX_ANALYTIC_FFT_SLOTS - 1);
        let min_log2 = MIN_ANALYTIC_FFT_LOG2.min(max_log2);

        let mut planner = FftPlanner::<f64>::new();
        let mut required_scratch = self.fft_scratch.len();
        for (log2, slot) in self
            .fft_plans
            .iter_mut()
            .enumerate()
            .take(max_log2 + 1)
            .skip(min_log2)
        {
            if slot.is_none() {
                let sz = 1usize << log2;
                let fwd = planner.plan_fft_forward(sz);
                let inv = planner.plan_fft_inverse(sz);
                required_scratch = required_scratch
                    .max(fwd.get_inplace_scratch_len())
                    .max(inv.get_inplace_scratch_len());
                *slot = Some((fwd, inv));
            }
        }
        if max_fft > self.analytic_fft_buf.len() {
            self.analytic_fft_buf
                .resize(max_fft, Complex64::new(0.0, 0.0));
        }
        if self.fft_scratch.len() < required_scratch {
            self.fft_scratch
                .resize(required_scratch, Complex64::new(0.0, 0.0));
        }
        self.cached_fft_size = self.cached_fft_size.max(max_fft);
    }

    fn ensure_plan(&mut self, fft_size: usize) {
        let log2 = fft_size.trailing_zeros() as usize;
        if let Some(slot) = self.fft_plans.get_mut(log2)
            && slot.is_none()
        {
            let mut planner = FftPlanner::<f64>::new();
            let fwd = planner.plan_fft_forward(fft_size);
            let inv = planner.plan_fft_inverse(fft_size);
            let scratch_len = fwd
                .get_inplace_scratch_len()
                .max(inv.get_inplace_scratch_len());
            if self.fft_scratch.len() < scratch_len {
                self.fft_scratch
                    .resize(scratch_len, Complex64::new(0.0, 0.0));
            }
            *slot = Some((fwd, inv));
        }
        if self.analytic_fft_buf.len() < fft_size {
            self.analytic_fft_buf
                .resize(fft_size, Complex64::new(0.0, 0.0));
        }
        self.cached_fft_size = self.cached_fft_size.max(fft_size);
    }

    /// Reset all 53x4 complex IIR filter states.
    pub fn reset(&mut self) {
        for band in &mut self.stages {
            for st in band.iter_mut() {
                *st = Complex64::new(0.0, 0.0);
            }
        }
    }

    /// Compute the analytic signal of `ear_pressure_48k` into internal scratch buffer.
    ///
    /// Selects a size-matched power-of-two FFT (`(n + 2048).next_power_of_two()`)
    /// while reusing pre-allocated workspace capacity, performing zero allocations
    /// once `prepare(max_n)` has been called with `max_n >= ear_pressure_48k.len()`.
    pub fn compute_analytic(&mut self, ear_pressure_48k: &[f64]) -> &[Complex64] {
        let n = ear_pressure_48k.len();
        if n == 0 {
            return &[];
        }
        let needed_fft = (n + 2048).next_power_of_two();
        let log2 = needed_fft.trailing_zeros() as usize;
        let has_plan = self.fft_plans.get(log2).is_some_and(Option::is_some);
        if !has_plan || self.analytic_fft_buf.len() < needed_fft {
            self.ensure_plan(needed_fft);
        }

        if let Some(buf) = self.analytic_fft_buf.get_mut(..needed_fft) {
            for (slot, &x) in buf.iter_mut().zip(ear_pressure_48k.iter()) {
                *slot = Complex64::new(x, 0.0);
            }
            if let Some(tail) = buf.get_mut(n..) {
                tail.fill(Complex64::new(0.0, 0.0));
            }

            if let Some((fwd, inv)) = self.fft_plans.get(log2).and_then(Option::as_ref) {
                let fwd_scratch = fwd.get_inplace_scratch_len();
                if let Some(scratch) = self.fft_scratch.get_mut(..fwd_scratch) {
                    fwd.process_with_scratch(buf, scratch);
                }
                let half = needed_fft / 2;
                if let Some(pos_bins) = buf.get_mut(1..half) {
                    for bin in pos_bins {
                        *bin *= 2.0;
                    }
                }
                if let Some(neg_bins) = buf.get_mut((half + 1)..) {
                    neg_bins.fill(Complex64::new(0.0, 0.0));
                }
                let inv_scratch = inv.get_inplace_scratch_len();
                if let Some(scratch) = self.fft_scratch.get_mut(..inv_scratch) {
                    inv.process_with_scratch(buf, scratch);
                }
                let inv_n = 1.0 / needed_fft as f64;
                for sample in buf.iter_mut().take(n) {
                    *sample *= inv_n;
                }
            }
        }
        self.analytic_fft_buf.get(..n).unwrap_or(&[])
    }

    /// Filter the precomputed analytic signal through band `band_idx` (`0..53`),
    /// writing real bandpass waveform to `out_re` and analytic envelope `|y|` to `out_env`.
    ///
    /// Performs zero allocations.
    pub fn process_band_from_analytic(
        &mut self,
        band_idx: usize,
        n_samples: usize,
        out_re: &mut [f64],
        out_env: &mut [f64],
    ) {
        debug_assert!(band_idx < ECMA_BAND_COUNT);
        debug_assert!(out_re.len() >= n_samples && out_env.len() >= n_samples);

        let p = self.params[band_idx];
        let stages = &mut self.stages[band_idx];
        for s in stages.iter_mut() {
            *s = Complex64::new(0.0, 0.0);
        }
        let g = p.one_minus_d;
        let pole = p.pole;
        let analytic = &self.analytic_fft_buf[..n_samples];

        for i in 0..n_samples {
            let mut x = analytic[i];
            for st in stages.iter_mut() {
                let y = x * g + *st * pole;
                *st = y;
                x = y;
            }
            out_re[i] = x.re;
            out_env[i] = (x.re * x.re + x.im * x.im).sqrt();
        }
    }
}
