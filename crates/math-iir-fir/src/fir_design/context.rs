//! Reusable workspace for FIR design operations.
//!
//! [`FirDesignContext`] owns an FFT planner and scratch buffers so that
//! repeated calls to [`generate_fir_from_response`] or
//! [`generate_kirkeby_correction`] avoid reallocating planners and large
//! complex buffers on every invocation.

use num_complex::Complex64;
use rustfft::FftPlanner;
use rustfft::num_traits::Zero;

use super::super::fir::generate_window_into;
use super::fir_design_config::FirDesignConfig;
use super::fir_phase::{FirPhase, finalize_impulse_response};
use super::misc::interpolate_log_space_into;
use super::pre_ringing_config::{PreRingingConfig, PreRingingMethod, suppress_pre_ringing};
use super::selective_allpass::{SelectiveAllpassWorkspace, apply_selective_allpass_to_spectrum};

pub(super) fn kirkeby_transition_width(
    sample_rate: f64,
    fft_len: usize,
    min_freq: f64,
    max_freq: f64,
) -> f64 {
    let bin_width = sample_rate / fft_len.max(1) as f64;
    let band_half_width = ((max_freq - min_freq).max(0.0) * 0.5).max(bin_width);
    let lower_edge_room = min_freq.max(bin_width);
    (8.0 * bin_width).min(band_half_width).min(lower_edge_room)
}

/// Reusable workspace for FIR design.
///
/// The context caches an [`FftPlanner`] and internal buffers.  It is safe to
/// reuse across calls with different `n_taps` because buffers are resized on
/// demand.
pub struct FirDesignContext {
    planner: FftPlanner<f64>,
    complex_buf: Vec<Complex64>,
    fft_scratch: Vec<Complex64>,
    real_buf: Vec<f64>,
    window_buf: Vec<f64>,
    mag_buf: Vec<f64>,
    freq_buf: Vec<f64>,
    interp_buf: Vec<f64>,
    interp_buf2: Vec<f64>,
    spectrum_buf: Vec<Complex64>,
    hilbert_buf: Vec<f64>,
    selective_allpass_ws: SelectiveAllpassWorkspace,
}

impl std::fmt::Debug for FirDesignContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FirDesignContext")
            .field("complex_buf_len", &self.complex_buf.len())
            .field("real_buf_len", &self.real_buf.len())
            .field("window_buf_len", &self.window_buf.len())
            .finish()
    }
}

impl Default for FirDesignContext {
    fn default() -> Self {
        Self::new()
    }
}

type MagnitudeProjection<'a, E> = dyn FnMut(&[f64], &mut [f64]) -> Result<(), E> + 'a;

impl FirDesignContext {
    /// Create a new, empty context.
    #[must_use]
    pub fn new() -> Self {
        Self {
            planner: FftPlanner::new(),
            complex_buf: Vec::new(),
            fft_scratch: Vec::new(),
            real_buf: Vec::new(),
            window_buf: Vec::new(),
            mag_buf: Vec::new(),
            freq_buf: Vec::new(),
            interp_buf: Vec::new(),
            interp_buf2: Vec::new(),
            spectrum_buf: Vec::new(),
            hilbert_buf: Vec::new(),
            selective_allpass_ws: SelectiveAllpassWorkspace::new(),
        }
    }

    fn run_fft_forward(&mut self, len: usize) {
        let fft = self.planner.plan_fft_forward(len);
        let scratch_len = fft.get_inplace_scratch_len();
        if self.fft_scratch.len() < scratch_len {
            self.fft_scratch.resize(scratch_len, Complex64::zero());
        }
        fft.process_with_scratch(
            &mut self.complex_buf[..len],
            &mut self.fft_scratch[..scratch_len],
        );
    }

    fn run_fft_inverse(&mut self, len: usize) {
        let ifft = self.planner.plan_fft_inverse(len);
        let scratch_len = ifft.get_inplace_scratch_len();
        if self.fft_scratch.len() < scratch_len {
            self.fft_scratch.resize(scratch_len, Complex64::zero());
        }
        ifft.process_with_scratch(
            &mut self.complex_buf[..len],
            &mut self.fft_scratch[..scratch_len],
        );
    }

    /// Ensure internal buffers can hold the requested sizes.
    pub fn ensure_capacity(&mut self, complex_len: usize, real_len: usize, window_len: usize) {
        if self.complex_buf.len() < complex_len {
            self.complex_buf.resize(complex_len, Complex64::zero());
        }
        if self.real_buf.len() < real_len {
            self.real_buf.resize(real_len, 0.0);
        }
        if self.window_buf.len() < window_len {
            self.window_buf.resize(window_len, 0.0);
        }
    }

    /// Generate an FIR filter to match a target frequency response.
    ///
    /// This is the reusable equivalent of [`super::generate::generate_fir_from_response`].
    /// `magnitude_db` is a magnitude contract: negative dB values represent
    /// cuts and deep notches, while phase is selected by [`FirDesignConfig::phase`].
    /// Use the Kirkeby API when measured excess phase must also be corrected.
    pub fn generate_fir_from_response(
        &mut self,
        freqs: &[f64],
        magnitude_db: &[f64],
        config: &FirDesignConfig,
    ) -> Vec<f64> {
        assert_eq!(
            freqs.len(),
            magnitude_db.len(),
            "freqs and magnitude_db must have same length"
        );
        assert!(
            !freqs.is_empty(),
            "freqs and magnitude_db must not be empty"
        );
        assert!(
            freqs.iter().all(|f| f.is_finite() && *f > 0.0),
            "freqs must contain finite positive values"
        );
        assert!(
            freqs.windows(2).all(|w| w[0] < w[1]),
            "freqs must be strictly increasing"
        );
        assert!(
            magnitude_db.iter().all(|db| db.is_finite()),
            "magnitude_db must contain finite values"
        );
        assert!(
            config.phase != FirPhase::Kirkeby,
            "Kirkeby correction requires measurement and target responses; use generate_kirkeby_correction"
        );

        let n_taps = config.n_taps;
        if n_taps == 0 {
            return Vec::new();
        }
        let sample_rate = if config.sample_rate.is_finite() && config.sample_rate > 0.0 {
            config.sample_rate
        } else {
            48_000.0
        };
        let fft_size = (n_taps * 8).next_power_of_two().max(4096);
        let n_bins = fft_size / 2 + 1;

        self.ensure_capacity(fft_size, fft_size.max(n_bins), (2 * n_taps).max(n_taps));

        let freq_step = sample_rate / fft_size as f64;
        if self.freq_buf.len() < n_bins {
            self.freq_buf.resize(n_bins, 0.0);
        }
        for (i, v) in self.freq_buf[..n_bins].iter_mut().enumerate() {
            *v = i as f64 * freq_step;
        }

        interpolate_log_space_into(
            freqs,
            magnitude_db,
            &self.freq_buf[..n_bins],
            &mut self.interp_buf,
        );

        if self.mag_buf.len() < n_bins {
            self.mag_buf.resize(n_bins, 0.0);
        }
        for (dst, &db) in self.mag_buf[..n_bins]
            .iter_mut()
            .zip(self.interp_buf[..n_bins].iter())
        {
            *dst = 10.0_f64.powf(db / 20.0);
        }

        if self.spectrum_buf.len() < n_bins {
            self.spectrum_buf.resize(n_bins, Complex64::zero());
        }
        match config.phase {
            FirPhase::Linear => {
                for (dst, &m) in self.spectrum_buf[..n_bins]
                    .iter_mut()
                    .zip(self.mag_buf[..n_bins].iter())
                {
                    *dst = Complex64::new(m, 0.0);
                }
            }
            FirPhase::Minimum => {
                self.fill_minimum_phase_spectrum(n_bins, fft_size);
            }
            FirPhase::Kirkeby => {
                unreachable!("Kirkeby correction must be generated with measurement data")
            }
        }

        if config.phase == FirPhase::Linear
            && let Some(PreRingingConfig {
                method:
                    PreRingingMethod::SelectiveAllpass {
                        max_poles,
                        max_group_delay_ms,
                    },
                ..
            }) = &config.pre_ringing
        {
            let min_f = config.min_freq.max(freq_step);
            let max_f = config.max_freq.min(sample_rate * 0.5).max(min_f * 1.1);
            apply_selective_allpass_to_spectrum(
                &self.freq_buf[..n_bins],
                &self.mag_buf[..n_bins],
                &mut self.spectrum_buf[..n_bins],
                min_f,
                max_f,
                *max_poles,
                max_group_delay_ms.as_deref(),
                &mut self.selective_allpass_ws,
            );
        }

        self.spectrum_buf_to_impulse_response(n_bins, fft_size);
        finalize_impulse_response(
            &self.real_buf[..fft_size],
            n_taps,
            config.phase,
            &config.window,
            config.pre_ringing.as_ref(),
            config.sample_rate,
            &mut self.window_buf,
        )
    }

    /// Generate Kirkeby regularized FIR correction filter.
    ///
    /// This is the reusable equivalent of
    /// [`super::generate::generate_kirkeby_correction`].
    pub fn generate_kirkeby_correction(
        &mut self,
        meas_freqs: &[f64],
        meas_magnitude_db: &[f64],
        meas_phase_deg: Option<&[f64]>,
        target_magnitude_db: &[f64],
        config: &FirDesignConfig,
    ) -> Vec<f64> {
        match self.generate_kirkeby_correction_projected::<std::convert::Infallible>(
            meas_freqs,
            meas_magnitude_db,
            meas_phase_deg,
            target_magnitude_db,
            config,
            None,
        ) {
            Ok(coefficients) => coefficients,
            Err(never) => match never {},
        }
    }

    /// Project regularized Kirkeby magnitudes before realizing the FIR.
    ///
    /// The callback receives linear FFT frequencies and correction magnitudes
    /// in dB after regularization and band transitions. Measured phase and its
    /// excess-phase calculation remain unchanged. Windowing and the configured
    /// pre-ringing policy run after projection. The callback owns numerical
    /// validation of its projected magnitudes.
    ///
    /// # Errors
    ///
    /// Returns the callback's error without realizing or returning coefficients.
    ///
    /// # Panics
    ///
    /// Panics if measurement/target arrays have different lengths, as does the
    /// unprojected entry point. Callers must validate configuration beforehand.
    pub fn generate_kirkeby_correction_with_magnitude_projection<E>(
        &mut self,
        meas_freqs: &[f64],
        meas_magnitude_db: &[f64],
        meas_phase_deg: Option<&[f64]>,
        target_magnitude_db: &[f64],
        config: &FirDesignConfig,
        mut projection: impl FnMut(&[f64], &mut [f64]) -> Result<(), E>,
    ) -> Result<Vec<f64>, E> {
        self.generate_kirkeby_correction_projected(
            meas_freqs,
            meas_magnitude_db,
            meas_phase_deg,
            target_magnitude_db,
            config,
            Some(&mut projection),
        )
    }

    fn generate_kirkeby_correction_projected<E>(
        &mut self,
        meas_freqs: &[f64],
        meas_magnitude_db: &[f64],
        meas_phase_deg: Option<&[f64]>,
        target_magnitude_db: &[f64],
        config: &FirDesignConfig,
        projection: Option<&mut MagnitudeProjection<'_, E>>,
    ) -> Result<Vec<f64>, E> {
        assert!(
            !meas_freqs.is_empty(),
            "meas_freqs and target_magnitude_db must not be empty"
        );
        assert_eq!(
            meas_freqs.len(),
            meas_magnitude_db.len(),
            "meas_freqs and meas_magnitude_db must have same length"
        );
        assert_eq!(
            meas_freqs.len(),
            target_magnitude_db.len(),
            "meas_freqs and target_magnitude_db must have same length"
        );
        if let Some(phase) = meas_phase_deg {
            assert_eq!(
                meas_freqs.len(),
                phase.len(),
                "meas_phase_deg must match measurement length"
            );
        }

        let n_taps = config.n_taps;
        if n_taps == 0 {
            return Ok(Vec::new());
        }
        let sample_rate = if config.sample_rate.is_finite() && config.sample_rate > 0.0 {
            config.sample_rate
        } else {
            48_000.0
        };
        let min_freq = if config.min_freq.is_finite() {
            config.min_freq
        } else {
            0.0
        };
        let max_freq = if config.max_freq.is_finite() {
            config.max_freq
        } else {
            sample_rate * 0.5
        };

        let fft_len = (n_taps * 4).max(65536).next_power_of_two();
        let num_bins = fft_len / 2 + 1;
        let freq_step = sample_rate / fft_len as f64;

        self.ensure_capacity(fft_len, fft_len.max(num_bins), n_taps);

        if self.freq_buf.len() < num_bins {
            self.freq_buf.resize(num_bins, 0.0);
        }
        for (i, v) in self.freq_buf[..num_bins].iter_mut().enumerate() {
            *v = i as f64 * freq_step;
        }

        interpolate_log_space_into(
            meas_freqs,
            meas_magnitude_db,
            &self.freq_buf[..num_bins],
            &mut self.interp_buf,
        );
        interpolate_log_space_into(
            meas_freqs,
            target_magnitude_db,
            &self.freq_buf[..num_bins],
            &mut self.interp_buf2,
        );

        let excess_phase_correction: Option<Vec<f64>> = if config.correct_excess_phase {
            meas_phase_deg.map(|phase_deg| {
                let meas_phase_rad: Vec<f64> = phase_deg.iter().map(|&d| d.to_radians()).collect();

                let smoothed = config.phase_smoothing_octaves > 0.0;
                let smoothed_phase_rad = if smoothed {
                    super::super::phase_smooth::smooth_phase_via_group_delay(
                        meas_freqs,
                        &meas_phase_rad,
                        config.phase_smoothing_octaves,
                    )
                } else {
                    meas_phase_rad
                };

                // Smoothed phase is unwrapped: interpolate it log-linearly
                // so winding survives sparse grids. Raw measured phase is
                // wrapped, where the complex chord method applies.
                let meas_phase_interp = if smoothed {
                    super::super::phase_smooth::interpolate_phase_unwrapped(
                        meas_freqs,
                        &smoothed_phase_rad,
                        &self.freq_buf[..num_bins],
                    )
                } else {
                    super::super::phase_smooth::interpolate_phase_complex(
                        meas_freqs,
                        &smoothed_phase_rad,
                        &self.freq_buf[..num_bins],
                    )
                };

                self.compute_minimum_phase_from_interp_buf(num_bins);

                meas_phase_interp
                    .iter()
                    .zip(self.hilbert_buf[..num_bins].iter())
                    .map(|(&measured_rad, &min_rad)| {
                        let excess_rad = measured_rad - min_rad;
                        -excess_rad
                    })
                    .collect()
            })
        } else {
            None
        };

        let max_boost_db = 15.0;
        let max_cut_db = 20.0;
        let max_boost_linear = 10.0_f64.powf(max_boost_db / 20.0);
        let max_cut_linear = 10.0_f64.powf(max_cut_db / 20.0);
        let beta = 1.0 / (2.0 * max_boost_linear);
        let width = kirkeby_transition_width(sample_rate, fft_len, min_freq, max_freq);

        for i in 0..num_bins {
            let f = self.freq_buf[i];
            let rel_mag = 10.0_f64.powf((self.interp_buf[i] - self.interp_buf2[i]) / 20.0);

            let transition = if width <= 0.0 || min_freq > max_freq {
                0.0
            } else if f < min_freq {
                ((f - (min_freq - width)) / width).clamp(0.0, 1.0)
            } else if f > max_freq {
                1.0 - ((f - max_freq) / width).clamp(0.0, 1.0)
            } else {
                1.0
            };

            let regularized_mag = if !rel_mag.is_finite() {
                0.0
            } else {
                let denom = rel_mag * rel_mag + beta * beta;
                if denom.is_finite() {
                    rel_mag / denom
                } else {
                    0.0
                }
            };
            let limited_mag = regularized_mag.clamp(1.0 / max_cut_linear, max_boost_linear);
            let c_mag = 1.0 + transition * (limited_mag - 1.0);
            let c_phase = excess_phase_correction
                .as_ref()
                .map(|epc| epc[i] * transition)
                .unwrap_or(0.0);

            self.complex_buf[i] = Complex64::from_polar(c_mag, c_phase);
        }

        if let Some(project) = projection {
            if self.mag_buf.len() < num_bins {
                self.mag_buf.resize(num_bins, 0.0);
            }
            if self.interp_buf.len() < num_bins {
                self.interp_buf.resize(num_bins, 0.0);
            }
            for i in 0..num_bins {
                let db = 20.0 * self.complex_buf[i].norm().log10();
                self.mag_buf[i] = db;
                self.interp_buf[i] = db;
            }
            project(&self.freq_buf[..num_bins], &mut self.interp_buf[..num_bins])?;
            for i in 0..num_bins {
                let before = self.mag_buf[i];
                let after = self.interp_buf[i];
                if before != after {
                    // Positive real scaling preserves the computed phase. A
                    // no-op projection leaves every spectrum bit untouched.
                    self.complex_buf[i] *= 10.0_f64.powf((after - before) / 20.0);
                }
            }
        }

        let mut selective_allpass_applied = false;
        if let Some(PreRingingConfig {
            method:
                PreRingingMethod::SelectiveAllpass {
                    max_poles,
                    max_group_delay_ms,
                },
            ..
        }) = &config.pre_ringing
        {
            if self.mag_buf.len() < num_bins {
                self.mag_buf.resize(num_bins, 0.0);
            }
            for i in 0..num_bins {
                self.mag_buf[i] = self.complex_buf[i].norm();
            }
            let plan = apply_selective_allpass_to_spectrum(
                &self.freq_buf[..num_bins],
                &self.mag_buf[..num_bins],
                &mut self.complex_buf[..num_bins],
                min_freq,
                max_freq,
                *max_poles,
                max_group_delay_ms.as_deref(),
                &mut self.selective_allpass_ws,
            );
            selective_allpass_applied = plan.reflected_order > 0;
        }

        self.complex_buf[num_bins..fft_len].fill(Complex64::zero());
        self.complex_buf[fft_len / 2] = self.complex_buf[num_bins - 1];
        for i in 1..fft_len / 2 {
            self.complex_buf[fft_len - i] = self.complex_buf[i].conj();
        }

        self.run_fft_inverse(fft_len);

        for i in 0..fft_len {
            self.real_buf[i] = self.complex_buf[i].re / fft_len as f64;
        }

        let shift = fft_len / 2;
        self.real_buf[..fft_len].rotate_right(shift);

        let start_idx = shift - n_taps / 2;
        if selective_allpass_applied && config.window != super::super::fir::WindowType::Rectangular
        {
            // Preserve the causal tail produced by selective all-pass pole reflection by
            // keeping the interior flat at 1.0 and applying the configured window only
            // on the outer 15% edges.
            let edge = (n_taps / 7).max(1);
            let taper_len = 2 * edge;
            if self.interp_buf.len() < taper_len {
                self.interp_buf.resize(taper_len, 0.0);
            }
            generate_window_into(taper_len, config.window, 5.0, &mut self.interp_buf);
            self.window_buf[..n_taps].fill(1.0);
            for i in 0..edge {
                self.window_buf[i] = self.interp_buf[i];
                self.window_buf[n_taps - 1 - i] = self.interp_buf[i];
            }
        } else {
            // Kaiser beta 5.0 matches fir_phase.rs; beta is ignored by
            // the other window types, and 0.0 would silently turn Kaiser
            // into a rectangular window.
            generate_window_into(n_taps, config.window, 5.0, &mut self.window_buf);
        }
        let mut coeffs = vec![0.0; n_taps];
        for (i, coeff) in coeffs.iter_mut().enumerate() {
            let src_idx = start_idx + i;
            if src_idx < fft_len {
                *coeff = self.real_buf[src_idx] * self.window_buf[i];
            }
        }

        if let Some(pr_config) = &config.pre_ringing
            && matches!(pr_config.method, PreRingingMethod::TimeEnvelopeClip)
        {
            suppress_pre_ringing(&mut coeffs, pr_config, sample_rate);
        }

        Ok(coeffs)
    }

    /// Convert `self.mag_buf[..n_bins]` into a minimum-phase complex spectrum in `self.spectrum_buf[..n_bins]`.
    fn fill_minimum_phase_spectrum(&mut self, n_bins: usize, fft_size: usize) {
        self.ensure_capacity(fft_size, 0, 0);
        self.complex_buf[..fft_size].fill(Complex64::zero());

        for i in 0..n_bins {
            self.complex_buf[i] = Complex64::new(self.mag_buf[i].max(1e-9).ln(), 0.0);
        }

        for i in 1..n_bins {
            self.complex_buf[fft_size - i] = self.complex_buf[i].conj();
        }
        if fft_size.is_multiple_of(2) {
            let nyquist = self.complex_buf[n_bins - 1];
            self.complex_buf[n_bins - 1] = Complex64::new(nyquist.re, 0.0);
        }

        self.run_fft_inverse(fft_size);
        for x in &mut self.complex_buf[..fft_size] {
            *x /= fft_size as f64;
        }

        // Keep DC, double positive frequencies, keep Nyquist.
        for v in self.complex_buf[1..fft_size / 2].iter_mut() {
            *v *= 2.0;
        }
        for v in self.complex_buf[fft_size / 2 + 1..fft_size].iter_mut() {
            *v = Complex64::zero();
        }

        self.run_fft_forward(fft_size);

        for (dst, &c) in self.spectrum_buf[..n_bins]
            .iter_mut()
            .zip(self.complex_buf[..n_bins].iter())
        {
            *dst = c.exp();
        }
    }

    /// Convert `self.spectrum_buf[..n_bins]` to a real impulse response in `self.real_buf[..fft_size]`.
    fn spectrum_buf_to_impulse_response(&mut self, n_bins: usize, fft_size: usize) {
        self.ensure_capacity(fft_size, fft_size, 0);
        self.complex_buf[..fft_size].fill(Complex64::zero());

        self.complex_buf[0] = self.spectrum_buf[0];
        for i in 1..n_bins {
            let s = self.spectrum_buf[i];
            self.complex_buf[i] = s;
            self.complex_buf[fft_size - i] = s.conj();
        }
        if fft_size.is_multiple_of(2) {
            self.complex_buf[n_bins - 1] =
                Complex64::new(self.spectrum_buf[n_bins - 1].norm(), 0.0);
        }

        self.run_fft_inverse(fft_size);

        for i in 0..fft_size {
            self.real_buf[i] = self.complex_buf[i].re / fft_size as f64;
        }
    }

    /// Compute minimum phase from `self.interp_buf[..n]` using Hilbert transform,
    /// storing the result in `self.hilbert_buf[..n]`.
    fn compute_minimum_phase_from_interp_buf(&mut self, n: usize) {
        if self.hilbert_buf.len() < n {
            self.hilbert_buf.resize(n, 0.0);
        }
        if n <= 1 {
            self.hilbert_buf[..n].fill(0.0);
            return;
        }

        // The input spans DC through Nyquist. Mirror the interior bins to
        // complete the even, periodic log-magnitude spectrum of a real filter.
        // Zero padding this one-sided spectrum invents a discontinuity and
        // turns a constant calibration offset into spurious minimum phase.
        let n_fft = 2 * n - 2;
        self.ensure_capacity(n_fft, 0, 0);
        let scale = 10.0_f64.ln() / 20.0;
        for i in 0..n {
            self.complex_buf[i] = Complex64::new(self.interp_buf[i] * scale, 0.0);
        }
        for i in 1..n - 1 {
            self.complex_buf[n_fft - i] = self.complex_buf[i];
        }

        self.run_fft_forward(n_fft);

        let half = n_fft / 2;
        for s in self.complex_buf.iter_mut().take(half).skip(1) {
            *s *= 2.0;
        }
        for s in self.complex_buf.iter_mut().take(n_fft).skip(half + 1) {
            *s = Complex64::zero();
        }

        self.run_fft_inverse(n_fft);

        let inv_n = -1.0 / n_fft as f64;
        for i in 0..n {
            self.hilbert_buf[i] = self.complex_buf[i].im * inv_n;
        }
    }
}
