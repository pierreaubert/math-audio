//! Reusable spectrum analyzer that avoids per-call allocations.

use rustfft::num_complex::Complex;

use super::compute::{compute_welch_spectrum_into, compute_welch_spectrum_with_buffers};
use super::plan::plan_real_fft_forward;
use super::types::SpectrumResult;
use crate::stft::generate_hann_window_symmetric;

/// Reusable analyzer for FFT-based spectral estimation.
///
/// Keeps the real-to-complex FFT plan, window buffer, FFT scratch buffers, and
/// per-bin accumulation arrays across calls. [`Self::welch_into`] also reuses
/// caller-owned outputs; [`Self::welch`] allocates its three returned vectors.
pub struct SpectrumAnalyzer {
    fft_size: usize,
    hann_window: Vec<f32>,
    scaled_window: Vec<f32>,
    real_buffer: Vec<f32>,
    spectrum: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
    fft: Option<std::sync::Arc<dyn realfft::RealToComplex<f32>>>,
    magnitude_sum: Vec<f32>,
    phase_real_sum: Vec<f32>,
    phase_imag_sum: Vec<f32>,
}

impl SpectrumAnalyzer {
    /// Create a reusable analyzer for the given FFT size.
    ///
    /// Valid Welch FFT sizes are even integers `>= 4`. Invalid sizes construct
    /// an inert analyzer whose [`Self::welch`] and [`Self::welch_into`] return
    /// an `Err` rather than panicking.
    #[must_use]
    pub fn new(fft_size: usize) -> Self {
        if fft_size < 4 || !fft_size.is_multiple_of(2) {
            return Self {
                fft_size,
                hann_window: Vec::new(),
                scaled_window: Vec::new(),
                real_buffer: Vec::new(),
                spectrum: Vec::new(),
                scratch: Vec::new(),
                fft: None,
                magnitude_sum: Vec::new(),
                phase_real_sum: Vec::new(),
                phase_imag_sum: Vec::new(),
            };
        }
        let fft = plan_real_fft_forward(fft_size);
        let hann_window = generate_hann_window_symmetric(fft_size);
        let coherent_sum: f32 = hann_window.iter().sum();
        let scale_rest = 2.0 / coherent_sum;
        let scaled_window: Vec<f32> = hann_window.iter().map(|w| w * scale_rest).collect();
        Self {
            fft_size,
            hann_window,
            scaled_window,
            real_buffer: vec![0.0_f32; fft_size],
            spectrum: vec![Complex::new(0.0, 0.0); fft_size / 2 + 1],
            scratch: vec![Complex::new(0.0, 0.0); fft.get_scratch_len()],
            fft: Some(fft),
            magnitude_sum: vec![0.0_f32; fft_size / 2],
            phase_real_sum: vec![0.0_f32; fft_size / 2],
            phase_imag_sum: vec![0.0_f32; fft_size / 2],
        }
    }

    /// Analyze `signal` as a peak-amplitude spectrum using Welch RMS averaging
    /// and reuse all internal buffers. The result is not a PSD.
    ///
    /// # Errors
    /// Returns an error if the signal is empty or non-finite, `sample_rate` is
    /// zero, `overlap` is non-finite, or `fft_size` is invalid.
    pub fn welch(&mut self, signal: &[f32], sample_rate: u32, overlap: f32) -> SpectrumResult {
        let fft = self.fft.as_ref().ok_or_else(|| {
            format!(
                "Invalid FFT size {}: must be an even integer >= 4",
                self.fft_size
            )
        })?;
        if sample_rate == 0 {
            return Err("Sample rate must be greater than zero".into());
        }
        if !overlap.is_finite() {
            return Err("Overlap must be finite".into());
        }
        if signal.iter().any(|s| !s.is_finite()) {
            return Err("Input signal contains non-finite values".into());
        }
        compute_welch_spectrum_with_buffers(
            signal,
            sample_rate,
            self.fft_size,
            overlap,
            &self.hann_window,
            &self.scaled_window,
            fft,
            &mut self.real_buffer,
            &mut self.spectrum,
            &mut self.scratch,
            &mut self.magnitude_sum,
            &mut self.phase_real_sum,
            &mut self.phase_imag_sum,
        )
    }
    /// Write a peak-amplitude Welch spectrum into reusable caller-owned outputs.
    ///
    /// Valid calls allocate nothing, including the first call after construction.
    /// Each output must hold at least `fft_size / 2` values; extra entries are unchanged.
    ///
    /// # Errors
    /// Returns an error for an empty/non-finite signal, zero sample rate,
    /// non-finite overlap, invalid `fft_size`, or an undersized output slice.
    pub fn welch_into(
        &mut self,
        signal: &[f32],
        sample_rate: u32,
        overlap: f32,
        frequencies: &mut [f32],
        magnitudes_db: &mut [f32],
        phases_deg: &mut [f32],
    ) -> Result<(), String> {
        let fft = self.fft.as_ref().ok_or_else(|| {
            format!(
                "Invalid FFT size {}: must be an even integer >= 4",
                self.fft_size
            )
        })?;
        if sample_rate == 0 {
            return Err("Sample rate must be greater than zero".into());
        }
        if !overlap.is_finite() {
            return Err("Overlap must be finite".into());
        }
        if signal.iter().any(|s| !s.is_finite()) {
            return Err("Input signal contains non-finite values".into());
        }
        let bins = self.fft_size / 2;
        if frequencies.len() < bins || magnitudes_db.len() < bins || phases_deg.len() < bins {
            return Err("Welch output slices are smaller than fft_size / 2".into());
        }
        compute_welch_spectrum_into(
            signal,
            sample_rate,
            self.fft_size,
            overlap,
            &self.hann_window,
            &self.scaled_window,
            fft,
            &mut self.real_buffer,
            &mut self.spectrum,
            &mut self.scratch,
            &mut self.magnitude_sum,
            &mut self.phase_real_sum,
            &mut self.phase_imag_sum,
            frequencies,
            magnitudes_db,
            phases_deg,
        )
    }
}
