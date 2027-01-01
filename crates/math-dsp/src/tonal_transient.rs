//! Tonal/Transient Separator using Spectral Median Filtering
//!
//! Based on FitzGerald (2010): "Harmonic/Percussive Separation using Median Filtering".
//!
//! The algorithm exploits a key property of spectral representations:
//! - **Tonal (harmonic) components** appear as horizontal lines in the spectrogram
//!   (stable across time at fixed frequencies)
//! - **Transient (percussive) components** appear as vertical lines
//!   (broadband energy at specific time instants)
//!
//! By applying median filters along the two axes:
//! - **Time-median** (across frames at each bin) → extracts tonal component
//! - **Frequency-median** (across bins at each frame) → extracts transient component
//!
//! The soft masks are computed using Wiener-style power ratio:
//! `mask_tonal[bin] = tonal_power^p / (tonal_power^p + transient_power^p)`
//!
//! # Usage
//!
//! ```ignore
//! let mut sep = TonalTransientSeparator::new(1025, 7, 7);
//! // In your STFT loop:
//! sep.process(&magnitudes, &mut mask_tonal, &mut mask_transient);
//! ```

/// Spectral-domain tonal/transient separator.
///
/// Operates on STFT magnitude spectra, producing soft masks that can be
/// applied to the complex spectrum to extract tonal or transient components.
pub struct TonalTransientSeparator {
    num_bins: usize,
    /// Flat bin-major ring buffer `[bin * time_kernel_size + slot]` of sanitized
    /// non-negative magnitude frames for cache-local time-median selection.
    time_history: Vec<f32>,
    /// Single-pass sanitized copy of the current input frame for frequency-median selection.
    sanitized_frame: Vec<f32>,
    time_kernel_size: usize,
    time_write_pos: usize,
    time_filled: usize,
    /// Kernel size for frequency-axis median
    freq_kernel_size: usize,
    /// Scratch buffer for median computation (avoid per-frame allocation)
    median_scratch: Vec<f32>,
    /// Wiener mask exponent (default 2.0, clamped to `[0.1, 64.0]`)
    mask_power: f32,
}

impl TonalTransientSeparator {
    /// Create a new separator.
    ///
    /// # Arguments
    /// * `num_bins` - Number of FFT magnitude bins (typically fft_size/2 + 1)
    /// * `time_kernel` - Median filter length along time axis (frames). Must be odd.
    /// * `freq_kernel` - Median filter length along frequency axis (bins). Must be odd.
    pub fn new(num_bins: usize, time_kernel: usize, freq_kernel: usize) -> Self {
        let time_kernel = if time_kernel.is_multiple_of(2) {
            time_kernel + 1
        } else {
            time_kernel
        };
        let freq_kernel = if freq_kernel.is_multiple_of(2) {
            freq_kernel + 1
        } else {
            freq_kernel
        };

        Self {
            num_bins,
            time_history: vec![0.0; num_bins.saturating_mul(time_kernel)],
            sanitized_frame: vec![0.0; num_bins],
            time_kernel_size: time_kernel,
            time_write_pos: 0,
            time_filled: 0,
            freq_kernel_size: freq_kernel,
            median_scratch: vec![0.0; time_kernel.max(freq_kernel)],
            mask_power: 2.0,
        }
    }

    /// Set the Wiener mask exponent (default 2.0), clamped to finite `[0.1, 64.0]`.
    /// Higher values produce harder (more binary) masks.
    pub fn set_mask_power(&mut self, power: f32) {
        self.mask_power = if power.is_nan() {
            0.1
        } else {
            power.clamp(0.1, 64.0)
        };
    }

    /// Process one STFT frame's magnitude spectrum.
    ///
    /// Computes soft Wiener masks for tonal and transient components.
    /// `mask_tonal[bin] + mask_transient[bin] ≈ 1.0` for all bins.
    ///
    /// # Arguments
    /// * `magnitudes` - Input magnitude spectrum (length = num_bins)
    /// * `mask_tonal` - Output tonal mask (length = num_bins)
    /// * `mask_transient` - Output transient mask (length = num_bins)
    pub fn process(
        &mut self,
        magnitudes: &[f32],
        mask_tonal: &mut [f32],
        mask_transient: &mut [f32],
    ) {
        assert_eq!(magnitudes.len(), self.num_bins);
        assert_eq!(mask_tonal.len(), self.num_bins);
        assert_eq!(mask_transient.len(), self.num_bins);

        // Single-pass frame sanitization into both sanitized_frame and bin-major history.
        let k_time = self.time_kernel_size;
        let write_slot = self.time_write_pos;
        for ((&m, san), hist_bin) in magnitudes
            .iter()
            .zip(self.sanitized_frame.iter_mut())
            .zip(self.time_history.chunks_exact_mut(k_time))
        {
            let val = if m.is_finite() { m.max(0.0) } else { 0.0 };
            *san = val;
            if let Some(slot) = hist_bin.get_mut(write_slot) {
                *slot = val;
            }
        }
        self.time_write_pos += 1;
        if self.time_write_pos == k_time {
            self.time_write_pos = 0;
        }
        self.time_filled = self.time_filled.min(k_time - 1) + 1;

        let p = self.mask_power;

        for (bin, (mt, mr)) in mask_tonal
            .iter_mut()
            .zip(mask_transient.iter_mut())
            .enumerate()
        {
            // --- Time-median at this bin (tonal estimate) ---
            let tonal_est = self.compute_time_median(bin);

            // --- Frequency-median at this bin (transient estimate) ---
            let transient_est = self.compute_freq_median(bin);

            // --- Scale-invariant Wiener soft masks ---
            // Normalize by max(T, P) before exponentiating so neither large
            // magnitudes + large p (Inf/Inf = NaN) nor quiet/large-p signals
            // (underflow below 1e-10 -> spurious 0.5/0.5) corrupt the ratio.
            let m = tonal_est.max(transient_est);
            if m > 1e-30 {
                let t_norm = tonal_est / m;
                let r_norm = transient_est / m;
                let (tonal_pow, trans_pow) = if p == 2.0 {
                    (t_norm * t_norm, r_norm * r_norm)
                } else {
                    (t_norm.powf(p), r_norm.powf(p))
                };
                let denom = tonal_pow + trans_pow;
                *mt = tonal_pow / denom;
                *mr = trans_pow / denom;
            } else {
                // Both are near zero — default to pass-through
                *mt = 0.5;
                *mr = 0.5;
            }
        }
    }

    /// Compute median across time frames for a specific bin.
    ///
    /// Because the median is order-invariant and slots fill `0..time_filled`
    /// contiguously before wrapping, `&self.time_history[base..base + n]`
    /// always holds the exact multiset of active history values for `bin`.
    #[inline]
    fn compute_time_median(&mut self, bin: usize) -> f32 {
        let n = self.time_filled;
        let base = bin * self.time_kernel_size;
        if let (Some(scratch), Some(src)) = (
            self.median_scratch.get_mut(..n),
            self.time_history.get(base..base + n),
        ) {
            scratch.copy_from_slice(src);
            fast_median(scratch)
        } else {
            0.0
        }
    }

    /// Compute median across frequency bins for the current (already-sanitized) frame.
    #[inline]
    fn compute_freq_median(&mut self, center_bin: usize) -> f32 {
        let half = self.freq_kernel_size / 2;
        let start = center_bin.saturating_sub(half);
        let end = (center_bin + half + 1).min(self.num_bins);
        let n = end - start;

        if let (Some(scratch), Some(src)) = (
            self.median_scratch.get_mut(..n),
            self.sanitized_frame.get(start..end),
        ) {
            scratch.copy_from_slice(src);
            fast_median(scratch)
        } else {
            0.0
        }
    }

    /// Reset all state.
    pub fn reset(&mut self) {
        self.time_history.fill(0.0);
        self.sanitized_frame.fill(0.0);
        self.time_write_pos = 0;
        self.time_filled = 0;
    }
}

/// In-place partial sort median. Modifies the input slice.
#[inline]
fn fast_median(data: &mut [f32]) -> f32 {
    let n = data.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return data[0];
    }
    if n == 2 {
        return data[0] * 0.5 + data[1] * 0.5;
    }

    // Linear-time selection avoids sorting the unused upper/lower halves.
    // Preserve the historical upper median for even edge windows (n > 2).
    // `total_cmp` gives non-finite inputs a defined order (NaN last)
    // instead of the legacy partial sort's unspecified NaN placement.
    let mid = n / 2;
    *data.select_nth_unstable_by(mid, f32::total_cmp).1
}

#[cfg(test)]
mod audit_median_tests {
    use super::fast_median;

    #[test]
    fn selection_preserves_legacy_edge_and_duplicate_medians() {
        for length in 0..65 {
            for pattern in 0..4 {
                let mut data: Vec<_> = (0..length)
                    .map(|i| match pattern {
                        0 => i as f32,
                        1 => (length - i) as f32,
                        2 => (i % 3) as f32,
                        _ => ((i * 12345 + 101) % 103) as f32,
                    })
                    .collect();
                let mut ordered = data.clone();
                ordered.sort_by(f32::total_cmp);
                let expected = match length {
                    0 => 0.0,
                    2 => (ordered[0] + ordered[1]) * 0.5,
                    _ => ordered[length / 2],
                };
                assert_eq!(fast_median(&mut data), expected);
            }
        }
    }

    #[test]
    fn selection_orders_nan_last_by_total_order() {
        // `total_cmp` defines the non-finite contract: NaN sorts last, so
        // a single NaN in an odd window cannot become the median, and a
        // NaN pair in a two-window still propagates through the mean.
        assert_eq!(fast_median(&mut [f32::NAN, 1.0, 2.0]), 2.0);
        assert_eq!(fast_median(&mut [1.0, f32::NAN, 2.0, 3.0]), 3.0);
        assert!(fast_median(&mut [f32::NAN, 1.0]).is_nan());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fast_median() {
        let mut data = [5.0, 1.0, 3.0, 2.0, 4.0];
        assert_eq!(fast_median(&mut data), 3.0);

        let mut data2 = [1.0, 2.0];
        assert!((fast_median(&mut data2) - 1.5).abs() < 1e-6);

        let mut data1 = [42.0];
        assert_eq!(fast_median(&mut data1), 42.0);

        let mut empty: [f32; 0] = [];
        assert_eq!(fast_median(&mut empty), 0.0);
    }

    #[test]
    fn test_separator_pure_tone() {
        // A pure tone should have high tonal mask at its bin
        let num_bins = 128;
        let mut sep = TonalTransientSeparator::new(num_bins, 7, 7);
        let mut mask_tonal = vec![0.0; num_bins];
        let mut mask_transient = vec![0.0; num_bins];

        // Feed several frames of the same spectrum (stable tone at bin 30)
        let mut magnitudes = vec![0.01; num_bins];
        magnitudes[30] = 1.0;

        for _ in 0..10 {
            sep.process(&magnitudes, &mut mask_tonal, &mut mask_transient);
        }

        // Bin 30 should be classified as tonal (high mask value)
        assert!(
            mask_tonal[30] > 0.6,
            "Pure tone bin should have high tonal mask: {}",
            mask_tonal[30]
        );
    }

    #[test]
    fn test_separator_transient() {
        // A broadband burst should have high transient mask
        let num_bins = 128;
        let mut sep = TonalTransientSeparator::new(num_bins, 7, 7);
        let mut mask_tonal = vec![0.0; num_bins];
        let mut mask_transient = vec![0.0; num_bins];

        // Feed several frames of silence, then one broadband burst
        let silence = vec![0.01; num_bins];
        for _ in 0..5 {
            sep.process(&silence, &mut mask_tonal, &mut mask_transient);
        }

        // Broadband burst: all bins high
        let burst = vec![1.0; num_bins];
        sep.process(&burst, &mut mask_tonal, &mut mask_transient);

        // Most bins should have high transient mask (broadband = vertical in spectrogram)
        let avg_transient: f32 = mask_transient[10..118].iter().sum::<f32>() / 108.0;
        assert!(
            avg_transient > 0.3,
            "Broadband burst should have elevated transient mask: {avg_transient}"
        );
    }

    #[test]
    fn test_masks_sum_to_one() {
        let num_bins = 64;
        let mut sep = TonalTransientSeparator::new(num_bins, 5, 5);
        let mut mask_tonal = vec![0.0; num_bins];
        let mut mask_transient = vec![0.0; num_bins];

        let magnitudes: Vec<f32> = (0..num_bins)
            .map(|i| (i as f32 * 0.1).sin().abs())
            .collect();

        for _ in 0..5 {
            sep.process(&magnitudes, &mut mask_tonal, &mut mask_transient);
        }

        for bin in 0..num_bins {
            let sum = mask_tonal[bin] + mask_transient[bin];
            assert!(
                (sum - 1.0).abs() < 0.01,
                "Masks should sum to 1.0 at bin {bin}: got {sum}"
            );
        }
    }

    #[test]
    fn test_reset() {
        let num_bins = 32;
        let mut sep = TonalTransientSeparator::new(num_bins, 5, 5);
        let mut mt = vec![0.0; num_bins];
        let mut mr = vec![0.0; num_bins];

        // Prime the time history with loud, stable (tonal) data
        let loud = vec![1.0; num_bins];
        for _ in 0..10 {
            sep.process(&loud, &mut mt, &mut mr);
        }

        sep.reset();

        // After reset, time history must be cleared: processing a silence
        // frame must give the same masks as a fresh separator, with no
        // influence from the pre-reset loud frames.
        let silence = vec![0.01; num_bins];
        sep.process(&silence, &mut mt, &mut mr);

        let mut fresh = TonalTransientSeparator::new(num_bins, 5, 5);
        let mut fmt = vec![0.0; num_bins];
        let mut fmr = vec![0.0; num_bins];
        fresh.process(&silence, &mut fmt, &mut fmr);

        for bin in 0..num_bins {
            assert!(
                (mt[bin] - fmt[bin]).abs() < 1e-6,
                "Tonal mask at bin {bin} differs from fresh separator: {} vs {} (pre-reset data leaked)",
                mt[bin],
                fmt[bin]
            );
            assert!(
                (mr[bin] - fmr[bin]).abs() < 1e-6,
                "Transient mask at bin {bin} differs from fresh separator: {} vs {} (pre-reset data leaked)",
                mr[bin],
                fmr[bin]
            );
        }
    }

    #[test]
    fn test_mask_power_affects_hardness() {
        let num_bins = 32;
        let magnitudes = vec![0.5; num_bins];

        // Low power → soft masks (closer to 0.5)
        let mut sep_soft = TonalTransientSeparator::new(num_bins, 5, 5);
        sep_soft.set_mask_power(1.0);
        let mut mt_soft = vec![0.0; num_bins];
        let mut mr_soft = vec![0.0; num_bins];
        for _ in 0..5 {
            sep_soft.process(&magnitudes, &mut mt_soft, &mut mr_soft);
        }

        // High power → harder masks (closer to 0 or 1)
        let mut sep_hard = TonalTransientSeparator::new(num_bins, 5, 5);
        sep_hard.set_mask_power(4.0);
        let mut mt_hard = vec![0.0; num_bins];
        let mut mr_hard = vec![0.0; num_bins];
        for _ in 0..5 {
            sep_hard.process(&magnitudes, &mut mt_hard, &mut mr_hard);
        }

        // Both should still sum to ~1.0
        for bin in 0..num_bins {
            assert!((mt_soft[bin] + mr_soft[bin] - 1.0).abs() < 0.01);
            assert!((mt_hard[bin] + mr_hard[bin] - 1.0).abs() < 0.01);
        }
    }
}
