use rayon::prelude::*;

/// Estimate the mixing time of a room impulse response.
///
/// Uses the Abel & Huang (2006) echo density method: the mixing time is
/// where the RIR transitions from sparse, discrete reflections to a dense
/// reverberant tail.
///
/// The algorithm computes the normalized echo density in sliding windows.
/// When the density exceeds a threshold (indicating the transition from
/// sparse early reflections to dense reverberant tail), that time is
/// returned as the mixing time.
///
/// Returns mixing time in samples, or a fallback default if estimation fails.
pub(crate) fn estimate_mixing_time(rir: &[f32], sample_rate: f64) -> usize {
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return 0;
    }
    if rir.is_empty() {
        return default_mixing_time_samples(sample_rate);
    }

    // Window size for echo density computation: ~5ms
    let window_samples = (0.005 * sample_rate).round() as usize;
    if window_samples < 4 {
        return default_mixing_time_samples(sample_rate);
    }

    // Find earliest global peak so direct sound can be located even with >100 ms pre-delay
    let mut direct_peak = 0usize;
    let mut peak_abs = 0.0_f64;
    for (i, &s) in rir.iter().enumerate() {
        if !s.is_finite() {
            continue;
        }
        let a = (s as f64).abs();
        if a > peak_abs {
            peak_abs = a;
            direct_peak = i;
        }
    }
    if peak_abs == 0.0 {
        return default_mixing_time_samples(sample_rate);
    }

    // Maximum search range: 100ms after direct sound
    let max_search = (0.100 * sample_rate).round() as usize;
    let search_end = direct_peak.saturating_add(max_search).min(rir.len());

    // Start analysis a few ms after direct sound
    let analysis_start = direct_peak.saturating_add((0.003 * sample_rate).round() as usize);
    if analysis_start + window_samples >= search_end {
        return default_mixing_time_samples(sample_rate);
    }

    // Compute normalized echo density in sliding windows (Abel & Huang 2006).
    // For a Gaussian diffuse tail X ~ N(0, sigma^2), P(|X| > sigma) = erfc(1/sqrt(2)) ≈ 0.3173.
    // Dividing the raw above-RMS fraction by erfc(1/sqrt(2)) normalizes diffuse tails to ~1.0.
    const GAUSSIAN_TAIL_PROB: f64 = 0.317_310_507_862_914_15;
    let hop = window_samples / 2;
    let density_threshold = 0.85; // Normalized echo density transition threshold
    let rms_floor = peak_abs * 1e-12;

    let positions: Vec<usize> = std::iter::successors(Some(analysis_start), |pos| {
        let next = pos.saturating_add(hop);
        (next + window_samples <= search_end).then_some(next)
    })
    .collect();

    let densities_above: Vec<bool> = positions
        .par_iter()
        .map(|&pos| {
            let window = &rir[pos..pos + window_samples];

            // Compute RMS of window
            let rms = {
                let sum_sq: f64 = window.iter().map(|&x| (x as f64).powi(2)).sum();
                (sum_sq / window_samples as f64).sqrt()
            };

            if !rms.is_finite() || rms < rms_floor {
                return false;
            }

            // Normalized echo density (Abel & Huang 2006)
            let above_count = window.iter().filter(|&&x| (x as f64).abs() > rms).count();
            let density = (above_count as f64 / window_samples as f64) / GAUSSIAN_TAIL_PROB;

            density >= density_threshold
        })
        .collect();

    // Running count of windows above threshold
    let mut consecutive_above = 0;
    let required_consecutive = 3;

    for (&pos, &above) in positions.iter().zip(densities_above.iter()) {
        if above {
            consecutive_above += 1;
            if consecutive_above >= required_consecutive {
                // Mixing time = start of the first window in the streak
                return pos.saturating_sub((required_consecutive - 1) * hop);
            }
        } else {
            consecutive_above = 0;
        }
    }

    // If estimation failed (e.g., very dry room), use default
    default_mixing_time_samples(sample_rate)
}

/// Default mixing time: 38ms (median across rooms in the SSIR paper).
fn default_mixing_time_samples(sample_rate: f64) -> usize {
    (0.038 * sample_rate).round() as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_estimate_mixing_time_returns_reasonable_value() {
        // Synthetic RIR: direct sound + sparse reflections + dense tail
        let sample_rate = 48000.0;
        let len = (0.200 * sample_rate) as usize; // 200ms
        let mut rir = vec![0.0f32; len];

        // Direct sound at 1ms
        rir[48] = 1.0;

        // Sparse early reflections at 5ms, 10ms, 15ms, 20ms
        rir[240] = 0.5;
        rir[480] = 0.3;
        rir[720] = 0.2;
        rir[960] = 0.15;

        // Dense reverberant tail starting around 30ms
        // Fill with decaying noise
        let mixing_start = (0.030 * sample_rate) as usize;
        let mut amplitude = 0.1f32;
        let decay = 0.9997f32;
        let mut rng_state: u32 = 42;
        for sample in rir.iter_mut().take(len).skip(mixing_start) {
            // Simple LCG pseudo-random
            rng_state = rng_state.wrapping_mul(1103515245).wrapping_add(12345);
            let noise = ((rng_state >> 16) as f32 / 32768.0) - 1.0;
            *sample = noise * amplitude;
            amplitude *= decay;
        }

        let mt = estimate_mixing_time(&rir, sample_rate);
        let mt_ms = mt as f64 / sample_rate * 1000.0;

        // Should be in the range 20-60ms for this synthetic room
        assert!(
            (15.0..=80.0).contains(&mt_ms),
            "mixing time {mt_ms:.1}ms outside expected range 15-80ms"
        );
    }

    #[test]
    fn test_empty_rir_returns_default() {
        let mt = estimate_mixing_time(&[], 48000.0);
        assert_eq!(mt, 1824); // 38ms * 48000 = 1824
    }

    #[test]
    fn test_dry_rir_returns_default() {
        // RIR with only direct sound, no reverb
        let mut rir = vec![0.0f32; 4800];
        rir[48] = 1.0;

        let mt = estimate_mixing_time(&rir, 48000.0);
        let mt_ms = mt as f64 / 48000.0 * 1000.0;
        // Should fall back to default 38ms
        assert!(
            (mt_ms - 38.0).abs() < 1.0,
            "dry room should return default, got {mt_ms:.1}ms"
        );
    }

    #[test]
    fn test_estimate_mixing_time_very_low_sample_rate() {
        // At 400 Hz, 5ms window = 2 samples → falls back to default (< 4)
        let rir = vec![0.5f32; 100];
        let mt = estimate_mixing_time(&rir, 400.0);
        assert_eq!(mt, default_mixing_time_samples(400.0));
    }

    #[test]
    fn test_estimate_mixing_time_short_rir_no_room() {
        // RIR so short that analysis_start + window >= search_end
        let mut rir = vec![0.0f32; 10];
        rir[0] = 1.0;
        let mt = estimate_mixing_time(&rir, 48000.0);
        assert_eq!(mt, default_mixing_time_samples(48000.0));
    }

    #[test]
    fn test_estimate_mixing_time_all_zeros() {
        // All-zero RIR (not empty) — direct_peak will be sample 0,
        // but RMS in every window is zero, so density never exceeds threshold.
        let rir = vec![0.0f32; 4800];
        let mt = estimate_mixing_time(&rir, 48000.0);
        assert_eq!(mt, default_mixing_time_samples(48000.0));
    }

    #[test]
    fn test_estimate_mixing_time_early_dense_tail() {
        // Dense tail starts immediately after direct sound → mixing time should be early
        let sample_rate = 48000.0;
        let len = (0.100 * sample_rate) as usize;
        let mut rir = vec![0.0f32; len];
        rir[48] = 1.0;

        // Fill everything after direct sound with dense noise
        let mut amp = 0.1f32;
        let mut rng: u32 = 12345;
        for sample in rir.iter_mut().skip(49) {
            rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
            let noise = ((rng >> 16) as f32 / 32768.0) - 1.0;
            *sample = noise * amp;
            amp *= 0.9997;
        }

        let mt = estimate_mixing_time(&rir, sample_rate);
        let mt_ms = mt as f64 / sample_rate * 1000.0;
        // Should detect an early mixing time (before default 38ms)
        assert!(
            mt_ms < 50.0,
            "early dense tail should yield early mixing time, got {mt_ms:.1}ms"
        );
    }

    #[test]
    fn test_default_mixing_time_samples_exact() {
        assert_eq!(default_mixing_time_samples(48000.0), 1824); // 0.038 * 48000 = 1824
        assert_eq!(default_mixing_time_samples(44100.0), 1676); // 0.038 * 44100 = 1675.8 ≈ 1676
        assert_eq!(default_mixing_time_samples(96000.0), 3648);
    }

    #[test]
    fn test_estimate_mixing_time_scale_invariance_predelay_and_invalid_rate() {
        assert_eq!(estimate_mixing_time(&[1.0; 100], 0.0), 0);
        assert_eq!(estimate_mixing_time(&[1.0; 100], -48000.0), 0);
        assert_eq!(estimate_mixing_time(&[1.0; 100], f64::NAN), 0);

        // Pre-delayed RIR (> 100ms silence before direct sound at 150ms)
        let sr = 48000.0;
        let predelay = (0.150 * sr) as usize;
        let len = (0.350 * sr) as usize;
        let mut rir = vec![0.0f32; len];
        rir[predelay] = 1.0;
        let tail_start = predelay + (0.025 * sr) as usize;
        let mut amp = 0.1f32;
        let mut rng: u32 = 98765;
        for sample in rir.iter_mut().skip(tail_start) {
            rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
            let noise = ((rng >> 16) as f32 / 32768.0) - 1.0;
            *sample = noise * amp;
            amp *= 0.9997;
        }
        let mt = estimate_mixing_time(&rir, sr);
        assert!(mt > predelay && mt < tail_start + 1000, "predelay mt={mt}");

        // Scale invariance at 1e-15 and 1e6
        let tiny: Vec<f32> = rir.iter().map(|&x| x * 1e-15).collect();
        let huge: Vec<f32> = rir.iter().map(|&x| x * 1e6).collect();
        assert_eq!(estimate_mixing_time(&tiny, sr), mt);
        assert_eq!(estimate_mixing_time(&huge, sr), mt);
    }
}
