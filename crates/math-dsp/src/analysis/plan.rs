use super::FFT_PLANNER;
use super::REAL_FFT_PLANNER;
use super::misc::next_power_of_two;
use super::types::CrossCorrelationEnvelopeResult;
use num_complex::Complex64;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::num_complex::Complex;
use std::sync::Arc;

/// Get a cached forward FFT plan for the given size (f32).
///
/// Uses a bounded thread-local planner so repeated calls with the same size
/// return the same plan without recomputing twiddle factors.
pub fn plan_fft_forward(size: usize) -> Arc<dyn rustfft::Fft<f32>> {
    FFT_PLANNER.with(|p| p.borrow_mut().plan_forward(size))
}

/// Get a cached inverse FFT plan for the given size (f32).
pub fn plan_fft_inverse(size: usize) -> Arc<dyn rustfft::Fft<f32>> {
    FFT_PLANNER.with(|p| p.borrow_mut().plan_inverse(size))
}

/// Get a cached real-to-complex FFT plan for the given size (f32).
///
/// The returned plan transforms `size` real samples into `size/2 + 1`
/// complex bins.  Uses a bounded thread-local planner for plan reuse.
pub fn plan_real_fft_forward(size: usize) -> Arc<dyn RealToComplex<f32>> {
    REAL_FFT_PLANNER.with(|p| p.borrow_mut().plan_forward(size))
}

/// Get a cached complex-to-real inverse FFT plan for the given size (f32).
pub(crate) fn plan_real_fft_inverse(size: usize) -> Arc<dyn ComplexToReal<f32>> {
    REAL_FFT_PLANNER.with(|p| p.borrow_mut().plan_inverse(size))
}

/// Shared f64 ESS deconvolution spectrum used by both the measurement
/// pipeline and the low-level binaural-matrix adapter. Keeping the
/// regularization and length rules here prevents the scalar paths from
/// silently drifting apart again.
pub(crate) fn deconvolve_sweep_f64_spectrum(
    recording: &[f64],
    reference: &[f64],
    fft_size: usize,
) -> Result<Vec<Complex64>, String> {
    if recording.is_empty() || reference.is_empty() {
        return Err("deconvolve_sweep: recording and reference must be non-empty".to_string());
    }
    if recording.len() < reference.len() {
        return Err(format!(
            "deconvolve_sweep: recording len {} != reference len {} (recording must not be shorter)",
            recording.len(),
            reference.len()
        ));
    }
    if fft_size < recording.len().max(reference.len()).next_power_of_two() {
        return Err("deconvolve_sweep: fft_size is too small".to_string());
    }
    if recording
        .iter()
        .chain(reference)
        .any(|sample| !sample.is_finite())
    {
        return Err("deconvolve_sweep: inputs must contain only finite samples".to_string());
    }

    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(fft_size);
    let bins = fft_size / 2 + 1;
    let mut real_buf = vec![0.0_f64; fft_size];
    let mut scratch = vec![Complex64::new(0.0, 0.0); r2c.get_scratch_len()];
    let mut y_spec = vec![Complex64::new(0.0, 0.0); bins];
    let mut x_spec = vec![Complex64::new(0.0, 0.0); bins];

    real_buf[..recording.len()].copy_from_slice(recording);
    r2c.process_with_scratch(&mut real_buf, &mut y_spec, &mut scratch)
        .map_err(|e| format!("deconvolve_sweep: real FFT failed: {e:?}"))?;

    real_buf.fill(0.0);
    real_buf[..reference.len()].copy_from_slice(reference);
    r2c.process_with_scratch(&mut real_buf, &mut x_spec, &mut scratch)
        .map_err(|e| format!("deconvolve_sweep: real FFT failed: {e:?}"))?;

    let peak_power = x_spec
        .iter()
        .map(|value| value.norm_sqr())
        .fold(0.0_f64, f64::max)
        .max(f64::MIN_POSITIVE);
    let regularization = (peak_power * 1e-6).max(f64::MIN_POSITIVE);

    // Reconstruct the full conjugate-symmetric spectrum from the real-FFT half-spectrum.
    let mut full = vec![Complex64::new(0.0, 0.0); fft_size];
    for k in 0..bins {
        let input = x_spec[k];
        full[k] = y_spec[k] * input.conj() / (input.norm_sqr() + regularization);
    }
    let last_pos = if fft_size.is_multiple_of(2) {
        bins - 1
    } else {
        bins
    };
    for k in 1..last_pos {
        full[fft_size - k] = full[k].conj();
    }
    Ok(full)
}

/// Cross-correlate a probe with a recording and compute the analytic envelope.
///
/// Uses FFT-based cross-correlation followed by the Hilbert transform
/// (via `analytic_signal`) to extract a smooth envelope whose peak
/// indicates the arrival time with sub-sample precision.
///
/// This is the matched-filter approach recommended by Johnston (AES):
/// narrowband probes give excellent noise rejection, and the analytic
/// envelope provides a clean, unambiguous peak even in reverberant rooms.
///
/// # Arguments
/// * `probe` - The known probe signal that was played
/// * `recorded` - The recorded signal from the microphone
/// * `sample_rate` - Sample rate in Hz
pub fn cross_correlate_envelope(
    probe: &[f32],
    recorded: &[f32],
    sample_rate: u32,
) -> Result<CrossCorrelationEnvelopeResult, String> {
    if probe.is_empty() || recorded.is_empty() {
        return Err("Probe and recorded signals must be non-empty".to_string());
    }
    if sample_rate == 0 {
        return Err("Sample rate must be greater than zero".to_string());
    }
    if probe
        .iter()
        .chain(recorded)
        .any(|sample| !sample.is_finite())
    {
        return Err("Probe and recorded signals must contain only finite samples".to_string());
    }

    let probe_scale: f64 = probe
        .iter()
        .map(|&sample| f64::from(sample).abs())
        .fold(0.0_f64, f64::max);
    let rec_scale: f64 = recorded
        .iter()
        .map(|&sample| f64::from(sample).abs())
        .fold(0.0_f64, f64::max);
    if probe_scale == 0.0 || rec_scale == 0.0 {
        return Err("Unable to detect a probe arrival: correlation has no energy".to_string());
    }

    // Zero-pad to avoid circular correlation artifacts
    let fft_size = next_power_of_two(probe.len() + recorded.len());

    // Raw real FFTs (no normalization) with fused Hilbert analytic bin weighting:
    // 2 real forward FFTs + 1 complex inverse FFT instead of 5 full transforms.
    // Normalize inputs by their max_abs in f64 before f32 FFT so extreme
    // scales (1e-30..1e30) cannot overflow or underflow during correlation.
    let r2c = plan_real_fft_forward(fft_size);
    let half = fft_size / 2;
    let bins = half + 1;
    let mut real_buf = vec![0.0_f32; fft_size];
    let mut r2c_scratch = vec![Complex::new(0.0_f32, 0.0); r2c.get_scratch_len()];
    let mut probe_spec = vec![Complex::new(0.0_f32, 0.0); bins];
    let mut rec_spec = vec![Complex::new(0.0_f32, 0.0); bins];

    for (dst, &src) in real_buf.iter_mut().zip(probe.iter()) {
        *dst = (f64::from(src) / probe_scale) as f32;
    }
    r2c.process_with_scratch(&mut real_buf, &mut probe_spec, &mut r2c_scratch)
        .map_err(|e| format!("Real FFT forward failed: {e:?}"))?;

    real_buf.fill(0.0);
    for (dst, &src) in real_buf.iter_mut().zip(recorded.iter()) {
        *dst = (f64::from(src) / rec_scale) as f32;
    }
    r2c.process_with_scratch(&mut real_buf, &mut rec_spec, &mut r2c_scratch)
        .map_err(|e| format!("Real FFT forward failed: {e:?}"))?;

    // Cross-correlation conj(Probe) * Recorded fused with analytic Hilbert weights:
    // DC and Nyquist keep weight 1, positive bins 1..half double, negative bins stay 0.
    let mut analytic = vec![Complex::new(0.0_f32, 0.0); fft_size];
    for (k, (dst, (&p, &r))) in analytic
        .iter_mut()
        .zip(probe_spec.iter().zip(rec_spec.iter()))
        .enumerate()
    {
        let prod = p.conj() * r;
        *dst = if k == 0 || k == half {
            prod
        } else {
            prod * 2.0
        };
    }

    let ifft = plan_fft_inverse(fft_size);
    let mut ifft_scratch = vec![Complex::new(0.0_f32, 0.0); ifft.get_inplace_scratch_len()];
    ifft.process_with_scratch(&mut analytic, &mut ifft_scratch);

    // Single 1/N normalization yields the exact analytic cross-correlation envelope.
    let norm = 1.0 / fft_size as f32;
    let envelope_norm: Vec<f32> = analytic.iter().map(|c| c.norm() * norm).collect();

    // Positive lags for conj(probe) * recorded occupy 0..recorded.len().
    // The remaining non-zero correlation samples wrap at the end and represent
    // negative lags, so searching the entire FFT half can select an alias when
    // the recording is short relative to the padded transform.
    let search_len = recorded.len().min(envelope_norm.len());
    let mut peak_sample = 0_usize;
    let mut peak_value_norm = 0.0_f32;
    for (i, &val) in envelope_norm.iter().enumerate().take(search_len) {
        if val > peak_value_norm {
            peak_value_norm = val;
            peak_sample = i;
        }
    }

    if peak_value_norm <= 1e-30_f32 {
        return Err("Unable to detect a probe arrival: correlation has no energy".to_string());
    }

    let overlap = probe.len().min(recorded.len().saturating_sub(peak_sample));
    let probe_energy: f64 = probe[..overlap]
        .iter()
        .map(|&sample| {
            let scaled = f64::from(sample) / probe_scale;
            scaled * scaled
        })
        .sum();
    let recorded_energy: f64 = recorded[peak_sample..peak_sample + overlap]
        .iter()
        .map(|&sample| {
            let scaled = f64::from(sample) / rec_scale;
            scaled * scaled
        })
        .sum();
    let normalized_peak = if probe_energy > 1e-30_f64 && recorded_energy > 1e-30_f64 {
        // The peak was selected from the analytic envelope, not the real
        // correlation sample. Use the envelope magnitude here as well;
        // otherwise a quadrature-phase envelope peak can report a false zero
        // confidence even when the matched filter is strong.
        (f64::from(peak_value_norm) / (probe_energy * recorded_energy).sqrt()).clamp(0.0, 1.0)
            as f32
    } else {
        0.0
    };
    // Keep the sidelobe guard to the physical main-lobe width (~5 ms max)
    // instead of `probe.len() / 64` (78–234 ms on long sweeps, which hides
    // every room reflection from `peak_to_sidelobe_db`).
    let max_guard = ((sample_rate as usize) / 200).clamp(4, 256);
    let guard = (probe.len().min(recorded.len()) / 64).clamp(2, max_guard);
    let sidelobe = envelope_norm
        .iter()
        .take(search_len)
        .enumerate()
        .filter(|(index, _)| index.abs_diff(peak_sample) > guard)
        .map(|(_, value)| *value)
        .fold(0.0_f32, f32::max);
    let sidelobe_ratio = (sidelobe / peak_value_norm).min(1.0);
    let peak_to_sidelobe_db = if sidelobe_ratio <= f32::EPSILON {
        f32::INFINITY
    } else {
        20.0 * (peak_value_norm / sidelobe).log10()
    };
    let confidence = (normalized_peak * (1.0 - sidelobe_ratio)).clamp(0.0, 1.0);
    if normalized_peak < 0.08 || confidence < 0.04 {
        return Err(format!(
            "Unable to detect a probe arrival confidently: normalized peak {:.3}, confidence {:.3}, PSR {:.1} dB",
            normalized_peak, confidence, peak_to_sidelobe_db
        ));
    }

    // Parabolic interpolation for sub-sample precision: the vertex of
    // the parabola through (-1, y_prev), (0, y_peak), (1, y_next). The
    // mirrored denominator sign would reflect fractional delays.
    let peak_refined = if peak_sample > 0 && peak_sample + 1 < search_len {
        let y_prev = envelope_norm[peak_sample - 1] as f64;
        let y_peak = envelope_norm[peak_sample] as f64;
        let y_next = envelope_norm[peak_sample + 1] as f64;
        let denom = 2.0 * (y_prev - 2.0 * y_peak + y_next);
        if denom.abs() > 1e-12 * y_peak.max(1e-30) {
            peak_sample as f64 + (y_prev - y_next) / denom
        } else {
            peak_sample as f64
        }
    } else {
        peak_sample as f64
    };

    let arrival_ms = peak_refined / sample_rate as f64 * 1000.0;
    let combined_scale = probe_scale * rec_scale;
    let peak_value = (f64::from(peak_value_norm) * combined_scale) as f32;
    let envelope: Vec<f32> = envelope_norm
        .iter()
        .map(|&v| (f64::from(v) * combined_scale) as f32)
        .collect();

    Ok(CrossCorrelationEnvelopeResult {
        envelope,
        peak_sample,
        peak_sample_refined: peak_refined,
        peak_value,
        arrival_ms,
        normalized_peak,
        peak_to_sidelobe_db,
        confidence,
    })
}

/// Deconvolve a single recorded log sweep by dividing the recording's
/// spectrum by the emitted sweep's spectrum, producing a complex
/// frequency response on the FFT grid `[0, Nyquist]`.
///
/// The inverse-filter approach is the standard log-sweep
/// deconvolution:
///
/// ```text
///    H(f) = Y(f) / X(f)
/// ```
///
/// where Y is the recording and X is the emitted sweep. A small
/// regularisation term ε is added to the denominator to keep out-
/// of-band bins from blowing up — 60 dB below the sweep's peak is a
/// safe default.
///
/// The returned spectrum has `recording.len().next_power_of_two() / 2 + 1`
/// complex bins, indexed so bin k corresponds to frequency
/// `k * sample_rate / fft_size`.
///
/// Callers that want multiple realisations pass each captured sweep
/// through this function in turn and feed the collected `Vec<Vec<_>>`
/// to [`compute_coherence_from_realizations`].
pub fn deconvolve_sweep(
    recording: &[f32],
    reference: &[f32],
    sample_rate: u32,
) -> Result<Vec<Complex<f32>>, String> {
    if sample_rate == 0 {
        return Err("deconvolve_sweep: zero sample_rate".to_string());
    }

    // Keep the complete capture, including its reverberant tail. Padding only
    // to this common FFT length prevents a truncated tail from wrapping into
    // the start of the deconvolved impulse response.
    let n = recording.len().max(reference.len());
    let fft_size = n
        .checked_next_power_of_two()
        .ok_or_else(|| "deconvolve_sweep: FFT length overflow".to_string())?;
    let recording_f64: Vec<f64> = recording.iter().map(|&sample| sample as f64).collect();
    let reference_f64: Vec<f64> = reference.iter().map(|&sample| sample as f64).collect();
    let spectrum = deconvolve_sweep_f64_spectrum(&recording_f64, &reference_f64, fft_size)?;
    spectrum[..fft_size / 2 + 1]
        .iter()
        .map(|value| {
            let re = value.re as f32;
            let im = value.im as f32;
            if !re.is_finite() || !im.is_finite() {
                Err("deconvolve_sweep: deconvolved spectrum overflowed f32".to_string())
            } else {
                Ok(Complex::new(re, im))
            }
        })
        .collect()
}
