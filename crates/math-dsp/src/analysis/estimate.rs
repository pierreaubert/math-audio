use super::compute::compute_schroeder_decay;
use super::misc::next_power_of_two;
use super::misc::trim_impulse_to_noise_floor;
use super::plan::plan_real_fft_forward;
use super::plan::plan_real_fft_inverse;
use super::types::LagEstimate;
use super::types::Rt60Fit;
use super::types::Rt60FitMethod;
use super::types::fit_rt60_decay;
use rustfft::num_complex::Complex;

const MIN_NORMALIZED_LAG_PEAK: f32 = 0.15;
const MIN_LAG_CONFIDENCE: f32 = 0.05;
const MIN_LAG_ENERGY: f64 = 1e-30;

/// Estimate lag between reference and recorded signals using cross-correlation
///
/// Uses FFT-based cross-correlation for efficiency. Only lags overlapping
/// at least three quarters of the shorter signal are peak candidates: a
/// true lock contains most of the stimulus, while small overlaps over
/// quiet audio produce inflated or noisy correlations that would otherwise
/// beat the true peak.
///
/// # Arguments
/// * `reference` - Reference signal
/// * `recorded` - Recorded signal
///
/// # Returns
/// Estimated lag in samples (negative means recorded leads)
pub fn estimate_lag_with_confidence(
    reference: &[f32],
    recorded: &[f32],
) -> Result<LagEstimate, String> {
    if reference.is_empty() || recorded.is_empty() {
        return Err("Reference and recorded signals must be non-empty".to_string());
    }
    if reference
        .iter()
        .chain(recorded)
        .any(|sample| !sample.is_finite())
    {
        return Err("Reference and recorded signals must contain only finite samples".to_string());
    }

    let ref_scale: f64 = reference
        .iter()
        .map(|&sample| f64::from(sample).abs())
        .fold(0.0_f64, f64::max);
    let rec_scale: f64 = recorded
        .iter()
        .map(|&sample| f64::from(sample).abs())
        .fold(0.0_f64, f64::max);
    if ref_scale == 0.0 || rec_scale == 0.0 {
        return Err("Unable to estimate lag: one signal has no energy".to_string());
    }

    // Zero-pad to avoid circular correlation artifacts
    let fft_size = next_power_of_two(reference.len() + recorded.len() - 1);

    // Correlation must use the original samples. Applying a window changes the
    // matched signal and can erase events at the buffer boundaries.
    // Normalize inputs by their max_abs in f64 before f32 real FFT so extreme
    // scales (1e-30..1e30) cannot overflow or underflow during correlation.
    let r2c = plan_real_fft_forward(fft_size);
    let c2r = plan_real_fft_inverse(fft_size);
    let bins = fft_size / 2 + 1;
    let mut real_buf = vec![0.0_f32; fft_size];
    let mut scratch =
        vec![Complex::new(0.0_f32, 0.0_f32); r2c.get_scratch_len().max(c2r.get_scratch_len())];
    let mut ref_spec = vec![Complex::new(0.0_f32, 0.0_f32); bins];
    let mut rec_spec = vec![Complex::new(0.0_f32, 0.0_f32); bins];

    for (dst, &sample) in real_buf.iter_mut().zip(reference) {
        *dst = (f64::from(sample) / ref_scale) as f32;
    }
    r2c.process_with_scratch(&mut real_buf, &mut ref_spec, &mut scratch)
        .map_err(|e| format!("Real FFT forward failed: {e:?}"))?;

    real_buf.fill(0.0);
    for (dst, &sample) in real_buf.iter_mut().zip(recorded) {
        *dst = (f64::from(sample) / rec_scale) as f32;
    }
    r2c.process_with_scratch(&mut real_buf, &mut rec_spec, &mut scratch)
        .map_err(|e| format!("Real FFT forward failed: {e:?}"))?;

    // Cross-correlation in frequency domain: conj(X) * Y (in-place into rec_spec).
    for (x, y) in ref_spec.iter().zip(rec_spec.iter_mut()) {
        *y = x.conj() * *y;
    }
    // Enforce exact real symmetry on DC and even Nyquist endpoints before C2R.
    if let Some(dc) = rec_spec.first_mut() {
        dc.im = 0.0;
    }
    if fft_size.is_multiple_of(2)
        && let Some(nyq) = rec_spec.get_mut(fft_size / 2)
    {
        nyq.im = 0.0;
    }

    // Real IFFT into reused `real_buf` to obtain time-domain cross-correlation.
    c2r.process_with_scratch(&mut rec_spec, &mut real_buf, &mut scratch)
        .map_err(|e| format!("Real FFT inverse failed: {e:?}"))?;
    // realfft's inverse transform is intentionally unnormalised. Without
    // this scale factor every normalized correlation is multiplied by N and
    // then clamped to one, making the confidence diagnostics meaningless.
    let inverse_scale = 1.0 / fft_size as f32;
    for value in &mut real_buf {
        *value *= inverse_scale;
    }
    let cross_corr = real_buf;

    let reference_energy: f64 = reference
        .iter()
        .map(|&sample| {
            let scaled = f64::from(sample) / ref_scale;
            scaled * scaled
        })
        .sum();
    let recorded_energy: f64 = recorded
        .iter()
        .map(|&sample| {
            let scaled = f64::from(sample) / rec_scale;
            scaled * scaled
        })
        .sum();
    if reference_energy <= MIN_LAG_ENERGY || recorded_energy <= MIN_LAG_ENERGY {
        return Err("Unable to estimate lag: one signal has no energy".to_string());
    }

    // Normalize each valid lag by the energy in its overlap. This makes the
    // peak a correlation coefficient rather than a record-length-dependent
    // amplitude, and lets us distinguish a real match from a noise maximum.
    // Prefix sums stay in f64: with f32 accumulation, quiet regions (room
    // tails tens of dB below the sweep) contribute sample squares far below
    // the running total's ulp, so the additions are absorbed and the prefix
    // stagnates. The overlap subtraction then reads near-zero energy,
    // inflating the normalized correlation past 1.0 (clamped to exactly
    // 1.000) and false-locking onto silence instead of the true peak.
    let mut reference_prefix = vec![0.0_f64; reference.len() + 1];
    for (index, &sample) in reference.iter().enumerate() {
        let scaled = f64::from(sample) / ref_scale;
        reference_prefix[index + 1] = reference_prefix[index] + scaled * scaled;
    }
    let mut recorded_prefix = vec![0.0_f64; recorded.len() + 1];
    for (index, &sample) in recorded.iter().enumerate() {
        let scaled = f64::from(sample) / rec_scale;
        recorded_prefix[index + 1] = recorded_prefix[index] + scaled * scaled;
    }
    let min_lag = -(reference.len() as isize - 1);
    let max_lag = recorded.len() as isize - 1;
    // Peak candidacy requires most of the shorter signal to overlap. Small
    // overlaps normalize over too little audio: their correlations are
    // noisy (or, before the f64 prefix sums, catastrophically inflated),
    // and the argmax would otherwise lock onto a tail fragment instead of
    // the true alignment. Three quarters keeps legitimate partial locks
    // (truncated takes, small shifts) while excluding tail phantoms, which
    // need small overlaps over quiet audio to inflate.
    let shorter = reference.len().min(recorded.len());
    let min_overlap = (shorter * 3).div_ceil(4).max(1);
    let mut saw_short_overlap = false;
    let mut candidates = Vec::with_capacity(reference.len() + recorded.len() - 1);
    for lag in min_lag..=max_lag {
        let (reference_start, recorded_start, length) = if lag >= 0 {
            let start = lag as usize;
            (0, start, reference.len().min(recorded.len() - start))
        } else {
            let start = lag.unsigned_abs();
            (start, 0, (reference.len() - start).min(recorded.len()))
        };
        if length == 0 {
            continue;
        }
        let ref_energy =
            reference_prefix[reference_start + length] - reference_prefix[reference_start];
        let rec_energy = recorded_prefix[recorded_start + length] - recorded_prefix[recorded_start];
        if ref_energy <= MIN_LAG_ENERGY || rec_energy <= MIN_LAG_ENERGY {
            continue;
        }
        if length < min_overlap {
            saw_short_overlap = true;
            continue;
        }
        let fft_index = if lag >= 0 {
            lag as usize
        } else {
            (fft_size as isize + lag) as usize
        };
        let correlation = cross_corr[fft_index].abs();
        let normalized =
            (f64::from(correlation) / (ref_energy * rec_energy).sqrt()).clamp(0.0, 1.0) as f32;
        candidates.push((lag, normalized, length, correlation));
    }

    let Some(&(lag_samples, normalized_peak, peak_overlap, _)) = candidates.iter().max_by(
        |(_, normalized_a, _, correlation_a), (_, normalized_b, _, correlation_b)| {
            normalized_a
                .total_cmp(normalized_b)
                .then_with(|| correlation_a.total_cmp(correlation_b))
        },
    ) else {
        if saw_short_overlap {
            return Err(format!(
                "Unable to estimate lag: no lock with sufficient overlap (minimum {min_overlap} samples)"
            ));
        }
        return Err("Unable to estimate lag: no overlapping signal energy".to_string());
    };

    // Ignore a small neighbourhood around the main peak when measuring the
    // sidelobe. A broad matched-filter peak should not fail its own quality
    // check merely because adjacent samples are also large.
    let guard = (reference.len().min(recorded.len()) / 64).max(2) as isize;
    let sidelobe = candidates
        .iter()
        .filter(|(candidate_lag, _, overlap, _)| {
            (*candidate_lag - lag_samples).abs() > guard
                && *overlap >= reference.len().min(recorded.len()) / 2
        })
        .map(|(_, value, _, _)| *value)
        .fold(0.0_f32, f32::max);
    let peak_to_sidelobe_db = if sidelobe <= f32::EPSILON {
        f32::INFINITY
    } else {
        20.0 * (normalized_peak / sidelobe).log10()
    };
    let sidelobe_ratio = if normalized_peak > f32::EPSILON {
        (sidelobe / normalized_peak).min(1.0)
    } else {
        1.0
    };
    // A perfect full-overlap match is itself decisive. Short deterministic
    // probes can have sidelobes nearly as large as the main lobe, so applying
    // the sidelobe penalty to an exact unit correlation would reject valid
    // zero-lag inputs purely because there are too few samples to estimate a
    // meaningful sidelobe floor.
    let full_overlap = peak_overlap == reference.len().min(recorded.len());
    let confidence = if full_overlap && normalized_peak >= 0.999 {
        normalized_peak
    } else {
        (normalized_peak * (1.0 - sidelobe_ratio)).clamp(0.0, 1.0)
    };

    if normalized_peak < MIN_NORMALIZED_LAG_PEAK || confidence < MIN_LAG_CONFIDENCE {
        return Err(format!(
            "Unable to estimate lag confidently: normalized peak {:.3}, confidence {:.3}, PSR {:.1} dB, overlap {} samples",
            normalized_peak, confidence, peak_to_sidelobe_db, peak_overlap
        ));
    }

    Ok(LagEstimate {
        lag_samples,
        normalized_peak,
        peak_to_sidelobe_db,
        confidence,
    })
}

/// In-module lag entry point carrying the confidence diagnostics.
/// [`estimate_lag_with_confidence`] is the public equivalent.
#[allow(dead_code)]
pub(super) fn estimate_lag(reference: &[f32], recorded: &[f32]) -> Result<LagEstimate, String> {
    estimate_lag_with_confidence(reference, recorded)
}

pub(super) fn estimate_rt60_broadband(impulse: &[f32], sample_rate: f32) -> Option<Rt60Fit> {
    if impulse.is_empty() || sample_rate <= 0.0 {
        return None;
    }

    let trimmed = trim_impulse_to_noise_floor(impulse, sample_rate);
    let decay = compute_schroeder_decay(trimmed);
    let decay_db: Vec<f32> = decay
        .iter()
        .map(|value| 10.0 * value.max(1e-12).log10())
        .collect();

    fit_rt60_decay(&decay_db, sample_rate, -5.0, -35.0, Rt60FitMethod::T30)
        .or_else(|| fit_rt60_decay(&decay_db, sample_rate, -5.0, -25.0, Rt60FitMethod::T20))
}

/// Estimate per-bin noise floor in dB from a silence window.
///
/// Takes the pre-silence samples captured before the sweep starts,
/// windows the FFT the same way the sweep analysis does, and returns
/// one dB value per positive-frequency bin (including DC and Nyquist,
/// i.e. `fft_size / 2 + 1` values). Result is reference-to-full-scale
/// (i.e., a silence bin at 0.001 linear amplitude maps to -60 dB).
///
/// The FFT size is taken as `silence.len().next_power_of_two()` so
/// the bin grid matches [`deconvolve_sweep`] when the silence window
/// is the same length as the sweep.
///
/// A Hann window is applied before the FFT to reduce spectral
/// leakage that would otherwise push DC noise into every other bin
/// and make bass SNR look healthier than it is.
///
/// Fewer than 2 samples cannot support a Hann window (division by
/// `n - 1`); an empty vector is returned in that case.
pub fn estimate_noise_floor_db_from_silence(silence: &[f32], _sample_rate: u32) -> Vec<f32> {
    if silence.len() < 2 {
        return Vec::new();
    }
    let n = silence.len();
    let fft_size = n.next_power_of_two();
    let spectrum_size = fft_size / 2 + 1;

    // Hann-window the silence before real FFT.
    let mut real_buf = vec![0.0_f32; fft_size];
    let denom = (n - 1) as f32;
    for (k, &s) in silence.iter().enumerate() {
        let w = 0.5 * (1.0 - (2.0 * std::f32::consts::PI * k as f32 / denom).cos());
        real_buf[k] = s * w;
    }

    let r2c = plan_real_fft_forward(fft_size);
    let mut spectrum = vec![Complex::new(0.0_f32, 0.0_f32); spectrum_size];
    let mut scratch = vec![Complex::new(0.0_f32, 0.0_f32); r2c.get_scratch_len()];
    if r2c
        .process_with_scratch(&mut real_buf, &mut spectrum, &mut scratch)
        .is_err()
    {
        return Vec::new();
    }

    // Windowed amplitude normalisation for a real sinusoid on a bin
    // centre. The FFT of `sin(2π·m·k/N)` has magnitude `N/2` at bin
    // `m`, and Hann windowing multiplies that by its coherent gain
    // of `0.5` — so the windowed peak is `N/4`. Multiply by `4/N` to
    // recover the underlying sinusoid amplitude (and let
    // `20·log10(mag)` match the tone's dBFS). DC and Nyquist are
    // one-sided bins with no negative-frequency image to fold in, so
    // they use `2/N` instead.
    spectrum
        .into_iter()
        .enumerate()
        .map(|(bin, c)| {
            let one_sided = bin == 0 || (fft_size.is_multiple_of(2) && bin == fft_size / 2);
            let norm = if one_sided {
                2.0 / n as f32
            } else {
                4.0 / n as f32
            };
            let mag = c.norm() * norm;
            if mag > 1e-20 {
                20.0 * mag.log10()
            } else {
                -400.0 // effectively "nothing"; avoids -inf leaking downstream
            }
        })
        .collect()
}
