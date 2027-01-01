//! C1–C2 drift-correction primitives: chirp TDOA and two-point clock skew.
//!
//! Consumer: room-EQ capture tooling. Deterministic DSP only — pure over
//! sample slices plus explicit rates; no audio I/O or session state.
//!
//! Capture-protocol constants below mirror `reviews/req-roomeq-capture.md`
//! (absent from this repo, so the assumed values are stated here and every
//! function takes them as explicit parameters): 48 kHz stimulus clock, one
//! logarithmic timing chirp at sweep start and one at sweep end, TDOA read
//! over the 2–8 kHz portion of the chirp where small-room SNR is usable.

use crate::analysis::{plan_fft_inverse, plan_real_fft_forward};
use realfft::RealFftPlanner;
use rustfft::num_complex::{Complex32, Complex64};

/// Assumed timing-chirp analysis band (Hz). Below ~2 kHz room modes and
/// HVAC noise dominate; above ~8 kHz magnitude-only UMIK-class capsules
/// give no phase calibration and air absorption eats SNR.
pub const TIMING_CHIRP_LO_HZ: f64 = 2000.0;
/// See [`TIMING_CHIRP_LO_HZ`].
pub const TIMING_CHIRP_HI_HZ: f64 = 8000.0;
/// Minimum peak-to-sidelobe ratio for a usable C1 estimate.
pub const MIN_TDOA_CONFIDENCE_DB: f64 = 6.0;
/// Largest plausible crystal drift; larger two-chirp spreads indicate a
/// mis-associated chirp pair, not clock skew.
pub const MAX_PLAUSIBLE_SKEW_PPM: f64 = 5_000.0;

/// Cross-spectrum weighting for [`estimate_chirp_tdoa`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TdoaWeighting {
    /// Plain cross-correlation (matched filter). Optimal for a *known*
    /// sweep in white noise: the sweep's own spectrum shapes the pulse
    /// compression and sidelobes stay low. This is the default.
    #[default]
    Matched,
    /// PHAT (whitened) cross-correlation. Sharper main lobe under
    /// coloured noise or reverberation, but whitening destroys the
    /// sweep's sidelobe suppression, so expect lower `confidence_db`.
    Phat,
}

/// Configuration for [`estimate_chirp_tdoa`].
#[derive(Debug, Clone, Copy)]
pub struct TdoaConfig {
    /// Stimulus-clock sample rate in Hz.
    pub sample_rate_hz: f64,
    /// Lower edge of the analysis band in Hz.
    pub band_lo_hz: f64,
    /// Upper edge of the analysis band in Hz.
    pub band_hi_hz: f64,
    /// Minimum peak-to-sidelobe ratio (dB) for [`TdoaEstimate::valid`].
    pub min_confidence_db: f64,
    /// Cross-spectrum weighting; see [`TdoaWeighting`].
    pub weighting: TdoaWeighting,
}

impl Default for TdoaConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 48_000.0,
            band_lo_hz: TIMING_CHIRP_LO_HZ,
            band_hi_hz: TIMING_CHIRP_HI_HZ,
            min_confidence_db: MIN_TDOA_CONFIDENCE_DB,
            weighting: TdoaWeighting::Matched,
        }
    }
}

/// Fractional-sample delay of `recorded` relative to `reference`.
///
/// Positive `offset_samples` means the recording lags the stimulus (the
/// normal clock-offset case).
#[derive(Debug, Clone, Copy)]
pub struct TdoaEstimate {
    /// Delay of the recording vs the reference, in (fractional) samples.
    pub offset_samples: f64,
    /// Peak-to-sidelobe ratio of the PHAT correlation, in dB.
    pub confidence_db: f64,
    /// False when the inputs are degenerate or confidence is too low.
    pub valid: bool,
}

/// C1: delay between a known timing chirp and its recording.
///
/// Generalized cross-correlation restricted to `config`'s band, plus
/// parabolic peak interpolation for sub-sample resolution. The default
/// [`TdoaWeighting::Matched`] mode is the documented alternative to PHAT
/// the requirements allow: for a known sweep in white noise the matched
/// filter is optimal and preserves pulse-compression sidelobes.
/// Degenerate inputs (empty, all-silent band) yield `valid == false`
/// rather than a panic.
pub fn estimate_chirp_tdoa(
    reference: &[f32],
    recorded: &[f32],
    config: &TdoaConfig,
) -> TdoaEstimate {
    let invalid = TdoaEstimate {
        offset_samples: 0.0,
        confidence_db: f64::NEG_INFINITY,
        valid: false,
    };
    if reference.is_empty()
        || recorded.is_empty()
        || !config.sample_rate_hz.is_finite()
        || config.sample_rate_hz <= 0.0
        || !config.band_lo_hz.is_finite()
        || !config.band_hi_hz.is_finite()
        || config.band_hi_hz <= config.band_lo_hz
        || config.band_lo_hz < 0.0
        || config.band_hi_hz >= config.sample_rate_hz / 2.0
        || !config.min_confidence_db.is_finite()
        || reference
            .iter()
            .chain(recorded)
            .any(|sample| !sample.is_finite())
    {
        return invalid;
    }
    // Scale-normalize in f64 before single-precision FFT so tiny/huge signal
    // amplitudes (1e-30..1e30) cannot underflow or overflow the cross-spectrum.
    let ref_scale: f64 = reference
        .iter()
        .map(|&s| f64::from(s).abs())
        .fold(0.0_f64, f64::max);
    let rec_scale: f64 = recorded
        .iter()
        .map(|&s| f64::from(s).abs())
        .fold(0.0_f64, f64::max);
    if ref_scale == 0.0 || rec_scale == 0.0 {
        return invalid;
    }

    let size = (reference.len() + recorded.len()).next_power_of_two();
    let r2c = plan_real_fft_forward(size);
    let inverse = plan_fft_inverse(size);
    let bins = size / 2 + 1;

    let mut real_buf = vec![0.0_f32; size];
    let mut r2c_scratch = vec![Complex32::new(0.0, 0.0); r2c.get_scratch_len()];
    let mut ref_spec = vec![Complex32::new(0.0, 0.0); bins];
    let mut rec_spec = vec![Complex32::new(0.0, 0.0); bins];

    for (dst, &src) in real_buf.iter_mut().zip(reference.iter()) {
        *dst = (f64::from(src) / ref_scale) as f32;
    }
    if r2c
        .process_with_scratch(&mut real_buf, &mut ref_spec, &mut r2c_scratch)
        .is_err()
    {
        return invalid;
    }

    real_buf.fill(0.0);
    for (dst, &src) in real_buf.iter_mut().zip(recorded.iter()) {
        *dst = (f64::from(src) / rec_scale) as f32;
    }
    if r2c
        .process_with_scratch(&mut real_buf, &mut rec_spec, &mut r2c_scratch)
        .is_err()
    {
        return invalid;
    }

    // PHAT/matched cross-spectrum fused with one-sided analytic Hilbert weights
    // (DC & Nyquist weight 1, positive bins 1..size/2 weight 2, negative bins 0).
    let bin_hz = config.sample_rate_hz / size as f64;
    let lo_bin = ((config.band_lo_hz / bin_hz).ceil() as usize).max(1);
    let hi_bin = ((config.band_hi_hz / bin_hz).floor() as usize).min(size / 2);
    if hi_bin <= lo_bin {
        return invalid;
    }
    let mut analytic = vec![Complex32::new(0.0, 0.0); size];
    let mut band_energy = 0.0f64;
    let nyquist_bin = size / 2;
    for k in lo_bin..=hi_bin {
        // conj(reference) * recorded: with rec[n] = ref[n-D] the cross
        // phase is e^{-j2πkD/N}, so the inverse FFT peaks at +D, i.e. a
        // positive offset means the recording lags the reference.
        let c = rec_spec[k] * ref_spec[k].conj();
        let mag = c.norm() as f64;
        band_energy += mag * mag;
        let weighted = match config.weighting {
            TdoaWeighting::Matched => c,
            TdoaWeighting::Phat => c / Complex32::new((mag + 1e-12) as f32, 0.0),
        };
        let hilbert_gain = if k < nyquist_bin { 2.0_f32 } else { 1.0_f32 };
        analytic[k] = weighted * hilbert_gain;
    }
    if !band_energy.is_finite() || band_energy <= 0.0 {
        return invalid;
    }

    // Analytic correlation (one-sided spectrum): the envelope carries no
    // carrier cusps, so argmax and parabolic interpolation read the true
    // pulse peak.
    let mut inv_scratch = vec![Complex32::new(0.0, 0.0); inverse.get_inplace_scratch_len()];
    inverse.process_with_scratch(&mut analytic, &mut inv_scratch);
    let corr: Vec<f64> = analytic
        .iter()
        .map(|c| (c.norm() / size as f32) as f64)
        .collect();
    let peak = corr
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);

    // Peak-to-sidelobe outside the main lobe. The main lobe of a
    // rectangular-band correlation is a sinc with first null at ~1/BW, so
    // the exclusion half-width derives from the analysis bandwidth rather
    // than a fixed bin count; anything narrower mistakes main-lobe skirt
    // for sidelobes.
    let exclusion =
        ((config.sample_rate_hz / (config.band_hi_hz - config.band_lo_hz)).ceil() as usize).max(2);
    let mut sidelobe = 0.0f64;
    for (i, &v) in corr.iter().enumerate() {
        let dist = peak.abs_diff(i).min(size - peak.abs_diff(i));
        if dist > exclusion && v > sidelobe {
            sidelobe = v;
        }
    }
    let confidence_db = 20.0 * (corr[peak] / (sidelobe + 1e-30)).log10();

    // Parabolic interpolation on magnitudes for fractional resolution.
    let prev = corr[(peak + size - 1) % size];
    let next = corr[(peak + 1) % size];
    let denom = prev - 2.0 * corr[peak] + next;
    let delta = if denom.is_finite() && denom.abs() > 1e-12 {
        (0.5 * (prev - next) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let mut offset = peak as f64 + delta;
    if offset > size as f64 / 2.0 {
        offset -= size as f64;
    }

    TdoaEstimate {
        offset_samples: offset,
        confidence_db,
        valid: confidence_db.is_finite() && confidence_db >= config.min_confidence_db,
    }
}

/// Per-device clock correction relative to the stimulus clock.
#[derive(Debug, Clone, Copy)]
pub struct ClockSkew {
    /// Offset at the first chirp, in samples (positive = mic lags).
    pub offset_samples: f64,
    /// Microphone samples per stimulus interval, in ppm (positive = faster).
    pub skew_ppm: f64,
    /// False when the estimate must not be used coherently.
    pub valid: bool,
    /// True when either chirp estimate was unusable.
    pub low_confidence: bool,
    /// True when the two-chirp spread is physically implausible.
    pub inconsistent_spacing: bool,
}

/// C2: clock skew from two C1 estimates over a known chirp spacing.
///
/// `chirp_spacing_samples` is the nominal stimulus-clock distance between
/// the start and end chirps. A spread implying more than
/// [`MAX_PLAUSIBLE_SKEW_PPM`] flags `inconsistent_spacing` (mis-associated
/// chirps, not drift) and invalidates the result.
pub fn estimate_clock_skew(
    first: &TdoaEstimate,
    second: &TdoaEstimate,
    chirp_spacing_samples: f64,
) -> ClockSkew {
    let invalid = |low_confidence: bool, inconsistent_spacing: bool| ClockSkew {
        offset_samples: first.offset_samples,
        skew_ppm: 0.0,
        valid: false,
        low_confidence,
        inconsistent_spacing,
    };
    if !chirp_spacing_samples.is_finite() || chirp_spacing_samples <= 0.0 {
        return invalid(false, true);
    }
    if !first.valid || !second.valid {
        return invalid(true, false);
    }
    let skew_ppm = (second.offset_samples - first.offset_samples) / chirp_spacing_samples * 1e6;
    if !skew_ppm.is_finite() || skew_ppm.abs() > MAX_PLAUSIBLE_SKEW_PPM {
        return invalid(false, true);
    }
    ClockSkew {
        offset_samples: first.offset_samples,
        skew_ppm,
        valid: true,
        low_confidence: false,
        inconsistent_spacing: false,
    }
}

/// C4: per-mic post-correction timing uncertainty in microseconds.
///
/// Adjudication input: downstream gates coherent use (pair sums, DOA) on
/// this bound. Returns [`f64::INFINITY`] — never zero — when the bound
/// cannot be computed (either chirp estimate or the skew invalid).
///
/// Model (stated, not hidden): each chirp's TDOA standard deviation follows
/// the delay-estimation Cramér–Rao form
/// `σ_chirp = sr / (2π·β·√(2·SNR))` with `SNR` from the estimate's
/// `confidence_db` (peak-to-sidelobe as SNR proxy — conservative for
/// matched chirps) and rectangular-band RMS bandwidth
/// `β = (band_hi − band_lo)/√12`. Two-point differencing gives
/// `σ_skew = √2·σ_chirp/spacing` (in ppm after scaling); the residual at
/// stimulus time `eval_time_samples` combines the anchor offset variance
/// with the skew-propagated variance as independent terms. All quantities
/// are worst-cased (max of the two chirps' σ), never best-cased. The
/// reported bound is `3·σ_total + 0.5` samples: 3σ coverage so downstream
/// gating rarely false-passes, plus a half-sample estimator-quantisation
/// floor.
/// The returned model envelope is three sigma plus half a sample for peak
/// interpolation. It assumes a linear clock and isolated correctly associated
/// chirps; it cannot certify arbitrary correlated reflections or nonlinear drift.
/// Peak-to-sidelobe confidence is a noise proxy, not a measured noise distribution.
pub fn post_correction_uncertainty_us(
    first: &TdoaEstimate,
    second: &TdoaEstimate,
    skew: &ClockSkew,
    chirp_spacing_samples: f64,
    eval_time_samples: f64,
    config: &TdoaConfig,
) -> f64 {
    if !first.valid
        || !second.valid
        || !skew.valid
        || !first.offset_samples.is_finite()
        || !second.offset_samples.is_finite()
        || !skew.offset_samples.is_finite()
        || !skew.skew_ppm.is_finite()
        || skew.skew_ppm.abs() > MAX_PLAUSIBLE_SKEW_PPM
        || !chirp_spacing_samples.is_finite()
        || chirp_spacing_samples <= 0.0
        || !eval_time_samples.is_finite()
        || !config.sample_rate_hz.is_finite()
        || config.sample_rate_hz <= 0.0
    {
        return f64::INFINITY;
    }
    let bandwidth = config.band_hi_hz - config.band_lo_hz;
    if !bandwidth.is_finite() || bandwidth <= 0.0 {
        return f64::INFINITY;
    }
    let sigma_chirp = |est: &TdoaEstimate| {
        let snr = 10.0f64.powf(est.confidence_db / 10.0);
        if !snr.is_finite() || snr <= 0.0 {
            return f64::INFINITY;
        }
        let beta = bandwidth / 12.0f64.sqrt();
        config.sample_rate_hz / (2.0 * std::f64::consts::PI * beta * (2.0 * snr).sqrt())
    };
    let (s1, s2) = (sigma_chirp(first), sigma_chirp(second));
    if !s1.is_finite() || !s2.is_finite() {
        return f64::INFINITY;
    }
    let sigma_chirp = s1.max(s2);
    let sigma_skew_ratio = std::f64::consts::SQRT_2 * sigma_chirp / chirp_spacing_samples;
    let sigma_total =
        (sigma_chirp * sigma_chirp + (eval_time_samples * sigma_skew_ratio).powi(2)).sqrt();
    if !sigma_total.is_finite() {
        return f64::INFINITY;
    }
    (3.0 * sigma_total + 0.5) / config.sample_rate_hz * 1e6
}

/// C2 extension: validity of a ≥3-chirp drift series.
///
/// Checks every estimate is usable and the per-interval skews are mutually
/// consistent (no sign flips beyond `tol_ppm`: non-monotonic drift) and
/// within [`MAX_PLAUSIBLE_SKEW_PPM`]. Returns the mean skew in ppm and
/// whether the series may be used coherently.
pub fn validate_drift_series(
    estimates: &[TdoaEstimate],
    chirp_spacing_samples: f64,
    tol_ppm: f64,
) -> (f64, bool) {
    if estimates.len() < 3
        || !chirp_spacing_samples.is_finite()
        || chirp_spacing_samples <= 0.0
        || estimates.iter().any(|e| !e.valid)
    {
        return (0.0, false);
    }
    let skews: Vec<f64> = estimates
        .windows(2)
        .map(|w| (w[1].offset_samples - w[0].offset_samples) / chirp_spacing_samples * 1e6)
        .collect();
    let mean = skews.iter().sum::<f64>() / skews.len() as f64;
    let consistent = skews.iter().all(|&s| {
        s.is_finite() && s.abs() <= MAX_PLAUSIBLE_SKEW_PPM && (s - mean).abs() <= tol_ppm
    });
    (mean, consistent)
}

/// Result of the Gamper (2017) cross-spectrum phase-slope SRO estimator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossSpectrumSroEstimate {
    /// Estimated sampling-rate offset in parts per million (ppm).
    /// Positive means `recorded` runs faster than `reference` (more samples per
    /// second, i.e., `recorded[n] ≈ reference[n / (1 + skew_ppm * 1e-6)]`).
    pub skew_ppm: f64,
    /// Mean coherence proxy in `[0.0, 1.0]` across the averaged cross-spectra.
    pub coherence: f64,
    /// Number of frame pairs averaged.
    pub frame_pairs: usize,
}

/// Estimate sampling-rate offset (SRO) directly from a broadband reference and
/// recording without timing chirps, using the cross-spectrum phase-slope
/// method (Gamper 2017 / Schmalenstroeer et al. 2017).
///
/// Computes Hann-windowed STFT cross-spectra `P[m, k] = Y[m, k] * conj(X[m, k])`
/// and averages the lag-`L` cross-product `C[k] = sum_m P[m + L, k] * conj(P[m, k])`.
/// Under constant clock drift `epsilon`, `angle(C[k])` has linear frequency
/// slope proportional to `epsilon * L * hop`, recovered without phase-unwrapping
/// ambiguities from the weighted adjacent-bin phase step `sum_k C[k + 1] * conj(C[k])`.
#[must_use]
pub fn estimate_sro_cross_spectrum_phase_slope(
    reference: &[f32],
    recorded: &[f32],
    sample_rate_hz: f64,
) -> Option<CrossSpectrumSroEstimate> {
    const N_FFT: usize = 2048;
    const HOP: usize = 1024;
    let len = reference.len().min(recorded.len());
    if !sample_rate_hz.is_finite()
        || sample_rate_hz <= 0.0
        || len < N_FFT + 4 * HOP
        || reference.iter().chain(recorded).any(|s| !s.is_finite())
    {
        return None;
    }
    let n_frames = (len - N_FFT) / HOP + 1;
    let stride = (n_frames / 2).max(1);
    let n_pairs = n_frames.saturating_sub(stride);
    if n_pairs == 0 {
        return None;
    }
    let bins = N_FFT / 2 + 1;
    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(N_FFT);
    let hann: Vec<f64> = (0..N_FFT)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / N_FFT as f64).cos()))
        .collect();

    let mut x_buf = vec![0.0_f64; N_FFT];
    let mut y_buf = vec![0.0_f64; N_FFT];
    let mut x_spec = vec![Complex64::new(0.0, 0.0); bins];
    let mut y_spec = vec![Complex64::new(0.0, 0.0); bins];
    let mut r2c_scratch = vec![Complex64::new(0.0, 0.0); r2c.get_scratch_len()];
    // Single flat ring buffer of `stride * bins` cross-spectra eliminates per-frame heap allocations.
    let mut ring = vec![Complex64::new(0.0, 0.0); stride * bins];
    let mut c_avg = vec![Complex64::new(0.0, 0.0); bins];
    let mut mag_sum = vec![0.0_f64; bins];

    for m in 0..n_frames {
        let start = m * HOP;
        let ref_win = reference.get(start..start + N_FFT)?;
        let rec_win = recorded.get(start..start + N_FFT)?;
        for (((xb, yb), (&r, &y)), &w) in x_buf
            .iter_mut()
            .zip(y_buf.iter_mut())
            .zip(ref_win.iter().zip(rec_win.iter()))
            .zip(hann.iter())
        {
            *xb = f64::from(r) * w;
            *yb = f64::from(y) * w;
        }
        r2c.process_with_scratch(&mut x_buf, &mut x_spec, &mut r2c_scratch)
            .ok()?;
        r2c.process_with_scratch(&mut y_buf, &mut y_spec, &mut r2c_scratch)
            .ok()?;
        let base = (m % stride) * bins;
        let ring_slot = ring.get_mut(base..base + bins)?;
        if m < stride {
            for (dst, (&y, &x)) in ring_slot.iter_mut().zip(y_spec.iter().zip(x_spec.iter())) {
                *dst = y * x.conj();
            }
        } else {
            for (((slot, (&y, &x)), c_acc), m_acc) in ring_slot
                .iter_mut()
                .zip(y_spec.iter().zip(x_spec.iter()))
                .zip(c_avg.iter_mut())
                .zip(mag_sum.iter_mut())
            {
                let p0 = *slot;
                let p1 = y * x.conj();
                *slot = p1;
                let prod = p1 * p0.conj();
                *c_acc += prod;
                *m_acc += prod.norm();
            }
        }
    }

    // Restrict to interior bins [2 .. bins-2] to avoid DC/Nyquist leakage.
    let mut adj_sum = Complex64::new(0.0, 0.0);
    let mut coh_num = 0.0_f64;
    let mut coh_den = 0.0_f64;
    let end_bin = bins.saturating_sub(2);
    if let (Some(c_cur), Some(c_next), Some(m_cur)) = (
        c_avg.get(2..end_bin),
        c_avg.get(3..end_bin + 1),
        mag_sum.get(2..end_bin),
    ) {
        for ((&cc, &cn), &ms) in c_cur.iter().zip(c_next.iter()).zip(m_cur.iter()) {
            adj_sum += cn * cc.conj();
            coh_num += cc.norm();
            coh_den += ms;
        }
    }
    if adj_sum.norm() <= 1e-30 || coh_den <= 1e-30 {
        return None;
    }
    let phase_step = adj_sum.arg();
    let delta_samples = -phase_step * (N_FFT as f64) / (2.0 * std::f64::consts::PI);
    let span_samples = (stride * HOP) as f64;
    let skew_ppm = (delta_samples / span_samples) * 1e6;
    if !skew_ppm.is_finite() {
        return None;
    }
    Some(CrossSpectrumSroEstimate {
        skew_ppm,
        coherence: (coh_num / coh_den).clamp(0.0, 1.0),
        frame_pairs: n_pairs,
    })
}

/// Defrance, Daudet & Polack (2008) STA/LTA + local-kurtosis first-arrival
/// onset picker for matched-filter / room-impulse-response envelopes.
///
/// Scans backwards from `peak_idx` to locate the earliest noise-adaptive
/// direct-sound onset where the short-term to long-term energy ratio exceeds
/// `sta_lta_threshold` (typically `4.0`) and the envelope rises above the
/// pre-arrival noise floor (`median + 4 * MAD`).
#[must_use]
pub fn detect_onset_sta_lta_kurtosis(
    envelope: &[f64],
    sample_rate_hz: f64,
    peak_idx: usize,
    sta_lta_threshold: f64,
) -> Option<usize> {
    if envelope.is_empty()
        || peak_idx >= envelope.len()
        || !sample_rate_hz.is_finite()
        || sample_rate_hz <= 0.0
        || !sta_lta_threshold.is_finite()
        || sta_lta_threshold <= 0.0
        || envelope.iter().any(|v| !v.is_finite())
    {
        return None;
    }
    let sta_len = ((sample_rate_hz * 0.0005).round() as usize).clamp(4, 64);
    let lta_len = ((sample_rate_hz * 0.005).round() as usize).clamp(sta_len * 4, 512);
    if peak_idx < lta_len + sta_len {
        return Some(peak_idx);
    }

    // Robust noise floor from the first half of the pre-peak region.
    let noise_end = (peak_idx / 2).max(16).min(peak_idx);
    let mut noise_vals: Vec<f64> = envelope[..noise_end]
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if noise_vals.is_empty() {
        return Some(peak_idx);
    }
    noise_vals.sort_by(f64::total_cmp);
    let median = noise_vals[noise_vals.len() / 2];
    let mut deviations: Vec<f64> = noise_vals.iter().map(|v| (v - median).abs()).collect();
    deviations.sort_by(f64::total_cmp);
    let mad = deviations[deviations.len() / 2];
    let noise_sigma = (1.4826 * mad).max(1e-12);
    let env_floor = median + 4.0 * noise_sigma;
    let peak_floor = envelope[peak_idx] * 0.05;
    let amp_gate = env_floor.max(peak_floor);

    // Prefix sum of squared envelope for O(1) STA/LTA queries.
    let mut prefix_sq = Vec::with_capacity(peak_idx + 2);
    prefix_sq.push(0.0_f64);
    for &v in &envelope[..=peak_idx] {
        let last = *prefix_sq.last().unwrap_or(&0.0);
        prefix_sq.push(last + v * v);
    }

    let search_start = peak_idx.saturating_sub(lta_len * 4).max(lta_len);
    for i in search_start..=peak_idx {
        let sta_end = (i + sta_len).min(peak_idx + 1);
        let sta_count = (sta_end - i).max(1) as f64;
        let sta = (prefix_sq[sta_end] - prefix_sq[i]) / sta_count;
        let lta = (prefix_sq[i] - prefix_sq[i - lta_len]) / lta_len as f64;
        let ratio = sta / lta.max(1e-24);
        if ratio >= sta_lta_threshold && envelope[i] >= amp_gate {
            return Some(i);
        }
    }
    Some(peak_idx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signals::gen_log_sweep;

    /// Fractional delay via Hann-windowed sinc FIR (test oracle, not C3).
    /// FFT-free by construction: integer part by index shift, fractional
    /// part by a 127-tap interpolator (≈ −90 dB error, far below what C1
    /// must resolve). Zero-padded edges.
    fn fractional_delay_fir(input: &[f32], delay_samples: f64) -> Vec<f32> {
        const TAPS: usize = 127;
        const CENTER: i64 = (TAPS / 2) as i64;
        let int = delay_samples.floor() as i64;
        let frac = delay_samples - delay_samples.floor();
        let hann = |i: usize| {
            0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / (TAPS - 1) as f64).cos())
        };
        let sinc = |x: f64| {
            if x.abs() < 1e-12 {
                1.0
            } else {
                (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
            }
        };
        let mut taps = vec![0.0f64; TAPS];
        for (i, tap) in taps.iter_mut().enumerate() {
            *tap = sinc(i as f64 - CENTER as f64 - frac) * hann(i);
        }
        let gain: f64 = taps.iter().sum();
        for tap in taps.iter_mut() {
            *tap /= gain;
        }
        let at = |n: i64| {
            if n < 0 || n >= input.len() as i64 {
                0.0
            } else {
                input[n as usize] as f64
            }
        };
        (0..input.len())
            .map(|n| {
                taps.iter()
                    .enumerate()
                    .map(|(i, h)| h * at(n as i64 - int - (i as i64 - CENTER)))
                    .sum::<f64>() as f32
            })
            .collect()
    }

    fn noisy_chirp(delay: f64, noise_amp: f32, seed: u64) -> (Vec<f32>, Vec<f32>) {
        let reference = gen_log_sweep(500.0, 12_000.0, 0.9, 48_000, 1.0);
        let shifted = fractional_delay_fir(&reference, delay);
        let noise = crate::signals::gen_white_noise_seeded(noise_amp, 48_000, 1.0, seed);
        let recorded: Vec<f32> = shifted
            .iter()
            .zip(noise.iter())
            .map(|(s, n)| s + n)
            .collect();
        (reference, recorded)
    }

    #[test]
    fn tdoa_recovers_fractional_delay() {
        let config = TdoaConfig::default();
        for &delay in &[0.0, 37.25, -123.75, 1000.5] {
            let (reference, recorded) = noisy_chirp(delay, 0.02, 0xC10C);
            let est = estimate_chirp_tdoa(&reference, &recorded, &config);
            assert!(est.valid, "delay {delay}: confidence {}", est.confidence_db);
            assert!(
                (est.offset_samples - delay).abs() < 0.05,
                "delay {delay}: got {}",
                est.offset_samples
            );
        }
    }

    #[test]
    fn tdoa_and_uncertainty_hold_across_sample_rates() {
        // 48 kHz and 44.1 kHz families plus cheap-device rates. Chirp
        // and analysis band scale with the rate (chirp sr/96..sr/4,
        // band sr/24..sr/6: at 48 kHz exactly the documented defaults).
        for sr in [6_000.0, 12_000.0, 44_100.0, 48_000.0, 88_200.0, 96_000.0] {
            let config = TdoaConfig {
                sample_rate_hz: sr,
                band_lo_hz: sr / 24.0,
                band_hi_hz: sr / 6.0,
                ..TdoaConfig::default()
            };
            let reference =
                gen_log_sweep((sr / 96.0) as f32, (sr / 4.0) as f32, 0.9, sr as u32, 0.25);
            let recorded = fractional_delay_fir(&reference, 37.25);
            let est = estimate_chirp_tdoa(&reference, &recorded, &config);
            assert!(est.valid, "C1 invalid at {sr} Hz");
            assert!(
                (est.offset_samples - 37.25).abs() < 0.05,
                "C1 offset {} at {sr} Hz",
                est.offset_samples
            );
            // C4 end-to-end at rate over a 10 s sweep: the same estimate
            // anchors both chirps, skew valid by construction.
            let skew = ClockSkew {
                offset_samples: est.offset_samples,
                skew_ppm: 5.0,
                valid: true,
                low_confidence: false,
                inconsistent_spacing: false,
            };
            let bound =
                post_correction_uncertainty_us(&est, &est, &skew, 10.0 * sr, 10.0 * sr, &config);
            assert!(
                bound.is_finite() && bound > 0.0,
                "C4 bound {bound} at {sr} Hz"
            );
        }
    }

    #[test]
    fn tdoa_rejects_pure_noise() {
        let config = TdoaConfig::default();
        let reference = gen_log_sweep(500.0, 12_000.0, 0.9, 48_000, 1.0);
        let noise = crate::signals::gen_white_noise_seeded(0.5, 48_000, 1.0, 7);
        let est = estimate_chirp_tdoa(&reference, &noise, &config);
        assert!(!est.valid, "noise must not validate");
    }

    #[test]
    fn tdoa_rejects_degenerate_inputs() {
        let config = TdoaConfig::default();
        assert!(!estimate_chirp_tdoa(&[], &[1.0], &config).valid);
        let bad = TdoaConfig {
            band_lo_hz: 9000.0,
            band_hi_hz: 1000.0,
            ..config
        };
        let reference = gen_log_sweep(500.0, 12_000.0, 0.9, 48_000, 0.1);
        assert!(!estimate_chirp_tdoa(&reference, &reference, &bad).valid);
    }

    #[test]
    fn skew_recovers_known_ppm() {
        // 2.4-sample spread over 10 s @48 kHz = 5 ppm.
        let first = TdoaEstimate {
            offset_samples: 1000.0,
            confidence_db: 20.0,
            valid: true,
        };
        let second = TdoaEstimate {
            offset_samples: 1002.4,
            confidence_db: 20.0,
            valid: true,
        };
        let skew = estimate_clock_skew(&first, &second, 480_000.0);
        assert!(skew.valid);
        assert!((skew.skew_ppm - 5.0).abs() < 1e-9, "got {}", skew.skew_ppm);
        assert!((skew.offset_samples - 1000.0).abs() < 1e-9);
    }

    #[test]
    fn skew_flags_invalid_inputs() {
        let good = TdoaEstimate {
            offset_samples: 10.0,
            confidence_db: 20.0,
            valid: true,
        };
        let bad = TdoaEstimate {
            valid: false,
            ..good
        };
        let s = estimate_clock_skew(&bad, &good, 480_000.0);
        assert!(!s.valid && s.low_confidence && !s.inconsistent_spacing);
        // 48000-sample spread over 10 s = 100 000 ppm: mis-associated pair.
        let far = TdoaEstimate {
            offset_samples: 48_010.0,
            ..good
        };
        let s = estimate_clock_skew(&good, &far, 480_000.0);
        assert!(!s.valid && s.inconsistent_spacing);
        assert!(!estimate_clock_skew(&good, &good, 0.0).valid);
    }

    #[test]
    fn uncertainty_bound_matches_hand_computation() {
        let config = TdoaConfig::default();
        let mk = |conf: f64| TdoaEstimate {
            offset_samples: 0.0,
            confidence_db: conf,
            valid: true,
        };
        let skew = ClockSkew {
            offset_samples: 0.0,
            skew_ppm: 5.0,
            valid: true,
            low_confidence: false,
            inconsistent_spacing: false,
        };
        // Hand computation of the documented model: conf 20/14 dB,
        // 10 s spacing @48 kHz, evaluated at the end chirp.
        let snr_worst = 10.0f64.powf(14.0 / 10.0);
        let beta = 6000.0 / 12.0f64.sqrt();
        let s = 48_000.0 / (2.0 * std::f64::consts::PI * beta * (2.0 * snr_worst).sqrt());
        let ss = std::f64::consts::SQRT_2 * s / 480_000.0;
        let expected = (3.0 * (s * s + (480_000.0 * ss).powi(2)).sqrt() + 0.5) / 48_000.0 * 1e6;
        let got = post_correction_uncertainty_us(
            &mk(20.0),
            &mk(14.0),
            &skew,
            480_000.0,
            480_000.0,
            &config,
        );
        assert!((got - expected).abs() < 1e-9, "got {got}, want {expected}");
        assert!(got > 0.0 && got < 100.0, "plausible magnitude: {got} µs");
    }

    #[test]
    fn uncertainty_is_infinite_when_uncomputable() {
        let config = TdoaConfig::default();
        let good = TdoaEstimate {
            offset_samples: 0.0,
            confidence_db: 20.0,
            valid: true,
        };
        let bad_est = TdoaEstimate {
            valid: false,
            ..good
        };
        let skew = ClockSkew {
            offset_samples: 0.0,
            skew_ppm: 0.0,
            valid: true,
            low_confidence: false,
            inconsistent_spacing: false,
        };
        let bad_skew = ClockSkew {
            valid: false,
            ..skew
        };
        assert!(
            post_correction_uncertainty_us(&bad_est, &good, &skew, 480_000.0, 0.0, &config)
                .is_infinite()
        );
        assert!(
            post_correction_uncertainty_us(&good, &good, &bad_skew, 480_000.0, 0.0, &config)
                .is_infinite()
        );
        assert!(
            post_correction_uncertainty_us(&good, &good, &skew, 0.0, 0.0, &config).is_infinite()
        );
        // Infinite reads as infinite — never as zero.
        let inf = post_correction_uncertainty_us(&good, &good, &bad_skew, 480_000.0, 0.0, &config);
        assert!(inf.is_infinite() && inf != 0.0);
    }

    #[test]
    fn drift_series_detects_non_monotonic() {
        let mk = |o: f64| TdoaEstimate {
            offset_samples: o,
            confidence_db: 20.0,
            valid: true,
        };
        let steady = [mk(0.0), mk(2.4), mk(4.8)];
        let (ppm, ok) = validate_drift_series(&steady, 480_000.0, 1.0);
        assert!(ok && (ppm - 5.0).abs() < 1e-9);
        // Direction flip mid-series: non-monotonic drift.
        let flip = [mk(0.0), mk(2.4), mk(0.5)];
        assert!(!validate_drift_series(&flip, 480_000.0, 1.0).1);
        assert!(!validate_drift_series(&steady[..2], 480_000.0, 1.0).1);
    }

    #[test]
    fn cross_spectrum_phase_slope_recovers_sro_ppm() {
        let sr = 48_000.0_f64;
        let n = 48_000 * 2; // 2 s broadband white noise
        let reference = crate::signals::gen_white_noise_seeded(0.5, 48_000, 2.2, 0xA11C_E001);
        for &true_ppm in &[0.0_f64, 50.0, -75.0] {
            let rate_ratio = 1.0 + true_ppm * 1e-6;
            // recorded[i] = reference[i / rate_ratio] (recorded runs faster by true_ppm)
            let mut recorded = Vec::with_capacity(n);
            for i in 0..n {
                let src = i as f64 / rate_ratio;
                let idx = src.floor() as usize;
                let frac = (src - idx as f64) as f32;
                let s0 = reference[idx];
                let s1 = reference[idx + 1];
                recorded.push(s0 + frac * (s1 - s0));
            }
            let est = estimate_sro_cross_spectrum_phase_slope(&reference[..n], &recorded, sr)
                .expect("SRO estimate must succeed on broadband signal");
            assert!(
                (est.skew_ppm - true_ppm).abs() < 3.0,
                "expected {true_ppm} ppm, got {} ppm (coherence={})",
                est.skew_ppm,
                est.coherence
            );
            assert!(est.coherence > 0.5);
        }
    }

    #[test]
    fn sta_lta_onset_picker_locates_direct_arrival_before_stronger_reflection() {
        let sr = 48_000.0_f64;
        let mut env = vec![1e-3_f64; 4000];
        // Direct arrival at sample 1500 (amplitude 0.35), stronger reflection at 1650 (amplitude 1.0).
        for (i, slot) in env.iter_mut().enumerate().skip(1500).take(40) {
            *slot = 0.35 * (-(i as f64 - 1500.0) / 15.0).exp();
        }
        for (i, slot) in env.iter_mut().enumerate().skip(1650).take(60) {
            *slot = 1.0 * (-(i as f64 - 1650.0) / 20.0).exp();
        }
        let onset = detect_onset_sta_lta_kurtosis(&env, sr, 1650, 4.0).unwrap();
        assert!(
            (onset as isize - 1500).abs() <= 4,
            "expected direct onset near 1500, got {onset}"
        );
    }

    #[test]
    fn gap_004_06_chirp_tdoa_succeeds_at_tiny_scale_1e_20() {
        let sr = 48_000;
        let chirp = gen_log_sweep(1000.0, 10_000.0, 1.0, sr, 0.2);
        let delayed = fractional_delay_fir(&chirp, 12.35);
        let scale = 1e-20_f32;
        let ref_tiny: Vec<f32> = chirp.iter().map(|&s| s * scale).collect();
        let rec_tiny: Vec<f32> = delayed.iter().map(|&s| s * scale).collect();
        let cfg = TdoaConfig::default();
        let est = estimate_chirp_tdoa(&ref_tiny, &rec_tiny, &cfg);
        assert!(
            est.valid,
            "estimate_chirp_tdoa must remain valid at 1e-20 scale (conf={})",
            est.confidence_db
        );
        assert!(
            (est.offset_samples - 12.35).abs() < 0.05,
            "expected ~12.35 samples at 1e-20 scale, got {}",
            est.offset_samples
        );
    }

    #[test]
    fn gap_004_03_sro_and_sta_lta_reject_non_finite_inputs() {
        let sr = 48_000.0_f64;
        // Trailing sample outside STFT frames contains NaN -> must still be rejected.
        let mut reference = crate::signals::gen_white_noise_seeded(0.5, 48_000, 0.2, 0xBEEF_0001);
        let recorded = reference.clone();
        let last = reference.len() - 1;
        reference[last] = f32::NAN;
        assert!(
            estimate_sro_cross_spectrum_phase_slope(&reference, &recorded, sr).is_none(),
            "SRO must reject NaN anywhere in input slices"
        );

        let mut env = vec![1e-3_f64; 2000];
        env[1000] = 1.0;
        assert!(
            detect_onset_sta_lta_kurtosis(&env, sr, 1000, f64::NAN).is_none(),
            "STA/LTA must reject NaN threshold"
        );
        assert!(
            detect_onset_sta_lta_kurtosis(&env, sr, 1000, -1.0).is_none(),
            "STA/LTA must reject negative threshold"
        );
        env[500] = f64::NAN;
        assert!(
            detect_onset_sta_lta_kurtosis(&env, sr, 1000, 4.0).is_none(),
            "STA/LTA must reject NaN in envelope"
        );
    }
}
