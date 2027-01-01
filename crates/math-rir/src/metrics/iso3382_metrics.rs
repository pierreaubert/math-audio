use rayon::prelude::*;

use crate::bands::{BandAnalysisContext, BandWidth};
use crate::config::SsirConfig;
use crate::detection::find_direct_sound_toa;

use super::{DecayCurve, DecayWorkspace};
use crate::bands::BandpassWorkspace;

/// ISO 3382 single-band acoustic metrics for one RIR.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Iso3382Metrics {
    /// Early decay time — Schroeder slope over `0 → −10 dB`, extrapolated
    /// to a 60 dB drop. In seconds.
    pub edt_s: f64,
    /// T20 reverberation time (`−5 → −25 dB`, extrapolated to 60 dB). Seconds.
    pub t20_s: f64,
    /// T30 reverberation time (`−5 → −35 dB`, extrapolated to 60 dB). Seconds.
    pub t30_s: f64,
    /// Clarity at 50 ms (in dB). Higher = more speech-intelligibility-friendly.
    pub c50_db: f64,
    /// Clarity at 80 ms (in dB). Standard music clarity parameter.
    pub c80_db: f64,
    /// Definition: ratio of early (≤ 50 ms) to total energy. Dimensionless.
    pub d50: f64,
    /// Centre time (seconds). The temporal centre of gravity of `h²`.
    pub ts_s: f64,
    /// R² of the EDT linear fit (0..1). `< 0.9` is a quality warning.
    pub edt_r2: f64,
    /// R² of the T20 linear fit.
    pub t20_r2: f64,
    /// R² of the T30 linear fit.
    pub t30_r2: f64,
}

/// Compact verdict for one ISO 3382 band, avoiding a caller-side collection
/// of NaN checks and fit thresholds.
#[derive(Debug, Clone, PartialEq)]
pub struct Iso3382QualityVerdict {
    /// True only when all decay fits and scalar energy metrics are usable.
    pub usable: bool,
    /// Whether EDT, T20, and T30 all meet the r² acceptance threshold.
    pub decay_fits_valid: bool,
    /// Number of finite scalar metrics out of the ten reported fields.
    pub finite_metric_count: usize,
    /// Human-readable reasons for an unusable result.
    pub issues: Vec<String>,
}

impl Iso3382Metrics {
    /// Returns `true` if every fitted decay region had `r² ≥ 0.95` —
    /// the conventional ISO 3382-1 acceptance threshold.
    pub fn fit_is_valid(&self) -> bool {
        self.edt_r2 >= 0.95 && self.t20_r2 >= 0.95 && self.t30_r2 >= 0.95
    }

    /// Aggregate the NaN sentinel and decay-fit checks into one verdict.
    pub fn quality_verdict(&self) -> Iso3382QualityVerdict {
        let values = [
            self.edt_s,
            self.t20_s,
            self.t30_s,
            self.c50_db,
            self.c80_db,
            self.d50,
            self.ts_s,
            self.edt_r2,
            self.t20_r2,
            self.t30_r2,
        ];
        let finite_metric_count = values.iter().filter(|value| value.is_finite()).count();
        let decay_fits_valid = self.fit_is_valid();
        let mut issues = Vec::new();
        if !decay_fits_valid {
            issues.push("one or more decay fits have invalid or insufficient r²".to_string());
        }
        if finite_metric_count != values.len() {
            issues.push(format!(
                "{} of {} ISO 3382 metrics are non-finite",
                values.len() - finite_metric_count,
                values.len()
            ));
        }
        Iso3382QualityVerdict {
            usable: issues.is_empty(),
            decay_fits_valid,
            finite_metric_count,
            issues,
        }
    }
}

pub(super) const EMPTY_METRICS: Iso3382Metrics = Iso3382Metrics {
    edt_s: f64::NAN,
    t20_s: f64::NAN,
    t30_s: f64::NAN,
    c50_db: f64::NAN,
    c80_db: f64::NAN,
    d50: f64::NAN,
    ts_s: f64::NAN,
    edt_r2: 0.0,
    t20_r2: 0.0,
    t30_r2: 0.0,
};

/// Internal helper: compute the clarity / definition / centre-time values and
/// fit the Schroeder decay curve that is already available.
fn compute_iso3382_metrics(
    rir: &[f32],
    sample_rate: f64,
    decay_ws: &mut DecayWorkspace,
) -> Iso3382Metrics {
    if !crate::is_valid_rir(rir, sample_rate) {
        return EMPTY_METRICS;
    }

    // Anchor t = 0 at the direct sound. If we cannot find one (silent or
    // sub-noise RIR), fall back to sample 0.
    let cfg = SsirConfig::new(sample_rate);
    let start = find_direct_sound_toa(rir, &cfg).unwrap_or(0);
    if start >= rir.len() {
        return EMPTY_METRICS;
    }

    // Schroeder decay -> Lundeby noise cutoff, EDT / T20 / T30.
    let curve = decay_ws.compute(rir, sample_rate, start, None);
    let end = if curve.noise_cutoff_sample > start {
        curve.noise_cutoff_sample.min(rir.len())
    } else {
        rir.len()
    };
    let (edt_s, edt_r2) = match curve.fit_db_range(0.0, -10.0) {
        Some((slope, _, r2)) if slope < 0.0 => (-60.0 / slope, r2),
        _ => (f64::NAN, 0.0),
    };
    let (t20_s, t20_r2) = match curve.fit_db_range(-5.0, -25.0) {
        Some((slope, _, r2)) if slope < 0.0 => (-60.0 / slope, r2),
        _ => (f64::NAN, 0.0),
    };
    let (t30_s, t30_r2) = match curve.fit_db_range(-5.0, -35.0) {
        Some((slope, _, r2)) if slope < 0.0 => (-60.0 / slope, r2),
        _ => (f64::NAN, 0.0),
    };

    // C50 / C80 / D50 / Ts: integrate h^2 from `start` up to the Lundeby noise cutoff `end`.
    let ms = sample_rate / 1000.0;
    let i50 = (start + (50.0 * ms) as usize).min(end);
    let i80 = (start + (80.0 * ms) as usize).min(end);

    let mut e_total = 0.0_f64;
    let mut e_50 = 0.0_f64;
    let mut e_80 = 0.0_f64;
    let mut ts_num = 0.0_f64;
    let dt = 1.0 / sample_rate;
    for (i, &s) in rir[start..end].iter().enumerate() {
        let v = f64::from(s);
        let e = v * v;
        e_total += e;
        let abs_i = start + i;
        if abs_i < i50 {
            e_50 += e;
        }
        if abs_i < i80 {
            e_80 += e;
        }
        ts_num += (i as f64 * dt) * e;
    }

    let (c50_db, c80_db, d50, ts_s) = if e_total > 0.0 && e_total.is_finite() {
        let e_late_50 = (e_total - e_50).max(f64::MIN_POSITIVE);
        let e_late_80 = (e_total - e_80).max(f64::MIN_POSITIVE);
        let c50 = 10.0 * (e_50.max(f64::MIN_POSITIVE) / e_late_50).log10();
        let c80 = 10.0 * (e_80.max(f64::MIN_POSITIVE) / e_late_80).log10();
        let d50 = (e_50 / e_total).clamp(0.0, 1.0);
        let ts = ts_num / e_total;
        (c50, c80, d50, ts)
    } else {
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
    };

    Iso3382Metrics {
        edt_s,
        t20_s,
        t30_s,
        c50_db,
        c80_db,
        d50,
        ts_s,
        edt_r2,
        t20_r2,
        t30_r2,
    }
}

/// Compute ISO 3382 single-band metrics on a broadband RIR while reusing
/// the scratch buffers and coefficient cache in `ctx`.
///
/// The broadband path uses the [`BandpassWorkspace`] with pass-through defaults
/// so the full-band signal is analysed unchanged; only the
/// [`DecayWorkspace`] is used for the Schroeder backward integration.
pub fn analyze_iso3382_with_workspace(
    rir: &[f32],
    sample_rate: f64,
    ctx: &mut BandAnalysisContext,
) -> Iso3382Metrics {
    if !crate::is_valid_rir(rir, sample_rate) {
        return EMPTY_METRICS;
    }
    // Pass-through defaults: order == 0 returns the input unchanged.
    let filtered = ctx.bp.process(rir, 0.0, BandWidth::Octave, sample_rate, 0);
    compute_iso3382_metrics(filtered, sample_rate, &mut ctx.decay)
}

#[inline]
fn is_valid_band(fc: f64, width: BandWidth, nyquist: f64) -> bool {
    if !fc.is_finite() || fc <= 0.0 || !nyquist.is_finite() || nyquist <= 0.0 {
        return false;
    }
    let (f_low, f_high) = width.bandedges(fc);
    f_low.is_finite() && f_high.is_finite() && f_low > 0.0 && f_high < nyquist
}

/// Per-band ISO 3382 analysis on a broadband RIR, with reusable per-band
/// contexts.
///
/// When `contexts.len() >= bands.len()`, each band runs concurrently in its
/// own context. When `contexts` is shorter than `bands` (or empty), analysis
/// falls back cleanly to chunked pool execution without panicking.
pub fn analyze_iso3382_bands_with_contexts(
    rir: &[f32],
    sample_rate: f64,
    bands: &[f64],
    width: BandWidth,
    order: usize,
    contexts: &mut [BandAnalysisContext],
) -> Vec<(f64, Iso3382Metrics)> {
    if bands.is_empty() || !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Vec::new();
    }
    if contexts.len() < bands.len() {
        return crate::bands::analyze_iso3382_bands_with_pool(
            rir,
            sample_rate,
            bands,
            width,
            order,
            contexts,
        );
    }

    let nyquist = sample_rate * 0.5;
    let rir_valid = crate::is_valid_rir(rir, sample_rate);
    contexts[..bands.len()]
        .par_iter_mut()
        .zip(bands.par_iter())
        .filter_map(|(ctx, &fc)| {
            if !is_valid_band(fc, width, nyquist) {
                return None;
            }
            if !rir_valid {
                return Some((fc, EMPTY_METRICS));
            }
            let filtered = ctx.bp.process(rir, fc, width, sample_rate, order);
            Some((
                fc,
                compute_iso3382_metrics(filtered, sample_rate, &mut ctx.decay),
            ))
        })
        .collect()
}

/// Configuration for distance- and directivity-adapted `T_d` reverberation
/// time estimation (Karsai et al., FA2026 `000951`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveRtConfig {
    /// Source-to-microphone distance `d` in meters.
    pub distance_m: f64,
    /// Room volume `V` in cubic meters.
    pub room_volume_m3: f64,
    /// Source directivity factor `Q` (1.0 for omnidirectional).
    pub directivity_q: f64,
    /// Speed of sound `c` in m/s (default `343.0`).
    pub sound_speed_m_s: f64,
    /// Minimum noise-floor safety buffer in dB below the lower regression bound
    /// (default `3.0` dB per `000951` §3.1).
    pub noise_floor_buffer_db: f64,
    /// Optional pre-estimated room reverberation time `T_hat` in seconds.
    /// When `None`, `T_hat` is estimated as the mean of 500 Hz and 1 kHz
    /// octave-band standard `T20` (falling back to broadband `T20`).
    pub t_hat_override_s: Option<f64>,
}

impl Default for AdaptiveRtConfig {
    fn default() -> Self {
        Self {
            distance_m: 1.0,
            room_volume_m3: 50.0,
            directivity_q: 1.0,
            sound_speed_m_s: 343.0,
            noise_floor_buffer_db: 3.0,
            t_hat_override_s: None,
        }
    }
}

impl AdaptiveRtConfig {
    /// Construct a default configuration for the given source-receiver distance
    /// `distance_m` and room volume `room_volume_m3`.
    pub fn new(distance_m: f64, room_volume_m3: f64) -> Self {
        Self {
            distance_m,
            room_volume_m3,
            ..Self::default()
        }
    }
}

/// Result of distance-adapted `T_d` estimation (`000951` §4.3).
#[derive(Debug, Clone, PartialEq)]
pub struct AdaptiveRtEstimate {
    /// Distance-adapted `T20` (`T_d`) in seconds (`NaN` if uncomputable).
    pub t20_td_s: f64,
    /// Coefficient of determination `r²` of the `T_d` linear regression.
    pub r2: f64,
    /// Standard `[-5, -25] dB` `T20` in seconds for comparison (`NaN` if unavailable).
    pub standard_t20_s: f64,
    /// Coefficient of determination `r²` of the standard `T20` regression.
    pub standard_t20_r2: f64,
    /// ISO 3382-2 critical distance `d_min = 2 * sqrt(V / (c * T_hat))` in meters.
    pub d_min_m: f64,
    /// Shifted direct-to-reverberant compensation `Delta_db = max(0, 10*log10(Q*d_min^2/d^2))`.
    pub delta_db: f64,
    /// Upper Schroeder regression bound in dB (typically `-5.0 - delta_db`).
    pub upper_bound_db: f64,
    /// Lower Schroeder regression bound in dB (typically `-25.0 - delta_db`).
    pub lower_bound_db: f64,
    /// Initial reverberation time estimate `T_hat` in seconds used for `d_min`.
    pub t_hat_s: f64,
    /// `true` if the target shifted lower bound hit the `noise_floor_buffer_db` safety limit.
    pub noise_truncated: bool,
    /// Explanation if fallback or truncation occurred.
    pub fallback_reason: Option<String>,
}

fn empty_adaptive_estimate(reason: impl Into<String>) -> AdaptiveRtEstimate {
    AdaptiveRtEstimate {
        t20_td_s: f64::NAN,
        r2: 0.0,
        standard_t20_s: f64::NAN,
        standard_t20_r2: 0.0,
        d_min_m: f64::NAN,
        delta_db: 0.0,
        upper_bound_db: -5.0,
        lower_bound_db: -25.0,
        t_hat_s: f64::NAN,
        noise_truncated: false,
        fallback_reason: Some(reason.into()),
    }
}

fn estimate_unconstrained_t20(curve: &DecayCurve, buffer_db: f64) -> (f64, f64) {
    if let Some((slope, _, r2)) = curve.fit_db_range_with_buffer(-5.0, -25.0, buffer_db, 0.0)
        && slope < 0.0
    {
        return (-60.0 / slope, r2);
    }
    (f64::NAN, 0.0)
}

fn estimate_t_hat(
    rir: &[f32],
    sample_rate: f64,
    broadband_curve: &DecayCurve,
    config: &AdaptiveRtConfig,
) -> Option<f64> {
    if let Some(t) = config.t_hat_override_s
        && t.is_finite()
        && t > 0.0
    {
        return Some(t);
    }
    let mut bp = BandpassWorkspace::new();
    let mut decay = DecayWorkspace::new();
    let cfg = SsirConfig::new(sample_rate);
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    let nyquist = sample_rate * 0.5;
    for &fc in &[500.0_f64, 1000.0_f64] {
        let (f_lo, f_hi) = BandWidth::Octave.bandedges(fc);
        if f_lo <= 0.0 || f_hi >= nyquist {
            continue;
        }
        let filtered = bp.process(rir, fc, BandWidth::Octave, sample_rate, 3);
        let start = find_direct_sound_toa(filtered, &cfg).unwrap_or(0);
        let c = decay.compute(filtered, sample_rate, start, None);
        let (t20, _) = estimate_unconstrained_t20(c, config.noise_floor_buffer_db);
        if t20.is_finite() && t20 > 0.0 {
            sum += t20;
            count += 1;
        }
    }
    if count > 0 {
        return Some(sum / count as f64);
    }
    let (bb_t20, _) = estimate_unconstrained_t20(broadband_curve, config.noise_floor_buffer_db);
    if bb_t20.is_finite() && bb_t20 > 0.0 {
        return Some(bb_t20);
    }
    if let Some((slope, _, _)) =
        broadband_curve.fit_db_range_with_buffer(0.0, -10.0, config.noise_floor_buffer_db, 0.0)
        && slope < 0.0
    {
        return Some(-60.0 / slope);
    }
    None
}

/// Compute distance-adapted `T20` (`T_d`) from an already computed [`DecayCurve`]
/// and reference reverberation time `t_hat_s` (`000951` §4.3).
pub fn compute_adaptive_t20_td_from_curve(
    curve: &DecayCurve,
    t_hat_s: f64,
    config: &AdaptiveRtConfig,
) -> AdaptiveRtEstimate {
    if curve.samples.len() < 4 || !curve.sample_rate.is_finite() || curve.sample_rate <= 0.0 {
        return empty_adaptive_estimate("decay curve has too few samples or invalid sample rate");
    }
    if !config.distance_m.is_finite()
        || config.distance_m <= 0.0
        || !config.room_volume_m3.is_finite()
        || config.room_volume_m3 <= 0.0
        || !config.directivity_q.is_finite()
        || config.directivity_q <= 0.0
        || !config.sound_speed_m_s.is_finite()
        || config.sound_speed_m_s <= 0.0
        || !config.noise_floor_buffer_db.is_finite()
        || config.noise_floor_buffer_db < 0.0
        || !t_hat_s.is_finite()
        || t_hat_s <= 0.0
    {
        return empty_adaptive_estimate("invalid AdaptiveRtConfig or non-positive T_hat");
    }

    let (standard_t20_s, standard_t20_r2) =
        estimate_unconstrained_t20(curve, config.noise_floor_buffer_db);

    let d_min_m = 2.0 * (config.room_volume_m3 / (config.sound_speed_m_s * t_hat_s)).sqrt();
    let ratio_sq =
        (config.directivity_q * d_min_m * d_min_m) / (config.distance_m * config.distance_m);
    let delta_db = if ratio_sq > 0.0 && ratio_sq.is_finite() {
        (10.0 * ratio_sq.log10()).max(0.0)
    } else {
        0.0
    };

    let target_upper = -5.0 - delta_db;
    let target_lower = -25.0 - delta_db;
    let buf = config.noise_floor_buffer_db;

    if let Some((slope, _, r2)) =
        curve.fit_db_range_with_buffer(target_upper, target_lower, buf, 0.0)
        && slope < 0.0
    {
        return AdaptiveRtEstimate {
            t20_td_s: -60.0 / slope,
            r2,
            standard_t20_s,
            standard_t20_r2,
            d_min_m,
            delta_db,
            upper_bound_db: target_upper,
            lower_bound_db: target_lower,
            t_hat_s,
            noise_truncated: false,
            fallback_reason: None,
        };
    }

    // Target shifted window hit the noise floor or end of curve: clamp to
    // safe lower bound `L_noise + noise_floor_buffer_db` if possible.
    if let Some(safe_lo) = curve.safe_lower_bound_db(buf) {
        let clamped_lo = target_lower.max(safe_lo);
        let mut clamped_hi = target_upper;
        if clamped_hi - clamped_lo < 10.0 {
            clamped_hi = (clamped_lo + 20.0).min(-5.0);
        }
        if clamped_hi > clamped_lo + 3.0
            && let Some((slope, _, r2)) =
                curve.fit_db_range_with_buffer(clamped_hi, clamped_lo, buf, 0.0)
            && slope < 0.0
        {
            return AdaptiveRtEstimate {
                t20_td_s: -60.0 / slope,
                r2,
                standard_t20_s,
                standard_t20_r2,
                d_min_m,
                delta_db,
                upper_bound_db: clamped_hi,
                lower_bound_db: clamped_lo,
                t_hat_s,
                noise_truncated: true,
                fallback_reason: Some(format!(
                    "shifted lower bound {target_lower:.1} dB truncated to {clamped_lo:.1} dB for {buf:.1} dB noise-floor buffer"
                )),
            };
        }
    }

    AdaptiveRtEstimate {
        t20_td_s: standard_t20_s,
        r2: standard_t20_r2,
        standard_t20_s,
        standard_t20_r2,
        d_min_m,
        delta_db,
        upper_bound_db: target_upper,
        lower_bound_db: target_lower,
        t_hat_s,
        noise_truncated: true,
        fallback_reason: Some(
            "insufficient dynamic range above noise floor; fell back to standard T20".to_string(),
        ),
    }
}

/// Compute distance-adapted `T20` (`T_d`) on a broadband RIR (`000951`).
///
/// Automatically estimates `T_hat` from the 500 Hz and 1 kHz octave bands
/// (unless `config.t_hat_override_s` is set) and evaluates the shifted
/// Schroeder regression `[-25 - Delta_db, -5 - Delta_db]` with a `3.0 dB`
/// noise-floor safety buffer.
pub fn compute_adaptive_t20_td(
    rir: &[f32],
    sample_rate: f64,
    config: &AdaptiveRtConfig,
) -> AdaptiveRtEstimate {
    if !crate::is_valid_rir(rir, sample_rate) {
        return empty_adaptive_estimate("empty RIR, non-finite sample, or invalid sample rate");
    }
    let cfg = SsirConfig::new(sample_rate);
    let start = find_direct_sound_toa(rir, &cfg).unwrap_or(0);
    let mut ws = DecayWorkspace::new();
    let curve = DecayCurve::from_rir_with_workspace(rir, sample_rate, start, None, &mut ws);
    let Some(t_hat_s) = estimate_t_hat(rir, sample_rate, &curve, config) else {
        return empty_adaptive_estimate("could not estimate initial T_hat");
    };
    compute_adaptive_t20_td_from_curve(&curve, t_hat_s, config)
}

/// Compute distance-adapted `T20` (`T_d`) across the specified octave-band
/// center frequencies using a shared `T_hat` estimated from 500 Hz and 1 kHz
/// (or `config.t_hat_override_s`).
///
/// Bands are dispatched across a worker-bounded [`BandAnalysisContext`] pool
/// matching [`crate::bands::analyze_iso3382_bands`], preserving deterministic
/// input band order while dropping non-finite or above-Nyquist centers.
pub fn compute_adaptive_t20_td_octaves(
    rir: &[f32],
    sample_rate: f64,
    bands: &[f64],
    config: &AdaptiveRtConfig,
) -> Vec<(f64, AdaptiveRtEstimate)> {
    if !crate::is_valid_rir(rir, sample_rate) || bands.is_empty() {
        return Vec::new();
    }
    let nyquist = sample_rate * 0.5;
    let valid_bands: Vec<f64> = bands
        .iter()
        .copied()
        .filter(|&fc| is_valid_band(fc, BandWidth::Octave, nyquist))
        .collect();
    if valid_bands.is_empty() {
        return Vec::new();
    }

    let cfg = SsirConfig::new(sample_rate);
    let bb_start = find_direct_sound_toa(rir, &cfg).unwrap_or(0);
    let pool_size = rayon::current_num_threads().clamp(1, valid_bands.len());
    let mut contexts: Vec<BandAnalysisContext> =
        (0..pool_size).map(|_| BandAnalysisContext::new()).collect();
    let bb_curve = DecayCurve::from_rir_with_workspace(
        rir,
        sample_rate,
        bb_start,
        None,
        &mut contexts[0].decay,
    );
    let Some(t_hat_s) = estimate_t_hat(rir, sample_rate, &bb_curve, config) else {
        return Vec::new();
    };

    let mut out = Vec::with_capacity(valid_bands.len());
    for batch in valid_bands.chunks(contexts.len()) {
        let batch_results: Vec<(f64, AdaptiveRtEstimate)> = contexts[..batch.len()]
            .par_iter_mut()
            .zip(batch.par_iter())
            .map(|(ctx, &fc)| {
                let filtered = ctx.bp.process(rir, fc, BandWidth::Octave, sample_rate, 3);
                let start = find_direct_sound_toa(filtered, &cfg).unwrap_or(0);
                let curve = ctx.decay.compute(filtered, sample_rate, start, None);
                (
                    fc,
                    compute_adaptive_t20_td_from_curve(curve, t_hat_s, config),
                )
            })
            .collect();
        out.extend(batch_results);
    }
    out
}

#[cfg(test)]
mod adaptive_tests {
    use super::*;

    /// Hybrid shoebox early-reflection + Sabine diffuse-tail RIR generator
    /// matching the direct-to-reverberant ratio law (`000951` Eq. 1).
    fn simulate_shoebox_rir(
        room_dims: [f64; 3],
        src: [f64; 3],
        mic: [f64; 3],
        t60_s: f64,
        directivity_q: f64,
        sample_rate: f64,
        duration_s: f64,
    ) -> Vec<f32> {
        let c = 343.0_f64;
        let [lx, ly, lz] = room_dims;
        let vol = lx * ly * lz;
        let surf = 2.0 * (lx * ly + lx * lz + ly * lz);
        let alpha_bar = 1.0 - (-0.161 * vol / (surf * t60_s)).exp();
        let refl = (1.0 - alpha_bar).sqrt();

        let n_samples = (duration_s * sample_rate).ceil() as usize;
        let mut rir = vec![0.0_f64; n_samples];

        let dx0 = mic[0] - src[0];
        let dy0 = mic[1] - src[1];
        let dz0 = mic[2] - src[2];
        let dist_direct = (dx0 * dx0 + dy0 * dy0 + dz0 * dz0).sqrt();

        // Direct sound energy E_dir = Q / (4 * pi * d^2)
        let dir_idx = ((dist_direct / c) * sample_rate).round() as usize;
        if dir_idx < n_samples {
            rir[dir_idx] +=
                (directivity_q / (4.0 * std::f64::consts::PI * dist_direct * dist_direct)).sqrt();
        }

        // First-order shoebox reflections + diffuse Sabine tail with exact total
        // reverberant energy E_rev = c * T60 / (13.8155 * V) (`000951` Eq. 1).
        let mix_s = 0.012_f64;
        let mix_idx = (dir_idx + (mix_s * sample_rate).round() as usize).min(n_samples);
        let mut early_energy = 0.0_f64;
        for mx in -1_i32..=1 {
            for px in 0..=1 {
                let xs = if px == 0 {
                    src[0] + 2.0 * mx as f64 * lx
                } else {
                    -src[0] + 2.0 * mx as f64 * lx
                };
                let bx = (2 * mx - px).unsigned_abs() as i32;
                for my in -1_i32..=1 {
                    for py in 0..=1 {
                        let ys = if py == 0 {
                            src[1] + 2.0 * my as f64 * ly
                        } else {
                            -src[1] + 2.0 * my as f64 * ly
                        };
                        let by = (2 * my - py).unsigned_abs() as i32;
                        for mz in -1_i32..=1 {
                            for pz in 0..=1 {
                                let zs = if pz == 0 {
                                    src[2] + 2.0 * mz as f64 * lz
                                } else {
                                    -src[2] + 2.0 * mz as f64 * lz
                                };
                                let bz = (2 * mz - pz).unsigned_abs() as i32;
                                let bounces = bx + by + bz;
                                if bounces == 0 || bounces > 2 {
                                    continue;
                                }
                                let d = ((xs - mic[0]).powi(2)
                                    + (ys - mic[1]).powi(2)
                                    + (zs - mic[2]).powi(2))
                                .sqrt();
                                let idx = ((d / c) * sample_rate).round() as usize;
                                if idx > dir_idx && idx < n_samples {
                                    let amp = (refl.powi(bounces)
                                        / (4.0 * std::f64::consts::PI).sqrt())
                                        / d;
                                    rir[idx] += amp;
                                    early_energy += amp * amp;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Diffuse tail starting at mixing time: E_tail = int_0^inf P(t) dt
        let e_rev_total = c * t60_s / (13.815510557964274 * vol);
        let e_tail_target = (e_rev_total - early_energy).max(0.2 * e_rev_total);
        let alpha = 3.0 * std::f64::consts::LN_10 / t60_s;
        let dt = 1.0 / sample_rate;
        let mut raw_tail_energy = 0.0_f64;
        let mut state: u64 = 0xD1B5_4A32_D192_ED03;
        let mut tail = vec![0.0_f64; n_samples.saturating_sub(mix_idx)];
        for (i, slot) in tail.iter_mut().enumerate() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let n_val = ((state >> 32) as i32 as f64) / (i32::MAX as f64);
            let t = (i as f64) * dt;
            let v = n_val * (-alpha * t).exp();
            *slot = v;
            raw_tail_energy += v * v;
        }
        if raw_tail_energy > 0.0 {
            let scale = (e_tail_target / raw_tail_energy).sqrt();
            for (dst, &src_v) in rir[mix_idx..].iter_mut().zip(tail.iter()) {
                *dst += scale * src_v;
            }
        }

        rir.into_iter().map(|v| v as f32).collect()
    }

    #[test]
    fn adaptive_t20_td_reduces_near_field_bias_in_shoebox_room() {
        let room = [6.23_f64, 5.11, 3.67];
        let vol = room[0] * room[1] * room[2];
        let t60_true = 0.45_f64;
        let q_dir = 2.5_f64;
        let sr = 48000.0;
        let d_min = 2.0 * (vol / (343.0 * t60_true)).sqrt();

        let src = [1.82_f64, 1.51, 1.39];
        let mic_far = [4.95_f64, 3.95, 2.25];
        let d_far = ((mic_far[0] - src[0]).powi(2)
            + (mic_far[1] - src[1]).powi(2)
            + (mic_far[2] - src[2]).powi(2))
        .sqrt();
        assert!(d_far >= q_dir.sqrt() * d_min);

        let d_near_target = 0.4 * d_min;
        let dir = [0.74_f64, 0.58, 0.34];
        let dir_norm = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        let mic_near = [
            src[0] + d_near_target * dir[0] / dir_norm,
            src[1] + d_near_target * dir[1] / dir_norm,
            src[2] + d_near_target * dir[2] / dir_norm,
        ];

        let rir_far = simulate_shoebox_rir(room, src, mic_far, t60_true, q_dir, sr, 1.20);
        let rir_near = simulate_shoebox_rir(room, src, mic_near, t60_true, q_dir, sr, 1.20);

        let bands = [1000.0, 2000.0, 4000.0, 8000.0];
        let far_cfg = AdaptiveRtConfig {
            distance_m: d_far,
            room_volume_m3: vol,
            directivity_q: q_dir,
            ..AdaptiveRtConfig::default()
        };
        let near_cfg = AdaptiveRtConfig {
            distance_m: d_near_target,
            room_volume_m3: vol,
            directivity_q: q_dir,
            ..AdaptiveRtConfig::default()
        };

        let far_bands = compute_adaptive_t20_td_octaves(&rir_far, sr, &bands, &far_cfg);
        let near_bands = compute_adaptive_t20_td_octaves(&rir_near, sr, &bands, &near_cfg);
        assert_eq!(far_bands.len(), 4);
        assert_eq!(near_bands.len(), 4);

        let mut sum_std_bias = 0.0_f64;
        let mut sum_td_bias = 0.0_f64;
        for ((fc_f, far), (fc_n, near)) in far_bands.iter().zip(near_bands.iter()) {
            assert!((fc_f - fc_n).abs() < 1e-6);
            assert!(
                near.delta_db > 6.0,
                "band {fc_n}: expected positive delta_db at 0.4*d_min, got {}",
                near.delta_db
            );
            let gt = if far.standard_t20_s.is_finite() {
                far.standard_t20_s
            } else {
                t60_true
            };
            assert!(near.standard_t20_s.is_finite(), "band {fc_n} std T20 NaN");
            assert!(near.t20_td_s.is_finite(), "band {fc_n} Td T20 NaN");
            sum_std_bias += (near.standard_t20_s - gt).abs();
            sum_td_bias += (near.t20_td_s - gt).abs();
        }

        let mean_std_bias = sum_std_bias / bands.len() as f64;
        let mean_td_bias = sum_td_bias / bands.len() as f64;
        assert!(
            mean_td_bias <= 0.5 * mean_std_bias,
            "Td did not reduce 1-8 kHz T20 bias by >= 50%: std_bias={mean_std_bias:.4}s, td_bias={mean_td_bias:.4}s"
        );
    }

    #[test]
    fn adaptive_t20_td_far_field_has_zero_shift_and_respects_noise_buffer() {
        let sr = 48000.0;
        let t60 = 0.5;
        let n = (sr * 1.2) as usize;
        let alpha = std::f64::consts::LN_10 * 6.0 / (2.0 * t60);
        let mut rir = vec![0.0_f32; n];
        rir[0] = 1.0;
        let mut state: u64 = 0xCAFE_BABE_1234_5678;
        for (i, s) in rir.iter_mut().enumerate().skip(1) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let noise = ((state >> 32) as i32 as f64) / (i32::MAX as f64);
            let t = i as f64 / sr;
            // Add stationary -32 dB noise floor so deep shifts hit the 3 dB buffer
            *s = (0.2 * noise * (-alpha * t).exp() + 0.004 * noise) as f32;
        }

        // Far field: d >= d_min => delta_db == 0.0
        let cfg_far = AdaptiveRtConfig {
            distance_m: 10.0,
            room_volume_m3: 80.0,
            t_hat_override_s: Some(t60),
            ..AdaptiveRtConfig::default()
        };
        let est_far = compute_adaptive_t20_td(&rir, sr, &cfg_far);
        assert_eq!(est_far.delta_db, 0.0);
        assert!((est_far.upper_bound_db - (-5.0)).abs() < 1e-12);
        assert!((est_far.lower_bound_db - (-25.0)).abs() < 1e-12);

        // Very close distance => large delta_db triggers 3 dB noise-floor truncation
        let cfg_close = AdaptiveRtConfig {
            distance_m: 0.1,
            room_volume_m3: 80.0,
            t_hat_override_s: Some(t60),
            ..AdaptiveRtConfig::default()
        };
        let est_close = compute_adaptive_t20_td(&rir, sr, &cfg_close);
        assert!(est_close.delta_db > 20.0);
        assert!(est_close.noise_truncated);
        assert!(est_close.fallback_reason.is_some());
    }

    #[test]
    fn adaptive_t20_td_handles_invalid_inputs_low_nyquist_and_short_fallback() {
        let cfg = AdaptiveRtConfig::new(1.5, 60.0);
        assert!((cfg.distance_m - 1.5).abs() < 1e-12);
        assert!((cfg.room_volume_m3 - 60.0).abs() < 1e-12);

        // Empty / invalid sample rate / silent inputs
        assert!(
            compute_adaptive_t20_td(&[], 48000.0, &cfg)
                .t20_td_s
                .is_nan()
        );
        assert!(
            compute_adaptive_t20_td(&[1.0, 0.5], 0.0, &cfg)
                .t20_td_s
                .is_nan()
        );
        assert!(
            compute_adaptive_t20_td(&vec![0.0_f32; 4096], 48000.0, &cfg)
                .t20_td_s
                .is_nan()
        );
        assert!(compute_adaptive_t20_td_octaves(&[], 48000.0, &[1000.0], &cfg).is_empty());
        assert!(compute_adaptive_t20_td_octaves(&[1.0; 100], 48000.0, &[], &cfg).is_empty());
        assert!(
            compute_adaptive_t20_td_octaves(&vec![0.0_f32; 2048], 48000.0, &[1000.0], &cfg)
                .is_empty()
        );

        // Invalid curve / invalid config
        let empty_curve = DecayCurve::default();
        assert!(
            compute_adaptive_t20_td_from_curve(&empty_curve, 0.5, &cfg)
                .t20_td_s
                .is_nan()
        );
        let valid_curve = DecayCurve {
            samples: vec![0.0, -5.0, -10.0, -15.0, -20.0, -25.0, -30.0],
            sample_rate: 100.0,
            noise_cutoff_sample: 7,
        };
        let bad_cfg = AdaptiveRtConfig::new(0.0, 60.0);
        assert!(
            compute_adaptive_t20_td_from_curve(&valid_curve, 0.5, &bad_cfg)
                .t20_td_s
                .is_nan()
        );
        assert!(
            compute_adaptive_t20_td_from_curve(&valid_curve, -1.0, &cfg)
                .t20_td_s
                .is_nan()
        );

        // Low sample rate (1200 Hz -> Nyquist 600 Hz): 500 Hz & 1000 Hz octave bands skipped,
        // so `estimate_t_hat` falls back to broadband T20 / EDT, and out-of-band octaves skip.
        let sr_low = 1200.0;
        let n_low = 1200;
        let alpha = std::f64::consts::LN_10 * 6.0 / (2.0 * 0.4);
        let low_rir: Vec<f32> = (0..n_low)
            .map(|i| {
                ((-alpha * (i as f64 / sr_low)).exp() * if i % 2 == 0 { 1.0 } else { -1.0 }) as f32
            })
            .collect();
        let est_low = compute_adaptive_t20_td(&low_rir, sr_low, &cfg);
        assert!(est_low.t_hat_s.is_finite());
        let oct_low = compute_adaptive_t20_td_octaves(&low_rir, sr_low, &[250.0, 2000.0], &cfg);
        assert_eq!(oct_low.len(), 1);

        // Short decay curve triggering EDT fallback for `T_hat` and fallback to standard T20
        // when noise floor leaves insufficient span for shifted window.
        let short_curve = DecayCurve {
            samples: (0..20).map(|i| -(i as f64) * 0.8).collect(), // 0 to -15.2 dB
            sample_rate: 1000.0,
            noise_cutoff_sample: 20,
        };
        let near_cfg = AdaptiveRtConfig::new(0.05, 100.0);
        let fallback_est = compute_adaptive_t20_td_from_curve(&short_curve, 0.5, &near_cfg);
        assert!(fallback_est.noise_truncated);
        assert!(fallback_est.fallback_reason.is_some());

        // Broadband EDT fallback in `estimate_t_hat`: signal decays only ~15 dB before flat noise
        let sr = 8000.0;
        let mut edt_only = vec![0.0_f32; 4000];
        for (i, s) in edt_only.iter_mut().enumerate() {
            let t = i as f64 / sr;
            let sig = (-10.0 * t).exp();
            *s = (sig.max(0.18) * if i % 2 == 0 { 1.0 } else { -1.0 }) as f32;
        }
        let _ = compute_adaptive_t20_td(&edt_only, sr, &cfg);
    }
}
