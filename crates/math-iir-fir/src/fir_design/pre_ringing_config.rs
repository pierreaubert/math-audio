fn default_max_poles() -> usize {
    5
}

/// Strategy used to suppress pre-ringing in FIR filters.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, Default)]
pub enum PreRingingMethod {
    /// Legacy Brännmark-Sternad time-domain envelope clamping before the main impulse tap.
    #[default]
    TimeEnvelopeClip,
    /// Selective all-pass pole reflection (Hahn & Fazi, FA2026 `000617`).
    ///
    /// Extracts the slowest-decaying anticausal regularization poles (`Re(q_j) > 0`)
    /// of the regularized zero-phase denominator and reflects up to `max_poles` poles
    /// into the causal left half-plane via `A(j*omega) = prod (j*omega - q_j)/(j*omega + q_j)`.
    /// When `max_group_delay_ms` is supplied as `(freq_hz, max_gd_ms)` pairs, the
    /// largest prefix `J' <= max_poles` keeping excess group delay strictly below the
    /// budget across active frequencies is used.
    SelectiveAllpass {
        /// Maximum number of anticausal poles (counting real poles as order 1 and
        /// complex conjugate pairs as order 2) to reflect into the left half-plane.
        /// Default: 5.
        #[serde(default = "default_max_poles")]
        max_poles: usize,
        /// Optional frequency-dependent excess group-delay budget as `(freq_hz, max_gd_ms)`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_group_delay_ms: Option<Vec<(f64, f64)>>,
    },
}

/// Configuration for pre-ringing suppression on FIR filters.
///
/// Pre-ringing occurs in linear-phase and Kirkeby FIR filters as energy arriving
/// before the main impulse tap. When it exceeds the audibility threshold (~-30 dB
/// relative to the main tap), it's perceived as a "ringing" artifact before transients.
///
/// Reference: Brännmark & Sternad, Patent EP2104374B1 — pre-ringing envelope constraint;
/// Hahn & Fazi, FA2026 (`000617`) — selective all-pass pole reflection.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PreRingingConfig {
    /// Maximum pre-ringing level in dB relative to the main tap.
    /// Taps before the main tap exceeding this threshold will be attenuated.
    /// Default: -30.0 dB (psychoacoustically inaudible)
    pub threshold_db: f64,

    /// Maximum pre-ringing time in seconds. Pre-ringing energy beyond this
    /// duration before the main tap will be fully suppressed.
    /// Default: 0.005 (5 ms)
    pub max_time_s: f64,

    /// Pre-ringing suppression strategy.
    /// Default: [`PreRingingMethod::TimeEnvelopeClip`].
    #[serde(default)]
    pub method: PreRingingMethod,
}

impl Default for PreRingingConfig {
    fn default() -> Self {
        Self {
            threshold_db: -30.0,
            max_time_s: 0.005,
            method: PreRingingMethod::TimeEnvelopeClip,
        }
    }
}

/// Suppress pre-ringing in an FIR impulse response.
///
/// When `config.method` is [`PreRingingMethod::TimeEnvelopeClip`], finds the main tap
/// (peak absolute value) and attenuates taps before it exceeding `threshold_db` and
/// `max_time_s` using a smooth time envelope.
/// When `config.method` is [`PreRingingMethod::SelectiveAllpass`], extracts the
/// slowest-decaying anticausal poles in the frequency domain and reflects them into
/// the causal left half-plane without perturbing the magnitude response.
pub fn suppress_pre_ringing(ir: &mut [f64], config: &PreRingingConfig, sample_rate: f64) {
    if ir.is_empty() {
        return;
    }

    match &config.method {
        PreRingingMethod::TimeEnvelopeClip => {
            suppress_pre_ringing_time_envelope(ir, config, sample_rate);
        }
        PreRingingMethod::SelectiveAllpass {
            max_poles,
            max_group_delay_ms,
        } => {
            super::selective_allpass::suppress_ir_selective_allpass(
                ir,
                sample_rate,
                *max_poles,
                max_group_delay_ms.as_deref(),
            );
        }
    }
}

fn suppress_pre_ringing_time_envelope(ir: &mut [f64], config: &PreRingingConfig, sample_rate: f64) {
    // Find the main tap (peak absolute value)
    let main_tap_idx = ir
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
        .map(|(i, _)| i)
        .unwrap_or(0);

    let main_tap_abs = ir[main_tap_idx].abs();
    if main_tap_abs == 0.0 {
        return;
    }

    // Threshold in linear scale
    let threshold_linear = main_tap_abs * 10.0_f64.powf(config.threshold_db / 20.0);

    // Maximum number of samples of pre-ringing allowed
    let max_pre_samples = (config.max_time_s * sample_rate).round() as usize;

    // Process all taps before the main tap
    for (i, sample) in ir[..main_tap_idx].iter_mut().enumerate() {
        let samples_before = main_tap_idx - i;

        if max_pre_samples == 0 || samples_before > max_pre_samples {
            // Beyond time limit (or zero time limit): fully suppress
            *sample = 0.0;
        } else {
            // Use a time-varying cap: the audible threshold is allowed close
            // to the main impulse and fades smoothly to zero at the limit.
            let time_ratio = samples_before as f64 / max_pre_samples as f64;
            let fade = 0.5 * (1.0 + (std::f64::consts::PI * time_ratio).cos());
            let limit = threshold_linear * fade;
            if sample.abs() > limit {
                *sample = sample.signum() * limit;
            }
        }
    }
}
