//! Pre-allocated ECMA-418-2 Sottek Hearing Model analyzer and public entry points.

#![forbid(unsafe_code)]

use super::gammatone_bark::{ECMA_BAND_COUNT, GammatoneBankState};
use super::modulation_roughness::RoughnessWorkspace;
use super::outer_middle_ear::{
    CalibrationRef, EarFieldMode, OuterMiddleEarFilter, P0_PA, Resampler48k, pascal_scale_factor,
};
use super::sharpness::{noise_sharpness_acum, tonal_sharpness_acum, total_sharpness_acum};
use super::tonal_loudness::TonalLoudnessWorkspace;
use serde::{Deserialize, Serialize};

mod serde_f64_53 {
    use super::ECMA_BAND_COUNT;
    use serde::ser::SerializeTuple;
    use serde::{Deserializer, Serializer, de};

    pub fn serialize<S: Serializer>(
        val: &[f64; ECMA_BAND_COUNT],
        ser: S,
    ) -> Result<S::Ok, S::Error> {
        let mut tup = ser.serialize_tuple(ECMA_BAND_COUNT)?;
        for x in val {
            tup.serialize_element(x)?;
        }
        tup.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        de: D,
    ) -> Result<[f64; ECMA_BAND_COUNT], D::Error> {
        struct Visitor53;
        impl<'de> de::Visitor<'de> for Visitor53 {
            type Value = [f64; ECMA_BAND_COUNT];
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "an array of {ECMA_BAND_COUNT} f64 values")
            }
            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = [0.0_f64; ECMA_BAND_COUNT];
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = seq
                        .next_element()?
                        .ok_or_else(|| de::Error::invalid_length(i, &self))?;
                }
                Ok(out)
            }
        }
        de.deserialize_tuple(ECMA_BAND_COUNT, Visitor53)
    }
}

/// Complete ECMA-418-2 Sottek Hearing Model perceptual evaluation output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ecma418Result {
    /// Total loudness in sone.
    pub loudness_sone: f64,
    /// 90th-percentile (10% exceedance) modulation roughness `R_90` in `asper`.
    pub roughness_r90_asper: f64,
    /// Time-averaged modulation roughness in `asper`.
    pub roughness_mean_asper: f64,
    /// 90th-percentile specific roughness across the 53 half-Bark bands.
    #[serde(with = "serde_f64_53")]
    pub specific_roughness_53: [f64; ECMA_BAND_COUNT],
    /// Time-averaged tonality in `tu_HMS`.
    pub tonality_tuhms: f64,
    /// Tonal loudness component in sone.
    pub tonal_loudness_sone: f64,
    /// Noise loudness component in sone.
    pub noise_loudness_sone: f64,
    /// DIN 45692 sharpness of tonal specific loudness (`acum`).
    pub tonal_sharpness_acum: f64,
    /// DIN 45692 sharpness of noise-like specific loudness (`acum`).
    pub noise_sharpness_acum: f64,
    /// DIN 45692 total sharpness (`acum`).
    pub total_sharpness_acum: f64,
    /// Input signal sample rate (Hz).
    pub sample_rate_hz: f64,
    /// Effective RMS SPL of the calibrated input signal (dB SPL).
    pub calibration_spl_db: f64,
}

/// Pre-allocated ECMA-418-2 Sottek Hearing Model analyzer with zero inner-loop heap allocations.
#[derive(Debug, Clone)]
pub struct Ecma418Analyzer {
    source_rate_hz: f64,
    resampler: Resampler48k,
    ear_filter: OuterMiddleEarFilter,
    gammatone: GammatoneBankState,
    tonal_ws: TonalLoudnessWorkspace,
    roughness_ws: RoughnessWorkspace,
    active_band_mask: [bool; ECMA_BAND_COUNT],
    ear_buf: Vec<f64>,
    band_re_buf: Vec<f64>,
    band_env_buf: Vec<f64>,
    max_n_48k: usize,
}

impl Ecma418Analyzer {
    /// Construct an analyzer configured for `sample_rate_hz` (`16_000..=384_000 Hz`).
    pub fn new(sample_rate_hz: f64, field_mode: EarFieldMode) -> Result<Self, String> {
        let resampler = Resampler48k::new(sample_rate_hz)?;
        let gammatone = GammatoneBankState::new();
        let active_band_mask = std::array::from_fn(|k| {
            if sample_rate_hz < 40_000.0 {
                gammatone.params[k].fc_hz < 0.48 * sample_rate_hz
            } else {
                true
            }
        });
        Ok(Self {
            source_rate_hz: sample_rate_hz,
            resampler,
            ear_filter: OuterMiddleEarFilter::new(field_mode),
            gammatone,
            tonal_ws: TonalLoudnessWorkspace::new(),
            roughness_ws: RoughnessWorkspace::new(),
            active_band_mask,
            ear_buf: Vec::new(),
            band_re_buf: Vec::new(),
            band_env_buf: Vec::new(),
            max_n_48k: 0,
        })
    }

    /// Pre-allocate all internal scratch buffers for inputs up to `max_input_samples`.
    ///
    /// After calling `prepare(n)`, subsequent [`Self::analyze`] calls on buffers of
    /// length `<= n` perform zero heap allocations.
    pub fn prepare(&mut self, max_input_samples: usize) {
        self.resampler.prepare(max_input_samples);
        let n_48k = self.resampler.output_len(max_input_samples);
        if n_48k > self.max_n_48k {
            self.ear_buf.resize(n_48k, 0.0);
            self.band_re_buf.resize(n_48k, 0.0);
            self.band_env_buf.resize(n_48k, 0.0);
            self.gammatone.prepare(n_48k);
            self.roughness_ws.prepare(n_48k);
            self.max_n_48k = n_48k;
        }
    }

    /// Configured input sample rate (Hz).
    pub fn sample_rate_hz(&self) -> f64 {
        self.source_rate_hz
    }

    /// Analyze a calibrated mono time-domain audio buffer without inner-loop allocations.
    pub fn analyze(
        &mut self,
        samples: &[f64],
        calibration: CalibrationRef,
    ) -> Result<Ecma418Result, String> {
        if samples.is_empty() {
            return Err("cannot run ECMA-418-2 analysis on an empty buffer".into());
        }
        self.prepare(samples.len());
        let pa_scale = pascal_scale_factor(samples, calibration)?;
        let resampled_48k = self.resampler.resample_scaled(samples, pa_scale);
        let n_48k = resampled_48k.len();
        if n_48k == 0 {
            return Err("resampled buffer is empty".into());
        }

        let calibration_spl_db = compute_spl_db(resampled_48k);
        self.ear_filter
            .process_block(resampled_48k, &mut self.ear_buf[..n_48k]);
        let _ = self.gammatone.compute_analytic(&self.ear_buf[..n_48k]);

        let n_mod = n_48k.div_ceil(32).max(1);
        let mut band_rms_53 = [0.0_f64; ECMA_BAND_COUNT];
        let mut band_eta_t_53 = [0.0_f64; ECMA_BAND_COUNT];

        for k in 0..ECMA_BAND_COUNT {
            if !self.active_band_mask[k] {
                continue;
            }
            self.gammatone.process_band_from_analytic(
                k,
                n_48k,
                &mut self.band_re_buf[..n_48k],
                &mut self.band_env_buf[..n_48k],
            );
            let bw_hz = self.gammatone.params[k].bw_hz;
            let (rms, eta_t) = self
                .tonal_ws
                .analyze_band(k, &self.band_re_buf[..n_48k], bw_hz);
            band_rms_53[k] = rms;
            band_eta_t_53[k] = eta_t;
            self.roughness_ws
                .ingest_band_envelope(k, &self.band_env_buf[..n_48k], n_mod);
        }

        let tonal_out = self.tonal_ws.finalize(&band_rms_53, &band_eta_t_53);
        let mut spec_loudness_53 = [0.0_f64; ECMA_BAND_COUNT];
        for (dst, (&nt, &nn)) in spec_loudness_53.iter_mut().zip(
            tonal_out
                .specific_tonal_53
                .iter()
                .zip(tonal_out.specific_noise_53.iter()),
        ) {
            *dst = nt + nn;
        }
        let rough_out = self.roughness_ws.finalize(
            n_mod,
            &spec_loudness_53,
            &tonal_out.threshold_pa_53,
            &self.active_band_mask,
        );

        let tonal_sharpness = tonal_sharpness_acum(&tonal_out.specific_tonal_53);
        let noise_sharpness = noise_sharpness_acum(&tonal_out.specific_noise_53);
        let total_sharpness =
            total_sharpness_acum(&tonal_out.specific_tonal_53, &tonal_out.specific_noise_53);

        Ok(Ecma418Result {
            loudness_sone: tonal_out.total_loudness_sone,
            roughness_r90_asper: rough_out.r90_asper,
            roughness_mean_asper: rough_out.mean_asper,
            specific_roughness_53: rough_out.specific_roughness_53,
            tonality_tuhms: tonal_out.tonality_tuhms,
            tonal_loudness_sone: tonal_out.tonal_loudness_sone,
            noise_loudness_sone: tonal_out.noise_loudness_sone,
            tonal_sharpness_acum: tonal_sharpness,
            noise_sharpness_acum: noise_sharpness,
            total_sharpness_acum: total_sharpness,
            sample_rate_hz: self.source_rate_hz,
            calibration_spl_db,
        })
    }
}

/// One-shot ECMA-418-2 Sottek Hearing Model analysis across `[16..=384 kHz]`.
pub fn analyze_ecma418(
    samples: &[f64],
    sample_rate_hz: f64,
    calibration: CalibrationRef,
) -> Result<Ecma418Result, String> {
    let mut analyzer = Ecma418Analyzer::new(sample_rate_hz, EarFieldMode::FreeField)?;
    analyzer.analyze(samples, calibration)
}

/// Convenience helper returning calibrated ECMA-418-2 `R_90` roughness in `asper`.
pub fn time_domain_roughness(
    samples: &[f64],
    sample_rate_hz: f64,
    calibration: CalibrationRef,
) -> Result<f64, String> {
    Ok(analyze_ecma418(samples, sample_rate_hz, calibration)?.roughness_r90_asper)
}

fn compute_spl_db(pressure_pa: &[f64]) -> f64 {
    if pressure_pa.is_empty() {
        return 0.0;
    }
    let mean_sq = pressure_pa.iter().map(|&p| p * p).sum::<f64>() / pressure_pa.len() as f64;
    if mean_sq <= 0.0 {
        return -120.0;
    }
    20.0 * (mean_sq.sqrt() / P0_PA).log10()
}
