//! Psychoacoustic DSP utilities: legacy Zwicker/ISO-532-1 curve metrics and
//! ECMA-418-2 Sottek Hearing Model (`R_90` roughness, `tu_HMS` tonality,
//! tonal/noise sharpness, and FA2026 `000235` JND audibility evaluation).

#![forbid(unsafe_code)]

pub mod analyzer;
pub mod gammatone_bark;
mod iso226;
pub mod jnd;
pub mod legacy;
mod legacy_conv;
mod legacy_spectral_roughness;
pub mod modulation_roughness;
pub mod outer_middle_ear;
pub mod sharpness;
pub mod tonal_loudness;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_ecma;

pub use analyzer::{Ecma418Analyzer, Ecma418Result, analyze_ecma418, time_domain_roughness};
pub use gammatone_bark::{
    ECMA_ALPHA, ECMA_BAND_COUNT, ECMA_DELTA_F0_HZ, GammatoneBankState, ecma_band_center_freqs_hz,
    ecma_bark_to_hz, ecma_critical_bandwidth_hz, ecma_hz_to_bark,
};
pub use jnd::{
    RoughnessAudibilityVerdict, RoughnessStimulusClass, RoughnessVerdict,
    evaluate_roughness_audibility, roughness_audibility_floor_asper, roughness_jnd_ecma_asper,
};
#[allow(deprecated)]
pub use legacy::*;
pub use outer_middle_ear::{
    CalibrationRef, ECMA_SAMPLE_RATE_HZ, EarFieldMode, MAX_SAMPLE_RATE_HZ, MIN_SAMPLE_RATE_HZ,
    OuterMiddleEarFilter, P0_PA, Resampler48k, pascal_scale_factor, validate_sample_rate,
};
pub use sharpness::{
    din45692_weight, noise_sharpness_acum, tonal_sharpness_acum, total_sharpness_acum,
};
pub use tonal_loudness::{TonalLoudnessOutput, TonalLoudnessWorkspace};
