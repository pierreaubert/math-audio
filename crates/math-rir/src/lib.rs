//! # math-rir: Room Impulse Response Analysis
//!
//! Two complementary analysis paths on a Room Impulse Response (RIR):
//!
//! 1. **SSIR segmentation** ([`analyze_rir`], [`analyze_srir`]) — Spatial
//!    Segmentation of the early RIR into consecutive sound events
//!    (direct sound + reflections), based on Pawlak & Lee, *Spatial
//!    segmentation of impulse response for room reflection analysis and
//!    auralization*, Applied Acoustics 249 (2026).
//! 2. **ISO 3382 room-acoustic metrics** ([`analyze_iso3382`],
//!    [`analyze_iso3382_octaves`], [`analyze_iso3382_third_octaves`]) —
//!    EDT, T20, T30, C50, C80, D50, Centre time (Ts) computed from a
//!    Schroeder backward integration, with optional per-octave or
//!    per-third-octave filtering using zero-phase Butterworth bandpasses.
//!
//! ## Overview
//!
//! The SSIR method segments a Room Impulse Response (RIR) into consecutive,
//! variable-length sound events (direct sound + early reflections), each with
//! a constant direction of arrival (DOA). This preserves the full temporal
//! energy profile while enabling per-reflection manipulation.
//!
//! The ISO 3382 path treats the whole RIR as one signal and reports the
//! classical reverberation/clarity parameters that listening rooms and
//! performance spaces are measured against.
//!
//! ## Usage
//!
//! ```rust
//! use math_rir::{analyze_rir, analyze_iso3382, analyze_iso3382_octaves, SsirConfig};
//!
//! let rir: Vec<f32> = load_impulse_response(); // your RIR data
//! let sr = 48000.0;
//!
//! // 1) SSIR segmentation — per-reflection geometry.
//! let result = analyze_rir(&rir, &SsirConfig::new(sr));
//! println!("Detected {} events ({} reflections)",
//!     result.num_events(), result.num_reflections());
//!
//! // 2) ISO 3382 broadband metrics.
//! let m = analyze_iso3382(&rir, sr);
//! println!("T30 = {:.2}s, EDT = {:.2}s, C80 = {:.1} dB, Ts = {:.0} ms",
//!     m.t30_s, m.edt_s, m.c80_db, m.ts_s * 1000.0);
//!
//! // 3) Per-octave-band ISO 3382 metrics (125 Hz … 8 kHz).
//! for (fc, m) in analyze_iso3382_octaves(&rir, sr) {
//!     println!("  {:>5.0} Hz: T30={:.2}s C50={:.1}dB", fc, m.t30_s, m.c50_db);
//! }
//! # fn load_impulse_response() -> Vec<f32> { vec![0.0; 4800] }
//! ```

pub use bands::{
    BandAnalysisContext, BandWidth, BandpassWorkspace, ISO_OCTAVE_CENTERS_HZ,
    ISO_THIRD_OCTAVE_CENTERS_HZ, analyze_iso3382_bands, analyze_iso3382_octaves,
    analyze_iso3382_third_octaves, bandpass,
};
pub use config::SsirConfig;
pub use continuous_krr::{
    ContinuousWaveKrr, FallbackStrategy, KrrConfig, MovingMicData, SolverStrategyUsed,
    StationaryRirObservation, sine_integral_si, spacetime_kernel,
};
pub use math_audio_iir_fir::filtfilt;
pub use metrics::{
    AdaptiveRtConfig, AdaptiveRtEstimate, DecayCurve, DecayWorkspace, Iso3382Metrics,
    Iso3382QualityVerdict, analyze_iso3382, analyze_iso3382_bands_with_contexts,
    analyze_iso3382_with_workspace, compute_adaptive_t20_td, compute_adaptive_t20_td_from_curve,
    compute_adaptive_t20_td_octaves, estimate_noise_cutoff, schroeder_curve,
};
pub use modal_lscf::{
    LscfConfig, LscfWorkspace, MimoModalBasis, ModalPole, extract_mimo_modal_basis,
    extract_mimo_modal_basis_with_workspace,
};
pub use multi_slope::{DecaySlope, MultiSlopeConfig, MultiSlopeResult, estimate_multi_slope_decay};
pub use types::{RirSegment, SsirResult};

pub mod bands;
mod config;
pub mod continuous_krr;
mod detection;
pub mod metrics;
mod mixing_time;
pub mod modal_lscf;
pub mod multi_slope;
pub mod report;
mod segmentation;
pub mod sti;
pub mod sti_direct;
mod types;

#[path = "lib/analyze.rs"]
mod analyze;
#[path = "lib/misc.rs"]
mod misc;
#[cfg(test)]
#[path = "lib/tests.rs"]
mod tests;

pub use analyze::*;

/// Validate that a room impulse response buffer and its sample rate are usable
/// for finite numerical analysis.
#[inline]
pub(crate) fn is_valid_rir(rir: &[f32], sample_rate: f64) -> bool {
    !rir.is_empty()
        && sample_rate.is_finite()
        && sample_rate > 0.0
        && rir.iter().all(|s| s.is_finite())
}
