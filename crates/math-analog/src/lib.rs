//! Host-independent analog-style coloration models.
//!
//! This crate intentionally describes mathematical signal models rather than
//! pretending that a generic curve is a physical tube, tape machine, or
//! transformer.  Hardware-specific models belong here only after their
//! coefficients and validation target are documented.
//!
//! The public processing contract is deliberately small: prepare a model for
//! a fixed interleaved layout, reset it deterministically, and process blocks
//! in place. Preparation is the allocation boundary, and steady-state
//! processing does not allocate or change topology.
//!
//! # Example: a memoryless soft-clipping model
//!
//! ```rust
//! use math_audio_analog::{
//!     AnalogProcessor, ProcessSpec, StaticColorModel, StaticCurve,
//!     normalized_soft_clip,
//! };
//!
//! // The curve helper normalizes unit input to 1.0 at the given drive and
//! // saturates large inputs just above that asymptote, 1 / tanh(drive).
//! assert!((normalized_soft_clip(0.0, 4.0)).abs() < 1e-12);
//! assert!((normalized_soft_clip(1.0, 4.0) - 1.0).abs() < 1e-6);
//! assert!((normalized_soft_clip(10.0, 4.0) - 1.0 / 4.0f32.tanh()).abs() < 1e-6);
//! assert!(normalized_soft_clip(0.5, 4.0) > 0.5);
//!
//! // The same curve, as a stateful processor over interleaved buffers.
//! let mut model = StaticColorModel::new(StaticCurve::SoftClipStyle);
//! model
//!     .prepare(ProcessSpec::new(48_000.0, 1, 1024))
//!     .expect("valid process spec");
//! let mut buffer = vec![0.5_f32; 512];
//! model.process_interleaved(&mut buffer, 512).expect("process");
//! assert!(buffer.iter().all(|s| s.is_finite()));
//! assert!(buffer.iter().all(|s| *s < 1.0));
//! ```

mod chain;
mod console_preamp;
mod curves;
mod diode_clipper;
mod effects;
#[cfg(feature = "fitting")]
pub mod fitting;
mod hammerstein;
mod harmonics;
mod level;
mod process;
mod stateful;
mod static_color;
mod tonestack;
mod triode_stage;

pub mod analysis;
pub mod dk;
pub mod faraday;
pub mod hermite_lut;
pub mod oversample;
pub mod stateful_adaa;
pub mod swept_sine;
pub mod wdf;

pub use console_preamp::ConsolePreampModel;
pub use curves::{asymmetric_style, normalized_soft_clip, tape_style, tube_style};
pub use diode_clipper::{DiodeClipperModel, DiodeFlavor};
pub use effects::{
    DefectConfig, DefectState, HysteresisMode, HysteresisState, NonlinearSolveResult,
    PowerSupplySag, SlewRateLimiter, TapeEqCurve, TapeEqPoint, solve_bounded_nonlinear,
};
pub use hammerstein::{
    HammersteinBiquadBranch, HammersteinBranch, HammersteinModel, HammersteinPreFilter,
};
pub use harmonics::{AntiAliasing, HarmonicModel};
pub use level::{
    DEFAULT_REFERENCE_LEVEL_DBFS, calibrated_input_gain, db_to_gain, dbfs_to_vu, gain_to_db,
    vu_to_dbfs,
};
pub use process::{AnalogError, AnalogProcessor, ProcessSpec};
pub use stateful::{TapeModel, TransformerMode, TransformerModel};
pub use static_color::{StaticColorModel, StaticCurve};
pub use tonestack::{ToneStackModel, ToneStackValues};
pub use triode_stage::TriodeStageModel;

/// The model family selected for one prepared processor.
///
/// Dispatch happens once per block.  Each variant owns its sample loop, so
/// there is no virtual dispatch in the realtime path.
#[derive(Debug)]
pub enum AnalogModel {
    /// Controlled second/third-harmonic baseline.
    Harmonics(HarmonicModel),
    /// A bounded memoryless curve, explicitly not a hardware emulation.
    Static(StaticColorModel),
    /// A bounded, user-coefficient parallel-Hammerstein model.
    Hammerstein(HammersteinModel),
    /// A bounded stylized stateful tape-memory target, not a tape emulation.
    Tape(TapeModel),
    /// A bounded stylized stateful transformer-flux target, not a transformer emulation.
    Transformer(TransformerModel),
    /// A stylized Wiener–Hammerstein console/preamp structure.
    ConsolePreamp(ConsolePreampModel),
    /// A Shockley-diode shunt clipper component model.
    DiodeClipper(DiodeClipperModel),
    /// A Koren-12AX7A common-cathode triode stage component model.
    TriodeStage(TriodeStageModel),
    /// An FMV/TMB tone-stack network component model.
    ToneStack(ToneStackModel),
}

impl AnalogModel {
    /// Stable append-only identifiers for serialized model selection.
    pub const HARMONICS_ID: u32 = 0;
    pub const STATIC_ID: u32 = 1;
    pub const HAMMERSTEIN_ID: u32 = 2;
    pub const TAPE_ID: u32 = 3;
    pub const TRANSFORMER_ID: u32 = 4;
    pub const CONSOLE_PREAMP_ID: u32 = 5;
    pub const DIODE_CLIPPER_ID: u32 = 6;
    pub const TRIODE_STAGE_ID: u32 = 7;
    pub const TONE_STACK_ID: u32 = 8;

    /// Decode a serialized model identifier without mutating an existing
    /// model.  Unknown identifiers are rejected rather than guessed.
    pub fn from_id(id: u32) -> Result<Self, AnalogError> {
        match id {
            Self::HARMONICS_ID => Ok(Self::default()),
            Self::STATIC_ID => Ok(Self::Static(StaticColorModel::default())),
            Self::HAMMERSTEIN_ID => Ok(Self::Hammerstein(HammersteinModel::generic_coloration()?)),
            Self::TAPE_ID => Ok(Self::Tape(TapeModel::default())),
            Self::TRANSFORMER_ID => Ok(Self::Transformer(TransformerModel::default())),
            Self::CONSOLE_PREAMP_ID => Ok(Self::ConsolePreamp(ConsolePreampModel::default())),
            Self::DIODE_CLIPPER_ID => Ok(Self::DiodeClipper(DiodeClipperModel::default())),
            Self::TRIODE_STAGE_ID => Ok(Self::TriodeStage(TriodeStageModel::default())),
            Self::TONE_STACK_ID => Ok(Self::ToneStack(ToneStackModel::default())),
            unknown => Err(AnalogError::UnknownModelId(unknown)),
        }
    }

    pub fn model_id(&self) -> u32 {
        match self {
            Self::Harmonics(_) => Self::HARMONICS_ID,
            Self::Static(_) => Self::STATIC_ID,
            Self::Hammerstein(_) => Self::HAMMERSTEIN_ID,
            Self::Tape(_) => Self::TAPE_ID,
            Self::Transformer(_) => Self::TRANSFORMER_ID,
            Self::ConsolePreamp(_) => Self::CONSOLE_PREAMP_ID,
            Self::DiodeClipper(_) => Self::DIODE_CLIPPER_ID,
            Self::TriodeStage(_) => Self::TRIODE_STAGE_ID,
            Self::ToneStack(_) => Self::TONE_STACK_ID,
        }
    }
}

impl Default for AnalogModel {
    fn default() -> Self {
        Self::Harmonics(HarmonicModel::default())
    }
}

impl AnalogProcessor for AnalogModel {
    fn prepare(&mut self, spec: ProcessSpec) -> Result<(), AnalogError> {
        match self {
            Self::Harmonics(model) => model.prepare(spec),
            Self::Static(model) => model.prepare(spec),
            Self::Hammerstein(model) => model.prepare(spec),
            Self::Tape(model) => model.prepare(spec),
            Self::Transformer(model) => model.prepare(spec),
            Self::ConsolePreamp(model) => model.prepare(spec),
            Self::DiodeClipper(model) => model.prepare(spec),
            Self::TriodeStage(model) => model.prepare(spec),
            Self::ToneStack(model) => model.prepare(spec),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Harmonics(model) => model.reset(),
            Self::Static(model) => model.reset(),
            Self::Hammerstein(model) => model.reset(),
            Self::Tape(model) => model.reset(),
            Self::Transformer(model) => model.reset(),
            Self::ConsolePreamp(model) => model.reset(),
            Self::DiodeClipper(model) => model.reset(),
            Self::TriodeStage(model) => model.reset(),
            Self::ToneStack(model) => model.reset(),
        }
    }

    fn process_interleaved(
        &mut self,
        samples: &mut [f32],
        frames: usize,
    ) -> Result<(), AnalogError> {
        let _ftz = math_audio_iir_fir::denormals::ScopedFlushToZero::new();
        match self {
            Self::Harmonics(model) => model.process_interleaved(samples, frames),
            Self::Static(model) => model.process_interleaved(samples, frames),
            Self::Hammerstein(model) => model.process_interleaved(samples, frames),
            Self::Tape(model) => model.process_interleaved(samples, frames),
            Self::Transformer(model) => model.process_interleaved(samples, frames),
            Self::ConsolePreamp(model) => model.process_interleaved(samples, frames),
            Self::DiodeClipper(model) => model.process_interleaved(samples, frames),
            Self::TriodeStage(model) => model.process_interleaved(samples, frames),
            Self::ToneStack(model) => model.process_interleaved(samples, frames),
        }
    }

    fn latency_samples(&self) -> usize {
        match self {
            Self::Harmonics(model) => model.latency_samples(),
            Self::Static(model) => model.latency_samples(),
            Self::Hammerstein(model) => model.latency_samples(),
            Self::Tape(model) => model.latency_samples(),
            Self::Transformer(model) => model.latency_samples(),
            Self::ConsolePreamp(model) => model.latency_samples(),
            Self::DiodeClipper(model) => model.latency_samples(),
            Self::TriodeStage(model) => model.latency_samples(),
            Self::ToneStack(model) => model.latency_samples(),
        }
    }
}
