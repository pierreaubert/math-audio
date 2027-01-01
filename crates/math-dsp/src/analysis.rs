//! FFT-based frequency analysis for recorded signals
//!
//! This module provides functions to analyze recorded audio signals and extract:
//! - Frequency spectrum (magnitude in dBFS)
//! - Phase spectrum (compensated for latency)
//! - Latency estimation via cross-correlation
//! - Microphone compensation for calibrated measurements
//! - Standalone WAV buffer analysis (wav2csv functionality)

use realfft::RealFftPlanner;
use rustfft::FftPlanner;
use std::cell::RefCell;
use std::collections::HashSet;

const MAX_PLANNER_CACHE_ENTRIES: usize = 64;

pub(crate) struct BoundedFftPlanner {
    planner: FftPlanner<f32>,
    sizes: HashSet<usize>,
}

impl BoundedFftPlanner {
    fn new() -> Self {
        Self {
            planner: FftPlanner::new(),
            sizes: HashSet::with_capacity(MAX_PLANNER_CACHE_ENTRIES),
        }
    }

    pub(crate) fn plan_forward(&mut self, size: usize) -> std::sync::Arc<dyn rustfft::Fft<f32>> {
        if !self.sizes.contains(&size) {
            if self.sizes.len() >= MAX_PLANNER_CACHE_ENTRIES {
                self.planner = FftPlanner::new();
                self.sizes.clear();
            }
            self.sizes.insert(size);
        }
        self.planner.plan_fft_forward(size)
    }

    pub(crate) fn plan_inverse(&mut self, size: usize) -> std::sync::Arc<dyn rustfft::Fft<f32>> {
        if !self.sizes.contains(&size) {
            if self.sizes.len() >= MAX_PLANNER_CACHE_ENTRIES {
                self.planner = FftPlanner::new();
                self.sizes.clear();
            }
            self.sizes.insert(size);
        }
        self.planner.plan_fft_inverse(size)
    }
}

pub(crate) struct BoundedRealFftPlanner {
    planner: RealFftPlanner<f32>,
    sizes: HashSet<usize>,
}

impl BoundedRealFftPlanner {
    fn new() -> Self {
        Self {
            planner: RealFftPlanner::new(),
            sizes: HashSet::with_capacity(MAX_PLANNER_CACHE_ENTRIES),
        }
    }

    pub(crate) fn plan_forward(
        &mut self,
        size: usize,
    ) -> std::sync::Arc<dyn realfft::RealToComplex<f32>> {
        if !self.sizes.contains(&size) {
            if self.sizes.len() >= MAX_PLANNER_CACHE_ENTRIES {
                self.planner = RealFftPlanner::new();
                self.sizes.clear();
            }
            self.sizes.insert(size);
        }
        self.planner.plan_fft_forward(size)
    }

    pub(crate) fn plan_inverse(
        &mut self,
        size: usize,
    ) -> std::sync::Arc<dyn realfft::ComplexToReal<f32>> {
        if !self.sizes.contains(&size) {
            if self.sizes.len() >= MAX_PLANNER_CACHE_ENTRIES {
                self.planner = RealFftPlanner::new();
                self.sizes.clear();
            }
            self.sizes.insert(size);
        }
        self.planner.plan_fft_inverse(size)
    }
}

thread_local! {
    static FFT_PLANNER: RefCell<BoundedFftPlanner> = RefCell::new(BoundedFftPlanner::new());
    static REAL_FFT_PLANNER: RefCell<BoundedRealFftPlanner> = RefCell::new(BoundedRealFftPlanner::new());
}

mod analyze;
pub mod analyzer;
mod apply;
mod capture_quality;
mod common_clock;
mod compute;
pub mod ess_decomposition;
mod estimate;
mod interpolate;
mod load;
pub mod lsqr;
mod measurement;
mod microphone_compensation;
mod misc;
pub mod parallel_hammerstein;
mod plan;
pub mod polynomial_convolution;
pub mod right_preconditioner;
mod smooth;
mod sweep_lag;
#[cfg(test)]
mod tests;
mod types;
mod wav_analysis_config;
mod write;

pub use analyze::*;
pub use analyzer::*;
pub use apply::apply_tukey_window;
pub use capture_quality::*;
pub use common_clock::*;
pub use compute::*;
pub use ess_decomposition::{
    DEFAULT_MAX_HARMONIC_ORDER, EssDecomposedIr, EssDecompositionConfig, EssDecompositionWorkspace,
    EssOverlapCollision, EssOverlapMatrices, EssScheduleChannel, EssSweepParams, EssWindowExtent,
    NUM_ZWICKER_BARK_BANDS, check_overlap_non_collision, compute_overlap_incidence_matrices,
    decompose_overlapping_ess, decompose_overlapping_ess_recording,
    decompose_overlapping_ess_with_workspace, ess_harmonic_offset_samples,
    ess_harmonic_offset_seconds, ess_harmonic_offsets_samples, max_collision_free_overlap_ratio,
};
pub use estimate::*;
pub use measurement::*;
pub use microphone_compensation::*;
pub use misc::*;
#[doc(inline)]
pub use parallel_hammerstein::{
    CapturedTrainingOutput, DesignNumericalDiagnostics, DesignNumericalStatus,
    DesignResourceEstimate, FitRecordDiagnostics, FitSolverStop, FitUnavailable,
    FitUnavailableReason, HeldOutRecord, ParallelHammersteinCandidate,
    ParallelHammersteinFitOptions, ParallelHammersteinOutcome, PolynomialFitDiagnostics,
    PolynomialFitError, PreparedParallelHammersteinDesign, QualificationStatus, SolverDiagnostics,
    TrainingInputReference, fit_parallel_hammerstein, fit_parallel_hammerstein_reusing_design,
    prepare_parallel_hammerstein_design,
};
pub(crate) use plan::deconvolve_sweep_f64_spectrum;
pub use plan::*;
pub use smooth::*;
#[doc(inline)]
pub use sweep_lag::{MIN_SWEEP_LAG_CONFIDENCE, estimate_sweep_lag_with_confidence};
pub use types::*;
pub use wav_analysis_config::*;
pub use write::*;
