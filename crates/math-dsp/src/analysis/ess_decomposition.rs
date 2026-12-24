//! Overlapping exponential sine sweep (ESS) harmonic subtraction and
//! deconvolved Bark-band SNR estimation.
//!
//! Implements the deterministic component-separation framework of
//! Azaripasand & Seeber (Forum Acusticum 2026, paper `000867`):
//! - Exact harmonic arrival offsets `Delta t_k = -T * ln(k) / ln(f2 / f1)` (Eq. 3).
//! - Neighbor-overlap incidence matrices `N_IR` and `N_H^(k)` (Eq. 6-9),
//!   collision checking, and collision-free maximum overlap ratio search.
//! - Progressive regularized least-squares template subtraction
//!   `h_noise = h - h_main - h_harm - h_main,neighbors - h_harm,neighbors`
//!   via `nalgebra` and pre-allocated workspace scratch buffers (Eq. 10-11).
//! - Wideband and 24-band Zwicker critical-band (Bark) energy-based SNR
//!   integration alongside harmonic-to-linear energy ratio.

#![forbid(unsafe_code)]

use super::capture_quality::ZWICKER_BARK_BAND_EDGES_HZ;
use nalgebra::{DMatrix, DVector};
use num_complex::Complex64;
use rustfft::FftPlanner;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::fmt;

/// Default maximum harmonic distortion order modeled (`k = 2..=10`).
pub const DEFAULT_MAX_HARMONIC_ORDER: usize = 10;

/// Number of Zwicker critical bands integrated for Bark-band SNR.
pub const NUM_ZWICKER_BARK_BANDS: usize = 24;

const MIN_ENERGY: f64 = 1e-30;
const MAX_FINITE_SNR_DB: f64 = 120.0;

/// Scheduled sweep excitation entry for one playback channel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EssScheduleChannel {
    /// Identifier of the loudspeaker or excitation channel.
    pub channel_id: String,
    /// Sample index at which this channel's sweep playback begins.
    pub start_sample: usize,
}

/// Decomposed impulse response and energy-based quality metrics for one channel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EssDecomposedIr {
    /// Cleaned linear impulse response with overlapping neighbor and harmonic
    /// interference subtracted.
    pub linear_ir: Vec<f64>,
    /// Ratio of total estimated harmonic distortion energy (`k = 2..=K`) to
    /// linear impulse response energy.
    pub harmonic_energy_ratio: f64,
    /// Wideband energy-based SNR in dB (`10 * log10(E_main / E_noise)`).
    pub broadband_snr_db: f64,
    /// Energy-based SNR in dB across each of the 24 Zwicker Bark bands.
    pub bark_snr_db: [Option<f64>; 24],
}

/// Exponential sine sweep stimulus parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EssSweepParams {
    /// Start frequency in Hz (`> 0.0`).
    pub f1_hz: f64,
    /// Stop frequency in Hz (`> f1_hz`, `<= sample_rate_hz / 2.0`).
    pub f2_hz: f64,
    /// Sweep duration `T` in seconds (`> 0.0`).
    pub duration_s: f64,
    /// Sample rate in Hz (`> 0.0`).
    pub sample_rate_hz: f64,
    /// Maximum harmonic order `K` (`>= 2`, default `10`).
    pub max_harmonic_order: usize,
}

impl EssSweepParams {
    /// Create validated sweep parameters with default `K = 10` harmonic modeling.
    ///
    /// # Errors
    /// Returns an error if frequencies, duration, or sample rate are invalid.
    pub fn new(
        f1_hz: f64,
        f2_hz: f64,
        duration_s: f64,
        sample_rate_hz: f64,
    ) -> Result<Self, String> {
        let params = Self {
            f1_hz,
            f2_hz,
            duration_s,
            sample_rate_hz,
            max_harmonic_order: DEFAULT_MAX_HARMONIC_ORDER,
        };
        params.validate()?;
        Ok(params)
    }

    /// Override the maximum modeled harmonic distortion order `K` (`>= 2`).
    ///
    /// # Errors
    /// Returns an error if `max_harmonic_order < 2`.
    pub fn with_max_harmonic_order(mut self, max_harmonic_order: usize) -> Result<Self, String> {
        if max_harmonic_order < 2 {
            return Err("ess_decomposition: max_harmonic_order must be at least 2".to_string());
        }
        self.max_harmonic_order = max_harmonic_order;
        Ok(self)
    }

    /// Validate sweep parameters.
    ///
    /// # Errors
    /// Returns an error when any parameter is non-finite or out of physical range.
    pub fn validate(&self) -> Result<(), String> {
        if !self.sample_rate_hz.is_finite() || self.sample_rate_hz <= 0.0 {
            return Err(
                "ess_decomposition: sample_rate_hz must be positive and finite".to_string(),
            );
        }
        if !self.duration_s.is_finite() || self.duration_s <= 0.0 {
            return Err("ess_decomposition: duration_s must be positive and finite".to_string());
        }
        if !self.f1_hz.is_finite()
            || !self.f2_hz.is_finite()
            || self.f1_hz <= 0.0
            || self.f2_hz <= self.f1_hz
        {
            return Err(
                "ess_decomposition: sweep frequencies must satisfy 0 < f1_hz < f2_hz".into(),
            );
        }
        if self.f2_hz > self.sample_rate_hz * 0.5 + 1e-6 {
            return Err("ess_decomposition: f2_hz must not exceed Nyquist".to_string());
        }
        if self.max_harmonic_order < 2 {
            return Err("ess_decomposition: max_harmonic_order must be at least 2".to_string());
        }
        Ok(())
    }

    /// Sweep excitation length `N_sweep = round(T * f_s)` in samples.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "duration_s and sample_rate_hz are positive and clamped before conversion"
    )]
    pub fn sweep_len_samples(&self) -> usize {
        if !self.duration_s.is_finite()
            || !self.sample_rate_hz.is_finite()
            || self.duration_s <= 0.0
            || self.sample_rate_hz <= 0.0
        {
            return 0;
        }
        (self.duration_s * self.sample_rate_hz).round().max(1.0) as usize
    }
}

/// Signed half-widths `[p - pre_samples, p + post_samples]` around an impulse peak `p`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EssWindowExtent {
    /// Samples before the nominal peak/start position (`L_1`).
    pub pre_samples: usize,
    /// Samples after the nominal peak/start position (`L_2`).
    pub post_samples: usize,
}

impl EssWindowExtent {
    /// Causal window `[p, p + len - 1]` (`pre_samples = 0`).
    #[must_use]
    pub const fn causal(len_samples: usize) -> Self {
        Self {
            pre_samples: 0,
            post_samples: len_samples.saturating_sub(1),
        }
    }

    /// Symmetric centered window of total width `len_samples`.
    #[must_use]
    pub const fn symmetric(len_samples: usize) -> Self {
        let total = if len_samples == 0 { 1 } else { len_samples };
        let pre = (total - 1) / 2;
        let post = total - 1 - pre;
        Self {
            pre_samples: pre,
            post_samples: post,
        }
    }

    /// Total sample count covered by `[p - pre_samples, p + post_samples]`.
    #[must_use]
    pub const fn total_len(self) -> usize {
        self.pre_samples + 1 + self.post_samples
    }
}

/// Neighbor-overlap incidence matrices `N_IR` and `N_H^(k)` (`000867` §2.5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EssOverlapMatrices {
    /// `n_ir[i][j]` is `true` when neighbor `j != i`'s linear IR overlaps `Omega_i`.
    pub n_ir: Vec<Vec<bool>>,
    /// `n_h[k - 2][i][j]` is `true` when channel `j`'s `k`-th harmonic overlaps `Omega_i`.
    pub n_h: Vec<Vec<Vec<bool>>>,
    /// Lowest modeled harmonic order (`2`).
    pub min_harmonic_order: usize,
    /// Highest modeled harmonic order `K`.
    pub max_harmonic_order: usize,
}

impl EssOverlapMatrices {
    /// Return the `N_H^(k)` matrix for harmonic order `k` (`2 <= k <= K`).
    #[must_use]
    pub fn harmonic_matrix(&self, order: usize) -> Option<&[Vec<bool>]> {
        if order < self.min_harmonic_order || order > self.max_harmonic_order {
            return None;
        }
        self.n_h
            .get(order - self.min_harmonic_order)
            .map(Vec::as_slice)
    }
}

/// Collision detected between a channel's target IR window and another component.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EssOverlapCollision {
    /// Index of the affected channel `i`.
    pub target_channel_idx: usize,
    /// Identifier of the affected channel `i`.
    pub target_channel_id: String,
    /// Index of the interfering channel `j`.
    pub interfering_channel_idx: usize,
    /// Identifier of the interfering channel `j`.
    pub interfering_channel_id: String,
    /// `None` if linear-IR collision (`N_IR`), or `Some(k)` for harmonic order `k`.
    pub harmonic_order: Option<usize>,
}

impl fmt::Display for EssOverlapCollision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.harmonic_order {
            None => write!(
                f,
                "linear IR collision: channel '{}' (#{}) overlaps channel '{}' (#{})",
                self.interfering_channel_id,
                self.interfering_channel_idx,
                self.target_channel_id,
                self.target_channel_idx
            ),
            Some(order) => write!(
                f,
                "harmonic order {order} collision: channel '{}' (#{}) overlaps channel '{}' (#{})",
                self.interfering_channel_id,
                self.interfering_channel_idx,
                self.target_channel_id,
                self.target_channel_idx
            ),
        }
    }
}

impl std::error::Error for EssOverlapCollision {}

/// Configuration for progressive regularized LS ESS decomposition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EssDecompositionConfig {
    /// Exponential sweep parameters.
    pub sweep: EssSweepParams,
    /// Length `N_IR` of each extracted linear impulse response in samples.
    pub ir_len_samples: usize,
    /// Window extent around each harmonic peak `p_j + Delta n_k`.
    pub harmonic_extent: EssWindowExtent,
    /// Relative Tikhonov regularization `lambda` applied to `A^T A`.
    pub tikhonov_lambda: f64,
    /// Optional integer lag-shift radius `r` around each template (`0` uses `[T, H(T)]`,
    /// `r > 0` adds shifted taps `[-r..=r]` to capture dispersive harmonic kernels).
    pub template_shift_radius: usize,
    /// Whether `deconvolved_ir` uses circular FFT indexing (`true`) or linear indexing (`false`).
    pub circular_deconvolution: bool,
}

impl EssDecompositionConfig {
    /// Create a default configuration for the given sweep and IR length.
    #[must_use]
    pub fn new(sweep: EssSweepParams, ir_len_samples: usize) -> Self {
        let harm_len = ir_len_samples.clamp(16, 512);
        Self {
            sweep,
            ir_len_samples,
            harmonic_extent: EssWindowExtent::symmetric(harm_len),
            tikhonov_lambda: 1e-6,
            template_shift_radius: 0,
            circular_deconvolution: true,
        }
    }

    /// Override the harmonic extraction window extent `Gamma_{j,k}`.
    #[must_use]
    pub const fn with_harmonic_extent(mut self, harmonic_extent: EssWindowExtent) -> Self {
        self.harmonic_extent = harmonic_extent;
        self
    }

    /// Override the Tikhonov regularization factor `lambda`.
    #[must_use]
    pub const fn with_tikhonov_lambda(mut self, tikhonov_lambda: f64) -> Self {
        self.tikhonov_lambda = tikhonov_lambda;
        self
    }

    /// Override the template tap shift radius (`0` = phase/quadrature pair only).
    #[must_use]
    pub const fn with_template_shift_radius(mut self, radius: usize) -> Self {
        self.template_shift_radius = radius;
        self
    }

    /// Set circular vs linear deconvolution indexing.
    #[must_use]
    pub const fn with_circular_deconvolution(mut self, circular: bool) -> Self {
        self.circular_deconvolution = circular;
        self
    }
}

/// Pre-allocated reusable workspace for [`decompose_overlapping_ess_with_workspace`]
/// and [`decompose_overlapping_ess_recording`].
pub struct EssDecompositionWorkspace {
    a_data: Vec<f64>,
    ata_data: Vec<f64>,
    rhs_data: Vec<f64>,
    segment: Vec<f64>,
    residual: Vec<f64>,
    clean_ir: Vec<f64>,
    noise_ir: Vec<f64>,
    harm_buf: Vec<f64>,
    template_work: Vec<f64>,
    template_re: Vec<f64>,
    template_im: Vec<f64>,
    shifted_templates: Vec<ShiftedTemplatePair>,
    self_templates: Vec<Vec<f64>>,
    hilbert_buf: Vec<Complex64>,
    snr_fft_main: Vec<Complex64>,
    snr_fft_noise: Vec<Complex64>,
    main_psd: Vec<f64>,
    noise_psd: Vec<f64>,
    deconv_fft_y: Vec<Complex64>,
    deconv_fft_x: Vec<Complex64>,
    deconv_ir: Vec<f64>,
    fft_planner: FftPlanner<f64>,
}

impl fmt::Debug for EssDecompositionWorkspace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EssDecompositionWorkspace")
            .field("a_data_cap", &self.a_data.capacity())
            .field("segment_cap", &self.segment.capacity())
            .field("snr_fft_cap", &self.snr_fft_main.capacity())
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone)]
struct ShiftedTemplatePair {
    re: Vec<f64>,
    im: Vec<f64>,
    pre_pad: usize,
}

impl Default for EssDecompositionWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl EssDecompositionWorkspace {
    /// Construct an empty reusable workspace (grows on first use and reuses capacity).
    #[must_use]
    pub fn new() -> Self {
        Self {
            a_data: Vec::new(),
            ata_data: Vec::new(),
            rhs_data: Vec::new(),
            segment: Vec::new(),
            residual: Vec::new(),
            clean_ir: Vec::new(),
            noise_ir: Vec::new(),
            harm_buf: Vec::new(),
            template_work: Vec::new(),
            template_re: Vec::new(),
            template_im: Vec::new(),
            shifted_templates: Vec::new(),
            self_templates: Vec::new(),
            hilbert_buf: Vec::new(),
            snr_fft_main: Vec::new(),
            snr_fft_noise: Vec::new(),
            main_psd: Vec::new(),
            noise_psd: Vec::new(),
            deconv_fft_y: Vec::new(),
            deconv_fft_x: Vec::new(),
            deconv_ir: Vec::new(),
            fft_planner: FftPlanner::<f64>::new(),
        }
    }

    /// Pre-allocate workspace buffers up front for hot-loop zero-allocation reuse.
    #[must_use]
    pub fn with_capacity(max_window_len: usize, max_cols: usize, max_snr_fft: usize) -> Self {
        let mut ws = Self::new();
        ws.a_data.reserve(max_window_len * max_cols);
        ws.ata_data.reserve(max_cols * max_cols);
        ws.rhs_data.reserve(max_cols);
        ws.segment.reserve(max_window_len);
        ws.residual.reserve(max_window_len);
        ws.clean_ir.reserve(max_window_len);
        ws.noise_ir.reserve(max_window_len);
        ws.harm_buf.reserve(max_window_len);
        ws.snr_fft_main.reserve(max_snr_fft);
        ws.snr_fft_noise.reserve(max_snr_fft);
        ws.main_psd.reserve(max_snr_fft / 2 + 1);
        ws.noise_psd.reserve(max_snr_fft / 2 + 1);
        ws
    }
}

/// Compute exact harmonic arrival offset `Delta t_k = -T * ln(k) / ln(f2 / f1)` in seconds (`000867` Eq. 3).
///
/// For `harmonic_order == 1` returns `0.0`. For `harmonic_order >= 2` returns a strictly negative offset.
///
/// # Errors
/// Returns an error if `harmonic_order == 0` or sweep parameters are invalid.
pub fn ess_harmonic_offset_seconds(
    f1_hz: f64,
    f2_hz: f64,
    duration_s: f64,
    harmonic_order: usize,
) -> Result<f64, String> {
    if harmonic_order == 0 {
        return Err("ess_decomposition: harmonic_order must be >= 1".to_string());
    }
    if !f1_hz.is_finite() || !f2_hz.is_finite() || f1_hz <= 0.0 || f2_hz <= f1_hz {
        return Err("ess_decomposition: sweep frequencies must satisfy 0 < f1_hz < f2_hz".into());
    }
    if !duration_s.is_finite() || duration_s <= 0.0 {
        return Err("ess_decomposition: duration_s must be positive and finite".to_string());
    }
    if harmonic_order == 1 {
        return Ok(0.0);
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "harmonic_order is a small integer harmonic index"
    )]
    let order_f = harmonic_order as f64;
    Ok(-duration_s * order_f.ln() / (f2_hz / f1_hz).ln())
}

/// Compute exact fractional harmonic offset in samples (`Delta t_k * f_s`).
///
/// # Errors
/// Returns an error if parameters are invalid or `sample_rate_hz <= 0.0`.
pub fn ess_harmonic_offset_exact_samples(
    f1_hz: f64,
    f2_hz: f64,
    duration_s: f64,
    sample_rate_hz: f64,
    harmonic_order: usize,
) -> Result<f64, String> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err("ess_decomposition: sample_rate_hz must be positive and finite".to_string());
    }
    let dt_s = ess_harmonic_offset_seconds(f1_hz, f2_hz, duration_s, harmonic_order)?;
    Ok(dt_s * sample_rate_hz)
}

/// Compute rounded discrete harmonic arrival offset `Delta n_k` in samples (`000867` Eq. 3).
///
/// # Errors
/// Returns an error if parameters are invalid or offset overflows `isize`.
#[allow(
    clippy::cast_possible_truncation,
    reason = "sample offsets for physical audio sweeps fit within isize"
)]
pub fn ess_harmonic_offset_samples(
    f1_hz: f64,
    f2_hz: f64,
    duration_s: f64,
    sample_rate_hz: f64,
    harmonic_order: usize,
) -> Result<isize, String> {
    let exact = ess_harmonic_offset_exact_samples(
        f1_hz,
        f2_hz,
        duration_s,
        sample_rate_hz,
        harmonic_order,
    )?;
    Ok(exact.round() as isize)
}

/// Compute harmonic offsets `[(2, dn_2), ..., (K, dn_K)]` for `sweep`.
///
/// # Errors
/// Returns an error if `sweep` fails validation.
pub fn ess_harmonic_offsets_samples(sweep: &EssSweepParams) -> Result<Vec<(usize, isize)>, String> {
    sweep.validate()?;
    let mut offsets = Vec::with_capacity(sweep.max_harmonic_order - 1);
    for order in 2..=sweep.max_harmonic_order {
        let dn = ess_harmonic_offset_samples(
            sweep.f1_hz,
            sweep.f2_hz,
            sweep.duration_s,
            sweep.sample_rate_hz,
            order,
        )?;
        offsets.push((order, dn));
    }
    Ok(offsets)
}

#[derive(Debug, Clone, Copy)]
struct SignedInterval {
    left: isize,
    right: isize,
}

impl SignedInterval {
    const fn from_center(center: isize, extent: EssWindowExtent) -> Self {
        #[allow(
            clippy::cast_possible_wrap,
            reason = "window extents fit comfortably within isize"
        )]
        let pre = extent.pre_samples as isize;
        #[allow(
            clippy::cast_possible_wrap,
            reason = "window extents fit comfortably within isize"
        )]
        let post = extent.post_samples as isize;
        Self {
            left: center.saturating_sub(pre),
            right: center.saturating_add(post),
        }
    }

    const fn overlaps(self, other: Self) -> bool {
        self.left <= other.right && self.right >= other.left
    }
}

/// Build the neighbor-overlap incidence matrices `N_IR` and `N_H^(k)` (`000867` §2.5, Eq. 6-9).
///
/// # Errors
/// Returns an error if `sweep` is invalid.
#[allow(
    clippy::cast_possible_wrap,
    reason = "audio sample positions fit within isize"
)]
pub fn compute_overlap_incidence_matrices(
    schedule: &[EssScheduleChannel],
    sweep: &EssSweepParams,
    linear_extent: EssWindowExtent,
    harmonic_extent: EssWindowExtent,
) -> Result<EssOverlapMatrices, String> {
    sweep.validate()?;
    let n_ch = schedule.len();
    let offsets = ess_harmonic_offsets_samples(sweep)?;
    let n_orders = offsets.len();

    let omegas: Vec<SignedInterval> = schedule
        .iter()
        .map(|ch| SignedInterval::from_center(ch.start_sample as isize, linear_extent))
        .collect();

    let mut n_ir = vec![vec![false; n_ch]; n_ch];
    for (i, omega_i) in omegas.iter().enumerate() {
        for (j, gamma_j) in omegas.iter().enumerate() {
            if i != j && gamma_j.overlaps(*omega_i) {
                n_ir[i][j] = true;
            }
        }
    }

    let mut harm_mats = vec![vec![vec![false; n_ch]; n_ch]; n_orders];
    for (k_idx, &(_, dn_k)) in offsets.iter().enumerate() {
        for (j, ch_j) in schedule.iter().enumerate() {
            let center = (ch_j.start_sample as isize).saturating_add(dn_k);
            let gamma_jk = SignedInterval::from_center(center, harmonic_extent);
            for (i, omega_i) in omegas.iter().enumerate() {
                if gamma_jk.overlaps(*omega_i) {
                    harm_mats[k_idx][i][j] = true;
                }
            }
        }
    }

    Ok(EssOverlapMatrices {
        n_ir,
        n_h: harm_mats,
        min_harmonic_order: 2,
        max_harmonic_order: sweep.max_harmonic_order,
    })
}

/// Verify that no channel's target linear IR window `[p_i, p_i + N_IR - 1]` is
/// overlapped by another channel's linear IR (`N_IR`) or any harmonic (`N_H^(k)`).
///
/// # Errors
/// Returns [`EssOverlapCollision`] identifying the first colliding target/interfering pair.
pub fn check_overlap_non_collision(
    schedule: &[EssScheduleChannel],
    sweep: &EssSweepParams,
    ir_len_samples: usize,
    harmonic_extent: EssWindowExtent,
) -> Result<(), EssOverlapCollision> {
    if ir_len_samples == 0 || sweep.validate().is_err() {
        let ch0 = schedule
            .first()
            .map_or_else(String::new, |c| c.channel_id.clone());
        return Err(EssOverlapCollision {
            target_channel_idx: 0,
            target_channel_id: ch0.clone(),
            interfering_channel_idx: 0,
            interfering_channel_id: ch0,
            harmonic_order: None,
        });
    }
    if schedule.is_empty() {
        return Ok(());
    }

    let linear_extent = EssWindowExtent::causal(ir_len_samples);
    let matrices =
        compute_overlap_incidence_matrices(schedule, sweep, linear_extent, harmonic_extent)
            .map_err(|_err| EssOverlapCollision {
                target_channel_idx: 0,
                target_channel_id: schedule[0].channel_id.clone(),
                interfering_channel_idx: 0,
                interfering_channel_id: schedule[0].channel_id.clone(),
                harmonic_order: None,
            })?;

    for (i, ch_i) in schedule.iter().enumerate() {
        for (j, ch_j) in schedule.iter().enumerate() {
            if matrices.n_ir[i][j] {
                return Err(EssOverlapCollision {
                    target_channel_idx: i,
                    target_channel_id: ch_i.channel_id.clone(),
                    interfering_channel_idx: j,
                    interfering_channel_id: ch_j.channel_id.clone(),
                    harmonic_order: None,
                });
            }
        }
        for (k_idx, mat_k) in matrices.n_h.iter().enumerate() {
            let order = matrices.min_harmonic_order + k_idx;
            for (j, ch_j) in schedule.iter().enumerate() {
                if mat_k[i][j] {
                    return Err(EssOverlapCollision {
                        target_channel_idx: i,
                        target_channel_id: ch_i.channel_id.clone(),
                        interfering_channel_idx: j,
                        interfering_channel_id: ch_j.channel_id.clone(),
                        harmonic_order: Some(order),
                    });
                }
            }
        }
    }

    Ok(())
}

/// Find the largest collision-free sweep `overlap_ratio` in `(0.0, 0.5]` for
/// `num_channels >= 2`, or `None` if `num_channels < 2` or no positive overlap
/// avoids collisions.
///
/// Sweep step between consecutive channels is `Delta P = round(N_sweep * (1 - r))`.
#[must_use]
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "exact integer interval bounds over sweep sample indices"
)]
pub fn max_collision_free_overlap_ratio(
    num_channels: usize,
    sweep: &EssSweepParams,
    ir_len_samples: usize,
    harmonic_extent: EssWindowExtent,
) -> Option<f64> {
    if num_channels < 2 || ir_len_samples == 0 || sweep.validate().is_err() {
        return None;
    }
    let n_sweep = sweep.sweep_len_samples();
    if n_sweep < 2 {
        return None;
    }
    let offsets = ess_harmonic_offsets_samples(sweep).ok()?;

    let l1 = harmonic_extent.pre_samples as isize;
    let l2 = harmonic_extent.post_samples as isize;
    let ir_end = (ir_len_samples - 1) as isize;

    // Self-harmonics (m = 0) cannot be resolved by changing channel spacing.
    for &(_, dn_k) in &offsets {
        if dn_k + l2 >= 0 && dn_k - l1 <= ir_end {
            return None;
        }
    }

    // Build forbidden step intervals for Delta P = p_{i+1} - p_i.
    // Linear-linear: Delta P < ir_len_samples is forbidden.
    let mut forbidden: Vec<(usize, usize)> =
        Vec::with_capacity(1 + (num_channels - 1) * offsets.len());
    if ir_len_samples > 1 {
        forbidden.push((1, ir_len_samples - 1));
    }

    // Harmonic-linear for relative channel offset m = 1..num_channels:
    // Gamma_{j,k} overlaps Omega_i iff:
    //   m * Delta P in [-l2 - dn_k, ir_end + l1 - dn_k]  (for j > i)
    // For j < i, p_j < p_i and dn_k < 0, so p_j + dn_k < p_i; we still check m < 0
    // via symmetric interval: -m * Delta P in [-l2 - dn_k, ir_end + l1 - dn_k]
    // <=> m * Delta P in [-ir_end - l1 + dn_k, l2 + dn_k], which is negative when dn_k + l2 < 0,
    // except if dn_k + l2 >= 0 (already caught by m=0!). Still include m < 0 defensively.
    for m in 1..num_channels {
        let m_i = m as isize;
        for &(_, dn_k) in &offsets {
            // Case j > i (+m)
            let num_lo = -l2 - dn_k;
            let num_hi = ir_end + l1 - dn_k;
            let lo = ceil_div_isize(num_lo, m_i);
            let hi = num_hi.div_euclid(m_i);
            if lo <= hi && hi >= 1 {
                forbidden.push((lo.max(1) as usize, hi as usize));
            }
            // Case j < i (-m)
            let neg_lo = -ir_end - l1 + dn_k;
            let neg_hi = l2 + dn_k;
            let lo_neg = ceil_div_isize(neg_lo, m_i);
            let hi_neg = neg_hi.div_euclid(m_i);
            if lo_neg <= hi_neg && hi_neg >= 1 {
                forbidden.push((lo_neg.max(1) as usize, hi_neg as usize));
            }
        }
    }

    forbidden.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(forbidden.len());
    for (lo, hi) in forbidden {
        if let Some(last) = merged.last_mut()
            && lo <= last.1.saturating_add(1)
        {
            last.1 = last.1.max(hi);
        } else {
            merged.push((lo, hi));
        }
    }

    // Smallest step consistent with r <= 0.5:
    let dp_min = ((n_sweep as f64) * 0.5).round().max(1.0) as usize;
    let dp_max = n_sweep - 1;
    if dp_min > dp_max {
        return None;
    }

    let mut candidate_dp = dp_min;
    for (lo, hi) in merged {
        if candidate_dp < lo {
            break;
        }
        if candidate_dp <= hi {
            candidate_dp = hi.saturating_add(1);
        }
    }

    while candidate_dp <= dp_max {
        let ratio = (1.0 - (candidate_dp as f64) / (n_sweep as f64)).min(0.5);
        if ratio <= 0.0 {
            return None;
        }
        // Verify exact rounded schedule passes `check_overlap_non_collision`.
        let step_check = ((n_sweep as f64) * (1.0 - ratio)).round().max(1.0) as usize;
        let test_schedule: Vec<EssScheduleChannel> = (0..num_channels)
            .map(|idx| EssScheduleChannel {
                channel_id: format!("ch_{idx}"),
                start_sample: idx * step_check,
            })
            .collect();
        if check_overlap_non_collision(&test_schedule, sweep, ir_len_samples, harmonic_extent)
            .is_ok()
        {
            return Some(ratio);
        }
        candidate_dp += 1;
    }

    None
}

const fn ceil_div_isize(num: isize, den: isize) -> isize {
    let q = num.div_euclid(den);
    let r = num.rem_euclid(den);
    if r == 0 { q } else { q + 1 }
}

/// Decompose an overlapping (or single-channel) deconvolved ESS timeline into
/// cleaned linear IRs, harmonic energy ratios, wideband SNR, and 24 Zwicker Bark SNRs.
///
/// Convenience wrapper allocating a fresh [`EssDecompositionWorkspace`]. For repeated
/// calls or hot paths, reuse a workspace via [`decompose_overlapping_ess_with_workspace`].
///
/// # Errors
/// Returns an error if inputs are empty, non-finite, or fail configuration validation.
pub fn decompose_overlapping_ess(
    deconvolved_ir: &[f64],
    schedule: &[EssScheduleChannel],
    config: &EssDecompositionConfig,
    reference_ir: Option<&[f64]>,
) -> Result<Vec<EssDecomposedIr>, String> {
    let mut workspace = EssDecompositionWorkspace::new();
    decompose_overlapping_ess_with_workspace(
        deconvolved_ir,
        schedule,
        config,
        reference_ir,
        &mut workspace,
    )
}

/// Decompose a recorded multi-channel overlapping ESS measurement from the raw
/// time-domain `recording` and emitted `reference_sweep`, using pre-allocated
/// buffers in `workspace`.
///
/// # Errors
/// Returns an error if signals are empty, non-finite, shorter than `reference_sweep`,
/// or fail configuration validation.
pub fn decompose_overlapping_ess_recording(
    recording: &[f64],
    reference_sweep: &[f64],
    schedule: &[EssScheduleChannel],
    config: &EssDecompositionConfig,
    reference_ir: Option<&[f64]>,
    workspace: &mut EssDecompositionWorkspace,
) -> Result<Vec<EssDecomposedIr>, String> {
    if recording.is_empty() || reference_sweep.is_empty() {
        return Err("ess_decomposition: recording and reference_sweep must be non-empty".into());
    }
    if recording.len() < reference_sweep.len() {
        return Err(
            "ess_decomposition: recording must be at least as long as reference_sweep".into(),
        );
    }
    if recording
        .iter()
        .chain(reference_sweep)
        .any(|v| !v.is_finite())
    {
        return Err("ess_decomposition: recording and reference_sweep must be finite".into());
    }

    let fft_size = (recording.len() + reference_sweep.len()).next_power_of_two();
    deconvolve_into_workspace(
        recording,
        reference_sweep,
        &config.sweep,
        fft_size,
        workspace,
    );

    let mut cfg = config.clone();
    cfg.circular_deconvolution = true;
    // Clone deconv_ir out cleanly? No: borrow split! Use a dedicated slice or swap.
    let deconv_len = workspace.deconv_ir.len();
    let mut deconv_owned = std::mem::take(&mut workspace.deconv_ir);
    let result = decompose_overlapping_ess_with_workspace(
        &deconv_owned[..deconv_len],
        schedule,
        &cfg,
        reference_ir,
        workspace,
    );
    deconv_owned.clear();
    workspace.deconv_ir = deconv_owned;
    result
}

fn deconvolve_into_workspace(
    recording: &[f64],
    reference: &[f64],
    sweep: &EssSweepParams,
    fft_size: usize,
    ws: &mut EssDecompositionWorkspace,
) {
    ws.deconv_fft_y.clear();
    ws.deconv_fft_y
        .extend(recording.iter().map(|&v| Complex64::new(v, 0.0)));
    ws.deconv_fft_y.resize(fft_size, Complex64::new(0.0, 0.0));

    ws.deconv_fft_x.clear();
    ws.deconv_fft_x
        .extend(reference.iter().map(|&v| Complex64::new(v, 0.0)));
    ws.deconv_fft_x.resize(fft_size, Complex64::new(0.0, 0.0));

    let fft = ws.fft_planner.plan_fft_forward(fft_size);
    let ifft = ws.fft_planner.plan_fft_inverse(fft_size);

    fft.process(&mut ws.deconv_fft_y);
    fft.process(&mut ws.deconv_fft_x);

    #[allow(
        clippy::cast_precision_loss,
        reason = "FFT size conversion for frequency bin computation"
    )]
    let df = sweep.sample_rate_hz / (fft_size as f64);
    let half = fft_size / 2;

    let mut peak_in_band_power = 0.0_f64;
    for (bin, x_val) in ws.deconv_fft_x.iter().enumerate().take(half).skip(1) {
        #[allow(clippy::cast_precision_loss, reason = "bin index fits in f64")]
        let freq = (bin as f64) * df;
        if freq >= sweep.f1_hz && freq <= sweep.f2_hz {
            peak_in_band_power = peak_in_band_power.max(x_val.norm_sqr());
        }
    }
    let reg = (peak_in_band_power * 1e-8).max(f64::MIN_POSITIVE);

    // Zero-phase bandpass mask over `[f1_hz, f2_hz]` (`000867` §2.8) with a
    // short cosine taper prevents out-of-band harmonics (e.g., `2*f` or `3*f > f2`)
    // from being amplified by `X*(f) / reg` where `|X(f)| ~ sqrt(reg)`.
    let lo_stop = sweep.f1_hz * 0.95;
    let hi_stop = (sweep.f2_hz * 1.02).min(sweep.sample_rate_hz * 0.5);

    ws.deconv_fft_y[0] = Complex64::new(0.0, 0.0);
    ws.deconv_fft_y[half] = Complex64::new(0.0, 0.0);
    for bin in 1..half {
        #[allow(clippy::cast_precision_loss, reason = "bin index fits in f64")]
        let freq = (bin as f64) * df;
        let taper = if freq < lo_stop || freq > hi_stop {
            0.0
        } else if freq < sweep.f1_hz {
            let t = (freq - lo_stop) / (sweep.f1_hz - lo_stop).max(1e-12);
            0.5 - 0.5 * (PI * t).cos()
        } else if freq > sweep.f2_hz {
            let t = (hi_stop - freq) / (hi_stop - sweep.f2_hz).max(1e-12);
            0.5 - 0.5 * (PI * t).cos()
        } else {
            1.0
        };
        if taper == 0.0 {
            ws.deconv_fft_y[bin] = Complex64::new(0.0, 0.0);
            ws.deconv_fft_y[fft_size - bin] = Complex64::new(0.0, 0.0);
        } else {
            let x_bin = ws.deconv_fft_x[bin];
            let deconv = (ws.deconv_fft_y[bin] * x_bin.conj()) / (x_bin.norm_sqr() + reg) * taper;
            ws.deconv_fft_y[bin] = deconv;
            ws.deconv_fft_y[fft_size - bin] = deconv.conj();
        }
    }

    ifft.process(&mut ws.deconv_fft_y);
    #[allow(
        clippy::cast_precision_loss,
        reason = "FFT length normalization in f64"
    )]
    let inv_n = 1.0 / (fft_size as f64);
    ws.deconv_ir.clear();
    ws.deconv_ir
        .extend(ws.deconv_fft_y.iter().map(|c| c.re * inv_n));
}

/// Decompose an overlapping deconvolved ESS buffer using pre-allocated buffers in `workspace`.
///
/// # Errors
/// Returns an error if inputs are invalid, non-finite, or incompatible with `config`.
#[allow(
    clippy::cast_possible_wrap,
    clippy::too_many_lines,
    reason = "sequential pipeline over validated audio schedule and pre-allocated workspace"
)]
pub fn decompose_overlapping_ess_with_workspace(
    deconvolved_ir: &[f64],
    schedule: &[EssScheduleChannel],
    config: &EssDecompositionConfig,
    reference_ir: Option<&[f64]>,
    workspace: &mut EssDecompositionWorkspace,
) -> Result<Vec<EssDecomposedIr>, String> {
    config.sweep.validate()?;
    if schedule.is_empty() {
        return Err("ess_decomposition: schedule must contain at least one channel".to_string());
    }
    if config.ir_len_samples == 0 {
        return Err("ess_decomposition: ir_len_samples must be at least 1".to_string());
    }
    if deconvolved_ir.is_empty() || deconvolved_ir.iter().any(|v| !v.is_finite()) {
        return Err("ess_decomposition: deconvolved_ir must be non-empty and finite".to_string());
    }
    if !config.circular_deconvolution && deconvolved_ir.len() < config.ir_len_samples {
        return Err("ess_decomposition: linear deconvolved_ir shorter than ir_len_samples".into());
    }
    if !config.tikhonov_lambda.is_finite() || config.tikhonov_lambda < 0.0 {
        return Err("ess_decomposition: tikhonov_lambda must be finite and non-negative".into());
    }
    if let Some(ref_ir) = reference_ir
        && (ref_ir.is_empty() || ref_ir.iter().any(|v| !v.is_finite()))
    {
        return Err("ess_decomposition: reference_ir must be non-empty and finite".into());
    }

    let n_ch = schedule.len();
    let ir_len = config.ir_len_samples;
    let buf_len = deconvolved_ir.len();
    let max_k = config.sweep.max_harmonic_order;

    // Precompute exact and rounded harmonic offsets for orders 1..=K (index k - 1).
    let mut exact_offsets = Vec::with_capacity(max_k);
    let mut rounded_offsets = Vec::with_capacity(max_k);
    let mut frac_offsets = Vec::with_capacity(max_k);
    for order in 1..=max_k {
        let exact = ess_harmonic_offset_exact_samples(
            config.sweep.f1_hz,
            config.sweep.f2_hz,
            config.sweep.duration_s,
            config.sweep.sample_rate_hz,
            order,
        )?;
        #[allow(
            clippy::cast_possible_truncation,
            reason = "sample offsets fit within isize"
        )]
        let dn = exact.round() as isize;
        #[allow(
            clippy::cast_precision_loss,
            reason = "dn is a bounded integer sample offset"
        )]
        let frac = exact - (dn as f64);
        exact_offsets.push(exact);
        rounded_offsets.push(dn);
        frac_offsets.push(frac);
    }

    // Prepare unit-norm base template(s).
    let has_shared_reference = reference_ir.is_some();
    if let Some(ref_ir) = reference_ir {
        build_shared_shifted_templates(ref_ir, &frac_offsets, workspace);
    } else {
        extract_self_templates(
            deconvolved_ir,
            schedule,
            ir_len,
            config.circular_deconvolution,
            workspace,
        );
    }

    // Build neighbor-overlap incidence matrices on linear timeline.
    let linear_extent = EssWindowExtent::causal(ir_len);
    let matrices = compute_overlap_incidence_matrices(
        schedule,
        &config.sweep,
        linear_extent,
        config.harmonic_extent,
    )?;

    let circular = config.circular_deconvolution;
    let lambda_rel = config.tikhonov_lambda;
    let shift_radius = config.template_shift_radius;

    // Reusable column descriptor list (outside per-channel allocation after warmup).
    let mut stage_cols: Vec<TemplatePlacement> = Vec::new();
    let mut results = Vec::with_capacity(n_ch);

    // Precompute pre-arrival shifted templates if no shared reference was supplied
    // (one set per channel only when needed).
    for i in 0..n_ch {
        let p_i = schedule[i].start_sample as isize;

        // If blind mode, build shifted templates from channel i's self template when needed,
        // or per-channel as each channel enters stage_cols.
        if !has_shared_reference {
            let tmpl = workspace.self_templates[i].clone();
            build_shared_shifted_templates(&tmpl, &frac_offsets, workspace);
        }

        // 1. Target window Omega_i = [p_i, p_i + ir_len - 1]
        read_window(
            deconvolved_ir,
            p_i,
            ir_len,
            circular,
            &mut workspace.segment,
        );
        workspace.residual.clear();
        workspace.residual.extend_from_slice(&workspace.segment);

        // clean_ir starts as raw target segment; stages 2..4 subtract interference from it.
        workspace.clean_ir.clear();
        workspace.clean_ir.extend_from_slice(&workspace.segment);

        // Stage 1: target channel i main linear IR template (at p_i)
        stage_cols.clear();
        stage_cols.push(TemplatePlacement {
            channel_idx: i,
            order: 1,
            center: p_i,
            include_quadrature: false,
        });
        let _e_main_fit = progressive_stage_subtract(
            p_i,
            ir_len,
            buf_len,
            circular,
            lambda_rel,
            shift_radius,
            has_shared_reference,
            &stage_cols,
            workspace,
            false,
        );

        // Stage 2: neighboring linear IRs (N_IR[i][j] or circularly overlapping)
        stage_cols.clear();
        for (j, ch_j) in schedule.iter().enumerate() {
            if i == j {
                continue;
            }
            let p_j = ch_j.start_sample as isize;
            if matrices.n_ir[i][j]
                || (circular
                    && circular_intervals_overlap(p_i, linear_extent, p_j, linear_extent, buf_len))
            {
                stage_cols.push(TemplatePlacement {
                    channel_idx: j,
                    order: 1,
                    center: p_j,
                    include_quadrature: false,
                });
            }
        }
        if !stage_cols.is_empty() {
            let _ = progressive_stage_subtract(
                p_i,
                ir_len,
                buf_len,
                circular,
                lambda_rel,
                shift_radius,
                has_shared_reference,
                &stage_cols,
                workspace,
                true,
            );
        }

        // Stage 3: self harmonics k = 2..=K overlapping Omega_i
        stage_cols.clear();
        for order in 2..=max_k {
            let k_idx = order - 2;
            let center = p_i.saturating_add(rounded_offsets[order - 1]);
            if matrices.n_h[k_idx][i][i]
                || (circular
                    && circular_intervals_overlap(
                        p_i,
                        linear_extent,
                        center,
                        config.harmonic_extent,
                        buf_len,
                    ))
            {
                stage_cols.push(TemplatePlacement {
                    channel_idx: i,
                    order,
                    center,
                    include_quadrature: true,
                });
            }
        }
        if !stage_cols.is_empty() {
            let _ = progressive_stage_subtract(
                p_i,
                ir_len,
                buf_len,
                circular,
                lambda_rel,
                shift_radius,
                has_shared_reference,
                &stage_cols,
                workspace,
                true,
            );
        }

        // Stage 4: neighbor harmonics (j != i, k = 2..=K) overlapping Omega_i
        stage_cols.clear();
        for order in 2..=max_k {
            let k_idx = order - 2;
            let dn_k = rounded_offsets[order - 1];
            for (j, ch_j) in schedule.iter().enumerate() {
                if i == j {
                    continue;
                }
                let center = (ch_j.start_sample as isize).saturating_add(dn_k);
                if matrices.n_h[k_idx][i][j]
                    || (circular
                        && circular_intervals_overlap(
                            p_i,
                            linear_extent,
                            center,
                            config.harmonic_extent,
                            buf_len,
                        ))
                {
                    stage_cols.push(TemplatePlacement {
                        channel_idx: j,
                        order,
                        center,
                        include_quadrature: true,
                    });
                }
            }
        }
        if !stage_cols.is_empty() {
            let _ = progressive_stage_subtract(
                p_i,
                ir_len,
                buf_len,
                circular,
                lambda_rel,
                shift_radius,
                has_shared_reference,
                &stage_cols,
                workspace,
                true,
            );
        }

        // Capture noise estimate:
        // - With external reference_ir, `workspace.residual` on Omega_i IS `h_noise` (`000867` Eq. 11).
        // - Without external reference_ir, self-fit on Omega_i zeros main energy, so estimate
        //   `h_noise` on a clean-subtracted pre-arrival (or post-IR) window of equal length `ir_len`.
        workspace.noise_ir.clear();
        if has_shared_reference {
            workspace.noise_ir.extend_from_slice(&workspace.residual);
        } else {
            estimate_blind_noise_window(
                deconvolved_ir,
                schedule,
                i,
                ir_len,
                &rounded_offsets,
                config,
                &mut stage_cols,
                workspace,
            );
        }

        let linear_ir = workspace.clean_ir.clone();
        let main_energy: f64 = linear_ir.iter().map(|v| v * v).sum();

        // 2. Estimate channel i's harmonic distortion energy across k = 2..=K at Gamma_{i,k}.
        let mut harmonic_energy_sum = 0.0_f64;
        let harm_len = config.harmonic_extent.total_len();
        for order in 2..=max_k {
            let harm_center = p_i.saturating_add(rounded_offsets[order - 1]);
            let harm_start =
                harm_center.saturating_sub(config.harmonic_extent.pre_samples as isize);
            if !circular && (harm_start + harm_len as isize <= 0 || harm_start >= buf_len as isize)
            {
                continue;
            }

            read_window(
                deconvolved_ir,
                harm_start,
                harm_len,
                circular,
                &mut workspace.residual,
            );

            // First subtract any linear IRs overlapping Gamma_{i,k}.
            stage_cols.clear();
            for (j, ch_j) in schedule.iter().enumerate() {
                let p_j = ch_j.start_sample as isize;
                if intervals_overlap_maybe_circular(
                    harm_center,
                    config.harmonic_extent,
                    p_j,
                    linear_extent,
                    circular,
                    buf_len,
                ) {
                    stage_cols.push(TemplatePlacement {
                        channel_idx: j,
                        order: 1,
                        center: p_j,
                        include_quadrature: false,
                    });
                }
            }
            if !stage_cols.is_empty() {
                let _ = progressive_stage_subtract(
                    harm_start,
                    harm_len,
                    buf_len,
                    circular,
                    lambda_rel,
                    shift_radius,
                    has_shared_reference,
                    &stage_cols,
                    workspace,
                    false,
                );
            }

            // Subtract any neighbor harmonics or other-order harmonics overlapping Gamma_{i,k}
            // except target (i, order), then fit target (i, order).
            stage_cols.clear();
            for other_order in 2..=max_k {
                let dn_m = rounded_offsets[other_order - 1];
                for (j, ch_j) in schedule.iter().enumerate() {
                    if j == i && other_order == order {
                        continue;
                    }
                    let c_jm = (ch_j.start_sample as isize).saturating_add(dn_m);
                    if intervals_overlap_maybe_circular(
                        harm_center,
                        config.harmonic_extent,
                        c_jm,
                        config.harmonic_extent,
                        circular,
                        buf_len,
                    ) {
                        stage_cols.push(TemplatePlacement {
                            channel_idx: j,
                            order: other_order,
                            center: c_jm,
                            include_quadrature: true,
                        });
                    }
                }
            }
            if !stage_cols.is_empty() {
                let _ = progressive_stage_subtract(
                    harm_start,
                    harm_len,
                    buf_len,
                    circular,
                    lambda_rel,
                    shift_radius,
                    has_shared_reference,
                    &stage_cols,
                    workspace,
                    false,
                );
            }

            // Finally fit target harmonic (i, order).
            stage_cols.clear();
            stage_cols.push(TemplatePlacement {
                channel_idx: i,
                order,
                center: harm_center,
                include_quadrature: true,
            });
            let e_k = progressive_stage_subtract(
                harm_start,
                harm_len,
                buf_len,
                circular,
                lambda_rel,
                shift_radius,
                has_shared_reference,
                &stage_cols,
                workspace,
                false,
            );
            harmonic_energy_sum += e_k;
        }

        let harmonic_energy_ratio = if main_energy > MIN_ENERGY {
            (harmonic_energy_sum / main_energy).max(0.0)
        } else {
            0.0
        };

        // 3. Wideband & 24 Zwicker Bark-band SNR integration.
        let (broadband_snr_db, bark_snr_db) =
            compute_wideband_and_bark_snr(&linear_ir, &config.sweep, workspace);

        results.push(EssDecomposedIr {
            linear_ir,
            harmonic_energy_ratio,
            broadband_snr_db,
            bark_snr_db,
        });
    }

    Ok(results)
}

#[derive(Debug, Clone, Copy)]
struct TemplatePlacement {
    channel_idx: usize,
    order: usize,
    center: isize,
    include_quadrature: bool,
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    reason = "blind noise window helper operates on pre-allocated workspace slices"
)]
fn estimate_blind_noise_window(
    deconvolved_ir: &[f64],
    schedule: &[EssScheduleChannel],
    target_idx: usize,
    ir_len: usize,
    rounded_offsets: &[isize],
    config: &EssDecompositionConfig,
    stage_cols: &mut Vec<TemplatePlacement>,
    workspace: &mut EssDecompositionWorkspace,
) {
    #[allow(
        clippy::cast_possible_wrap,
        reason = "sample counts fit comfortably within isize"
    )]
    let p_i = schedule[target_idx].start_sample as isize;
    #[allow(
        clippy::cast_possible_wrap,
        reason = "ir_len fits comfortably within isize"
    )]
    let ir_len_i = ir_len as isize;
    let buf_len = deconvolved_ir.len();
    let circular = config.circular_deconvolution;
    let linear_extent = EssWindowExtent::causal(ir_len);

    // Prefer the equal-length pre-arrival region `[p_i - ir_len, p_i - 1]`.
    // For non-circular linear buffers with `p_i < ir_len`, fall back to post-IR tail `[p_i + ir_len, p_i + 2*ir_len - 1]`.
    let noise_start = if circular || p_i >= ir_len_i {
        p_i - ir_len_i
    } else if (p_i + 2 * ir_len_i) as usize <= buf_len {
        p_i + ir_len_i
    } else {
        // Fallback: use existing residual on Omega_i
        workspace.noise_ir.extend_from_slice(&workspace.residual);
        return;
    };

    let noise_extent = EssWindowExtent::causal(ir_len);
    read_window(
        deconvolved_ir,
        noise_start,
        ir_len,
        circular,
        &mut workspace.residual,
    );

    // Subtract any linear IRs overlapping noise window
    stage_cols.clear();
    for (j, ch_j) in schedule.iter().enumerate() {
        #[allow(
            clippy::cast_possible_wrap,
            reason = "sample position fits comfortably within isize"
        )]
        let p_j = ch_j.start_sample as isize;
        if intervals_overlap_maybe_circular(
            noise_start,
            noise_extent,
            p_j,
            linear_extent,
            circular,
            buf_len,
        ) {
            stage_cols.push(TemplatePlacement {
                channel_idx: j,
                order: 1,
                center: p_j,
                include_quadrature: false,
            });
        }
    }
    if !stage_cols.is_empty() {
        let _ = progressive_stage_subtract(
            noise_start,
            ir_len,
            buf_len,
            circular,
            config.tikhonov_lambda,
            config.template_shift_radius,
            false,
            stage_cols,
            workspace,
            false,
        );
    }

    // Subtract any harmonics overlapping noise window
    stage_cols.clear();
    for order in 2..=config.sweep.max_harmonic_order {
        let dn_k = rounded_offsets[order - 1];
        for (j, ch_j) in schedule.iter().enumerate() {
            #[allow(
                clippy::cast_possible_wrap,
                reason = "sample position fits comfortably within isize"
            )]
            let c_jk = (ch_j.start_sample as isize).saturating_add(dn_k);
            if intervals_overlap_maybe_circular(
                noise_start,
                noise_extent,
                c_jk,
                config.harmonic_extent,
                circular,
                buf_len,
            ) {
                stage_cols.push(TemplatePlacement {
                    channel_idx: j,
                    order,
                    center: c_jk,
                    include_quadrature: true,
                });
            }
        }
    }
    if !stage_cols.is_empty() {
        let _ = progressive_stage_subtract(
            noise_start,
            ir_len,
            buf_len,
            circular,
            config.tikhonov_lambda,
            config.template_shift_radius,
            false,
            stage_cols,
            workspace,
            false,
        );
    }

    workspace.noise_ir.extend_from_slice(&workspace.residual);
}

#[allow(clippy::cast_possible_wrap, reason = "buffer length fits within isize")]
fn circular_intervals_overlap(
    center_a: isize,
    extent_a: EssWindowExtent,
    center_b: isize,
    extent_b: EssWindowExtent,
    buf_len: usize,
) -> bool {
    let a = SignedInterval::from_center(center_a, extent_a);
    let b = SignedInterval::from_center(center_b, extent_b);
    let len_i = buf_len as isize;
    if len_i <= 0 {
        return false;
    }
    // Check base alignment and +-1 period wraps.
    let a_mod = SignedInterval {
        left: a.left.rem_euclid(len_i),
        right: a.left.rem_euclid(len_i) + (a.right - a.left),
    };
    let b_mod = SignedInterval {
        left: b.left.rem_euclid(len_i),
        right: b.left.rem_euclid(len_i) + (b.right - b.left),
    };
    for shift in [-len_i, 0, len_i] {
        let b_shifted = SignedInterval {
            left: b_mod.left + shift,
            right: b_mod.right + shift,
        };
        if a_mod.overlaps(b_shifted) {
            return true;
        }
    }
    false
}

fn intervals_overlap_maybe_circular(
    center_a: isize,
    extent_a: EssWindowExtent,
    center_b: isize,
    extent_b: EssWindowExtent,
    circular: bool,
    buf_len: usize,
) -> bool {
    if circular {
        circular_intervals_overlap(center_a, extent_a, center_b, extent_b, buf_len)
    } else {
        let a = SignedInterval::from_center(center_a, extent_a);
        let b = SignedInterval::from_center(center_b, extent_b);
        a.overlaps(b)
    }
}

fn read_window(src: &[f64], start_signed: isize, len: usize, circular: bool, dst: &mut Vec<f64>) {
    dst.clear();
    dst.resize(len, 0.0);
    #[allow(clippy::cast_possible_wrap, reason = "slice length fits within isize")]
    let buf_len = src.len() as isize;
    if buf_len <= 0 {
        return;
    }
    for (t, out) in dst.iter_mut().enumerate() {
        #[allow(
            clippy::cast_possible_wrap,
            reason = "window sample index fits within isize"
        )]
        let pos = start_signed + t as isize;
        if circular {
            #[allow(
                clippy::cast_sign_loss,
                reason = "rem_euclid of positive buf_len is non-negative"
            )]
            let idx = pos.rem_euclid(buf_len) as usize;
            *out = src[idx];
        } else if pos >= 0 && pos < buf_len {
            #[allow(clippy::cast_sign_loss, reason = "checked pos >= 0")]
            let idx = pos as usize;
            *out = src[idx];
        }
    }
}

fn build_shared_shifted_templates(
    base_template: &[f64],
    frac_offsets: &[f64],
    ws: &mut EssDecompositionWorkspace,
) {
    let base_len = base_template.len();
    let norm = base_template.iter().map(|v| v * v).sum::<f64>().sqrt();
    let scale = if norm > MIN_ENERGY { 1.0 / norm } else { 1.0 };

    ws.template_work.clear();
    ws.template_work
        .extend(base_template.iter().map(|&v| v * scale));

    let pre_pad = (base_len / 4).clamp(16, 64);
    let post_pad = pre_pad;
    let padded_len = pre_pad + base_len + post_pad;
    let fft_len = (padded_len * 2).max(256).next_power_of_two();
    let fft = ws.fft_planner.plan_fft_forward(fft_len);
    let ifft = ws.fft_planner.plan_fft_inverse(fft_len);
    let half = fft_len / 2;
    #[allow(
        clippy::cast_precision_loss,
        reason = "FFT size conversion for normalization"
    )]
    let inv_fft = 1.0 / (fft_len as f64);

    ws.shifted_templates.clear();
    for &frac in frac_offsets {
        // Place base template at index `pre_pad` inside `fft_len` buffer,
        // apply fractional delay phase exp(-j * 2*pi*bin * frac / fft_len).
        ws.hilbert_buf.clear();
        ws.hilbert_buf.resize(fft_len, Complex64::new(0.0, 0.0));
        for (idx, &val) in ws.template_work.iter().enumerate() {
            ws.hilbert_buf[pre_pad + idx] = Complex64::new(val, 0.0);
        }
        fft.process(&mut ws.hilbert_buf);

        for bin in 1..half {
            #[allow(clippy::cast_precision_loss, reason = "FFT bin index conversion")]
            let angle = -2.0 * PI * (bin as f64) * frac * inv_fft;
            let shifted = ws.hilbert_buf[bin] * Complex64::from_polar(1.0, angle);
            ws.hilbert_buf[bin] = shifted;
            ws.hilbert_buf[fft_len - bin] = shifted.conj();
        }
        ws.hilbert_buf[0] = Complex64::new(ws.hilbert_buf[0].re, 0.0);
        ws.hilbert_buf[half] = Complex64::new(ws.hilbert_buf[half].re * (PI * frac).cos(), 0.0);

        // Compute quadrature (Hilbert) spectrum before running IFFT on in-phase:
        // H_quad[bin] = -j * H_in[bin] for positive freqs, +j * H_in[bin] for negative freqs.
        ws.snr_fft_main.clear();
        ws.snr_fft_main.resize(fft_len, Complex64::new(0.0, 0.0));
        for bin in 1..half {
            let quad = ws.hilbert_buf[bin] * Complex64::new(0.0, -1.0);
            ws.snr_fft_main[bin] = quad;
            ws.snr_fft_main[fft_len - bin] = quad.conj();
        }

        ifft.process(&mut ws.hilbert_buf);
        ifft.process(&mut ws.snr_fft_main);

        ws.template_re.clear();
        ws.template_re
            .extend(ws.hilbert_buf[..padded_len].iter().map(|c| c.re * inv_fft));
        ws.template_im.clear();
        ws.template_im
            .extend(ws.snr_fft_main[..padded_len].iter().map(|c| c.re * inv_fft));

        ws.shifted_templates.push(ShiftedTemplatePair {
            re: ws.template_re.clone(),
            im: ws.template_im.clone(),
            pre_pad,
        });
    }
}

fn extract_self_templates(
    deconvolved_ir: &[f64],
    schedule: &[EssScheduleChannel],
    ir_len: usize,
    circular: bool,
    ws: &mut EssDecompositionWorkspace,
) {
    ws.self_templates.clear();
    let mut min_spacing = ir_len;
    if schedule.len() >= 2 {
        let mut sorted_starts: Vec<usize> = schedule.iter().map(|c| c.start_sample).collect();
        sorted_starts.sort_unstable();
        for w in sorted_starts.windows(2) {
            min_spacing = min_spacing.min(w[1].saturating_sub(w[0]).max(1));
        }
    }
    let tmpl_len = ir_len.min(min_spacing).max(1);

    for ch in schedule {
        #[allow(clippy::cast_possible_wrap, reason = "sample index fits within isize")]
        read_window(
            deconvolved_ir,
            ch.start_sample as isize,
            tmpl_len,
            circular,
            &mut ws.template_work,
        );
        let norm = ws.template_work.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm > MIN_ENERGY {
            let inv = 1.0 / norm;
            for v in &mut ws.template_work {
                *v *= inv;
            }
        }
        ws.self_templates.push(ws.template_work.clone());
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_possible_wrap,
    reason = "core regularized LS solver reusing pre-allocated workspace slices"
)]
fn progressive_stage_subtract(
    window_start: isize,
    window_len: usize,
    buf_len: usize,
    circular: bool,
    lambda_rel: f64,
    shift_radius: usize,
    has_shared_reference: bool,
    placements: &[TemplatePlacement],
    ws: &mut EssDecompositionWorkspace,
    also_subtract_from_clean: bool,
) -> f64 {
    if placements.is_empty() || window_len == 0 {
        return 0.0;
    }

    // Count columns
    let taps_per_mode = 1 + 2 * shift_radius;
    let mut n_cols = 0_usize;
    for p in placements {
        let modes = if p.include_quadrature { 2 } else { 1 };
        n_cols += modes * taps_per_mode;
    }
    if n_cols == 0 {
        return 0.0;
    }

    ws.a_data.clear();
    ws.a_data.resize(window_len * n_cols, 0.0);

    let mut col_idx = 0_usize;
    let radius_i = shift_radius as isize;
    for placement in placements {
        // In blind mode, if a placement comes from another channel's self template,
        // wait: workspace.shifted_templates currently holds target channel's templates;
        // if !has_shared_reference and placement.channel_idx != target, we can copy directly
        // from self_templates[placement.channel_idx] for order 1 (frac = 0).
        let pair = &ws.shifted_templates[placement.order - 1];
        let use_other_self = !has_shared_reference && placement.order == 1;

        for tap in -radius_i..=radius_i {
            let shifted_center = placement.center + tap;
            if use_other_self {
                let tmpl = &ws.self_templates[placement.channel_idx];
                write_template_column(
                    tmpl,
                    0,
                    shifted_center,
                    window_start,
                    window_len,
                    buf_len,
                    circular,
                    &mut ws.a_data[col_idx * window_len..(col_idx + 1) * window_len],
                );
            } else {
                write_template_column(
                    &pair.re,
                    pair.pre_pad,
                    shifted_center,
                    window_start,
                    window_len,
                    buf_len,
                    circular,
                    &mut ws.a_data[col_idx * window_len..(col_idx + 1) * window_len],
                );
            }
            col_idx += 1;

            if placement.include_quadrature {
                write_template_column(
                    &pair.im,
                    pair.pre_pad,
                    shifted_center,
                    window_start,
                    window_len,
                    buf_len,
                    circular,
                    &mut ws.a_data[col_idx * window_len..(col_idx + 1) * window_len],
                );
                col_idx += 1;
            }
        }
    }

    // Assemble normal equations: ata = A^T A, rhs = A^T residual.
    ws.ata_data.clear();
    ws.ata_data.resize(n_cols * n_cols, 0.0);
    ws.rhs_data.clear();
    ws.rhs_data.resize(n_cols, 0.0);

    let mut diag_sum = 0.0_f64;
    for c1 in 0..n_cols {
        let col1 = &ws.a_data[c1 * window_len..(c1 + 1) * window_len];
        let mut dot_r = 0.0_f64;
        for row in 0..window_len {
            dot_r += col1[row] * ws.residual[row];
        }
        ws.rhs_data[c1] = dot_r;

        for c2 in c1..n_cols {
            let col2 = &ws.a_data[c2 * window_len..(c2 + 1) * window_len];
            let mut dot = 0.0_f64;
            for row in 0..window_len {
                dot += col1[row] * col2[row];
            }
            ws.ata_data[c1 + c2 * n_cols] = dot;
            ws.ata_data[c2 + c1 * n_cols] = dot;
            if c1 == c2 {
                diag_sum += dot;
            }
        }
    }

    if diag_sum <= MIN_ENERGY {
        return 0.0;
    }

    #[allow(clippy::cast_precision_loss, reason = "n_cols is a small column count")]
    let reg = (lambda_rel * (diag_sum / n_cols as f64)).max(1e-18);
    for c in 0..n_cols {
        ws.ata_data[c + c * n_cols] += reg;
    }

    let ata_mat = DMatrix::from_column_slice(n_cols, n_cols, &ws.ata_data);
    let rhs_vec = DVector::from_column_slice(&ws.rhs_data);

    let coeffs = if let Some(chol) = ata_mat.clone().cholesky() {
        chol.solve(&rhs_vec)
    } else {
        let svd = ata_mat.svd(true, true);
        match svd.solve(&rhs_vec, 1e-12) {
            Ok(sol) => sol,
            Err(_) => return 0.0,
        }
    };

    // Subtract A * coeffs from residual (and optionally clean_ir) and accumulate energy.
    ws.harm_buf.clear();
    ws.harm_buf.resize(window_len, 0.0);
    for c in 0..n_cols {
        let coeff = coeffs[c];
        if !coeff.is_finite() || coeff == 0.0 {
            continue;
        }
        let col = &ws.a_data[c * window_len..(c + 1) * window_len];
        for row in 0..window_len {
            ws.harm_buf[row] += coeff * col[row];
        }
    }

    let mut subtracted_energy = 0.0_f64;
    for row in 0..window_len {
        let val = ws.harm_buf[row];
        subtracted_energy += val * val;
        ws.residual[row] -= val;
        if also_subtract_from_clean {
            ws.clean_ir[row] -= val;
        }
    }

    subtracted_energy
}

#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "sample index mapping into column slice"
)]
fn write_template_column(
    template: &[f64],
    pre_pad: usize,
    center: isize,
    window_start: isize,
    window_len: usize,
    buf_len: usize,
    circular: bool,
    dst: &mut [f64],
) {
    dst.fill(0.0);
    let tmpl_len = template.len();
    if tmpl_len == 0 || window_len == 0 || buf_len == 0 {
        return;
    }
    let tmpl_start = center - pre_pad as isize;
    let buf_len_i = buf_len as isize;

    for (t_idx, &val) in template.iter().enumerate() {
        if val == 0.0 {
            continue;
        }
        let timeline_pos = tmpl_start + t_idx as isize;
        if circular {
            let rel = (timeline_pos - window_start).rem_euclid(buf_len_i);
            if rel >= 0 && (rel as usize) < window_len {
                dst[rel as usize] += val;
            }
        } else {
            let rel = timeline_pos - window_start;
            if rel >= 0 && (rel as usize) < window_len {
                dst[rel as usize] += val;
            }
        }
    }
}

fn compute_wideband_and_bark_snr(
    linear_ir: &[f64],
    sweep: &EssSweepParams,
    ws: &mut EssDecompositionWorkspace,
) -> (f64, [Option<f64>; 24]) {
    let n_main = linear_ir.len();
    let n_noise = ws.noise_ir.len().max(1);
    let n_fft = n_main.max(n_noise).max(4096).next_power_of_two();
    let half = n_fft / 2;

    ws.snr_fft_main.clear();
    ws.snr_fft_main
        .extend(linear_ir.iter().map(|&v| Complex64::new(v, 0.0)));
    ws.snr_fft_main.resize(n_fft, Complex64::new(0.0, 0.0));

    ws.snr_fft_noise.clear();
    ws.snr_fft_noise
        .extend(ws.noise_ir.iter().map(|&v| Complex64::new(v, 0.0)));
    ws.snr_fft_noise.resize(n_fft, Complex64::new(0.0, 0.0));

    let fft = ws.fft_planner.plan_fft_forward(n_fft);
    fft.process(&mut ws.snr_fft_main);
    fft.process(&mut ws.snr_fft_noise);

    #[allow(
        clippy::cast_precision_loss,
        reason = "sample lengths convert cleanly to f64"
    )]
    let noise_len_scale = (n_main as f64) / (n_noise as f64);

    ws.main_psd.clear();
    ws.noise_psd.clear();
    for bin in 0..=half {
        let sided = if bin == 0 || bin == half { 1.0 } else { 2.0 };
        ws.main_psd.push(ws.snr_fft_main[bin].norm_sqr() * sided);
        ws.noise_psd
            .push(ws.snr_fft_noise[bin].norm_sqr() * sided * noise_len_scale);
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "FFT size converts cleanly to f64"
    )]
    let df = sweep.sample_rate_hz / (n_fft as f64);
    let nyquist = sweep.sample_rate_hz * 0.5;
    let f_lo = sweep.f1_hz.max(df);
    let f_hi = sweep.f2_hz.min(nyquist);

    let mut wb_main = 0.0_f64;
    let mut wb_noise = 0.0_f64;
    for bin in 1..=half {
        #[allow(clippy::cast_precision_loss, reason = "bin index fits in f64")]
        let freq = (bin as f64) * df;
        if freq >= f_lo && freq <= f_hi {
            wb_main += ws.main_psd[bin];
            wb_noise += ws.noise_psd[bin];
        }
    }

    let broadband_snr_db = if wb_main <= MIN_ENERGY {
        0.0
    } else if wb_noise <= MIN_ENERGY * wb_main {
        MAX_FINITE_SNR_DB
    } else {
        (10.0 * (wb_main / wb_noise).log10()).min(MAX_FINITE_SNR_DB)
    };

    let mut bark_snr_db = [None; 24];
    for (band, slot) in bark_snr_db.iter_mut().enumerate() {
        let eff_lo = ZWICKER_BARK_BAND_EDGES_HZ[band].max(sweep.f1_hz);
        let eff_hi = ZWICKER_BARK_BAND_EDGES_HZ[band + 1]
            .min(sweep.f2_hz)
            .min(nyquist);
        if eff_lo >= eff_hi {
            continue;
        }
        let mut b_main = 0.0_f64;
        let mut b_noise = 0.0_f64;
        let mut bin_count = 0_usize;
        for bin in 1..=half {
            #[allow(clippy::cast_precision_loss, reason = "bin index fits in f64")]
            let freq = (bin as f64) * df;
            if freq >= eff_lo && freq < eff_hi {
                b_main += ws.main_psd[bin];
                b_noise += ws.noise_psd[bin];
                bin_count += 1;
            }
        }
        if bin_count > 0 && b_main > MIN_ENERGY && b_noise > MIN_ENERGY {
            let db = (10.0 * (b_main / b_noise).log10()).min(MAX_FINITE_SNR_DB);
            if db.is_finite() {
                *slot = Some(db);
            }
        }
    }

    (broadband_snr_db, bark_snr_db)
}

#[cfg(test)]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "test signal synthesis uses bounded sample rates and durations"
)]
mod tests {
    use super::*;

    fn generate_ess(f1_hz: f64, f2_hz: f64, duration_s: f64, sample_rate_hz: f64) -> Vec<f64> {
        let n = (duration_s * sample_rate_hz).round() as usize;
        let ln_ratio = (f2_hz / f1_hz).ln();
        let coeff = 2.0 * PI * f1_hz * duration_s / ln_ratio;
        (0..n)
            .map(|idx| {
                let t = idx as f64 / sample_rate_hz;
                (coeff * ((t * ln_ratio / duration_s).exp() - 1.0)).sin()
            })
            .collect()
    }

    fn convolve_linear(signal: &[f64], ir: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0_f64; signal.len() + ir.len() - 1];
        for (i, &s) in signal.iter().enumerate() {
            if s == 0.0 {
                continue;
            }
            for (k, &h) in ir.iter().enumerate() {
                out[i + k] += s * h;
            }
        }
        out
    }

    struct LcgRng(u64);
    impl LcgRng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0
        }
        fn next_gaussian(&mut self) -> f64 {
            let u1 = ((self.next_u64() >> 11) as f64 + 1.0) / ((1_u64 << 53) as f64 + 1.0);
            let u2 = ((self.next_u64() >> 11) as f64) / ((1_u64 << 53) as f64);
            (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
        }
    }

    fn build_hammerstein_signal(ess: &[f64], h1: &[f64]) -> Vec<f64> {
        let h2: Vec<f64> = h1.iter().map(|&v| 0.18 * v).collect();
        let h3: Vec<f64> = h1.iter().map(|&v| -0.09 * v).collect();
        let ess_sq: Vec<f64> = ess.iter().map(|&x| x * x).collect();
        let ess_cu: Vec<f64> = ess.iter().map(|&x| x * x * x).collect();
        let branch1 = convolve_linear(ess, h1);
        let branch2 = convolve_linear(&ess_sq, &h2);
        let branch3 = convolve_linear(&ess_cu, &h3);
        (0..branch1.len())
            .map(|idx| branch1[idx] + branch2[idx] + branch3[idx])
            .collect()
    }

    #[test]
    fn harmonic_offsets_match_eq3_closed_form() {
        // 000867 §2.8: f1=150 Hz, f2=20000 Hz, T=0.5 s, fs=44100 Hz
        let dt1 = ess_harmonic_offset_seconds(150.0, 20000.0, 0.5, 1).unwrap();
        assert!(dt1.abs() < 1e-15);

        let dt2 = ess_harmonic_offset_seconds(150.0, 20000.0, 0.5, 2).unwrap();
        let expected2 = -0.5 * 2.0_f64.ln() / (20000.0_f64 / 150.0).ln();
        assert!((dt2 - expected2).abs() < 1e-15);
        assert!(dt2 < 0.0);

        let sweep = EssSweepParams::new(150.0, 20000.0, 0.5, 44100.0).unwrap();
        let offsets = ess_harmonic_offsets_samples(&sweep).unwrap();
        assert_eq!(offsets.len(), 9); // k = 2..=10
        assert_eq!(offsets[0].0, 2);
        assert_eq!(offsets[8].0, 10);
        for w in offsets.windows(2) {
            assert!(w[1].1 < w[0].1);
        }
    }

    #[test]
    fn incidence_matrices_and_collision_detection() {
        // 000867 §2.8: 150-20000 Hz, 0.5 s @ 44.1 kHz, N_IR = 512 samples (~11.6 ms)
        let sweep = EssSweepParams::new(150.0, 20000.0, 0.5, 44100.0).unwrap();
        let n_sweep = sweep.sweep_len_samples(); // 22050
        let harm_ext = EssWindowExtent::symmetric(64);

        let ratio = max_collision_free_overlap_ratio(2, &sweep, 512, harm_ext).unwrap();
        assert!((ratio - 0.5).abs() < 1e-6, "expected 0.5, got {ratio}");

        // 4-channel CTC-style schedule also yields valid collision-free overlap in (0.0, 0.5].
        let ratio_4ch = max_collision_free_overlap_ratio(4, &sweep, 512, harm_ext).unwrap();
        assert!(ratio_4ch > 0.0 && ratio_4ch <= 0.5);
        let step_4ch = ((n_sweep as f64) * (1.0 - ratio_4ch)).round() as usize;
        let sched_4ch: Vec<EssScheduleChannel> = (0..4)
            .map(|idx| EssScheduleChannel {
                channel_id: format!("head_{idx}"),
                start_sample: idx * step_4ch,
            })
            .collect();
        check_overlap_non_collision(&sched_4ch, &sweep, 512, harm_ext).unwrap();

        // Longer IR (2000 samples) causes ch1's higher harmonics to collide at 50% overlap.
        let sched_50 = vec![
            EssScheduleChannel {
                channel_id: "L".into(),
                start_sample: 0,
            },
            EssScheduleChannel {
                channel_id: "R".into(),
                start_sample: n_sweep / 2,
            },
        ];
        let collision = check_overlap_non_collision(&sched_50, &sweep, 2000, harm_ext).unwrap_err();
        assert_eq!(collision.target_channel_idx, 0);
        assert_eq!(collision.interfering_channel_idx, 1);
        assert!(collision.harmonic_order.is_some());

        let backed_off = max_collision_free_overlap_ratio(2, &sweep, 2000, harm_ext).unwrap();
        assert!(backed_off > 0.0 && backed_off < 0.5);

        assert!(max_collision_free_overlap_ratio(1, &sweep, 512, harm_ext).is_none());
        assert!(max_collision_free_overlap_ratio(2, &sweep, n_sweep + 100, harm_ext).is_none());

        let sched_ir_overlap = vec![
            EssScheduleChannel {
                channel_id: "A".into(),
                start_sample: 1000,
            },
            EssScheduleChannel {
                channel_id: "B".into(),
                start_sample: 1200,
            },
        ];
        let mat = compute_overlap_incidence_matrices(
            &sched_ir_overlap,
            &sweep,
            EssWindowExtent::causal(512),
            harm_ext,
        )
        .unwrap();
        assert!(!mat.n_ir[0][0]);
        assert!(mat.n_ir[0][1]);
        assert!(mat.n_ir[1][0]);
        assert!(mat.harmonic_matrix(2).is_some());
        assert!(mat.harmonic_matrix(1).is_none());
        let ir_col =
            check_overlap_non_collision(&sched_ir_overlap, &sweep, 512, harm_ext).unwrap_err();
        assert_eq!(ir_col.harmonic_order, None);
    }

    #[test]
    fn hammerstein_h1_h2_h3_at_50_percent_overlap_matches_sequential_noise_floor() {
        let fs = 48_000.0;
        let f1 = 100.0;
        let f2 = 18_000.0;
        let duration = 0.5;
        let sweep = EssSweepParams::new(f1, f2, duration, fs).unwrap();
        let ess = generate_ess(f1, f2, duration, fs);
        let step = ess.len() / 2;

        let mut h1 = vec![0.0_f64; 128];
        h1[0] = 1.0;
        h1[14] = 0.35;
        h1[37] = -0.18;
        h1[73] = 0.08;
        let ch_signal = build_hammerstein_signal(&ess, &h1);

        let p0 = 2048_usize;
        let p1 = p0 + step;
        let total_len = p1 + ch_signal.len() + 2048;

        let mut rng_seq = LcgRng(0xDEAD_BEEF_1234_5678);
        let mut rng_ovl = LcgRng(0xDEAD_BEEF_1234_5678);
        let noise_sigma = 0.01;

        let mut rec_seq = vec![0.0_f64; total_len];
        let mut rec_ovl = vec![0.0_f64; total_len];
        for (idx, &v) in ch_signal.iter().enumerate() {
            rec_seq[p0 + idx] += v;
            rec_ovl[p0 + idx] += v;
            rec_ovl[p1 + idx] += 0.9 * v;
        }
        for sample in &mut rec_seq {
            *sample += noise_sigma * rng_seq.next_gaussian();
        }
        for sample in &mut rec_ovl {
            *sample += noise_sigma * rng_ovl.next_gaussian();
        }

        let harm_ext = EssWindowExtent::symmetric(256);
        let cfg = EssDecompositionConfig::new(sweep, 7000)
            .with_harmonic_extent(harm_ext)
            .with_tikhonov_lambda(1e-7);

        let sched_seq = vec![EssScheduleChannel {
            channel_id: "ch0".into(),
            start_sample: p0,
        }];
        let sched_ovl = vec![
            EssScheduleChannel {
                channel_id: "ch0".into(),
                start_sample: p0,
            },
            EssScheduleChannel {
                channel_id: "ch1".into(),
                start_sample: p1,
            },
        ];

        check_overlap_non_collision(&sched_ovl, &sweep, 7000, harm_ext).unwrap_err();

        let mut ws = EssDecompositionWorkspace::with_capacity(7000, 32, 8192);
        let out_seq = decompose_overlapping_ess_recording(
            &rec_seq,
            &ess,
            &sched_seq,
            &cfg,
            Some(&h1),
            &mut ws,
        )
        .unwrap();
        let out_ovl = decompose_overlapping_ess_recording(
            &rec_ovl,
            &ess,
            &sched_ovl,
            &cfg,
            Some(&h1),
            &mut ws,
        )
        .unwrap();

        let snr_diff_db = (out_ovl[0].broadband_snr_db - out_seq[0].broadband_snr_db).abs();
        assert!(
            snr_diff_db < 0.5,
            "overlapping broadband SNR ({:.3} dB) diverged from sequential ({:.3} dB) by {:.3} dB",
            out_ovl[0].broadband_snr_db,
            out_seq[0].broadband_snr_db,
            snr_diff_db
        );
        assert!(out_ovl[0].harmonic_energy_ratio > 1e-4);
        assert!(out_ovl[0].bark_snr_db[0].is_none());

        let checked_bands = (2..22)
            .filter_map(|b| Some((b, out_ovl[0].bark_snr_db[b]?, out_seq[0].bark_snr_db[b]?)))
            .map(|(b, ovl_b, seq_b)| {
                assert!(
                    (ovl_b - seq_b).abs() < 0.5,
                    "Bark band {b} diverged: ovl={ovl_b:.3}, seq={seq_b:.3}"
                );
            })
            .count();
        assert!(checked_bands >= 15);

        let cfg_blind = EssDecompositionConfig::new(sweep, 256).with_harmonic_extent(harm_ext);
        let blind_seq = decompose_overlapping_ess_recording(
            &rec_seq, &ess, &sched_seq, &cfg_blind, None, &mut ws,
        )
        .unwrap();
        let blind_ovl = decompose_overlapping_ess_recording(
            &rec_ovl, &ess, &sched_ovl, &cfg_blind, None, &mut ws,
        )
        .unwrap();
        assert!((blind_ovl[0].broadband_snr_db - blind_seq[0].broadband_snr_db).abs() < 0.5);
    }

    #[test]
    fn workspace_reuse_and_serde_roundtrip_are_deterministic() {
        let sweep = EssSweepParams::new(100.0, 12_000.0, 0.25, 48_000.0).unwrap();
        let ess = generate_ess(100.0, 12_000.0, 0.25, 48_000.0);
        let mut h1 = vec![0.0_f64; 64];
        h1[0] = 1.0;
        h1[11] = -0.25;
        let rec = convolve_linear(&ess, &h1);
        let sched = vec![EssScheduleChannel {
            channel_id: "main".into(),
            start_sample: 0,
        }];
        let cfg = EssDecompositionConfig::new(sweep, 128).with_template_shift_radius(1);

        let mut ws = EssDecompositionWorkspace::with_capacity(128, 16, 4096);
        let run1 =
            decompose_overlapping_ess_recording(&rec, &ess, &sched, &cfg, Some(&h1), &mut ws)
                .unwrap();
        let run2 =
            decompose_overlapping_ess_recording(&rec, &ess, &sched, &cfg, Some(&h1), &mut ws)
                .unwrap();
        assert_eq!(run1[0].linear_ir.len(), run2[0].linear_ir.len());
        for (&a, &b) in run1[0].linear_ir.iter().zip(&run2[0].linear_ir) {
            assert!((a - b).abs() < 1e-12);
        }
        assert!((run1[0].harmonic_energy_ratio - run2[0].harmonic_energy_ratio).abs() < 1e-12);
        assert!((run1[0].broadband_snr_db - run2[0].broadband_snr_db).abs() < 1e-12);
        for (a, b) in run1[0].bark_snr_db.iter().zip(&run2[0].bark_snr_db) {
            match (a, b) {
                (Some(va), Some(vb)) => assert!((va - vb).abs() < 1e-12),
                (None, None) => {}
                _ => panic!("Bark SNR presence mismatch across workspace reuse"),
            }
        }

        let json_sched = serde_json::to_string(&sched[0]).unwrap();
        let rt_sched: EssScheduleChannel = serde_json::from_str(&json_sched).unwrap();
        assert_eq!(rt_sched, sched[0]);

        let json_ir = serde_json::to_string(&run1[0]).unwrap();
        let rt_ir: EssDecomposedIr = serde_json::from_str(&json_ir).unwrap();
        assert_eq!(rt_ir, run1[0]);
    }

    #[test]
    fn validation_rejects_invalid_inputs() {
        EssSweepParams::new(0.0, 20_000.0, 1.0, 48_000.0).unwrap_err();
        EssSweepParams::new(1000.0, 500.0, 1.0, 48_000.0).unwrap_err();
        EssSweepParams::new(100.0, 30_000.0, 1.0, 48_000.0).unwrap_err();
        EssSweepParams::new(100.0, 20_000.0, 0.0, 48_000.0).unwrap_err();

        let sweep = EssSweepParams::new(100.0, 20_000.0, 0.5, 48_000.0).unwrap();
        let cfg = EssDecompositionConfig::new(sweep, 128);
        let sched = vec![EssScheduleChannel {
            channel_id: "ch0".into(),
            start_sample: 0,
        }];
        decompose_overlapping_ess(&[], &sched, &cfg, None).unwrap_err();
        decompose_overlapping_ess(&[f64::NAN; 256], &sched, &cfg, None).unwrap_err();
        decompose_overlapping_ess(&[0.0; 256], &[], &cfg, None).unwrap_err();
    }
}
