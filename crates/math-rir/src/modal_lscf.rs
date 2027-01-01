//! Sub-band MIMO Least-Squares Complex Frequency-Domain (LSCF) modal
//! extraction and RIR synthesis (Fratoni & Ducceschi, FA2026 `000244`).
//!
//! Three-stage pipeline:
//! 1. Per-RIR sub-band (`25 Hz` overlapping bands below `f_Sch`) companion-matrix
//!    LSCF stabilization (`epsilon_f = 0.05`, `epsilon_c = 0.10`), plus optional
//!    above-Schroeder spectral peak picking.
//! 2. Cross-measurement common pole basis via `0.5 Hz` histogram voting
//!    (`vote_fraction >= 0.40`), taking median frequency and damping.
//! 3. Per-RIR `50 Hz` banded Tikhonov residue solver with iterative MAD outlier
//!    rejection (`k_MAD = 3.0`) and direct time-domain modal synthesis.

#![forbid(unsafe_code)]

use nalgebra::{ComplexField, DMatrix, DVector};
use num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use std::f64::consts::{LN_10, PI};
use std::sync::Arc;

/// Configuration for sub-band MIMO LSCF modal extraction (`000244`).
#[derive(Debug, Clone, PartialEq)]
pub struct LscfConfig {
    /// Minimum analysis frequency in Hz (default `20.0`).
    pub f_min_hz: f64,
    /// Maximum analysis frequency in Hz when `analyze_above_schroeder` is enabled
    /// (default `12_000.0`).
    pub f_max_hz: f64,
    /// Whether to perform spectral peak-picking above `f_sch_hz` (default `false`,
    /// restricting basis extraction to resolved modes below `f_sch_hz`).
    pub analyze_above_schroeder: bool,
    /// Sub-band width in Hz for LSCF pole extraction below `f_sch_hz` (default `25.0`).
    pub subband_width_hz: f64,
    /// Fractional overlap between adjacent LSCF sub-bands (default `0.20`).
    pub subband_overlap: f64,
    /// Band width in Hz for Stage 3 residue fitting (default `50.0`).
    pub residue_band_width_hz: f64,
    /// Fractional overlap between adjacent residue bands (default `0.10`).
    pub residue_band_overlap: f64,
    /// Stabilization relative frequency tolerance `epsilon_f` (default `0.05`).
    pub epsilon_f: f64,
    /// Stabilization relative damping tolerance `epsilon_c` (default `0.10`).
    pub epsilon_c: f64,
    /// Histogram bin width in Hz for Stage 2 voting (default `0.5`).
    pub vote_bin_hz: f64,
    /// Minimum fraction of RIRs that must vote for a bin to enter the common
    /// basis (default `0.40`).
    pub vote_fraction: f64,
    /// Median Absolute Deviation multiplier `k_MAD` for residue outlier rejection
    /// (default `3.0`).
    pub k_mad: f64,
    /// Optional room volume in m^3 used to guide Weyl modal-density polynomial order.
    pub room_volume_m3: Option<f64>,
    /// Minimum polynomial order in the stabilization sweep (default `4`).
    pub min_poly_order: usize,
    /// Maximum polynomial order in the stabilization sweep (default `24`).
    pub max_poly_order: usize,
    /// Polynomial order step in the stabilization sweep (default `2`).
    pub order_step: usize,
    /// Minimum allowed modal `T60` in seconds (default `0.05`).
    pub min_t60_s: f64,
    /// Maximum allowed modal `T60` ceiling in seconds (default `15.0`).
    pub max_t60_s: f64,
    /// Relative Tikhonov regularization factor for normal equations (default `1e-7`).
    pub tikhonov_reg: f64,
    /// Minimum spectral peak prominence in dB above `f_sch_hz` (default `0.5`).
    pub hf_peak_prominence_db: f64,
    /// Minimum inter-peak spacing in Hz above `f_sch_hz` (default `0.5`).
    pub hf_min_peak_spacing_hz: f64,
}

impl Default for LscfConfig {
    fn default() -> Self {
        Self {
            f_min_hz: 20.0,
            f_max_hz: 12_000.0,
            analyze_above_schroeder: false,
            subband_width_hz: 25.0,
            subband_overlap: 0.20,
            residue_band_width_hz: 50.0,
            residue_band_overlap: 0.10,
            epsilon_f: 0.05,
            epsilon_c: 0.10,
            vote_bin_hz: 0.5,
            vote_fraction: 0.40,
            k_mad: 3.0,
            room_volume_m3: None,
            min_poly_order: 4,
            max_poly_order: 24,
            order_step: 2,
            min_t60_s: 0.05,
            max_t60_s: 15.0,
            tikhonov_reg: 1e-7,
            hf_peak_prominence_db: 0.5,
            hf_min_peak_spacing_hz: 0.5,
        }
    }
}

/// Consolidated physical room mode in the common MIMO modal basis.
#[derive(Debug, Clone, PartialEq)]
pub struct ModalPole {
    /// Natural modal frequency `f_p` in Hz (`sqrt(c_p^2 + omega_d^2) / (2*pi)`).
    pub freq_hz: f64,
    /// Modal damping coefficient `c_p` in rad/s (`> 0`).
    pub damping_rad_s: f64,
    /// Modal reverberation time `T_60,p = 3 * ln(10) / c_p` in seconds.
    pub t60_s: f64,
    /// Number of input RIRs that voted for this mode.
    pub vote_count: usize,
    /// Fraction of input RIRs that voted for this mode.
    pub vote_fraction: f64,
    /// Inter-measurement standard deviation of per-RIR `T60` estimates in seconds.
    pub t60_std_s: f64,
}

impl ModalPole {
    /// Complex continuous-time upper-half-plane pole
    /// `lambda_p = -c_p + j * sqrt(max(0, omega_p^2 - c_p^2))`.
    #[must_use]
    pub fn complex_pole(&self) -> Complex<f64> {
        let omega = 2.0 * PI * self.freq_hz;
        let omega_d = (omega * omega - self.damping_rad_s * self.damping_rad_s)
            .max(0.0)
            .sqrt();
        Complex::new(-self.damping_rad_s, omega_d)
    }
}

/// Result of MIMO modal identification and per-RIR residue fitting (`000244`).
#[derive(Debug, Clone, PartialEq)]
pub struct MimoModalBasis {
    /// Common modal poles sorted by ascending `freq_hz`.
    pub poles: Vec<ModalPole>,
    /// Complex residues `[rir_index][pole_index]` stored as `(Re(r_p), Im(r_p))`.
    pub residues: Vec<Vec<(f64, f64)>>,
    /// Sample rate in Hz.
    pub sample_rate_hz: f64,
    /// Schroeder frequency in Hz used to separate modal LSCF and HF peak-picking.
    pub f_sch_hz: f64,
    /// Original lengths of the analyzed RIRs.
    pub rir_lengths: Vec<usize>,
    /// Normalized RMSE (`||h_syn - h||_2 / ||h||_2`) for each input RIR.
    pub reconstructed_nrmse: Vec<f64>,
}

impl MimoModalBasis {
    /// Synthesize a time-domain RIR of `num_samples` for `rir_index` using
    /// `h_syn(n) = 2 * Re(sum_p r_p * exp(lambda_p * n / f_s))` (`000244` Eq. 3).
    #[must_use]
    pub fn synthesize_rir(&self, rir_index: usize, num_samples: usize) -> Vec<f64> {
        let mut out = vec![0.0_f64; num_samples];
        self.synthesize_rir_into(rir_index, &mut out);
        out
    }

    /// Pre-allocated synthesis into `out` (`h_syn(n) = 2 * Re(sum_p r_p * z_p^n)`).
    pub fn synthesize_rir_into(&self, rir_index: usize, out: &mut [f64]) {
        out.fill(0.0);
        if rir_index >= self.residues.len()
            || self.poles.is_empty()
            || !self.sample_rate_hz.is_finite()
            || self.sample_rate_hz <= 0.0
        {
            return;
        }
        let dt = 1.0 / self.sample_rate_hz;
        let residues = &self.residues[rir_index];
        for (pole, &(ar, br)) in self.poles.iter().zip(residues.iter()) {
            if ar == 0.0 && br == 0.0 {
                continue;
            }
            let lam = pole.complex_pole();
            let step = (lam * dt).exp();
            let mut state = Complex::new(ar, br);
            for sample in out.iter_mut() {
                *sample += 2.0 * state.re;
                state *= step;
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct RawPole {
    freq_hz: f64,
    damping_rad_s: f64,
}

/// Reusable pre-allocated scratch workspace for [`extract_mimo_modal_basis_with_workspace`].
pub struct LscfWorkspace {
    cached_fft_len: usize,
    cached_fft: Option<Arc<dyn Fft<f64>>>,
    fft_buf: Vec<Complex<f64>>,
    spectra: Vec<Complex<f64>>,
    n_bins_keep: usize,
    n_fft: usize,
    // Subband LSCF pre-allocated buffers (sized to max_poly_order + 1)
    x_powers: Vec<Complex<f64>>,
    y_powers: Vec<Complex<f64>>,
    r_full: Vec<Complex<f64>>,
    s_full: Vec<Complex<f64>>,
    q_full: Vec<Complex<f64>>,
    order_poles: Vec<Vec<RawPole>>,
    stable_poles: Vec<RawPole>,
    per_rir_poles: Vec<Vec<RawPole>>,
    // Histogram & voting buffers
    bin_votes: Vec<Vec<RawPole>>,
    bin_last_rir: Vec<usize>,
    // Synthesis scratch
    syn_buf: Vec<f64>,
}

impl std::fmt::Debug for LscfWorkspace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LscfWorkspace")
            .field("cached_fft_len", &self.cached_fft_len)
            .field("n_fft", &self.n_fft)
            .finish_non_exhaustive()
    }
}

impl Default for LscfWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl LscfWorkspace {
    /// Create an empty reusable LSCF workspace.
    #[must_use]
    pub fn new() -> Self {
        Self {
            cached_fft_len: 0,
            cached_fft: None,
            fft_buf: Vec::new(),
            spectra: Vec::new(),
            n_bins_keep: 0,
            n_fft: 0,
            x_powers: Vec::new(),
            y_powers: Vec::new(),
            r_full: Vec::new(),
            s_full: Vec::new(),
            q_full: Vec::new(),
            order_poles: Vec::new(),
            stable_poles: Vec::new(),
            per_rir_poles: Vec::new(),
            bin_votes: Vec::new(),
            bin_last_rir: Vec::new(),
            syn_buf: Vec::new(),
        }
    }

    fn ensure_fft(&mut self, n_fft: usize) -> Arc<dyn Fft<f64>> {
        if self.cached_fft_len != n_fft {
            self.cached_fft = None;
            self.cached_fft_len = n_fft;
        }
        let plan = self.cached_fft.get_or_insert_with(|| {
            let mut planner = FftPlanner::<f64>::new();
            planner.plan_fft_forward(n_fft)
        });
        Arc::clone(plan)
    }
}

/// Extract a consolidated MIMO modal basis from a set of synchronized RIRs
/// (`000244`).
pub fn extract_mimo_modal_basis(
    rirs: &[&[f64]],
    sample_rate: f64,
    f_sch_hz: f64,
    config: &LscfConfig,
) -> Result<MimoModalBasis, String> {
    let mut ws = LscfWorkspace::new();
    extract_mimo_modal_basis_with_workspace(rirs, sample_rate, f_sch_hz, config, &mut ws)
}

/// Extract a consolidated MIMO modal basis reusing pre-allocated scratch buffers
/// in `ws`.
pub fn extract_mimo_modal_basis_with_workspace(
    rirs: &[&[f64]],
    sample_rate: f64,
    f_sch_hz: f64,
    config: &LscfConfig,
    ws: &mut LscfWorkspace,
) -> Result<MimoModalBasis, String> {
    validate_inputs(rirs, sample_rate, f_sch_hz, config)?;

    let m_rirs = rirs.len();
    let max_rir_len = rirs.iter().map(|r| r.len()).max().unwrap_or(0);
    // Choose zero-padded FFT length targeting <= 0.20 Hz bin resolution so
    // 25 Hz sub-bands contain >= 120 frequency samples.
    let min_bins_for_res = (sample_rate / 0.20).ceil() as usize;
    let base_len = (max_rir_len * 2).max(min_bins_for_res).max(4096);
    let n_fft = base_len.next_power_of_two().min(262_144);
    let df = sample_rate / n_fft as f64;

    let f_min = config.f_min_hz.max(df);
    let nyquist_guard = 0.48 * sample_rate;
    let f_lscf_top = f_sch_hz.min(nyquist_guard);
    let f_eval_top = if config.analyze_above_schroeder {
        config.f_max_hz.max(f_lscf_top).min(nyquist_guard)
    } else {
        f_lscf_top
    };
    if f_eval_top <= f_min {
        return Err("analysis frequency upper bound must exceed f_min_hz".to_string());
    }

    let max_bin = ((f_eval_top + 10.0) / df).ceil() as usize;
    let n_bins_keep = max_bin.min(n_fft / 2).max(1);
    ws.n_fft = n_fft;
    ws.n_bins_keep = n_bins_keep;

    // Precompute zero-padded FFT spectra for all RIRs into flat workspace buffer.
    let fft = ws.ensure_fft(n_fft);
    ws.fft_buf.resize(n_fft, Complex::new(0.0, 0.0));
    ws.spectra
        .resize(m_rirs * n_bins_keep, Complex::new(0.0, 0.0));
    let mut total_energies = Vec::with_capacity(m_rirs);
    let mut noise_bin_powers = Vec::with_capacity(m_rirs);
    for (rir_idx, rir) in rirs.iter().enumerate() {
        let tot_e: f64 = rir.iter().map(|&x| x * x).sum();
        total_energies.push(tot_e);
        // Estimate white-noise FFT bin power from the last 10% of the RIR when
        // the signal has decayed by at least 20 dB relative to the first 10%.
        let n_len = rir.len();
        let head_len = (n_len / 10).max(1);
        let tail_start = n_len.saturating_sub(head_len);
        let head_ms = rir[..head_len].iter().map(|&x| x * x).sum::<f64>() / head_len as f64;
        let tail_ms = rir[tail_start..].iter().map(|&x| x * x).sum::<f64>()
            / (n_len - tail_start).max(1) as f64;
        let n_bin_pow = if tail_ms > 0.0 && tail_ms < 0.01 * head_ms {
            n_len as f64 * tail_ms
        } else {
            0.0
        };
        noise_bin_powers.push(n_bin_pow);

        ws.fft_buf.fill(Complex::new(0.0, 0.0));
        for (i, &v) in rir.iter().enumerate() {
            ws.fft_buf[i] = Complex::new(v, 0.0);
        }
        fft.process(&mut ws.fft_buf);
        let dst = &mut ws.spectra[rir_idx * n_bins_keep..(rir_idx + 1) * n_bins_keep];
        dst.copy_from_slice(&ws.fft_buf[..n_bins_keep]);
    }

    // Stage 1: Per-RIR sub-band LSCF below f_Sch (+ optional HF peak picking).
    let max_ord = config.max_poly_order.max(config.min_poly_order).max(4);
    let dim = max_ord + 1;
    ws.x_powers.resize(dim, Complex::new(0.0, 0.0));
    ws.y_powers.resize(dim, Complex::new(0.0, 0.0));
    ws.r_full.resize(dim * dim, Complex::new(0.0, 0.0));
    ws.s_full.resize(dim * dim, Complex::new(0.0, 0.0));
    ws.q_full.resize(dim * dim, Complex::new(0.0, 0.0));

    ws.per_rir_poles.resize_with(m_rirs, Vec::new);
    for poles_vec in &mut ws.per_rir_poles {
        poles_vec.clear();
    }

    let step_hz = (config.subband_width_hz * (1.0 - config.subband_overlap)).max(1.0);
    let est_volume_m3 = config.room_volume_m3.unwrap_or_else(|| {
        // Invert Schroeder formula f_Sch ≈ 2000 * sqrt(T60 / V) with nominal T60 = 0.8 s.
        (2000.0 / f_sch_hz.max(20.0)).powi(2) * 0.8
    });

    for rir_idx in 0..m_rirs {
        let mut band_lo = f_min;
        while band_lo < f_lscf_top {
            let band_hi = (band_lo + config.subband_width_hz).min(f_lscf_top);
            if band_hi - band_lo < 2.0 * df {
                break;
            }
            extract_subband_poles_for_rir(
                ws,
                rir_idx,
                rirs[rir_idx].len(),
                total_energies[rir_idx],
                noise_bin_powers[rir_idx],
                sample_rate,
                band_lo,
                band_hi,
                df,
                est_volume_m3,
                config,
            );
            // Copy deduplicated stable poles from ws.stable_poles into per_rir_poles[rir_idx]
            ws.per_rir_poles[rir_idx].extend_from_slice(&ws.stable_poles);
            if band_hi >= f_lscf_top {
                break;
            }
            band_lo += step_hz;
        }

        if config.analyze_above_schroeder && f_eval_top > f_lscf_top {
            extract_hf_peaks_for_rir(
                &ws.spectra[rir_idx * n_bins_keep..(rir_idx + 1) * n_bins_keep],
                f_lscf_top,
                f_eval_top,
                df,
                config,
                &mut ws.per_rir_poles[rir_idx],
            );
        }
    }

    // Stage 2: Common pole basis via 0.5 Hz histogram voting.
    let poles = consolidate_common_poles(ws, m_rirs, f_min, f_eval_top, config);

    // Stage 3: Per-RIR 50 Hz banded Tikhonov residue refit with MAD outlier rejection.
    let mut residues = vec![vec![(0.0_f64, 0.0_f64); poles.len()]; m_rirs];
    if !poles.is_empty() {
        for rir_idx in 0..m_rirs {
            solve_banded_residues_for_rir(
                &ws.spectra[rir_idx * n_bins_keep..(rir_idx + 1) * n_bins_keep],
                rirs[rir_idx].len(),
                sample_rate,
                df,
                f_min,
                f_eval_top,
                &poles,
                config,
                &mut residues[rir_idx],
            );
        }
    }

    let basis_tmp = MimoModalBasis {
        poles,
        residues,
        sample_rate_hz: sample_rate,
        f_sch_hz,
        rir_lengths: rirs.iter().map(|r| r.len()).collect(),
        reconstructed_nrmse: Vec::with_capacity(m_rirs),
    };

    let mut reconstructed_nrmse = Vec::with_capacity(m_rirs);
    for (rir_idx, rir) in rirs.iter().enumerate() {
        ws.syn_buf.resize(rir.len(), 0.0);
        basis_tmp.synthesize_rir_into(rir_idx, &mut ws.syn_buf);
        let mut num_sq = 0.0_f64;
        let mut den_sq = 0.0_f64;
        for (&s, &h) in ws.syn_buf.iter().zip(rir.iter()) {
            let diff = s - h;
            num_sq += diff * diff;
            den_sq += h * h;
        }
        let nrmse = if den_sq > 0.0 {
            (num_sq / den_sq).sqrt()
        } else {
            0.0
        };
        reconstructed_nrmse.push(nrmse);
    }

    Ok(MimoModalBasis {
        poles: basis_tmp.poles,
        residues: basis_tmp.residues,
        sample_rate_hz: basis_tmp.sample_rate_hz,
        f_sch_hz: basis_tmp.f_sch_hz,
        rir_lengths: basis_tmp.rir_lengths,
        reconstructed_nrmse,
    })
}

fn validate_inputs(
    rirs: &[&[f64]],
    sample_rate: f64,
    f_sch_hz: f64,
    config: &LscfConfig,
) -> Result<(), String> {
    if rirs.is_empty() {
        return Err("at least one RIR is required".to_string());
    }
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Err("sample_rate must be finite and positive".to_string());
    }
    if !f_sch_hz.is_finite() || f_sch_hz <= 0.0 {
        return Err("f_sch_hz must be finite and positive".to_string());
    }
    if !config.subband_width_hz.is_finite()
        || config.subband_width_hz <= 0.0
        || !(0.0..1.0).contains(&config.subband_overlap)
    {
        return Err("invalid subband width or overlap".to_string());
    }
    if !config.residue_band_width_hz.is_finite()
        || config.residue_band_width_hz <= 0.0
        || !(0.0..1.0).contains(&config.residue_band_overlap)
    {
        return Err("invalid residue band width or overlap".to_string());
    }
    if !(0.0..=1.0).contains(&config.vote_fraction) || config.vote_bin_hz <= 0.0 {
        return Err("invalid vote_fraction or vote_bin_hz".to_string());
    }
    if config.order_step == 0 || config.min_poly_order == 0 {
        return Err("polynomial order and step must be positive".to_string());
    }
    for (idx, rir) in rirs.iter().enumerate() {
        if rir.is_empty() {
            return Err(format!("RIR at index {idx} is empty"));
        }
        if rir.iter().any(|x| !x.is_finite()) {
            return Err(format!("RIR at index {idx} contains non-finite values"));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn extract_subband_poles_for_rir(
    ws: &mut LscfWorkspace,
    rir_idx: usize,
    rir_len: usize,
    total_rir_energy: f64,
    noise_bin_power: f64,
    sample_rate: f64,
    band_lo: f64,
    band_hi: f64,
    df: f64,
    volume_m3: f64,
    config: &LscfConfig,
) {
    ws.stable_poles.clear();
    let k_lo = ((band_lo / df).floor() as usize).max(1);
    let k_hi = ((band_hi / df).ceil() as usize).min(ws.n_bins_keep.saturating_sub(1));
    if k_hi <= k_lo + 4 {
        return;
    }
    let num_bins = k_hi - k_lo + 1;

    // Weyl modal density integral over [band_lo, band_hi]:
    // N_modes ≈ 4*pi*V / (3 * c^3) * (f_hi^3 - f_lo^3)
    const C: f64 = 343.0;
    let weyl_modes =
        (4.0 * PI * volume_m3 / (3.0 * C * C * C)) * (band_hi.powi(3) - band_lo.powi(3));
    let weyl_cap = ((weyl_modes.ceil() as usize) * 2 + 8)
        .clamp(config.min_poly_order + 2, config.max_poly_order);

    let min_ord = config.min_poly_order.min(num_bins / 6).max(2);
    let max_ord = config
        .max_poly_order
        .min(weyl_cap)
        .min(num_bins / 4)
        .max(min_ord);
    let step = config.order_step.max(1);
    let dim = max_ord + 1;

    let f_center = 0.5 * (band_lo + band_hi);
    let omega0 = 2.0 * PI * f_center;
    let bw = (band_hi - band_lo).max(df);
    let time_const = 0.40 / bw;

    // Normalize subband spectrum for amplitude-invariant Tikhonov regularization.
    let spec_offset = rir_idx * ws.n_bins_keep;
    let mut band_power = 0.0_f64;
    let mut max_bin_power = 0.0_f64;
    for k in k_lo..=k_hi {
        let p = ws.spectra[spec_offset + k].norm_sqr();
        band_power += p;
        if p > max_bin_power {
            max_bin_power = p;
        }
    }
    if band_power <= 1e-30 {
        return;
    }
    if noise_bin_power > 0.0 && max_bin_power < 12.0 * noise_bin_power {
        return;
    }
    let inv_rms = (num_bins as f64 / band_power).sqrt();

    ws.r_full[..dim * dim].fill(Complex::new(0.0, 0.0));
    ws.s_full[..dim * dim].fill(Complex::new(0.0, 0.0));
    ws.q_full[..dim * dim].fill(Complex::new(0.0, 0.0));

    for k in k_lo..=k_hi {
        let f_k = k as f64 * df;
        let omega_rel = 2.0 * PI * f_k - omega0;
        let z = Complex::from_polar(1.0, omega_rel * time_const);
        let h = ws.spectra[spec_offset + k] * inv_rms;

        ws.x_powers[0] = Complex::new(1.0, 0.0);
        ws.y_powers[0] = -h;
        for m in 1..dim {
            ws.x_powers[m] = ws.x_powers[m - 1] * z;
            ws.y_powers[m] = -h * ws.x_powers[m];
        }

        for r in 0..dim {
            let xr_conj = ws.x_powers[r].conj();
            let yr_conj = ws.y_powers[r].conj();
            let row = r * dim;
            for c in 0..dim {
                let xc = ws.x_powers[c];
                let yc = ws.y_powers[c];
                ws.r_full[row + c] += xr_conj * xc;
                ws.s_full[row + c] += xr_conj * yc;
                ws.q_full[row + c] += yr_conj * yc;
            }
        }
    }

    let num_orders = ((max_ord - min_ord) / step) + 1;
    if ws.order_poles.len() < num_orders {
        ws.order_poles.resize_with(num_orders, Vec::new);
    }
    for v in &mut ws.order_poles[..num_orders] {
        v.clear();
    }

    let max_c = 3.0 * LN_10 / config.min_t60_s.max(1e-3);
    let min_c = 3.0 * LN_10 / config.max_t60_s.max(config.min_t60_s + 0.1);

    for (ord_idx, ord) in (min_ord..=max_ord).step_by(step).enumerate() {
        let p_dim = ord + 1;
        let mut r_mat = DMatrix::<Complex<f64>>::zeros(p_dim, p_dim);
        let mut s_mat = DMatrix::<Complex<f64>>::zeros(p_dim, p_dim);
        let mut q_mat = DMatrix::<Complex<f64>>::zeros(p_dim, p_dim);
        for r in 0..p_dim {
            for c in 0..p_dim {
                r_mat[(r, c)] = ws.r_full[r * dim + c];
                s_mat[(r, c)] = ws.s_full[r * dim + c];
                q_mat[(r, c)] = ws.q_full[r * dim + c];
            }
        }
        // Small ridge on R for strict invertibility.
        let r_scale = r_mat[(0, 0)].re.max(1.0) * 1e-12;
        for i in 0..p_dim {
            r_mat[(i, i)] += Complex::new(r_scale, 0.0);
        }
        let Some(x_mat) = r_mat.lu().solve(&s_mat) else {
            continue;
        };
        let m_red = q_mat - s_mat.adjoint() * x_mat;

        // Solve M_red[0..ord, 0..ord] * a = -M_red[0..ord, ord] (monic a_ord = 1).
        let mut lhs = m_red.view((0, 0), (ord, ord)).into_owned();
        let rhs = -m_red.view((0, ord), (ord, 1)).into_owned();
        let diag_mean = (0..ord).map(|i| lhs[(i, i)].re.abs()).sum::<f64>() / ord as f64;
        let reg = (config.tikhonov_reg * diag_mean).max(1e-14);
        for i in 0..ord {
            lhs[(i, i)] += Complex::new(reg, 0.0);
        }
        let Some(alpha) = lhs.lu().solve(&rhs) else {
            continue;
        };

        // Companion matrix of A(z) = z^ord + alpha[ord-1]*z^(ord-1) + ... + alpha[0]
        let mut comp = DMatrix::<Complex<f64>>::zeros(ord, ord);
        for i in 1..ord {
            comp[(i, i - 1)] = Complex::new(1.0, 0.0);
        }
        for i in 0..ord {
            comp[(i, ord - 1)] = -alpha[(i, 0)];
        }

        let schur = comp.schur();
        let (_q, t_mat) = schur.unpack();
        for i in 0..ord {
            let z_p = t_mat[(i, i)];
            let mag = z_p.norm();
            if !mag.is_finite() || mag <= 1e-12 || mag >= 1.0 {
                continue;
            }
            // z = exp((s - j*omega0)*T) => s = ln(z)/T + j*omega0
            let lam = Complex::new(mag.ln(), z_p.arg()) / time_const + Complex::new(0.0, omega0);
            let c_p = -lam.re;
            let omega_d = lam.im;
            if c_p < min_c || c_p > max_c || omega_d <= 0.0 {
                continue;
            }
            let omega_n = (c_p * c_p + omega_d * omega_d).sqrt();
            let f_p = omega_n / (2.0 * PI);
            if f_p < band_lo || f_p > band_hi {
                continue;
            }
            ws.order_poles[ord_idx].push(RawPole {
                freq_hz: f_p,
                damping_rad_s: c_p,
            });
        }
    }

    // Stabilization diagram: collect poles stable across consecutive orders and
    // cluster per-order duplicates within half-bin tolerance.
    let mut stabilized = Vec::<RawPole>::new();
    for ord_idx in 1..num_orders {
        let prev = &ws.order_poles[ord_idx - 1];
        let curr = &ws.order_poles[ord_idx];
        for &p in curr {
            let max_df_abs = (config.epsilon_f * p.freq_hz).min(1.0);
            let is_stable = prev.iter().any(|&q| {
                let df_abs = (p.freq_hz - q.freq_hz).abs();
                let df_rel = df_abs / p.freq_hz.max(1.0);
                let dc_rel = (p.damping_rad_s - q.damping_rad_s).abs() / p.damping_rad_s.max(1e-6);
                df_rel <= config.epsilon_f && df_abs <= max_df_abs && dc_rel <= config.epsilon_c
            });
            if is_stable {
                stabilized.push(p);
            }
        }
    }
    if stabilized.is_empty() {
        return;
    }

    stabilized.sort_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz));
    let merge_bw = config.vote_bin_hz.max(0.25);
    let min_cluster_hits = if num_orders >= 4 { 2 } else { 1 };
    let mut candidates = Vec::<RawPole>::new();
    let mut start = 0usize;
    while start < stabilized.len() {
        let mut end = start + 1;
        while end < stabilized.len()
            && stabilized[end].freq_hz - stabilized[start].freq_hz <= merge_bw
        {
            end += 1;
        }
        let cluster = &stabilized[start..end];
        if cluster.len() >= min_cluster_hits {
            let mut fs: Vec<f64> = cluster.iter().map(|p| p.freq_hz).collect();
            let mut cs: Vec<f64> = cluster.iter().map(|p| p.damping_rad_s).collect();
            candidates.push(RawPole {
                freq_hz: median_in_place(&mut fs),
                damping_rad_s: median_in_place(&mut cs),
            });
        }
        start = end;
    }

    if candidates.is_empty() {
        return;
    }

    // Stage 1 banded LS verification & MAD outlier rejection (`000244` §3.2):
    // rejects pure-noise subbands and anomalous/negligible spurious poles.
    let spec = &ws.spectra[spec_offset..spec_offset + ws.n_bins_keep];
    let modal_candidates: Vec<ModalPole> = candidates
        .iter()
        .map(|p| ModalPole {
            freq_hz: p.freq_hz,
            damping_rad_s: p.damping_rad_s,
            t60_s: 3.0 * LN_10 / p.damping_rad_s,
            vote_count: 1,
            vote_fraction: 1.0,
            t60_std_s: 0.0,
        })
        .collect();
    let active: Vec<usize> = (0..modal_candidates.len()).collect();
    let dt = 1.0 / sample_rate;
    let n_rir_f = rir_len as f64;
    let Some(coeffs) = solve_band_ls(
        spec,
        k_lo,
        k_hi,
        df,
        dt,
        n_rir_f,
        &modal_candidates,
        &active,
        config.tikhonov_reg,
    ) else {
        return;
    };

    // Check subband fit R^2 (explained spectral power >= 30% of band_power)
    let mut residual_power = 0.0_f64;
    for (k, &spec_k) in spec.iter().enumerate().take(k_hi + 1).skip(k_lo) {
        let omega = 2.0 * PI * (k as f64 * df);
        let mut h_hat = Complex::new(0.0, 0.0);
        for (p_idx, &(ar, br)) in coeffs.iter().enumerate() {
            let lam = modal_candidates[p_idx].complex_pole();
            let r_p = Complex::new(ar, br);
            let z1 = (lam - Complex::new(0.0, omega)) * dt;
            let z2 = (lam.conj() - Complex::new(0.0, omega)) * dt;
            let t1 = (Complex::new(1.0, 0.0) - (z1 * n_rir_f).exp())
                / (Complex::new(1.0, 0.0) - z1.exp());
            let t2 = (Complex::new(1.0, 0.0) - (z2 * n_rir_f).exp())
                / (Complex::new(1.0, 0.0) - z2.exp());
            h_hat += r_p * t1 + r_p.conj() * t2;
        }
        residual_power += (spec_k - h_hat).norm_sqr();
    }
    if residual_power > 0.70 * band_power {
        return;
    }

    // Per-pole energy significance and MAD upper-tail outlier rejection
    let min_pole_energy = (1e-6 * total_rir_energy).max(1e-24);
    let mags: Vec<f64> = coeffs
        .iter()
        .map(|&(a, b)| (a * a + b * b).sqrt())
        .collect();
    let max_mag = if candidates.len() >= 4 {
        let mut sorted = mags.clone();
        let med = median_in_place(&mut sorted);
        let mut devs: Vec<f64> = mags.iter().map(|&m| (m - med).abs()).collect();
        let mad = 1.4826 * median_in_place(&mut devs);
        if mad > 0.0 {
            med + config.k_mad * mad
        } else {
            f64::INFINITY
        }
    } else {
        f64::INFINITY
    };

    for (idx, &pole) in candidates.iter().enumerate() {
        let r_mag = mags[idx];
        let pole_energy = (r_mag * r_mag * sample_rate) / pole.damping_rad_s.max(1e-6);
        if r_mag > max_mag || pole_energy < min_pole_energy {
            continue;
        }
        // Require genuine two-sided local spectral peak prominence (>= 0.8 dB)
        // near `pole.freq_hz` so smooth 1/omega modal skirts + noise do not
        // generate spurious poles.
        let half_bw_hz = (pole.damping_rad_s / (2.0 * PI)).max(1.5);
        let k_center = ((pole.freq_hz / df).round() as usize).clamp(1, spec.len() - 1);
        let k_peak_lo = (((pole.freq_hz - half_bw_hz) / df).floor() as usize).max(1);
        let k_peak_hi = (((pole.freq_hz + half_bw_hz) / df).ceil() as usize).min(spec.len() - 1);
        let peak_db = (k_peak_lo..=k_peak_hi)
            .map(|k| 20.0 * spec[k].norm().max(1e-18).log10())
            .fold(f64::NEG_INFINITY, f64::max);
        let span_bins = ((8.0 / df).ceil() as usize).max(4);
        let l_lo = k_center.saturating_sub(span_bins).max(1);
        let l_hi = k_center.saturating_sub(1).max(l_lo);
        let r_lo = (k_center + 1).min(spec.len() - 1);
        let r_hi = (k_center + span_bins).min(spec.len() - 1).max(r_lo);
        let left_min_db = (l_lo..=l_hi)
            .map(|k| 20.0 * spec[k].norm().max(1e-18).log10())
            .fold(f64::INFINITY, f64::min);
        let right_min_db = (r_lo..=r_hi)
            .map(|k| 20.0 * spec[k].norm().max(1e-18).log10())
            .fold(f64::INFINITY, f64::min);
        if peak_db - left_min_db >= 0.8 && peak_db - right_min_db >= 0.8 {
            ws.stable_poles.push(pole);
        }
    }
}

fn extract_hf_peaks_for_rir(
    spectrum: &[Complex<f64>],
    f_lo: f64,
    f_hi: f64,
    df: f64,
    config: &LscfConfig,
    out: &mut Vec<RawPole>,
) {
    let k_lo = ((f_lo / df).ceil() as usize).max(2);
    let k_hi = ((f_hi / df).floor() as usize).min(spectrum.len().saturating_sub(2));
    if k_hi <= k_lo + 2 {
        return;
    }

    let min_bins = ((config.hf_min_peak_spacing_hz / df).round() as usize).max(1);
    let mut last_peak_k = 0usize;
    // Rough band-average damping fallback when HF peak-picking is enabled.
    let default_c = 3.0 * LN_10 / 0.5;
    for k in k_lo..=k_hi {
        let m0 = spectrum[k].norm();
        if m0 <= 1e-18 {
            continue;
        }
        let m_prev = spectrum[k - 1].norm();
        let m_next = spectrum[k + 1].norm();
        if m0 > m_prev && m0 >= m_next {
            let db_center = 20.0 * m0.log10();
            let nb_lo = k.saturating_sub(min_bins.max(3));
            let nb_hi = (k + min_bins.max(3)).min(spectrum.len() - 1);
            let local_min = (nb_lo..=nb_hi)
                .map(|j| 20.0 * spectrum[j].norm().max(1e-18).log10())
                .fold(f64::INFINITY, f64::min);
            if db_center - local_min >= config.hf_peak_prominence_db
                && (last_peak_k == 0 || k - last_peak_k >= min_bins)
            {
                out.push(RawPole {
                    freq_hz: k as f64 * df,
                    damping_rad_s: default_c,
                });
                last_peak_k = k;
            }
        }
    }
}

fn consolidate_common_poles(
    ws: &mut LscfWorkspace,
    m_rirs: usize,
    f_min: f64,
    f_max: f64,
    config: &LscfConfig,
) -> Vec<ModalPole> {
    let bin_w = config.vote_bin_hz;
    let num_bins = (((f_max - f_min) / bin_w).ceil() as usize).max(1) + 1;
    if ws.bin_votes.len() < num_bins {
        ws.bin_votes.resize_with(num_bins, Vec::new);
    }
    for b in &mut ws.bin_votes[..num_bins] {
        b.clear();
    }
    ws.bin_last_rir.resize(num_bins, usize::MAX);
    ws.bin_last_rir[..num_bins].fill(usize::MAX);

    for rir_idx in 0..m_rirs {
        for &pole in &ws.per_rir_poles[rir_idx] {
            if pole.freq_hz < f_min || pole.freq_hz > f_max {
                continue;
            }
            let bin = (((pole.freq_hz - f_min) / bin_w).floor() as usize).min(num_bins - 1);
            // Each RIR contributes at most one vote per histogram bin.
            if ws.bin_last_rir[bin] != rir_idx {
                ws.bin_last_rir[bin] = rir_idx;
                ws.bin_votes[bin].push(pole);
            }
        }
    }

    // Collect non-empty bins, merging adjacent split bins whose medians fall
    // within 0.75 * vote_bin_hz (prevents bin-edge splitting across noisy RIRs).
    struct BinSummary {
        freq_hz: f64,
        damping_rad_s: f64,
        vote_count: usize,
        t60_std_s: f64,
        samples: Vec<RawPole>,
    }

    let mut summaries = Vec::<BinSummary>::new();
    for votes in ws.bin_votes.iter().take(num_bins) {
        if votes.is_empty() {
            continue;
        }
        let mut fs: Vec<f64> = votes.iter().map(|p| p.freq_hz).collect();
        let mut cs: Vec<f64> = votes.iter().map(|p| p.damping_rad_s).collect();
        let ts: Vec<f64> = votes
            .iter()
            .map(|p| 3.0 * LN_10 / p.damping_rad_s)
            .collect();
        summaries.push(BinSummary {
            freq_hz: median_in_place(&mut fs),
            damping_rad_s: median_in_place(&mut cs),
            vote_count: votes.len(),
            t60_std_s: std_dev(&ts),
            samples: votes.clone(),
        });
    }

    // Merge adjacent summaries closer than 0.75 * bin_w
    let mut merged: Vec<BinSummary> = Vec::with_capacity(summaries.len());
    for s in summaries {
        if let Some(prev) = merged.last_mut()
            && (s.freq_hz - prev.freq_hz).abs() < 0.75 * bin_w
        {
            prev.samples.extend_from_slice(&s.samples);
            let mut fs: Vec<f64> = prev.samples.iter().map(|p| p.freq_hz).collect();
            let mut cs: Vec<f64> = prev.samples.iter().map(|p| p.damping_rad_s).collect();
            let ts: Vec<f64> = prev
                .samples
                .iter()
                .map(|p| 3.0 * LN_10 / p.damping_rad_s)
                .collect();
            prev.freq_hz = median_in_place(&mut fs);
            prev.damping_rad_s = median_in_place(&mut cs);
            prev.vote_count = prev.vote_count.max(s.vote_count).min(m_rirs);
            // If adjacent split bins came from distinct RIRs, sum up to m_rirs.
            let combined = (prev.samples.len()).min(m_rirs);
            prev.vote_count = combined;
            prev.t60_std_s = std_dev(&ts);
        } else {
            merged.push(s);
        }
    }

    let min_votes = ((config.vote_fraction * m_rirs as f64).ceil() as usize).max(1);
    let mut common = Vec::new();
    for s in merged {
        if s.vote_count >= min_votes {
            let t60_s = 3.0 * LN_10 / s.damping_rad_s;
            common.push(ModalPole {
                freq_hz: s.freq_hz,
                damping_rad_s: s.damping_rad_s,
                t60_s,
                vote_count: s.vote_count,
                vote_fraction: s.vote_count as f64 / m_rirs as f64,
                t60_std_s: s.t60_std_s,
            });
        }
    }
    common.sort_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz));
    common
}

#[allow(clippy::too_many_arguments)]
fn solve_banded_residues_for_rir(
    spectrum: &[Complex<f64>],
    rir_len: usize,
    sample_rate: f64,
    df: f64,
    f_min: f64,
    f_max: f64,
    poles: &[ModalPole],
    config: &LscfConfig,
    out_residues: &mut [(f64, f64)],
) {
    out_residues.fill((0.0, 0.0));
    let bw = config.residue_band_width_hz;
    let step = (bw * (1.0 - config.residue_band_overlap)).max(1.0);
    let half_ov = 0.5 * bw * config.residue_band_overlap;
    let dt = 1.0 / sample_rate;
    let n_rir_f = rir_len as f64;

    let mut band_lo = f_min;
    while band_lo < f_max {
        let band_hi = (band_lo + bw).min(f_max);
        let core_lo = if band_lo <= f_min + 1e-9 {
            f_min
        } else {
            band_lo + half_ov
        };
        let core_hi = if band_hi >= f_max - 1e-9 {
            f_max + 1e-9
        } else {
            band_hi - half_ov
        };

        // Include poles in [band_lo - half_ov, band_hi + half_ov] for boundary stability
        let active_indices: Vec<usize> = poles
            .iter()
            .enumerate()
            .filter(|(_, p)| p.freq_hz >= band_lo - half_ov && p.freq_hz <= band_hi + half_ov)
            .map(|(idx, _)| idx)
            .collect();

        if !active_indices.is_empty() {
            let k_lo = ((band_lo / df).floor() as usize).max(1);
            let k_hi = ((band_hi / df).ceil() as usize).min(spectrum.len().saturating_sub(1));
            if k_hi > k_lo {
                let n_freq = k_hi - k_lo + 1;
                let mut kept = active_indices.clone();

                let mut solved = solve_band_ls(
                    spectrum,
                    k_lo,
                    k_hi,
                    df,
                    dt,
                    n_rir_f,
                    poles,
                    &kept,
                    config.tikhonov_reg,
                );

                // Iterative MAD outlier rejection (`k_MAD = 3.0`, `000244` §3.2)
                if kept.len() >= 4
                    && let Some(ref coeffs) = solved
                {
                    let mut mags: Vec<f64> = coeffs
                        .iter()
                        .map(|&(a, b)| (a * a + b * b).sqrt())
                        .collect();
                    let mut mags_sorted = mags.clone();
                    let med = median_in_place(&mut mags_sorted);
                    let mut devs: Vec<f64> = mags.iter().map(|&m| (m - med).abs()).collect();
                    let mad = 1.4826 * median_in_place(&mut devs);
                    if mad > 0.0 {
                        let thresh = med + config.k_mad * mad;
                        let filtered: Vec<usize> = kept
                            .iter()
                            .zip(mags.iter())
                            .filter(|&(_, &mag)| mag <= thresh)
                            .map(|(&idx, _)| idx)
                            .collect();
                        if !filtered.is_empty() && filtered.len() < kept.len() {
                            kept = filtered;
                            if let Some(res2) = solve_band_ls(
                                spectrum,
                                k_lo,
                                k_hi,
                                df,
                                dt,
                                n_rir_f,
                                poles,
                                &kept,
                                config.tikhonov_reg,
                            ) {
                                solved = Some(res2);
                            }
                        }
                    }
                    let _ = &mut mags;
                }

                if let Some(coeffs) = solved {
                    for (&pole_idx, &(a, b)) in kept.iter().zip(coeffs.iter()) {
                        let f_p = poles[pole_idx].freq_hz;
                        if f_p >= core_lo && f_p <= core_hi {
                            out_residues[pole_idx] = (a, b);
                        }
                    }
                }
                let _ = n_freq;
            }
        }

        if band_hi >= f_max {
            break;
        }
        band_lo += step;
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_band_ls(
    spectrum: &[Complex<f64>],
    k_lo: usize,
    k_hi: usize,
    df: f64,
    dt: f64,
    n_rir_f: f64,
    poles: &[ModalPole],
    active: &[usize],
    tikhonov_reg: f64,
) -> Option<Vec<(f64, f64)>> {
    let p_cnt = active.len();
    let n_freq = k_hi - k_lo + 1;
    let rows = 2 * n_freq;
    let cols = 2 * p_cnt;
    let mut a_mat = DMatrix::<f64>::zeros(rows, cols);
    let mut y_vec = DVector::<f64>::zeros(rows);

    for (row_k, k) in (k_lo..=k_hi).enumerate() {
        let omega = 2.0 * PI * (k as f64 * df);
        let h = spectrum[k];
        y_vec[2 * row_k] = h.re;
        y_vec[2 * row_k + 1] = h.im;

        for (col_p, &pole_idx) in active.iter().enumerate() {
            let lam = poles[pole_idx].complex_pole();
            let lam_c = lam.conj();
            // Exact finite-length DFT of exp(lam * n * dt) over n = 0..N-1:
            // sum_{n=0}^{N-1} exp((lam - j*omega)*n*dt)
            // = (1 - exp((lam - j*omega)*N*dt)) / (1 - exp((lam - j*omega)*dt))
            let z1 = (lam - Complex::new(0.0, omega)) * dt;
            let z2 = (lam_c - Complex::new(0.0, omega)) * dt;
            let t1 = (Complex::new(1.0, 0.0) - (z1 * n_rir_f).exp())
                / (Complex::new(1.0, 0.0) - z1.exp());
            let t2 = (Complex::new(1.0, 0.0) - (z2 * n_rir_f).exp())
                / (Complex::new(1.0, 0.0) - z2.exp());

            let g = t1 + t2; // coefficient of Re(r_p) = a_p
            let f = Complex::new(0.0, 1.0) * (t1 - t2); // coefficient of Im(r_p) = b_p

            a_mat[(2 * row_k, col_p)] = g.re;
            a_mat[(2 * row_k + 1, col_p)] = g.im;
            a_mat[(2 * row_k, p_cnt + col_p)] = f.re;
            a_mat[(2 * row_k + 1, p_cnt + col_p)] = f.im;
        }
    }

    let mut ata = a_mat.transpose() * &a_mat;
    let aty = a_mat.transpose() * y_vec;
    let diag_mean = (0..cols).map(|i| ata[(i, i)].abs()).sum::<f64>() / cols as f64;
    let reg = (tikhonov_reg * diag_mean).max(1e-14);
    for i in 0..cols {
        ata[(i, i)] += reg;
    }

    let sol = ata.cholesky()?.solve(&aty);
    let mut out = Vec::with_capacity(p_cnt);
    for p in 0..p_cnt {
        out.push((sol[p], sol[p_cnt + p]));
    }
    Some(out)
}

fn median_in_place(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(f64::total_cmp);
    let mid = vals.len() / 2;
    if vals.len().is_multiple_of(2) {
        0.5 * (vals[mid - 1] + vals[mid])
    } else {
        vals[mid]
    }
}

fn std_dev(vals: &[f64]) -> f64 {
    if vals.len() < 2 {
        return 0.0;
    }
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let var = vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    var.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_two_mode_rir(
        sample_rate: f64,
        duration_s: f64,
        r1: (f64, f64),
        r2: (f64, f64),
        snr_db: f64,
        seed: u64,
    ) -> Vec<f64> {
        let n = (sample_rate * duration_s).round() as usize;
        let f1 = 42.0_f64;
        let t60_1 = 0.85_f64;
        let c1 = 3.0 * LN_10 / t60_1;
        let wd1 = ((2.0 * PI * f1).powi(2) - c1 * c1).sqrt();
        let lam1 = Complex::new(-c1, wd1);

        let f2 = 67.0_f64;
        let t60_2 = 0.62_f64;
        let c2 = 3.0 * LN_10 / t60_2;
        let wd2 = ((2.0 * PI * f2).powi(2) - c2 * c2).sqrt();
        let lam2 = Complex::new(-c2, wd2);

        let dt = 1.0 / sample_rate;
        let mut clean = vec![0.0_f64; n];
        let mut s1 = Complex::new(r1.0, r1.1);
        let mut s2 = Complex::new(r2.0, r2.1);
        let step1 = (lam1 * dt).exp();
        let step2 = (lam2 * dt).exp();
        for sample in &mut clean {
            *sample = 2.0 * (s1.re + s2.re);
            s1 *= step1;
            s2 *= step2;
        }

        let sig_energy: f64 = clean.iter().map(|&x| x * x).sum();
        let noise_rms = (sig_energy / n as f64).sqrt() * 10.0_f64.powf(-snr_db / 20.0);

        let mut state = seed;
        for sample in &mut clean {
            // Box-Muller-like sum of uniforms for deterministic zero-mean noise
            let mut u = 0.0_f64;
            for _ in 0..4 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                u += ((state >> 11) as f64) / ((1_u64 << 53) as f64) - 0.5;
            }
            let unit_var = u * 3.0_f64.sqrt();
            *sample += noise_rms * unit_var;
        }
        clean
    }

    #[test]
    fn mimo_lscf_recovers_6_seat_2_sub_modes_within_annex_b_tolerances() {
        let sr = 48_000.0_f64;
        let dur = 1.5_f64;
        // 6 seats x 2 subwoofers = 12 source-receiver pairs with spatially varying residues
        let mut pairs = Vec::with_capacity(12);
        for seat in 0..6 {
            for sub in 0..2 {
                let phase1 = 0.35 * (seat as f64) + 1.1 * (sub as f64);
                let phase2 = -0.45 * (seat as f64) + 0.8 * (sub as f64);
                let amp1 = 0.7 + 0.35 * (seat as f64 * 0.9 + sub as f64).cos();
                let amp2 = 0.65 + 0.30 * (seat as f64 * 0.7 - sub as f64).sin();
                let r1 = (amp1 * phase1.cos(), amp1 * phase1.sin());
                let r2 = (amp2 * phase2.cos(), amp2 * phase2.sin());
                let seed = 0x9E37_79B9_7F4A_7C15_u64 ^ ((seat as u64 * 17 + sub as u64) << 12);
                pairs.push(synth_two_mode_rir(sr, dur, r1, r2, 30.0, seed));
            }
        }
        let refs: Vec<&[f64]> = pairs.iter().map(Vec::as_slice).collect();
        let cfg = LscfConfig {
            room_volume_m3: Some(80.0),
            ..LscfConfig::default()
        };
        let basis = extract_mimo_modal_basis(&refs, sr, 150.0, &cfg).expect("LSCF succeeds");

        let p42 = basis
            .poles
            .iter()
            .min_by(|a, b| {
                (a.freq_hz - 42.0)
                    .abs()
                    .total_cmp(&(b.freq_hz - 42.0).abs())
            })
            .expect("42 Hz pole present");
        let p67 = basis
            .poles
            .iter()
            .min_by(|a, b| {
                (a.freq_hz - 67.0)
                    .abs()
                    .total_cmp(&(b.freq_hz - 67.0).abs())
            })
            .expect("67 Hz pole present");

        assert!(
            (p42.freq_hz - 42.0).abs() <= 0.25,
            "42 Hz mode recovered at {:.4} Hz",
            p42.freq_hz
        );
        assert!(
            (p67.freq_hz - 67.0).abs() <= 0.25,
            "67 Hz mode recovered at {:.4} Hz",
            p67.freq_hz
        );

        let t60_42_err = (p42.t60_s - 0.85).abs() / 0.85;
        let t60_67_err = (p67.t60_s - 0.62).abs() / 0.62;
        assert!(
            t60_42_err <= 0.05,
            "42 Hz T60={:.4}s (err={:.2}% > 5%)",
            p42.t60_s,
            t60_42_err * 100.0
        );
        assert!(
            t60_67_err <= 0.05,
            "67 Hz T60={:.4}s (err={:.2}% > 5%)",
            p67.t60_s,
            t60_67_err * 100.0
        );

        for (i, &nrmse) in basis.reconstructed_nrmse.iter().enumerate() {
            assert!(
                nrmse <= 0.05,
                "RIR {i} reconstructed nRMSE={nrmse:.4} > 0.05"
            );
        }
    }

    #[test]
    fn mimo_lscf_rejects_invalid_inputs() {
        let cfg = LscfConfig::default();
        assert!(extract_mimo_modal_basis(&[], 48000.0, 200.0, &cfg).is_err());
        let empty: &[f64] = &[];
        assert!(extract_mimo_modal_basis(&[empty], 48000.0, 200.0, &cfg).is_err());
        let bad = [1.0, f64::NAN, 0.0];
        assert!(extract_mimo_modal_basis(&[&bad], 48000.0, 200.0, &cfg).is_err());
        assert!(extract_mimo_modal_basis(&[&[1.0, 0.5]], 0.0, 200.0, &cfg).is_err());
        assert!(extract_mimo_modal_basis(&[&[1.0, 0.5]], 48000.0, 0.0, &cfg).is_err());

        let ok_rir = [1.0, 0.5, 0.25, 0.125];
        let mut c = cfg.clone();
        c.subband_width_hz = 0.0;
        assert!(extract_mimo_modal_basis(&[&ok_rir], 48000.0, 200.0, &c).is_err());

        c = cfg.clone();
        c.subband_overlap = 1.0;
        assert!(extract_mimo_modal_basis(&[&ok_rir], 48000.0, 200.0, &c).is_err());

        c = cfg.clone();
        c.residue_band_width_hz = -5.0;
        assert!(extract_mimo_modal_basis(&[&ok_rir], 48000.0, 200.0, &c).is_err());

        c = cfg.clone();
        c.vote_fraction = 1.5;
        assert!(extract_mimo_modal_basis(&[&ok_rir], 48000.0, 200.0, &c).is_err());

        c = cfg.clone();
        c.order_step = 0;
        assert!(extract_mimo_modal_basis(&[&ok_rir], 48000.0, 200.0, &c).is_err());

        c = cfg.clone();
        c.f_min_hz = 300.0;
        assert!(extract_mimo_modal_basis(&[&ok_rir], 48000.0, 100.0, &c).is_err());
    }

    #[test]
    fn mimo_lscf_workspace_zero_rir_hf_peaks_and_mad_rejection() {
        let mut ws = LscfWorkspace::default();
        assert!(format!("{ws:?}").contains("LscfWorkspace"));

        // Zero-energy RIR yields empty poles and zero nRMSE cleanly
        let zeros = vec![0.0_f64; 4096];
        let cfg = LscfConfig::default();
        let empty_basis =
            extract_mimo_modal_basis_with_workspace(&[&zeros], 48000.0, 120.0, &cfg, &mut ws)
                .expect("zero RIR handled");
        assert!(empty_basis.poles.is_empty());
        assert_eq!(empty_basis.reconstructed_nrmse, vec![0.0]);
        assert_eq!(empty_basis.synthesize_rir(0, 16), vec![0.0; 16]);
        assert_eq!(empty_basis.synthesize_rir(5, 16), vec![0.0; 16]);

        // Multi-mode signal with 4 modes inside [30, 65] Hz (triggering MAD rejection
        // in 50 Hz residue solve) plus HF peaks above f_sch_hz = 100 Hz.
        let sr = 4000.0_f64;
        let n = 4000;
        let dt = 1.0 / sr;
        let modes = [
            (32.0_f64, 6.0_f64, 0.4_f64),
            (40.0_f64, 6.0_f64, 0.45_f64),
            (50.0_f64, 6.0_f64, 0.35_f64),
            (58.0_f64, 6.0_f64, 5.0_f64), // strong contrast triggers MAD check
            (155.0_f64, 8.0_f64, 0.6_f64),
            (220.0_f64, 8.0_f64, 0.5_f64),
        ];
        let mut rir1 = vec![0.0_f64; n];
        let mut rir2 = vec![0.0_f64; n];
        for i in 0..n {
            let t = i as f64 * dt;
            let mut v1 = 0.0;
            let mut v2 = 0.0;
            for &(f, c, a) in &modes {
                let s = (-c * t).exp() * (2.0 * PI * f * t).cos();
                v1 += a * s;
                v2 += (0.85 * a) * s;
            }
            rir1[i] = v1;
            rir2[i] = v2;
        }
        let hf_cfg = LscfConfig {
            analyze_above_schroeder: true,
            f_max_hz: 300.0,
            k_mad: 1.5,
            room_volume_m3: Some(60.0),
            ..LscfConfig::default()
        };
        let basis =
            extract_mimo_modal_basis_with_workspace(&[&rir1, &rir2], sr, 100.0, &hf_cfg, &mut ws)
                .expect("HF + MAD LSCF");
        assert!(basis.poles.len() >= 4);
        let syn = basis.synthesize_rir(0, 64);
        assert_eq!(syn.len(), 64);

        // Also cover zero-residue skip inside synthesize_rir_into
        let mut basis_zero_res = basis;
        basis_zero_res.residues[0][0] = (0.0, 0.0);
        let syn2 = basis_zero_res.synthesize_rir(0, 32);
        assert_eq!(syn2.len(), 32);
    }
}
