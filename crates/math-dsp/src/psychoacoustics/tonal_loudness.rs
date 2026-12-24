//! ECMA-418-2 specific loudness, autocorrelation-based tonal/noise separation,
//! and `tu_HMS` tonality (FA2026 000797, 000242).

#![forbid(unsafe_code)]

use super::gammatone_bark::ECMA_BAND_COUNT;
use super::iso226::iso226_hearing_threshold_db;
use super::outer_middle_ear::{ECMA_SAMPLE_RATE_HZ, OuterMiddleEarFilter, P0_PA};
use num_complex::Complex64;
use rustfft::{Fft, FftPlanner};
use std::f64::consts::PI;
use std::sync::Arc;

/// Loudness calibration constant so a `1 kHz` `40 dB SPL` tone integrates to `~1.0 sone_HMS`.
const ECMA_LOUDNESS_CAL: f64 = 0.042_8;

/// Tonality calibration constant so a `1 kHz` `40 dB SPL` tone yields `tu_HMS ~ 1.0`.
const ECMA_TONALITY_CAL: f64 = 1.233;

/// Output of ECMA-418-2 loudness and tonality stage across 53 half-Bark bands.
#[derive(Debug, Clone)]
pub struct TonalLoudnessOutput {
    /// Total loudness in sone.
    pub total_loudness_sone: f64,
    /// Total tonal loudness in sone.
    pub tonal_loudness_sone: f64,
    /// Total noise loudness in sone.
    pub noise_loudness_sone: f64,
    /// Time-averaged ECMA-418-2 tonality in `tu_HMS`.
    pub tonality_tuhms: f64,
    /// Specific tonal loudness `N'_T(z_k)` across 53 half-Bark bands (sone/Bark).
    pub specific_tonal_53: [f64; ECMA_BAND_COUNT],
    /// Specific noise loudness `N'_N(z_k)` across 53 half-Bark bands (sone/Bark).
    pub specific_noise_53: [f64; ECMA_BAND_COUNT],
    /// Inner-ear hearing threshold pressures `p_th(z_k)` in Pascals.
    pub threshold_pa_53: [f64; ECMA_BAND_COUNT],
}

/// Pre-allocated scratch workspace for autocorrelation-based tonal/noise separation.
#[derive(Clone)]
pub struct TonalLoudnessWorkspace {
    threshold_pa: [f64; ECMA_BAND_COUNT],
    fft_1024_fwd: Arc<dyn Fft<f64>>,
    fft_1024_inv: Arc<dyn Fft<f64>>,
    fft_2048_fwd: Arc<dyn Fft<f64>>,
    fft_2048_inv: Arc<dyn Fft<f64>>,
    fft_4096_fwd: Arc<dyn Fft<f64>>,
    fft_4096_inv: Arc<dyn Fft<f64>>,
    acf_buf: Vec<Complex64>,
    fft_scratch: Vec<Complex64>,
}

impl std::fmt::Debug for TonalLoudnessWorkspace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TonalLoudnessWorkspace")
            .field("acf_buf_len", &self.acf_buf.len())
            .finish()
    }
}

impl Default for TonalLoudnessWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl TonalLoudnessWorkspace {
    /// Create a pre-allocated workspace for 53-band ECMA-418-2 loudness and tonality.
    pub fn new() -> Self {
        let mut planner = FftPlanner::<f64>::new();
        let fft_1024_fwd = planner.plan_fft_forward(1024);
        let fft_1024_inv = planner.plan_fft_inverse(1024);
        let fft_2048_fwd = planner.plan_fft_forward(2048);
        let fft_2048_inv = planner.plan_fft_inverse(2048);
        let fft_4096_fwd = planner.plan_fft_forward(4096);
        let fft_4096_inv = planner.plan_fft_inverse(4096);
        let acf_buf = vec![Complex64::new(0.0, 0.0); 4096];
        let scratch_len = [
            fft_1024_fwd.get_inplace_scratch_len(),
            fft_1024_inv.get_inplace_scratch_len(),
            fft_2048_fwd.get_inplace_scratch_len(),
            fft_2048_inv.get_inplace_scratch_len(),
            fft_4096_fwd.get_inplace_scratch_len(),
            fft_4096_inv.get_inplace_scratch_len(),
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        let fft_scratch = vec![Complex64::new(0.0, 0.0); scratch_len];

        let om_gains = measure_outer_middle_ear_gains();
        let threshold_pa = std::array::from_fn(|k| {
            let z = 0.5 * (k + 1) as f64;
            let fc = super::gammatone_bark::ecma_bark_to_hz(z);
            let tf_db = iso226_hearing_threshold_db(fc);
            let ear_db = 20.0 * om_gains[k].max(1e-6).log10();
            let inner_db = (tf_db + ear_db).max(0.0);
            P0_PA * 10.0_f64.powf(inner_db / 20.0)
        });

        Self {
            threshold_pa,
            fft_1024_fwd,
            fft_1024_inv,
            fft_2048_fwd,
            fft_2048_inv,
            fft_4096_fwd,
            fft_4096_inv,
            acf_buf,
            fft_scratch,
        }
    }

    /// Inner-ear hearing threshold in Pascals for all 53 bands.
    pub fn threshold_pa(&self) -> &[f64; ECMA_BAND_COUNT] {
        &self.threshold_pa
    }

    /// Estimate band RMS pressure and tonal energy fraction `eta_T in [0, 1]`
    /// from the real bandpass waveform `band_re[0..n]` without heap allocation.
    pub(crate) fn analyze_band(
        &mut self,
        band_idx: usize,
        band_re: &[f64],
        bw_hz: f64,
    ) -> (f64, f64) {
        let n = band_re.len();
        if n == 0 {
            return (0.0, 0.0);
        }
        let overall_rms = rms_slice(band_re);
        if overall_rms <= self.threshold_pa[band_idx] * 0.5 {
            return (overall_rms, 0.0);
        }

        let z = 0.5 * (band_idx + 1) as f64;
        let target_win = if z <= 6.0 {
            2048usize
        } else if z <= 13.5 {
            1024usize
        } else {
            512usize
        };

        // Skip initial 10 ms filter startup when signal is long enough.
        let start_offset = if n > 1024 { 480.min(n / 4) } else { 0 };
        let usable = &band_re[start_offset..];
        let u_len = usable.len();
        if u_len < 64 {
            return (overall_rms, 0.0);
        }

        let block_len = target_win.min(u_len);
        let hop = block_len;
        let mut total_energy = 0.0_f64;
        let mut total_tonal_energy = 0.0_f64;
        let mut block_count = 0usize;
        let mut pos = 0usize;

        while pos + block_len <= u_len || pos == 0 {
            let end = (pos + block_len).min(u_len);
            let seg = &usable[pos..end];
            let (rms, eta_t) = self.block_rms_and_tonal_fraction(seg, bw_hz);
            let e = rms * rms;
            total_energy += e;
            total_tonal_energy += e * eta_t;
            block_count += 1;
            if end == u_len {
                break;
            }
            pos += hop;
            if pos + block_len > u_len {
                break;
            }
        }

        let mean_energy = total_energy / block_count.max(1) as f64;
        let rms = mean_energy.sqrt();
        let eta_t = if total_energy > 1e-30 {
            (total_tonal_energy / total_energy).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (rms, eta_t)
    }

    fn block_rms_and_tonal_fraction(&mut self, seg: &[f64], bw_hz: f64) -> (f64, f64) {
        let m = seg.len();
        let sum_sq: f64 = seg.iter().map(|&x| x * x).sum();
        let rms = (sum_sq / m as f64).sqrt();
        if rms <= 1e-15 || m < 64 {
            return (rms, 0.0);
        }

        let (n_fft, fwd, inv) = if m <= 512 {
            (1024usize, &self.fft_1024_fwd, &self.fft_1024_inv)
        } else if m <= 1024 {
            (2048usize, &self.fft_2048_fwd, &self.fft_2048_inv)
        } else {
            (4096usize, &self.fft_4096_fwd, &self.fft_4096_inv)
        };

        let buf = &mut self.acf_buf[..n_fft];
        for (slot, &x) in buf[..m].iter_mut().zip(seg.iter()) {
            *slot = Complex64::new(x, 0.0);
        }
        for slot in &mut buf[m..] {
            *slot = Complex64::new(0.0, 0.0);
        }

        let fwd_scratch = fwd.get_inplace_scratch_len();
        fwd.process_with_scratch(buf, &mut self.fft_scratch[..fwd_scratch]);
        for bin in buf.iter_mut() {
            let p = bin.re * bin.re + bin.im * bin.im;
            *bin = Complex64::new(p, 0.0);
        }
        let inv_scratch = inv.get_inplace_scratch_len();
        inv.process_with_scratch(buf, &mut self.fft_scratch[..inv_scratch]);

        let inv_n = 1.0 / n_fft as f64;
        let r0 = buf[0].re * inv_n;
        if r0 <= 1e-30 {
            return (rms, 0.0);
        }
        let r0_mean = r0 / m as f64;

        let tau_min = ((1.4 * ECMA_SAMPLE_RATE_HZ / bw_hz.max(40.0)).round() as usize)
            .clamp(16, (m / 3).max(16));
        let tau_max = (m / 2).max(tau_min + 8).min(m - 1);
        if tau_max <= tau_min {
            return (rms, 0.0);
        }

        let mut sum_rho2 = 0.0_f64;
        let mut count = 0usize;
        for (offset, c) in buf[tau_min..tau_max].iter().enumerate() {
            let tau = tau_min + offset;
            let r_tau = c.re * inv_n;
            let unbiased_norm = r_tau / ((m - tau) as f64 * r0_mean);
            sum_rho2 += unbiased_norm * unbiased_norm;
            count += 1;
        }
        if count == 0 {
            return (rms, 0.0);
        }
        let mean_2rho2 = 2.0 * (sum_rho2 / count as f64);
        let noise_floor =
            (2.25 * ECMA_SAMPLE_RATE_HZ / (bw_hz.max(40.0) * m as f64)).clamp(0.03, 0.65);
        let p_t2 = ((mean_2rho2 - noise_floor) / (1.0 - noise_floor).max(0.1)).clamp(0.0, 1.0);
        (rms, p_t2.sqrt())
    }

    /// Convert per-band RMS pressure and tonal fraction across all 53 bands into
    /// specific tonal/noise loudness and `tu_HMS` tonality.
    pub fn finalize(
        &self,
        band_rms_53: &[f64; ECMA_BAND_COUNT],
        band_eta_t_53: &[f64; ECMA_BAND_COUNT],
    ) -> TonalLoudnessOutput {
        let mut specific_tonal_53 = [0.0_f64; ECMA_BAND_COUNT];
        let mut specific_noise_53 = [0.0_f64; ECMA_BAND_COUNT];
        let mut total_sone_half_sum = 0.0_f64;
        let mut tonal_sone_half_sum = 0.0_f64;
        let mut noise_sone_half_sum = 0.0_f64;

        const EXP_POWER: f64 = std::f64::consts::LOG10_2;
        let threshold_offset = 2.0_f64.powf(EXP_POWER);

        for k in 0..ECMA_BAND_COUNT {
            let p = band_rms_53[k];
            let p_th = self.threshold_pa[k];
            if !p.is_finite() || p <= p_th {
                continue;
            }
            let ratio_sq = (p / p_th).powi(2);
            let n_prime =
                ECMA_LOUDNESS_CAL * ((1.0 + ratio_sq).powf(EXP_POWER) - threshold_offset).max(0.0);
            let eta_t = band_eta_t_53[k].clamp(0.0, 1.0);
            let n_t = n_prime * eta_t;
            let n_n = n_prime * (1.0 - eta_t);
            specific_tonal_53[k] = n_t;
            specific_noise_53[k] = n_n;
            total_sone_half_sum += n_prime;
            tonal_sone_half_sum += n_t;
            noise_sone_half_sum += n_n;
        }

        let total_loudness_sone = 0.5 * total_sone_half_sum;
        let tonal_loudness_sone = 0.5 * tonal_sone_half_sum;
        let noise_loudness_sone = 0.5 * noise_sone_half_sum;

        let mut weighted_tonality = 0.0_f64;
        let mut peak_tonal_band = 0.0_f64;
        for (k, &n_t) in specific_tonal_53.iter().enumerate() {
            if n_t <= 0.0 {
                continue;
            }
            let lo = k.saturating_sub(2);
            let hi = (k + 3).min(ECMA_BAND_COUNT);
            let local_noise: f64 = specific_noise_53[lo..hi].iter().sum::<f64>() * 0.5;
            let snr_gate = n_t / (n_t + 0.35 * local_noise + 0.01);
            let contrib = n_t * snr_gate;
            weighted_tonality += 0.5 * contrib;
            peak_tonal_band = peak_tonal_band.max(contrib);
        }
        let tonality_tuhms =
            ECMA_TONALITY_CAL * (0.70 * weighted_tonality + 0.30 * peak_tonal_band);

        TonalLoudnessOutput {
            total_loudness_sone,
            tonal_loudness_sone,
            noise_loudness_sone,
            tonality_tuhms,
            specific_tonal_53,
            specific_noise_53,
            threshold_pa_53: self.threshold_pa,
        }
    }
}

fn rms_slice(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    let s: f64 = x.iter().map(|&v| v * v).sum();
    (s / x.len() as f64).sqrt()
}

fn measure_outer_middle_ear_gains() -> [f64; ECMA_BAND_COUNT] {
    let mut filter = OuterMiddleEarFilter::new(super::outer_middle_ear::EarFieldMode::FreeField);
    let len = 4096usize;
    let mut ir = vec![0.0_f64; len];
    ir[0] = 1.0;
    for sample in &mut ir {
        *sample = filter.process_sample(*sample);
    }
    std::array::from_fn(|k| {
        let z = 0.5 * (k + 1) as f64;
        let fc = super::gammatone_bark::ecma_bark_to_hz(z);
        let w = 2.0 * PI * fc / ECMA_SAMPLE_RATE_HZ;
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for (n, &h) in ir.iter().enumerate() {
            let ang = w * n as f64;
            re += h * ang.cos();
            im -= h * ang.sin();
        }
        (re * re + im * im).sqrt()
    })
}
