//! Psychoacoustic and expensive-objective DSP helpers.
//!
//! These functions are reusable building blocks for perceptual losses. They do
//! not depend on any optimiser or AutoEQ-specific parameter layout.

use num_complex::Complex64;
use rustfft::FftPlanner;
use std::cell::RefCell;

thread_local! {
    static FFT_PLANNER: RefCell<FftPlanner<f64>> = RefCell::new(FftPlanner::new());
}

/// Standard Bark band center frequencies in Hz for 24 critical bands.
pub const BARK_CENTER_FREQUENCIES: [f64; 24] = [
    50.0, 150.0, 250.0, 350.0, 450.0, 570.0, 700.0, 840.0, 1000.0, 1170.0, 1370.0, 1600.0, 1850.0,
    2150.0, 2500.0, 2900.0, 3400.0, 4000.0, 4800.0, 5800.0, 7000.0, 8500.0, 10500.0, 13500.0,
];

/// Standard Bark band edge frequencies in Hz, 25 edges defining 24 bands.
pub const BARK_BAND_EDGES: [f64; 25] = [
    0.0, 100.0, 200.0, 300.0, 400.0, 510.0, 630.0, 770.0, 920.0, 1080.0, 1270.0, 1480.0, 1720.0,
    2000.0, 2320.0, 2700.0, 3150.0, 3700.0, 4400.0, 5300.0, 6400.0, 7700.0, 9500.0, 12000.0,
    15500.0,
];

/// Outer/middle ear transfer function in dB relative to free-field.
pub const OUTER_EAR_TF: [f64; 24] = [
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 6.0, 7.0, 9.0, 10.0, 9.0,
    7.0, 5.0, 3.0, 2.0, 0.0,
];

/// Absolute threshold of hearing in quiet $T_f$ (dB SPL, free field, ISO 226:2023)
/// sampled at [`BARK_CENTER_FREQUENCIES`], smoothly extended above 12.5 kHz.
pub const THRESHOLD_IN_QUIET: [f64; 24] = [
    44.0, 18.8, 11.4, 7.6, 5.2, 3.6, 2.6, 2.2, 2.4, 3.1, 2.9, 1.7, -0.3, -2.3, -4.2, -5.5, -5.9,
    -5.4, -2.2, 3.3, 9.6, 13.0, 13.6, 16.5,
];

/// Standard 29 third-octave frequencies (Hz) in ISO 226:2023 Table 1.
pub const ISO226_FREQS_HZ: [f64; 29] = [
    20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0,
    500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0,
    8000.0, 10000.0, 12500.0,
];

/// Exponent of loudness perception $\alpha_f$ (ISO 226:2023 Table 1).
const ISO226_ALPHA_F: [f64; 29] = [
    0.635, 0.602, 0.569, 0.537, 0.509, 0.482, 0.456, 0.433, 0.412, 0.391, 0.373, 0.357, 0.343,
    0.330, 0.320, 0.311, 0.303, 0.300, 0.295, 0.292, 0.290, 0.290, 0.289, 0.289, 0.289, 0.293,
    0.303, 0.323, 0.354,
];

/// Linear transfer function normalized at 1 kHz, $L_U$ (dB, ISO 226:2023 Table 1).
const ISO226_L_U_DB: [f64; 29] = [
    -31.5, -27.2, -23.1, -19.3, -16.1, -13.1, -10.4, -8.2, -6.3, -4.6, -3.2, -2.1, -1.2, -0.5, 0.0,
    0.4, 0.5, 0.0, -2.7, -4.2, -1.2, 1.4, 2.3, 1.0, -2.3, -7.2, -11.2, -10.9, -3.5,
];

/// Free-field threshold of hearing in quiet $T_f$ (dB SPL, ISO 226:2023 Table 1).
const ISO226_T_F_DB: [f64; 29] = [
    78.1, 68.7, 59.5, 51.1, 44.0, 37.5, 31.5, 26.5, 22.1, 17.9, 14.4, 11.4, 8.6, 6.2, 4.4, 3.0,
    2.2, 2.4, 3.5, 1.7, -1.3, -4.2, -6.0, -5.4, -1.5, 6.0, 12.6, 13.9, 12.3,
];

/// Upper edge of Bark band 23 extended from 15.5 kHz to 20 kHz (ISO 532-1 wideband).
const EXTENDED_TOP_BAND_HZ: f64 = 20_000.0;

/// Calibration constant so the defining 1 kHz / 40 phon tone integrates to
/// exactly `1.0` sone while preserving spectral shape, sharpness, and +10 phon
/// loudness doubling.
const ZWICKER_ISO532_CALIBRATION: f64 = 1.456_471_771_383_146;

fn interp_iso226(table: &[f64; 29], freq_hz: f64) -> f64 {
    if !freq_hz.is_finite() || freq_hz <= ISO226_FREQS_HZ[0] {
        return table[0];
    }
    let last = ISO226_FREQS_HZ.len() - 1;
    if freq_hz >= ISO226_FREQS_HZ[last] {
        return table[last];
    }
    let idx = ISO226_FREQS_HZ.partition_point(|&f| f < freq_hz);
    let f0 = ISO226_FREQS_HZ[idx - 1];
    let f1 = ISO226_FREQS_HZ[idx];
    let t = (freq_hz.ln() - f0.ln()) / (f1.ln() - f0.ln());
    table[idx - 1] * (1.0 - t) + table[idx] * t
}

/// Free-field hearing threshold in quiet $T_f$ (dB SPL) from ISO 226:2023,
/// smoothly extended above 12.5 kHz up to 20 kHz.
pub fn iso226_hearing_threshold_db(freq_hz: f64) -> f64 {
    if !freq_hz.is_finite() || freq_hz <= 0.0 {
        return ISO226_T_F_DB[0];
    }
    if freq_hz <= 12_500.0 {
        return interp_iso226(&ISO226_T_F_DB, freq_hz);
    }
    let f_khz = (freq_hz / 1_000.0).min(24.0);
    let base_12_5 = 1e-3 * 12.5_f64.powi(4);
    let delta = (1e-3 * f_khz.powi(4) - base_12_5).max(0.0);
    (ISO226_T_F_DB[28] + 0.34 * delta).min(95.0)
}

/// Exact ISO 226:2023 SPL (dB) required at `freq_hz` to match `phon`.
pub fn iso226_spl_for_phon(freq_hz: f64, phon: f64) -> f64 {
    let ln_clamped = phon.clamp(0.0, 110.0);
    let alpha_f = interp_iso226(&ISO226_ALPHA_F, freq_hz);
    let l_u = interp_iso226(&ISO226_L_U_DB, freq_hz);
    let t_f = iso226_hearing_threshold_db(freq_hz);
    // ISO 226:2023 Formula (1) with reference 1 kHz parameters (alpha_r = 0.300, T_r = 2.4 dB).
    let ref_factor = 4.0e-10_f64.powf(0.3 - alpha_f);
    let loudness_excess = (10.0_f64.powf(0.03 * ln_clamped) - 10.0_f64.powf(0.072)).max(0.0);
    let term_thr_f = 10.0_f64.powf(alpha_f * (t_f + l_u) / 10.0);
    let a_f = ref_factor * loudness_excess + term_thr_f;
    (10.0 / alpha_f) * a_f.max(1e-30).log10() - l_u
}

/// Approximate Long-Term Average Speech/Music Spectrum (LTASS, dB relative to 500 Hz)
/// following IEC 60268-1 / Byrne et al. program spectral tilt (~-3 dB/oct above 500 Hz).
pub fn ltass_program_weight_db(freq_hz: f64) -> f64 {
    if !freq_hz.is_finite() || freq_hz <= 0.0 {
        return -40.0;
    }
    if freq_hz < 60.0 {
        // Sub-bass program roll-off below 60 Hz (~6 dB/oct).
        -6.0 * (60.0 / freq_hz).log2()
    } else if freq_hz <= 500.0 {
        0.0
    } else {
        // Pink-like ~3 dB/oct roll-off above 500 Hz (1/f power density).
        -3.0 * (freq_hz / 500.0).log2()
    }
}

/// Sharpness weighting function per Bark band (`g(z)` in Fastl & Zwicker,
/// *Psychoacoustics: Facts and Models*, 3rd ed., Ch. 9, Eq. 9.1):
/// `1.0` for `z <= 16`, `0.066 * exp(0.171 * z)` for `z > 16`.
pub const SHARPNESS_WEIGHT: [f64; 24] = [
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.207_919_505_828_205,
    1.433_185_319_228_043,
    1.700_461_122_897_802,
    2.017_581_391_389_314,
    2.393_841_656_281_774,
    2.840_270_979_801_138,
    3.369_955_242_248_883,
    3.998_420_719_545_521,
];

const ROUGHNESS_B1: f64 = 3.5;
const ROUGHNESS_B2: f64 = 5.75;
const ROUGHNESS_S_NUMERATOR: f64 = 0.24;
const ROUGHNESS_S_FREQUENCY_FACTOR: f64 = 0.0207;
const ROUGHNESS_S_OFFSET: f64 = 18.96;

/// Cached perceptual features derived from a frequency response.
#[derive(Debug, Clone)]
pub struct PsychoacousticFeatures {
    /// Average SPL per Bark band.
    pub bark_levels: [f64; 24],
    /// Specific loudness in sone/Bark.
    pub specific_loudness: [f64; 24],
    /// Total loudness in sone.
    pub total_loudness_sone: f64,
    /// Zwicker sharpness in acum.
    pub sharpness_acum: f64,
    /// Pairwise sensory roughness estimate.
    pub roughness: f64,
}

impl PsychoacousticFeatures {
    /// Compute reusable psychoacoustic features from a frequency response.
    ///
    /// Broadband spectra are calibrated on their power-averaged `[500, 2000] Hz`
    /// level (falling back to 1 kHz for narrowband pure tones), then integrated
    /// across 24 Bark bands up to 20 kHz using frequency-width quadrature weights
    /// and the ISO 532-1 / Zwicker specific loudness formula with `(E_TQ/E_0)^0.23`.
    pub fn from_response(freqs: &[f64], spl_db: &[f64], listening_level_phon: f64) -> Self {
        let offset_db = calibration_offset_db(freqs, spl_db, listening_level_phon);
        let calibrated_spl: Vec<f64> = spl_db
            .iter()
            .map(|&level| {
                if level.is_finite() {
                    level + offset_db
                } else {
                    -120.0
                }
            })
            .collect();
        let bark_levels = bark_band_levels_quadrature(freqs, spl_db, offset_db, false);
        let specific_loudness = specific_loudness_from_band_levels(bark_levels);
        let total_loudness_sone = total_loudness(&specific_loudness);
        let sharpness_acum = sharpness(&specific_loudness);
        let roughness = roughness_from_spectrum(freqs, &calibrated_spl);
        Self {
            bark_levels,
            specific_loudness,
            total_loudness_sone,
            sharpness_acum,
            roughness,
        }
    }
}

/// Convert frequency in Hz to Bark scale using Zwicker's formula.
pub fn hz_to_bark(f: f64) -> f64 {
    13.0 * (0.00076 * f).atan() + 3.5 * ((f / 7500.0).powi(2)).atan()
}

/// Convert Bark scale value back to Hz using Newton-Raphson iteration.
pub fn bark_to_hz(z: f64) -> f64 {
    if !z.is_finite() || z <= 0.0 {
        return 0.0;
    }
    let mut f = (600.0 * (z / 6.0).sinh()).clamp(0.0, 25000.0);
    for _ in 0..16 {
        let z_est = hz_to_bark(f);
        let err = z_est - z;
        if err.abs() < 1e-12 {
            break;
        }
        let u = 0.00076 * f;
        let v = f / 7500.0;
        let dz_df = 13.0 * 0.00076 / (1.0 + u * u) + 7.0 * (v / 7500.0) / (1.0 + v.powi(4));
        if dz_df.abs() < 1e-15 {
            break;
        }
        f = (f - err / dz_df).clamp(0.0, 25000.0);
    }
    f
}

/// Critical bandwidth in Hz at a given center frequency.
pub fn critical_bandwidth(f: f64) -> f64 {
    25.0 + 75.0 * (1.0 + 1.4 * (f / 1000.0).powi(2)).powf(0.69)
}

/// Level-anchor `spl_db` to `listening_level_phon`.
///
/// Uses the power-averaged level across `[500 Hz, 2000 Hz]` when wideband
/// energy is present (eliminating single-bin 1 kHz notch sensitivity), falling
/// back to the 1 kHz bin for narrowband pure tones (e.g. 1 kHz / 40 phon).
fn calibration_offset_db(freqs: &[f64], spl_db: &[f64], listening_level_phon: f64) -> f64 {
    let n = freqs.len().min(spl_db.len());
    if n == 0 {
        return 0.0;
    }

    let mut best_idx = 0usize;
    let mut best_dist = f64::INFINITY;
    for (i, &f) in freqs.iter().take(n).enumerate() {
        let d = (f - 1_000.0).abs();
        if d < best_dist {
            best_dist = d;
            best_idx = i;
        }
    }
    let level_1k = spl_db[best_idx];

    // Shift by max finite SPL in [500, 2000] Hz before summing 10^(s/10) so
    // extreme negative inputs (e.g. -4000 dB) do not underflow to 0.0.
    let mut max_band = f64::NEG_INFINITY;
    for i in 0..n {
        let f = freqs[i];
        let s = spl_db[i];
        if (500.0..=2_000.0).contains(&f)
            && s.is_finite()
            && (!level_1k.is_finite() || (level_1k - s) <= 25.0)
        {
            max_band = max_band.max(s);
        }
    }

    let mut sum_p = 0.0_f64;
    let mut count = 0usize;
    if max_band.is_finite() {
        for i in 0..n {
            let f = freqs[i];
            let s = spl_db[i];
            if (500.0..=2_000.0).contains(&f)
                && s.is_finite()
                && (!level_1k.is_finite() || (level_1k - s) <= 25.0)
            {
                sum_p += 10.0_f64.powf((s - max_band) / 10.0);
                count += 1;
            }
        }
    }
    let reference = if count >= 3 && sum_p > 0.0 {
        max_band + 10.0 * (sum_p / count as f64).log10()
    } else if level_1k.is_finite() {
        level_1k
    } else if count > 0 && sum_p > 0.0 {
        max_band + 10.0 * (sum_p / count as f64).log10()
    } else {
        0.0
    };
    let target_phon = if listening_level_phon.is_finite() {
        listening_level_phon.clamp(-20.0, 140.0)
    } else {
        0.0
    };
    target_phon - reference
}

/// Compute quadrature-weighted average power in each of the 24 Bark bands (dB SPL),
/// extending the top band to 20 kHz and optionally applying LTASS program weighting.
fn bark_band_levels_quadrature(
    freqs: &[f64],
    spl_db: &[f64],
    offset_db: f64,
    ltass_weighted: bool,
) -> [f64; 24] {
    let n = freqs.len().min(spl_db.len());
    let mut band_power = [0.0_f64; 24];
    let mut band_weight = [0.0_f64; 24];

    for i in 0..n {
        let f = freqs[i];
        let s = spl_db[i];
        if !f.is_finite() || f <= 0.0 || !s.is_finite() {
            continue;
        }
        let df = if n == 1 {
            1.0
        } else if i == 0 {
            (freqs[1] - freqs[0]).abs().max(1e-6)
        } else if i + 1 == n {
            (freqs[n - 1] - freqs[n - 2]).abs().max(1e-6)
        } else {
            (0.5 * (freqs[i + 1] - freqs[i - 1])).abs().max(1e-6)
        };
        let idx = BARK_BAND_EDGES.partition_point(|&edge| edge <= f);
        let band = if idx == 0 {
            continue;
        } else if idx <= 24 {
            idx - 1
        } else if f <= EXTENDED_TOP_BAND_HZ {
            23
        } else {
            continue;
        };
        let program_db = if ltass_weighted {
            ltass_program_weight_db(f)
        } else {
            0.0
        };
        let p = 10.0_f64.powf((s + offset_db + program_db) / 10.0);
        band_power[band] += p * df;
        band_weight[band] += df;
    }

    let mut levels = [-120.0_f64; 24];
    for b in 0..24 {
        if band_weight[b] > 0.0 && band_power[b] > 0.0 {
            levels[b] = 10.0 * (band_power[b] / band_weight[b]).log10();
        }
    }
    levels
}

/// Decompose a frequency response into 24 Bark bands by energy-averaging SPL.
pub fn bark_spectrum(freqs: &[f64], spl_db: &[f64]) -> [f64; 24] {
    let mut energy_sum = [0.0_f64; 24];
    let mut count = [0u32; 24];
    for (&f, &level) in freqs.iter().zip(spl_db.iter()) {
        if !f.is_finite() || !level.is_finite() {
            continue;
        }
        // BARK_BAND_EDGES is ascending, so each frequency belongs to exactly
        // one band; locate it with a binary search instead of scanning all
        // 24 bands. Frequencies outside [0, 15500) fall in no band.
        let idx = BARK_BAND_EDGES.partition_point(|&edge| edge <= f);
        if idx == 0 || idx > 24 {
            continue;
        }
        energy_sum[idx - 1] += 10.0_f64.powf(level / 10.0);
        count[idx - 1] += 1;
    }
    let mut result = [-100.0_f64; 24];
    for band in 0..24 {
        if count[band] > 0 && energy_sum[band] > 0.0 {
            result[band] = 10.0 * (energy_sum[band] / count[band] as f64).log10();
        }
    }
    result
}

/// Apply a Bark-band spreading function and return excitation levels.
pub fn excitation_pattern(bark_levels: &[f64; 24]) -> [f64; 24] {
    let mut excitation = [0.0_f64; 24];
    for (target, slot) in excitation.iter_mut().enumerate() {
        let mut total_power = 0.0_f64;
        for source in 0..24 {
            let level = bark_levels[source];
            if !level.is_finite() || level <= -90.0 {
                continue;
            }
            let distance = (target as f64) - (source as f64);
            let fc = BARK_CENTER_FREQUENCIES[source];
            let attenuation = if distance < 0.0 {
                27.0 * distance.abs()
            } else if distance > 0.0 {
                (24.0 + 230.0 / fc - 0.2 * level).max(5.0) * distance
            } else {
                0.0
            };
            total_power += db_to_power(level - attenuation);
        }
        *slot = if total_power > 0.0 {
            10.0 * total_power.log10()
        } else {
            -100.0
        };
    }
    excitation
}

/// Compute ISO 532-1 / Zwicker specific loudness in sone/Bark for each Bark band.
///
/// Wideband spectra are anchored on the `[500, 2000] Hz` power average (falling
/// back to 1 kHz for narrowband pure tones), integrated over frequency width `df`
/// up to 20 kHz, and converted through ISO 226:2023 ear sensitivity, asymmetric
/// Bark spreading, and Zwicker's exact `(E_TQ / E_0)^0.23` loudness law.
pub fn specific_loudness(freqs: &[f64], spl_db: &[f64], listening_level_phon: f64) -> [f64; 24] {
    if freqs.is_empty() || spl_db.is_empty() {
        return [0.0; 24];
    }
    let offset_db = calibration_offset_db(freqs, spl_db, listening_level_phon);
    let band_levels = bark_band_levels_quadrature(freqs, spl_db, offset_db, false);
    specific_loudness_from_band_levels(band_levels)
}

/// Compute LTASS program-weighted ISO 532-1 / Zwicker specific loudness (sone/Bark).
pub fn specific_loudness_ltass(
    freqs: &[f64],
    spl_db: &[f64],
    listening_level_phon: f64,
) -> [f64; 24] {
    if freqs.is_empty() || spl_db.is_empty() {
        return [0.0; 24];
    }
    let offset_db = calibration_offset_db(freqs, spl_db, listening_level_phon);
    let band_levels = bark_band_levels_quadrature(freqs, spl_db, offset_db, true);
    specific_loudness_from_band_levels(band_levels)
}

/// Specific loudness from already-calibrated Bark band levels.
///
/// Uses ISO 226:2023 outer/middle-ear sensitivity $a_0(f)$, level-dependent
/// asymmetric Bark spreading, and Zwicker's exact $(E_{\text{TQ}}/E_0)^{0.23}$
/// prefactor.
fn specific_loudness_from_band_levels(band_levels: [f64; 24]) -> [f64; 24] {
    const T_1KHZ_DB: f64 = 2.4;
    let mut ear_levels = [-120.0_f64; 24];
    for b in 0..24 {
        let fc = BARK_CENTER_FREQUENCIES[b];
        let a0_db = if fc < 1_000.0 {
            0.0
        } else {
            T_1KHZ_DB - iso226_hearing_threshold_db(fc)
        };
        ear_levels[b] = band_levels[b] + a0_db;
    }

    let mut excitation_lin = [0.0_f64; 24];
    for src in 0..24 {
        let l_src = ear_levels[src];
        if l_src <= -100.0 {
            continue;
        }
        let fc = BARK_CENTER_FREQUENCIES[src];
        let s_down = 27.0_f64;
        let s_up = (24.0 + 230.0 / fc - 0.2 * l_src).clamp(5.0, 30.0);
        for (dst, slot) in excitation_lin.iter_mut().enumerate() {
            let dz = dst as f64 - src as f64;
            let atten = if dz < 0.0 { -dz * s_down } else { dz * s_up };
            let contrib_db = l_src - atten;
            if contrib_db > -100.0 {
                *slot += 10.0_f64.powf(contrib_db / 10.0);
            }
        }
    }

    let mut specific = [0.0_f64; 24];
    for b in 0..24 {
        let e = excitation_lin[b];
        if e <= 0.0 {
            continue;
        }
        let fc = BARK_CENTER_FREQUENCIES[b];
        let tq_db = if fc < 1_000.0 {
            iso226_hearing_threshold_db(fc)
        } else {
            T_1KHZ_DB
        };
        let e_tq = db_to_power(tq_db);
        if e <= e_tq {
            continue;
        }
        let prefactor = 0.08 * e_tq.powf(0.23);
        let growth = (0.5 + 0.5 * (e / e_tq)).powf(0.23) - 1.0;
        if growth > 0.0 {
            specific[b] = ZWICKER_ISO532_CALIBRATION * prefactor * growth;
        }
    }
    specific
}

/// Total loudness in sone, integrated across Bark bands.
pub fn total_loudness(specific: &[f64; 24]) -> f64 {
    specific.iter().sum()
}

/// Compute Zwicker sharpness in acum from specific loudness.
pub fn sharpness(specific_loudness: &[f64; 24]) -> f64 {
    let denominator = total_loudness(specific_loudness);
    if !denominator.is_finite() || denominator <= 0.0 {
        return 0.0;
    }
    let numerator = specific_loudness
        .iter()
        .enumerate()
        .map(|(z, n)| n * SHARPNESS_WEIGHT[z] * (z + 1) as f64)
        .sum::<f64>();
    0.11 * numerator / denominator
}

/// Estimate pairwise psychoacoustic sensory roughness from prominent spectrum components.
///
/// The model extracts local spectral maxima and applies the standard
/// Plomp-Levelt/Sethares pair interaction curve with Vassilakis-style amplitude
/// weighting. A single isolated component is not rough; roughness is produced
/// by pairs close enough to interact within an auditory critical band.
pub fn spectral_roughness(freqs: &[f64], spl_db: &[f64]) -> f64 {
    let partials = prominent_partials(freqs, spl_db);
    if partials.len() < 2 {
        return 0.0;
    }

    let mut total = 0.0;
    for i in 0..partials.len() {
        for j in (i + 1)..partials.len() {
            total += roughness_pair(partials[i], partials[j]);
        }
    }

    (4.0 * total / partials.len() as f64).min(2.0)
}

/// Estimate roughness from a frequency response.
pub fn roughness_from_spectrum(freqs: &[f64], spl_db: &[f64]) -> f64 {
    spectral_roughness(freqs, spl_db)
}

#[derive(Clone, Copy)]
struct RoughnessPartial {
    frequency_hz: f64,
    amplitude: f64,
}

fn prominent_partials(freqs: &[f64], spl_db: &[f64]) -> Vec<RoughnessPartial> {
    let mut points = freqs
        .iter()
        .zip(spl_db.iter())
        .filter_map(|(&f, &level)| {
            (f.is_finite() && level.is_finite() && (20.0..=15_500.0).contains(&f))
                .then_some((f, level))
        })
        .collect::<Vec<_>>();
    if points.len() < 3 {
        return Vec::new();
    }
    points.sort_by(|a, b| a.0.total_cmp(&b.0));
    let max_level = points
        .iter()
        .map(|(_, level)| *level)
        .fold(f64::NEG_INFINITY, f64::max);

    let mut partials = Vec::new();
    for i in 1..(points.len() - 1) {
        let (frequency_hz, level) = points[i];
        let left = points[i - 1].1;
        let right = points[i + 1].1;
        let local_max = (level >= left && level > right) || (level > left && level >= right);
        if !local_max {
            continue;
        }
        let window = 24usize;
        let lo = i.saturating_sub(window);
        let hi = (i + window + 1).min(points.len());
        let left_floor = points[lo..i]
            .iter()
            .map(|(_, level)| *level)
            .fold(level, f64::min);
        let right_floor = points[(i + 1)..hi]
            .iter()
            .map(|(_, level)| *level)
            .fold(level, f64::min);
        let prominence = level - left_floor.max(right_floor);
        if prominence < 1.0 {
            continue;
        }
        let amplitude = 10.0_f64
            .powf(((level - max_level) / 20.0).clamp(-6.0, 0.0))
            .max(1e-6);
        partials.push(RoughnessPartial {
            frequency_hz,
            amplitude,
        });
    }

    merge_close_partials(partials)
}

fn merge_close_partials(mut partials: Vec<RoughnessPartial>) -> Vec<RoughnessPartial> {
    partials.sort_by(|a, b| a.frequency_hz.total_cmp(&b.frequency_hz));
    let mut merged: Vec<RoughnessPartial> = Vec::new();
    for partial in partials {
        if let Some(last) = merged.last_mut() {
            let bark_distance =
                (hz_to_bark(partial.frequency_hz) - hz_to_bark(last.frequency_hz)).abs();
            if bark_distance < 0.1 {
                if partial.amplitude > last.amplitude {
                    *last = partial;
                }
                continue;
            }
        }
        merged.push(partial);
    }
    merged
}

fn roughness_pair(a: RoughnessPartial, b: RoughnessPartial) -> f64 {
    let f_min = a.frequency_hz.min(b.frequency_hz);
    let delta_f = (a.frequency_hz - b.frequency_hz).abs();
    if delta_f <= 0.0 {
        return 0.0;
    }
    let s = ROUGHNESS_S_NUMERATOR / (ROUGHNESS_S_FREQUENCY_FACTOR * f_min + ROUGHNESS_S_OFFSET);
    let x = s * delta_f;
    let interaction = ((-ROUGHNESS_B1 * x).exp() - (-ROUGHNESS_B2 * x).exp()).max(0.0);
    let a_min = a.amplitude.min(b.amplitude);
    let a_max = a.amplitude.max(b.amplitude);
    let level_balance = if a_min + a_max > 0.0 {
        (2.0 * a_min / (a_min + a_max)).powf(3.11)
    } else {
        0.0
    };
    (a_min * a_max).powf(0.1) * level_balance * interaction
}

/// Time-domain linear convolution via a single padded FFT.
///
/// Output length is `signal.len() + impulse.len() - 1`, matching the naive
/// direct-sum definition to within floating-point tolerance.
pub fn convolve_time_domain(signal: &[f64], impulse: &[f64]) -> Vec<f64> {
    if signal.is_empty() || impulse.is_empty() {
        return Vec::new();
    }
    let out_len = signal.len() + impulse.len() - 1;
    let fft_size = out_len.next_power_of_two();
    let (forward, inverse) = FFT_PLANNER.with(|planner| {
        let mut planner = planner.borrow_mut();
        (
            planner.plan_fft_forward(fft_size),
            planner.plan_fft_inverse(fft_size),
        )
    });
    let mut spectrum_signal = vec![Complex64::new(0.0, 0.0); fft_size];
    let mut spectrum_impulse = vec![Complex64::new(0.0, 0.0); fft_size];
    for (slot, &x) in spectrum_signal.iter_mut().zip(signal.iter()) {
        *slot = Complex64::new(x, 0.0);
    }
    for (slot, &h) in spectrum_impulse.iter_mut().zip(impulse.iter()) {
        *slot = Complex64::new(h, 0.0);
    }
    forward.process(&mut spectrum_signal);
    forward.process(&mut spectrum_impulse);
    for (x, &h) in spectrum_signal.iter_mut().zip(spectrum_impulse.iter()) {
        *x *= h;
    }
    inverse.process(&mut spectrum_signal);
    spectrum_signal.truncate(out_len);
    spectrum_signal
        .into_iter()
        .map(|value| value.re / fft_size as f64)
        .collect()
}

/// Convolve stereo input through a 2x2 HRTF/CTC matrix.
///
/// Returns `(left_ear, right_ear)` where:
/// `left_ear = left * h_ll + right * h_rl` and
/// `right_ear = left * h_lr + right * h_rr`.
pub fn convolve_stereo_hrtf(
    left: &[f64],
    right: &[f64],
    h_ll: &[f64],
    h_lr: &[f64],
    h_rl: &[f64],
    h_rr: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let ll = convolve_time_domain(left, h_ll);
    let rl = convolve_time_domain(right, h_rl);
    let lr = convolve_time_domain(left, h_lr);
    let rr = convolve_time_domain(right, h_rr);
    (sum_aligned(&ll, &rl), sum_aligned(&lr, &rr))
}

fn db_to_power(db: f64) -> f64 {
    10.0_f64.powf(db / 10.0)
}

fn sum_aligned(a: &[f64], b: &[f64]) -> Vec<f64> {
    let n = a.len().max(b.len());
    let mut out = vec![0.0; n];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = a.get(i).copied().unwrap_or(0.0) + b.get(i).copied().unwrap_or(0.0);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bark_roundtrip_is_close() {
        for &f in &[100.0, 1000.0, 4000.0, 10000.0] {
            let back = bark_to_hz(hz_to_bark(f));
            assert!((back - f).abs() / f < 0.02);
        }
    }

    #[test]
    fn flat_response_has_low_roughness() {
        let freqs = (0..1000)
            .map(|i| 20.0 + (16000.0 - 20.0) * i as f64 / 999.0)
            .collect::<Vec<_>>();
        let spl = vec![70.0; freqs.len()];
        assert!(roughness_from_spectrum(&freqs, &spl) < 1e-10);
    }

    #[test]
    fn listening_level_calibrates_loudness() {
        let freqs = (0..1000)
            .map(|i| 20.0 + (16000.0 - 20.0) * i as f64 / 999.0)
            .collect::<Vec<_>>();
        let relative = vec![0.0; freqs.len()];
        let quiet = total_loudness(&specific_loudness(&freqs, &relative, 50.0));
        let loud = total_loudness(&specific_loudness(&freqs, &relative, 80.0));
        assert!(loud > quiet * 2.0, "loud={loud}, quiet={quiet}");
    }

    #[test]
    fn b12_iso532_one_khz_40_phon_equals_one_sone_and_doubles_per_10_phon() {
        let freqs = BARK_CENTER_FREQUENCIES.to_vec();
        let mut spl = vec![-100.0; freqs.len()];
        let idx_1k = freqs
            .iter()
            .position(|&f| (f - 1_000.0).abs() < 1e-9)
            .expect("1 kHz band");
        spl[idx_1k] = 40.0;
        let l40 = total_loudness(&specific_loudness(&freqs, &spl, 40.0));
        assert!(
            (l40 - 1.0).abs() < 0.05,
            "1 kHz / 40 phon tone should equal ~1.0 sone, got {l40:.4}"
        );
        spl[idx_1k] = 50.0;
        let l50 = total_loudness(&specific_loudness(&freqs, &spl, 50.0));
        let ratio = l50 / l40;
        assert!(
            (1.6..=2.4).contains(&ratio),
            "+10 phon should ~double loudness, got ratio={ratio:.3} ({l40:.3} -> {l50:.3})"
        );
    }

    #[test]
    fn b12_threshold_13_5khz_and_broadband_anchor_are_fixed() {
        const {
            assert!(
                THRESHOLD_IN_QUIET[23] < 25.0,
                "13.5 kHz hearing threshold must follow ISO 226 (~16.5 dB)",
            );
        }
        // Single-bin 1 kHz notch must not shift broadband loudness by several phons.
        let freqs: Vec<f64> = (0..256)
            .map(|i| 20.0 * (20_000.0_f64 / 20.0).powf(i as f64 / 255.0))
            .collect();
        let flat = vec![70.0; freqs.len()];
        let mut notched = flat.clone();
        let idx_1k = freqs
            .iter()
            .enumerate()
            .min_by(|a, b| (a.1 - 1_000.0).abs().total_cmp(&(b.1 - 1_000.0).abs()))
            .unwrap()
            .0;
        notched[idx_1k] = 50.0;
        let l_flat = total_loudness(&specific_loudness(&freqs, &flat, 70.0));
        let l_notched = total_loudness(&specific_loudness(&freqs, &notched, 70.0));
        assert!(
            ((l_notched - l_flat) / l_flat).abs() < 0.05,
            "single-bin 1 kHz notch shifted total loudness excessively: {l_flat:.3} vs {l_notched:.3}"
        );
        let l_ltass = total_loudness(&specific_loudness_ltass(&freqs, &flat, 70.0));
        assert!(l_ltass.is_finite() && l_ltass > 0.0 && l_ltass < l_flat);
    }

    #[test]
    fn close_prominent_components_are_rougher_than_wide_components() {
        let freqs = (0..4000)
            .map(|i| 20.0 + (3000.0 - 20.0) * i as f64 / 3999.0)
            .collect::<Vec<_>>();
        let close = peaked_response(&freqs, &[1000.0, 1070.0]);
        let wide = peaked_response(&freqs, &[1000.0, 1800.0]);
        let close_r = roughness_from_spectrum(&freqs, &close);
        let wide_r = roughness_from_spectrum(&freqs, &wide);
        assert!(
            close_r > wide_r,
            "close partials should be rougher: close={close_r}, wide={wide_r}"
        );
    }

    #[test]
    fn convolution_matches_manual_result() {
        let y = convolve_time_domain(&[1.0, 2.0, 3.0], &[0.5, 1.0]);
        assert_eq!(y, vec![0.5, 2.0, 3.5, 3.0]);
    }

    /// Characterization test: `convolve_time_domain` now uses a padded FFT
    /// instead of the naive O(n*m) sum. Pin agreement with the naive
    /// definition (reimplemented inline) to a tight relative tolerance.
    #[test]
    fn fft_convolution_matches_naive_reference() {
        fn naive(signal: &[f64], impulse: &[f64]) -> Vec<f64> {
            let mut out = vec![0.0; signal.len() + impulse.len() - 1];
            for (i, &x) in signal.iter().enumerate() {
                for (j, &h) in impulse.iter().enumerate() {
                    out[i + j] += x * h;
                }
            }
            out
        }

        // Deterministic pseudo-random signal/kernel (LCG) over a few shapes.
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f64 / u32::MAX as f64) * 2.0 - 1.0
        };
        for &(n, m) in &[(1usize, 1usize), (7, 3), (100, 1), (1, 64), (300, 129)] {
            let signal: Vec<f64> = (0..n).map(|_| next()).collect();
            let impulse: Vec<f64> = (0..m).map(|_| next()).collect();
            let got = convolve_time_domain(&signal, &impulse);
            let expected = naive(&signal, &impulse);
            assert_eq!(got.len(), expected.len());
            let peak = expected.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
            for (idx, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-5 * peak.max(1e-12),
                    "n={n} m={m} idx={idx}: got {g}, expected {e}"
                );
            }
        }
    }

    /// Characterization test: `bark_spectrum` now finds each frequency's band
    /// with a single binary search over `BARK_BAND_EDGES` instead of 24 full
    /// passes. Pin agreement with the old per-band scan (reimplemented
    /// inline), including on unsorted frequency grids.
    #[test]
    fn bark_spectrum_matches_per_band_scan_reference() {
        fn reference(freqs: &[f64], spl_db: &[f64]) -> [f64; 24] {
            let mut result = [-100.0_f64; 24];
            for band in 0..24 {
                let lo = BARK_BAND_EDGES[band];
                let hi = BARK_BAND_EDGES[band + 1];
                let mut energy_sum = 0.0_f64;
                let mut count = 0u32;
                for (&f, &level) in freqs.iter().zip(spl_db.iter()) {
                    if f >= lo && f < hi {
                        energy_sum += 10.0_f64.powf(level / 10.0);
                        count += 1;
                    }
                }
                if count > 0 {
                    result[band] = 10.0 * (energy_sum / count as f64).log10();
                }
            }
            result
        }

        let sorted: Vec<f64> = (0..1000)
            .map(|i| 20.0 + (16000.0 - 20.0) * i as f64 / 999.0)
            .collect();
        // Unsorted grid (bit-reversed-ish shuffle of the sorted one), plus
        // out-of-range and exact-edge frequencies.
        let mut unsorted: Vec<f64> = sorted.iter().step_by(7).copied().collect();
        unsorted.extend(sorted.iter().skip(3).step_by(11));
        unsorted.extend([0.0, 100.0, 15500.0, -5.0, 20000.0]);
        for freqs in [&sorted, &unsorted] {
            let spl: Vec<f64> = freqs
                .iter()
                .map(|&f| 60.0 + 15.0 * (f * 0.01).sin())
                .collect();
            let got = bark_spectrum(freqs, &spl);
            let expected = reference(freqs, &spl);
            for band in 0..24 {
                assert!(
                    (got[band] - expected[band]).abs() < 1e-12,
                    "band {band}: got {}, expected {}",
                    got[band],
                    expected[band]
                );
            }
        }
    }

    /// `from_response` must agree with the standalone `specific_loudness`
    /// entry point now that it reuses its own calibrated band levels.
    #[test]
    fn from_response_specific_loudness_matches_standalone() {
        let freqs: Vec<f64> = (0..1000)
            .map(|i| 20.0 + (16000.0 - 20.0) * i as f64 / 999.0)
            .collect();
        let spl: Vec<f64> = freqs
            .iter()
            .map(|&f| 60.0 + 15.0 * (f * 0.01).sin())
            .collect();
        let features = PsychoacousticFeatures::from_response(&freqs, &spl, 75.0);
        let standalone = specific_loudness(&freqs, &spl, 75.0);
        for (band, (&from_features, &standalone_value)) in features
            .specific_loudness
            .iter()
            .zip(standalone.iter())
            .enumerate()
        {
            assert_eq!(
                from_features.to_bits(),
                standalone_value.to_bits(),
                "band {band} should be bit-identical"
            );
        }
    }

    fn peaked_response(freqs: &[f64], peaks: &[f64]) -> Vec<f64> {
        freqs
            .iter()
            .map(|&f| {
                let peak = peaks
                    .iter()
                    .map(|&center| {
                        let distance = (f - center) / 8.0;
                        24.0 * (-0.5 * distance * distance).exp()
                    })
                    .fold(0.0, f64::max);
                60.0 + peak
            })
            .collect()
    }
}
