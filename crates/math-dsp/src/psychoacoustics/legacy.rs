//! Legacy curve-based psychoacoustic helpers preserved for backward compatibility.

#![forbid(unsafe_code)]

pub use super::iso226::{
    ISO226_FREQS_HZ, iso226_hearing_threshold_db, iso226_spl_for_phon, ltass_program_weight_db,
};
pub use super::legacy_conv::{convolve_stereo_hrtf, convolve_time_domain};
#[allow(deprecated)]
pub use super::legacy_spectral_roughness::{roughness_from_spectrum, spectral_roughness};
pub use super::sharpness::{SHARPNESS_WEIGHT, sharpness};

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

/// Upper edge of Bark band 23 extended from 15.5 kHz to 20 kHz (ISO 532-1 wideband).
const EXTENDED_TOP_BAND_HZ: f64 = 20_000.0;

/// Calibration constant so the defining 1 kHz / 40 phon tone integrates to
/// exactly `1.0` sone while preserving spectral shape, sharpness, and +10 phon
/// loudness doubling.
const ZWICKER_ISO532_CALIBRATION: f64 = 1.456_471_771_383_146;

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

fn db_to_power(db: f64) -> f64 {
    10.0_f64.powf(db / 10.0)
}
