//! ISO 226:2023 equal-loudness contours and LTASS program spectral weights.

#![forbid(unsafe_code)]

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
    if !freq_hz.is_finite() || !phon.is_finite() {
        return f64::NAN;
    }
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
