//! Zwicker / DIN 45692 sharpness and ECMA-418-2 tonal vs. noise-like sharpness split (FA2026 000754).

#![forbid(unsafe_code)]

use super::gammatone_bark::ECMA_BAND_COUNT;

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

/// Compute Zwicker sharpness in acum from 24-band specific loudness.
pub fn sharpness(specific_loudness: &[f64; 24]) -> f64 {
    let denominator: f64 = specific_loudness.iter().sum();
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

/// DIN 45692:2009 high-frequency sharpness weighting function `g(z)`.
///
/// `g(z) = 1.0` for `z <= 15.8`, and `0.15 * exp(0.42 * (z - 15.8)) + 0.85` for `z > 15.8`.
#[inline]
pub fn din45692_weight(bark_z: f64) -> f64 {
    if !bark_z.is_finite() || bark_z <= 15.8 {
        1.0
    } else {
        0.15 * (0.42 * (bark_z - 15.8)).exp() + 0.85
    }
}

fn half_bark_sharpness(specific_loudness: &[f64; ECMA_BAND_COUNT]) -> f64 {
    let mut denom = 0.0_f64;
    let mut numer = 0.0_f64;
    for (idx, &n_prime) in specific_loudness.iter().enumerate() {
        if !n_prime.is_finite() || n_prime <= 0.0 {
            continue;
        }
        let z = 0.5 * (idx + 1) as f64;
        denom += n_prime;
        numer += n_prime * din45692_weight(z) * z;
    }
    // Both numerator and denominator carry the 0.5 Bark integration width,
    // which cancels except for the 1e-9 sone floor check (0.5 * denom >= 1e-9).
    if !denom.is_finite() || (0.5 * denom) < 1e-9 {
        return 0.0;
    }
    0.11 * numer / denom
}

/// Compute tonal sharpness in acum from 53-band ECMA-418-2 specific tonal loudness `N'_T(z)`.
///
/// Returns `0.0` safely when total tonal loudness is below `1e-9` sone.
pub fn tonal_sharpness_acum(specific_tonal_loudness: &[f64; ECMA_BAND_COUNT]) -> f64 {
    half_bark_sharpness(specific_tonal_loudness)
}

/// Compute noise-like sharpness in acum from 53-band ECMA-418-2 specific noise loudness `N'_N(z)`.
///
/// Returns `0.0` safely when total noise loudness is below `1e-9` sone.
pub fn noise_sharpness_acum(specific_noise_loudness: &[f64; ECMA_BAND_COUNT]) -> f64 {
    half_bark_sharpness(specific_noise_loudness)
}

/// Compute total sharpness in acum from combined specific tonal and noise loudness.
pub fn total_sharpness_acum(
    specific_tonal_loudness: &[f64; ECMA_BAND_COUNT],
    specific_noise_loudness: &[f64; ECMA_BAND_COUNT],
) -> f64 {
    let mut combined = [0.0_f64; ECMA_BAND_COUNT];
    for (dst, (&nt, &nn)) in combined.iter_mut().zip(
        specific_tonal_loudness
            .iter()
            .zip(specific_noise_loudness.iter()),
    ) {
        *dst = nt.max(0.0) + nn.max(0.0);
    }
    half_bark_sharpness(&combined)
}
