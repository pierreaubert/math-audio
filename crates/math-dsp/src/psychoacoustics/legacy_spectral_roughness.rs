//! Legacy narrowband spectral peak interaction heuristic (deprecated).

#![forbid(unsafe_code)]

use super::legacy::hz_to_bark;

const ROUGHNESS_B1: f64 = 3.5;
const ROUGHNESS_B2: f64 = 5.75;
const ROUGHNESS_S_NUMERATOR: f64 = 0.24;
const ROUGHNESS_S_FREQUENCY_FACTOR: f64 = 0.0207;
const ROUGHNESS_S_OFFSET: f64 = 18.96;

/// Estimate pairwise psychoacoustic sensory roughness from prominent spectrum components.
///
/// Computes narrowband spectral peak interaction rather than ECMA-418-2 auditory
/// modulation roughness.
#[deprecated(
    since = "0.6.40",
    note = "Computes narrowband spectral peak interaction, not ECMA-418-2 auditory modulation roughness. Use `time_domain_roughness` / `analyze_ecma418` instead."
)]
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

/// Estimate roughness from a frequency response (legacy spectral peak interaction).
pub fn roughness_from_spectrum(freqs: &[f64], spl_db: &[f64]) -> f64 {
    #[allow(deprecated)]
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
