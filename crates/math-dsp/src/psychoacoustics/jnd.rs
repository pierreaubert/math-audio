//! Psychoacoustic roughness JND and absolute threshold evaluator (FA2026 000235 Table 1).
//!
//! Encodes the empirical posterior median thresholds reported by Hochbaum & Fiebig
//! (Forum Acusticum 2026, paper 000235, Table 1) for ECMA-418-2 `R_90` roughness
//! in physical `asper`.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

/// Stimulus class governing ECMA-418-2 absolute audibility floor and JND curve
/// from Hochbaum & Fiebig (FA2026, 000235, Table 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum RoughnessStimulusClass {
    /// Amplitude-modulated pure tones or underdamped modal decay tails
    /// (`R_floor = 0.045 asper`, JND anchors at `0.000, 0.359, 0.809 asper`).
    #[default]
    TonalOrDecay,
    /// Broadband pink-noise probes (`0.1–10 kHz`, stochastic floor `0.024 asper`,
    /// modulation audibility floor `R_floor = 0.073 asper`, JND anchors at `0.024, 0.534, 0.997 asper`).
    BroadbandPink,
    /// Complex multi-component stimuli with tonal partial masking
    /// (UAV Table 1 anchors: X500 `0.002 -> 0.028`, UBADRON `0.383 -> 0.245`, DREGON `0.570 -> 0.626`).
    ComplexTonalMasking,
}

/// Five-state roughness audibility verdict comparing pre- and post-treatment `R_90`
/// against absolute floors and JND multiples (`000235` Table 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RoughnessVerdict {
    /// Both pre and post roughness remain at or below the stimulus audibility floor.
    Inaudible,
    /// At least one state is audible, but `|R_post - R_pre| < 1.0 * JND(R_pre)`.
    ImperceptibleDelta,
    /// Change magnitude lies in `[1.0, 2.0) * JND(R_pre)`.
    JustAudibleDelta,
    /// Roughness decreased by at least `2.0 * JND(R_pre)`.
    ClearlyAudibleImprovement,
    /// Roughness increased by at least `2.0 * JND(R_pre)`.
    ClearlyAudibleRegression,
}

/// Complete roughness audibility assessment for pre/post `R_90` comparisons.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RoughnessAudibilityVerdict {
    /// Pre-treatment `R_90` in asper.
    pub r_pre_asper: f64,
    /// Post-treatment `R_90` in asper.
    pub r_post_asper: f64,
    /// Absolute audibility floor `R_floor` in asper for the stimulus class.
    pub audibility_floor_asper: f64,
    /// ECMA-418-2 JND at `r_pre_asper` in asper.
    pub jnd_at_pre_asper: f64,
    /// Signed change `r_post_asper - r_pre_asper` in asper.
    pub delta_asper: f64,
    /// Signed change expressed in multiples of `jnd_at_pre_asper`.
    pub delta_jnd_multiples: f64,
    /// Categorical five-state audibility verdict.
    pub verdict: RoughnessVerdict,
}

/// Authoritative ECMA-418-2 Table 1 pairs `(R_ref, |R_thres - R_ref|)` from FA2026 `000235` p. 5.
const TONAL_JND_ANCHORS: [(f64, f64); 3] = [
    (0.000, 0.045), // 0.000 -> 0.045
    (0.359, 0.096), // 0.359 -> 0.455
    (0.809, 0.108), // 0.809 -> 0.917
];

const PINK_JND_ANCHORS: [(f64, f64); 3] = [
    (0.024, 0.049), // 0.024 -> 0.073
    (0.534, 0.107), // 0.534 -> 0.641
    (0.997, 0.211), // 0.997 -> 1.208
];

const COMPLEX_JND_ANCHORS: [(f64, f64); 3] = [
    (0.002, 0.026), // X500:    0.002 -> 0.028
    (0.383, 0.138), // UBADRON: 0.383 -> 0.245 (descending)
    (0.570, 0.056), // DREGON:  0.570 -> 0.626
];

/// Absolute audibility floor in asper (`R_floor`) for ECMA-418-2 `R_90`.
#[inline]
pub fn roughness_audibility_floor_asper(class: RoughnessStimulusClass) -> f64 {
    match class {
        RoughnessStimulusClass::TonalOrDecay | RoughnessStimulusClass::ComplexTonalMasking => 0.045,
        RoughnessStimulusClass::BroadbandPink => 0.073,
    }
}

fn interpolate_anchors(r_ref: f64, anchors: &[(f64, f64); 3], min_floor: f64) -> f64 {
    if !r_ref.is_finite() || r_ref <= anchors[0].0 {
        return anchors[0].1.max(min_floor);
    }
    let last = anchors[anchors.len() - 1];
    if r_ref >= last.0 {
        // Linear Weber extrapolation above the highest empirical anchor.
        let weber_slope = last.1 / last.0.max(1e-6);
        return (last.1 + weber_slope * (r_ref - last.0)).max(min_floor);
    }
    for win in anchors.windows(2) {
        let (x0, y0) = win[0];
        let (x1, y1) = win[1];
        if r_ref <= x1 {
            let t = (r_ref - x0) / (x1 - x0).max(1e-12);
            return (y0 + t * (y1 - y0)).max(min_floor);
        }
    }
    last.1.max(min_floor)
}

/// Piecewise-linear ECMA-418-2 roughness JND in asper at reference `r_ref` (`000235` Table 1).
///
/// Floored at `0.045 asper` for `TonalOrDecay` and `0.049 asper` for `BroadbandPink`,
/// interpolating empirical UAV anchors for `ComplexTonalMasking`, with linear Weber
/// extrapolation above the top anchor.
pub fn roughness_jnd_ecma_asper(r_ref: f64, class: RoughnessStimulusClass) -> f64 {
    let r = if r_ref.is_finite() {
        r_ref.max(0.0)
    } else {
        0.0
    };
    match class {
        RoughnessStimulusClass::TonalOrDecay => interpolate_anchors(r, &TONAL_JND_ANCHORS, 0.045),
        RoughnessStimulusClass::BroadbandPink => interpolate_anchors(r, &PINK_JND_ANCHORS, 0.049),
        RoughnessStimulusClass::ComplexTonalMasking => {
            interpolate_anchors(r, &COMPLEX_JND_ANCHORS, 0.026)
        }
    }
}

/// Evaluate audibility and JND-normalized change between `r_pre_asper` and `r_post_asper`.
pub fn evaluate_roughness_audibility(
    r_pre_asper: f64,
    r_post_asper: f64,
    class: RoughnessStimulusClass,
) -> RoughnessAudibilityVerdict {
    let pre = if r_pre_asper.is_finite() {
        r_pre_asper.max(0.0)
    } else {
        0.0
    };
    let post = if r_post_asper.is_finite() {
        r_post_asper.max(0.0)
    } else {
        0.0
    };
    let floor = roughness_audibility_floor_asper(class);
    let jnd = roughness_jnd_ecma_asper(pre, class);
    let delta_asper = post - pre;
    let delta_jnd_multiples = delta_asper / jnd.max(1e-9);

    let verdict = if pre <= floor && post <= floor {
        RoughnessVerdict::Inaudible
    } else if delta_jnd_multiples.abs() < 1.0 {
        RoughnessVerdict::ImperceptibleDelta
    } else if delta_jnd_multiples.abs() < 2.0 {
        RoughnessVerdict::JustAudibleDelta
    } else if delta_asper < 0.0 {
        RoughnessVerdict::ClearlyAudibleImprovement
    } else {
        RoughnessVerdict::ClearlyAudibleRegression
    };

    RoughnessAudibilityVerdict {
        r_pre_asper: pre,
        r_post_asper: post,
        audibility_floor_asper: floor,
        jnd_at_pre_asper: jnd,
        delta_asper,
        delta_jnd_multiples,
        verdict,
    }
}
