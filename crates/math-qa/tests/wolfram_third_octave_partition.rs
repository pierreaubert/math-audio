//! Wolfram cross-check: third-octave bands partition the spectrum.
//!
//! Oracle: `wolfram/third_octave_partition.wls` (geometric-mean band
//! boundaries; flat spectrum gives band powers proportional to width).
//! Checks a delta at the segment start (direct arrival) and a tone
//! sitting between two nominal band skirts.

use math_audio_dsp::rir_early_late::{third_octave_contributions, third_octave_spl};
use math_qa::{QaResult, emit_result, provenance, reference};

const CASE: &str = "third_octave_partition";
const CASE_ID: &str = "math-qa.third-octave-partition.v1";
const TOL_DB: f64 = 0.75;

#[test]
fn wolfram_third_octave_partition() {
    let Some(ref_json) = reference(CASE, "third_octave_partition.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let flat_db: Vec<f64> =
        serde_json::from_value(ref_json["flat_spectrum_band_db"].clone()).unwrap();
    let gap_tone: f64 = serde_json::from_value(ref_json["gap_tone_hz"].clone()).unwrap();
    let ref_tone: f64 = serde_json::from_value(ref_json["ref_tone_hz"].clone()).unwrap();

    let sr = 48_000.0;
    let mut max_err = 0.0f64;

    // Delta at the direct sample (segment start): flat spectrum.
    let mut early = vec![0.0f32; 960];
    early[0] = 1.0;
    let spl = third_octave_spl(&early, &[], sr);
    assert_eq!(spl.len(), flat_db.len());
    for (band, want) in spl.iter().zip(flat_db.iter()) {
        let err = (band.early_db - want).abs();
        assert!(
            err <= TOL_DB,
            "delta band {} Hz: {} dB vs flat-spectrum {want} dB",
            band.centre_hz,
            band.early_db
        );
        max_err = max_err.max(err);
    }

    // Equal-energy tones: one between nominal skirts, one at a centre.
    let n = (0.5 * sr) as usize;
    let tone = |f: f64| -> Vec<f32> {
        (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * f * i as f64 / sr).sin() as f32)
            .collect()
    };
    let contrib = third_octave_contributions(&tone(gap_tone), &tone(ref_tone), sr);
    let total = |pick: fn(&math_audio_dsp::rir_early_late::ThirdOctaveContribution) -> f64| {
        contrib
            .iter()
            .map(|b| 10f64.powf(pick(b) / 10.0))
            .sum::<f64>()
    };
    let early_total = total(|b| b.early_db);
    let late_total = total(|b| b.late_db);
    let ratio_db = 10.0 * (early_total / late_total).log10();
    assert!(
        ratio_db.abs() <= 0.5,
        "gap tone lost energy: early/late total = {ratio_db:.2} dB"
    );
    max_err = max_err.max(ratio_db.abs());

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "dB".to_string(),
        error: max_err,
        tolerance: TOL_DB,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
