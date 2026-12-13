//! Wolfram cross-check: ISO 226:2023 equal-loudness contours.
//!
//! Oracle: `wolfram/iso226_contours.wls` (ISO 226:2023 Table 1 & Formula 1).
//! Guards against corrupted `ISO226_ALPHA_F` entries and wrong `ALPHA_R` (0.276 vs 0.300).

use math_audio_dsp::psychoacoustics::iso226_spl_for_phon;
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "iso226_contours";
const CASE_ID: &str = "math-qa.iso226-contours.v1";
const TOL_DB: f64 = 1e-6;

#[test]
fn wolfram_iso226_contours() {
    let Some(ref_json) = reference(CASE, "iso226_contours.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let values = ref_json["values"].clone();

    let cases: [(&str, f64, f64); 8] = [
        ("hz20_20phon", 20.0, 20.0),
        ("hz250_40phon", 250.0, 40.0),
        ("hz1000_40phon", 1000.0, 40.0),
        ("hz1000_80phon", 1000.0, 80.0),
        ("hz4000_40phon", 4000.0, 40.0),
        ("hz10000_40phon", 10000.0, 40.0),
        ("hz12500_40phon", 12500.0, 40.0),
        ("hz12500_80phon", 12500.0, 80.0),
    ];

    let mut max_err = 0.0f64;
    for (key, freq, phon) in cases {
        let want: f64 = serde_json::from_value(values[key].clone()).unwrap();
        let got = iso226_spl_for_phon(freq, phon);
        assert_close_abs(got, want, TOL_DB, key);
        max_err = max_err.max((got - want).abs());
    }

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
