//! Wolfram cross-check: `peq_loudness_gain` weighted energy normalization.
//!
//! Oracle: `wolfram/peq_loudness_gain.wls` (scale invariance: a flat broadband
//! gain of G dB must return -G dB compensation for any perceptual weighting).

use math_audio_iir_fir::{Biquad, BiquadFilterType, peq_loudness_gain};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "peq_loudness_gain";
const CASE_ID: &str = "math-qa.peq-loudness-gain.v1";
const TOL_DB: f64 = 1e-4;

fn flat_gain_peq(gain_db: f64) -> Vec<(f64, Biquad<f64>)> {
    let q = std::f64::consts::FRAC_1_SQRT_2;
    vec![
        (
            1.0,
            Biquad::new(BiquadFilterType::Lowshelf, 1000.0, 48_000.0, q, gain_db),
        ),
        (
            1.0,
            Biquad::new(BiquadFilterType::Highshelf, 1000.0, 48_000.0, q, gain_db),
        ),
    ]
}

#[test]
fn wolfram_peq_loudness_gain() {
    let Some(ref_json) = reference(CASE, "peq_loudness_gain.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let values = ref_json["values"].clone();

    let cases = [
        ("cut_6db_k", -6.0, "k"),
        ("cut_10db_k", -10.0, "k"),
        ("cut_6db_a", -6.0, "a"),
        ("boost_6db_k", 6.0, "k"),
        ("boost_6db_a", 6.0, "a"),
    ];

    let mut max_err = 0.0_f64;
    for (key, gain_db, weighting) in cases {
        let want: f64 = serde_json::from_value(values[key].clone()).unwrap();
        let peq = flat_gain_peq(gain_db);
        let got = peq_loudness_gain(&peq, weighting);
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
