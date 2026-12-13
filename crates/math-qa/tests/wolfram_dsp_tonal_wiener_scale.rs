//! Wolfram cross-check: scale-invariant Wiener soft masks in `TonalTransientSeparator`
//! across quiet (-120 dBFS), normal + large exponent, and hot + large exponent regimes.
//!
//! Oracle: `wolfram/dsp_tonal_wiener_scale.wls`.

use math_audio_dsp::tonal_transient::TonalTransientSeparator;
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "dsp_tonal_wiener_scale";
const CASE_ID: &str = "math-qa.dsp-tonal-wiener-scale.v1";
const TOL: f64 = 1e-5;

#[test]
fn wolfram_dsp_tonal_wiener_scale() {
    let Some(ref_json) = reference(CASE, "dsp_tonal_wiener_scale.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let cases = ref_json["cases"].as_array().unwrap();
    let num_bins = 32usize;
    let tone_bin = 16usize;
    let mut max_err = 0.0_f64;

    for entry in cases {
        let id = entry["id"].as_str().unwrap();
        let tonal = entry["tonal"].as_f64().unwrap() as f32;
        let transient = entry["transient"].as_f64().unwrap() as f32;
        let power = entry["mask_power"].as_f64().unwrap() as f32;
        let want_tonal = entry["mask_tonal"].as_f64().unwrap();
        let want_transient = entry["mask_transient"].as_f64().unwrap();

        let mut sep = TonalTransientSeparator::new(num_bins, 5, 5);
        sep.set_mask_power(power);

        let mut mags = vec![transient; num_bins];
        mags[tone_bin] = tonal;
        let mut mask_tonal = vec![0.0_f32; num_bins];
        let mut mask_transient = vec![0.0_f32; num_bins];

        for _ in 0..5 {
            sep.process(&mags, &mut mask_tonal, &mut mask_transient);
        }

        let got_t = f64::from(mask_tonal[tone_bin]);
        let got_r = f64::from(mask_transient[tone_bin]);
        assert!(
            got_t.is_finite() && got_r.is_finite(),
            "{id}: non-finite mask ({got_t}, {got_r})"
        );
        assert_close_abs(got_t, want_tonal, TOL, &format!("{id} mask_tonal"));
        assert_close_abs(got_r, want_transient, TOL, &format!("{id} mask_transient"));
        assert_close_abs(got_t + got_r, 1.0, 1e-6, &format!("{id} complementarity"));

        max_err = max_err
            .max((got_t - want_tonal).abs())
            .max((got_r - want_transient).abs());
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "ratio".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
