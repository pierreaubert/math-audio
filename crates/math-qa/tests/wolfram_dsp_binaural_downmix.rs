//! Wolfram cross-check: `BinauralDownmix::bs775` gains and `measure_binaural`
//! BS.1770-5 4x oversampling true-peak impulse flushing.
//!
//! Oracle: `wolfram/dsp_binaural_downmix.wls`. Tolerance `1e-5`.

use math_audio_dsp::binaural_loudness::{
    BinauralDownmix, SurroundLayout, measure_binaural, measure_binaural_from_surround,
};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "dsp_binaural_downmix";
const CASE_ID: &str = "math-qa.dsp-binaural-downmix.v1";
const TOL: f64 = 1e-5;

#[test]
fn wolfram_dsp_binaural_downmix() {
    let Some(ref_json) = reference(CASE, "dsp_binaural_downmix.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let inv_sqrt2: f64 = serde_json::from_value(ref_json["bs775_inv_sqrt2"].clone()).unwrap();
    let center_gain_db: f64 = serde_json::from_value(ref_json["center_gain_db"].clone()).unwrap();
    let impulse_tp: f64 = serde_json::from_value(ref_json["impulse_true_peak"].clone()).unwrap();

    let mut max_err = 0.0_f64;

    let dm51 = BinauralDownmix::bs775(SurroundLayout::FiveOne);
    let c_row = dm51.coeffs()[2];
    assert_close_abs(c_row[0], inv_sqrt2, TOL, "BS.775 C->L");
    assert_close_abs(c_row[1], inv_sqrt2, TOL, "BS.775 C->R");
    max_err = max_err
        .max((c_row[0] - inv_sqrt2).abs())
        .max((c_row[1] - inv_sqrt2).abs());

    // Measure a 2s 1 kHz 5.1 L+R tone vs 5.1 C-only tone via BS.775 downmix:
    // difference must match 20*log10(1/sqrt(2)) = -3.0102999566 dB within TOL.
    let sr = 48_000u32;
    let n = (sr as usize) * 2;
    let mut lr_51 = vec![0.0f32; n * 6];
    let mut c_51 = vec![0.0f32; n * 6];
    for i in 0..n {
        let s = (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / sr as f64).sin() as f32;
        lr_51[i * 6] = s;
        lr_51[i * 6 + 1] = s;
        c_51[i * 6 + 2] = s;
    }
    let res_lr = measure_binaural_from_surround(&lr_51, sr, &dm51).unwrap();
    let res_c = measure_binaural_from_surround(&c_51, sr, &dm51).unwrap();
    let delta_db = res_c.integrated_lufs - res_lr.integrated_lufs;
    assert_close_abs(delta_db, center_gain_db, TOL, "BS.775 -3 dB loudness delta");
    max_err = max_err.max((delta_db - center_gain_db).abs());

    // One-shot measure_binaural must flush the 12-tap true-peak FIR on a finite impulse.
    let imp = vec![1.0_f32, 0.0_f32];
    let res_imp = measure_binaural(&imp, sr).unwrap();
    assert_close_abs(
        res_imp.true_peak_left,
        impulse_tp,
        TOL,
        "1-frame impulse true peak after FIR flush",
    );
    max_err = max_err.max((res_imp.true_peak_left - impulse_tp).abs());

    // Non-finite matrix entries must be rejected.
    assert!(BinauralDownmix::from_matrix(vec![[f64::NAN, 0.0]]).is_err());

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "amplitude".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
