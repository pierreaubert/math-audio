//! Wolfram cross-check: dynamics one-pole time constants, `MeasuredMakeup`,
//! `DualRelease`, and invalid sample-rate safety.
//!
//! Oracle: `wolfram/dsp_dynamics_time_constants.wls`. Tolerance `5e-4` (f32 accumulation).

use math_audio_dsp::auto_makeup::MeasuredMakeup;
use math_audio_dsp::dynamics_core::{DynamicsCore, DynamicsMode};
use math_audio_dsp::envelope::DualRelease;
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "dsp_dynamics_time_constants";
const CASE_ID: &str = "math-qa.dsp-dynamics-time-constants.v1";
const TOL: f64 = 5e-4;

#[test]
fn wolfram_dsp_dynamics_time_constants() {
    let Some(ref_json) = reference(CASE, "dsp_dynamics_time_constants.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let step_48k: f64 = serde_json::from_value(ref_json["step_6db_10ms_48k_480"].clone()).unwrap();
    let step_96k: f64 = serde_json::from_value(ref_json["step_6db_10ms_96k_960"].clone()).unwrap();
    let step_192k: f64 =
        serde_json::from_value(ref_json["step_6db_10ms_192k_1920"].clone()).unwrap();
    let step_zero_tau: f64 =
        serde_json::from_value(ref_json["step_6db_0ms_48k_1"].clone()).unwrap();
    let step_neg_fs: f64 =
        serde_json::from_value(ref_json["step_6db_10ms_neg_fs"].clone()).unwrap();
    let makeup_lin_6: f64 = serde_json::from_value(ref_json["makeup_linear_6db"].clone()).unwrap();
    let dr_transient: f64 =
        serde_json::from_value(ref_json["dual_release_transient_coeff"].clone()).unwrap();
    let dr_sustained: f64 =
        serde_json::from_value(ref_json["dual_release_sustained_48k_coeff"].clone()).unwrap();

    let mut max_err = 0.0_f64;

    // 1. DynamicsCore attack step response across sample rates (48k, 96k, 192k)
    for (sr, n, exp, label) in [
        (48_000.0, 480, step_48k, "DynamicsCore step 48k"),
        (96_000.0, 960, step_96k, "DynamicsCore step 96k"),
        (192_000.0, 1920, step_192k, "DynamicsCore step 192k"),
    ] {
        let mut core = DynamicsCore::new(DynamicsMode::Compress, 1, sr);
        core.set_attack_release(10.0, 100.0);
        let mut env = 0.0_f32;
        for _ in 0..n {
            env = core.apply_envelope(0, 6.0);
        }
        assert_close_abs(f64::from(env), exp, TOL, label);
        max_err = max_err.max((f64::from(env) - exp).abs());

        let mut makeup = MeasuredMakeup::new(10.0, sr);
        for _ in 0..n {
            makeup.update(6.0);
        }
        assert_close_abs(
            f64::from(makeup.makeup_db()),
            exp,
            TOL,
            &format!("MeasuredMakeup {label}"),
        );
        max_err = max_err.max((f64::from(makeup.makeup_db()) - exp).abs());
    }

    // 2. Zero time constant => instant tracking
    let mut core_zero = DynamicsCore::new(DynamicsMode::Compress, 1, 48_000);
    core_zero.set_attack_release(0.0, 0.0);
    let env_zero = f64::from(core_zero.apply_envelope(0, 6.0));
    assert_close_abs(env_zero, step_zero_tau, TOL, "DynamicsCore tau=0");
    max_err = max_err.max((env_zero - step_zero_tau).abs());

    // 3. Invalid negative sample rate => safe coeff=0 (must NOT diverge > 1.0)
    let mut core_neg = DynamicsCore::new(DynamicsMode::Compress, 1, -48_000.0);
    core_neg.set_attack_release(10.0, 100.0);
    let mut env_neg = 0.0_f32;
    for _ in 0..480 {
        env_neg = core_neg.apply_envelope(0, 6.0);
    }
    assert_close_abs(
        f64::from(env_neg),
        step_neg_fs,
        TOL,
        "DynamicsCore negative sample rate",
    );
    max_err = max_err.max((f64::from(env_neg) - step_neg_fs).abs());

    let mut makeup_neg = MeasuredMakeup::new(10.0, -48_000.0);
    for _ in 0..480 {
        makeup_neg.update(6.0);
    }
    assert_close_abs(
        f64::from(makeup_neg.makeup_db()),
        step_neg_fs,
        TOL,
        "MeasuredMakeup negative sample rate",
    );
    max_err = max_err.max((f64::from(makeup_neg.makeup_db()) - step_neg_fs).abs());

    // Non-finite GR must not poison MeasuredMakeup
    let mut makeup_inf = MeasuredMakeup::new(0.0, 48_000.0);
    makeup_inf.update(6.0);
    makeup_inf.update(f32::INFINITY);
    makeup_inf.update(f32::NAN);
    assert_close_abs(
        f64::from(makeup_inf.makeup_linear()),
        makeup_lin_6,
        TOL,
        "MeasuredMakeup linear 6dB after Inf/NaN",
    );
    max_err = max_err.max((f64::from(makeup_inf.makeup_linear()) - makeup_lin_6).abs());

    // 4. DualRelease transient vs sustained coefficients
    let mut dr = DualRelease::new(50.0, 200.0, 48_000);
    let c_trans = f64::from(dr.process(10.0));
    assert_close_abs(c_trans, dr_transient, TOL, "DualRelease transient coeff");
    max_err = max_err.max((c_trans - dr_transient).abs());

    for _ in 1..48_000 {
        dr.process(10.0);
    }
    let c_sust = f64::from(dr.coeff());
    assert_close_abs(c_sust, dr_sustained, TOL, "DualRelease sustained coeff");
    max_err = max_err.max((c_sust - dr_sustained).abs());

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "unit".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
