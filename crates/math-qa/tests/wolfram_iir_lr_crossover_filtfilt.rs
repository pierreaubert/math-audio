//! Wolfram cross-check: Linkwitz-Riley 4th-order (`Lr4Crossover`) and 8th-order
//! (`Lr8Crossover`) complex responses and unity allpass sum, plus zero-phase
//! `filtfilt` squared-magnitude response.
//!
//! Oracle: `wolfram/iir_lr_crossover_filtfilt.wls`.

use math_audio_iir_fir::filtfilt::filtfilt;
use math_audio_iir_fir::{Biquad, BiquadFilterType, Lr4Crossover, Lr8Crossover};
use math_qa::{NormalizedErrors, assert_close_abs, complex_rel_error, reference, rel_error};
use num_complex::Complex64;

const CASE: &str = "iir_lr_crossover_filtfilt";
const CASE_ID: &str = "math-qa.iir-lr-crossover-filtfilt.v1";

#[test]
fn wolfram_iir_lr_crossover_filtfilt() {
    let Some(ref_json) = reference(CASE, "iir_lr_crossover_filtfilt.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let sr = ref_json["sample_rate_hz"].as_f64().unwrap();
    let mut errors = NormalizedErrors::try_new(CASE_ID).expect("valid manifest case");

    let dtft = |ir: &[f64], f_hz: f64, origin: usize| -> Complex64 {
        let w = 2.0 * std::f64::consts::PI * f_hz / sr;
        let mut acc = Complex64::new(0.0, 0.0);
        for (n, &sample) in ir.iter().enumerate() {
            let phase = -w * (n as isize - origin as isize) as f64;
            acc += Complex64::new(sample * phase.cos(), sample * phase.sin());
        }
        acc
    };

    // 1. LR4 crossover complex responses and unity allpass sum.
    let lr4_fc = ref_json["lr4_fc_hz"].as_f64().unwrap();
    let lr4_freqs: Vec<f64> = serde_json::from_value(ref_json["lr4_freqs_hz"].clone()).unwrap();
    let lr4_lp_ref: Vec<[f64; 2]> =
        serde_json::from_value(ref_json["lr4_lp_re_im"].clone()).unwrap();
    let lr4_hp_ref: Vec<[f64; 2]> =
        serde_json::from_value(ref_json["lr4_hp_re_im"].clone()).unwrap();
    let lr4_sum_ref = ref_json["lr4_sum_mag"].as_f64().unwrap();
    let lr4_tol = ref_json["lr4_tolerance"].as_f64().unwrap();

    let n_ir = 8192usize;
    let mut lr4 = Lr4Crossover::<f64>::new(lr4_fc, sr, 1);
    let mut lr4_lp_ir = vec![0.0_f64; n_ir];
    let mut lr4_hp_ir = vec![0.0_f64; n_ir];
    for n in 0..n_ir {
        let x = if n == 0 { 1.0 } else { 0.0 };
        let (l, h) = lr4.process(x, 0);
        lr4_lp_ir[n] = l;
        lr4_hp_ir[n] = h;
    }

    for (idx, &f) in lr4_freqs.iter().enumerate() {
        let actual_lp = dtft(&lr4_lp_ir, f, 0);
        let actual_hp = dtft(&lr4_hp_ir, f, 0);
        let exp_lp = Complex64::new(lr4_lp_ref[idx][0], lr4_lp_ref[idx][1]);
        let exp_hp = Complex64::new(lr4_hp_ref[idx][0], lr4_hp_ref[idx][1]);
        let err_lp = complex_rel_error(actual_lp, exp_lp);
        let err_hp = complex_rel_error(actual_hp, exp_hp);
        let err_sum = rel_error((actual_lp + actual_hp).norm(), lr4_sum_ref);
        assert!(err_lp <= lr4_tol, "LR4 LP @ {f} Hz: err={err_lp:.3e}");
        assert!(err_hp <= lr4_tol, "LR4 HP @ {f} Hz: err={err_hp:.3e}");
        assert!(err_sum <= lr4_tol, "LR4 sum @ {f} Hz: err={err_sum:.3e}");
        errors.record("lr4", err_lp.max(err_hp).max(err_sum));
    }

    // 2. LR8 crossover complex responses and unity allpass sum.
    let lr8_fc = ref_json["lr8_fc_hz"].as_f64().unwrap();
    let lr8_freqs: Vec<f64> = serde_json::from_value(ref_json["lr8_freqs_hz"].clone()).unwrap();
    let lr8_lp_ref: Vec<[f64; 2]> =
        serde_json::from_value(ref_json["lr8_lp_re_im"].clone()).unwrap();
    let lr8_hp_ref: Vec<[f64; 2]> =
        serde_json::from_value(ref_json["lr8_hp_re_im"].clone()).unwrap();
    let lr8_sum_ref = ref_json["lr8_sum_mag"].as_f64().unwrap();
    let lr8_tol = ref_json["lr8_tolerance"].as_f64().unwrap();

    let mut lr8 = Lr8Crossover::<f64>::new(lr8_fc, sr, 1);
    let mut lr8_lp_ir = vec![0.0_f64; n_ir];
    let mut lr8_hp_ir = vec![0.0_f64; n_ir];
    for n in 0..n_ir {
        let x = if n == 0 { 1.0 } else { 0.0 };
        let (l, h) = lr8.process(x, 0);
        lr8_lp_ir[n] = l;
        lr8_hp_ir[n] = h;
    }

    for (idx, &f) in lr8_freqs.iter().enumerate() {
        let actual_lp = dtft(&lr8_lp_ir, f, 0);
        let actual_hp = dtft(&lr8_hp_ir, f, 0);
        let exp_lp = Complex64::new(lr8_lp_ref[idx][0], lr8_lp_ref[idx][1]);
        let exp_hp = Complex64::new(lr8_hp_ref[idx][0], lr8_hp_ref[idx][1]);
        let err_lp = complex_rel_error(actual_lp, exp_lp);
        let err_hp = complex_rel_error(actual_hp, exp_hp);
        let err_sum = rel_error((actual_lp + actual_hp).norm(), lr8_sum_ref);
        assert!(err_lp <= lr8_tol, "LR8 LP @ {f} Hz: err={err_lp:.3e}");
        assert!(err_hp <= lr8_tol, "LR8 HP @ {f} Hz: err={err_hp:.3e}");
        assert!(err_sum <= lr8_tol, "LR8 sum @ {f} Hz: err={err_sum:.3e}");
        errors.record("lr8", err_lp.max(err_hp).max(err_sum));
    }

    // 3. Zero-phase filtfilt on a centered unit impulse: real non-negative |H(f)|^2.
    let ff_fc = ref_json["filtfilt_fc_hz"].as_f64().unwrap();
    let ff_freqs: Vec<f64> = serde_json::from_value(ref_json["filtfilt_freqs_hz"].clone()).unwrap();
    let ff_mag_sq_ref: Vec<f64> =
        serde_json::from_value(ref_json["filtfilt_mag_sq"].clone()).unwrap();
    let ff_tol = ref_json["filtfilt_tolerance"].as_f64().unwrap();

    let bq = Biquad::<f64>::new(
        BiquadFilterType::Lowpass,
        ff_fc,
        sr,
        std::f64::consts::FRAC_1_SQRT_2,
        0.0,
    );
    let n_ff = 4096usize;
    let center = n_ff / 2;
    let mut impulse = vec![0.0_f64; n_ff];
    impulse[center] = 1.0;
    let filtered = filtfilt(&impulse, &[bq.coefficients()]);

    for (&f, &expected_mag_sq) in ff_freqs.iter().zip(ff_mag_sq_ref.iter()) {
        let h_ff = dtft(&filtered, f, center);
        let err_re = rel_error(h_ff.re, expected_mag_sq);
        let err_im = h_ff.im.abs();
        assert!(
            err_re <= ff_tol,
            "filtfilt |H|^2 @ {f} Hz: actual={} expected={expected_mag_sq} err={err_re:.3e}",
            h_ff.re
        );
        assert_close_abs(
            h_ff.im,
            0.0,
            ff_tol,
            &format!("filtfilt zero-phase imag @ {f} Hz"),
        );
        errors.record("filtfilt", err_re.max(err_im));
    }

    errors.emit(CASE_ID, &ref_json);
}
