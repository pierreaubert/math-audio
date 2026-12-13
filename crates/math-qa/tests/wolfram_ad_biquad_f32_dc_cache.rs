//! Wolfram cross-check: autodiff Biquad & ParallelBiquad f32 DC cancellation
//! and coeff_cache invalidation on filter_type mutation.

use math_audio_autodiff::iir::biquad::{Biquad, ParallelBiquad};
use math_audio_autodiff::module::DiffModule;
use math_audio_autodiff::tensor::DiffTensor;
use math_audio_iir_fir::BiquadFilterType;
use math_qa::{QaResult, emit_result, provenance, reference, rel_error};
use ndarray::{ArrayD, IxDyn};
use num_complex::{Complex32, Complex64};
use serde::Deserialize;

const CASE: &str = "ad_biquad_f32_dc_cache";
const CASE_ID: &str = "math-qa.ad-biquad-f32-dc-cache.v1";
const TOL: f64 = 1e-4;

#[derive(Deserialize)]
struct LowpassDcCase {
    fs: f64,
    nfft: usize,
    fc_raw: f64,
    dc_re_im: [f64; 2],
    grad_fc_raw: f64,
}

#[derive(Deserialize)]
struct BandpassDcCase {
    fs: f64,
    nfft: usize,
    fc1_raw: f64,
    fc2_raw: f64,
    grad_fc1_raw: f64,
    grad_fc2_raw: f64,
}

#[derive(Deserialize)]
struct CacheCase {
    fs: f64,
    nfft: usize,
    fc_raw: f64,
    grad_fc_raw: f64,
}

#[test]
fn wolfram_ad_biquad_f32_dc_cache() {
    let Some(ref_json) = reference(CASE, "ad_biquad_f32_dc_cache.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let lp: LowpassDcCase = serde_json::from_value(ref_json["lowpass_f32_dc"].clone()).unwrap();
    let bp: BandpassDcCase = serde_json::from_value(ref_json["bandpass_f32_dc"].clone()).unwrap();
    let c_lp: CacheCase = serde_json::from_value(ref_json["cache_lowpass"].clone()).unwrap();
    let c_hp: CacheCase = serde_json::from_value(ref_json["cache_highpass"].clone()).unwrap();

    let mut max_err = 0.0f64;

    // 1. f32 Lowpass near DC (5 Hz @ 192 kHz): pre-fix yields NaN at DC bin.
    {
        let n_bins = lp.nfft / 2 + 1;
        let input32 = DiffTensor::from_array(ArrayD::from_elem(
            IxDyn(&[1, n_bins, 1]),
            Complex32::new(1.0, 0.0),
        ));
        let mut bq = Biquad::<f32>::new(
            lp.nfft,
            lp.fs as f32,
            1,
            BiquadFilterType::Lowpass,
            1,
            1,
            0.0,
        )
        .unwrap();
        bq.param[[0, 0, 0, 0]] = lp.fc_raw as f32;
        bq.param[[0, 1, 0, 0]] = 1.0_f32;
        let out = bq.forward(&input32).unwrap();
        let dc = out.data[[0, 0, 0]];
        assert!(
            dc.re.is_finite() && dc.im.is_finite(),
            "Biquad<f32> DC is non-finite: {dc:?}"
        );
        let dc_err =
            (f64::from(dc.re) - lp.dc_re_im[0]).abs() + (f64::from(dc.im) - lp.dc_re_im[1]).abs();
        assert!(dc_err <= TOL, "Biquad<f32> DC error {dc_err:.3e}");
        max_err = max_err.max(dc_err);

        let grad_out = DiffTensor::from_array(out.data.mapv(|y| y * 2.0_f32));
        bq.zero_grad();
        let _ = bq.backward(&input32, &out, &grad_out).unwrap();
        let g_fc = bq.param_grad[[0, 0, 0, 0]];
        assert!(
            g_fc.is_finite(),
            "Biquad<f32> DC grad_fc is non-finite: {g_fc}"
        );

        let mut pbq =
            ParallelBiquad::<f32>::new(lp.nfft, lp.fs as f32, 1, BiquadFilterType::Lowpass, 1, 0.0)
                .unwrap();
        pbq.param[[0, 0, 0]] = lp.fc_raw as f32;
        pbq.param[[0, 1, 0]] = 1.0_f32;
        let pout = pbq.forward(&input32).unwrap();
        let pdc = pout.data[[0, 0, 0]];
        assert!(
            pdc.re.is_finite() && pdc.im.is_finite(),
            "ParallelBiquad<f32> DC is non-finite: {pdc:?}"
        );
        let pdc_err =
            (f64::from(pdc.re) - lp.dc_re_im[0]).abs() + (f64::from(pdc.im) - lp.dc_re_im[1]).abs();
        assert!(pdc_err <= TOL, "ParallelBiquad<f32> DC error {pdc_err:.3e}");
        max_err = max_err.max(pdc_err);

        let pgrad_out = DiffTensor::from_array(pout.data.mapv(|y| y * 2.0_f32));
        pbq.zero_grad();
        let _ = pbq.backward(&input32, &pout, &pgrad_out).unwrap();
        let pg_fc = pbq.param_grad[[0, 0, 0]];
        assert!(
            pg_fc.is_finite(),
            "ParallelBiquad<f32> DC grad_fc is non-finite: {pg_fc}"
        );
        let _ = lp.grad_fc_raw;
    }

    // 2. f32 Bandpass near DC (5 Hz - 15 Hz @ 192 kHz): pre-fix suffers sin - w*cos cancellation.
    {
        let n_bins = bp.nfft / 2 + 1;
        let input32 = DiffTensor::from_array(ArrayD::from_elem(
            IxDyn(&[1, n_bins, 1]),
            Complex32::new(1.0, 0.0),
        ));
        let mut bq = Biquad::<f32>::new(
            bp.nfft,
            bp.fs as f32,
            1,
            BiquadFilterType::Bandpass,
            1,
            1,
            0.0,
        )
        .unwrap();
        bq.param[[0, 0, 0, 0]] = bp.fc1_raw as f32;
        bq.param[[0, 1, 0, 0]] = bp.fc2_raw as f32;
        bq.param[[0, 2, 0, 0]] = 1.0_f32;
        let out = bq.forward(&input32).unwrap();
        let grad_out = DiffTensor::from_array(out.data.mapv(|y| y * 2.0_f32));
        bq.zero_grad();
        let _ = bq.backward(&input32, &out, &grad_out).unwrap();
        let g1 = f64::from(bq.param_grad[[0, 0, 0, 0]]);
        let g2 = f64::from(bq.param_grad[[0, 1, 0, 0]]);
        let err1 = rel_error(g1, bp.grad_fc1_raw);
        let err2 = rel_error(g2, bp.grad_fc2_raw);
        assert!(
            err1 <= TOL && err2 <= TOL,
            "Biquad<f32> Bandpass DC grads: got=({g1:.6e}, {g2:.6e}) want=({:.6e}, {:.6e}) rel=({err1:.3e}, {err2:.3e})",
            bp.grad_fc1_raw,
            bp.grad_fc2_raw
        );
        max_err = max_err.max(err1).max(err2);
    }

    // 3. Cache invalidation when filter_type mutates with identical param tensor.
    {
        let n_bins = c_lp.nfft / 2 + 1;
        let input = DiffTensor::from_array(ArrayD::from_elem(
            IxDyn(&[1, n_bins, 1]),
            Complex64::new(1.0, 0.0),
        ));
        let mut bq =
            Biquad::<f64>::new(c_lp.nfft, c_lp.fs, 1, BiquadFilterType::Lowpass, 1, 1, 0.0)
                .unwrap();
        bq.param[[0, 0, 0, 0]] = c_lp.fc_raw;
        bq.param[[0, 1, 0, 0]] = 1.0;

        let out_lp = bq.forward(&input).unwrap();
        let grad_out_lp = DiffTensor::from_array(out_lp.data.mapv(|y| y * 2.0));
        bq.zero_grad();
        let _ = bq.backward(&input, &out_lp, &grad_out_lp).unwrap();
        let err_lp = rel_error(bq.param_grad[[0, 0, 0, 0]], c_lp.grad_fc_raw);
        assert!(err_lp <= 1e-10, "cache_lowpass err={err_lp:.3e}");

        // Mutate filter_type WITHOUT touching param: cache must invalidate!
        bq.filter_type = BiquadFilterType::Highpass;
        let out_hp = bq.forward(&input).unwrap();
        let grad_out_hp = DiffTensor::from_array(out_hp.data.mapv(|y| y * 2.0));
        bq.zero_grad();
        let _ = bq.backward(&input, &out_hp, &grad_out_hp).unwrap();
        let got_hp = bq.param_grad[[0, 0, 0, 0]];
        let err_hp = rel_error(got_hp, c_hp.grad_fc_raw);
        assert!(
            err_hp <= 1e-10,
            "cache_highpass stale cache: got={got_hp:.12e} want={:.12e} err={err_hp:.3e}",
            c_hp.grad_fc_raw
        );
        max_err = max_err.max(err_lp).max(err_hp);

        // Same for ParallelBiquad
        let mut pbq =
            ParallelBiquad::<f64>::new(c_lp.nfft, c_lp.fs, 1, BiquadFilterType::Lowpass, 1, 0.0)
                .unwrap();
        pbq.param[[0, 0, 0]] = c_lp.fc_raw;
        pbq.param[[0, 1, 0]] = 1.0;
        let pout_lp = pbq.forward(&input).unwrap();
        let pgrad_out_lp = DiffTensor::from_array(pout_lp.data.mapv(|y| y * 2.0));
        pbq.zero_grad();
        let _ = pbq.backward(&input, &pout_lp, &pgrad_out_lp).unwrap();

        pbq.filter_type = BiquadFilterType::Highpass;
        let pout_hp = pbq.forward(&input).unwrap();
        let pgrad_out_hp = DiffTensor::from_array(pout_hp.data.mapv(|y| y * 2.0));
        pbq.zero_grad();
        let _ = pbq.backward(&input, &pout_hp, &pgrad_out_hp).unwrap();
        let pgot_hp = pbq.param_grad[[0, 0, 0]];
        let perr_hp = rel_error(pgot_hp, c_hp.grad_fc_raw);
        assert!(
            perr_hp <= 1e-10,
            "ParallelBiquad cache_highpass stale cache: got={pgot_hp:.12e} want={:.12e} err={perr_hp:.3e}",
            c_hp.grad_fc_raw
        );
        max_err = max_err.max(perr_hp);
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_relative_error".to_string(),
        unit: "ratio".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
