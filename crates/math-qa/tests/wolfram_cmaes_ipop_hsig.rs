//! Wolfram cross-check: CMA-ES IPOP restart `h_sigma` generation counter.
//!
//! Oracle: `wolfram/cmaes_ipop_hsig.wls` computes Hansen (2016) CMA-ES
//! strategy parameters (`cc`, `cs`, `c1`, `cmu`, `damps`, `chi_n`) and
//! `h_sigma` stall-protection thresholds for generation `g = 0` vs `g = 25`
//! after an IPOP restart resets `p_sigma = 0`.
//!
//! Cross-check: trigger an IPOP restart after 25 stagnant generations, record
//! the exact offspring on restart generations `g = 0` and `g = 1`, verify
//! `||p_sigma||` at `g = 0` lies strictly between the `g = 0` and `g = 25`
//! thresholds, and assert `cma_es`'s `callback` `sigma` at `g = 1` matches
//! the exact Hansen (2016) recurrence with `g = 0` (`h_sigma = false`).

use math_audio_optimisation::CallbackAction;
use math_audio_optimisation::cmaes::{CmaCovariance, CmaEsConfig, cma_es};
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};
use ndarray::Array1;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const CASE: &str = "cmaes_ipop_hsig";
const CASE_ID: &str = "math-qa.cmaes-ipop-hsig.v1";
const TOL: f64 = 1e-10;

#[test]
fn wolfram_cmaes_ipop_hsig() {
    let Some(ref_json) = reference(CASE, "cmaes_ipop_hsig.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let n: usize = serde_json::from_value(ref_json["n"].clone()).unwrap();
    let lambda_after: usize = serde_json::from_value(ref_json["lambda"].clone()).unwrap();
    let mu_after: usize = serde_json::from_value(ref_json["mu"].clone()).unwrap();
    let cc: f64 = serde_json::from_value(ref_json["cc"].clone()).unwrap();
    let cs: f64 = serde_json::from_value(ref_json["cs"].clone()).unwrap();
    let c1: f64 = serde_json::from_value(ref_json["c1"].clone()).unwrap();
    let cmu: f64 = serde_json::from_value(ref_json["cmu"].clone()).unwrap();
    let damps: f64 = serde_json::from_value(ref_json["damps"].clone()).unwrap();
    let chi_n: f64 = serde_json::from_value(ref_json["chi_n"].clone()).unwrap();
    let hsig_thresh_g0: f64 =
        serde_json::from_value(ref_json["hsig_threshold_g0"].clone()).unwrap();
    let hsig_thresh_g25: f64 =
        serde_json::from_value(ref_json["hsig_threshold_g25"].clone()).unwrap();
    let mueff: f64 = serde_json::from_value(ref_json["mueff"].clone()).unwrap();

    // First run has lambda = 29, stagnation_window = 25 -> restarts at nit = 25
    // with grown = max(ceil(29 * 1.0), 29 + 1) = 30 == lambda_after, mu = 1.
    let lambda_init = lambda_after - 1;
    let stag = 25usize;
    let pre_restart_evals = 1 + stag * lambda_init;
    let sigma0 = 0.05;

    let eval_count = Arc::new(AtomicUsize::new(0));
    let restart_evals = Arc::new(Mutex::new(Vec::<([f64; 2], f64)>::new()));
    let eval_count_f = Arc::clone(&eval_count);
    let restart_evals_f = Arc::clone(&restart_evals);

    let f = move |x: &Array1<f64>| {
        let idx = eval_count_f.fetch_add(1, Ordering::SeqCst);
        if idx < pre_restart_evals {
            // Constant objective forces stagnation -> IPOP restart at nit == 25.
            return 1.0;
        }
        // After restart: prefer points farthest from the restart mean (0.5, 0.5)
        // so the single selected offspring (mu = 1) has ||p_sigma|| in the gap
        // between hsig_threshold_g0 and hsig_threshold_g25.
        let r2 = (x[0] - 0.5).powi(2) + (x[1] - 0.5).powi(2);
        let val = -r2;
        restart_evals_f.lock().unwrap().push(([x[0], x[1]], val));
        val
    };

    let sigmas = Arc::new(Mutex::new(Vec::<(usize, f64)>::new()));
    let sigmas_cb = Arc::clone(&sigmas);

    let cfg = CmaEsConfig {
        bounds: vec![(0.0, 1.0); n],
        x0: Some(Array1::from(vec![0.5; n])),
        lambda: lambda_init,
        mu: mu_after,
        sigma0: Some(sigma0),
        covariance: CmaCovariance::Full,
        maxeval: pre_restart_evals + 2 * lambda_after,
        stagnation_window: stag,
        f_tol: 1e-12,
        max_restarts: 1,
        restart_lambda_growth: 1.0,
        restart_from_best: true,
        seed: Some(7),
        callback: Some(Box::new(move |inter| {
            sigmas_cb.lock().unwrap().push((inter.iter, inter.sigma));
            CallbackAction::Continue
        })),
        ..Default::default()
    };

    let report = cma_es(&f, cfg).expect("cma_es");
    assert_eq!(report.restarts, 1, "expected exactly 1 IPOP restart");

    let recorded = restart_evals.lock().unwrap();
    assert_eq!(
        recorded.len(),
        2 * lambda_after,
        "expected 2 full generations after restart"
    );
    let gen0 = &recorded[..lambda_after];
    let gen1 = &recorded[lambda_after..2 * lambda_after];

    let best0 = gen0.iter().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0;
    let best1 = gen1.iter().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0;

    // Exact Hansen (2016) 2-generation recurrence using Wolfram golden constants.
    let yw0 = [(best0[0] - 0.5) / sigma0, (best0[1] - 0.5) / sigma0];
    let yw0_norm = yw0[0].hypot(yw0[1]);
    let ps_factor = (cs * (2.0 - cs) * mueff).sqrt();
    let ps0 = [yw0[0] * ps_factor, yw0[1] * ps_factor];
    let norm_ps0 = ps0[0].hypot(ps0[1]);

    assert!(
        norm_ps0 > hsig_thresh_g0 && norm_ps0 < hsig_thresh_g25,
        "test design requires norm_ps0={norm_ps0} strictly inside ({hsig_thresh_g0}, {hsig_thresh_g25})"
    );

    // Hansen (2016) with per-restart g = 0 gives hsig == false.
    let hsig = norm_ps0 < hsig_thresh_g0;
    assert!(!hsig);
    let pc_scale = if hsig {
        (cc * (2.0 - cc) * mueff).sqrt()
    } else {
        0.0
    };
    let hsig_corr = if hsig { 0.0 } else { c1 * cc * (2.0 - cc) };

    // C = a * I + b * u * u^T where u = yw0 / ||yw0|| (exact spectral form).
    let a = 1.0 - c1 - cmu + hsig_corr;
    let b = (c1 * pc_scale * pc_scale + cmu) * yw0_norm * yw0_norm;
    let invsqrt_perp = 1.0 / a.max(1e-30).sqrt();
    let invsqrt_par = 1.0 / (a + b).max(1e-30).sqrt();
    let u = [yw0[0] / yw0_norm, yw0[1] / yw0_norm];

    let sigma1 = (sigma0 * ((cs / damps) * (norm_ps0 / chi_n - 1.0)).exp()).clamp(1e-14, 10.0);
    let yw1 = [
        (best1[0] - best0[0]) / sigma1,
        (best1[1] - best0[1]) / sigma1,
    ];
    let u_dot_yw1 = u[0] * yw1[0] + u[1] * yw1[1];
    let invsqrt_yw1 = [
        invsqrt_perp * yw1[0] + (invsqrt_par - invsqrt_perp) * u_dot_yw1 * u[0],
        invsqrt_perp * yw1[1] + (invsqrt_par - invsqrt_perp) * u_dot_yw1 * u[1],
    ];
    let ps1 = [
        ps0[0] * (1.0 - cs) + invsqrt_yw1[0] * ps_factor,
        ps0[1] * (1.0 - cs) + invsqrt_yw1[1] * ps_factor,
    ];
    let want_sigma2 =
        (sigma1 * ((cs / damps) * (ps1[0].hypot(ps1[1]) / chi_n - 1.0)).exp()).clamp(1e-14, 10.0);

    let got_sigma2 = sigmas.lock().unwrap().last().unwrap().1;
    let err = (got_sigma2 - want_sigma2).abs();
    assert_close_abs(got_sigma2, want_sigma2, TOL, "cma_es post-restart sigma2");

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "sigma".to_string(),
        error: err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
