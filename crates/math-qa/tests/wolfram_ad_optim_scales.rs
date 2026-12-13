//! Wolfram cross-check: `math-autodiff::optim` scale-invariance & boundary fixes.
//!
//! Oracle: `wolfram/ad_optim_scales.wls`.

use math_audio_autodiff::optim::{AdamW, GaussNewtonLm, Lbfgs};
use math_qa::{QaResult, emit_result, provenance, reference, rel_error};
use ndarray::{ArrayD, IxDyn};

const CASE: &str = "ad_optim_scales";
const CASE_ID: &str = "math-qa.ad-optim-scales.v1";
const TOL: f64 = 1e-5;

#[test]
fn wolfram_ad_optim_scales() {
    let Some(ref_json) = reference(CASE, "ad_optim_scales.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let mut max_err = 0.0_f64;

    // 1. AdamW single clipped f32 step with huge gradient (1e20)
    {
        let mut opt = AdamW::new(0.1_f32)
            .with_weight_decay(0.01_f32)
            .with_max_grad_norm(1.0_f32);
        let mut p = ArrayD::from_shape_vec(IxDyn(&[1]), vec![2.0_f32]).unwrap();
        let g = ArrayD::from_shape_vec(IxDyn(&[1]), vec![1e20_f32]).unwrap();
        opt.step(&mut [&mut p], &[&g]).unwrap();
        let exp_p1 = ref_json["adamw_clipped"]["p1"].as_f64().unwrap();
        let err = rel_error(f64::from(p[[0]]), exp_p1);
        assert!(
            err <= TOL,
            "adamw_clipped p1: actual={} expected={exp_p1} rel_err={err}",
            p[[0]]
        );
        max_err = max_err.max(err);
    }

    // 2. L-BFGS on small-scale quadratic f(x) = 0.5*1e-12*((x0-3)^2 + 4*(x1+2)^2)
    {
        let opt = Lbfgs {
            history_size: 10,
            grad_tol: 1e-18,
            max_iters: 20,
            armijo_c1: 1e-4,
        };
        let res = opt.minimize(&[0.0, 0.0], |x| {
            let s = 1e-12_f64;
            let loss = 0.5 * s * ((x[0] - 3.0).powi(2) + 4.0 * (x[1] + 2.0).powi(2));
            let gx = s * (x[0] - 3.0);
            let gy = 4.0 * s * (x[1] + 2.0);
            (loss, vec![gx, gy])
        });
        assert!(res.converged, "lbfgs_small_scale did not converge: {res:?}");
        let exp_params: Vec<f64> =
            serde_json::from_value(ref_json["lbfgs_small_scale"]["params"].clone()).unwrap();
        for (i, (&act, &exp)) in res.params.iter().zip(exp_params.iter()).enumerate() {
            let err = rel_error(act, exp);
            assert!(
                err <= TOL,
                "lbfgs_small_scale params[{i}]: actual={act} expected={exp} rel_err={err}"
            );
            max_err = max_err.max(err);
        }
    }

    // 3. Gauss-Newton LM on small-scale linear residual r(x) = 1e-10 * {2*x0+x1-5, x0-3*x1+1}
    {
        let lm = GaussNewtonLm {
            max_iters: 20,
            grad_tol: 1e-25,
            init_lambda: 1e-3,
        };
        let res = lm.minimize(&[0.0, 0.0], |x| {
            let s = 1e-10_f64;
            let r = vec![s * (2.0 * x[0] + x[1] - 5.0), s * (x[0] - 3.0 * x[1] + 1.0)];
            let j = vec![2.0 * s, s, s, -3.0 * s];
            (r, j)
        });
        assert!(res.converged, "gn_small_scale did not converge: {res:?}");
        let exp_params: Vec<f64> =
            serde_json::from_value(ref_json["gn_small_scale"]["params"].clone()).unwrap();
        for (i, (&act, &exp)) in res.params.iter().zip(exp_params.iter()).enumerate() {
            let err = rel_error(act, exp);
            assert!(
                err <= TOL,
                "gn_small_scale params[{i}]: actual={act} expected={exp} rel_err={err}"
            );
            max_err = max_err.max(err);
        }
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
