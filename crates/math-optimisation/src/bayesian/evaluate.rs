use super::bayes_opt_config::BayesOptConfig;
use super::misc::normalize;
use crate::bounds_validation::finite_or_infinity;
use crate::error::{DEError, Result};
use ndarray::Array1;
use rayon::prelude::*;

pub(super) fn evaluate_and_store<F>(
    f: &F,
    candidates: &mut [Array1<f64>],
    config: &BayesOptConfig,
    xs_norm: &mut Vec<Array1<f64>>,
    ys: &mut Vec<f64>,
    best_x: &mut Array1<f64>,
    best_y: &mut f64,
) where
    F: Fn(&Array1<f64>) -> f64 + Sync,
{
    let values = if config.parallel.enabled && candidates.len() >= 4 {
        candidates.par_iter().map(f).collect::<Vec<_>>()
    } else {
        candidates.iter().map(f).collect::<Vec<_>>()
    };

    for (x, raw_y) in candidates.iter().zip(values) {
        let y = finite_or_infinity(raw_y);
        xs_norm.push(normalize(x, &config.bounds));
        ys.push(y);
        if y < *best_y {
            *best_y = y;
            *best_x = x.clone();
        }
    }
}

pub(super) fn evaluate_multi_and_store<F>(
    f: &F,
    candidates: &mut [Array1<f64>],
    config: &BayesOptConfig,
    xs_norm: &mut Vec<Array1<f64>>,
    values: &mut Vec<Vec<f64>>,
    stop: &super::stop::StopCheck<'_>,
) -> Result<()>
where
    F: Fn(&Array1<f64>) -> Vec<f64> + Sync,
{
    let evaluate = |x: &Array1<f64>| (!stop.requested()).then(|| f(x));
    let ys = if config.parallel.enabled && candidates.len() >= 4 {
        candidates.par_iter().map(evaluate).collect::<Vec<_>>()
    } else {
        candidates.iter().map(evaluate).collect::<Vec<_>>()
    };

    let mut expected_width = values.first().map(Vec::len);
    for (x, maybe_y) in candidates.iter().zip(ys) {
        if let Some(y) = maybe_y {
            if y.is_empty() {
                return Err(DEError::InvalidConfig {
                    message: "multi-objective function returned an empty objective vector".into(),
                });
            }
            if let Some(w) = expected_width {
                if y.len() != w {
                    return Err(DEError::InvalidConfig {
                        message: format!(
                            "multi-objective function returned inconsistent objective vector length: expected {w}, got {}",
                            y.len()
                        ),
                    });
                }
            } else {
                expected_width = Some(y.len());
            }
            let sanitized: Vec<f64> = y.into_iter().map(finite_or_infinity).collect();
            xs_norm.push(normalize(x, &config.bounds));
            values.push(sanitized);
        }
    }
    Ok(())
}
