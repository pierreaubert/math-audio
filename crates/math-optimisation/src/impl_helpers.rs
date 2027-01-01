use crate::bounds_validation::scaled_span_step;
use crate::differential_evolution_mod::eval_penalized_energy;
use crate::{DEReport, DifferentialEvolution};
use ndarray::{Array1, Array2, Zip};
use oxiblas_ndarray::blas::matvec;

// ------------------------------ Internal helpers ------------------------------

impl<'a, F> DifferentialEvolution<'a, F>
where
    F: Fn(&Array1<f64>) -> f64 + Sync,
{
    pub(crate) fn energy(&self, x: &Array1<f64>) -> f64 {
        eval_penalized_energy(
            self.func,
            x,
            &self.config.penalty_ineq,
            &self.config.penalty_eq,
            self.config.linear_penalty.as_ref(),
        )
    }

    #[allow(dead_code)]
    pub(crate) fn penalty(&self, x: &Array1<f64>) -> f64 {
        let mut p = 0.0;
        // Nonlinear ineq: fc(x) <= 0 feasible
        for (f, w) in &self.config.penalty_ineq {
            let v = f(x);
            if v.is_nan() {
                return f64::INFINITY;
            }
            let viol = v.max(0.0);
            p += w * viol * viol;
        }
        // Nonlinear eq: h(x) = 0
        for (h, w) in &self.config.penalty_eq {
            let v = h(x);
            if v.is_nan() {
                return f64::INFINITY;
            }
            p += w * v * v;
        }
        // Linear penalties: lb <= A x <= ub
        if let Some(lp) = &self.config.linear_penalty {
            let ax = matvec(&lp.a, x);
            let mut invalid = false;
            Zip::from(&ax)
                .and(&lp.lb)
                .and(&lp.ub)
                .for_each(|&v, &lo, &hi| {
                    if v.is_nan() || lo.is_nan() || hi.is_nan() {
                        invalid = true;
                    } else if v < lo {
                        let d = lo - v;
                        p += lp.weight * d * d;
                    } else if v > hi {
                        let d = v - hi;
                        p += lp.weight * d * d;
                    }
                });
            if invalid {
                return f64::INFINITY;
            }
        }
        if p.is_finite() { p } else { f64::INFINITY }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_report(
        &self,
        pop: Array2<f64>,
        energies: Array1<f64>,
        x: Array1<f64>,
        fun: f64,
        success: bool,
        message: String,
        nit: usize,
        nfev: usize,
        termination: super::dereport::DETermination,
        initial_seed_count: usize,
    ) -> DEReport {
        DEReport {
            x,
            fun,
            success,
            message,
            nit,
            nfev,
            population: pop,
            population_energies: energies,
            termination,
            initial_seed_count,
        }
    }

    pub(crate) fn polish(
        &self,
        x0: &Array1<f64>,
        initial_fitness: f64,
        remaining_evaluations: usize,
    ) -> (Array1<f64>, f64, usize) {
        let polish_cfg = match &self.config.polish {
            Some(cfg) if cfg.enabled => cfg,
            _ => return (x0.clone(), initial_fitness, 0),
        };

        let n = x0.len();
        let max_eval = polish_cfg
            .maxeval
            .min(200usize.saturating_mul(n))
            .min(remaining_evaluations);
        if max_eval == 0 {
            return (x0.clone(), initial_fitness, 0);
        }
        let mut x = x0.clone();
        let mut best_f = if initial_fitness.is_finite() {
            initial_fitness
        } else {
            f64::INFINITY
        };
        let mut nfev = 0usize;

        let initial_step = 0.1;
        let min_step = 1e-8;
        let mut step = initial_step;

        while nfev < max_eval && step > min_step {
            let mut improved = false;

            for (i, (&lo, &hi)) in self.lower.iter().zip(self.upper.iter()).enumerate() {
                if nfev >= max_eval {
                    break;
                }
                if hi <= lo {
                    continue;
                }

                let Some(&original) = x.get(i) else {
                    continue;
                };
                let dim_step = scaled_span_step(lo, hi, step);
                if dim_step <= 0.0 || !dim_step.is_finite() {
                    continue;
                }

                for delta in [dim_step, -dim_step] {
                    if nfev >= max_eval {
                        break;
                    }
                    let candidate = (original + delta).clamp(lo, hi);
                    if candidate == original {
                        continue;
                    }
                    if let Some(slot) = x.get_mut(i) {
                        *slot = candidate;
                    }
                    let f = self.energy(&x);
                    nfev += 1;

                    if f < best_f {
                        best_f = f;
                        improved = true;
                        break;
                    }
                    if let Some(slot) = x.get_mut(i) {
                        *slot = original;
                    }
                }
            }

            if !improved {
                step *= 0.5;
            }
        }

        (x, best_f, nfev)
    }
}
