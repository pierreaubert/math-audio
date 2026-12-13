use super::adaptive_config::AdaptiveConfig;
use rand::{Rng, RngExt};

/// Structures for tracking adaptive parameters
#[derive(Debug, Clone)]
pub(super) struct AdaptiveState {
    /// Current F_m parameter for Cauchy distribution (mutation)
    pub(super) f_m: f64,
    /// Current CR_m parameter for Gaussian distribution (crossover)
    pub(super) cr_m: f64,
    /// Successful F values from this generation
    pub(super) successful_f: Vec<f64>,
    /// Successful CR values from this generation
    pub(super) successful_cr: Vec<f64>,
    /// Current linearly decreasing weight for adaptive mutation
    pub(super) current_w: f64,
}

impl AdaptiveState {
    pub(super) fn new(config: &AdaptiveConfig) -> Self {
        Self {
            f_m: config.f_m,
            cr_m: config.cr_m,
            successful_f: Vec::new(),
            successful_cr: Vec::new(),
            current_w: config.w_max, // Start with maximum weight
        }
    }

    /// Update adaptive parameters based on successful trials
    pub(super) fn update(&mut self, config: &AdaptiveConfig, iter: usize, max_iter: usize) {
        // Update linearly decreasing weight (Equation 19 from the paper)
        let iter_ratio = if max_iter == 0 {
            1.0
        } else {
            (iter as f64 / max_iter as f64).clamp(0.0, 1.0)
        };
        if config.w_max.is_finite() && config.w_min.is_finite() {
            self.current_w = config.w_max - (config.w_max - config.w_min) * iter_ratio;
        }

        // Update F_m using Lehmer mean of successful F values
        if !self.successful_f.is_empty() {
            let mean_f = self.compute_lehmer_mean(&self.successful_f);
            if mean_f.is_finite() && config.w_f.is_finite() && self.f_m.is_finite() {
                self.f_m = ((1.0 - config.w_f) * self.f_m + config.w_f * mean_f).clamp(0.2, 1.2);
            }
        }

        // Update CR_m using arithmetic mean of successful CR values
        if !self.successful_cr.is_empty() {
            let mean_cr = self.compute_arithmetic_mean(&self.successful_cr);
            if mean_cr.is_finite() && config.w_cr.is_finite() && self.cr_m.is_finite() {
                self.cr_m =
                    ((1.0 - config.w_cr) * self.cr_m + config.w_cr * mean_cr).clamp(0.1, 0.9);
            }
        }

        // Clear successful values for next generation
        self.successful_f.clear();
        self.successful_cr.clear();
    }

    /// Compute Lehmer mean for successful F values (p=2)
    pub(super) fn compute_lehmer_mean(&self, values: &[f64]) -> f64 {
        if values.is_empty() || values.iter().any(|x| !x.is_finite()) {
            return 0.5; // Default fallback
        }

        let scale = values.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        if scale == 0.0 {
            return 0.5; // Fallback if all zeros
        }

        if (1e-100..=1e100).contains(&scale) {
            let sum_sq: f64 = values.iter().map(|&x| x * x).sum();
            let sum: f64 = values.iter().sum();

            if sum > 0.0 && sum_sq.is_finite() && sum.is_finite() {
                sum_sq / sum
            } else {
                0.5
            }
        } else {
            let sum_sq_norm: f64 = values
                .iter()
                .map(|&x| {
                    let s = x / scale;
                    s * s
                })
                .sum();
            let sum_norm: f64 = values.iter().map(|&x| x / scale).sum();

            if sum_norm > 0.0 && sum_sq_norm.is_finite() && sum_norm.is_finite() {
                let res = scale * (sum_sq_norm / sum_norm);
                if res.is_finite() { res } else { 0.5 }
            } else {
                0.5
            }
        }
    }

    /// Compute arithmetic mean for successful CR values
    pub(super) fn compute_arithmetic_mean(&self, values: &[f64]) -> f64 {
        if values.is_empty() || values.iter().any(|x| !x.is_finite()) {
            return 0.5; // Default fallback
        }
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        if mean.is_finite() { mean } else { 0.5 }
    }

    /// Record successful parameter values
    pub(super) fn record_success(&mut self, f_val: f64, cr_val: f64) {
        self.successful_f.push(f_val);
        self.successful_cr.push(cr_val);
    }

    /// Sample adaptive F parameter using Cauchy distribution (heavy tails).
    /// JADE/SHADE literature uses Cauchy for F and Normal for CR.
    pub(super) fn sample_f<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        let u = rng.random::<f64>().clamp(1e-10, 1.0 - 1e-10);
        let cauchy = (std::f64::consts::PI * (u - 0.5)).tan();
        let sample = self.f_m + 0.1 * cauchy;

        sample.clamp(0.1, 1.5)
    }

    /// Sample adaptive CR parameter using conservative Gaussian distribution
    pub(super) fn sample_cr<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        let u1: f64 = rng.random::<f64>().max(1e-15);
        let u2: f64 = rng.random::<f64>();

        let normal = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        let sample = self.cr_m + 0.05 * normal;

        sample.clamp(0.1, 0.9)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn lehmer_mean_matches_closed_form_and_extreme_scales() {
        let state = AdaptiveState::new(&AdaptiveConfig::default());
        // Exact order-2 Lehmer mean: (0.2^2 + 0.5^2 + 0.8^2) / (0.2 + 0.5 + 0.8) = 0.93 / 1.5 = 0.62
        let m = state.compute_lehmer_mean(&[0.2, 0.5, 0.8]);
        assert!((m - 0.62).abs() < 1e-14);

        // Extreme tiny scale (would underflow x^2 to 0.0 without rescaling)
        let tiny = state.compute_lehmer_mean(&[1e-200, 2e-200]);
        assert!((tiny - 5e-200 / 3.0).abs() / (5e-200 / 3.0) < 1e-12);

        // Extreme huge scale (would overflow x^2 to Inf without rescaling)
        let huge = state.compute_lehmer_mean(&[1e200, 2e200]);
        assert!((huge - 5e200 / 3.0).abs() / (5e200 / 3.0) < 1e-12);

        // Non-finite and zero-sum fallbacks
        assert_eq!(state.compute_lehmer_mean(&[]), 0.5);
        assert_eq!(state.compute_lehmer_mean(&[0.0, 0.0]), 0.5);
        assert_eq!(state.compute_lehmer_mean(&[0.5, f64::NAN]), 0.5);
        assert_eq!(state.compute_lehmer_mean(&[0.5, f64::INFINITY]), 0.5);
    }

    #[test]
    fn update_handles_zero_improvement_zero_max_iter_and_nan() {
        let cfg = AdaptiveConfig::default();
        let mut state = AdaptiveState::new(&cfg);
        let init_fm = state.f_m;
        let init_crm = state.cr_m;

        // Zero-improvement update preserves f_m and cr_m, updates current_w linearly
        state.update(&cfg, 5, 10);
        assert_eq!(state.f_m, init_fm);
        assert_eq!(state.cr_m, init_crm);
        assert!((state.current_w - 0.5).abs() < 1e-14);

        // max_iter == 0 and iter > max_iter must keep current_w finite in [w_min, w_max]
        state.update(&cfg, 0, 0);
        assert!(state.current_w.is_finite());
        assert!((state.current_w - cfg.w_min).abs() < 1e-15);

        state.update(&cfg, 25, 10);
        assert!((state.current_w - cfg.w_min).abs() < 1e-15);

        // Non-finite recorded values must not poison f_m or cr_m
        state.record_success(f64::INFINITY, f64::NAN);
        state.update(&cfg, 2, 10);
        assert!(state.f_m.is_finite() && (0.2..=1.2).contains(&state.f_m));
        assert!(state.cr_m.is_finite() && (0.1..=0.9).contains(&state.cr_m));
        assert!(state.successful_f.is_empty());
        assert!(state.successful_cr.is_empty());
    }

    #[test]
    fn sample_f_and_cr_stay_in_documented_bounds() {
        let cfg = AdaptiveConfig::default();
        let state = AdaptiveState::new(&cfg);
        let mut rng = StdRng::seed_from_u64(99);
        for _ in 0..500 {
            let f = state.sample_f(&mut rng);
            let cr = state.sample_cr(&mut rng);
            assert!((0.1..=1.5).contains(&f), "f out of bounds: {f}");
            assert!((0.1..=0.9).contains(&cr), "cr out of bounds: {cr}");
        }
    }
}
