use rand::{Rng, RngExt};

/// Mutation setting: either a fixed factor, a uniform range (dithering), or adaptive.
#[derive(Debug, Clone, Copy)]
pub enum Mutation {
    /// Fixed mutation factor F in [0, 2).
    Factor(f64),
    /// Dithering range [min, max) with 0 <= min < max <= 2.
    Range {
        /// Minimum mutation factor.
        min: f64,
        /// Maximum mutation factor.
        max: f64,
    },
    /// Adaptive mutation factor using Cauchy distribution.
    Adaptive {
        /// Initial mutation factor before adaptation.
        initial_f: f64,
    },
}

impl Default for Mutation {
    fn default() -> Self {
        Mutation::Range { min: 0.0, max: 2.0 }
    }
}

impl Mutation {
    pub(super) fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        match *self {
            Mutation::Factor(f) => f,
            Mutation::Range { min, max } => {
                if min < max {
                    rng.random_range(min..max)
                } else {
                    min
                }
            }
            Mutation::Adaptive { initial_f } => initial_f, // Will be overridden by adaptive logic
        }
    }

    /// Sample from Cauchy distribution for adaptive mutation (F parameter)
    #[allow(dead_code)]
    pub(super) fn sample_cauchy<R: Rng + ?Sized>(&self, f_m: f64, scale: f64, rng: &mut R) -> f64 {
        if scale <= 0.0 {
            return f_m.clamp(0.0, 2.0);
        }
        let u = rng.random::<f64>().clamp(1e-10, 1.0 - 1e-10);
        let cauchy = (std::f64::consts::PI * (u - 0.5)).tan();
        (f_m + scale * cauchy).clamp(0.0, 2.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn sample_covers_all_variants_and_equal_range() {
        let mut rng = StdRng::seed_from_u64(12);
        assert_eq!(Mutation::Factor(0.5).sample(&mut rng), 0.5);
        assert_eq!(Mutation::Adaptive { initial_f: 0.9 }.sample(&mut rng), 0.9);
        assert_eq!(Mutation::Range { min: 0.7, max: 0.7 }.sample(&mut rng), 0.7);
        let def = Mutation::default();
        for _ in 0..50 {
            let v = def.sample(&mut rng);
            assert!((0.0..2.0).contains(&v));
        }
    }

    #[test]
    fn sample_cauchy_respects_scale_and_bounds() {
        let mut rng = StdRng::seed_from_u64(42);
        let m = Mutation::Adaptive { initial_f: 0.5 };
        assert_eq!(m.sample_cauchy(0.5, 0.0, &mut rng), 0.5);

        let mut extreme = 0usize;
        for _ in 0..500 {
            let v = m.sample_cauchy(0.5, 0.1, &mut rng);
            assert!((0.0..=2.0).contains(&v));
            if !(0.4..=0.6).contains(&v) {
                extreme += 1;
            }
        }
        assert!(
            extreme > 100,
            "Cauchy tails expected >100 outside [0.4, 0.6], got {extreme}"
        );
    }
}
