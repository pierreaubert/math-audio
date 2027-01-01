// ============================================================================
// Parameter Smoothing
// ============================================================================

/// Simple one-pole smoothing filter for control parameters to prevent zipper noise.
#[derive(Debug, Clone, Copy)]
pub struct Smoother {
    target: f32,
    current: f32,
    coeff: f32,
}

#[allow(dead_code)]
impl Smoother {
    /// Create a new smoother
    /// time_ms: Smoothing time constant (e.g., 10ms - 50ms)
    pub fn new(value: f32, time_ms: f32, sample_rate: impl Into<f64>) -> Self {
        let value = if value.is_finite() { value } else { 0.0 };
        let coeff = Self::calculate_coeff(time_ms, sample_rate.into());
        Self {
            target: value,
            current: value,
            coeff,
        }
    }

    fn calculate_coeff(time_ms: f32, sample_rate: f64) -> f32 {
        if !time_ms.is_finite() || time_ms <= 0.0 || !sample_rate.is_finite() || sample_rate <= 0.0
        {
            0.0
        } else {
            // Standard one-pole coeff: e^(-1 / (tau * fs))
            // time_ms is roughly time to reach ~63% of target
            (-1.0_f64 / (f64::from(time_ms) * 0.001 * sample_rate)).exp() as f32
        }
    }

    pub fn set_time(&mut self, time_ms: f32, sample_rate: impl Into<f64>) {
        self.coeff = Self::calculate_coeff(time_ms, sample_rate.into());
    }

    /// Set new target value. Non-finite targets are ignored to prevent state poisoning.
    pub fn set_target(&mut self, value: f32) {
        if !value.is_finite() {
            return;
        }
        self.target = value;
        // If smoothing is disabled (coeff = 0), jump immediately
        if self.coeff == 0.0 {
            self.current = value;
        }
    }

    /// Process N sample steps at once (updates current value)
    #[inline]
    pub fn next_n(&mut self, n: usize) -> f32 {
        // Iterate the single-step recurrence so the result is independent
        // of how callers partition a stream into blocks: `next_n(a)` then
        // `next_n(b)` must equal `next_n(a + b)` bit-for-bit. The closed
        // form `target + coeff^n * delta` breaks that because the stored
        // f32 `current` rounds at every call boundary, so two hosts driving
        // the same plugin with different block sizes drifted apart.
        // Skipping to the target as soon as it is reached keeps large
        // step counts (e.g. meter fast-forward) cheap.
        for _ in 0..n {
            if self.current == self.target {
                break;
            }
            self.advance();
        }
        self.current
    }

    /// Process one sample step (updates current value)
    #[inline]
    pub fn advance(&mut self) -> f32 {
        let delta = f64::from(self.current) - f64::from(self.target);
        if self.coeff == 0.0 || delta.abs() < 1e-5 {
            self.current = self.target;
        } else {
            let next = (f64::from(self.target) + f64::from(self.coeff) * delta) as f32;
            // Stall guard: below one f32 ulp of progress per step the
            // rounded step can equal `current` while delta still exceeds
            // the 1e-5 snap threshold (large-magnitude values such as dB
            // thresholds near -18) — snap instead of stalling forever short
            // of the target.
            self.current = if next == self.current {
                self.target
            } else {
                next
            };
        }
        self.current
    }

    /// Get current smoothed value
    #[inline]
    pub fn current(&self) -> f32 {
        self.current
    }

    /// Get target value
    #[inline]
    pub fn target(&self) -> f32 {
        self.target
    }

    /// Get the one-pole coefficient
    #[inline]
    pub fn coeff(&self) -> f32 {
        self.coeff
    }

    /// Process one sample step (updates current value) - per-sample smoothing
    /// Returns the smoothed value for this sample
    #[inline]
    pub fn process_sample(&mut self, sample: f32) -> f32 {
        // Apply smoothing to parameter changes, then process input with smoothed gain
        // This gives smooth parameter transitions AND smooth gain application
        if (self.current - self.target).abs() < 1e-5 {
            self.current = self.target;
        } else {
            self.current = self.target + self.coeff * (self.current - self.target);
        }
        sample * self.current
    }

    /// Reset to value immediately
    pub fn reset(&mut self, value: f32) {
        let value = if value.is_finite() { value } else { 0.0 };
        self.target = value;
        self.current = value;
    }
}

/// Linear smoother for control parameters.
/// Changes the value by a constant amount per sample.
#[derive(Debug, Clone, Copy)]
pub struct LinearSmoother {
    target: f32,
    current: f32,
    step: f32,
    sample_rate: f64,
    time_ms: f32,
}

impl LinearSmoother {
    pub fn new(value: f32, time_ms: f32, sample_rate: impl Into<f64>) -> Self {
        let value = if value.is_finite() { value } else { 0.0 };
        Self {
            target: value,
            current: value,
            step: 0.0,
            sample_rate: sample_rate.into(),
            time_ms,
        }
    }

    pub fn set_target(&mut self, value: f32) {
        if !value.is_finite() {
            return;
        }
        self.target = value;
        if !self.time_ms.is_finite()
            || self.time_ms <= 0.0
            || !self.sample_rate.is_finite()
            || self.sample_rate <= 0.0
        {
            self.current = value;
            self.step = 0.0;
        } else {
            let samples = (f64::from(self.time_ms) * 0.001 * self.sample_rate).max(1.0);
            let delta = f64::from(self.target) - f64::from(self.current);
            let step = (delta / samples) as f32;
            if step.is_finite() {
                self.step = step;
            } else {
                self.current = value;
                self.step = 0.0;
            }
        }
    }

    #[inline]
    pub fn advance(&mut self) -> f32 {
        self.next_n(1)
    }

    #[inline]
    pub fn next_n(&mut self, n: usize) -> f32 {
        if n == 0 {
            return self.current;
        }
        let total_step = f64::from(self.step) * (n as f64);
        let remaining = (f64::from(self.target) - f64::from(self.current)).abs();
        if !total_step.is_finite() || remaining <= total_step.abs() {
            self.current = self.target;
            self.step = 0.0;
        } else {
            let next = (f64::from(self.current) + total_step) as f32;
            self.current = if next.is_finite() { next } else { self.target };
        }
        self.current
    }

    #[allow(dead_code)]
    pub fn reset(&mut self, value: f32) {
        let value = if value.is_finite() { value } else { 0.0 };
        self.target = value;
        self.current = value;
        self.step = 0.0;
    }

    #[allow(dead_code)]
    pub fn current(&self) -> f32 {
        self.current
    }

    pub fn target(&self) -> f32 {
        self.target
    }
}

/// Logarithmic smoother for frequency or dB parameters.
/// Changes the value by a constant ratio per sample.
#[derive(Debug, Clone, Copy)]
pub struct LogSmoother {
    target: f32,
    current: f32,
    ratio: f32,
    sample_rate: f64,
    time_ms: f32,
}

impl LogSmoother {
    pub fn new(value: f32, time_ms: f32, sample_rate: impl Into<f64>) -> Self {
        let value = if value.is_finite() {
            value.max(1e-7)
        } else {
            1e-7
        };
        Self {
            target: value,
            current: value,
            ratio: 1.0,
            sample_rate: sample_rate.into(),
            time_ms,
        }
    }

    pub fn set_target(&mut self, value: f32) {
        if !value.is_finite() {
            return;
        }
        self.target = value.max(1e-7);
        if !self.time_ms.is_finite()
            || self.time_ms <= 0.0
            || !self.sample_rate.is_finite()
            || self.sample_rate <= 0.0
        {
            self.current = self.target;
            self.ratio = 1.0;
        } else {
            let samples = (f64::from(self.time_ms) * 0.001 * self.sample_rate).max(1.0);
            // target = current * ratio^samples  => ratio = (target/current)^(1/samples)
            let span = f64::from(self.target) / f64::from(self.current);
            let r = span.powf(1.0 / samples);
            if r.is_finite() && r > 0.0 {
                self.ratio = r as f32;
            } else {
                self.current = self.target;
                self.ratio = 1.0;
            }
        }
    }

    #[inline]
    pub fn advance(&mut self) -> f32 {
        self.next_n(1)
    }

    #[inline]
    pub fn next_n(&mut self, n: usize) -> f32 {
        if self.ratio == 1.0 || n == 0 {
            return self.current;
        }

        let new_log = f64::from(self.current).ln() + f64::from(self.ratio).ln() * (n as f64);
        let lo = f64::from(self.current.min(self.target)).max(1e-7);
        let hi = f64::from(self.current.max(self.target));
        let candidate = new_log.exp();

        // Check if we passed the target or overflowed f64 exp
        if !candidate.is_finite()
            || (self.ratio > 1.0 && candidate >= f64::from(self.target))
            || (self.ratio < 1.0 && candidate <= f64::from(self.target))
        {
            self.current = self.target;
            self.ratio = 1.0;
        } else {
            self.current = candidate.clamp(lo, hi) as f32;
        }

        self.current
    }

    #[allow(dead_code)]
    pub fn reset(&mut self, value: f32) {
        let value = if value.is_finite() {
            value.max(1e-7)
        } else {
            1e-7
        };
        self.target = value;
        self.current = self.target;
        self.ratio = 1.0;
    }

    #[allow(dead_code)]
    pub fn current(&self) -> f32 {
        self.current
    }

    pub fn target(&self) -> f32 {
        self.target
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_rates_track_the_previous_f32_coefficient_formula() {
        for rate in [1_000_u32, 48_000, 192_000] {
            for time_ms in [0.1_f32, 10.0, 1_000.0] {
                let old_coeff = (-1.0_f32 / (time_ms * 0.001 * rate as f32)).exp();
                let new_coeff = Smoother::calculate_coeff(time_ms, f64::from(rate));
                // Both values are f32 coefficients. The new calculation carries
                // the rate in f64 but keeps the previous one-pole response.
                assert!((new_coeff - old_coeff).abs() <= 2.0 * f32::EPSILON);
            }
        }
    }

    #[test]
    fn fractional_rate_changes_the_smoothing_response() {
        let integral = Smoother::calculate_coeff(1.0, 1_000.0);
        let fractional = Smoother::calculate_coeff(1.0, 1_000.25);
        assert!(fractional > integral);
        assert!((fractional - integral) > 1e-5);
    }

    #[test]
    fn test_exponential_smoother() {
        let mut s = Smoother::new(0.0, 10.0, 1000); // 10ms at 1kHz = 10 samples
        s.set_target(1.0);

        let first = s.advance();
        assert!(first > 0.0 && first < 1.0);

        for _ in 0..100 {
            s.advance();
        }
        assert!((s.current() - 1.0).abs() < 1e-4);
    }

    #[test]
    fn test_linear_smoother() {
        let mut s = LinearSmoother::new(0.0, 10.0, 1000); // 10 samples
        s.set_target(1.0);

        assert!((s.advance() - 0.1).abs() < 1e-6);
        assert!((s.advance() - 0.2).abs() < 1e-6);

        for _ in 0..7 {
            s.advance();
        }
        assert!((s.advance() - 1.0).abs() < 1e-6);
        assert!((s.advance() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn linear_smoother_uses_fractional_rate_for_elapsed_frames() {
        let mut smoother = LinearSmoother::new(0.0, 1_000.0, 1_234.567_8);
        smoother.set_target(1.0);
        let first = smoother.advance();
        let expected = (1.0 / 1_234.567_8_f64) as f32;
        assert!((first - expected).abs() <= f32::EPSILON);
        let truncated_rate = (1.0 / 1_234.0_f64) as f32;
        assert_ne!(first, truncated_rate);
    }

    #[test]
    fn test_log_smoother() {
        let mut s = LogSmoother::new(100.0, 10.0, 1000); // 10 samples
        s.set_target(1000.0);

        let first = s.advance();
        // 100 * (1000/100)^(1/10) = 100 * 10^0.1 approx 125.89
        assert!((first - 125.89).abs() < 0.1);

        for _ in 0..8 {
            s.advance();
        }
        assert!((s.advance() - 1000.0).abs() < 1e-3);
        assert!((s.advance() - 1000.0).abs() < 1e-6);
    }

    #[test]
    fn log_smoother_uses_fractional_rate_for_elapsed_frames() {
        let mut smoother = LogSmoother::new(1.0, 1_000.0, 1_234.567_8);
        smoother.set_target(2.0);
        let first = smoother.advance();
        let expected = (2.0_f64.powf(1.0 / 1_234.567_8)) as f32;
        assert!((first - expected).abs() <= 2.0 * f32::EPSILON);
        let truncated_rate = (2.0_f64.powf(1.0 / 1_234.0)) as f32;
        assert_ne!(first, truncated_rate);
    }

    #[test]
    fn test_log_smoother_large_block_stays_finite() {
        let mut s = LogSmoother::new(1e-7, 20.0, 48000);
        s.set_target(1e6);

        let value = s.next_n(4096);
        assert!(
            value.is_finite(),
            "large-block log smoothing must not overflow to inf"
        );
        assert!(
            value <= 1e6,
            "large-block log smoothing should clamp at target range, got {value}"
        );
    }

    #[test]
    fn test_smoother_sample_rate_zero_no_panic() {
        // sample_rate=0 should produce coeff=0 (instant jump, no smoothing)
        let mut s = Smoother::new(1.0, 50.0, 0);
        assert_eq!(s.current(), 1.0);
        s.set_target(2.0);
        // With coeff=0, set_target jumps immediately
        assert_eq!(s.current(), 2.0);
        // advance should also be stable
        let val = s.advance();
        assert_eq!(val, 2.0);
        assert!(!val.is_nan());
        assert!(!val.is_infinite());
    }

    #[test]
    fn test_smoother_set_time_sample_rate_zero() {
        let mut s = Smoother::new(1.0, 10.0, 48000);
        s.set_time(10.0, 0);
        s.set_target(5.0);
        // coeff=0 → instant jump
        assert_eq!(s.current(), 5.0);
    }

    #[test]
    fn test_smoother_next_n_is_partition_invariant() {
        // Regression: the closed-form `target + coeff^n * delta` rounded
        // the stored f32 current at every call boundary, so driving the
        // same smoother with different block partitions (two hosts with
        // different block sizes) produced different trajectories and broke
        // bit-exact host-vs-native plugin comparisons while a parameter
        // was still gliding.
        for (start, target, time_ms) in [(1.0f32, 8.0f32, 25.0f32), (-12.0, -18.0, 5.0)] {
            let mut whole = Smoother::new(start, time_ms, 44100);
            whole.set_target(target);
            let whole_value = whole.next_n(4099);

            let mut partitioned = Smoother::new(start, time_ms, 44100);
            partitioned.set_target(target);
            let mut remaining = 4099usize;
            let mut chunks = [16usize, 15, 1, 248, 3].iter().cycle();
            while remaining > 0 {
                let step = (*chunks.next().unwrap()).min(remaining);
                partitioned.next_n(step);
                remaining -= step;
            }
            assert_eq!(
                partitioned.current().to_bits(),
                whole_value.to_bits(),
                "partitioned next_n must equal one-shot next_n for {start} -> {target}"
            );
        }
    }

    #[test]
    fn test_smoother_reaches_large_magnitude_target_exactly() {
        // Regression: at dB-scale magnitudes the per-step progress
        // (1 - coeff) * delta falls below one f32 ulp of `current` while
        // delta is still above the 1e-5 snap threshold, so the rounded
        // step repeated `current` forever (observed stall at -17.999771
        // for a -12 -> -18 dB step, leaving a limiter ceiling 3.3e-6 high).
        let mut s = Smoother::new(-12.0, 5.0, 48000);
        s.set_target(-18.0);
        for _ in 0..48_000 {
            s.advance();
        }
        assert_eq!(s.current(), -18.0);
    }
}
