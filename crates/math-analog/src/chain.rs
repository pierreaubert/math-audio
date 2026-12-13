use std::f32::consts::TAU;

use crate::process::flush_denormal;

/// A first-order DC blocker used as a final safety stage for coloration.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DcBlocker {
    coefficient: f32,
    x_previous: f32,
    y_previous: f32,
}

impl DcBlocker {
    pub(crate) fn new(sample_rate: f32) -> Self {
        let coefficient = if sample_rate.is_finite() && sample_rate > 0.0 {
            (-TAU * 20.0 / sample_rate).exp()
        } else {
            0.0
        };
        Self {
            coefficient,
            x_previous: 0.0,
            y_previous: 0.0,
        }
    }

    #[inline]
    pub(crate) fn process(&mut self, input: f32) -> f32 {
        let output = input - self.x_previous + self.coefficient * self.y_previous;
        if output.is_finite() {
            self.x_previous = input;
            self.y_previous = flush_denormal(output);
            self.y_previous
        } else {
            self.x_previous = 0.0;
            self.y_previous = 0.0;
            0.0
        }
    }

    pub(crate) fn reset(&mut self) {
        self.x_previous = 0.0;
        self.y_previous = 0.0;
    }
}

/// A one-pole low-pass branch for generic Hammerstein models.
#[derive(Debug, Clone, Copy)]
pub(crate) struct OnePoleLowpass {
    coefficient: f32,
    state: f32,
}

impl OnePoleLowpass {
    pub(crate) fn new(cutoff_hz: f32, sample_rate: f32) -> Self {
        let coefficient = if !cutoff_hz.is_finite()
            || cutoff_hz <= 0.0
            || !sample_rate.is_finite()
            || sample_rate <= 0.0
        {
            0.0
        } else {
            (-TAU * cutoff_hz / sample_rate).exp()
        };
        Self {
            coefficient,
            state: 0.0,
        }
    }

    #[inline]
    pub(crate) fn process(&mut self, input: f32) -> f32 {
        let output = (1.0 - self.coefficient) * input + self.coefficient * self.state;
        if output.is_finite() {
            self.state = flush_denormal(output);
            self.state
        } else {
            self.state = 0.0;
            0.0
        }
    }

    pub(crate) fn reset(&mut self) {
        self.state = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_blocker_clears_invalid_history_before_returning() {
        let mut blocker = DcBlocker::new(48_000.0);
        blocker.y_previous = f32::MAX;
        blocker.coefficient = f32::MAX;
        assert_eq!(blocker.process(1.0), 0.0);
        assert!(blocker.process(0.0).is_finite());
        blocker.reset();
        assert_eq!(blocker.process(0.0), 0.0);
    }

    #[test]
    fn lowpass_clears_invalid_history_before_returning() {
        let mut filter = OnePoleLowpass::new(1_000.0, 48_000.0);
        filter.state = f32::MAX;
        filter.coefficient = f32::MAX;
        assert_eq!(filter.process(1.0), 0.0);
        assert_eq!(filter.process(0.0), 0.0);
    }

    #[test]
    fn dc_blocker_recovers_on_next_finite_sample_after_non_finite_input() {
        let mut blocker = DcBlocker::new(48_000.0);
        assert_eq!(blocker.process(f32::NAN), 0.0);
        assert_eq!(blocker.process(1.0), 1.0);
        assert_eq!(blocker.process(f32::INFINITY), 0.0);
        assert_eq!(blocker.process(0.5), 0.5);
    }

    #[test]
    fn chain_filters_handle_invalid_rates_and_dc_nyquist_regimes() {
        for bad_rate in [0.0, -48_000.0, f32::NAN, f32::INFINITY] {
            let mut dc = DcBlocker::new(bad_rate);
            assert!(dc.process(1.0).is_finite());
            let mut lp = OnePoleLowpass::new(1_000.0, bad_rate);
            assert!(lp.process(1.0).is_finite());
        }
        let mut nan_lp = OnePoleLowpass::new(f32::NAN, 48_000.0);
        assert_eq!(nan_lp.process(0.5), 0.5);

        let mut dc = DcBlocker::new(48_000.0);
        let mut out = 0.0;
        for _ in 0..8_192 {
            out = dc.process(1.0);
        }
        assert!(out.abs() < 1e-4, "DC blocker leaked DC: {out}");
        dc.reset();
        let mut fresh = DcBlocker::new(48_000.0);
        assert_eq!(dc.process(0.25), fresh.process(0.25));

        let mut lp = OnePoleLowpass::new(1_000.0, 48_000.0);
        let mut dc_lp = 0.0;
        for _ in 0..2_048 {
            dc_lp = lp.process(1.0);
        }
        assert!((dc_lp - 1.0).abs() < 1e-5, "LP DC gain: {dc_lp}");
        lp.reset();
        let mut nyq = 0.0;
        for i in 0..2_048 {
            let x = if i % 2 == 0 { 1.0 } else { -1.0 };
            nyq = lp.process(x);
        }
        let expected_nyq_mag = (1.0 - (-TAU * 1_000.0 / 48_000.0_f32).exp())
            / (1.0 + (-TAU * 1_000.0 / 48_000.0_f32).exp());
        assert!((nyq.abs() - expected_nyq_mag).abs() < 1e-4);
    }
}
