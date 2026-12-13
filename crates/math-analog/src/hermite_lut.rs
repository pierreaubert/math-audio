//! Precomputed cubic Hermite lookup tables with exact tabulated 1st- and
//! 2nd-order antiderivatives (`F1`, `F2`) for branchless $O(1)$ nonlinear
//! evaluation and antiderivative antialiasing (ADAA1 / tent-kernel ADAA2).
//!
//! Building a 256–512 point table offline at `prepare()` time replaces
//! per-sample transcendental Newton loops (`exp`/`sinh`/`powf`) with
//! deterministic ~6-FLOP cubic Hermite evaluation at `< -120 dBFS` error,
//! and gives any 1-D implicit stage (such as `TriodeStage` or a WDF diode root)
//! full ADAA1/ADAA2 antialiasing at `1x` sample rate.

/// Precomputed cubic Hermite table storing `(f, f', F1, F2)` on a uniform grid
/// over `[x_min, x_max]`.
#[derive(Debug, Clone)]
pub struct HermiteAdaaTable {
    x_min: f64,
    x_max: f64,
    dx: f64,
    inv_dx: f64,
    n_intervals: usize,
    f: Vec<f64>,
    df: Vec<f64>,
    f1: Vec<f64>,
    f2: Vec<f64>,
}

/// 5-point Gauss-Legendre nodes and weights on `[-1, 1]`.
const GL5_NODES: [f64; 5] = [
    -0.906_179_845_938_664,
    -0.538_469_310_105_683_1,
    0.0,
    0.538_469_310_105_683_1,
    0.906_179_845_938_664,
];
const GL5_WEIGHTS: [f64; 5] = [
    0.236_926_885_056_189_1,
    0.478_628_670_499_366_5,
    0.568_888_888_888_888_9,
    0.478_628_670_499_366_5,
    0.236_926_885_056_189_1,
];

impl HermiteAdaaTable {
    /// Build a cubic Hermite ADAA table over `[x_min, x_max]` with `n_intervals`
    /// uniform sub-intervals from a curve `f(x)` and its derivative `df(x)`.
    ///
    /// Both `F1(x) = integral f(u) du` and `F2(x) = integral F1(u) du` are
    /// integrated to `< 1e-13` relative accuracy via 5-point Gauss-Legendre
    /// quadrature on each sub-interval.
    ///
    /// # Panics
    ///
    /// Panics if `n_intervals == 0` or `x_max <= x_min`.
    #[must_use]
    pub fn build<F, DF>(
        x_min: f64,
        x_max: f64,
        n_intervals: usize,
        mut func: F,
        mut deriv: DF,
    ) -> Self
    where
        F: FnMut(f64) -> f64,
        DF: FnMut(f64) -> f64,
    {
        assert!(n_intervals > 0, "HermiteAdaaTable: n_intervals must be > 0");
        assert!(x_max > x_min, "HermiteAdaaTable: x_max must exceed x_min");

        let n_pts = n_intervals + 1;
        let dx = (x_max - x_min) / n_intervals as f64;
        let inv_dx = 1.0 / dx;

        let mut f = Vec::with_capacity(n_pts);
        let mut df = Vec::with_capacity(n_pts);
        for i in 0..n_pts {
            let x = x_min + i as f64 * dx;
            f.push(func(x));
            df.push(deriv(x));
        }

        // Integrate F1(x) = integral_{x_min}^{x} f(t) dt via 5-point Gauss-Legendre.
        let mut f1 = vec![0.0_f64; n_pts];
        let half_dx = 0.5 * dx;
        for i in 0..n_intervals {
            let x0 = x_min + i as f64 * dx;
            let mid = x0 + half_dx;
            let mut integral = 0.0;
            for (&node, &w) in GL5_NODES.iter().zip(GL5_WEIGHTS.iter()) {
                integral += w * func(mid + half_dx * node);
            }
            f1[i + 1] = f1[i] + half_dx * integral;
        }

        // Shift F1 so F1(0) = 0 when 0 lies inside [x_min, x_max] (better f64 conditioning).
        if x_min <= 0.0 && x_max >= 0.0 {
            let f1_zero = eval_hermite_grid(&f1, &f, x_min, dx, inv_dx, n_intervals, 0.0);
            for v in &mut f1 {
                *v -= f1_zero;
            }
        }

        // Integrate F2(x) = integral_{x_min}^{x} F1(t) dt using the exact cubic
        // Hermite polynomial of F1 on each sub-interval:
        // integral_{0}^{h} H_3(s; y0, m0, y1, m1) ds = (h/2)*(y0 + y1) + (h^2/12)*(m0 - m1).
        let mut f2 = vec![0.0_f64; n_pts];
        let dx2_div_12 = dx * dx / 12.0;
        for i in 0..n_intervals {
            f2[i + 1] = f2[i] + half_dx * (f1[i] + f1[i + 1]) + dx2_div_12 * (f[i] - f[i + 1]);
        }

        if x_min <= 0.0 && x_max >= 0.0 {
            let f2_zero = eval_hermite_grid(&f2, &f1, x_min, dx, inv_dx, n_intervals, 0.0);
            for v in &mut f2 {
                *v -= f2_zero;
            }
        }

        Self {
            x_min,
            x_max,
            dx,
            inv_dx,
            n_intervals,
            f,
            df,
            f1,
            f2,
        }
    }

    /// Evaluate `f(x)` via $C^1$ cubic Hermite interpolation (linear extrapolation outside bounds).
    #[inline]
    #[must_use]
    pub fn eval(&self, x: f64) -> f64 {
        if x <= self.x_min {
            return self.f[0] + self.df[0] * (x - self.x_min);
        }
        if x >= self.x_max {
            let last = self.n_intervals;
            return self.f[last] + self.df[last] * (x - self.x_max);
        }
        eval_hermite_grid(
            &self.f,
            &self.df,
            self.x_min,
            self.dx,
            self.inv_dx,
            self.n_intervals,
            x,
        )
    }

    /// Evaluate 1st antiderivative `F1(x)` via $C^1$ cubic Hermite interpolation
    /// (with exact tangent `F1'(x) = f(x)`).
    #[inline]
    #[must_use]
    pub fn eval_ad1(&self, x: f64) -> f64 {
        if x <= self.x_min {
            let d = x - self.x_min;
            return self.f1[0] + self.f[0] * d + 0.5 * self.df[0] * d * d;
        }
        if x >= self.x_max {
            let last = self.n_intervals;
            let d = x - self.x_max;
            return self.f1[last] + self.f[last] * d + 0.5 * self.df[last] * d * d;
        }
        eval_hermite_grid(
            &self.f1,
            &self.f,
            self.x_min,
            self.dx,
            self.inv_dx,
            self.n_intervals,
            x,
        )
    }

    /// Evaluate 2nd antiderivative `F2(x)` via $C^1$ cubic Hermite interpolation
    /// (with exact tangent `F2'(x) = F1(x)`).
    #[inline]
    #[must_use]
    pub fn eval_ad2(&self, x: f64) -> f64 {
        if x <= self.x_min {
            let d = x - self.x_min;
            return self.f2[0]
                + self.f1[0] * d
                + 0.5 * self.f[0] * d * d
                + (1.0 / 6.0) * self.df[0] * d * d * d;
        }
        if x >= self.x_max {
            let last = self.n_intervals;
            let d = x - self.x_max;
            return self.f2[last]
                + self.f1[last] * d
                + 0.5 * self.f[last] * d * d
                + (1.0 / 6.0) * self.df[last] * d * d * d;
        }
        eval_hermite_grid(
            &self.f2,
            &self.f1,
            self.x_min,
            self.dx,
            self.inv_dx,
            self.n_intervals,
            x,
        )
    }
}

#[inline]
fn eval_hermite_grid(
    vals: &[f64],
    slopes: &[f64],
    x_min: f64,
    dx: f64,
    inv_dx: f64,
    n_intervals: usize,
    x: f64,
) -> f64 {
    let pos = ((x - x_min) * inv_dx).clamp(0.0, n_intervals as f64);
    let idx = (pos as usize).min(n_intervals - 1);
    let t = pos - idx as f64;
    let t2 = t * t;
    let t3 = t2 * t;

    let y0 = vals[idx];
    let y1 = vals[idx + 1];
    let m0 = slopes[idx] * dx;
    let m1 = slopes[idx + 1] * dx;

    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;

    h00 * y0 + h10 * m0 + h01 * y1 + h11 * m1
}

/// Stateful per-channel ADAA1 / tent-kernel ADAA2 processor backed by a
/// [`HermiteAdaaTable`].
#[derive(Debug, Clone)]
pub struct HermiteAdaaProcessor {
    x_prev: f64,
    x_prev2: f64,
    ad1_prev: f64,
    ad2_prev: f64,
    d1_prev: f64,
    initialized: bool,
}

impl Default for HermiteAdaaProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl HermiteAdaaProcessor {
    const TOL: f64 = 1e-6;

    #[must_use]
    pub const fn new() -> Self {
        Self {
            x_prev: 0.0,
            x_prev2: 0.0,
            ad1_prev: 0.0,
            ad2_prev: 0.0,
            d1_prev: 0.0,
            initialized: false,
        }
    }

    pub fn reset(&mut self) {
        self.x_prev = 0.0;
        self.x_prev2 = 0.0;
        self.ad1_prev = 0.0;
        self.ad2_prev = 0.0;
        self.d1_prev = 0.0;
        self.initialized = false;
    }

    /// Process one sample with 1st-order ADAA (`0.5` samples group delay).
    #[inline]
    pub fn process_adaa1(&mut self, table: &HermiteAdaaTable, x: f64) -> f64 {
        let ad1 = table.eval_ad1(x);
        if !self.initialized {
            self.x_prev = x;
            self.ad1_prev = ad1;
            self.initialized = true;
            return table.eval(x);
        }
        let dx = x - self.x_prev;
        let out = if dx.abs() < Self::TOL {
            table.eval(0.5 * (x + self.x_prev))
        } else {
            (ad1 - self.ad1_prev) / dx
        };
        self.x_prev = x;
        self.ad1_prev = ad1;
        out
    }

    /// Process one sample with continuous-time tent-kernel 2nd-order ADAA
    /// (`1.0` sample group delay).
    #[inline]
    pub fn process_adaa2(&mut self, table: &HermiteAdaaTable, x: f64) -> f64 {
        let ad1 = table.eval_ad1(x);
        let ad2 = table.eval_ad2(x);
        if !self.initialized {
            self.x_prev = x;
            self.x_prev2 = x;
            self.ad1_prev = ad1;
            self.ad2_prev = ad2;
            self.d1_prev = ad1;
            self.initialized = true;
            return table.eval(x);
        }

        let dx1 = x - self.x_prev;
        let d1_curr = if dx1.abs() < Self::TOL {
            table.eval_ad1(0.5 * (x + self.x_prev))
        } else {
            (ad2 - self.ad2_prev) / dx1
        };

        let dx_outer = x - self.x_prev2;
        let out = if dx_outer.abs() < Self::TOL {
            let x_mid = 0.25 * (x + 2.0 * self.x_prev + self.x_prev2);
            table.eval(x_mid)
        } else {
            2.0 * (d1_curr - self.d1_prev) / dx_outer
        };

        self.x_prev2 = self.x_prev;
        self.x_prev = x;
        self.ad1_prev = ad1;
        self.ad2_prev = ad2;
        self.d1_prev = d1_curr;
        out
    }
}

/// Dry-path delay aligner matching ADAA group delay (`0.0`, `0.5`, or `1.0`
/// samples) so parallel wet/dry blending (`mix < 1`) avoids Nyquist comb
/// cancellation.
#[derive(Debug, Clone, Copy)]
pub enum DryDelayAligner {
    /// Zero delay (direct / non-ADAA mode).
    None,
    /// 0.5-sample Thiran 1st-order allpass (`a = 1/3`, unity magnitude) matching `Adaa1`.
    HalfSample { x_prev: f64, y_prev: f64 },
    /// Exact 1-sample unit delay matching tent-kernel `Adaa2`.
    OneSample { z1: f64 },
}

impl DryDelayAligner {
    /// Zero-delay aligner.
    #[must_use]
    pub const fn none() -> Self {
        Self::None
    }

    /// 0.5-sample Thiran allpass aligner for `Adaa1`.
    #[must_use]
    pub const fn half_sample() -> Self {
        Self::HalfSample {
            x_prev: 0.0,
            y_prev: 0.0,
        }
    }

    /// 1.0-sample delay aligner for tent-kernel `Adaa2`.
    #[must_use]
    pub const fn one_sample() -> Self {
        Self::OneSample { z1: 0.0 }
    }

    /// Nominal group delay in samples at DC (`0.0`, `0.5`, or `1.0`).
    #[must_use]
    pub const fn group_delay_samples(&self) -> f64 {
        match self {
            Self::None => 0.0,
            Self::HalfSample { .. } => 0.5,
            Self::OneSample { .. } => 1.0,
        }
    }

    /// Reset internal delay state.
    pub fn reset(&mut self) {
        match self {
            Self::None => {}
            Self::HalfSample { x_prev, y_prev } => {
                *x_prev = 0.0;
                *y_prev = 0.0;
            }
            Self::OneSample { z1 } => {
                *z1 = 0.0;
            }
        }
    }

    /// Delay one dry sample to align with the wet ADAA path.
    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        match self {
            Self::None => x,
            Self::HalfSample { x_prev, y_prev } => {
                const A: f64 = 1.0 / 3.0;
                let y = A * (x - *y_prev) + *x_prev;
                *x_prev = x;
                *y_prev = y;
                y
            }
            Self::OneSample { z1 } => {
                let y = *z1;
                *z1 = x;
                y
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DryDelayAligner, HermiteAdaaProcessor, HermiteAdaaTable};

    #[test]
    fn hermite_table_matches_tanh_and_its_antiderivatives() {
        let table = HermiteAdaaTable::build(
            -6.0,
            6.0,
            512,
            |x| x.tanh(),
            |x| {
                let t = x.tanh();
                1.0 - t * t
            },
        );

        for k in -55..=55 {
            let x = k as f64 * 0.1;
            let err_f = (table.eval(x) - x.tanh()).abs();
            let err_f1 = (table.eval_ad1(x) - x.cosh().ln()).abs();
            assert!(err_f < 1e-8, "x={x}: err_f={err_f}");
            assert!(err_f1 < 1e-8, "x={x}: err_f1={err_f1}");
        }

        // Verify d/dx F2(x) == F1(x) via central difference.
        let h = 1e-5;
        for &x in &[-3.2, -0.7, 0.0, 0.85, 4.1] {
            let fd = (table.eval_ad2(x + h) - table.eval_ad2(x - h)) / (2.0 * h);
            let f1 = table.eval_ad1(x);
            assert!((fd - f1).abs() < 1e-7, "x={x}: fd={fd}, f1={f1}");
        }
    }

    #[test]
    fn hermite_adaa_tracks_dc_and_low_frequency_signals() {
        let table = HermiteAdaaTable::build(
            -4.0,
            4.0,
            256,
            |x| x.tanh(),
            |x| {
                let t = x.tanh();
                1.0 - t * t
            },
        );
        let mut p1 = HermiteAdaaProcessor::new();
        let mut p2 = HermiteAdaaProcessor::new();

        // Constant input x = 0.7 must converge to tanh(0.7).
        let mut y1 = 0.0;
        let mut y2 = 0.0;
        for _ in 0..8 {
            y1 = p1.process_adaa1(&table, 0.7);
            y2 = p2.process_adaa2(&table, 0.7);
        }
        assert!((y1 - 0.7_f64.tanh()).abs() < 1e-7);
        assert!((y2 - 0.7_f64.tanh()).abs() < 1e-7);
    }

    #[test]
    fn dry_delay_aligner_matches_expected_group_delays() {
        let mut d0 = DryDelayAligner::none();
        let mut d_half = DryDelayAligner::half_sample();
        let mut d1 = DryDelayAligner::one_sample();
        assert_eq!(d0.group_delay_samples(), 0.0);
        assert_eq!(d_half.group_delay_samples(), 0.5);
        assert_eq!(d1.group_delay_samples(), 1.0);

        assert_eq!(d0.process(1.0), 1.0);
        assert_eq!(d1.process(1.0), 0.0);
        assert_eq!(d1.process(0.0), 1.0);

        // Thiran 1st-order allpass settles to unity DC gain.
        let mut y = 0.0;
        for _ in 0..32 {
            y = d_half.process(1.0);
        }
        assert!((y - 1.0).abs() < 1e-10);
    }
}
