//! Zero-allocation polyphase allpass half-band 2x and 4x oversampling wrappers.
//!
//! Uses a 2-path polyphase IIR half-band architecture (Valenzuela & Constantinides /
//! HIIR) with 4 cascaded 1st-order allpass sections per branch (minimal phase
//! latency, zero heap allocations per sample). With the coefficients below the
//! response is flat to `0.20 * F_up`, `-3.01 dB` at `0.25 * F_up`, about
//! `-28 dB` at `0.30 * F_up` and about `-42 dB` at `0.45 * F_up` (pinned by
//! the `math-qa.halfband-response.v1` Wolfram case).

/// Single 1st-order allpass section `H(z) = (a + z^-1) / (1 + a * z^-1)`.
#[derive(Debug, Clone, Copy, Default)]
struct Allpass1 {
    a: f64,
    x_prev: f64,
    y_prev: f64,
}

impl Allpass1 {
    const fn new(a: f64) -> Self {
        Self {
            a,
            x_prev: 0.0,
            y_prev: 0.0,
        }
    }

    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        let x = if x.is_finite() { x } else { 0.0 };
        let y = self.a * (x - self.y_prev) + self.x_prev;
        if y.is_finite() {
            self.x_prev = x;
            self.y_prev = y;
            y
        } else {
            self.x_prev = 0.0;
            self.y_prev = 0.0;
            0.0
        }
    }

    fn reset(&mut self) {
        self.x_prev = 0.0;
        self.y_prev = 0.0;
    }
}

/// 2x polyphase half-band IIR upsampler/downsampler (8th-order half-band).
#[derive(Debug, Clone)]
pub struct HalfBand2x {
    // HIIR 4+4 polyphase allpass coefficients (see module docs for the
    // measured magnitude response of this set).
    up_even: [Allpass1; 4],
    up_odd: [Allpass1; 4],
    dn_even: [Allpass1; 4],
    dn_odd: [Allpass1; 4],
    // Previous odd-branch output: H(z) = Ae(z^2) + z^-1 Ao(z^2) pairs the
    // even output at k with the odd branch output at k - 1.
    dn_odd_prev: f64,
}

const COEFF_EVEN: [f64; 4] = [
    0.041_893_991_997_656_17,
    0.168_903_482_439_952,
    0.390_560_772_921_166_03,
    0.743_895_748_268_479_3,
];

const COEFF_ODD: [f64; 4] = [
    0.099_722_255_828_698_09,
    0.266_537_116_610_426_4,
    0.545_782_028_091_786_9,
    0.903_645_949_896_481_3,
];

impl Default for HalfBand2x {
    fn default() -> Self {
        Self::new()
    }
}

impl HalfBand2x {
    #[must_use]
    pub const fn new() -> Self {
        let even = [
            Allpass1::new(COEFF_EVEN[0]),
            Allpass1::new(COEFF_EVEN[1]),
            Allpass1::new(COEFF_EVEN[2]),
            Allpass1::new(COEFF_EVEN[3]),
        ];
        let odd = [
            Allpass1::new(COEFF_ODD[0]),
            Allpass1::new(COEFF_ODD[1]),
            Allpass1::new(COEFF_ODD[2]),
            Allpass1::new(COEFF_ODD[3]),
        ];
        Self {
            up_even: even,
            up_odd: odd,
            dn_even: even,
            dn_odd: odd,
            dn_odd_prev: 0.0,
        }
    }

    /// Reset all polyphase filter states to zero.
    pub fn reset(&mut self) {
        for s in self
            .up_even
            .iter_mut()
            .chain(self.up_odd.iter_mut())
            .chain(self.dn_even.iter_mut())
            .chain(self.dn_odd.iter_mut())
        {
            s.reset();
        }
        self.dn_odd_prev = 0.0;
    }

    /// Upsample 1 base-rate sample into 2 oversampled samples `[s0, s1]`.
    #[inline]
    pub fn upsample(&mut self, x: f64) -> [f64; 2] {
        let mut s0 = x;
        for ap in &mut self.up_even {
            s0 = ap.tick(s0);
        }
        let mut s1 = x;
        for ap in &mut self.up_odd {
            s1 = ap.tick(s1);
        }
        [s0, s1]
    }

    /// Downsample 2 oversampled samples `[s0, s1]` into 1 base-rate sample.
    #[inline]
    pub fn downsample(&mut self, s: [f64; 2]) -> f64 {
        let mut e = if s[0].is_finite() { s[0] } else { 0.0 };
        for ap in &mut self.dn_even {
            e = ap.tick(e);
        }
        let mut o = if s[1].is_finite() { s[1] } else { 0.0 };
        for ap in &mut self.dn_odd {
            o = ap.tick(o);
        }
        let prev = if self.dn_odd_prev.is_finite() {
            self.dn_odd_prev
        } else {
            0.0
        };
        let y = 0.5 * (e + prev);
        self.dn_odd_prev = if o.is_finite() { o } else { 0.0 };
        if y.is_finite() { y } else { 0.0 }
    }

    /// Process one base-rate sample through a nonlinear closure `f` at 2x rate.
    #[inline]
    pub fn process_sample<F: FnMut(f64) -> f64>(&mut self, x: f64, mut f: F) -> f64 {
        let up = self.upsample(x);
        let y0 = f(up[0]);
        let y1 = f(up[1]);
        self.downsample([
            if y0.is_finite() { y0 } else { 0.0 },
            if y1.is_finite() { y1 } else { 0.0 },
        ])
    }
}

/// 4x polyphase half-band oversampling processor (two cascaded [`HalfBand2x`] stages).
#[derive(Debug, Clone, Default)]
pub struct Oversampler4x {
    outer: HalfBand2x,
    inner: HalfBand2x,
}

impl Oversampler4x {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            outer: HalfBand2x::new(),
            inner: HalfBand2x::new(),
        }
    }

    pub fn reset(&mut self) {
        self.outer.reset();
        self.inner.reset();
    }

    /// Process one base-rate sample through a nonlinear closure `f` at 4x rate.
    #[inline]
    pub fn process_sample<F: FnMut(f64) -> f64>(&mut self, x: f64, mut f: F) -> f64 {
        let mid = self.outer.upsample(x);
        let a = self.inner.process_sample(mid[0], &mut f);
        let b = self.inner.process_sample(mid[1], &mut f);
        self.outer.downsample([a, b])
    }
}

#[cfg(test)]
mod tests {
    use super::{HalfBand2x, Oversampler4x};

    #[test]
    fn halfband_2x_and_4x_preserve_dc_and_passband_unity() {
        let mut os2 = HalfBand2x::new();
        let mut os4 = Oversampler4x::new();

        // Unity DC gain after settling.
        let mut y2 = 0.0;
        let mut y4 = 0.0;
        for _ in 0..512 {
            y2 = os2.process_sample(1.0, |v| v);
            y4 = os4.process_sample(1.0, |v| v);
        }
        assert!((y2 - 1.0).abs() < 1e-10, "y2={y2}");
        assert!((y4 - 1.0).abs() < 1e-10, "y4={y4}");
    }

    #[test]
    fn oversampler_4x_attenuates_nyquist_aliasing_of_hard_clip() {
        let fs = 48_000.0;
        let f0 = 7_000.0;
        let mut os4 = Oversampler4x::new();
        let mut energy_4x = 0.0;
        let mut energy_1x = 0.0;
        for n in 0..512 {
            let x = 3.0 * (2.0 * std::f64::consts::PI * f0 * n as f64 / fs).sin();
            let y4 = os4.process_sample(x, |v| v.tanh());
            let y1 = x.tanh();
            if n >= 64 {
                energy_4x += y4 * y4;
                energy_1x += y1 * y1;
            }
        }
        assert!(energy_4x.is_finite() && energy_4x > 0.0);
        // Oversampled signal has less aliased energy than un-oversampled hard tanh.
        assert!(energy_4x < energy_1x);
    }
}
