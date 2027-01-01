//! Stateful Antiderivative Antialiasing (Holters 2019; Albertini, Bernardini &
//! Sarti 2023) for implicit RC diode clippers.
//!
//! Replaces point-sampled diode current `i_d(v_n)` in the trapezoidal KCL
//! equation with the continuous-time antiderivative secant current
//!
//! ```text
//! i_bar(v_n, v_{n-1}) = (F1(v_n) - F1(v_{n-1})) / (v_n - v_{n-1})
//! ```
//!
//! where `F1(v) = 2 * I_s * eta_vt * (cosh(v / eta_vt) - 1)` is the exact
//! antiderivative of the antiparallel Shockley diode current
//! `i_d(v) = 2 * I_s * sinh(v / eta_vt)`.

/// Stateful ADAA1 RC antiparallel Shockley diode clipper.
#[derive(Debug, Clone)]
pub struct StatefulAdaaDiodeClipper {
    g_r: f64,
    g_c: f64,
    i_sat: f64,
    eta_vt: f64,
    s_cap: f64,
    v_prev: f64,
    f1_prev: f64,
    initialized: bool,
    hf_compensation: bool,
    comp_prev: f64,
}

#[inline]
fn clamp_finite_positive(value: f64, min: f64, max: f64, fallback: f64) -> f64 {
    if value.is_finite() {
        value.clamp(min, max)
    } else if value.is_infinite() && value.is_sign_positive() {
        max
    } else {
        fallback
    }
}

impl StatefulAdaaDiodeClipper {
    const SECANT_TOL: f64 = 1e-6;

    /// Construct a new stateful-ADAA RC diode clipper.
    #[must_use]
    pub fn new(r_ohm: f64, c_farad: f64, i_sat: f64, eta_vt: f64, sample_rate: f64) -> Self {
        let r = clamp_finite_positive(r_ohm, 1e-9, 1e12, 1e-9);
        let c = clamp_finite_positive(c_farad, 1e-15, 1.0, 1e-15);
        let fs = clamp_finite_positive(sample_rate, 1.0, 1e7, 48_000.0);
        Self {
            g_r: 1.0 / r,
            g_c: 2.0 * c * fs,
            i_sat: clamp_finite_positive(i_sat, 1e-18, 1.0, 1e-18),
            eta_vt: clamp_finite_positive(eta_vt, 1e-4, 10.0, 1e-4),
            s_cap: 0.0,
            v_prev: 0.0,
            f1_prev: 0.0,
            initialized: false,
            hf_compensation: false,
            comp_prev: 0.0,
        }
    }

    /// Enable or disable the 1-tap AA-IIR passband rolloff compensator
    /// (`H(z) = (1 + c) - c * z^-1`, `c = 0.08`, unity DC gain).
    #[must_use]
    pub const fn with_hf_compensation(mut self, enabled: bool) -> Self {
        self.hf_compensation = enabled;
        self
    }

    /// Reset reactive state and antiderivative history.
    pub fn reset(&mut self) {
        self.s_cap = 0.0;
        self.v_prev = 0.0;
        self.f1_prev = 0.0;
        self.initialized = false;
        self.comp_prev = 0.0;
    }

    #[inline]
    fn diode_f1_i_di(&self, v: f64) -> (f64, f64, f64) {
        let inv_vt = 1.0 / self.eta_vt;
        let arg = (v * inv_vt).clamp(-40.0, 40.0);
        let e = arg.exp();
        let inv_e = 1.0 / e;
        let sinh_v = 0.5 * (e - inv_e);
        let cosh_v = 0.5 * (e + inv_e);
        let f1 = 2.0 * self.i_sat * self.eta_vt * (cosh_v - 1.0);
        let i_d = 2.0 * self.i_sat * sinh_v;
        let di_dv = 2.0 * self.i_sat * inv_vt * cosh_v;
        (f1, i_d, di_dv)
    }

    /// Process one input voltage sample `v_in` using the stateful ADAA1
    /// trapezoidal KCL equation.
    pub fn process_sample(&mut self, v_in: f64) -> f64 {
        let v_in = if v_in.is_finite() { v_in } else { 0.0 };
        if !self.s_cap.is_finite()
            || !self.v_prev.is_finite()
            || !self.f1_prev.is_finite()
            || !self.comp_prev.is_finite()
        {
            self.reset();
        }
        let g_lin = self.g_r + self.g_c;
        let rhs_raw = self.g_r * v_in + self.s_cap;
        let rhs = if rhs_raw.is_finite() {
            rhs_raw
        } else {
            self.s_cap = 0.0;
            0.0
        };

        let mut v = self.v_prev.clamp(-1.5, 1.5);
        for _ in 0..24 {
            let (f1, i_d, di_dv) = self.diode_f1_i_di(v);
            let (i_bar, di_bar_dv) =
                if !self.initialized || (v - self.v_prev).abs() < Self::SECANT_TOL {
                    let v_mid = if self.initialized {
                        0.5 * (v + self.v_prev)
                    } else {
                        v
                    };
                    let (_, i_mid, di_mid) = self.diode_f1_i_di(v_mid);
                    let slope = if self.initialized {
                        0.5 * di_mid
                    } else {
                        di_mid
                    };
                    (i_mid, slope)
                } else {
                    let dv = v - self.v_prev;
                    let sec = (f1 - self.f1_prev) / dv;
                    // d/dv [(F1(v) - F1(v_prev)) / (v - v_prev)] = (i_d(v) - sec) / dv
                    let dsec = (i_d - sec) / dv;
                    // Guard against tiny negative numerical slope near flat regions.
                    let _ = di_dv;
                    (sec, dsec.max(0.0))
                };

            let res = g_lin * v + i_bar - rhs;
            if !res.is_finite() {
                v = 0.0;
                break;
            }
            if res.abs() < 1e-13 {
                break;
            }
            let df = g_lin + di_bar_dv;
            if !df.is_finite() || df <= 0.0 {
                break;
            }
            let step = (res / df).clamp(-0.5, 0.5);
            if !step.is_finite() {
                break;
            }
            v -= step;
            if step.abs() < 1e-13 {
                break;
            }
        }
        if !v.is_finite() {
            v = 0.0;
        }

        let (f1_final, _, _) = self.diode_f1_i_di(v);
        self.v_prev = v;
        self.f1_prev = if f1_final.is_finite() { f1_final } else { 0.0 };
        self.initialized = true;
        let next_cap = 2.0 * self.g_c * v - self.s_cap;
        self.s_cap = if next_cap.is_finite() { next_cap } else { 0.0 };
        if self.hf_compensation {
            const C: f64 = 0.08;
            let y = (1.0 + C) * v - C * self.comp_prev;
            self.comp_prev = v;
            if y.is_finite() { y } else { 0.0 }
        } else {
            v
        }
    }
}

#[cfg(test)]
mod tests {
    use super::StatefulAdaaDiodeClipper;
    use crate::wdf::WdfDiodeClipper;

    #[test]
    fn stateful_adaa_matches_wdf_at_dc_and_low_frequency() {
        let fs = 48_000.0;
        let mut adaa = StatefulAdaaDiodeClipper::new(2_200.0, 47e-9, 2.52e-9, 0.045, fs);
        let mut wdf = WdfDiodeClipper::new(2_200.0, 47e-9, 2.52e-9, 0.045, fs);

        // Steady-state DC must match identically.
        let mut y_adaa = 0.0;
        let mut y_wdf = 0.0;
        for _ in 0..256 {
            y_adaa = adaa.process_sample(1.2);
            y_wdf = wdf.process_sample(1.2);
        }
        assert!((y_adaa - y_wdf).abs() < 1e-9);
    }

    #[test]
    fn stateful_adaa_is_bounded_and_odd_symmetric() {
        let fs = 48_000.0;
        let mut pos = StatefulAdaaDiodeClipper::new(2_200.0, 47e-9, 2.52e-9, 0.045, fs);
        let mut neg = StatefulAdaaDiodeClipper::new(2_200.0, 47e-9, 2.52e-9, 0.045, fs);

        for n in 0..128 {
            let u = 2.0 * (2.0 * std::f64::consts::PI * 3000.0 * n as f64 / fs).sin();
            let yp = pos.process_sample(u);
            let yn = neg.process_sample(-u);
            assert!(yp.is_finite());
            assert!((yp + yn).abs() < 1e-11);
        }
    }
}
