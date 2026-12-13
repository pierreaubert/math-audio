//! Physical Faraday magnetic core transformer model.
//!
//! Integrates applied primary voltage into magnetic flux via leaky trapezoidal
//! integration:
//!
//! ```text
//! Phi[n] = r_leak * Phi[n-1] + (T / 2) * (v_core[n] + v_core[n-1])
//! ```
//!
//! driving a strictly passive nonlinear core reluctance:
//!
//! ```text
//! i_m(Phi) = Phi / L_0 + c_sat * Phi * sinh(Phi / Phi_0)^2
//! ```
//!
//! loaded by primary winding resistance `R_w`. Because core flux integrates
//! voltage (`Phi ~ V / (2 * pi * f)`), saturation naturally scales as `V / f`:
//! rich low-frequency 3rd-harmonic warmth at 30–100 Hz while remaining linear
//! at high frequencies, with guaranteed exponential DC decay.

/// Physical Faraday magnetic-core transformer stage.
#[derive(Debug, Clone)]
pub struct FaradayCoreModel {
    r_winding: f64,
    r_load: f64,
    l0: f64,
    c_sat: f64,
    phi0: f64,
    r_leak: f64,
    half_dt: f64,
    phi: f64,
    v_core_prev: f64,
}

impl FaradayCoreModel {
    /// Construct a Faraday magnetic-core transformer model.
    ///
    /// - `r_winding`: primary series winding resistance in Ohms (e.g. `100.0`)
    /// - `r_load`: secondary reflected load resistance in Ohms (e.g. `600.0`)
    /// - `l0`: small-signal magnetizing inductance in Henrys (e.g. `4.0`)
    /// - `c_sat`: nonlinear saturation reluctance coefficient (e.g. `50.0`)
    /// - `phi0`: knee flux in Webers (e.g. `3e-3`)
    /// - `sample_rate`: sample rate in Hz
    #[must_use]
    pub fn new(
        r_winding: f64,
        r_load: f64,
        l0: f64,
        c_sat: f64,
        phi0: f64,
        sample_rate: f64,
    ) -> Self {
        let fs = if sample_rate.is_finite() {
            sample_rate.max(1.0)
        } else {
            1.0
        };
        let dt = 1.0 / fs;
        // Very slow leak (~1 Hz corner) ensures guaranteed exponential DC decay.
        let r_leak = (-2.0 * std::f64::consts::PI * 1.0 * dt).exp();
        Self {
            r_winding: if r_winding.is_finite() {
                r_winding.max(1e-3)
            } else {
                80.0
            },
            r_load: if r_load.is_finite() {
                r_load.max(1.0)
            } else {
                600.0
            },
            l0: if l0.is_finite() { l0.max(1e-4) } else { 2.5 },
            c_sat: if c_sat.is_finite() {
                c_sat.max(0.0)
            } else {
                0.0
            },
            phi0: if phi0.is_finite() {
                phi0.max(1e-6)
            } else {
                2.5e-3
            },
            r_leak,
            half_dt: 0.5 * dt,
            phi: 0.0,
            v_core_prev: 0.0,
        }
    }

    /// Preset representative of a vintage 600-Ohm line-level audio transformer.
    #[must_use]
    pub fn line_transformer(sample_rate: f64) -> Self {
        Self::new(80.0, 600.0, 2.5, 40.0, 2.5e-3, sample_rate)
    }

    /// Reset flux and voltage history.
    pub fn reset(&mut self) {
        self.phi = 0.0;
        self.v_core_prev = 0.0;
    }

    /// Current core flux `Phi` in Webers.
    #[inline]
    #[must_use]
    pub fn flux(&self) -> f64 {
        self.phi
    }

    #[inline]
    fn magnetizing_current_and_deriv(&self, phi: f64) -> (f64, f64) {
        let raw_u = phi / self.phi0;
        let u = raw_u.clamp(-15.0, 15.0);
        let s = u.sinh();
        let c = u.cosh();
        let s2 = s * s;
        let i_m = phi / self.l0 + self.c_sat * phi * s2;
        let di_dphi = if raw_u.abs() <= 15.0 {
            1.0 / self.l0 + self.c_sat * (s2 + 2.0 * u * s * c)
        } else {
            1.0 / self.l0 + self.c_sat * s2
        };
        (i_m, di_dphi)
    }

    /// Process one input voltage sample `v_in` and return the voltage across
    /// the load (`v_core`), normalized by the unloaded resistive divider gain
    /// `R_load / (R_winding + R_load)` so small-signal midband gain is unity.
    pub fn process_sample(&mut self, v_in: f64) -> f64 {
        let v_in = if v_in.is_finite() { v_in } else { 0.0 };
        // KCL at the core node:
        // (v_in - v_core) / R_w = v_core / R_load + i_m(Phi(v_core))
        // where Phi(v_core) = phi_hist + half_dt * v_core.
        let g_w = 1.0 / self.r_winding;
        let g_l = 1.0 / self.r_load;
        let g_lin = g_w + g_l;
        let phi_hist = self.r_leak * self.phi + self.half_dt * self.v_core_prev;
        let rhs = g_w * v_in;

        // Since i_m(phi) is strictly passive (phi * i_m(phi) >= 0) and
        // strictly increasing with phi, the unique KCL root is always
        // bracketed between v_zero (where phi = 0) and v_lin (where g_lin * v = rhs).
        let v_zero = -phi_hist / self.half_dt;
        let v_lin = rhs / g_lin;
        let mut lo = v_zero.min(v_lin);
        let mut hi = v_zero.max(v_lin);
        let mut v = self.v_core_prev.clamp(lo, hi);
        if lo < hi && (v == lo || v == hi) {
            v = 0.5 * (lo + hi);
        }

        let tol = 1e-14 * (1.0 + rhs.abs());
        let mut best_v = v;
        let mut best_abs_f = f64::INFINITY;
        for _ in 0..64 {
            let phi = phi_hist + self.half_dt * v;
            let (i_m, di_dphi) = self.magnetizing_current_and_deriv(phi);
            let f = g_lin * v + i_m - rhs;
            if !f.is_finite() {
                v = 0.5 * (lo + hi);
                continue;
            }
            let abs_f = f.abs();
            if abs_f < best_abs_f {
                best_abs_f = abs_f;
                best_v = v;
            }
            if abs_f <= tol {
                best_v = v;
                break;
            }
            if f > 0.0 {
                hi = v;
            } else {
                lo = v;
            }
            let df = g_lin + self.half_dt * di_dphi;
            let newton = if df.is_finite() && df > 0.0 {
                v - f / df
            } else {
                0.5 * (lo + hi)
            };
            let next = if newton > lo && newton < hi {
                newton
            } else {
                0.5 * (lo + hi)
            };
            if (next - v).abs() <= 1e-14 * (1.0 + v.abs()) {
                let phi_n = phi_hist + self.half_dt * next;
                let (im_n, _) = self.magnetizing_current_and_deriv(phi_n);
                let f_n = g_lin * next + im_n - rhs;
                if f_n.is_finite() && f_n.abs() < best_abs_f {
                    best_v = next;
                }
                break;
            }
            v = next;
        }

        self.phi = phi_hist + self.half_dt * best_v;
        self.v_core_prev = best_v;

        // Normalize by small-signal divider ratio so midband gain is unity.
        best_v * (self.r_winding + self.r_load) / self.r_load
    }
}

#[cfg(test)]
mod tests {
    use super::FaradayCoreModel;

    fn third_harmonic_ratio(freq_hz: f64, amp: f64, fs: f64) -> f64 {
        let mut model = FaradayCoreModel::line_transformer(fs);
        let n_settle = (fs / freq_hz * 6.0).round() as usize;
        let n_meas = (fs / freq_hz * 4.0).round() as usize;
        let mut c1 = 0.0;
        let mut s1 = 0.0;
        let mut c3 = 0.0;
        let mut s3 = 0.0;
        for n in 0..(n_settle + n_meas) {
            let phase = 2.0 * std::f64::consts::PI * freq_hz * n as f64 / fs;
            let y = model.process_sample(amp * phase.sin());
            if n >= n_settle {
                c1 += y * phase.cos();
                s1 += y * phase.sin();
                c3 += y * (3.0 * phase).cos();
                s3 += y * (3.0 * phase).sin();
            }
        }
        let h1 = c1.hypot(s1);
        let h3 = c3.hypot(s3);
        h3 / h1.max(1e-12)
    }

    #[test]
    fn faraday_core_exhibits_v_over_f_low_frequency_saturation() {
        let fs = 48_000.0;
        let thd_low = third_harmonic_ratio(50.0, 1.5, fs);
        let thd_high = third_harmonic_ratio(2_000.0, 1.5, fs);
        assert!(
            thd_low > 10.0 * thd_high,
            "expected V/f saturation: 50 Hz h3/h1 = {thd_low}, 2 kHz h3/h1 = {thd_high}"
        );
    }

    #[test]
    fn faraday_core_decays_dc_flux_passively() {
        let fs = 48_000.0;
        let mut model = FaradayCoreModel::line_transformer(fs);
        for _ in 0..200 {
            let _ = model.process_sample(1.0);
        }
        let peak_flux = model.flux().abs();
        assert!(peak_flux > 0.0);
        for _ in 0..4_000 {
            let _ = model.process_sample(0.0);
        }
        assert!(model.flux().abs() < peak_flux * 0.5);
    }
}
