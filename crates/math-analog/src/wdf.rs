//! Port-adapted Wave Digital Filter (WDF) primitives and nonlinear circuit roots.
//!
//! In a WDF tree, reactive components (`WdfCapacitor`, `WdfInductor`) reduce to
//! 1-sample wave delays under trapezoidal integration when port resistances are
//! adapted (`R_C = T / (2C)`, `R_L = 2L / T`). Delay-free loops vanish across
//! the entire linear network, isolating the only nonlinear equation at the
//! single root port (`b = R(a)`).
//!
//! Because every linear scattering matrix with positive port resistances is
//! strictly contractive, passive circuits are guaranteed discrete-time passive
//! even under fast parameter modulation.

/// Trait implemented by adapted 1-port WDF elements and subtrees.
pub trait WdfPort {
    /// Port resistance `R_p > 0` in Ohms.
    fn port_resistance(&self) -> f64;
    /// Deliver an incident wave `a` into this port.
    fn accept_incident(&mut self, a: f64);
    /// Compute the reflected wave `b` leaving this port.
    fn reflected(&self) -> f64;
    /// Reset internal reactive wave state to zero.
    fn reset(&mut self);

    /// Instantaneous port voltage `v = (a + b) / 2` given incident wave `a`.
    #[inline]
    fn voltage(&self, a: f64) -> f64 {
        0.5 * (a + self.reflected())
    }

    /// Instantaneous port current `i = (a - b) / (2 * R_p)` given incident wave `a`.
    #[inline]
    fn current(&self, a: f64) -> f64 {
        (a - self.reflected()) / (2.0 * self.port_resistance())
    }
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

/// Ideal linear resistor (`b = 0`, `R_p = R`).
#[derive(Debug, Clone, Copy)]
pub struct WdfResistor {
    r: f64,
}

impl WdfResistor {
    #[must_use]
    pub fn new(r_ohm: f64) -> Self {
        Self {
            r: clamp_finite_positive(r_ohm, 1e-9, 1e12, 1e-9),
        }
    }

    pub fn set_resistance(&mut self, r_ohm: f64) {
        self.r = clamp_finite_positive(r_ohm, 1e-9, 1e12, 1e-9);
    }
}

impl WdfPort for WdfResistor {
    #[inline]
    fn port_resistance(&self) -> f64 {
        self.r
    }

    #[inline]
    fn accept_incident(&mut self, _a: f64) {}

    #[inline]
    fn reflected(&self) -> f64 {
        0.0
    }

    #[inline]
    fn reset(&mut self) {}
}

/// Ideal linear capacitor under trapezoidal integration (`R_p = 1 / (2 * C * fs)`, `b[n] = a[n-1]`).
#[derive(Debug, Clone, Copy)]
pub struct WdfCapacitor {
    r: f64,
    z: f64,
}

impl WdfCapacitor {
    #[must_use]
    pub fn new(c_farad: f64, sample_rate: f64) -> Self {
        let c = clamp_finite_positive(c_farad, 1e-15, 1.0, 1e-15);
        let fs = clamp_finite_positive(sample_rate, 1.0, 1e7, 48_000.0);
        let r = 1.0 / (2.0 * c * fs);
        Self { r, z: 0.0 }
    }

    /// Update capacitance without resetting wave energy state (no charge jump).
    pub fn set_capacitance(&mut self, c_farad: f64, sample_rate: f64) {
        let c = clamp_finite_positive(c_farad, 1e-15, 1.0, 1e-15);
        let fs = clamp_finite_positive(sample_rate, 1.0, 1e7, 48_000.0);
        self.r = 1.0 / (2.0 * c * fs);
    }

    /// Stored wave state `z = a[n-1]`.
    #[inline]
    #[must_use]
    pub fn state(&self) -> f64 {
        self.z
    }
}

impl WdfPort for WdfCapacitor {
    #[inline]
    fn port_resistance(&self) -> f64 {
        self.r
    }

    #[inline]
    fn accept_incident(&mut self, a: f64) {
        self.z = if a.is_finite() { a } else { 0.0 };
    }

    #[inline]
    fn reflected(&self) -> f64 {
        self.z
    }

    #[inline]
    fn reset(&mut self) {
        self.z = 0.0;
    }
}

/// Ideal linear inductor under trapezoidal integration (`R_p = 2 * L * fs`, `b[n] = -a[n-1]`).
#[derive(Debug, Clone, Copy)]
pub struct WdfInductor {
    r: f64,
    z: f64,
}

impl WdfInductor {
    #[must_use]
    pub fn new(l_henry: f64, sample_rate: f64) -> Self {
        let l = clamp_finite_positive(l_henry, 1e-15, 1e3, 1e-15);
        let fs = clamp_finite_positive(sample_rate, 1.0, 1e7, 48_000.0);
        let r = 2.0 * l * fs;
        Self { r, z: 0.0 }
    }

    pub fn set_inductance(&mut self, l_henry: f64, sample_rate: f64) {
        let l = clamp_finite_positive(l_henry, 1e-15, 1e3, 1e-15);
        let fs = clamp_finite_positive(sample_rate, 1.0, 1e7, 48_000.0);
        self.r = 2.0 * l * fs;
    }
}

impl WdfPort for WdfInductor {
    #[inline]
    fn port_resistance(&self) -> f64 {
        self.r
    }

    #[inline]
    fn accept_incident(&mut self, a: f64) {
        self.z = if a.is_finite() { -a } else { 0.0 };
    }

    #[inline]
    fn reflected(&self) -> f64 {
        self.z
    }

    #[inline]
    fn reset(&mut self) {
        self.z = 0.0;
    }
}

/// Resistive voltage source (`b = V_s`, `R_p = R_s`).
#[derive(Debug, Clone, Copy)]
pub struct WdfResistiveVoltageSource {
    r: f64,
    vs: f64,
}

impl WdfResistiveVoltageSource {
    #[must_use]
    pub fn new(r_ohm: f64) -> Self {
        Self {
            r: clamp_finite_positive(r_ohm, 1e-9, 1e12, 1e-9),
            vs: 0.0,
        }
    }

    #[inline]
    pub fn set_voltage(&mut self, vs: f64) {
        self.vs = if vs.is_finite() { vs } else { 0.0 };
    }

    #[inline]
    pub fn set_resistance(&mut self, r_ohm: f64) {
        self.r = clamp_finite_positive(r_ohm, 1e-9, 1e12, 1e-9);
    }
}

impl WdfPort for WdfResistiveVoltageSource {
    #[inline]
    fn port_resistance(&self) -> f64 {
        self.r
    }

    #[inline]
    fn accept_incident(&mut self, _a: f64) {}

    #[inline]
    fn reflected(&self) -> f64 {
        self.vs
    }

    #[inline]
    fn reset(&mut self) {
        self.vs = 0.0;
    }
}

/// Adapted 3-port series adaptor connecting two child subtrees `L` and `R`.
///
/// Adapted port resistance: `R_p = R_L + R_R`.
#[derive(Debug, Clone)]
pub struct WdfSeries<L: WdfPort, R: WdfPort> {
    pub left: L,
    pub right: R,
}

impl<L: WdfPort, R: WdfPort> WdfSeries<L, R> {
    #[must_use]
    pub const fn new(left: L, right: R) -> Self {
        Self { left, right }
    }
}

impl<L: WdfPort, R: WdfPort> WdfPort for WdfSeries<L, R> {
    #[inline]
    fn port_resistance(&self) -> f64 {
        self.left.port_resistance() + self.right.port_resistance()
    }

    #[inline]
    fn accept_incident(&mut self, a: f64) {
        let r_l = self.left.port_resistance();
        let r_p = r_l + self.right.port_resistance();
        let gamma = r_l / r_p;
        let b_l = self.left.reflected();
        let b_r = self.right.reflected();
        let sum = b_l + b_r + a;
        let a_l = b_l - gamma * sum;
        let a_r = b_r - (1.0 - gamma) * sum;
        self.left.accept_incident(a_l);
        self.right.accept_incident(a_r);
    }

    #[inline]
    fn reflected(&self) -> f64 {
        -(self.left.reflected() + self.right.reflected())
    }

    #[inline]
    fn reset(&mut self) {
        self.left.reset();
        self.right.reset();
    }
}

/// Adapted 3-port parallel adaptor connecting two child subtrees `L` and `R`.
///
/// Adapted port conductance: `G_p = G_L + G_R`, `R_p = 1 / G_p`.
#[derive(Debug, Clone)]
pub struct WdfParallel<L: WdfPort, R: WdfPort> {
    pub left: L,
    pub right: R,
}

impl<L: WdfPort, R: WdfPort> WdfParallel<L, R> {
    #[must_use]
    pub const fn new(left: L, right: R) -> Self {
        Self { left, right }
    }
}

impl<L: WdfPort, R: WdfPort> WdfPort for WdfParallel<L, R> {
    #[inline]
    fn port_resistance(&self) -> f64 {
        let g_l = 1.0 / self.left.port_resistance();
        let g_r = 1.0 / self.right.port_resistance();
        1.0 / (g_l + g_r)
    }

    #[inline]
    fn accept_incident(&mut self, a: f64) {
        let g_l = 1.0 / self.left.port_resistance();
        let g_r = 1.0 / self.right.port_resistance();
        let delta = g_l / (g_l + g_r);
        let b_l = self.left.reflected();
        let b_r = self.right.reflected();
        let b_temp = delta * (b_l - b_r);
        let a_l = a + b_r - b_l + b_temp;
        let a_r = a + b_temp;
        self.left.accept_incident(a_l);
        self.right.accept_incident(a_r);
    }

    #[inline]
    fn reflected(&self) -> f64 {
        let g_l = 1.0 / self.left.port_resistance();
        let g_r = 1.0 / self.right.port_resistance();
        let delta = g_l / (g_l + g_r);
        delta * self.left.reflected() + (1.0 - delta) * self.right.reflected()
    }

    #[inline]
    fn reset(&mut self) {
        self.left.reset();
        self.right.reset();
    }
}

/// Port-adapted WDF RC antiparallel Shockley diode clipper.
///
/// Topology: `Parallel(ResistiveVoltageSource(R), Capacitor(C))` terminated by
/// an antiparallel Shockley diode pair `i(v) = 2 * I_s * sinh(v / eta_vt)` at
/// the single nonlinear root port.
#[derive(Debug, Clone)]
pub struct WdfDiodeClipper {
    network: WdfParallel<WdfResistiveVoltageSource, WdfCapacitor>,
    i_sat: f64,
    eta_vt: f64,
    v_last: f64,
}

impl WdfDiodeClipper {
    /// Construct a new WDF RC diode clipper.
    #[must_use]
    pub fn new(r_ohm: f64, c_farad: f64, i_sat: f64, eta_vt: f64, sample_rate: f64) -> Self {
        let source = WdfResistiveVoltageSource::new(r_ohm);
        let cap = WdfCapacitor::new(c_farad, sample_rate);
        Self {
            network: WdfParallel::new(source, cap),
            i_sat: clamp_finite_positive(i_sat, 1e-18, 1.0, 1e-18),
            eta_vt: clamp_finite_positive(eta_vt, 1e-4, 10.0, 1e-4),
            v_last: 0.0,
        }
    }

    /// Update shunt capacitance cleanly without resetting reactive wave state.
    pub fn set_capacitance(&mut self, c_farad: f64, sample_rate: f64) {
        self.network.right.set_capacitance(c_farad, sample_rate);
    }

    /// Reset reactive wave state.
    pub fn reset(&mut self) {
        self.network.reset();
        self.v_last = 0.0;
    }

    /// Process one voltage sample `v_in` and return the diode node voltage `v_out`.
    ///
    /// At the root port with incident wave `a_root = network.reflected()` and
    /// port resistance `R_p = network.port_resistance()`:
    /// `v + R_p * 2 * I_s * sinh(v / eta_vt) = a_root`, and the wave reflected
    /// back into the linear network is `b_root = 2 * v - a_root`.
    #[inline]
    pub fn process_sample(&mut self, v_in: f64) -> f64 {
        let v_in = if v_in.is_finite() { v_in } else { 0.0 };
        self.network.left.set_voltage(v_in);
        let a_root_raw = self.network.reflected();
        let a_root = if a_root_raw.is_finite() {
            a_root_raw
        } else {
            self.network.reset();
            self.v_last = 0.0;
            0.0
        };
        let r_p = self.network.port_resistance();
        let inv_vt = 1.0 / self.eta_vt;
        let k = 2.0 * r_p * self.i_sat;

        // Solve f(v) = v + k * sinh(v / eta_vt) - a_root = 0 via damped Newton
        // using a single exp() evaluation per iteration.
        let mut v = if self.v_last.is_finite() {
            self.v_last.clamp(-1.5, 1.5)
        } else {
            0.0
        };
        for _ in 0..24 {
            let arg = (v * inv_vt).clamp(-40.0, 40.0);
            let e = arg.exp();
            let inv_e = 1.0 / e;
            let sinh_v = 0.5 * (e - inv_e);
            let cosh_v = 0.5 * (e + inv_e);
            let f = v + k * sinh_v - a_root;
            if !f.is_finite() {
                v = 0.0;
                break;
            }
            if f.abs() < 1e-13 {
                break;
            }
            let df = 1.0 + k * inv_vt * cosh_v;
            if !df.is_finite() || df <= 0.0 {
                break;
            }
            let step = (f / df).clamp(-0.5, 0.5);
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

        self.v_last = v;
        let b_root = 2.0 * v - a_root;
        self.network
            .accept_incident(if b_root.is_finite() { b_root } else { 0.0 });
        v
    }
}

#[cfg(test)]
mod tests {
    use super::{WdfCapacitor, WdfDiodeClipper, WdfParallel, WdfPort, WdfResistor};

    #[test]
    fn wdf_diode_clipper_matches_trapezoidal_kcl_reference() {
        let r = 2_200.0;
        let c = 47e-9;
        let i_sat = 2.52e-9;
        let eta_vt = 1.752 * 0.02585;
        let fs = 48_000.0;

        let mut wdf = WdfDiodeClipper::new(r, c, i_sat, eta_vt, fs);
        let g_r = 1.0 / r;
        let g_c = 2.0 * c * fs;
        let mut s_cap = 0.0_f64;

        for n in 0..256 {
            let t = n as f64 / fs;
            let u = 1.5 * (2.0 * std::f64::consts::PI * 1000.0 * t).sin();
            let v_wdf = wdf.process_sample(u);

            // Reference trapezoidal KCL: (g_r + g_c)*v + 2*Is*sinh(v/vt) = g_r*u + s_cap
            let rhs = g_r * u + s_cap;
            let mut v_ref = 0.0_f64;
            for _ in 0..32 {
                let f = (g_r + g_c) * v_ref + 2.0 * i_sat * (v_ref / eta_vt).sinh() - rhs;
                let df = (g_r + g_c) + 2.0 * i_sat / eta_vt * (v_ref / eta_vt).cosh();
                v_ref -= (f / df).clamp(-0.5, 0.5);
            }
            s_cap = 2.0 * g_c * v_ref - s_cap;

            assert!(
                (v_wdf - v_ref).abs() < 1e-11,
                "sample {n}: wdf={v_wdf}, ref={v_ref}"
            );
        }
    }

    #[test]
    fn wdf_is_strictly_passive_under_zero_input_and_capacitance_modulation() {
        let fs = 48_000.0;
        let mut wdf = WdfDiodeClipper::new(2_200.0, 47e-9, 2.52e-9, 0.045, fs);
        // Charge circuit with a loud pulse.
        for _ in 0..32 {
            let _ = wdf.process_sample(2.0);
        }
        // Release with zero input while modulating C smoothly every sample.
        let mut prev_abs = wdf.process_sample(0.0).abs();
        for n in 0..64 {
            let c_mod = 47e-9 * (1.0 + 0.3 * (n as f64 * 0.2).sin());
            wdf.set_capacitance(c_mod, fs);
            let v = wdf.process_sample(0.0);
            assert!(v.is_finite());
            assert!(v.abs() <= prev_abs + 1e-12);
            prev_abs = v.abs();
        }
    }

    #[test]
    fn parallel_rc_port_resistance_matches_analytic() {
        let r = WdfResistor::new(1000.0);
        let c = WdfCapacitor::new(100e-9, 48_000.0);
        let par = WdfParallel::new(r, c);
        let expected = 1.0 / (1.0 / 1000.0 + 2.0 * 100e-9 * 48_000.0);
        assert!((par.port_resistance() - expected).abs() < 1e-12);
    }
}
