//! Continuous-time 3D wave-equation Kernel Ridge Regression (KRR) for sound
//! field estimation from stationary mixed-length RIRs (`Cs-KRR`) and moving
//! microphones (Brunnström, FA2026 `000115`).
//!
//! Enforces the homogeneous 3D wave equation by construction via the bandlimited
//! spatio-temporal reproducing kernel (`000115` Eq. 8):
//!
//! ```text
//! kappa(r, t; r', t') = (Si(w_max * (dt + tau)) - Si(w_max * (dt - tau))) / (2 * pi * tau)
//! ```
//!
//! where `tau = ||r - r'||_2 / c`, `dt = t - t'`, and `w_max = 2 * pi * f_max`.

#![forbid(unsafe_code)]

use nalgebra::{DMatrix, DVector};
use num_complex::Complex;
use rustfft::FftPlanner;
use std::f64::consts::{FRAC_PI_2, PI};

/// Half-axis nodes and weights of the 16-point Gauss-Legendre rule on `[-1, 1]`.
/// Only positive nodes `(x_i, w_i)` are stored; negative nodes are `(-x_i, w_i)`.
const GL16_POS_NODES_WEIGHTS: [(f64, f64); 8] = [
    (9.894009349916499e-01, 2.71524594117541e-02),
    (9.445750230732326e-01, 6.225352393864789e-02),
    (8.656312023878318e-01, 9.515851168249279e-02),
    (7.55404408355003e-01, 1.246289712555339e-01),
    (6.178762444026438e-01, 1.495959888165767e-01),
    (4.580167776572274e-01, 1.691565193950025e-01),
    (2.816035507792589e-01, 1.826034150449236e-01),
    (9.501250983763744e-02, 1.894506104550685e-01),
];

/// Icosahedral 12-direction spherical 5-design (`P = 12`).
const SPHERICAL_DESIGN_P12: [[f64; 3]; 12] = [
    [0.0, 0.5257311121191336, 0.85065080835204],
    [0.0, -0.5257311121191336, 0.85065080835204],
    [0.0, 0.5257311121191336, -0.85065080835204],
    [0.0, -0.5257311121191336, -0.85065080835204],
    [0.5257311121191336, 0.85065080835204, 0.0],
    [-0.5257311121191336, 0.85065080835204, 0.0],
    [0.5257311121191336, -0.85065080835204, 0.0],
    [-0.5257311121191336, -0.85065080835204, 0.0],
    [0.85065080835204, 0.0, 0.5257311121191336],
    [0.85065080835204, 0.0, -0.5257311121191336],
    [-0.85065080835204, 0.0, 0.5257311121191336],
    [-0.85065080835204, 0.0, -0.5257311121191336],
];

/// 32-direction spherical 7-design (`P = 32`).
const SPHERICAL_DESIGN_P32: [[f64; 3]; 32] = [
    [
        4.538489341336932e-02,
        6.671680330090283e-01,
        -7.435233871108033e-01,
    ],
    [
        -8.954658706345189e-01,
        1.116157681225649e-01,
        4.309092651999641e-01,
    ],
    [
        -5.484727273155412e-01,
        -7.614733615224177e-01,
        -3.454504119013344e-01,
    ],
    [
        -8.859238908339738e-01,
        -4.522657747077105e-01,
        1.029297268898919e-01,
    ],
    [
        7.650668038750532e-01,
        -6.432682759760975e-01,
        -2.964305536125318e-02,
    ],
    [
        -2.903903524798467e-01,
        1.752366213536744e-01,
        -9.407260864476863e-01,
    ],
    [
        -9.659706693863839e-01,
        6.352929251099491e-02,
        -2.507283288307767e-01,
    ],
    [
        -5.301804502707929e-01,
        5.882575921393907e-01,
        6.106240213429418e-01,
    ],
    [
        2.28450045630178e-01,
        -9.528826184111548e-01,
        1.995627524902162e-01,
    ],
    [
        1.43857449450506e-01,
        5.272572315676081e-01,
        8.374394581086189e-01,
    ],
    [
        7.006732247850613e-01,
        2.330672494968766e-01,
        6.743416710253518e-01,
    ],
    [
        6.186485514714323e-01,
        -5.429011023295581e-01,
        5.67919327767289e-01,
    ],
    [
        -2.884012733958075e-01,
        9.380385320585743e-02,
        9.529037425823297e-01,
    ],
    [
        7.208933420921713e-02,
        -9.308628843054537e-01,
        -3.581862902398746e-01,
    ],
    [
        4.169250086590536e-01,
        8.698158172668405e-01,
        -2.638067117930599e-01,
    ],
    [
        5.925665942056042e-01,
        3.603589901235926e-01,
        -7.204208698175502e-01,
    ],
    [
        -4.538489341336932e-02,
        -6.671680330090283e-01,
        7.435233871108033e-01,
    ],
    [
        8.954658706345189e-01,
        -1.116157681225649e-01,
        -4.309092651999641e-01,
    ],
    [
        5.484727273155412e-01,
        7.614733615224177e-01,
        3.454504119013344e-01,
    ],
    [
        8.859238908339738e-01,
        4.522657747077105e-01,
        -1.029297268898919e-01,
    ],
    [
        -7.650668038750532e-01,
        6.432682759760975e-01,
        2.964305536125318e-02,
    ],
    [
        2.903903524798467e-01,
        -1.752366213536744e-01,
        9.407260864476863e-01,
    ],
    [
        9.659706693863839e-01,
        -6.352929251099491e-02,
        2.507283288307767e-01,
    ],
    [
        5.301804502707929e-01,
        -5.882575921393907e-01,
        -6.106240213429418e-01,
    ],
    [
        -2.28450045630178e-01,
        9.528826184111548e-01,
        -1.995627524902162e-01,
    ],
    [
        -1.43857449450506e-01,
        -5.272572315676081e-01,
        -8.374394581086189e-01,
    ],
    [
        -7.006732247850613e-01,
        -2.330672494968766e-01,
        -6.743416710253518e-01,
    ],
    [
        -6.186485514714323e-01,
        5.429011023295581e-01,
        -5.67919327767289e-01,
    ],
    [
        2.884012733958075e-01,
        -9.380385320585743e-02,
        -9.529037425823297e-01,
    ],
    [
        -7.208933420921713e-02,
        9.308628843054537e-01,
        3.581862902398746e-01,
    ],
    [
        -4.169250086590536e-01,
        -8.698158172668405e-01,
        2.638067117930599e-01,
    ],
    [
        -5.925665942056042e-01,
        -3.603589901235926e-01,
        7.204208698175502e-01,
    ],
];

/// Evaluate the sine integral `Si(x) = integral_0^x (sin(t) / t) dt` to
/// `<= 1e-12` absolute error across `[-10^4, 10^4]` (and all finite reals).
///
/// Uses:
/// - Convergent Taylor series for `|x| <= 8.0`
/// - Multi-panel 16-point Gauss-Legendre quadrature (`4 x 16 = 64` nodes) for `8.0 < |x| <= 16.0`
/// - Asymptotic decomposition `pi/2 - f(x)*cos(x) - g(x)*sin(x)` for `|x| > 16.0`
///   (exact Laplace integral via 2x16 GL on `(16, 36]` and optimal asymptotic
///   series on `|x| > 36`).
#[must_use]
pub fn sine_integral_si(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    if x.is_infinite() {
        return if x.is_sign_positive() {
            FRAC_PI_2
        } else {
            -FRAC_PI_2
        };
    }

    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();

    let val = if ax <= 8.0 {
        si_taylor(ax)
    } else if ax <= 16.0 {
        si_gauss_legendre(ax, 4)
    } else {
        si_asymptotic(ax)
    };

    sign * val
}

fn si_taylor(x: f64) -> f64 {
    let x2 = x * x;
    let mut sum = x;
    let mut u = x;
    for k in 1..40 {
        let a = (2 * k) as f64;
        let b = (2 * k + 1) as f64;
        u *= -x2 / (a * b);
        let term = u / b;
        sum += term;
        if term.abs() <= 1e-17 * sum.abs() {
            break;
        }
    }
    sum
}

fn si_gauss_legendre(x: f64, panels: usize) -> f64 {
    let panel_width = x / panels as f64;
    let half_w = 0.5 * panel_width;
    let mut total = 0.0_f64;
    for p in 0..panels {
        let a = p as f64 * panel_width;
        let mid = a + half_w;
        let mut p_sum = 0.0_f64;
        for &(node, weight) in &GL16_POS_NODES_WEIGHTS {
            let t_pos = mid + half_w * node;
            let t_neg = mid - half_w * node;
            let s_pos = if t_pos == 0.0 {
                1.0
            } else {
                t_pos.sin() / t_pos
            };
            let s_neg = if t_neg == 0.0 {
                1.0
            } else {
                t_neg.sin() / t_neg
            };
            p_sum += weight * (s_pos + s_neg);
        }
        total += half_w * p_sum;
    }
    total
}

fn si_asymptotic(x: f64) -> f64 {
    let (f, g) = if x <= 36.0 {
        // Evaluate f(x) = int_0^inf x*e^{-s}/(x^2+s^2) ds and
        // g(x) = int_0^inf s*e^{-s}/(x^2+s^2) ds on [0, 38] with 2x16 GL panels.
        // Tail beyond s = 38 has magnitude < e^{-38}/x < 2e-18.
        let mut f_acc = 0.0_f64;
        let mut g_acc = 0.0_f64;
        let x2 = x * x;
        let bounds = [0.0_f64, 14.0, 38.0];
        for w in bounds.windows(2) {
            let a = w[0];
            let b = w[1];
            let half = 0.5 * (b - a);
            let mid = 0.5 * (a + b);
            for &(node, weight) in &GL16_POS_NODES_WEIGHTS {
                let s1 = mid + half * node;
                let s2 = mid - half * node;
                let e1 = (-s1).exp() / (x2 + s1 * s1);
                let e2 = (-s2).exp() / (x2 + s2 * s2);
                f_acc += half * weight * x * (e1 + e2);
                g_acc += half * weight * (s1 * e1 + s2 * e2);
            }
        }
        (f_acc, g_acc)
    } else {
        let inv_x = 1.0 / x;
        let inv_x2 = inv_x * inv_x;

        let mut f_sum = 1.0_f64;
        let mut term = 1.0_f64;
        for k in 1..20 {
            let next = -term * ((2 * k - 1) as f64) * ((2 * k) as f64) * inv_x2;
            if next.abs() > term.abs() || next.abs() <= 1e-17 {
                break;
            }
            term = next;
            f_sum += term;
        }
        f_sum *= inv_x;

        let mut g_sum = 1.0_f64;
        let mut g_term = 1.0_f64;
        for k in 1..20 {
            let next = -g_term * ((2 * k) as f64) * ((2 * k + 1) as f64) * inv_x2;
            if next.abs() > g_term.abs() || next.abs() <= 1e-17 {
                break;
            }
            g_term = next;
            g_sum += g_term;
        }
        g_sum *= inv_x2;
        (f_sum, g_sum)
    };

    let (sin_x, cos_x) = x.sin_cos();
    FRAC_PI_2 - f * cos_x - g * sin_x
}

/// Closed-form continuous-time wave-equation reproducing kernel (`000115` Eq. 8).
///
/// `omega_max` is in rad/s (`<= pi * sample_rate`) and `sound_speed_m_s` is in m/s.
#[must_use]
pub fn spacetime_kernel(
    r1: [f64; 3],
    t1: f64,
    r2: [f64; 3],
    t2: f64,
    omega_max: f64,
    sound_speed_m_s: f64,
) -> f64 {
    let dx = r1[0] - r2[0];
    let dy = r1[1] - r2[1];
    let dz = r1[2] - r2[2];
    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
    let tau = dist / sound_speed_m_s;
    let dt = t1 - t2;

    if tau < 1e-12 {
        let u = omega_max * dt;
        if u.abs() < 1e-4 {
            let u2 = u * u;
            return (omega_max / PI) * (1.0 - u2 / 6.0 + u2 * u2 / 120.0);
        }
        return u.sin() / (PI * dt);
    }

    let w_tau = omega_max * tau;
    if w_tau < 1e-4 {
        // Taylor expansion of (Si(u + eps) - Si(u - eps)) / (2 * pi * tau)
        let u = omega_max * dt;
        let sinc_u = if u.abs() < 1e-4 {
            let u2 = u * u;
            1.0 - u2 / 6.0 + u2 * u2 / 120.0
        } else {
            u.sin() / u
        };
        return (omega_max / PI) * sinc_u;
    }

    (sine_integral_si(omega_max * (dt + tau)) - sine_integral_si(omega_max * (dt - tau)))
        / (2.0 * PI * tau)
}

/// Strategy used for large-scale KRR fallback when `N > exact_cholesky_threshold`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackStrategy {
    /// Partition time axis into overlapping windows solved via exact Cholesky
    /// and blended across overlap regions.
    BlockedTimeWindow,
    /// Finite-dimensional spherical `t`-design Random Fourier Features (`P = 12`
    /// order-5 or `P = 32` order-7 directions, `000115` §6.2).
    SphericalTDesignRff {
        /// Number of spherical directions (`12` or `32`).
        directions: usize,
    },
}

/// Strategy actually executed during fitting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverStrategyUsed {
    /// Exact dense Cholesky solve `(K + lambda * I) a = y`.
    ExactCholesky,
    /// Overlapping temporal blocks solved via exact Cholesky.
    BlockedTimeWindow,
    /// Primal ridge regression over spherical `t`-design Random Fourier Features.
    SphericalTDesignRff,
}

/// Configuration for [`ContinuousWaveKrr`].
#[derive(Debug, Clone, PartialEq)]
pub struct KrrConfig {
    /// Sampling rate `f_s` in Hz.
    pub sample_rate_hz: f64,
    /// Optional bandlimit frequency `f_max <= f_s / 2` in Hz.
    /// Defaults to `f_s / 2` (`omega_max = pi * f_s` per `000115` §6).
    pub f_max_hz: Option<f64>,
    /// Speed of sound `c` in m/s (default `343.0`).
    pub sound_speed_m_s: f64,
    /// Ridge regularization parameter `lambda` (default `1e-2`).
    pub lambda: f64,
    /// Maximum number of scalar observations `N` for exact dense Cholesky
    /// (default `12_000`). Above this threshold, `fallback` is used.
    pub exact_cholesky_threshold: usize,
    /// Fallback solver used when `N > exact_cholesky_threshold`.
    pub fallback: FallbackStrategy,
    /// Maximum observations per block in [`FallbackStrategy::BlockedTimeWindow`]
    /// (default `4096`).
    pub block_max_points: usize,
    /// Fractional temporal overlap between adjacent blocks (default `0.25`).
    pub block_overlap_fraction: f64,
    /// Number of Gauss-Legendre frequency quadrature nodes for RFF fallback
    /// (default `48`).
    pub rff_num_frequencies: usize,
    /// Deterministic seed for rotating the spherical `t`-design in RFF fallback.
    pub rff_seed: u64,
}

impl Default for KrrConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 48_000.0,
            f_max_hz: None,
            sound_speed_m_s: 343.0,
            lambda: 1e-2,
            exact_cholesky_threshold: 12_000,
            fallback: FallbackStrategy::BlockedTimeWindow,
            block_max_points: 4096,
            block_overlap_fraction: 0.25,
            rff_num_frequencies: 48,
            rff_seed: 0x517C_C1B7_2722_0A95,
        }
    }
}

/// Stationary RIR observation (full-length or short early-tail `Cs-KRR` take).
#[derive(Debug, Clone, Copy)]
pub struct StationaryRirObservation<'a> {
    /// 3D microphone coordinate in meters `[x, y, z]`.
    pub position: [f64; 3],
    /// Deconvolved impulse response samples starting at `start_sample`.
    pub samples: &'a [f64],
    /// Sample offset `l_0` of `samples[0]` (default `0`).
    pub start_sample: usize,
}

/// Moving-microphone periodic sweep observation sequence (`000115` §5).
#[derive(Debug, Clone, Copy)]
pub struct MovingMicData<'a> {
    /// 3D microphone trajectory `[x, y, z]` at each sample `n = 0..N-1`.
    pub positions: &'a [[f64; 3]],
    /// Measured acoustic pressure `p_n` at each sample `n = 0..N-1`.
    pub pressures: &'a [f64],
    /// Excitation period `L` in samples (`t_n = (n mod L) / f_s`).
    pub period_samples: usize,
}

#[derive(Debug, Clone)]
struct TimeBlockModel {
    t_start: f64,
    t_end: f64,
    core_start: f64,
    core_end: f64,
    positions: Vec<[f64; 3]>,
    times: Vec<f64>,
    weights: Vec<f64>,
}

#[derive(Debug, Clone)]
struct RffModel {
    omegas: Vec<f64>,
    dirs: Vec<[f64; 3]>,
    scale: Vec<f64>,
    weights_cos: Vec<f64>,
    weights_sin: Vec<f64>,
}

#[derive(Debug, Clone)]
enum ModelRep {
    Exact {
        positions: Vec<[f64; 3]>,
        times: Vec<f64>,
        alphas: Vec<f64>,
    },
    Blocked(Vec<TimeBlockModel>),
    Rff(RffModel),
}

/// Fitted continuous-time wave-equation KRR model (`000115`).
#[derive(Debug, Clone)]
pub struct ContinuousWaveKrr {
    omega_max: f64,
    sample_rate_hz: f64,
    sound_speed_m_s: f64,
    num_observations: usize,
    strategy_used: SolverStrategyUsed,
    rep: ModelRep,
}

impl ContinuousWaveKrr {
    /// Fit a `Cs-KRR` model jointly from mixed full-length and short-tail
    /// stationary RIR observations (`000115` §4 & §6.1).
    pub fn fit_mixed_rirs(
        observations: &[StationaryRirObservation<'_>],
        config: &KrrConfig,
    ) -> Result<Self, String> {
        validate_config(config)?;
        if observations.is_empty() {
            return Err("at least one stationary RIR observation is required".to_string());
        }
        let total_n: usize = observations.iter().map(|o| o.samples.len()).sum();
        if total_n == 0 {
            return Err("observations contain zero samples".to_string());
        }

        let mut positions = Vec::with_capacity(total_n);
        let mut times = Vec::with_capacity(total_n);
        let mut values = Vec::with_capacity(total_n);
        let dt = 1.0 / config.sample_rate_hz;

        for obs in observations {
            if obs.position.iter().any(|x| !x.is_finite()) {
                return Err("observation position contains non-finite coordinate".to_string());
            }
            for (idx, &v) in obs.samples.iter().enumerate() {
                if !v.is_finite() {
                    return Err("observation sample contains non-finite value".to_string());
                }
                positions.push(obs.position);
                times.push((obs.start_sample + idx) as f64 * dt);
                values.push(v);
            }
        }

        Self::fit_points(positions, times, values, config)
    }

    /// Fit a continuous-time periodic sound-field model from a moving microphone
    /// recording under periodic excitation (`t_n = (n mod L) / f_s`, `000115` §5).
    pub fn fit_moving_mic(data: &MovingMicData<'_>, config: &KrrConfig) -> Result<Self, String> {
        validate_config(config)?;
        if data.positions.is_empty() || data.positions.len() != data.pressures.len() {
            return Err("positions and pressures must be non-empty and equal length".to_string());
        }
        if data.period_samples == 0 {
            return Err("period_samples must be positive".to_string());
        }

        let n = data.positions.len();
        let mut positions = Vec::with_capacity(n);
        let mut times = Vec::with_capacity(n);
        let mut values = Vec::with_capacity(n);
        let dt = 1.0 / config.sample_rate_hz;

        for i in 0..n {
            let pos = data.positions[i];
            let p = data.pressures[i];
            if pos.iter().any(|x| !x.is_finite()) || !p.is_finite() {
                return Err(format!("non-finite moving-mic datum at sample {i}"));
            }
            positions.push(pos);
            times.push((i % data.period_samples) as f64 * dt);
            values.push(p);
        }

        Self::fit_points(positions, times, values, config)
    }

    fn fit_points(
        positions: Vec<[f64; 3]>,
        times: Vec<f64>,
        values: Vec<f64>,
        config: &KrrConfig,
    ) -> Result<Self, String> {
        let n = values.len();
        let f_max = config
            .f_max_hz
            .unwrap_or(0.5 * config.sample_rate_hz)
            .min(0.5 * config.sample_rate_hz);
        let omega_max = 2.0 * PI * f_max;
        let c = config.sound_speed_m_s;

        if n <= config.exact_cholesky_threshold {
            let alphas =
                solve_exact_cholesky(&positions, &times, &values, omega_max, c, config.lambda)?;
            return Ok(Self {
                omega_max,
                sample_rate_hz: config.sample_rate_hz,
                sound_speed_m_s: c,
                num_observations: n,
                strategy_used: SolverStrategyUsed::ExactCholesky,
                rep: ModelRep::Exact {
                    positions,
                    times,
                    alphas,
                },
            });
        }

        match config.fallback {
            FallbackStrategy::BlockedTimeWindow => {
                let blocks =
                    fit_blocked_time_windows(&positions, &times, &values, omega_max, c, config)?;
                Ok(Self {
                    omega_max,
                    sample_rate_hz: config.sample_rate_hz,
                    sound_speed_m_s: c,
                    num_observations: n,
                    strategy_used: SolverStrategyUsed::BlockedTimeWindow,
                    rep: ModelRep::Blocked(blocks),
                })
            }
            FallbackStrategy::SphericalTDesignRff { directions } => {
                let rff = fit_spherical_rff(
                    &positions, &times, &values, omega_max, c, directions, config,
                )?;
                Ok(Self {
                    omega_max,
                    sample_rate_hz: config.sample_rate_hz,
                    sound_speed_m_s: c,
                    num_observations: n,
                    strategy_used: SolverStrategyUsed::SphericalTDesignRff,
                    rep: ModelRep::Rff(rff),
                })
            }
        }
    }

    /// Evaluate the reconstructed wave field `u(r, t)` at continuous space `position`
    /// and continuous time `time_s`.
    #[must_use]
    pub fn evaluate(&self, position: [f64; 3], time_s: f64) -> f64 {
        match &self.rep {
            ModelRep::Exact {
                positions,
                times,
                alphas,
            } => {
                let mut sum = 0.0_f64;
                for ((&pos, &t), &a) in positions.iter().zip(times.iter()).zip(alphas.iter()) {
                    sum += a * spacetime_kernel(
                        position,
                        time_s,
                        pos,
                        t,
                        self.omega_max,
                        self.sound_speed_m_s,
                    );
                }
                sum
            }
            ModelRep::Blocked(blocks) => evaluate_blocked(
                blocks,
                position,
                time_s,
                self.omega_max,
                self.sound_speed_m_s,
            ),
            ModelRep::Rff(rff) => evaluate_rff(rff, position, time_s, self.sound_speed_m_s),
        }
    }

    /// Sample the reconstructed RIR or periodic pressure at `t_l = l / sample_rate`
    /// for `l = 0..num_samples`.
    #[must_use]
    pub fn evaluate_rir(&self, position: [f64; 3], num_samples: usize) -> Vec<f64> {
        let mut out = vec![0.0_f64; num_samples];
        self.evaluate_rir_into(position, &mut out);
        out
    }

    /// Pre-allocated sampling into `out` at `t_l = l / sample_rate`.
    pub fn evaluate_rir_into(&self, position: [f64; 3], out: &mut [f64]) {
        let dt = 1.0 / self.sample_rate_hz;
        for (l, dst) in out.iter_mut().enumerate() {
            *dst = self.evaluate(position, l as f64 * dt);
        }
    }

    /// Alias for [`Self::evaluate_rir`] over one excitation period `period_samples`.
    #[must_use]
    pub fn evaluate_periodic_pressure(
        &self,
        position: [f64; 3],
        period_samples: usize,
    ) -> Vec<f64> {
        self.evaluate_rir(position, period_samples)
    }

    /// Deconvolve a periodic sound-pressure estimate `pressure` (`L` samples)
    /// against a periodic excitation `source_signal` (`L` samples) via
    /// Tikhonov-regularized circular frequency-domain division (`000115` §5.2).
    pub fn deconvolve_periodic_rir(
        pressure: &[f64],
        source_signal: &[f64],
        regularization: f64,
    ) -> Result<Vec<f64>, String> {
        if pressure.is_empty() || pressure.len() != source_signal.len() {
            return Err(
                "pressure and source_signal must be non-empty and equal length".to_string(),
            );
        }
        if !regularization.is_finite() || regularization < 0.0 {
            return Err("regularization must be finite and non-negative".to_string());
        }
        let n = pressure.len();
        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(n);
        let ifft = planner.plan_fft_inverse(n);

        let mut p_buf: Vec<Complex<f64>> = pressure.iter().map(|&v| Complex::new(v, 0.0)).collect();
        let mut s_buf: Vec<Complex<f64>> = source_signal
            .iter()
            .map(|&v| Complex::new(v, 0.0))
            .collect();
        fft.process(&mut p_buf);
        fft.process(&mut s_buf);

        let max_s2 = s_buf
            .iter()
            .map(Complex::norm_sqr)
            .fold(0.0_f64, f64::max)
            .max(1e-30);
        let reg = regularization * max_s2;

        for (p, s) in p_buf.iter_mut().zip(s_buf.iter()) {
            let denom = s.norm_sqr() + reg;
            *p = if denom > 0.0 {
                (*p * s.conj()) / denom
            } else {
                Complex::new(0.0, 0.0)
            };
        }

        ifft.process(&mut p_buf);
        let inv_n = 1.0 / n as f64;
        Ok(p_buf.into_iter().map(|c| c.re * inv_n).collect())
    }

    /// Strategy actually used during fitting.
    #[must_use]
    pub const fn strategy_used(&self) -> SolverStrategyUsed {
        self.strategy_used
    }

    /// Number of scalar spacetime training observations `N`.
    #[must_use]
    pub const fn num_observations(&self) -> usize {
        self.num_observations
    }
}

fn validate_config(config: &KrrConfig) -> Result<(), String> {
    if !config.sample_rate_hz.is_finite() || config.sample_rate_hz <= 0.0 {
        return Err("sample_rate_hz must be finite and positive".to_string());
    }
    if let Some(f_max) = config.f_max_hz
        && (!f_max.is_finite() || f_max <= 0.0 || f_max > 0.5 * config.sample_rate_hz + 1e-9)
    {
        return Err("f_max_hz must be in (0, sample_rate_hz / 2]".to_string());
    }
    if !config.sound_speed_m_s.is_finite() || config.sound_speed_m_s <= 0.0 {
        return Err("sound_speed_m_s must be finite and positive".to_string());
    }
    if !config.lambda.is_finite() || config.lambda <= 0.0 {
        return Err("lambda must be finite and strictly positive".to_string());
    }
    Ok(())
}

fn solve_exact_cholesky(
    positions: &[[f64; 3]],
    times: &[f64],
    values: &[f64],
    omega_max: f64,
    c: f64,
    lambda: f64,
) -> Result<Vec<f64>, String> {
    let n = values.len();
    let mut k_mat = DMatrix::<f64>::zeros(n, n);
    let diag_val = omega_max / PI + lambda;
    for i in 0..n {
        k_mat[(i, i)] = diag_val;
        let ri = positions[i];
        let ti = times[i];
        for j in (i + 1)..n {
            let v = spacetime_kernel(ri, ti, positions[j], times[j], omega_max, c);
            k_mat[(i, j)] = v;
            k_mat[(j, i)] = v;
        }
    }
    let y = DVector::<f64>::from_column_slice(values);
    let chol = k_mat
        .cholesky()
        .ok_or_else(|| "K + lambda*I Cholesky factorization failed".to_string())?;
    let sol = chol.solve(&y);
    Ok(sol.as_slice().to_vec())
}

fn fit_blocked_time_windows(
    positions: &[[f64; 3]],
    times: &[f64],
    values: &[f64],
    omega_max: f64,
    c: f64,
    config: &KrrConfig,
) -> Result<Vec<TimeBlockModel>, String> {
    let n = values.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| times[a].total_cmp(&times[b]));

    let block_cap = config
        .block_max_points
        .clamp(64, config.exact_cholesky_threshold.max(64));
    let overlap_pts = ((block_cap as f64 * config.block_overlap_fraction.clamp(0.05, 0.45)).round()
        as usize)
        .max(16)
        .min(block_cap / 2);
    let stride = (block_cap - overlap_pts).max(1);

    let mut blocks = Vec::new();
    let mut idx = 0usize;
    while idx < n {
        let end = (idx + block_cap).min(n);
        let core_start_idx = if idx == 0 { idx } else { idx + overlap_pts / 2 };
        let core_end_idx = if end == n {
            end - 1
        } else {
            end - overlap_pts / 2
        };

        let sub_pos: Vec<[f64; 3]> = order[idx..end].iter().map(|&i| positions[i]).collect();
        let sub_times: Vec<f64> = order[idx..end].iter().map(|&i| times[i]).collect();
        let sub_vals: Vec<f64> = order[idx..end].iter().map(|&i| values[i]).collect();
        let weights =
            solve_exact_cholesky(&sub_pos, &sub_times, &sub_vals, omega_max, c, config.lambda)?;

        let t_start = sub_times[0];
        let t_end = *sub_times.last().unwrap_or(&t_start);
        let core_start = times[order[core_start_idx]];
        let core_end = times[order[core_end_idx]];
        blocks.push(TimeBlockModel {
            t_start,
            t_end,
            core_start,
            core_end,
            positions: sub_pos,
            times: sub_times,
            weights,
        });
        if end == n {
            break;
        }
        idx += stride;
    }
    Ok(blocks)
}

fn evaluate_blocked(
    blocks: &[TimeBlockModel],
    position: [f64; 3],
    time_s: f64,
    omega_max: f64,
    c: f64,
) -> f64 {
    if blocks.is_empty() {
        return 0.0;
    }
    let mut weighted_sum = 0.0_f64;
    let mut weight_total = 0.0_f64;
    for b in blocks {
        // Include blocks whose padded interval covers time_s (or small margin)
        let span = (b.t_end - b.t_start).max(1e-9);
        if time_s < b.t_start - 0.05 * span || time_s > b.t_end + 0.05 * span {
            continue;
        }
        let w = if time_s >= b.core_start && time_s <= b.core_end {
            1.0
        } else if time_s < b.core_start {
            let d = (b.core_start - b.t_start).max(1e-12);
            let frac = ((time_s - b.t_start) / d).clamp(0.0, 1.0);
            0.5 * (1.0 - (PI * frac).cos())
        } else {
            let d = (b.t_end - b.core_end).max(1e-12);
            let frac = ((b.t_end - time_s) / d).clamp(0.0, 1.0);
            0.5 * (1.0 - (PI * frac).cos())
        };
        if w <= 0.0 {
            continue;
        }
        let mut pred = 0.0_f64;
        for ((&pos, &t), &a) in b.positions.iter().zip(b.times.iter()).zip(b.weights.iter()) {
            pred += a * spacetime_kernel(position, time_s, pos, t, omega_max, c);
        }
        weighted_sum += w * pred;
        weight_total += w;
    }
    if weight_total > 0.0 {
        return weighted_sum / weight_total;
    }
    // Outside training time bounds: evaluate nearest block
    let nearest = blocks
        .iter()
        .min_by(|a, b| {
            let da = (time_s - 0.5 * (a.t_start + a.t_end)).abs();
            let db = (time_s - 0.5 * (b.t_start + b.t_end)).abs();
            da.total_cmp(&db)
        })
        .expect("blocks non-empty");
    let mut pred = 0.0_f64;
    for ((&pos, &t), &a) in nearest
        .positions
        .iter()
        .zip(nearest.times.iter())
        .zip(nearest.weights.iter())
    {
        pred += a * spacetime_kernel(position, time_s, pos, t, omega_max, c);
    }
    pred
}

fn rotate_directions(base: &[[f64; 3]], seed: u64) -> Vec<[f64; 3]> {
    // Deterministic orthogonal rotation from seed using Rodrigues' formula.
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_u = || -> f64 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 11) as f64) / ((1_u64 << 53) as f64)
    };
    let z = 2.0 * next_u() - 1.0;
    let phi = 2.0 * PI * next_u();
    let r = (1.0 - z * z).max(0.0).sqrt();
    let k = [r * phi.cos(), r * phi.sin(), z];
    let theta = 2.0 * PI * next_u();
    let (sin_t, cos_t) = theta.sin_cos();

    base.iter()
        .map(|&v| {
            let k_dot_v = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
            let k_cross_v = [
                k[1] * v[2] - k[2] * v[1],
                k[2] * v[0] - k[0] * v[2],
                k[0] * v[1] - k[1] * v[0],
            ];
            [
                v[0] * cos_t + k_cross_v[0] * sin_t + k[0] * k_dot_v * (1.0 - cos_t),
                v[1] * cos_t + k_cross_v[1] * sin_t + k[1] * k_dot_v * (1.0 - cos_t),
                v[2] * cos_t + k_cross_v[2] * sin_t + k[2] * k_dot_v * (1.0 - cos_t),
            ]
        })
        .collect()
}

fn fit_spherical_rff(
    positions: &[[f64; 3]],
    times: &[f64],
    values: &[f64],
    omega_max: f64,
    c: f64,
    directions: usize,
    config: &KrrConfig,
) -> Result<RffModel, String> {
    let base_dirs: &[[f64; 3]] = if directions <= 12 {
        &SPHERICAL_DESIGN_P12
    } else {
        &SPHERICAL_DESIGN_P32
    };
    let dirs = rotate_directions(base_dirs, config.rff_seed);
    let p_dirs = dirs.len();

    let t_min = times.iter().copied().fold(f64::INFINITY, f64::min);
    let t_max = times.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let t_span = (t_max - t_min).max(1.0 / config.sample_rate_hz);
    let f_max = omega_max / (2.0 * PI);
    // Ensure df <= 1 / (2 * t_span) (capped at 64 frequency nodes) so cos(omega * dt) does not alias.
    let nyquist_m_w = ((2.0 * f_max * t_span).ceil() as usize).min(64);
    let m_w = config.rff_num_frequencies.max(nyquist_m_w).clamp(8, 64);

    let d_omega = omega_max / m_w as f64;
    let mut omegas = Vec::with_capacity(m_w);
    let mut scale = Vec::with_capacity(m_w);
    let sc = (d_omega / (PI * p_dirs as f64)).sqrt();
    for q in 0..m_w {
        omegas.push((q as f64 + 0.5) * d_omega);
        scale.push(sc);
    }

    let n = values.len();
    let feat_pairs = m_w * p_dirs;
    let dim = 2 * feat_pairs;
    let mut phi = DMatrix::<f64>::zeros(n, dim);
    for (row, (&pos, &t)) in positions.iter().zip(times.iter()).enumerate() {
        for (q_idx, (&omega, &s)) in omegas.iter().zip(scale.iter()).enumerate() {
            for (d_idx, &dir) in dirs.iter().enumerate() {
                let proj = (pos[0] * dir[0] + pos[1] * dir[1] + pos[2] * dir[2]) / c;
                let phase = omega * (t - proj);
                let (s_ph, c_ph) = phase.sin_cos();
                let idx = q_idx * p_dirs + d_idx;
                phi[(row, idx)] = s * c_ph;
                phi[(row, feat_pairs + idx)] = s * s_ph;
            }
        }
    }

    let y_vec = DVector::<f64>::from_column_slice(values);
    let mut gram = phi.tr_mul(&phi);
    let rhs = phi.tr_mul(&y_vec);
    for i in 0..dim {
        gram[(i, i)] += config.lambda;
    }

    let chol = gram
        .cholesky()
        .ok_or_else(|| "RFF Gram Cholesky factorization failed".to_string())?;
    let w_sol = chol.solve(&rhs);
    let weights_cos = w_sol.as_slice()[..feat_pairs].to_vec();
    let weights_sin = w_sol.as_slice()[feat_pairs..].to_vec();

    Ok(RffModel {
        omegas,
        dirs,
        scale,
        weights_cos,
        weights_sin,
    })
}

fn evaluate_rff(rff: &RffModel, position: [f64; 3], time_s: f64, c: f64) -> f64 {
    let p_dirs = rff.dirs.len();
    let mut sum = 0.0_f64;
    for (q_idx, (&omega, &sc)) in rff.omegas.iter().zip(rff.scale.iter()).enumerate() {
        for (d_idx, &dir) in rff.dirs.iter().enumerate() {
            let proj = (position[0] * dir[0] + position[1] * dir[1] + position[2] * dir[2]) / c;
            let phase = omega * (time_s - proj);
            let (s_ph, c_ph) = phase.sin_cos();
            let idx = q_idx * p_dirs + d_idx;
            sum += sc * (rff.weights_cos[idx] * c_ph + rff.weights_sin[idx] * s_ph);
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sine_integral_si_matches_high_precision_reference_across_range() {
        // 22-digit reference values computed independently via arbitrary-precision arithmetic.
        const REFS: [(f64, f64); 21] = [
            (0.0, 0.0),
            (1e-06, 9.999999999999444e-7),
            (0.5, 0.4931074180430667),
            (2.0, 1.6054129768026948),
            (7.999, 1.574063135122213),
            (8.0, 1.574186821706942),
            (8.001, 1.5743104746454494),
            (12.0, 1.5049712415263734),
            (15.999, 1.6313202328585566),
            (16.0, 1.6313022682700329),
            (16.001, 1.6312842449524185),
            (20.0, 1.5482417010434398),
            (25.0, 1.5314825509999612),
            (32.0, 1.5442417770591415),
            (36.0, 1.575107209556777),
            (50.0, 1.551617072485936),
            (100.0, 1.5622254668890563),
            (500.0, 1.5725658822431687),
            (1000.0, 1.5702331219687713),
            (5000.0, 1.5707654326347833),
            (10000.0, 1.570891545385962),
        ];

        for &(x, expected) in &REFS {
            let got = sine_integral_si(x);
            let err = (got - expected).abs();
            assert!(
                err <= 1e-12,
                "Si({x}) error {err:.3e} > 1e-12 (got={got:.16}, expected={expected:.16})"
            );
            let got_neg = sine_integral_si(-x);
            assert!(
                (got_neg + got).abs() <= 1e-15,
                "Si(-{x}) odd symmetry violated"
            );
        }
    }

    #[test]
    fn spacetime_kernel_is_symmetric_continuous_and_psd() {
        let omega_max = PI * 1400.0;
        let c = 343.0;
        let pts = [
            ([0.0, 0.0, 0.0], 0.0),
            ([0.1, 0.0, 0.0], 0.001),
            ([0.0, 0.2, 0.0], 0.002),
            ([0.15, -0.1, 0.05], 0.0035),
        ];
        let mut mat = DMatrix::<f64>::zeros(pts.len(), pts.len());
        for i in 0..pts.len() {
            for j in 0..pts.len() {
                let k_ij = spacetime_kernel(pts[i].0, pts[i].1, pts[j].0, pts[j].1, omega_max, c);
                let k_ji = spacetime_kernel(pts[j].0, pts[j].1, pts[i].0, pts[i].1, omega_max, c);
                assert!((k_ij - k_ji).abs() < 1e-12);
                mat[(i, j)] = k_ij;
            }
        }
        let eig = mat.symmetric_eigen();
        for &ev in eig.eigenvalues.iter() {
            assert!(ev >= -1e-10, "kernel eigenvalue {ev} < 0");
        }
        // Continuity at tau -> 0
        let k_zero = spacetime_kernel([0.0, 0.0, 0.0], 0.01, [0.0, 0.0, 0.0], 0.01, omega_max, c);
        let k_tiny = spacetime_kernel([0.0, 0.0, 0.0], 0.01, [1e-8, 0.0, 0.0], 0.01, omega_max, c);
        assert!((k_zero - k_tiny).abs() < 1e-6 * k_zero);
    }

    fn plane_wave_bandlimited_rir(
        pos: [f64; 3],
        num_samples: usize,
        sample_rate: f64,
        c: f64,
    ) -> Vec<f64> {
        // Superposition of 3 damped bandlimited wave arrivals satisfying the wave equation
        let dir1 = [1.0_f64, 0.0, 0.0];
        let dir2 = [0.0_f64, 0.8, 0.6];
        let dir3 = [-0.6_f64, 0.0, 0.8];
        let dt = 1.0 / sample_rate;
        let omega0 = 2.0 * PI * 180.0;
        let omega1 = 2.0 * PI * 270.0;
        let omega2 = 2.0 * PI * 110.0;
        (0..num_samples)
            .map(|l| {
                let t = l as f64 * dt;
                let tau1 = t - (pos[0] * dir1[0] + pos[1] * dir1[1] + pos[2] * dir1[2]) / c;
                let tau2 = t - (pos[0] * dir2[0] + pos[1] * dir2[1] + pos[2] * dir2[2]) / c;
                let tau3 = t - (pos[0] * dir3[0] + pos[1] * dir3[1] + pos[2] * dir3[2]) / c;
                0.7 * (omega0 * tau1).cos() * (-3.0 * t).exp()
                    + 0.5 * (omega1 * tau2).sin() * (-4.0 * t).exp()
                    + 0.4 * (omega2 * tau3).cos() * (-2.5 * t).exp()
            })
            .collect()
    }

    #[test]
    fn cs_krr_mixed_short_tail_improves_early_reconstruction() {
        let sr = 1200.0;
        let c = 343.0;
        let full_len = 240; // 200 ms
        let short_len = 120; // 100 ms

        let full_positions = [
            [-0.4, -0.4, 0.0],
            [0.4, -0.4, 0.0],
            [-0.4, 0.4, 0.0],
            [0.4, 0.4, 0.0],
        ];
        let short_positions = [
            [-0.15, 0.0, 0.0],
            [0.15, 0.0, 0.0],
            [0.0, -0.15, 0.0],
            [0.0, 0.15, 0.0],
        ];

        let full_rirs: Vec<Vec<f64>> = full_positions
            .iter()
            .map(|&p| plane_wave_bandlimited_rir(p, full_len, sr, c))
            .collect();
        let short_rirs: Vec<Vec<f64>> = short_positions
            .iter()
            .map(|&p| plane_wave_bandlimited_rir(p, short_len, sr, c))
            .collect();

        let cfg = KrrConfig {
            sample_rate_hz: sr,
            f_max_hz: Some(400.0),
            lambda: 1e-3,
            ..KrrConfig::default()
        };

        let obs_full: Vec<StationaryRirObservation<'_>> = full_positions
            .iter()
            .zip(full_rirs.iter())
            .map(|(&position, rir)| StationaryRirObservation {
                position,
                samples: rir,
                start_sample: 0,
            })
            .collect();
        let mut obs_mixed = obs_full.clone();
        for (&position, rir) in short_positions.iter().zip(short_rirs.iter()) {
            obs_mixed.push(StationaryRirObservation {
                position,
                samples: rir,
                start_sample: 0,
            });
        }

        let krr_full = ContinuousWaveKrr::fit_mixed_rirs(&obs_full, &cfg).expect("C-KRR");
        let krr_mixed = ContinuousWaveKrr::fit_mixed_rirs(&obs_mixed, &cfg).expect("Cs-KRR");
        assert_eq!(krr_full.strategy_used(), SolverStrategyUsed::ExactCholesky);
        assert_eq!(krr_mixed.strategy_used(), SolverStrategyUsed::ExactCholesky);

        // Held-out evaluation point near origin
        let eval_pos = [0.05, -0.05, 0.0];
        let gt = plane_wave_bandlimited_rir(eval_pos, full_len, sr, c);
        let pred_full = krr_full.evaluate_rir(eval_pos, full_len);
        let pred_mixed = krr_mixed.evaluate_rir(eval_pos, full_len);

        let early_mse = |pred: &[f64]| -> f64 {
            pred[..short_len]
                .iter()
                .zip(gt[..short_len].iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                / short_len as f64
        };
        let mse_full = early_mse(&pred_full);
        let mse_mixed = early_mse(&pred_mixed);
        assert!(
            mse_mixed < mse_full && mse_mixed < 0.05,
            "Cs-KRR early MSE ({mse_mixed:.5}) should improve over C-KRR ({mse_full:.5})"
        );
    }

    #[test]
    fn moving_mic_exact_and_fallback_strategies_reconstruct_periodic_field() {
        let sr = 1200.0;
        let c = 343.0;
        let period_l = 120;
        let n = 360;
        let mut positions = Vec::with_capacity(n);
        let mut pressures = Vec::with_capacity(n);
        let omega = 2.0 * PI * 100.0;

        for i in 0..n {
            let t_traj = i as f64 / sr;
            let pos = [
                0.25 * (2.0 * PI * 1.5 * t_traj).sin(),
                0.25 * (2.0 * PI * 2.0 * t_traj).cos(),
                0.05 * (2.0 * PI * 1.0 * t_traj).sin(),
            ];
            let t_mod = (i % period_l) as f64 / sr;
            let p = (omega * (t_mod - pos[0] / c)).cos();
            positions.push(pos);
            pressures.push(p);
        }

        let data = MovingMicData {
            positions: &positions,
            pressures: &pressures,
            period_samples: period_l,
        };

        // Exact Cholesky
        let cfg_exact = KrrConfig {
            sample_rate_hz: sr,
            f_max_hz: Some(160.0),
            lambda: 1e-3,
            exact_cholesky_threshold: 12_000,
            ..KrrConfig::default()
        };
        let model_exact = ContinuousWaveKrr::fit_moving_mic(&data, &cfg_exact).expect("exact");
        assert_eq!(
            model_exact.strategy_used(),
            SolverStrategyUsed::ExactCholesky
        );

        // Forced BlockedTimeWindow fallback
        let cfg_blocked = KrrConfig {
            exact_cholesky_threshold: 100,
            fallback: FallbackStrategy::BlockedTimeWindow,
            block_max_points: 180,
            ..cfg_exact.clone()
        };
        let model_blocked =
            ContinuousWaveKrr::fit_moving_mic(&data, &cfg_blocked).expect("blocked");
        assert_eq!(
            model_blocked.strategy_used(),
            SolverStrategyUsed::BlockedTimeWindow
        );

        // Forced SphericalTDesignRff fallback (P = 12 order-5 t-design)
        let cfg_rff = KrrConfig {
            exact_cholesky_threshold: 100,
            fallback: FallbackStrategy::SphericalTDesignRff { directions: 12 },
            rff_num_frequencies: 32,
            lambda: 1e-2,
            ..cfg_exact
        };
        let model_rff = ContinuousWaveKrr::fit_moving_mic(&data, &cfg_rff).expect("rff");
        assert_eq!(
            model_rff.strategy_used(),
            SolverStrategyUsed::SphericalTDesignRff
        );

        // Evaluate at held-out center position
        let eval_pos = [0.02, -0.02, 0.0];
        let gt: Vec<f64> = (0..period_l)
            .map(|l| {
                let t = l as f64 / sr;
                (omega * (t - eval_pos[0] / c)).cos()
            })
            .collect();
        let pred_exact = model_exact.evaluate_periodic_pressure(eval_pos, period_l);
        let pred_blocked = model_blocked.evaluate_periodic_pressure(eval_pos, period_l);
        let pred_rff = model_rff.evaluate_periodic_pressure(eval_pos, period_l);

        let nmse = |pred: &[f64]| -> f64 {
            let num: f64 = pred
                .iter()
                .zip(gt.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum();
            let den: f64 = gt.iter().map(|b| b * b).sum();
            num / den
        };
        assert!(nmse(&pred_exact) < 0.05, "exact nmse={}", nmse(&pred_exact));
        assert!(
            nmse(&pred_blocked) < 0.08,
            "blocked nmse={}",
            nmse(&pred_blocked)
        );
        assert!(nmse(&pred_rff) < 0.15, "rff nmse={}", nmse(&pred_rff));
    }

    #[test]
    fn spherical_7_design_has_zero_harmonics_through_degree_7() {
        let legendre = |l: usize, t: f64| -> f64 {
            if l == 0 {
                return 1.0;
            }
            if l == 1 {
                return t;
            }
            let mut p0 = 1.0;
            let mut p1 = t;
            for k in 2..=l {
                let p2 = ((2 * k - 1) as f64 * t * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            p1
        };
        let n = SPHERICAL_DESIGN_P32.len() as f64;
        for l in 1..=7 {
            let mut sum = 0.0_f64;
            for a in &SPHERICAL_DESIGN_P32 {
                for b in &SPHERICAL_DESIGN_P32 {
                    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                    sum += legendre(l, dot);
                }
            }
            assert!(
                (sum / (n * n)).abs() < 1e-8,
                "degree {l} residual {}",
                sum / (n * n)
            );
        }
    }

    #[test]
    fn default_12000_threshold_triggers_fallback_and_deconvolves_periodic_rir() {
        let sr = 1200.0;
        let c = 343.0;
        let period_l = 60; // 0.05 s
        let n = 12_060; // > default exact_cholesky_threshold (12_000)
        let omega = 2.0 * PI * 60.0;
        let mut positions = Vec::with_capacity(n);
        let mut pressures = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / sr;
            let pos = [0.15 * (2.0 * PI * 0.5 * t).sin(), 0.0, 0.0];
            let t_mod = (i % period_l) as f64 / sr;
            positions.push(pos);
            pressures.push((omega * (t_mod - pos[0] / c)).cos());
        }
        let data = MovingMicData {
            positions: &positions,
            pressures: &pressures,
            period_samples: period_l,
        };
        let cfg = KrrConfig {
            sample_rate_hz: sr,
            f_max_hz: Some(80.0),
            fallback: FallbackStrategy::SphericalTDesignRff { directions: 12 },
            rff_num_frequencies: 8,
            ..KrrConfig::default()
        };
        let model = ContinuousWaveKrr::fit_moving_mic(&data, &cfg).expect("large-N RFF");
        assert_eq!(
            model.strategy_used(),
            SolverStrategyUsed::SphericalTDesignRff
        );
        assert_eq!(model.num_observations(), n);

        // Verify periodic deconvolution on a known delayed impulse response
        let mut source = vec![0.0_f64; period_l];
        source[0] = 1.0;
        source[1] = 0.5;
        let mut h_true = vec![0.0_f64; period_l];
        h_true[4] = 0.8;
        h_true[10] = -0.3;
        let mut p_conv = vec![0.0_f64; period_l];
        for i in 0..period_l {
            for j in 0..period_l {
                p_conv[(i + j) % period_l] += h_true[i] * source[j];
            }
        }
        let h_rec = ContinuousWaveKrr::deconvolve_periodic_rir(&p_conv, &source, 1e-12)
            .expect("deconvolve");
        for (a, b) in h_rec.iter().zip(h_true.iter()) {
            assert!((a - b).abs() < 1e-9);
        }
    }
}
