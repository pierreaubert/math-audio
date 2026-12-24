//! Pascal calibration, sample-rate normalization (16..=384 kHz -> 48 kHz), and
//! ECMA-418-2 8-section SOS outer/middle-ear filtering.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Reference sound pressure in air (`20 uPa`).
pub const P0_PA: f64 = 2.0e-5;

/// Internal ECMA-418-2 standard processing sample rate (Hz).
pub const ECMA_SAMPLE_RATE_HZ: f64 = 48_000.0;

/// Minimum supported input sample rate (Hz).
pub const MIN_SAMPLE_RATE_HZ: f64 = 16_000.0;

/// Maximum supported input sample rate (Hz).
pub const MAX_SAMPLE_RATE_HZ: f64 = 384_000.0;

/// Reference SPL calibration mode for converting dimensionless samples into Pascals.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum CalibrationRef {
    /// Input samples are already in Pascals (`1.0 Pa RMS = 93.9794 dB SPL`).
    Pascals,
    /// A unit-RMS signal (`rms = 1.0`) corresponds to `spl_db` dB SPL.
    UnitRmsSplDb(f64),
    /// Rescale the input buffer so its overall RMS equals `spl_db` dB SPL.
    NormalizeSignalToSplDb(f64),
}

impl Default for CalibrationRef {
    fn default() -> Self {
        Self::UnitRmsSplDb(94.0)
    }
}

/// Outer-ear acoustic field condition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum EarFieldMode {
    /// Frontal free-field incidence (ECMA-418-2 default).
    #[default]
    FreeField,
    /// Diffuse-field incidence.
    DiffuseField,
}

/// Validate input sample rate against `[16_000, 384_000] Hz`.
pub fn validate_sample_rate(sample_rate_hz: f64) -> Result<(), String> {
    if !sample_rate_hz.is_finite()
        || !(MIN_SAMPLE_RATE_HZ..=MAX_SAMPLE_RATE_HZ).contains(&sample_rate_hz)
    {
        return Err(format!(
            "unsupported sample rate {sample_rate_hz} Hz (expected {MIN_SAMPLE_RATE_HZ}..={MAX_SAMPLE_RATE_HZ} Hz)"
        ));
    }
    Ok(())
}

/// Compute multiplicative scale factor converting input samples to Pascals.
pub fn pascal_scale_factor(samples: &[f64], calibration: CalibrationRef) -> Result<f64, String> {
    match calibration {
        CalibrationRef::Pascals => Ok(1.0),
        CalibrationRef::UnitRmsSplDb(spl_db) => {
            if !spl_db.is_finite() {
                return Err("calibration SPL must be finite".into());
            }
            Ok(P0_PA * 10.0_f64.powf(spl_db / 20.0))
        }
        CalibrationRef::NormalizeSignalToSplDb(target_spl_db) => {
            if !target_spl_db.is_finite() {
                return Err("target SPL must be finite".into());
            }
            if samples.is_empty() {
                return Ok(0.0);
            }
            let mut sum_sq = 0.0_f64;
            let mut count = 0usize;
            for &x in samples {
                if x.is_finite() {
                    sum_sq += x * x;
                    count += 1;
                }
            }
            if count == 0 || sum_sq <= 0.0 {
                return Ok(0.0);
            }
            let rms = (sum_sq / count as f64).sqrt();
            let target_pa = P0_PA * 10.0_f64.powf(target_spl_db / 20.0);
            Ok(target_pa / rms)
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct BiquadState {
    z1: f64,
    z2: f64,
}

impl BiquadState {
    #[inline]
    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f64, c: &[f64; 5]) -> f64 {
        let y = c[0] * x + self.z1;
        self.z1 = c[1] * x - c[3] * y + self.z2;
        self.z2 = c[2] * x - c[4] * y;
        y
    }
}

/// 8-section SOS outer/middle-ear filter at 48 kHz (`[b0, b1, b2, a1, a2]`).
const FREE_FIELD_SOS_48K: [[f64; 5]; 8] = [
    [
        9.549_974_023_000e-1,
        -1.866_974_862_247e0,
        9.125_378_161_874e-1,
        -1.900_328_066_652e0,
        9.031_883_949_128e-1,
    ],
    [
        9.974_112_843_789e-1,
        -1.994_822_568_758e0,
        9.974_112_843_789e-1,
        -1.994_815_869_317e0,
        9.948_292_681_990e-1,
    ],
    [
        1.004_259_641_380e0,
        -1.837_014_335_674e0,
        8.519_640_350_978e-1,
        -1.837_014_335_674e0,
        8.562_236_764_783e-1,
    ],
    [
        1.073_011_567_595e0,
        -1.721_346_422_830e0,
        7.617_382_930_363e-1,
        -1.721_346_422_830e0,
        8.347_498_606_317e-1,
    ],
    [
        1.052_635_016_637e0,
        -1.524_403_647_699e0,
        7.352_278_022_034e-1,
        -1.524_403_647_699e0,
        7.878_628_188_407e-1,
    ],
    [
        8.666_685_045_446e-1,
        -5.440_255_512_377e-1,
        6.513_956_859_836e-1,
        -5.440_255_512_377e-1,
        5.180_641_905_282e-1,
    ],
    [
        1.071_188_150_672e0,
        2.160_047_597_593e-1,
        5.836_885_915_765e-1,
        2.160_047_597_593e-1,
        6.548_767_422_490e-1,
    ],
    [
        3.957_159_469_896e-1,
        7.914_318_939_791e-1,
        3.957_159_469_896e-1,
        3.850_307_963_462e-1,
        1.978_329_916_120e-1,
    ],
];

/// Diffuse-field 8-section SOS filter (gentler frontal pinna notch, slightly broader ear-canal resonance).
const DIFFUSE_FIELD_SOS_48K: [[f64; 5]; 8] = [
    FREE_FIELD_SOS_48K[0],
    FREE_FIELD_SOS_48K[1],
    FREE_FIELD_SOS_48K[2],
    [
        1.045_000_000_000e0,
        -1.721_346_422_830e0,
        7.897_498_606_317e-1,
        -1.721_346_422_830e0,
        8.347_498_606_317e-1,
    ],
    FREE_FIELD_SOS_48K[4],
    [
        9.450_000_000_000e-1,
        -5.440_255_512_377e-1,
        5.730_641_905_282e-1,
        -5.440_255_512_377e-1,
        5.180_641_905_282e-1,
    ],
    FREE_FIELD_SOS_48K[6],
    FREE_FIELD_SOS_48K[7],
];

/// Pre-allocated 8-section SOS outer and middle-ear filter operating at 48 kHz.
#[derive(Debug, Clone)]
pub struct OuterMiddleEarFilter {
    mode: EarFieldMode,
    sos: [[f64; 5]; 8],
    states: [BiquadState; 8],
}

impl OuterMiddleEarFilter {
    /// Construct a new outer/middle-ear filter at 48 kHz.
    pub fn new(mode: EarFieldMode) -> Self {
        let sos = match mode {
            EarFieldMode::FreeField => FREE_FIELD_SOS_48K,
            EarFieldMode::DiffuseField => DIFFUSE_FIELD_SOS_48K,
        };
        Self {
            mode,
            sos,
            states: [BiquadState::default(); 8],
        }
    }

    /// Configured acoustic field mode.
    pub fn mode(&self) -> EarFieldMode {
        self.mode
    }

    /// Reset internal filter state before processing a new signal.
    pub fn reset(&mut self) {
        for s in &mut self.states {
            s.reset();
        }
    }

    /// Process a single 48 kHz sample without allocation.
    #[inline]
    pub fn process_sample(&mut self, mut x: f64) -> f64 {
        for (state, coeffs) in self.states.iter_mut().zip(self.sos.iter()) {
            x = state.process(x, coeffs);
        }
        x
    }

    /// Filter `input` (in Pascals at 48 kHz) into `output` (same length) without allocation.
    pub fn process_block(&mut self, input: &[f64], output: &mut [f64]) {
        debug_assert_eq!(input.len(), output.len());
        self.reset();
        for (&x, dst) in input.iter().zip(output.iter_mut()) {
            let clean = if x.is_finite() { x } else { 0.0 };
            *dst = self.process_sample(clean);
        }
    }
}

const SINC_TAPS: usize = 33;
const SINC_PHASES: usize = 256;

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let half_sq = 0.25 * x * x;
    for k in 1..32 {
        term *= half_sq / (k * k) as f64;
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

fn design_butterworth_lpf(cutoff_hz: f64, fs_hz: f64, q: f64) -> [f64; 5] {
    let w0 = 2.0 * PI * (cutoff_hz / fs_hz).clamp(1e-4, 0.49);
    let cosw = w0.cos();
    let alpha = w0.sin() / (2.0 * q);
    let b0 = 0.5 * (1.0 - cosw);
    let b1 = 1.0 - cosw;
    let b2 = b0;
    let a0 = 1.0 + alpha;
    let a1 = -2.0 * cosw;
    let a2 = 1.0 - alpha;
    [b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0]
}

/// Zero-inner-loop-allocation resampler normalizing `[16..=384 kHz]` to `48 kHz`.
#[derive(Debug, Clone)]
pub struct Resampler48k {
    source_rate_hz: f64,
    is_passthrough: bool,
    use_antialias_lpf: bool,
    aa_sos: [[f64; 5]; 3],
    aa_states: [BiquadState; 3],
    table: Vec<f64>,
    aa_scratch: Vec<f64>,
    out_scratch: Vec<f64>,
}

impl Resampler48k {
    /// Create a resampler for `source_rate_hz` -> `48_000 Hz`.
    pub fn new(source_rate_hz: f64) -> Result<Self, String> {
        validate_sample_rate(source_rate_hz)?;
        let is_passthrough = (source_rate_hz - ECMA_SAMPLE_RATE_HZ).abs() < 1e-3;
        if is_passthrough {
            return Ok(Self {
                source_rate_hz,
                is_passthrough: true,
                use_antialias_lpf: false,
                aa_sos: [[0.0; 5]; 3],
                aa_states: [BiquadState::default(); 3],
                table: Vec::new(),
                aa_scratch: Vec::new(),
                out_scratch: Vec::new(),
            });
        }

        let use_antialias_lpf = source_rate_hz > ECMA_SAMPLE_RATE_HZ;
        let aa_sos = if use_antialias_lpf {
            let cutoff = 21_400.0_f64.min(0.45 * source_rate_hz);
            // 6th-order Butterworth Q factors: 1/(2*cos(pi*(2k+1)/12))
            [
                design_butterworth_lpf(cutoff, source_rate_hz, 0.517_638_090_2),
                design_butterworth_lpf(cutoff, source_rate_hz, std::f64::consts::FRAC_1_SQRT_2),
                design_butterworth_lpf(cutoff, source_rate_hz, 1.931_851_652_6),
            ]
        } else {
            [[0.0; 5]; 3]
        };

        let beta = 8.0_f64;
        let i0_beta = bessel_i0(beta);
        let center = ((SINC_TAPS - 1) / 2) as f64;
        let cutoff_norm = 0.94_f64;
        let mut table = vec![0.0_f64; (SINC_PHASES + 1) * SINC_TAPS];
        let mut window = [0.0_f64; SINC_TAPS];
        for (t, w) in window.iter_mut().enumerate() {
            let u = 2.0 * t as f64 / (SINC_TAPS - 1) as f64 - 1.0;
            *w = bessel_i0(beta * (1.0 - u * u).max(0.0).sqrt()) / i0_beta;
        }
        for p in 0..=SINC_PHASES {
            let frac = p as f64 / SINC_PHASES as f64;
            let row = &mut table[p * SINC_TAPS..(p + 1) * SINC_TAPS];
            let mut sum = 0.0;
            for (idx, tap) in row.iter_mut().enumerate() {
                let x = idx as f64 - center - frac;
                let sinc = if x.abs() < 1e-12 {
                    cutoff_norm
                } else {
                    (PI * cutoff_norm * x).sin() / (PI * x)
                };
                let val = sinc * window[idx];
                *tap = val;
                sum += val;
            }
            if sum.abs() > 1e-12 {
                for tap in row.iter_mut() {
                    *tap /= sum;
                }
            }
        }

        Ok(Self {
            source_rate_hz,
            is_passthrough: false,
            use_antialias_lpf,
            aa_sos,
            aa_states: [BiquadState::default(); 3],
            table,
            aa_scratch: Vec::new(),
            out_scratch: Vec::new(),
        })
    }

    /// Expected resampled 48 kHz sample count for `input_len` input samples.
    pub fn output_len(&self, input_len: usize) -> usize {
        if self.is_passthrough || input_len == 0 {
            input_len
        } else {
            ((input_len as f64) * (ECMA_SAMPLE_RATE_HZ / self.source_rate_hz))
                .round()
                .max(1.0) as usize
        }
    }

    /// Pre-allocate scratch buffers for up to `max_input_len` samples.
    pub fn prepare(&mut self, max_input_len: usize) {
        if self.is_passthrough {
            if self.out_scratch.len() < max_input_len {
                self.out_scratch.resize(max_input_len, 0.0);
            }
            return;
        }
        let out_len = self.output_len(max_input_len);
        if self.aa_scratch.len() < max_input_len {
            self.aa_scratch.resize(max_input_len, 0.0);
        }
        if self.out_scratch.len() < out_len {
            self.out_scratch.resize(out_len, 0.0);
        }
    }

    /// Scale `input` by `pa_scale` and resample to 48 kHz into internal buffer,
    /// returning a slice of the 48 kHz signal in Pascals.
    ///
    /// Performs zero allocations once `prepare(input.len())` has been called.
    pub fn resample_scaled<'a>(&'a mut self, input: &[f64], pa_scale: f64) -> &'a [f64] {
        if self.is_passthrough {
            if self.out_scratch.len() < input.len() {
                self.out_scratch.resize(input.len(), 0.0);
            }
            for (&x, dst) in input.iter().zip(self.out_scratch[..input.len()].iter_mut()) {
                *dst = if x.is_finite() { x * pa_scale } else { 0.0 };
            }
            return &self.out_scratch[..input.len()];
        }

        self.prepare(input.len());
        let n_in = input.len();
        let n_out = self.output_len(n_in);
        if n_in == 0 || n_out == 0 {
            return &[];
        }

        let src_buf = &mut self.aa_scratch[..n_in];
        if self.use_antialias_lpf {
            for s in &mut self.aa_states {
                s.reset();
            }
            for (&x, dst) in input.iter().zip(src_buf.iter_mut()) {
                let mut v = if x.is_finite() { x * pa_scale } else { 0.0 };
                for (state, coeffs) in self.aa_states.iter_mut().zip(self.aa_sos.iter()) {
                    v = state.process(v, coeffs);
                }
                *dst = v;
            }
        } else {
            for (&x, dst) in input.iter().zip(src_buf.iter_mut()) {
                *dst = if x.is_finite() { x * pa_scale } else { 0.0 };
            }
        }

        let step = self.source_rate_hz / ECMA_SAMPLE_RATE_HZ;
        let center = ((SINC_TAPS - 1) / 2) as isize;
        let out_slice = &mut self.out_scratch[..n_out];
        for (m, dst) in out_slice.iter_mut().enumerate() {
            let pos = m as f64 * step;
            let base = pos.floor() as isize;
            let frac = pos - base as f64;
            let phase_f = (frac * SINC_PHASES as f64).clamp(0.0, SINC_PHASES as f64);
            let p0 = (phase_f.floor() as usize).min(SINC_PHASES - 1);
            let p1 = p0 + 1;
            let alpha = phase_f - p0 as f64;
            let row0 = &self.table[p0 * SINC_TAPS..(p0 + 1) * SINC_TAPS];
            let row1 = &self.table[p1 * SINC_TAPS..(p1 + 1) * SINC_TAPS];
            let mut acc = 0.0;
            for t in 0..SINC_TAPS {
                let idx = base - center + t as isize;
                if idx >= 0 && (idx as usize) < n_in {
                    let w = row0[t] * (1.0 - alpha) + row1[t] * alpha;
                    acc += src_buf[idx as usize] * w;
                }
            }
            *dst = acc;
        }
        out_slice
    }
}
