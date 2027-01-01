# Contract: `math-analog` coloration models, physical solvers, and real-time guarantees

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Parent spec:** [spec.md](../spec.md)
* **Crate:** `math-analog` (`lib`: `math_audio_analog`, `crates/math-analog/`)

## 1. Public Rust API surface { #api-surface }

`math-analog` resides at Layer 1 of `math-audio` and depends only on `math-dsp`, `math-iir-fir`, `rustfft`, and `thiserror` in its default real-time configuration. The optional `fitting` feature gates `math-optimisation`, `ndarray`, and `serde` strictly for offline capture fitting.

### 1.1 Real-time processor contract and nine model families { #realtime-contract }

```rust
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProcessSpec {
    pub sample_rate: f32,
    pub channels: usize,
    pub max_block_frames: usize,
}

pub trait AnalogProcessor {
    fn prepare(&mut self, spec: ProcessSpec) -> Result<(), AnalogError>;
    fn reset(&mut self);
    fn process_interleaved(&mut self, samples: &mut [f32], frames: usize) -> Result<(), AnalogError>;
    fn latency_samples(&self) -> usize; // Always 0 for base-rate models
}

pub enum AnalogModel {
    Harmonics(HarmonicModel),         // ID 0: HARMONICS_ID
    Static(StaticColorModel),         // ID 1: STATIC_ID
    Hammerstein(HammersteinModel),    // ID 2: HAMMERSTEIN_ID (generic_coloration preset via from_id)
    Tape(TapeModel),                  // ID 3: TAPE_ID
    Transformer(TransformerModel),    // ID 4: TRANSFORMER_ID
    ConsolePreamp(ConsolePreampModel),// ID 5: CONSOLE_PREAMP_ID
    DiodeClipper(DiodeClipperModel),  // ID 6: DIODE_CLIPPER_ID
    TriodeStage(TriodeStageModel),    // ID 7: TRIODE_STAGE_ID
    ToneStack(ToneStackModel),        // ID 8: TONE_STACK_ID
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AntiAliasing { Off, Adaa1, Adaa2 }
```

| ID | Variant / Struct | Core equation / topology | Controls and structural settings |
| :---: | :--- | :--- | :--- |
| `0` | `HarmonicModel` | `u = tanh(drive * x + bias)`, `v = u + h2 * (2u^2 - 1) + h3 * (4u^3 - 3u)` | `drive_db [-60, 36]`, `h2_db [-120, 12]`, `h3_db [-120, 12]`, `output_gain_db [-60, 24]`, `character [0, 1]`, `amount`, `mix`, `AntiAliasing` |
| `1` | `StaticColorModel` | `TanhStyle`: `tanh(z)`, `SoftClipStyle`: `z / (1 + \|z\|)`, `HardClipStyle`: `clamp(z, -1, 1)` | `curve`, `drive_db`, `output_gain_db`, `character`, `amount`, `mix`, `AntiAliasing` (`Off` batch uses `math_audio_dsp::simd`) |
| `2` | `HammersteinModel` | `y[n] = sum_{k=1..=5} H_k { gain_k * T_k(tanh(drive * pre(x[n]) + bias)) }` | `1..=5` `HammersteinBranch` (one-pole) or `HammersteinBiquadBranch` (SOS), optional `HammersteinPreFilter`, `AntiAliasing` |
| `3` | `TapeModel` | `e[n]` (`8 ms`), `m[n]` (`80 ms`), `tanh(u + 0.25 * char * e * m)` + hysteresis + head-bump + HF loss + 2-shelf EQ | `HysteresisMode` (`Off`, `BoundedLoop`, `JilesAtherton`), `head_bump`, `hf_loss`, `TapeEqCurve` (`1..=32` pts), `DefectConfig` |
| `4` | `TransformerModel` | `Stylized` leaky flux or `Flux` `4 * tanh((f + (1 - a_f)u) / 4)` (`120 ms`), `tanh(0.7u + 0.3q + 0.15 * char * (u - f))` | `TransformerMode` (`Stylized`, `Flux`), `AntiAliasing`, `DefectConfig`, `StatefulControls` |
| `5` | `ConsolePreampModel` | `35 Hz` HP -> asymmetric `tanh` -> bias-free `5/80 ms` attack/release compression -> `min(0.35 f_s, 18 kHz)` LP | `input_gain_db [-60, 36]`, `output_gain_db [-60, 24]`, `output_trim_db [-24, 24]`, `compression [0, 1]`, `asymmetry [0, 1]`, `DefectConfig` |
| `6` | `DiodeClipperModel` | Series `10 kOhm` + shunt trapezoidal `C` + antiparallel Shockley diodes (`2 I_s sinh(V / (N V_t))`), `<= 64`-iter Newton | `corner_hz [20, 20_000]` (`10 kHz` default), `DiodeFlavor` (`Silicon`, `Germanium`), `solve_stats() -> (u64, u64)`, `DefectConfig` |
| `7` | `TriodeStageModel` | `8 Hz` HP -> Koren 12AX7A (`350 V`, `150 kOhm || 1 MOhm`, `-1.5 V` bias) Hermite [LUT](#glossary-lut) / `<= 64`-iter Newton -> `/ gain` -> `8 Hz` HP | `drive_db`, `output_gain_db`, `amount`, `mix`, `plate_curve_table()`, `gain_magnitude()`, `solve_stats()`, `DefectConfig` |
| `8` | `ToneStackModel` | Yeh [FMV](#glossary-fmv)/[TMB](#glossary-tmb) `6x6` conductance reduction -> `3`-state bilinear filter `x' = A_d x + B_d u`, `y = C_d x + D_d u` | `treble`, `mid`, `bass [0, 1]`, `ToneStackValues` (`Schematic59`, `Production`), `output_gain_db`, `amount`, `mix`, `DefectConfig` |

### 1.2 Physical circuit engines, Hermite ADAA LUTs, and polyphase oversamplers { #physical-engines }

```rust
// Port-adapted Wave Digital Filters (wdf.rs)
pub trait WdfPort {
    fn port_resistance(&self) -> f64;
    fn accept_incident(&mut self, a: f64);
    fn reflected(&self) -> f64;
    fn reset(&mut self);
}
pub struct WdfDiodeClipper { /* Parallel(ResistiveVoltageSource, Capacitor) + Shockley root, <= 24 Newton steps */ }

// Const-generic Nodal DK-Method engine (dk.rs)
pub struct DkCircuit<const S: usize, const N: usize> {
    pub a: [[f64; S]; S], pub b: [f64; S], pub c: [[f64; N]; S],
    pub d: [[f64; S]; N], pub e: [f64; N], pub k: [[f64; N]; N],
    pub l: [f64; S], pub m: f64, pub n_out: [f64; N],
    // Private state: [f64; S], v_last: [f64; N]
}
impl<const S: usize, const N: usize> DkCircuit<S, N> {
    pub fn process_sample<F>(&mut self, u: f64, nl_law: F) -> f64
    where F: FnMut(&[f64; N]) -> ([f64; N], [[f64; N]; N]);
}

// Physical V/f Faraday magnetic transformer core (faraday.rs)
pub struct FaradayCoreModel { /* Phi[n] = r_leak Phi[n-1] + (T/2)(v[n] + v[n-1]), i_m = Phi/L0 + c_sat Phi sinh^2(Phi/Phi0) */ }

// Cubic Hermite ADAA1 / tent-kernel ADAA2 LUTs and dry delay aligner (hermite_lut.rs)
pub struct HermiteAdaaTable { /* 5-pt Gauss-Legendre F1 + exact Hermite F2 */ }
pub struct HermiteAdaaProcessor { /* GL2 fallback |dx| < 1e-4*(1+|x|), GL3 fallback |dx| < max(2*dx_lut, 1e-3*(1+|x|)) */ }
pub enum DryDelayAligner { None, HalfSample { x_prev: f64, y_prev: f64 }, OneSample { z1: f64 } }

// Stateful ADAA1 implicit RC diode clipper (stateful_adaa.rs) & 2x/4x HIIR polyphase oversamplers (oversample.rs)
pub struct StatefulAdaaDiodeClipper { /* Secant current (F1(v) - F1(v_prev))/(v - v_prev), optional 1-tap HF compensator */ }
pub struct HalfBand2x { /* 4+4 cascaded 1st-order allpass polyphase branches, zero heap allocation */ }
pub struct Oversampler4x { /* Two cascaded HalfBand2x stages */ }
```

### 1.3 Offline analysis, synchronized swept-sine, and feature-gated fitting { #offline-apis }

```rust
// Offline spectral & loudness analysis (analysis/)
pub fn measure_harmonics_windowed(samples: &[f32], sample_rate: f32, fundamental_hz: f32, max_order: usize, window: WindowKind) -> Result<HarmonicReport, SpectralError>;
pub fn measure_two_tone_imd_windowed(samples: &[f32], sample_rate: f32, tone_a_hz: f32, tone_b_hz: f32, max_order: usize, window: WindowKind) -> Result<IntermodulationReport, SpectralError>;
pub fn measure_transient(samples: &[f32], sample_rate: f32) -> Result<TransientReport, SpectralError>;
pub fn compare_alias_reference(base_rate: &[f32], high_rate: &[f32], factor: usize) -> Result<AliasReferenceReport, SpectralError>;
pub fn level_match_candidate(reference: &[f32], candidate: &[f32], sample_rate: u32, channels: usize, peak_ceiling: f32) -> Result<LevelMatchReport, SpectralError>;

// Novak (2015) synchronized exponential swept-sine (swept_sine.rs)
pub struct SynchronizedSweep { pub f1_hz: f64, pub f2_hz: f64, pub sample_rate: f64, pub rate_l: f64, pub n_samples: usize }
pub fn harmonics_to_monomial_branches(harmonics: &[Vec<f64>]) -> Vec<Vec<f64>>;
pub fn shifted_chebyshev(order: usize, x: f64) -> f64;

// Offline DE -> LM Hammerstein identification (#[cfg(feature = "fitting")], fitting.rs)
pub fn fit_hammerstein(dataset: &FitDataset, options: &FitOptions) -> Result<FitReport, FittingError>;
```

## 2. Mathematical invariants and Wolfram golden tolerances { #math-invariants }

1. **Calibration and safety rails:**
   * Nominal operating level: `DEFAULT_REFERENCE_LEVEL_DBFS = -18.0` (`0 VU = -18 dBFS`).
   * Callback input guard: `sanitize_sample(x)` maps non-finite inputs to `0.0` and clamps finite spikes to `[-16.0, +16.0]` (`+24.08 dBFS`).
   * Callback output guard: `DcBlocker` (`R = exp(-2 * pi * 20.0 / f_s)`) zeroes its history and outputs `0.0` on non-finite intermediates, recovering on the next finite sample, followed by `finite_output(y)` clamping to `[-128.0, +128.0]` (`+42.14 dBFS`) and flushing `|y| < f32::MIN_POSITIVE` to `0.0`.
2. **Control smoothing and partition independence:**
   * `ControlSmoother` updates `current = target + coeff * (current - target)` with `coeff = exp(-1 / (0.001 * time_ms * f_s))`, snapping to `target` when `|current - target| <= max(1e-6, 4 * f32::EPSILON * |target|)` and caching `db_to_gain(db)` across constant-target samples.
   * Partition invariant: processing `N` frames in one call MUST produce bit-identical `f32` samples to any partition `N = sum_i n_i` (`1 <= n_i <= max_block_frames`), including across smoother settling boundaries in `AntiAliasing::Off`, `Adaa1`, and `Adaa2` modes.
3. **Wolfram symbolic oracle tolerances (`crates/math-qa/tests/wolfram_analog_*.rs`):**

| Wolfram QA case ID | Tested solver or mathematical path | Oracle tolerance |
| :--- | :--- | :--- |
| `math-qa.analog-circuits.v1` (diode) | `WdfDiodeClipper` and `DkCircuit::<1, 1>::rc_shunt_nonlinear` vs `FindRoot` | `<= 1e-10 V` absolute error |
| `math-qa.analog-circuits.v1` (triode) | `TriodeStageModel::plate_curve_table()` vs Koren 12AX7A `FindRoot` | `<= 0.02 V` absolute error |
| `math-qa.analog-faraday-core.v1` | `FaradayCoreModel` `v_out` and `flux` across `50 Hz`, `1000 V`, `1500 V @ 8 kHz` | `<= 1e-9` relative error |
| `math-qa.analog-hammerstein-ad2.v1` | `HammersteinModel` (`Adaa2`, orders `1..=5`, `1e-12..1e-4` small steps) | `<= 1e-6` absolute error |
| `math-qa.analog-harmonics-ad2.v1` | `HarmonicModel` (`Adaa2` tent-kernel + `20 Hz` `DcBlocker` + `dilog_neg` guard) | `<= 1.5e-5` absolute error |
| `math-qa.analog-hermite-adaa2.v1` | `HermiteAdaaProcessor` (`process_adaa1`, `process_adaa2` on `512`-interval `tanh`) | `<= 1e-5` absolute error |
| `math-qa.analog-hermite-extreme.v1` | `HermiteAdaaProcessor` boundary-straddling (`±10`) and huge (`1e200`) inputs | `<= 1e-5` relative (`1e-7` near `0`) |
| `math-qa.analog-jiles-atherton.v1` | `HysteresisState` (`JilesAtherton` 4-substep midpoint + post-`NaN`/`Inf` recovery) | `<= 1e-4` absolute error |
| `math-qa.analog-effects-edge.v1` | `TapeEqCurve` (`1e-25..1e25 Hz`), `PowerSupplySag`, `SlewRateLimiter`, `DefectState` | `<= 1e-5` absolute error |
| `math-qa.analog-distortion.v1` | `measure_harmonics`, `HarmonicReport::distortion`, `1e20` overflow, order-`127` folding | `<= 1e-5` ratio (`1e-2 Hz` fold) |
| `math-qa.analog-window-chirp.v1` | Small-`N` (`N >= 1`) window coherent gain and `deconvolve_log_chirp` | `<= 1e-5` absolute error |
| `math-qa.halfband-response.v1` | `HalfBand2x::downsample` polyphase magnitude across normalized frequencies | `<= 2e-3` absolute amplitude error |
| `math-qa.synchronized-sweep.v1` | `SynchronizedSweep::deconvolve_harmonics` (`-j` even rotation) + monomial inversion | `<= 0.05` normalized peak error |

## 3. Real-time memory, complexity, and SIMD parity rules { #realtime-and-simd }

1. **Zero steady-state allocation boundary:** `AnalogProcessor::prepare(spec)` is the sole heap-allocation boundary. Once prepared, `process_interleaved`, `reset`, and live parameter setters (`set_drive_db`, `set_output_gain_db`, `set_character`, `set_amount`, `set_mix`, `set_anti_aliasing`, `set_curve`, `set_pre_filter`, `set_hysteresis`, `set_head_bump`, `set_hf_loss_amount`, `set_envelope_time_ms`, `set_memory_time_ms`, `set_mode`, `set_corner_hz`, `set_flavor`, `set_treble`, `set_mid`, `set_bass`, `set_values`) MUST perform `0` heap allocations and `0` reallocations.
2. **Thread-affine Flush-to-Zero ([FTZ](#glossary-ftz)):** Every `AnalogProcessor::process_interleaved` entry point MUST bind `let _ftz = math_audio_iir_fir::denormals::ScopedFlushToZero::new()` (`!Send + !Sync`, Rule `MA-2`) for the callback scope so internal `Biquad::process` stages and state-space recurrences execute with hardware FTZ/DAZ armed.
3. **Asymptotic per-callback time bounds (`F` frames, `C` channels):**
   * `HarmonicModel`, `StaticColorModel`, `TapeModel`, `TransformerModel`, `ConsolePreampModel`: `O(F * C)` fixed constant-operation count (`<= 4` hysteresis substeps in `TapeModel`).
   * `HammersteinModel`: `O(F * C * B)` with `1 <= B <= 5` branches.
   * `ToneStackModel`: `O(F)` `6x6`/`3x3` knob retune shared across all `C` channels when knobs move (`0` matrix inversions when knobs are settled) plus `O(F * C)` `3`-state matrix-vector multiplies.
   * `DiodeClipperModel` and `TriodeStageModel`: `O(F * C)` worst-case bounded by `SOLVER_MAX_ITERATIONS = 64`, with `O(1)` cubic Hermite LUT evaluation across the full driven range `[-1024, +1024] V` in `TriodeStageModel` and asymptotic logarithmic Newton initialization (`<= 6` iterations) in `DiodeClipperModel`.
   * Real-time CPU budget gate: worst-case CPU time across all `9` models and `1, 2, 6, 12` channels MUST stay `<= 25%` of callback duration (`<= 10.667 ms` for `2,048` frames at `48 kHz`).
4. **SIMD vs scalar equivalence (Rule `MA-3`):** `StaticColorModel` (`SoftClipStyle`, `HardClipStyle`, `TanhStyle`) and `HammersteinModel` (`chebyshev_basis_simd`, orders `1..=5`) delegate to runtime-dispatched `math_audio_dsp::simd` kernels with pure-Rust scalar fallbacks respecting `x86-64-v2`, and MUST match scalar per-frame evaluation bit-exactly (or within `<= 2` `f32` ulps where FMA is contracted, while preserving bit-exact partition independence within any single machine).

## 4. Discovered correctness and performance gaps { #discovered-gaps }

| Gap ID | File path and symbol | Concrete defect discovered in baseline | Constitutional / performance impact | Target remediation |
| :--- | :--- | :--- | :--- | :--- |
| `GAP-ANA-01` | `crates/math-analog/src/dk.rs` (`DkCircuit::process_sample`, `rc_shunt_nonlinear`, `solve_small_linear`, lines 63-224) | `process_sample` does not check `u.is_finite()`. When `res[i]` is `NaN`, `max_res = (0.0_f64).max(NaN)` yields `0.0 < 1e-13`, breaking out of the Newton loop on iteration `0` as "converged" and writing `NaN` permanently into `self.state` and `self.v_last`. `solve_small_linear` tests `max_abs <= 1e-18` (`false` on `NaN`). `rc_shunt_nonlinear` with `sample_rate = +Inf` or `c_farad = +Inf` produces `2 * Inf * 0 = NaN` in `a` and `c`. | Violates Tier 1 Principle 2 and Rule `MA-1` (permanent `NaN` state poisoning and fake solver convergence). | Sanitize non-finite `u` to `0.0`, replace `max_res` / `max_abs` checks with `!val.is_finite()` fail-safe guards that reject `NaN` steps and preserve finite `state`/`v_last`, and clamp `r_ohm`, `c_farad`, `sample_rate` to finite positive intervals in `rc_shunt_nonlinear`. |
| `GAP-ANA-02` | `crates/math-analog/src/wdf.rs` (lines 45-186, 355-387), `src/stateful_adaa.rs` (lines 35-139), `src/oversample.rs` (lines 28-181), `src/hermite_lut.rs` (lines 629-645) | `WdfDiodeClipper::process_sample`, `StatefulAdaaDiodeClipper::process_sample`, `HalfBand2x`, `Oversampler4x`, and `DryDelayAligner::HalfSample` lack non-finite input/closure sanitization, permanently poisoning `WdfCapacitor.z`, `s_cap`/`v_prev`/`f1_prev`, and all `16..32` `Allpass1` states on one `NaN`/`Inf` sample. `Wdf*` constructors accept `+Infinity`, causing `Inf / Inf = NaN` adaptor ratios. | Violates Tier 1 Principle 2 and Rule `MA-1` across four public recursive engines. | Sanitize non-finite inputs and closure returns to `0.0` before updating wave/capacitor/allpass state, recover `Allpass1` and `HalfSample` states on non-finite intermediates, and enforce finite upper/lower bounds on `Wdf*` and `StatefulAdaaDiodeClipper` component parameters. |
| `GAP-ANA-03` | `crates/math-analog/src/hammerstein/hammerstein_model.rs` (`set_pre_filter`, `prepare`, lines 202-224, 410, 432), `hammerstein_pre_filter.rs` | Calling `set_pre_filter` on a prepared `HammersteinModel` (`self.spec.is_some()`) allocates a new `Vec<Option<Biquad<f32>>>` on the heap and discards running biquad delay state. `prepare` allows `frequency_hz == nyquist` (`<=` vs `<`) and `HammersteinPreFilter` exposes unvalidated public fields allowing `NaN`. | Violates Tier 0 Principle 2 (`T0-3` zero steady-state allocation) and Rule `MA-1` (strict Nyquist bound and finiteness). | Pre-allocate one `Biquad<f32>` slot per channel plus an `enabled: bool` flag in `prepare`, update existing biquads in place via `update_params` in `set_pre_filter` with zero allocations, and enforce finite `0 < frequency_hz < nyquist` and `q >= 0`. |
| `GAP-ANA-04` | `crates/math-analog/src/static_color.rs` (`process_off_batch`, `StaticChannelState::process`, lines 185-225, 268-277, 351-360) | In `AntiAliasing::Off`, `process_frame` computes `(driven as f64).tanh() as f32` and `f64` `x / (1 + \|x\|)`, whereas once smoothers enter `1e-6` settle tolerance `process_interleaved` switches at block boundaries to `process_off_batch` (`f32::tanh` and `f32` `softclip_static_simd`) and advances smoothers only once per block instead of `frames` times. | Breaks callback-partition independence (`reference == streamed`) when block boundaries cross smoother settling in `AntiAliasing::Off`. | Align `StaticChannelState::process` (`Off` mode) to `f32` arithmetic matching `softclip_static_simd` / `f32::tanh`, snap or advance smoothers identically across `frames` in `process_off_batch`, and add `AntiAliasing::Off` partition-automation tests. |
| `GAP-ANA-05` | `crates/math-analog/src/lib.rs` and all 9 `AnalogProcessor::process_interleaved` implementations | No `AnalogProcessor::process_interleaved` implementation arms `math_audio_iir_fir::denormals::ScopedFlushToZero::new()`, even though `HammersteinModel`, `ConsolePreampModel`, and `TriodeStageModel` call `Biquad::process` sample-by-sample (which leaves FTZ caller-owned). | Violates Tier 0 Principle 2 ("Callback entry points MUST install FTZ denormal guards bound to the calling thread") and exposes internal IIR states to subnormal traps. | Install `let _ftz = ScopedFlushToZero::new();` at the entry of `AnalogModel::process_interleaved` and each individual model's `process_interleaved` method. |
| `GAP-ANA-06` | `crates/math-analog/src/diode_clipper.rs` (`solve_node`, lines 369-456), `src/triode_stage.rs` (`PLATE_CURVE_TABLE`, `solve_plate`, lines 115-200, 474-533) | `DiodeClipperModel::solve_node` clamps its initial guess to `±0.75 V` with `[-2, 2]` brackets instead of exploiting odd `sign(rhs)` bracketing and logarithmic Shockley knee initialization, crawling dozens of `exp()` steps on transients (3x CI slowdown at 12ch/32f). `TriodeStageModel` LUT only spans `[-16, 16] V`, while `+24.1..+36 dB` drive reaches up to `±1009.5 V`, dropping into a 64-step `powf`/`exp` Newton loop. | Dominates worst-case real-time callback latency across the 9-model matrix (`tests/performance.rs:287`). | Tighten `DiodeClipperModel::solve_node` bracket to `[0, rhs / r_g_lin]` (by sign) with asymptotic `N * V_t * ln(...)` warm-start (`<= 5` iterations), and widen or two-tier `TriodeStageModel`'s precomputed Hermite LUT/asymptotic saturation to cover the full `[-1024, +1024] V` driven range in `O(1)`. |
| `GAP-ANA-07` | `crates/math-analog/src/hermite_lut.rs` (lines 65-67, 133-206), `src/swept_sine.rs` (lines 67-90, 202-254), `src/effects.rs` (lines 244-258, 297-308) | `HermiteAdaaTable::build` allows infinite `x_min`/`x_max` (building an all-`NaN` LUT) and `eval*` propagate `NaN`; `SynchronizedSweep::new` allows `+Infinity` rate/duration (`n_samples = usize::MAX` OOM abort) and `harmonics_to_monomial_branches` panics on unequal vector lengths; `PowerSupplySag` and `SlewRateLimiter` check `.is_nan()` instead of `!is_finite()`. | Violates finite-input validation principles (`MA-1`) and causes panics or rail corruption on `±Infinity` inputs. | Assert finiteness in `HermiteAdaaTable::build` and guard `NaN` in `eval*`; assert finite inputs and bounded `n_samples` in `SynchronizedSweep::new` and min-length clamping in `harmonics_to_monomial_branches`; check `!is_finite()` in `PowerSupplySag` and `SlewRateLimiter`. |
| `GAP-ANA-08` | `crates/math-analog/src/stateful.rs` (lines 341-365, 662-674), `console_preamp.rs` (107), `diode_clipper.rs` (240), `triode_stage.rs` (338), `tone_stack_model.rs` (147), `analysis/measure.rs` (203) | `set_defects` and `set_tape_eq_curve` call `self.prepare(spec)` when already prepared, reallocating `self.channels` and resetting active smoothers. `analysis/measure.rs:203` uses `.expect(...)`, and `guardrails/panic-baseline.json` holds `53` `unwrap_used` and `120` `expect_used`. | Reallocates and resets unrelated smoothers on live defect/EQ edits; leaves `expect` in production library code. | Pre-allocate fixed `MAX_DEFECT_DELAY_SAMPLES` ring storage (or update `DefectState`/`TapeEqState` in place on prepared channels without reallocating or resetting smoothers), replace `measure.rs:203` `.expect` with `fold`, and ratchet `guardrails/panic-baseline.json`. |

---

## Annex A: Glossary and acronyms { #annex-a-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-fmv"></a>**FMV** | Fender-Marshall-Vox. Passive three-capacitor guitar tone-stack topology discretized in `tonestack/`. | [Section 1.1](#realtime-contract) |
| <a id="glossary-ftz"></a>**FTZ** | Flush-to-Zero. Thread-local CPU floating-point mode flushing subnormal values to zero (`ScopedFlushToZero`). | [Section 3](#realtime-and-simd) |
| <a id="glossary-lut"></a>**LUT** | Lookup Table. Precomputed uniform-grid cubic Hermite spline table in `hermite_lut.rs` and `triode_stage.rs`. | [Section 1.1](#realtime-contract) |
| <a id="glossary-tmb"></a>**TMB** | Treble-Mid-Bass. Three-band potentiometer network of an FMV tone stack. | [Section 1.1](#realtime-contract) |
