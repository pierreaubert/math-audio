# Contract: `math-dsp` real-time SIMD, dynamics, FDN, and signal primitives

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Crate:** `math-dsp` (library target `math_audio_dsp` v0.7.0)
* **Specification:** [../spec.md](../spec.md)

## 1. Reverse-engineered Rust API surface { #api-surface }

The real-time sample-processing track of `math-dsp` depends exclusively on `math-iir-fir` inside the workspace Directed Acyclic Graph ([DAG](#glossary-dag)) and exposes six public module groups.

### 1.1 Vectorized kernels and FTZ/DAZ guards (`math_audio_dsp::simd`) { #api-simd }

`ScopedFtz` enforces thread affinity via `PhantomData<*mut ()>`, making it `!Send` and `!Sync` in compliance with Tier 1 Rule MA-2, and sets `MXCSR` bits `15` (Flush-to-Zero, [FTZ](#glossary-ftz)) and `6` (Denormals-Are-Zero, [DAZ](#glossary-daz)) on `x86_64` or `FPCR` bit `24` (`FZ`) on `aarch64`.

```rust
pub struct ScopedFtz { /* saved_mxcsr / saved_fpcr, PhantomData<*mut ()> (!Send + !Sync) */ }
impl ScopedFtz { pub fn new() -> Self; }
pub fn enable_ftz_daz() -> bool;

pub fn flush_denormals_inplace(samples: &mut [f32]);
pub fn flush_denormals_complex_inplace(samples: &mut [Complex<f32>]);

pub fn apply_gain_simd(buffer: &mut [f32], gain: f32);
pub fn apply_per_channel_gain_simd(buffer: &mut [f32], channels: usize, gains: &[f32]);
pub fn scale_add_simd(dst: &mut [f32], src: &[f32], scale: f32);
pub fn scale_add_simd_inplace(data: &mut [f32], scale: f32);
pub fn window_mul_simd(dst: &mut [f32], src: &[f32], window: &[f32]);
pub fn window_mul_simd_inplace(data: &mut [f32], window: &[f32]);
pub fn blend_simd(dst: &mut [f32], prev: &[f32], alpha: f32);

pub fn deinterleave_stereo(input: &[f32], left: &mut [f32], right: &mut [f32]);
pub fn interleave_stereo(left: &[f32], right: &[f32], output: &mut [f32]);
pub fn compute_covariance_simd(
    left: &[Complex<f32>],
    right: &[Complex<f32>],
    start: usize,
    end: usize,
) -> (f32, f32, Complex<f32>);

pub fn complex_mul_add_simd(dst: &mut [Complex<f32>], src: &[Complex<f32>], hrtf: &[Complex<f32>]);
pub fn complex_mul_simd(dst: &mut [Complex<f32>], src: &[Complex<f32>], hrtf: &[Complex<f32>]);
pub fn complex_mul_inplace_simd(dst: &mut [Complex<f32>], hrtf: &[Complex<f32>]);

pub fn chebyshev_basis_simd(input: &[f32], output: &mut [f32], order: usize);
pub fn chebyshev_basis_scalar(input: &[f32], output: &mut [f32], order: usize);
pub fn analog_simd_available() -> bool;
pub fn softclip_static_simd(input: &[f32], output: &mut [f32]);
pub fn hardclip_static_simd(input: &[f32], output: &mut [f32]);
```

### 1.2 Fast math approximations (`math_audio_dsp::fast_math`) { #api-fast-math }

```rust
pub fn fast_log2(x: f32) -> f32;
pub fn fast_log10(x: f32) -> f32;
pub fn fast_ln(x: f32) -> f32;
pub fn fast_exp2(x: f32) -> f32;
pub fn fast_exp(x: f32) -> f32;
pub fn fast_pow10(x: f32) -> f32;
pub fn fast_powf(x: f32, y: f32) -> f32;
pub fn fast_sin(x: f32) -> f32;
pub fn fast_cos(x: f32) -> f32;
pub fn fast_atan2(y: f32, x: f32) -> f32;
```

### 1.3 Antiderivative anti-aliasing (`math_audio_dsp::adaa`) { #api-adaa }

First-order and second-order Antiderivative Anti-Aliasing ([ADAA](#glossary-adaa)) processors store `f64` antiderivative history and expose allocation-free `process(&mut self, x: f32) -> f32`, `process_block(&mut self, buffer: &mut [f32])`, and `reset(&mut self)` methods.

```rust
pub struct Adaa1 { /* f, ad1: fn(f64) -> f64, x_prev: f64, ad1_prev: f64 */ }
pub struct Adaa2 { /* f, ad1, ad2: fn(f64) -> f64, x_prev, ad1_prev, ad2_prev, prev_tail: f64 */ }

pub fn adaa1_tanh() -> Adaa1;
pub fn adaa1_softclip() -> Adaa1;
pub fn adaa1_hardclip() -> Adaa1;
pub fn adaa2_tanh() -> Adaa2;
pub fn adaa2_softclip() -> Adaa2;
pub fn adaa2_hardclip() -> Adaa2;
```

### 1.4 Dynamics core and real-time control blocks { #api-dynamics }

```rust
// detector.rs
pub enum DetectionMode { Peak, Rms { window_ms: f32 } }
pub struct LevelDetector { /* complete binary f64 energy_tree, leaf_count, window_pos, window_len */ }
impl LevelDetector {
    pub fn new(mode: DetectionMode, sample_rate: impl Into<f64>) -> Self;
    pub fn process(&mut self, sample: f32) -> f32;
    pub fn process_linear(&mut self, sample: f32) -> f32;
    pub fn set_mode(&mut self, mode: DetectionMode);
    pub fn reset(&mut self);
}

// dynamics_core.rs
pub enum DynamicsMode { Compress, Expand }
pub enum GateState { Open, Hold, Closing }
pub enum SidechainFilterMode {
    Off,
    Hpf { freq_hz: f32, order_index: usize },
    Tilt { tilt_db: f32 },
}
pub struct DynamicsCore { /* pre-allocated per-channel detectors, envelopes, lookahead, biquads */ }
impl DynamicsCore {
    pub fn new(mode: DynamicsMode, channels: usize, sample_rate: impl Into<f64>) -> Self;
    pub fn initialize(&mut self, sample_rate: impl Into<f64>);
    pub fn reset(&mut self);
    pub fn set_attack_release(&mut self, attack_ms: f32, release_ms: f32);
    pub fn set_sidechain_filter(&mut self, mode: SidechainFilterMode);
    pub fn set_detection_mode(&mut self, mode_index: usize);
    pub fn set_lookahead_ms(&mut self, ms: f32);
    pub fn set_program_dependent_release(&mut self, enabled: bool);
    pub fn set_expand_params(&mut self, hysteresis_db: f32, hold_ms: f32, range_db: f32);
    pub fn apply_sidechain_filter(&mut self, ch: usize, sample: f32) -> f32;
    pub fn detect_level(&mut self, ch: usize, sample: f32) -> f32;
    pub fn calculate_gain_reduction(&self, input_db: f32, threshold: f32, ratio: f32, knee_db: f32) -> f32;
    pub fn apply_envelope(&mut self, ch: usize, target_gr: f32) -> f32;
    pub fn process_gate_state(&mut self, ch: usize, input_db: f32, threshold: f32, ratio: f32, knee_db: f32) -> f32;
    pub fn update_measured_makeup(&mut self, gain_reduction: f32);
    pub fn lookahead_process_frame(&mut self, input: &[f32], output: &mut [f32]);
}

// envelope.rs, envelope_follower.rs, auto_makeup.rs, lookahead.rs, channel_linking.rs, dc_blocker.rs, delta_monitor.rs, smoothing.rs
pub struct DualRelease { /* fast_coeff, slow_coeff, sustain_tracker, steady_delta_threshold */ }
pub struct EnvelopeFollower { /* envelope, attack_coeff, release_coeff */ }
pub struct MeasuredMakeup { /* avg_gr_db, coeff */ }
pub struct LookaheadBuffer { /* circular interleaved frame delay */ }
pub struct DcBlocker { /* per-channel x_prev, y_prev, coeff R in [0.9, 0.99999] */ }
pub struct DeltaMonitor { /* dry/wet difference monitor */ }
pub struct Smoother { /* one-pole exponential control smoother */ }
pub struct LinearSmoother { /* constant-rate linear ramp smoother */ }
pub struct LogSmoother { /* constant-ratio geometric smoother */ }
pub fn compute_linked_levels(per_channel_db: &[f32], link: f32, output: &mut [f32]);
pub fn link_stereo(left_db: f32, right_db: f32, link: f32) -> (f32, f32);
```

### 1.5 Feedback delay network and velvet noise (`fdn`, `velvet`) { #api-fdn }

```rust
pub enum FeedbackMatrixKind { Hadamard, Householder }
pub struct Fdn { /* N prime delay lines, FWHT/Householder feedback, 1-pole absorption, optional SVN */ }
impl Fdn {
    pub fn new<S: Into<f64>>(num_lines: usize, sample_rate: S) -> Self;
    pub fn with_spatialized_velvet(self, enabled: bool) -> Self;
    pub fn with_spatialized_velvet_seeded(self, enabled: bool, seed: u64) -> Self;
    pub fn set_spatialized_velvet(&mut self, enabled: bool);
    pub fn set_feedback_matrix_kind(&mut self, kind: FeedbackMatrixKind);
    pub fn set_room_params<S: Into<f64>>(&mut self, rt60: f32, damping: f32, size: f32, sample_rate: S);
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32);
    pub fn is_feedback_matrix_unitary(&self, tol: f32) -> bool;
    pub fn saturated(&self) -> bool;
    pub fn saturated_count(&self) -> u64;
    pub fn clear_saturation(&mut self);
    pub fn reset(&mut self);
}

pub struct VelvetTap { pub delay: usize, pub gain: f64 }
pub struct VelvetScratch { /* circular per-channel delay history */ }
pub struct SpatializedVelvetNoise { /* optimized NVN/SVN sparse tap bank */ }
impl SpatializedVelvetNoise {
    pub fn design(num_channels: usize, pulses: usize, sample_rate: f64, seed: u64) -> Self;
    pub fn design_nvn_bank(num_channels: usize, pulses_per_channel: usize, sample_rate: f64, seed: u64) -> Self;
    pub fn new_scratch(&self) -> VelvetScratch;
    pub fn process_sample(&self, channel: usize, input: f32, scratch: &mut VelvetScratch) -> f32;
}
```

### 1.6 Signal generators (`math_audio_dsp::signals`) { #api-signals }

```rust
pub fn clip(x: f32) -> f32;
pub fn frames_for(duration: f32, sample_rate: u32) -> usize;
pub fn gen_tone(freq: f32, amp: f32, sample_rate: u32, duration: f32) -> Vec<f32>;
pub fn gen_two_tone(f1: f32, a1: f32, f2: f32, a2: f32, sample_rate: u32, duration: f32) -> Vec<f32>;
pub fn gen_log_sweep(f_start: f32, f_end: f32, amp: f32, sample_rate: u32, duration: f32) -> Vec<f32>;
pub fn try_gen_log_sweep(f_start: f32, f_end: f32, amp: f32, sample_rate: u32, duration: f32) -> Result<Vec<f32>, String>;
pub fn gen_log_sweep_octave_scaled(
    f_start: f32, f_end: f32, amp: f32, sample_rate: u32,
    bass_octave_duration_s: f32, min_total_duration_s: f32,
) -> Vec<f32>;
pub fn gen_white_noise_seeded(amp: f32, sample_rate: u32, duration: f32, seed: u64) -> Vec<f32>;
pub fn gen_pink_noise_seeded(amp: f32, sample_rate: u32, duration: f32, seed: u64) -> Vec<f32>;
pub fn gen_m_noise_seeded(amp: f32, sample_rate: u32, duration: f32, seed: u64) -> Vec<f32>;
pub fn gen_mls(order: u8, amp: f32) -> Vec<f32>;
pub fn gen_dirac(amp: f32, sample_rate: u32, duration: f32) -> Vec<f32>;
pub fn gen_allpass_probe(n_frames: usize, sample_rate: u32, amp: f32, seed: u64) -> Vec<f32>;
pub fn gen_narrowband_probe(n_frames: usize, sample_rate: u32, amp: f32, seed: u64, lo_hz: f32, hi_hz: f32) -> Vec<f32>;
pub fn apply_fade_in(signal: &mut [f32], fade_samples: usize);
pub fn apply_fade_out(signal: &mut [f32], fade_samples: usize);
pub fn prepare_signal_for_playback(signal: Vec<f32>, sample_rate: u32, fade_duration_ms: f32, padding_duration_ms: f32) -> Vec<f32>;
pub fn tone_phase_phasors(signal: &[f32], freq_hz: f32, sample_rate: u32, num_windows: usize) -> Vec<TonePhasorWindow>;
pub fn phasor_coherence(a: &[TonePhasorWindow], b: &[TonePhasorWindow]) -> Option<f64>;
```

## 2. Mathematical invariants and Wolfram golden tolerances { #math-and-goldens }

### 2.1 Continuous-time ADAA1 and tent-kernel ADAA2 { #math-adaa }

Given memoryless nonlinearity $f: \mathbb{R} \to \mathbb{R}$ with first antiderivative $F_1'(x) = f(x)$ and second antiderivative $F_2'(x) = F_1(x)$:

1. **ADAA1:** For $\Delta = x[n] - x[n-1]$, $y[n] = (F_1(x[n]) - F_1(x[n-1])) / \Delta$ when $|\Delta| \ge 10^{-5}$, and $f((x[n] + x[n-1])/2)$ otherwise.
2. **ADAA2 (Parker et al. 2016 tent kernel $\max(0, 1 - |t|)$):** Over segment $[a, b]$ with $\Delta = b - a$, the leading and trailing half-integrals are $I^+(a, b) = (F_2(b) - F_2(a) - F_1(a)\Delta) / \Delta^2$ and $I^-(a, b) = (F_1(b)\Delta - (F_2(b) - F_2(a))) / \Delta^2$ for $|\Delta| \ge 10^{-4}$, falling back to $I^+(a, b) = \frac{1}{2} f((2a + b)/3)$ and $I^-(a, b) = \frac{1}{2} f((a + 2b)/3)$ otherwise. Output $y[n] = I^-(x[n-2], x[n-1]) + I^+(x[n-1], x[n])$ has linear small-signal transfer function $z^{-1}(2 + \cos\omega)/3$ (strictly positive up to Nyquist). For $f(x) = \tanh(x)$, $F_2(x)$ evaluates $\operatorname{Li}_2(-e^{-2|x|})$ via the Landen transformation $w = z / (1 + z) \in (0, \frac{1}{2}]$ so geometric convergence holds up to $x = 0$.

### 2.2 Dynamics curves, detector tree, and one-pole ballistics { #math-dynamics }

* **Soft-knee compressor ($R \ge 1$, slope $s = 1 - 1/R$, threshold $T$, knee $K \ge 0.1\text{ dB}$):** Gain reduction $G_{\text{comp}}(x_{\text{dB}})$ equals `0` below $T - K/2$, equals $s (x_{\text{dB}} - T + K/2)^2 / (2 K)$ inside $[T - K/2, T + K/2]$, and equals $s (x_{\text{dB}} - T)$ above $T + K/2$.
* **Downward expander ($R \ge 1$, slope $s = R - 1$, cap $G_{\max} \ge 0$):** Attenuation $G_{\text{exp}}(x_{\text{dB}})$ equals $\min(G_{\max}, \tilde{G})$ where $\tilde{G}$ mirrors the quadratic knee below $T + K/2$.
* **One-pole time constant:** For $\tau_{\text{ms}} > 0$ and $f_s > 0$, $\alpha = \exp(-1 / (10^{-3} \tau_{\text{ms}} f_s))$ computed in `f64` and rounded to `f32`, with $y[n] = u + \alpha (y[n-1] - u)$.
* **DC blocker:** First-order high-pass $H(z) = (1 - z^{-1}) / (1 - R z^{-1})$ with $R = \operatorname{clamp}(1 - 2\pi f_c / f_s, 0.9, 0.99999)$.
* **Binary RMS segment tree:** Leaves $L = 2^{\lceil \log_2 W \rceil}$ hold $x[k]^2 \in \mathbb{R}_{\ge 0}$ in `f64`, and internal nodes store exact pairwise sums $E_i = E_{2i} + E_{2i+1}$ so root $E_1 = \sum_{k=0}^{W-1} x[n-k]^2$ never subtracts outgoing pulse energy from quiet residuals.

### 2.3 FDN unitary scattering and velvet-noise smoothness { #math-fdn }

For $N = 2^k$ delay lines of mutually prime lengths $m_i \in [\lfloor 0.020 f_s \rfloor, \lfloor 0.080 f_s \rfloor]$:

* **Sylvester-Hadamard FWHT:** $H_N = \frac{1}{\sqrt{N}} \bigotimes_{r=1}^k \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}$ applied in $N \log_2 N$ additions/subtractions plus $N$ scales.
* **Householder reflection:** $M_N = I_N - \frac{2}{N} \mathbf{1}\mathbf{1}^{\mathsf{T}}$ applied in $2N + 1$ operations.
* **Jot & Chaigne per-line decay gain:** $g_i = \operatorname{clamp}(10^{-3 m_i / (\text{RT60} \cdot f_s)}, 0, 0.999)$, cascaded with 1-pole low-pass absorption $s_i[n] = \alpha_i s_i[n-1] + (1 - \alpha_i) g_i (M \mathbf{d}[n])_i$ where $\alpha_i = 0.1 + 0.6 d \in [0.1, 0.7]$.
* **Velvet-noise bounds (`velvet.rs`):** Non-Decaying Velvet Noise ([NVN](#glossary-nvn)) sequences satisfy third-octave deviation $L_{\max} \le 0.45\text{ dB}$ and pairwise normalized cross-correlation $|\rho_{a,b}(\tau)| \le 0.22$ across lags $\tau$.

### 2.4 Manifest-pinned Wolfram validation cases (`crates/math-qa/validation-manifest.toml`) { #wolfram-goldens }

| Manifest ID | Test binary | Metric and pinned tolerance |
| :--- | :--- | :--- |
| `math-qa.adaa2-tent-kernel.v1` | `wolfram_adaa2_tent_kernel` | Max absolute amplitude error $\le 10^{-6}$ across Hermite LUT and `f32` tent-kernel ADAA2 |
| `math-qa.dynamics-static.v1` | `wolfram_dynamics_static` | Max absolute error $\le 10^{-5}\text{ dB}$ on compressor and expander static curves |
| `math-qa.smoother-recurrence.v1` | `wolfram_smoother_recurrence` | Max absolute error $\le 5 \times 10^{-6}$ after $n$ steps (including $n = 0$ identity and $\alpha^{480}$) |
| `math-qa.dsp-dc-blocker.v1` | `wolfram_dsp_dc_blocker` | Max absolute amplitude error $\le 10^{-4}$ for pole location, DC step decay, Nyquist gain, and non-finite recovery |
| `math-qa.dsp-detector-db-floor.v1` | `wolfram_dsp_detector_db_floor` | Max absolute error $\le 10^{-4}\text{ dB}$ for `-120 dB` floor monotonicity and sliding RMS |
| `math-qa.dsp-dynamics-time-constants.v1` | `wolfram_dsp_dynamics_time_constants` | Max absolute error $\le 5 \times 10^{-4}$ across one-pole constants, `MeasuredMakeup`, `DualRelease`, and sample-rate edge safety |
| `math-qa.dsp-fdn-edge-cases.v1` | `wolfram_dsp_fdn_edge_cases` | Max absolute RT60 decay error $\le 0.05\text{ s}$, plus unitary matrix and NaN/saturation invariants |
| `math-qa.dsp-mls-dc.v1` | `wolfram_dsp_mls_dc` | Max relative error $\le 10^{-4}$ for MLS circular cross-correlation DC recovery |

## 3. Complexity, memory-allocation, and SIMD parity contracts { #complexity-and-simd }

| Component | Time per sample or block ($B$ frames, $C$ channels) | Steady-state heap allocations | Space complexity |
| :--- | :--- | :--- | :--- |
| `simd::*` buffer kernels | $O(B \cdot C)$ (`8` `f32`/iter on AVX2, `4` `f32`/iter on NEON) | `0` | $O(1)$ stack registers |
| `Adaa1::process` / `Adaa2::process` | $O(1)$ (`<= 64` Landen iterations worst-case for `tanh_ad2`) | `0` | $O(1)$ (`24` to `56` bytes) |
| `LevelDetector::process` (RMS window $W$) | $O(\log W)$ tree ancestor updates | `0` (after construction) | $O(W)$ (`16 \cdot 2^{\lceil \log_2 W \rceil}` bytes) |
| `DynamicsCore` per-sample path + `reset` | $O(C)$ per frame; $O(C + W)$ on `reset` (target) | `0` (target after fixing GAP-003-03) | $O(C \cdot (W + D_{\max}))$ |
| `Fdn::process_stereo` ($N$ lines, $P$ velvet taps) | $O(N \log N + P)$ (FWHT) or $O(N + P)$ (Householder) | `0` | $O(\sum_{i=0}^{N-1} m_i + L_{\text{velvet}})$ |

**SIMD parity rules (Tier 1 Principle 3 and Rule MA-3):**

1. Runtime Single Instruction, Multiple Data ([SIMD](#glossary-simd)) dispatch on `x86_64` probes `std::is_x86_feature_detected!("avx2")` and `std::is_x86_feature_detected!("fma")` so compiled Linux binaries remain valid on the `x86-64-v2` (`SSE4.2`) instruction floor without unconditional `AVX`, `AVX2`, `FMA`, or `AVX-512` emission.
2. Runtime dispatch on `aarch64` uses baseline `NEON` (`float32x4_t`) and probes `std::arch::is_aarch64_feature_detected!("fcma")` for `fcmla` complex multiply-accumulate.
3. Every public `simd::*` function MUST be registered in `bin/simd_fuzzer.rs` and verified across lengths `0..=4097` against its scalar reference within `rel_diff <= 1e-4 || abs_diff <= (range * 1e-5).max(1e-10)` (and exact `0.0` bit-equality for subnormal flushing).

## 4. Discovered correctness and performance gaps { #discovered-gaps }

| Gap ID | File path and symbol | Constitutional or performance impact | Required remediation |
| :--- | :--- | :--- | :--- |
| **GAP-003-01** | `crates/math-dsp/src/envelope_follower.rs` (`EnvelopeFollower::ms_to_coeff`, `process`), `crates/math-dsp/src/smoothing.rs` (`Smoother::calculate_coeff`, `Smoother::next_n`, `LinearSmoother::set_target`, `LogSmoother::set_target`) | **Violates Rule MA-1:** `NaN` time constants yield `NaN <= 0.0 == false` and set `coeff = NaN` (permanent state poison). `+Inf` time constants freeze `coeff = 1.0`. `LinearSmoother` and `LogSmoother` lack finiteness checks, overflow `f32` spans before `f64` cast, and `Smoother::next_n` wraps `n as i32` for `n > i32::MAX`. | Add `!time_ms.is_finite()` and `!value.is_finite()` guards, promote operands to `f64` prior to subtraction/division, clamp `n.min(i32::MAX as usize)` in `next_n`, and clamp `input_abs` to non-negative finite values in `EnvelopeFollower::process`. |
| **GAP-003-02** | `crates/math-dsp/src/adaa.rs` (`Adaa1::process`, `Adaa2::process`) | **Violates Principle 2:** Non-finite `x` (`NaN` or `±Inf`) is stored in `x_prev`, `ad1_prev`, `ad2_prev`, and `prev_tail`, corrupting `2` consecutive samples in `Adaa1` and `3` consecutive samples in `Adaa2` after finite audio returns. | Sanitize non-finite `x` at `process()` entry (mapping `!x.is_finite()` to `0.0` or re-seeding segment history at `0.0`) and guard `segment_integrals` against `f64` quotient overflow on extreme `f32::MAX` jumps. |
| **GAP-003-03** | `crates/math-dsp/src/dynamics_core.rs` (`DynamicsCore::reset`, `set_sidechain_hpf`, `set_expand_params`), `crates/math-dsp/src/detector.rs` (`LevelDetector::new`, `set_mode`), `crates/math-dsp/src/lookahead.rs` (`LookaheadBuffer::from_ms`) | **Violates Tier 0 Rule T0-3 & Rule MA-1:** `DynamicsCore::reset()` reallocates `Vec<Biquad>` on the heap when sidechain HPF/tilt is active. `set_sidechain_hpf` accepts `+Inf` and `>= Nyquist` cutoffs, `set_expand_params` accepts `NaN`/negative hysteresis and range, and `LevelDetector` / `LookaheadBuffer` cast unbounded `ms * sr` to `usize` before `next_power_of_two()`. | Clear biquad delay registers in place inside `DynamicsCore::reset()` with zero heap allocations, clamp sidechain HPF to `(0, 0.49 * sr)` and finite values, sanitize expand params, and cap RMS/lookahead sample capacities with checked arithmetic. |
| **GAP-003-04** | `crates/math-dsp/src/fdn.rs` (`Fdn::new`, `set_feedback_matrix_kind`, `set_room_params`, `delay_lines`) | **Violates Rule MA-1 & OOM/cache performance:** `set_room_params` accepts `rt60 = +Inf` (`g_i = 0.999`) and `size = +Inf` (`100x` buffer resize). `Fdn::new` caps `num_lines` at `65536` and allocates an $N^2$ `feedback_matrix` (`17.18 GB` OOM at `65536`, also reallocated in `set_feedback_matrix_kind`), and `Vec<Vec<f32>>` adds $N$ pointer indirections per stereo sample. | Cap `num_lines` to `2..=256`, compute unitarity checks lazily or cap matrix materialization without allocating on `set_feedback_matrix_kind`, require `rt60.is_finite()` and `size.is_finite()`, and flatten `delay_lines` into a single contiguous `Vec<f32>` with per-line offsets. |
| **GAP-003-05** | `crates/math-dsp/bin/simd_fuzzer.rs`, `crates/math-dsp/src/simd/{analog.rs,scale.rs,misc.rs,apply.rs}` | **Violates Rule MA-3 & SIMD performance:** `simd-fuzzer` omits `6` public kernels (`chebyshev_basis_simd`, `softclip_static_simd`, `hardclip_static_simd`, `scale_add_simd_inplace`, `interleave_stereo`, `flush_denormals_complex_inplace`), `analog.rs` tests only multiples of `8`, `scale_add_avx2` and `chebyshev_recurrence_avx2` omit `has_avx2_fma()`, `aarch64` lacks NEON `deinterleave_stereo` / `interleave_stereo` / `compute_covariance_simd`, and `apply_per_channel_gain_simd` falls back to scalar for `1`, `4`, and `8` channels. | Register all `18` kernels in `simd-fuzzer` with unaligned tail tests, add `has_avx2_fma()` FMA kernels on `x86_64`, add NEON `vld2q_f32`/`vst2q_f32` and complex covariance kernels on `aarch64`, and vectorize `1`, `2`, `4`, and `8`-channel paths in `apply_per_channel_gain_simd`. |
| **GAP-003-06** | `crates/math-dsp/src/simd/{scale.rs,window.rs,misc.rs,complex.rs}`, `channel_linking.rs`, `lookahead.rs`, `dc_blocker.rs` | **Violates Tier 0 Rule T0-3:** `9` `simd` functions panic via `assert_eq!`/`expect` on slice length mismatch, and `compute_linked_levels`, `LookaheadBuffer::process_frame`, and `DcBlocker::process_block_interleaved` panic on slice indexing in `--release` when caller buffers mismatch. | Replace panicking assertions in real-time slice processors with deterministic `min`-length prefix clamping (or early no-op return where partial frames are invalid) and hoist loop-invariant channel state in `DcBlocker::process_block_interleaved`. |
| **GAP-003-07** | `crates/math-dsp/src/fast_math.rs` (`fast_log2`), `crates/math-dsp/src/signals/{gen_.rs,misc.rs,apply.rs,prepare.rs}` | **Numerical accuracy & finiteness gap:** `fast_log2` errs by up to `135 dB` on subnormals and returns `+256` on negatives. `gen_tone`/`gen_two_tone` drift in `f32` phase and emit `NaN` via `clip(NaN)` when `sample_rate == 0`. `frames_for` loses integer precision in `f32`. `apply_fade_out` leaves final sample non-zero. `gen_m_noise_seeded` runs `12/22 kHz` biquads above Nyquist when `sample_rate <= 44_000`. | Guard `fast_log2` for `x <= 0.0` (`-Inf`), `NaN` (`NaN`), and subnormal rescaling (`x * 2^23` with `-23` exponent offset), sanitize `NaN` in `clip()`, use `f64` phase/frame arithmetic, use `(fade_len - 1).max(1)` endpoint divisor in fades, and skip/clamp above-Nyquist M-noise stages. |

---

## Annex A: Glossary and acronyms { #annex-a-glossary }

| Term | Expansion and definition |
| :--- | :--- |
| <a id="glossary-adaa"></a>**ADAA** | Antiderivative Anti-Aliasing. Continuous-time convolution waveshaping using analytical antiderivatives $F_1$ and $F_2$. |
| <a id="glossary-dag"></a>**DAG** | Directed Acyclic Graph. Four-layer cycle-free workspace and crate dependency ordering across the SOTF ecosystem. |
| <a id="glossary-daz"></a>**DAZ** | Denormals-Are-Zero. Hardware CPU control flag treating subnormal floating-point inputs as zero. |
| <a id="glossary-ftz"></a>**FTZ** | Flush-to-Zero. Hardware CPU control flag flushing subnormal floating-point outputs to zero. |
| <a id="glossary-nvn"></a>**NVN** | Non-Decaying Velvet Noise. Sparse impulse sequence optimized for third-octave spectral smoothness $L_{\max} \le 0.45\text{ dB}$. |
| <a id="glossary-simd"></a>**SIMD** | Single Instruction, Multiple Data. Vectorized `AVX2`/`FMA` (`x86_64`) and `NEON`/`FCMA` (`aarch64`) buffer kernels. |
