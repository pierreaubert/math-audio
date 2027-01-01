# Contract: `math-iir-fir` numerical and real-time guarantees

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Parent spec:** [spec.md](../spec.md)
* **Crate:** `math-iir-fir` (`lib`: `math_audio_iir_fir`, `crates/math-iir-fir/`)

## 1. Public Rust API surface { #api-surface }

`math-iir-fir` operates at Layer 1 with zero upward workspace dependencies (`Cargo.toml` depends only on `ndarray`, `num-traits`, `serde`, `serde_json`, `base64`, `byteorder`, `thiserror`, `rustfft`, `num-complex`, and `hound`). Every filter family is generic over the sealed trait `FilterFloat` (`f32` and `f64`, defaulting to `f64`).

### 1.1 Core numeric trait, errors, and denormal guard { #core-primitives }

```rust
pub trait FilterFloat:
    sealed::Sealed
    + num_traits::Float
    + num_traits::FloatConst
    + num_traits::NumAssign
    + num_traits::FromPrimitive
    + Default + Copy + Send + Sync + Debug + Display + Sum
    + ndarray::ScalarOperand
    + serde::Serialize + for<'de> serde::Deserialize<'de> + 'static
{}

pub enum IirError {
    InvalidQ { q: f64 },
    InvalidFrequency { freq: f64, nyquist: f64 },
    InvalidSampleRate { sample_rate: f64 },
    InvalidGain { gain_db: f64 },
}

pub enum FirError {
    EmptyCoeffs,
    InvalidTaps { n_taps: usize },
    InvalidSampleRate { sample_rate: f64 },
    InvalidFrequency { freq: f64, nyquist: f64 },
    InvalidBand { freq_low: f64, freq_high: f64, nyquist: f64 },
}

pub struct ScopedFlushToZero {
    // Platform MXCSR (x86/x86_64: FTZ 0x8000 | DAZ 0x0040) or FPCR (aarch64: FZ bit 24)
    _marker: std::marker::PhantomData<*mut ()>, // Enforces !Send + !Sync (Rule MA-2)
}
```

### 1.2 Recursive IIR, SVF, Warped, and Kautz processors { #iir-processors }

```rust
pub enum BiquadFilterType {
    Lowpass, Highpass, HighpassVariableQ, Bandpass, Peak, Notch,
    Lowshelf, Highshelf, AllPass, LowshelfOrf, HighshelfOrf, PeakMatched,
}

pub struct Biquad<T: FilterFloat = f64> {
    pub filter_type: BiquadFilterType,
    pub freq: T,
    pub srate: T,
    pub q: T,
    pub db_gain: T,
    pub use_tdf2: bool,
    // Private normalized coefficients (b0, b1, b2, a1, a2), DF-I/TDF-II states, sin^2 response cache
}

impl<T: FilterFloat> Biquad<T> {
    pub fn new(filter_type: BiquadFilterType, freq: T, srate: T, q: T, db_gain: T) -> Self;
    pub fn try_new(filter_type: BiquadFilterType, freq: T, srate: T, q: T, db_gain: T) -> Result<Self, IirError>;
    pub fn new_first_order_lowpass(freq: T, srate: T) -> Self;
    pub fn new_first_order_highpass(freq: T, srate: T) -> Self;
    pub fn update_params(&mut self, filter_type: BiquadFilterType, freq: T, srate: T, q: T, db_gain: T);
    pub fn process(&mut self, x: T) -> T;
    pub fn process_block(&mut self, samples: &mut [T]);
    pub fn process_with_coefficients(&mut self, x: T, coeffs: &BiquadCoefficients<T>) -> T;
    pub fn reset(&mut self);
    pub fn complex_response(&self, f: T) -> Complex<T>;
    pub fn result(&self, f: T) -> T;
    pub fn log_result(&self, f: T) -> T;
    pub fn np_log_result(&self, freq: &Array1<T>) -> Array1<T>;
    pub fn np_log_result_into(&self, freq: &Array1<T>, out: &mut Array1<T>);
}

impl<T: FilterFloat> BiquadBank<T> {
    pub fn new(template: &Biquad<T>, num_channels: usize) -> Self;
    pub fn update_params(&mut self, freq: T, srate: T, q: T, db_gain: T);
    pub fn copy_coefficients_from(&mut self, biquad: &Biquad<T>);
    pub fn process_interleaved_frame(&mut self, samples: &mut [T]);
    pub fn process_interleaved_block(&mut self, buffer: &mut [T], num_frames: usize);
    pub fn reset(&mut self);
}

impl<T: FilterFloat> WarpedBiquad<T> {
    pub fn new(filter_type: BiquadFilterType, freq: T, srate: T, q: T, db_gain: T, lambda: T) -> Self;
    pub fn update_params(&mut self, filter_type: BiquadFilterType, freq: T, srate: T, q: T, db_gain: T, lambda: T);
    pub fn process(&mut self, x: T) -> T;
    pub fn process_block(&mut self, samples: &mut [T]);
    pub fn complex_response(&self, f: T) -> Complex<T>;
}

impl<T: FilterFloat> SvfFilter<T> {
    pub fn new(filter_type: SvfFilterType, freq: T, sample_rate: T, q: T, gain_db: T) -> Self;
    pub fn update_params(&mut self, filter_type: SvfFilterType, freq: T, sample_rate: T, q: T, gain_db: T);
    pub fn process(&mut self, input: T) -> T;
    pub fn process_block(&mut self, buffer: &mut [T]);
    pub fn reset(&mut self);
    pub fn response_at(&self, freq: T) -> Complex<T>;
    pub fn response_db_at(&self, freq: T) -> T;
}

impl<T: FilterFloat> KautzCorrection<T> {
    pub fn new(modes: &[(f64, f64)], sample_rate: f64) -> KautzResult<Self>;
    pub fn set_gains(&mut self, gains: &[f64]) -> KautzResult<()>;
    pub fn set_strength(&mut self, strength: f64) -> KautzResult<()>;
    pub fn set_sample_rate(&mut self, sample_rate: f64) -> KautzResult<()>;
    pub fn set_bypass(&mut self, bypass: bool);
    pub fn process(&mut self, sample: T) -> T;
    pub fn process_block(&mut self, buf: &mut [T]);
    pub fn reset(&mut self);
}

pub fn fit_correction(
    bank: &mut KautzCorrection<f64>,
    freqs: &[f64],
    target_db: &[f64],
    config: &FitConfig,
) -> KautzResult<FitDiagnostics>;
```

### 1.3 FIR convolution, offline FIR synthesis, crossovers, and zero-phase utilities { #fir-and-crossovers }

```rust
impl<T: FilterFloat> Fir<T> {
    pub fn new_custom(coeffs: Vec<T>, srate: T) -> Self;
    pub fn try_new_custom(coeffs: Vec<T>, srate: T) -> FirResult<Self>;
    pub fn try_lowpass(n_taps: usize, cutoff: T, srate: T, window: WindowType, kaiser_beta: T) -> FirResult<Self>;
    pub fn try_highpass(n_taps: usize, cutoff: T, srate: T, window: WindowType, kaiser_beta: T) -> FirResult<Self>;
    pub fn try_bandpass(n_taps: usize, freq_low: T, freq_high: T, srate: T, window: WindowType, kaiser_beta: T) -> FirResult<Self>;
    pub fn try_bandstop(n_taps: usize, freq_low: T, freq_high: T, srate: T, window: WindowType, kaiser_beta: T) -> FirResult<Self>;
    pub fn prepare(&mut self, max_block_size: usize);
    pub fn process(&mut self, x: T) -> T;
    pub fn process_block(&mut self, samples: &mut [T]);
    pub fn reset(&mut self);
    pub fn np_log_result_into(&self, freq: &Array1<T>, out: &mut Array1<T>);
}

impl FirDesignContext {
    pub fn new() -> Self;
    pub fn generate_fir_from_response(&mut self, freqs: &[f64], magnitude_db: &[f64], config: &FirDesignConfig) -> Vec<f64>;
    pub fn generate_kirkeby_correction(
        &mut self,
        meas_freqs: &[f64],
        meas_magnitude_db: &[f64],
        meas_phase_deg: Option<&[f64]>,
        target_magnitude_db: &[f64],
        config: &FirDesignConfig,
    ) -> Vec<f64>;
}

// Crossovers and zero-phase filtering:
// - Crossover<T> (Butterworth, LinkwitzRiley, CascadedBessel, NevilleThiele; Second/Fourth)
// - Lr4Crossover<T>, MultibandLr4Crossover<T>, Lr8Crossover<T>, MultibandLr8Crossover<T>
// - FirCrossover<T>, MultibandFirCrossover<T>
// - filtfilt<T>, filtfilt_into<T>, FiltfiltWorkspace<T>
// - smooth_phase_via_group_delay, interpolate_phase_complex, interpolate_phase_unwrapped
// - Peq<T>, peq_spl_into, peq_loudness_gain, peq_preamp_gain, peq_preamp_gain_max, 9 peq_format_* exporters
```

## 2. Mathematical invariants and exact tolerances { #math-invariants }

### 2.1 Transfer functions and parameter stability invariants { #transfer-invariants }

1. **Infallible parameter domain clamping (Rule MA-1):**
   * Sample rate `srate`: if `!srate.is_finite() || srate <= 0`, fallback is `48_000.0`.
   * Endpoint margin: `margin = (srate / 2) * sqrt(T::epsilon())` prevents `1 - cos(omega)` underflow in Robert Bristow-Johnson ([RBJ](#glossary-rbj)) coefficients. Frequency `freq` clamps to `[margin, srate / 2 - margin]` whenever `!freq.is_finite() || freq <= 0 || freq >= srate / 2`.
   * Quality factor `q`: exact `0.0` selects the topology default (`30.0` for `Notch`, `1 / sqrt(2)` for `Lowpass`/`Highpass`/`Bandpass`, `bw2q(0.9) = 1.0668676536332304` for shelves). Any `!q.is_finite() || q <= 0` clamps to `0.01` (`MIN_Q_FACTOR = 0.1` in `KautzCorrection`, which fails closed with `KautzError::NonPositiveQ`).
   * Gain `db_gain`: non-finite values fall back to `0.0 dB` (and clamp within representable linear gain range so `10^(db_gain / 40)` never overflows to `+Infinity`).
   * Schur-Cohn stability: normalized denominator `1 + a_1 z^-1 + a_2 z^-2` satisfies `|a_2| < 1` and `|a_1| < 1 + a_2` for all finite clamped parameters.
2. **Orfanidis shelves and matched peaking:**
   * `LowshelfOrf` and `HighshelfOrf` use closed-form half-angle positive numerator spectral splitting so `|H(0)|` and `|H(f_s / 2)|` hit prescribed Direct Current ([DC](#glossary-dc)) and Nyquist gains with geometric midpoint gain at `f_c`, minimum phase for boosts and cuts, and zero `1 - cos(omega)` cancellation.
   * `PeakMatched` places boost poles at `r = exp(-pi * f_c / (Q * f_s))`, computes `1 - r = -expm1(-sigma)` to prevent near-unit cancellation, solves the minimum-phase numerator so `|H(0)| = |H(f_s / 2)| = 1` and `|H(f_c)| = 10^(|G| / 20)`, and inverts numerator/denominator for cuts (`G < 0`).
3. **Warped biquad canonical equivalence:**
   * Allpass substitution `z^-1 -> (z^-1 - lambda) / (1 - lambda z^-1)` with `|lambda| <= 0.9999` (and non-finite `lambda -> 0.0`) cancels bilinear prewarping `(1 + lambda) / (1 - lambda)` exactly for bilinear filter families, while `PeakMatched` transforms boost poles via `(p + lambda) / (1 + lambda p)` and evaluates `H(z) = 1 + k (1 - z^-2) / D(z)` in Transposed Direct Form II ([TDF-II](#glossary-tdf2)).
4. **Zavalishin Topology-Preserving Transform ([TPT](#glossary-tpt)) State-Variable Filter ([SVF](#glossary-svf)):**
   * With prewarped integrator gain `g = tan(pi * f_c / f_s)` (scaled by `a^(-1/2)` for `Lowshelf` and `a^(1/2)` for `Highshelf` where `a = 10^(G / 40)`), `a_1 = 1 / (1 + g (g + k))`, `a_2 = g * a_1`, `a_3 = g * a_2`, the zero-delay feedback tick updates trapezoidal integrator states `ic1eq = 2 v_1 - ic1eq` and `ic2eq = 2 v_2 - ic2eq` and outputs `m_0 x + m_1 v_1 + m_2 v_2`.
5. **Kautz dry-plus-bank correction and Gauss-Newton QR solver:**
   * Each `KautzSection` chains second-order allpass `A_k(z) = (r_k^2 + a_{1,k} z^-1 + z^-2) / (1 + a_{1,k} z^-1 + r_k^2 z^-2)` with `r_k = exp(-pi f_k / (Q_k f_s)) <= 0.9999` and extracts basis `phi_k(z) = (1 - r_k^2)^(3/2) / (1 + a_{1,k} z^-1 + r_k^2 z^-2) * prod_{j < k} A_j(z)`.
   * `KautzCorrection` realizes `y[n] = x[n] + sum_k (strength * gain_k) * phi_k(x[n])`. `fit_correction` minimizes log-frequency-weighted squared dB error via analytic-Jacobian Gauss-Newton steps solved by modified Gram-Schmidt Orthogonal-Triangular Decomposition ([QR](#glossary-qr)) on the stacked augmented Jacobian `(J, sqrt(lambda) * I)` with up to `10` backtracking halvings per step against `GuardGrid` (measurement grid + DC + Nyquist + `pole_guard_points` per side of each pole's `-3 dB` bandwidth).
6. **Kirkeby regularized Fast Fourier Transform ([FFT](#glossary-fft)) inversion:**
   * With `beta = 1 / (2 * 10^(15/20))`, relative linear magnitude `rel_mag = 10^((M(f) - T(f)) / 20)` maps via `rel_mag / (rel_mag^2 + beta^2)` when `rel_mag` and `rel_mag^2 + beta^2` are finite and `0.0` otherwise, then clamps to `[10^(-20/20), 10^(15/20)] = [0.1, 5.623413]` and blends across an `8`-bin transition ramp at `[min_freq, max_freq]`.

### 2.2 Reference tolerances and Wolfram golden gates { #wolfram-tolerances }

| Validation case (`math-qa` / integration) | Tested component and metric | Quantitative tolerance |
| :--- | :--- | :--- |
| `math-qa.biquad-response.v1` | `Biquad<f64>` RBJ lowpass complex transfer vs Wolfram | `<= 1e-9` complex relative error |
| `math-qa.shelf-q.v1` | `Biquad<f64>` `Lowshelf`/`Highshelf` across `Q in {0.5, 2.0}` | `<= 1e-9` complex relative error |
| `math-qa.filters-edge-cases.v1` | Odd-order (`1, 3, 5`) Butterworth LP/HP complex transfer | `<= 1e-9` complex relative error |
| `math-qa.filters-edge-cases.v1` (FIR guards) | `FirPhase::Minimum` 0 dB tap-0 unity; 3-way `MultibandFirCrossover` impulse sum | `|h[0] - 1| < 1e-2`; peak/off-peak `< 1e-6` |
| `math-qa.svf-response.v1` | `SvfFilter<f64>` TPT lowpass complex transfer vs Wolfram | `<= 1e-6` complex relative error |
| `math-qa.warped-guard.v1` | `WarpedBiquad<f64>` `PeakMatched` fresh vs `update_params` (`lambda` in `[-1, 1]`, `NaN`, `Inf`) | `<= 1e-9` complex rel; `|H(f_c)|` within `1e-6 dB` |
| `math-qa.kautz-correction.v1` | `KautzCorrection<f64>` `correction_response` and `60_000`-sample impulse [DTFT](#glossary-dtft) | `<= 1e-9` complex rel (`<= 1e-6` impulse DTFT) |
| `math-qa.kirkeby-window.v1` | `generate_kirkeby_correction` Hann, Blackman, Kaiser (`beta = 5`) tap ratios | `<= 1e-9` relative ratio error |
| `math-qa.iir-kirkeby-overflow.v1` | `generate_kirkeby_correction` center tap under `+1000 dB`, `+20 dB`, `-15 dB`, `-30 dB` offsets | `<= 1e-9` absolute amplitude error |
| `math-qa.iir-phase-dc-interp.v1` | `interpolate_phase_complex`, `interpolate_phase_unwrapped`, DC-inclusive Kirkeby excess phase | `<= 1e-9 rad` / amplitude absolute error |
| `math-qa.iir-phase-smooth-degeneracy.v1` | `smooth_phase_via_group_delay` descending grid, duplicate bins, `NaN`/`Inf` DC bin | `<= 1e-9 rad` (descending/DC), `<= 1e-3 rad` (dup) |
| `math-qa.peq-loudness-gain.v1` | `peq_loudness_gain` A-weighting and K-weighting broadband scale invariance | `<= 1e-4 dB` absolute error |
| `tests/prepared_processing.rs` | `Fir<f32>` / `Fir<f64>` (`31, 128, 512` taps, sym/asym) vs `f64` direct convolution | `< 100 * T::epsilon()` (`1.19e-5` / `2.22e-14`) |

## 3. Real-time memory, complexity, and SIMD parity rules { #realtime-and-simd }

| Operation | Time complexity | Steady-state heap allocations | FTZ/DAZ and SIMD contract |
| :--- | :--- | :---: | :--- |
| `Biquad::process_block` (`N` samples) | `O(N)` | `0` | Arms `ScopedFlushToZero`; `x86_64` `f64` Direct Form I ([DF-I](#glossary-df1)) dispatches runtime `avx2,fma` 4-sample kernel + 2-sample/scalar tails; 2-sample unrolled scalar fallback |
| `BiquadBank::process_interleaved_block` (`F` frames, `C` ch) | `O(F * C)` | `0` | Must arm `ScopedFlushToZero` once per block; paired-channel (`ch, ch + 1`) loop auto-vectorizes across `SSE2`/`NEON` |
| `SvfFilter::process_block` (`N` samples) | `O(N)` | `0` | Must arm `ScopedFlushToZero` and hoist coefficients/states into registers |
| `WarpedBiquad::process_block` (`N` samples) | `O(N)` | `0` | Must arm `ScopedFlushToZero` and advance only 2-state `PhysicalState` per sample (`O(1)` inverse state map on retune) |
| `KautzCorrection::process_block` (`N` samples, `K` sections) | `O(N * K)` | `0` | Must arm `ScopedFlushToZero` and sanitize non-finite input even when `bypass == true` |
| `Fir::process_block` (prepared `B`, `N` samples, `L` taps) | `O(N * L / 2)` sym, `O(N * L)` gen | `0` | Arms `ScopedFlushToZero`; chunks `N > B` into `B`-sized slices; runtime `avx2,fma` (`x86_64`) and `neon` (`aarch64`) kernels must match scalar within `100 * T::epsilon()` across `+avx2,+fma`, `+avx2,-fma`, `-avx2,-fma` |
| `Crossover` / `Lr4Crossover` / `Lr8Crossover::process_frame` (`C` ch) | `O(S * C)` (`S` stages) | `0` | Caller-owned FTZ on frame path; `reset()` must zero existing `Biquad` delay states in `O(S * C)` stores without trigonometric recomputation |
| `FirCrossover::process_frame` (`C` ch, `L` taps) | `O(C * L / 2)` | `0` | Must delegate lowpass convolution to `Fir<T>` symmetric kernel rather than unvectorized per-tap modulo branching |
| `filtfilt_into` (prepared `FiltfiltWorkspace`, `N` samples, `M` SOS) | `O(N * M)` | `0` | Offline zero-phase; `0` allocations when `signal_len <= prepared_len` and `sections.len() <= prepared_sections` |
| `peq_spl_into` / `compute_fir_bank_response_into` (`M` filters, `K` bins) | `O(M * K)` | `0` | Reuses caller `response` and `filter_scratch` `Array1` buffers with zero per-filter allocation |

## 4. Discovered correctness and performance gaps { #discovered-gaps }

| Gap ID | File path and symbol | Concrete defect discovered in baseline | Constitutional / performance impact | Target remediation |
| :--- | :--- | :--- | :--- | :--- |
| `GAP-IIR-01` | `crates/math-iir-fir/src/svf.rs` (`SvfFilter::new`, `update_params`, `update_coefficients`, lines 104-237) | `self.freq.clamp(T::one(), self.sample_rate * lit(0.499))` panics whenever `sample_rate <= 2.004`, negative, or `NaN` (`min > max` in `Float::clamp`). Valid-rate `freq = NaN` passes through `clamp` as `NaN`; non-finite or overflowing `gain_db` yields `a = NaN`/`+Inf` (`Highshelf` `a2 = Inf * 0 = NaN`); public metadata fields keep unsanitized inputs. | Violates Tier 1 Principle 2, Rule `MA-1`, and Tier 0 `T0-3` (panic and `NaN` coefficient poisoning in infallible constructor/updater). | Sanitize `sample_rate` (`> 0` finite fallback `48_000.0`), clamp `freq` with `sqrt(epsilon)` Nyquist margin after finiteness check, clamp `q >= 0.01` finite, bound `gain_db` finiteness/exponent range, and store sanitized fields. |
| `GAP-IIR-02` | `crates/math-iir-fir/src/svf.rs` (`SvfFilter::process`, `process_block`, lines 241-256) | `process` does not sanitize non-finite `input` (`NaN`, `±Inf`), permanently poisoning `ic1eq` and `ic2eq`. `process_block` omits `ScopedFlushToZero::new()` and reloads struct fields every sample. | Violates Tier 1 Principle 2 (missing deterministic non-finite recovery) and crate block-FTZ policy; suboptimal inner loop. | Apply `sanitize_sample(input)` in `process` and `process_block`, arm `ScopedFlushToZero` in `process_block`, and hoist `a1..m2`, `ic1eq`, `ic2eq` into local registers. |
| `GAP-IIR-03` | `crates/math-iir-fir/src/iir/biquad_bank.rs` (`BiquadBank::update_params`, `process_frame_tdf2`, `process_frame_df1`, `process_interleaved_block`, lines 112-286) | Frame loops lack `sanitize_sample`, allowing one `NaN`/`Inf` sample to poison channel states permanently. `process_interleaved_block` lacks `ScopedFlushToZero`. `update_params` overwrites sanitized `freq`, `srate`, `db_gain` from `Biquad::new` with raw unsanitized inputs. | Violates Tier 1 Principle 2, Rule `MA-1`, and block-FTZ policy. | Sanitize per-channel inputs to `0.0`, install `ScopedFlushToZero` in `process_interleaved_block`, retain sanitized metadata from `Biquad::new` in `update_params`, and hoist state slices into local bindings. |
| `GAP-IIR-04` | `crates/math-iir-fir/src/iir/kautz/kautz_section.rs` (lines 62-156), `kautz_filter.rs` (lines 120-138), `correction.rs` (lines 376-393) | `KautzSection::new` passes `q = NaN` (`NaN < 0.1` is false), `srate <= 0`/`NaN`, `pole_freq` out of `(0, Nyquist)`, and non-finite `gain` straight into `a1_coeff = NaN`. Neither `KautzSection::process_section`, `KautzFilter`, nor `KautzCorrection` sanitizes non-finite input samples (poisoning states even while `bypass == true`) or arms `ScopedFlushToZero` in `process_block`. `allpass_response`/`basis_response` use 5 `.unwrap()` calls. | Violates Rule `MA-1`, Tier 1 Principle 2, block-FTZ policy, and panic-baseline target. | Sanitize `srate`, `pole_freq`, `q`, and `gain` in `KautzSection::new`; sanitize non-finite input samples in `KautzSection`/`KautzFilter`/`KautzCorrection`; arm `ScopedFlushToZero` in `process_block`; replace `.to_f64().unwrap()` with lossless conversion helper. |
| `GAP-IIR-05` | `crates/math-iir-fir/src/iir/warped_biquad.rs` (`new`, `update_params`, `process`, `process_block`, lines 89-222) | `new`/`update_params` store raw unsanitized `freq`, `srate`, `db_gain` and pass unsanitized values to `warp_frequency`. `process` lacks non-finite sample sanitization, calls `.expect(...)` every sample, and runs 4 unused scalar `allpass_step` recurrences per sample alongside `PhysicalState::process`. `process_block` omits `ScopedFlushToZero`. | Violates Rule `MA-1` and Tier 1 Principle 2; ~3x redundant steady-state arithmetic in `WarpedBiquad` hot path. | Store sanitized parameters from prototype `Biquad`, sanitize non-finite samples, arm `ScopedFlushToZero` in `process_block`, and invert the 2x2 state map lazily in `update_params`/serialization instead of updating 4 dummy allpasses every sample. |
| `GAP-IIR-06` | `crates/math-iir-fir/src/fir/check.rs` (lines 15-49), `src/fir.rs` (lines 98-530), `src/iir/biquad.rs` (lines 771-833) | `check_srate` accepts `+Infinity`, yielding all-zero taps; `try_new_custom` and Kaiser constructors accept `NaN`/`Inf` taps or `kaiser_beta`; `Fir` sample/block loops do not sanitize non-finite inputs; `process_block_general` ignores prepared `scratch`/`coeffs_rev` and lacks linearized block SIMD + `f32` `x86_64` AVX2 kernels; `Biquad::process_block_df1_avx2` rebuilds constant coefficient vectors inside the `quad_end` loop. | Violates Rule `MA-1` and Tier 0 Principle 2; leaves 2x-4x throughput on the table for asymmetric and `f32` `x86_64` FIR convolution. | Enforce `srate.is_finite()` and finite taps/`kaiser_beta` in `Fir::try_*`, sanitize non-finite samples in `Fir`, implement linearized `scratch` + `coeffs_rev` block convolution with `f32` AVX2/NEON parity, and hoist AVX2 coefficient vectors outside `Biquad` loop. |
| `GAP-IIR-07` | `crates/math-iir-fir/src/fir_crossover.rs` (lines 51-133), `lr4_crossover.rs` (lines 92-140), `lr8_crossover.rs` (lines 110-160, 228) | `FirCrossover::process_sample` runs a naive per-tap branching modulo loop over all `1025` taps instead of folded symmetric SIMD `Fir<T>`. `Lr4Crossover::reset` and `Lr8Crossover::reset` call `Biquad::new` (`sin`/`cos`) instead of `Biquad::reset()`. `Lr4`/`Lr8` `set_frequency` accept `NaN`, `Lr8` ignores retunes `< 0.1 Hz` (vs `0.001 Hz` in `Lr4`), and `MultibandLr8Crossover` copies instead of swapping `carry`/`scratch`. | 8x-16x slower `FirCrossover` hot path, `O(stages * ch)` transcendental cost on `reset()`, and `NaN`/deadband inconsistency on retune. | Back `FirCrossover` with symmetric-folded delay-aligned convolution and block support, use `Biquad::reset()` in `Lr4`/`Lr8`, guard `set_frequency` against non-finite/out-of-band frequencies with unified `0.001 Hz` deadband, and use `std::mem::swap` in `MultibandLr8Crossover`. |
| `GAP-IIR-08` | `crates/math-iir-fir/src/fir_design/context.rs` (lines 141-345, 529-610), `src/iir/peq.rs` (lines 692-1114), `src/traits.rs` (line 70) | `FirDesignContext` allocates new `Vec` buffers per call (`linear_freqs`, `magnitude`, `spectrum`, `ln_mag`), `generate_kirkeby_correction` lacks `sample_rate` validation, and production code contains `89` `.unwrap()` sites (mostly infallible `String`/`Vec<u8>` `write!` in `peq.rs` and `lit()`). | Degrades repeated offline room-EQ optimization throughput and inflates `guardrails/panic-baseline.json` (`186` `unwrap_used`, `14` `expect_used`). | Reuse `FirDesignContext` internal scratch buffers across calls, validate `FirDesignConfig` finiteness/positivity, eliminate production `.unwrap()`/`.expect()` outside documented panicking `Fir` constructors, and ratchet `guardrails/panic-baseline.json`. |

---

## Annex A: Glossary and acronyms { #annex-a-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-dc"></a>**DC** | Direct Current. Zero-Hertz (`0 Hz`) frequency endpoint. | [Section 2.1](#transfer-invariants) |
| <a id="glossary-df1"></a>**DF-I** | Direct Form I. Four-state biquad difference equation realization. | [Section 3](#realtime-and-simd) |
| <a id="glossary-dtft"></a>**DTFT** | Discrete-Time Fourier Transform. Unit-circle complex spectrum of a streamed impulse response. | [Section 2.2](#wolfram-tolerances) |
| <a id="glossary-fft"></a>**FFT** | Fast Fourier Transform. Block discrete Fourier transform used in offline FIR synthesis. | [Section 2.1](#transfer-invariants) |
| <a id="glossary-qr"></a>**QR** | Orthogonal-Triangular Decomposition. Modified Gram-Schmidt matrix factorization used in Kautz least-squares and Gauss-Newton steps. | [Section 2.1](#transfer-invariants) |
| <a id="glossary-rbj"></a>**RBJ** | Robert Bristow-Johnson. Standard bilinear-transform audio biquad cookbook formulas. | [Section 2.1](#transfer-invariants) |
| <a id="glossary-svf"></a>**SVF** | State-Variable Filter. Coupled two-integrator filter topology in `svf.rs`. | [Section 2.1](#transfer-invariants) |
| <a id="glossary-tdf2"></a>**TDF-II** | Transposed Direct Form II. Two-state canonical second-order filter recurrence. | [Section 2.1](#transfer-invariants) |
| <a id="glossary-tpt"></a>**TPT** | Topology-Preserving Transform. Zavalishin trapezoidal discretization preserving analog prototype structure. | [Section 2.1](#transfer-invariants) |
