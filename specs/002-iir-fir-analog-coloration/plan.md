# Implementation plan: `math-analog` numerical correctness and real-time performance

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Spec:** [spec.md](spec.md)
* **Contract:** [contracts/analog-models-and-realtime.md](contracts/analog-models-and-realtime.md)

## 1. Technical context { #technical-context }

* **Target crate:** `math-analog` (`crates/math-analog/`, library target `math_audio_analog` v0.6.9, Rust 2024 edition, pinned toolchain `1.92.0`).
* **Layer 1 dependency boundary:** Depends strictly downward within `math-audio` on `math-dsp` and `math-iir-fir` (plus `rustfft` and `thiserror`), with `math-optimisation`, `ndarray`, and `serde` isolated behind the optional `fitting` Cargo feature for offline identification. Zero dependencies on `autoeq`, `sotf-daw`, `sotf-capture`, `sotf-systemwide`, `sotf`, or UI/audio-driver crates.
* **Architectural scope:** Hardening and hot-path solver optimization across the nine `AnalogModel` processors (`harmonics`, `static_color`, `hammerstein`, `stateful`, `console_preamp`, `diode_clipper`, `triode_stage`, `tonestack`), the six reusable physical/antialiasing modules (`dk`, `wdf`, `faraday`, `hermite_lut`, `stateful_adaa`, `oversample`), and offline measurement/identification modules (`effects`, `swept_sine`, `analysis`, `fitting`) with zero breaking changes to public signatures.
* **Primary verification targets:** `just qa-analog` (`78%` line-coverage ratchet + 6 report examples + `harmonics` Criterion bench), `tests/realtime.rs` (`stats_alloc`), `tests/contracts.rs` (partition independence), `tests/performance.rs` (`25%` real-time CPU budget), `11` Wolfram golden tests in `math-qa`, and `guardrails/panic-baseline.json` ratchet reduction.

## 2. Constitution check { #constitution-check }

Tier 0 constitution: `all_of_sotf/.specify/memory/constitution.md` v1.1.0 (superproject root). Rule ids such as SK-4/T0-x resolve there.

| Rule / Principle | Status | Code-grounded verification and gap disposition |
| :--- | :---: | :--- |
| Tier 0 Principle 1 & `math-audio` Principle 1: Layer 1 zero-upward dependency isolation (`T0-1`) | Pass | `crates/math-analog/Cargo.toml` depends only on `math-dsp`, `math-iir-fir`, optional `math-optimisation` (`fitting`), `rustfft`, `ndarray`, `serde`, and `thiserror`. Acyclic Layer 1 flow is preserved and public signatures are unchanged. |
| Tier 0 Principle 2: Real-time audio callback safety (`T0-3`) | Gap flagged (remediated in `tasks.md`) | `tests/realtime.rs` verifies zero allocations across core `process_interleaved` loops, but `HammersteinModel::set_pre_filter` allocates a `Vec` on prepared models (`GAP-ANA-03`), `set_defects`/`set_tape_eq_curve` re-invoke `prepare` (`GAP-ANA-08`), and none of the nine `process_interleaved` methods installs a `!Send` FTZ guard (`GAP-ANA-05`). |
| Tier 0 Principle 3: Defense-in-depth security boundaries | Pass | Pure in-memory numerical DSP and offline spectral characterization crate with zero IPC, network, file-opening, or secret-handling surface. |
| Tier 0 Principle 4: Reproducible pins and standalone workspace builds (`T0-2`) | Pass | Zero Git dependencies in `crates/math-analog/Cargo.toml`; builds and passes tests standalone in `math-audio` with and without `--features fitting`. |
| Tier 0 Principle 5: Red-to-green verification and TokenSave navigation (`T0-4`) | Pass | Full crate and Wolfram golden surface audited via TokenSave MCP tools (`tokensave_status`, `tokensave_files`, `tokensave_read`, `tokensave_search`); `tasks.md` places failing regression/allocation/partition tests (Phase 1) strictly before production edits (Phase 2). |
| `math-audio` Principle 2 & Rule `MA-1`: Finite-input validation and deterministic non-finite sample recovery | Gap flagged (remediated in `tasks.md`) | The nine `AnalogModel` paths sanitize inputs and wrap outputs in `DcBlocker` + `finite_output`, and `FaradayCoreModel` sanitizes `v_in`, whereas `DkCircuit` (`GAP-ANA-01`), `WdfDiodeClipper`, `StatefulAdaaDiodeClipper`, `HalfBand2x`/`Oversampler4x`, `DryDelayAligner` (`GAP-ANA-02`), `HammersteinPreFilter` (`GAP-ANA-03`), and `HermiteAdaaTable`/`SynchronizedSweep`/`SlewRateLimiter`/`PowerSupplySag` (`GAP-ANA-07`) have non-finite parameter or sample-poisoning defects. |
| `math-audio` Principle 2 & Rule `MA-2`: Thread-affine `!Send` and `!Sync` FTZ guards | Gap flagged (remediated in `tasks.md`) | `math-analog` reuses `math_audio_iir_fir::denormals::ScopedFlushToZero` (which is `!Send + !Sync`), but does not currently arm it inside `AnalogProcessor::process_interleaved` (`GAP-ANA-05`). Phase 2 installs it across all nine processors. |
| `math-audio` Principle 3 & Rule `MA-3`: Cross-architecture SIMD parity and `x86-64-v2` baseline floor | Gap flagged (remediated in `tasks.md`) | `chebyshev_basis_simd`, `softclip_static_simd`, and `hardclip_static_simd` come from runtime-dispatched `math-dsp::simd` with scalar parity tested in `tests/performance.rs:187`, but `StaticColorModel` (`AntiAliasing::Off`) mismatches `f64` per-frame vs `f32` batch arithmetic across smoother settling (`GAP-ANA-04`). |
| `math-audio` Principle 4 & Rule `MA-4`: Bounded solver termination | Pass (hardened in `tasks.md`) | `solve_bounded_nonlinear`, `DiodeClipperModel`, `TriodeStageModel`, and `FaradayCoreModel` cap iterations at `64`; `WdfDiodeClipper`, `DkCircuit`, and `StatefulAdaaDiodeClipper` cap at `24`; `fit_hammerstein` bounds DE and LM budgets (`GAP-ANA-01` fixes fake `NaN` convergence in `DkCircuit`, and `GAP-ANA-06` cuts average Newton steps in `DiodeClipper` and `TriodeStage`). |

## 3. Architecture, numerical invariants, and performance design { #architecture }

### 3.1 Non-finite sample recovery across physical circuit and oversampling engines { #engine-finiteness }

1. **Nodal Discretization-Kernel ([DK](#glossary-dk)) solver (`GAP-ANA-01`):** `DkCircuit::process_sample` will map non-finite `u` to `0.0`, reject any Newton iterate whose nonlinear law returns non-finite `curr` or `jac_f` (falling back to zero nonlinear current or previous bounded `v_last` without corrupting `self.state`), and update `solve_small_linear` to return `None` whenever `!max_abs.is_finite() || max_abs <= 1e-18`. `DkCircuit::<1, 1>::rc_shunt_nonlinear` will clamp `r_ohm`, `c_farad`, and `sample_rate` to finite positive intervals (`[1e-9, 1e12]`, `[1e-15, 1.0]`, `[1.0, 1e7]`) so `2 * g_c * r_eq` is always finite.
2. **Wave Digital Filter ([WDF](#glossary-wdf)), Stateful Antiderivative Antialiasing ([ADAA](#glossary-adaa)), Polyphase Oversamplers, and Aligners (`GAP-ANA-02`):** `WdfResistor`, `WdfCapacitor`, `WdfInductor`, `WdfResistiveVoltageSource`, and `StatefulAdaaDiodeClipper` constructors/setters will clamp resistance, capacitance, inductance, saturation current, thermal voltage, and sample rate into finite positive intervals. `WdfDiodeClipper::process_sample`, `StatefulAdaaDiodeClipper::process_sample`, `HalfBand2x::upsample`/`downsample`/`process_sample`, `Oversampler4x::process_sample`, and `DryDelayAligner::process` will sanitize non-finite inputs and nonlinear closure outputs to `0.0` and clear any non-finite allpass/reactive intermediate to `0.0` so recovery is deterministic on the very next finite sample.
3. **LUT, Swept-Sine, and Sag/Slew edge guards (`GAP-ANA-07`):** `HermiteAdaaTable::build` will assert `x_min.is_finite() && x_max.is_finite()`, and `eval`/`eval_ad1`/`eval_ad2` will return `0.0` on `NaN`. `SynchronizedSweep::new` will assert finiteness on all four parameters and cap `n_samples` to a sane offline ceiling (`<= 1 << 26` samples) before allocation, while `harmonics_to_monomial_branches` will bound `ir_len` to the minimum length across harmonic vectors. `PowerSupplySag::process` and `SlewRateLimiter::process` will replace `.is_nan()` with `!input.is_finite()`.

### 3.2 Real-time callback allocation removal, FTZ protection, and partition parity { #realtime-hardening }

1. **In-place prepared updates (`GAP-ANA-03`, `GAP-ANA-08`):** `HammersteinModel::prepare` will pre-allocate one `Biquad<f32>` per channel alongside a `pre_filter_active: bool` flag (validating strict `0.0 < frequency_hz < nyquist` and finite `q`, `db_gain`), so `set_pre_filter` updates coefficients in place via `Biquad::update_params` with `0` heap allocations and preserved delay state. Similarly, `TapeModel`, `TransformerModel`, `ConsolePreampModel`, `DiodeClipperModel`, `TriodeStageModel`, and `ToneStackModel` will update `DefectState` and `TapeEqState` in place on already-prepared channels (pre-allocating the tiny `66`-float `MAX_DEFECT_DELAY_SAMPLES` ring buffer per channel during `prepare`) so `set_defects` and `set_tape_eq_curve` neither reallocate `self.channels` nor reset active `ControlSmoother` trajectories.
2. **Thread-affine block Flush-to-Zero ([FTZ](#glossary-ftz)) (`GAP-ANA-05`):** Every `process_interleaved` implementation (`HarmonicModel`, `StaticColorModel`, `HammersteinModel`, `TapeModel`, `TransformerModel`, `ConsolePreampModel`, `DiodeClipperModel`, `TriodeStageModel`, `ToneStackModel`) will bind `let _ftz = math_audio_iir_fir::denormals::ScopedFlushToZero::new()` after `checked_block_len`, protecting internal `Biquad<f32>`, `Biquad<f64>`, and state-space loops for the entire block.
3. **Bit-exact `Off`-mode partition independence (`GAP-ANA-04`):** `StaticChannelState::process` (`AntiAliasing::Off`) will evaluate `driven.tanh()` and `driven / (1.0 + driven.abs())` in `f32` (matching `process_off_batch` and `softclip_static_simd`), and `process_off_batch` will only activate when every smoother satisfies `current == target` (exact settled state after snap, rather than pre-snap `<= 1e-6`), guaranteeing bit-identical outputs across any block partitioning during and after parameter ramps.

### 3.3 Nonlinear solver hot-path acceleration { #solver-acceleration }

1. **Asymptotic Shockley warm-start in `DiodeClipperModel` (`GAP-ANA-06`):** In `ClipperChannelState::solve_node`, because `f(V) = r_g_lin * V - rhs + R * 2 I_s sinh(V / (N V_t))` is strictly odd when `rhs == 0` and strictly monotone increasing, `V` always shares the sign of `rhs` and lies strictly within `[0, min(SOLVER_RAIL_V, rhs / r_g_lin)]` for `rhs >= 0` (symmetrically for `rhs < 0`). When `|linear_estimate|` exceeds the diode knee (`N * V_t * ln(1 + |rhs| / (R * I_s))`), initializing `value` from the analytical Shockley asymptotic inverse `sign(rhs) * N * V_t * asinh(|rhs| / (2 * R * I_s))` places the starting iterate within a few millivolts of the exact root, dropping worst-case transient Newton iterations from `25..45` down to `2..4` `exp()` evaluations while keeping the exact same `1e-4 V` residual tolerance and safeguarded bisection fallback.
2. **Full-range `O(1)` Lookup Table ([LUT](#glossary-lut)) coverage in `TriodeStageModel` (`GAP-ANA-06`):** At maximum `+36 dB` drive (`gain = 63.0957`) and `±16.0` sanitized input rails, `grid_ac` spans `[-1010, +1010] V`. For negative grid excursions below `-4.0 V`, Koren plate current is identically `0.0` (`e_1 <= 0`, cutoff), where the exact load-line solution has closed form `plate_ac = QUIESCENT_PLATE_A * ac_plate_load()` (`+126.99 V` constant rail!). For positive grid excursions up to `+1024 V`, adding a coarse high-drive Hermite extension table over `[16.0, 1024.0] V` (or log-compressed positive coordinate) alongside the fine `512`-interval `[-16.0, 16.0] V` table guarantees `O(1)` ~6-FLOP evaluation across `100%` of legal driven inputs with `< 0.05 mV` error and `0` fallbacks into the 64-iteration `powf`/`exp` Newton solver.

## 4. Verification and benchmark gates { #verification }

1. **Crate quality-assurance ladder (`just qa-analog`):**
   * Formatting and lints: `cargo fmt -p math-analog -- --check`, `cargo clippy -p math-analog --all-targets -- -D warnings`, and `cargo clippy -p math-analog --all-targets --features fitting -- -D warnings`.
   * Unit, integration, property, and doc tests: `cargo test -p math-analog --lib --release`, `cargo test -p math-analog --tests --release`, `cargo test -p math-analog --all-targets --features fitting --release`, and `cargo test -p math-analog --doc`.
   * Coverage ratchet: `CARGO_PROFILE_RELEASE_OPT_LEVEL=0 cargo llvm-cov -p math-analog --summary-only --release --fail-under-lines 78`.
   * Characterization report examples: `analysis_report`, `alias_reference_report`, `console_preamp_report`, `model_matrix_report`, `component_report`, and `fitting_report --features fitting`.
2. **Real-time allocation, partition, and CPU budget gates:**
   * `cargo test -p math-analog --test realtime --release`: `0` heap allocations and `0` reallocations across all `9` models, `1/2/6/12` channels, `reset`, and live parameter updates (including `set_pre_filter`, `set_defects`, `set_tape_eq_curve`).
   * `cargo test -p math-analog --test contracts --release`: bit-exact randomized callback-partition independence across all `9` models and all `3` `AntiAliasing` modes (`Off`, `Adaa1`, `Adaa2`).
   * `cargo test -p math-analog --test performance --release` and `cargo bench -p math-analog --bench harmonics -- --quick`: `<= 25%` CPU callback budget at `2,048` frames / `48 kHz`, SIMD Chebyshev speedup over scalar at `6` and `12` channels, and reduced median/p95/worst CPU times on `DiodeClipperModel` (model `6`) and driven `TriodeStageModel` (model `7`).
3. **Wolfram symbolic oracle cross-validation (`math-qa`):**
   * Execute `wolfram_analog_circuits`, `wolfram_analog_distortion`, `wolfram_analog_effects_edge`, `wolfram_analog_faraday_core`, `wolfram_analog_hammerstein_ad2`, `wolfram_analog_harmonics_ad2`, `wolfram_analog_hermite_adaa2`, `wolfram_analog_hermite_extreme`, `wolfram_analog_jiles_atherton`, `wolfram_analog_window_chirp`, `wolfram_halfband_response`, and `wolfram_synchronized_sweep`.

---

## Annex A: Glossary and acronyms { #annex-a-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-adaa"></a>**ADAA** | Antiderivative Antialiasing. Continuous-time antiderivative waveshaping and implicit diode integration. | [Section 3.1](#engine-finiteness) |
| <a id="glossary-dk"></a>**DK** | Discretization-Kernel. Trapezoidal nodal state-space circuit reduction in `crates/math-analog/src/dk.rs`. | [Section 3.1](#engine-finiteness) |
| <a id="glossary-ftz"></a>**FTZ** | Flush-to-Zero. Thread-local CPU floating-point mode flushing subnormals to zero (`ScopedFlushToZero`). | [Section 3.2](#realtime-hardening) |
| <a id="glossary-lut"></a>**LUT** | Lookup Table. Uniform-grid cubic Hermite spline table used for `O(1)` triode and ADAA evaluation. | [Section 3.3](#solver-acceleration) |
| <a id="glossary-wdf"></a>**WDF** | Wave Digital Filter. Port-adapted wave-scattering circuit primitives in `crates/math-analog/src/wdf.rs`. | [Section 3.1](#engine-finiteness) |
