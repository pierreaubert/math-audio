# Implementation plan: `math-iir-fir` numerical correctness and real-time performance

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Spec:** [spec.md](spec.md)
* **Contract:** [contracts/iir-fir-numerical-and-realtime.md](contracts/iir-fir-numerical-and-realtime.md)

## 1. Technical context { #technical-context }

* **Target crate:** `math-iir-fir` (`crates/math-iir-fir/`, library target `math_audio_iir_fir` v0.7.0, Rust 2024 edition, pinned toolchain `1.92.0`).
* **Layer 1 dependency boundary:** Standalone foundation crate in `math-audio` with zero dependencies on sibling `math-audio` crates or higher-layer SOTF workspaces, consumed directly by `math-dsp`, `math-rir`, `math-autodiff`, `math-analog`, `autoeq`, `sotf-daw`, and `sotf`.
* **Architectural scope:** Hardening and hot-path optimization of existing public filter and crossover primitives (`Biquad`, `BiquadBank`, `WarpedBiquad`, `KautzSection`, `KautzFilter`, `KautzCorrection`, `SvfFilter`, `Fir`, `FirDesignContext`, `Crossover`, `Lr4Crossover`, `Lr8Crossover`, `FirCrossover`, `filtfilt`, `phase_smooth`, `peq`, and `denormals`) without breaking any public type or function signature.
* **Primary verification targets:** `just qa-iir-fir` (`80%` line-coverage ratchet), Wolfram golden cross-checks in `math-qa`, `qa/fir-negative-controls/run.py` mutation harness, `stats_alloc` zero-allocation tests, and `guardrails/panic-baseline.json` ratchet reduction.

## 2. Constitution check { #constitution-check }

Tier 0 constitution: `all_of_sotf/.specify/memory/constitution.md` v1.1.0 (superproject root). Rule ids such as SK-4/T0-x resolve there.

| Rule / Principle | Status | Code-grounded verification and gap disposition |
| :--- | :---: | :--- |
| Tier 0 Principle 1 & `math-audio` Principle 1: Layer 1 zero-upward dependency isolation (`T0-1`) | Pass | `crates/math-iir-fir/Cargo.toml` depends solely on third-party math/serialization crates with zero workspace or upward dependencies. Public signatures are preserved, so no Tier 0 cross-repo contract is required. |
| Tier 0 Principle 2: Real-time audio callback safety (`T0-3`) | Gap flagged (remediated in `tasks.md`) | `Biquad` and prepared `Fir` satisfy zero-allocation and FTZ rules, but `SvfFilter::new`/`update_params` panic on `sample_rate <= 2.004` (`GAP-IIR-01`), `BiquadBank`/`SvfFilter`/`WarpedBiquad`/`Kautz*` omit block FTZ guards and non-finite sample recovery (`GAP-IIR-02`..`05`), and production code retains `186` `unwrap_used` and `14` `expect_used` (`GAP-IIR-08`). |
| Tier 0 Principle 3: Defense-in-depth security boundaries | Pass | Pure in-memory numerical DSP crate with no network, IPC, or credential surface (`save_fir_to_wav` accepts an explicit caller `&Path` in offline tooling only). |
| Tier 0 Principle 4: Reproducible pins and standalone workspace builds (`T0-2`) | Pass | Zero Git dependencies in `crates/math-iir-fir/Cargo.toml` and root `math-audio/Cargo.toml`. Standalone workspace builds and tests pass independently. |
| Tier 0 Principle 5: Red-to-green verification and TokenSave navigation (`T0-4`) | Pass | Codebase audited via TokenSave (`tokensave_status`, `tokensave_files`, `tokensave_read`, `tokensave_search`), and `tasks.md` orders failing regression/property/parity/allocation tests (Phase 1) strictly ahead of production fixes (Phase 2). |
| `math-audio` Principle 2 & Rule `MA-1`: Infallible filter constructor finiteness and non-finite sample recovery | Gap flagged (remediated in `tasks.md`) | `Biquad::new`/`update_params` enforce `sqrt(epsilon)` Nyquist margins and `NaN` clamping, whereas `SvfFilter` (`GAP-IIR-01`, `GAP-IIR-02`), `BiquadBank` (`GAP-IIR-03`), `KautzSection`/`KautzFilter`/`KautzCorrection` (`GAP-IIR-04`), `WarpedBiquad` (`GAP-IIR-05`), and `Fir::check_srate` (`GAP-IIR-06`) fail finiteness or non-finite sample recovery checks. |
| `math-audio` Principle 2 & Rule `MA-2`: Thread-affine `!Send` and `!Sync` FTZ guards | Pass | `ScopedFlushToZero` in `crates/math-iir-fir/src/denormals.rs:99` carries `PhantomData<*mut ()>` and two `compile_fail` doctests proving `!Send` and `!Sync`. Phase 1 adds explicit unit static-assertion coverage and extends block-entry usage across all recursive block processors. |
| `math-audio` Principle 3 & Rule `MA-3`: Cross-architecture SIMD parity and `x86-64-v2` baseline floor | Gap flagged (remediated in `tasks.md`) | Existing `f64` AVX2/FMA and NEON kernels use runtime `is_x86_feature_detected!` + `#[target_feature(enable = "avx2,fma")]` and scalar fallbacks, respecting `x86-64-v2`. Phase 2 adds linearized block convolution and `f32` SIMD parity for general/symmetric `Fir` and `FirCrossover` (`GAP-IIR-06`, `GAP-IIR-07`) with multi-target parity tests. |
| `math-audio` Principle 4 & Rule `MA-4`: Bounded solver termination and analytical gradient verification | Pass | `fit_correction` in `iir/kautz/correction_fit.rs` enforces `max_iterations > 0`, `MAX_BACKTRACKS = 10`, `MAG_FLOOR = 1e-12`, and regularized QR without panicking (`math-autodiff` owns `MA-4` adjoint tests). |

## 3. Architecture, numerical invariants, and performance design { #architecture }

### 3.1 Unified finite-parameter and non-finite-sample discipline { #finiteness-design }

Every recursive and non-recursive processor will share one crate-internal sanitization module (`iir::sanitize` or `traits` helpers) so parameter and sample rules cannot diverge across modules:

1. **Parameter sanitization (`MA-1`):** A shared `sanitize_rate_and_freq<T: FilterFloat>(srate: T, freq: T) -> (T, T)` helper maps non-finite or non-positive sample rates to `48_000.0` and clamps non-finite, non-positive, or super-Nyquist frequencies to `[nyquist * sqrt(eps), nyquist * (1 - sqrt(eps))]`. `SvfFilter::update_coefficients`, `KautzSection::new`, `WarpedBiquad::new`/`update_params`, `BiquadBank::update_params`, and `Lr4Crossover`/`Lr8Crossover::set_frequency` adopt this helper and clamp `q` to finite values `>= 0.01` (`>= 0.1` in `KautzSection`) while bounding decibel gain so `10^(gain_db / 40)` remains finite in `f32` and `f64`. Fallible `Fir::try_*` helpers add `srate.is_finite()`, `kaiser_beta.is_finite()`, and `coeffs.iter().all(|c| c.is_finite())`.
2. **Sample sanitization and block Flush-to-Zero ([FTZ](#glossary-ftz)):** `sanitize_sample<T: FilterFloat>(x: T) -> T` (`if x.is_finite() { x } else { T::zero() }`) is applied at the input of `SvfFilter`, `BiquadBank`, `WarpedBiquad`, `KautzSection::process_section` (covering both `KautzFilter` and `KautzCorrection` even when `bypass == true`), `Fir`, and `FirCrossover`. Every block entry point (`SvfFilter::process_block`, `BiquadBank::process_interleaved_block`, `WarpedBiquad::process_block`, `KautzFilter::process_block`, `KautzCorrection::process_block`) installs `let _ftz = ScopedFlushToZero::new()` once at block entry.

### 3.2 Hot-path throughput optimizations { #hotpath-design }

1. **Lazy inverse state mapping in `WarpedBiquad` (`GAP-IIR-05`):** During steady-state `process` and `process_block`, `WarpedBiquad<T>` will advance only the two-state `PhysicalState<T>` Transposed Direct Form II ([TDF-II](#glossary-tdf2)) recurrence in local registers (`5` multiplies/adds per sample, `3` for `PeakMatched`), eliminating the four per-sample auxiliary `allpass_step` calls. The legacy four-element allpass history `(ap_x1_s, ap_x2_s, s_y1, s_y2)` is reconstructed on demand via the closed-form 2x2 linear inverse of `PhysicalState::from_history` only when `update_params` or `serde::Serialize` runs.
2. **Linearized general FIR block convolution and `f32` SIMD (`GAP-IIR-06`):** `Fir::process_block_general` will use the pre-allocated `self.scratch` (`n_taps - 1 + chunk.len()`) and `self.coeffs_rev` buffers populated by `Fir::prepare`, computing `4` to `8` output samples in parallel per outer loop iteration via runtime-dispatched `avx2,fma` (`f32` and `f64` on `x86_64`) and `neon` (`f32` and `f64` on `aarch64`) kernels with exact doubled-ring-buffer tail restoration, plus an `f32` `avx2,fma` symmetric block kernel mirroring `process_block_symmetric_f32_neon`. In `Biquad::process_block_df1_avx2`, constant coefficient registers (`coeff1`, `coeff2`, `coeff3`) are hoisted above the `quad_end` loop.
3. **Folded SIMD `FirCrossover` and `O(1)` IIR crossover resets (`GAP-IIR-07`):** `FirCrossover<T>` will replace its per-tap modulo scalar loop with per-channel `Fir<T>` symmetric convolution plus a contiguous power-of-two or doubled center-tap delay tap (`delay = (n_taps - 1) / 2`), inheriting symmetric tap folding and Single Instruction, Multiple Data ([SIMD](#glossary-simd)) acceleration while preserving exact `high = delayed_input - low` reconstruction. `Lr4Crossover::reset` and `Lr8Crossover::reset` will invoke `Biquad::reset()` on each stage instead of `Biquad::new(...)`, and `MultibandLr8Crossover::process_frame` will swap `self.carry` and `self.scratch` via `std::mem::swap`.
4. **Zero-reallocation `FirDesignContext` and zero-unwrap production code (`GAP-IIR-08`):** `FirDesignContext` will store reusable frequency, linear-magnitude, complex-spectrum, and Hilbert log-magnitude buffers on `self` so repeated `generate_fir_from_response` and `generate_kirkeby_correction` calls perform zero intermediate `Vec` allocations after warm-up (allocating only the returned `Vec<f64>` tap vector). Formatters in `peq.rs` will append via `String::push_str` / infallible buffer helpers instead of `.unwrap()`, reducing production `unwrap_used` to `0`.

## 4. Verification and benchmark gates { #verification }

1. **Crate quality-assurance ladder (`just qa-iir-fir`):**
   * Formatting and strict workspace lints: `cargo fmt -p math-iir-fir -- --check` and `cargo clippy -p math-iir-fir --all-targets -- -D warnings`.
   * Unit, integration, property, and doc tests: `cargo test -p math-iir-fir --lib --release`, `cargo test -p math-iir-fir --tests --release`, and `cargo test -p math-iir-fir --doc`.
   * Line coverage ratchet: `CARGO_PROFILE_RELEASE_OPT_LEVEL=0 cargo llvm-cov -p math-iir-fir --summary-only --release --fail-under-lines 80`.
2. **Cross-architecture SIMD parity and negative-control mutation gate (`MA-3`):**
   * On `x86_64`, execute `prepared_processing`, `audit_regressions`, and SIMD parity tests across three feature matrix configurations: `RUSTFLAGS="-C target-feature=+avx2,+fma"`, `RUSTFLAGS="-C target-feature=+avx2,-fma"`, and `RUSTFLAGS="-C target-feature=-avx2,-fma"`, plus `x86-64-v2` disassembly check verifying zero unguarded `AVX`/`FMA` instructions outside runtime CPUID dispatch.
   * On `aarch64`, execute native `NEON` vs scalar reference parity checks across odd/prime tap lengths (`1, 2, 3, 7, 31, 64, 127, 128, 512, 1025`) and unaligned callback lengths (`1, 3, 7, 15, 31, 33, 63, 129, 544`).
   * Run `python3 qa/fir-negative-controls/run.py` on `x86_64` (or Rosetta `--target x86_64-apple-darwin`) to confirm `prepared_fir_and_filtfilt_contracts` executes the AVX2 kernel and kills both historical mutation patches (`e57bf1e` and `38e72e0`).
3. **Wolfram symbolic oracle cross-validation (`math-qa`):**
   * Run `cargo test -p math-qa --test 'wolfram_*'` covering `wolfram_biquad_response`, `wolfram_shelf_q`, `wolfram_filters_edge_cases`, `wolfram_svf_response`, `wolfram_warped_guard`, `wolfram_kautz_correction`, `wolfram_kirkeby_window`, `wolfram_iir_kirkeby_overflow`, `wolfram_iir_phase_dc_interp`, `wolfram_iir_phase_smooth_degeneracy`, and `wolfram_peq_loudness_gain`.
4. **Zero-allocation and Criterion throughput benchmarks:**
   * Extend `tests/prepared_processing.rs` (`stats_alloc::INSTRUMENTED_SYSTEM`) to assert `0` allocations and `0` reallocations across `Biquad::process_block`, `BiquadBank::process_interleaved_block`, `SvfFilter::process_block`, `WarpedBiquad::process_block`, `KautzCorrection::process_block`, `Fir::process_block` (symmetric and asymmetric), all crossovers, `filtfilt_into`, `peq_spl_into`, and warmed `FirDesignContext` scratch reuse.
   * Run `biquad_bench`, `audit_hot_paths`, `response_bench`, `fir_design_bench`, and `filter_bench` to record before/after throughput gains on `WarpedBiquad`, asymmetric/`f32` `Fir`, `FirCrossover`, and `FirDesignContext`.

---

## Annex A: Glossary and acronyms { #annex-a-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-ftz"></a>**FTZ** | Flush-to-Zero. Thread-local hardware CPU mode flushing subnormal floating-point values to zero (`ScopedFlushToZero`). | [Section 3.1](#finiteness-design) |
| <a id="glossary-simd"></a>**SIMD** | Single Instruction, Multiple Data. Vectorized CPU instruction paths (`AVX2`/`FMA` on `x86_64`, `NEON` on `aarch64`). | [Section 3.2](#hotpath-design) |
| <a id="glossary-tdf2"></a>**TDF-II** | Transposed Direct Form II. Canonical two-state biquad recurrence used in high-Q and `WarpedBiquad` physical realizations. | [Section 3.2](#hotpath-design) |
