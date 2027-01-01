# Contract: Benchmark function registry and Wolfram oracle verification harness

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Parent spec:** [spec.md](../spec.md)
* **Crates:** `math-test-functions` (`lib`: `math_audio_test_functions`) and `math-qa` (`lib`: `math_qa`, `bin`: `verify-qa-results`)

## 1. `math-test-functions` API and registry contract { #test-functions-contract }

`math-test-functions` stands at the root of Layer 1 with zero internal workspace dependencies (`ndarray` only in library builds, while `clap`, `plotly`, and `directories` are gated behind `features = ["plotly"]` for `bin/plot_functions.rs`). It exports 126 objective and inequality-constraint functions (`fn(&Array1<f64>) -> f64`), `g09_optimum() -> Array1<f64>`, bounds constructors, and the function metadata registry.

```rust
/// Canonical arity rule for a benchmark or constraint function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AritySpec {
    /// Function requires an exact coordinate count (e.g. `2` for `beale`, `7` for `g09_objective`).
    Exact(usize),
    /// Function requires at least `min` coordinates (e.g. `min = 1` for `sphere`, `min = 2` for `rosenbrock`).
    AtLeast(usize),
    /// Function requires a positive multiple of `step` (e.g. `step = 4` for full-block `powell`).
    MultipleOf { min: usize, step: usize },
}

/// Non-panicking evaluation error for dynamic or untrusted coordinate vectors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvalError {
    UnknownFunction { name: String },
    InvalidArity { name: &'static str, expected: AritySpec, got: usize },
}

/// Metadata for each of the 126 registered test and constraint functions.
#[derive(Debug, Clone)]
pub struct FunctionMetadata {
    pub name: String,
    pub func: fn(&Array1<f64>) -> f64,
    pub arity: AritySpec,
    pub bounds: Vec<(f64, f64)>,
    pub global_minima: Vec<(Vec<f64>, f64)>,
    pub inequality_constraints: Vec<fn(&Array1<f64>) -> f64>,
    pub equality_constraints: Vec<fn(&Array1<f64>) -> f64>,
    pub description: String,
    pub multimodal: bool,
    pub dimensions: Vec<usize>,
}

/// Borrow the static once-initialized registry without per-call HashMap reconstruction.
pub fn function_metadata_registry() -> &'static HashMap<String, FunctionMetadata>;

/// Cloned map retained for backwards source compatibility, backed by `METADATA_CACHE.clone()`.
pub fn get_function_metadata() -> HashMap<String, FunctionMetadata>;

/// Fallible arity-checked evaluation by canonical function name.
pub fn try_evaluate(function_name: &str, x: &Array1<f64>) -> Result<f64, EvalError>;
```

### 1.1 Numerical and throughput invariants for `math-test-functions` { #test-functions-invariants }

1. **Symbolic accuracy:** At every finite interior test point and literature optimum in `wolfram/test_functions.wls`, `rel_error(actual, expected) <= 1e-12` for non-zero targets and `|actual - expected| <= 1e-9` at exact zeros (`f* = 0`).
2. **Empty and low-dimensional safety:** Variable-dimension functions (`ackley`, `katsuura`, `griewank`, `elliptic`, `levy`, `salomon`, `happycat`, `pinter`, `whitley`, `expanded_griewank_rosenbrock`) MUST check `x.is_empty()` (returning `0.0` or rejecting via `AritySpec::AtLeast(1)` in `try_evaluate`) so `0.0 / 0.0` and `f64::INFINITY - f64::INFINITY` never occur.
3. **1-D bounds preservation:** `get_function_bounds_vec(name, default_bounds)` MUST return `bounds` whenever `!bounds.is_empty()` (preserving `len() == 1` for `forrester_2008`, `gramacy_lee_2012`, and `gramacy_lee_function`), falling back to a 2-element `default_bounds` vector only when `name` is unknown.
4. **Zero-allocation hot evaluation:** Every function in `src/functions/*.rs` MUST evaluate purely on stack scalars and `&Array1<f64>` iterators/indexing with zero heap allocations. Criterion benchmarks (`benches/eval.rs`) MUST track `rosenbrock_30d`, `rastrigin_30d`, `ackley_30d`, `levy_30d`, `katsuura_30d`, `whitley_30d`, `g09_objective_7d`, and `metadata_lookup_cached`.

## 2. `math-qa` manifest, oracle, and result-record contract { #math-qa-contract }

`math-qa` enforces Computer Algebra System ([CAS](#glossary-cas)) cross-validation across all nine numerical crates in `math-audio` (`math-analog`, `math-autodiff`, `math-convex-hull`, `math-delaunay`, `math-dsp`, `math-iir-fir`, `math-optimisation`, `math-rir`, and `math-test-functions`), consuming them exclusively under `[dev-dependencies]` to preserve Principle 1 Directed Acyclic Graph ([DAG](#glossary-dag)) isolation.

### 2.1 `validation-manifest.toml` schema and invariants { #manifest-schema }

```toml
[[case]]
id = "math-qa.<slug>.v<major>"                  # Unique canonical case ID
owner = "math-<crate>"                          # Must match a workspace member crate name
script = "<case_snake>.wls"                     # Must exist under crates/math-qa/wolfram/
golden = "<case_snake>.json"                    # Must exist under crates/math-qa/wolfram/goldens/
allowance_sha256 = "<64-lowercase-hex>"         # SHA-256 of oracle "*tolerance*" fields (plus limit fallback)
test = "wolfram_<case_snake>"                   # Must exist at crates/math-qa/tests/<test>.rs
metric = "<metric_name>"                        # Non-empty metric identifier
unit = "<unit_name>"                            # Non-empty physical or dimensionless unit ("ratio", "dB", "rad", ...)
allowances = { comp_a = 0.03, comp_b = 1e-9 }   # Required iff metric == "max_error_over_entry_tolerance"
limit = 1.0                                     # Finite non-negative upper bound on recorded error
tolerance = "<human-readable tolerance claim>"  # Non-empty summary matching limit / allowances
tier = "smoke"                                  # Either "smoke" (fast CI) or "deep" (direct-summation spots)
```

### 2.2 `QA_RESULT:` wire record and `verify-qa-results` gate { #qa-result-wire }

```rust
pub fn rel_error(a: f64, b: f64) -> f64;
pub fn complex_rel_error(a: num_complex::Complex64, b: num_complex::Complex64) -> f64;
pub fn assert_close(actual: f64, expected: f64, tol: f64, what: &str);
pub fn assert_finite_close(actual: f64, expected: f64, tol: f64, what: &str);
pub fn assert_close_abs(actual: f64, expected: f64, tol: f64, what: &str);
pub fn reference(case: &str, script: &str) -> Option<serde_json::Value>;
pub fn allowance_digest(reference: &serde_json::Value) -> Result<String, String>;
pub fn verify_result_records(log: &str, manifest_toml: &str) -> Result<usize, String>;
```

Every `tests/wolfram_*.rs` integration test MUST emit exactly one `QA_RESULT: <json>` line to stdout upon passing:

1. **Single-metric cases:** `QaResult` serializes `case`, `pass: true`, `metric`, `unit`, `error` (`0.0 <= error <= limit`, finite), `tolerance` (`== limit` within `1e-12` relative tolerance), `allowance_sha256`, and `provenance` (`"live-engine"` when `WOLFRAMSCRIPT` is set, else `"checked-in-golden"`).
2. **Multi-component normalized cases (`metric == "max_error_over_entry_tolerance"`):** `NormalizedErrors::emit` serializes `components: BTreeMap<String, f64>` alongside `error = max_k (components[k] / allowances[k])` and `tolerance = 1.0`. `verify_result_records` recomputes `ratio` from `components` and `allowances`, requiring `(ratio - error).abs() <= 1e-12 * ratio.max(1.0)` and `ratio <= limit`.
3. **Multi-rate acoustic oracle convention:** Rate-dependent Digital Signal Processing ([DSP](#glossary-dsp)) and Time Difference of Arrival ([TDOA](#glossary-tdoa)) / Direction of Arrival ([DOA](#glossary-doa)) `.wls` scripts (`capture_tdoa.wls`, `capture_array.wls`, `reference_decimator.wls`) emit per-rate entry blocks covering low-rate (`6000`–`16000` Hz), CD-family (`44100`, `88200` Hz), and studio-family (`48000`, `96000` Hz) sample rates with explicit per-entry `*_tolerance*` fields hashed by `allowance_digest`.

## 3. Tier calibration and workspace oracle coverage matrix { #oracle-coverage }

| Workspace crate | Current manifest cases | Representative tolerance regime | Missing high-value modules requiring new `.wls` oracles |
| :--- | :---: | :--- | :--- |
| `math-test-functions` | 1 | `1e-12` rel (`1e-9` abs at zeros) across 127 functions | Arity/boundary edge cases & corrected symmetric optima (`ackley_n3`, `beale`, `binh_korn_weighted`) |
| `math-optimisation` | 16 | `0.0` exact sizing to `1e-12` wide-bound init; `1e-6` LM small-scale; `1e-3`..`5e-2` stochastic/surrogate optima | `continuous_area` (Gauss-Legendre + Conditional Value-at-Risk ([CVaR](#glossary-cvar))), `RbfSurrogate` cubic/Gaussian/multiquadric interpolation, `bayesian` `qEHVI` hypervolume, `cmaes` `Diagonal` & constrained penalty |
| `math-autodiff` | 17 | `1e-11`..`1e-9` analytical vs symbolic VJP/Jacobian | Covered by sibling spec `006` |
| `math-iir-fir` | 14 | `1e-9` complex biquad/Butterworth; `1e-6` State-Variable Filter ([SVF](#glossary-svf))/Kautz impulse | `lr4_crossover` / `lr8_crossover` power-complementary sum (`\|H_lp\|^2 + \|H_hp\|^2 = 1`), `filtfilt` zero-phase squared magnitude |
| `math-dsp` | 48 | `1e-12`..`1e-6` FFT/ADAA/windows; `0.03` sample TDOA across 6–96 kHz; `1e-3` dB deep waterfall/Morlet spots | Well covered (46 `smoke`, 2 `deep`) |
| `math-analog` | 11 | `1e-10` V Shockley diode; `0.02` V Koren triode; ADAA2/Jiles-Atherton/Hammerstein | Well covered |
| `math-rir` | 6 | `1e-4` Schroeder `T30`; `2e-3`..`8e-2` Speech Transmission Index ([STI](#glossary-sti)) | ISO 3382 full metric vector (`EDT`, `T20`, `C50`, `C80`, `D50`, `Ts`) and Abel-Huang Gaussian echo-density mixing time |
| `math-delaunay` | 4 | Exact topology / `1e-12` Voronoi polygon area & clipping | Well covered |
| `math-convex-hull` | 1 | `1e-4` 3D sliver/near-coplanar hull volume and surface area | Coincident/collinear degeneracy & exported mesh Euler characteristic |

## 4. Discovered correctness and performance gaps { #discovered-gaps }

| Gap ID | File and lines | Symbol / target | Constitutional / QA impact | Required remediation |
| :--- | :--- | :--- | :--- | :--- |
| **GAP-007-01** | `crates/math-test-functions/src/functions/ackley.rs:9-16`, `katsuura.rs:8-25` (plus N-D functions & fixed-arity `assert!`) | `ackley`, `katsuura`, `try_evaluate` | `ackley(&[])` computes `0.0 / 0.0 = NaN` and `katsuura(&[])` computes `Inf - Inf = NaN`; dynamic callers have no non-panicking way to check arity before calling fixed-D functions | Guard `x.is_empty()` across all variable-D functions and add `AritySpec` + `try_evaluate(name, x) -> Result<f64, EvalError>` |
| **GAP-007-02** | `crates/math-test-functions/src/get.rs:11-1924`, `src/types.rs:6-23`, `src/functions/beale.rs:5-7`, `katsuura.rs:6-25` | `get_function_metadata`, `get_function_bounds_vec`, `FunctionMetadata` | `get_function_metadata()` reallocates all 126 entries per call (`METADATA_CACHE` unused by it); `FunctionMetadata` lacks `func` pointer (causing `math-optimisation` duplication); `get_function_bounds_vec` corrupts 1-D bounds (`forrester_2008`, `gramacy_lee_*`) into 2-D; `beale` bounds/multimodal flag, `katsuura` doc formula, `ackley_n3` twin minima, and `binh_korn_weighted` minima have metadata drift | Add `func` and `arity` to `FunctionMetadata`, expose `function_metadata_registry() -> &'static ...` and back `get_function_metadata()` with `METADATA_CACHE.clone()`, preserve `bounds.len() == 1` in `get_function_bounds_vec`, and reconcile `beale`, `katsuura`, `ackley_n3`, and `binh_korn_weighted` metadata/docs |
| **GAP-007-03** | `crates/math-test-functions/Cargo.toml:14`, `src/lib.rs:30`, `benches/eval.rs:1-33` | `[dependencies].clap`, `#![allow(unused)]`, `benches` | Unconditional `clap` + `clap_derive` dependency bloats downstream Layer 1 library builds; crate-root `#![allow(unused)]` hides dead code; `eval.rs` benchmarks only 4 functions | Gate `clap` behind `plotly = ["dep:plotly", "dep:directories", "dep:clap"]`, remove `#![allow(unused)]`, and expand `benches/eval.rs` to cover `katsuura`, `whitley`, `g09_objective`, and cached metadata lookup |
| **GAP-007-04** | `Justfile:353-374`, `crates/math-qa/tests/qa_contract.rs:12-49`, `validation-manifest.toml` | `qa-mathqa-smoke`, `qa-goldens`, `manifest_cases_are_complete` | `qa-mathqa-smoke` runs only 11 hardcoded tests while manifest tags 116 cases `tier = "smoke"` (105 smoke cases skipped!); `qa_contract.rs` ignores `tier`, `owner`, and orphan `.wls`/`.json`/`tests/wolfram_*.rs` files; `qa-goldens` uses `tail -n 1` without JSON validation | Drive `qa-mathqa-smoke` and `qa-mathqa-deep` from `validation-manifest.toml` `tier` entries, enforce bidirectional file bijection + `tier`/`owner` validation in `qa_contract.rs`, and extract/validate the `{...}` JSON line atomically during `qa-goldens` |
| **GAP-007-05** | `crates/math-qa/src/lib.rs:200-309, 435-465`, `guardrails/panic-baseline.json` | `allowance_digest`, `NormalizedErrors::new`, `verify_result_records` | >100 of 118 manifest cases hash 0 bytes (`e3b0c442...`) because tolerances live only in Rust `const TOL`; `ratio != numeric[0]` and `numeric[1] != *limit` use exact float equality across JSON/TOML decimal round-trips; `NormalizedErrors::new` re-parses 1,550-line TOML via `.unwrap`/`.expect` on every call | Cache parsed manifest in `LazyLock`, use `1e-12` relative tolerance on `ratio` and `limit` round-trip checks in `verify_result_records`, eliminate avoidable `unwrap`/`expect` in `math-qa/src/lib.rs`, and require new/updated single-metric oracles to embed `"tolerance"` in `.wls` JSON |
| **GAP-007-06** | `crates/math-qa/wolfram/`, `crates/math-qa/tests/`, `validation-manifest.toml` | Workspace Wolfram oracle coverage | High-value numerical modules lack CAS goldens: `continuous_area` quadrature/CVaR, `RbfSurrogate`, `bayesian` `qEHVI` hypervolume, `lr4_crossover`/`lr8_crossover` + `filtfilt`, and ISO 3382 `C50`/`C80`/`D50`/`Ts`/mixing-time metrics | Author closed-form `.wls` oracles, checked-in `.json` goldens, `tests/wolfram_*.rs` comparisons, and `validation-manifest.toml` entries for these five module groups |

---

## Annex A: Glossary and acronyms { #annex-a-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-cas"></a>**CAS** | Computer Algebra System. Wolfram Engine symbolic and arbitrary-precision numerical reference evaluator. | [Section 2](#math-qa-contract) |
| <a id="glossary-cvar"></a>**CVaR** | Conditional Value-at-Risk. Tail-mean spatial loss scalarization in `math-optimisation::continuous_area`. | [Section 3](#oracle-coverage) |
| <a id="glossary-dag"></a>**DAG** | Directed Acyclic Graph. Acyclic workspace and crate dependency hierarchy enforced by Principle 1. | [Section 2](#math-qa-contract) |
| <a id="glossary-doa"></a>**DOA** | Direction of Arrival. Multi-microphone acoustic arrival-angle estimation validated across sample rates. | [Section 2.2](#qa-result-wire) |
| <a id="glossary-dsp"></a>**DSP** | Digital Signal Processing. Audio analysis, spectral, loudness, and deconvolution primitives in `math-dsp`. | [Section 2.2](#qa-result-wire) |
| <a id="glossary-sti"></a>**STI** | Speech Transmission Index. Modulation-transfer-function room intelligibility metric in `math-rir`. | [Section 3](#oracle-coverage) |
| <a id="glossary-svf"></a>**SVF** | State-Variable Filter. Zero-delay feedback topology-preserving filter in `math-iir-fir`. | [Section 3](#oracle-coverage) |
| <a id="glossary-tdoa"></a>**TDOA** | Time Difference of Arrival. Chirp cross-correlation delay and clock-skew estimator in `math-dsp`. | [Section 2.2](#qa-result-wire) |
