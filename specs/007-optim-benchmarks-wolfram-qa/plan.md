# Implementation plan: Benchmark function catalog and Wolfram QA harness hardening

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Spec:** [spec.md](spec.md)
* **Contract:** [contracts/test-functions-and-wolfram-oracles.md](contracts/test-functions-and-wolfram-oracles.md)

## 1. Technical context { #technical-context }

* **Workspace and crate scope:** `math-audio` Layer 1 foundation workspace, scoped to two crates (`crates/math-test-functions` and `crates/math-qa`) plus `Justfile` QA recipes (compliant with Rule `SK-4` maximum of three crates).
* **Dependency topology:**
  * `math-test-functions` (`0.6.7`): root Layer 1 leaf crate depending only on `ndarray` in library mode, with optional `plotly`, `directories`, and `clap` gated behind `features = ["plotly"]` for `bin/plot_functions.rs`.
  * `math-qa` (`0.6.9`): workspace verification harness depending on `num-complex`, `sha2`, `serde`, `serde_json`, and `toml` in `[dependencies]`, and consuming all nine `math-audio` library crates strictly under `[dev-dependencies]`.
* **Baseline health metrics:**
  * `Justfile` coverage ratchets: `qa_cov_test_functions := "90"` and `qa_cov_math_qa := "90"`.
  * `guardrails/panic-baseline.json`: `math-test-functions` has `0` `unwrap_used`, `0` `expect_used`, `0` `panic`, and `113` `indexing_slicing`, whereas `math-qa` has `10` `unwrap_used`, `10` `expect_used`, `13` `panic`, and `44` `indexing_slicing`.
  * Registered Wolfram cases in `crates/math-qa/validation-manifest.toml`: 118 cases (`116` tagged `tier = "smoke"`, `2` tagged `tier = "deep"`), backed by 118 `wolfram/*.wls` scripts, 118 `wolfram/goldens/*.json` payloads, and 121 integration tests (`118` `wolfram_*.rs` plus `qa_contract.rs`, `audit_regressions.rs`, and `systems_qa_gates.rs`).

## 2. Constitution check { #constitution-check }

Tier 0 constitution: `all_of_sotf/.specify/memory/constitution.md` v1.1.0 (superproject root). Rule ids such as SK-4/T0-x resolve there.

| Rule / Principle | Status | Assessment and required action |
| :--- | :---: | :--- |
| Tier 0 Principle 1: Submodule boundary and Directed Acyclic Graph ([DAG](#glossary-dag)) ownership (`T0-1`, `SK-1`, `SK-2`) | Pass | `math-test-functions` has zero workspace dependencies and `math-qa` depends on workspace crates exclusively in `[dev-dependencies]`. Additive fields/functions preserve downstream `math-optimisation` compatibility |
| Tier 0 Principle 2: Real-time audio callback safety (`T0-3`, `SK-6`) | Pass (N/A: no real-time sample loop in scope) | Benchmark functions evaluate with zero heap allocations on stack scalars; `math-qa` is an offline test harness never linked into audio callbacks |
| Tier 0 Principle 3: Defense-in-depth security boundaries | Pass | `math-qa` golden and manifest parsers fail closed on missing files, malformed JSON/TOML, mismatched SHA-256 allowance digests, and unverified self-reported `pass: true` logs |
| Tier 0 Principle 4: Reproducible pins and standalone builds (`T0-2`) | Pass | Hermetic `wolfram/goldens/*.json` allow `math-audio` to build and pass `just qa` offline without `WOLFRAMSCRIPT` installed |
| Tier 0 Principle 5: Red-to-green verification and TokenSave navigation (`T0-4`, `SK-7`) | Pass | Audited with TokenSave tools; `tasks.md` orders failing arity, metadata, manifest-contract, and tolerance-roundtrip tests in Phase 1 before Phase 2 implementation |
| `math-audio` Principle 1: Layer 1 zero-upward dependency isolation | Gap flagged | `math-test-functions/Cargo.toml` currently pulls `clap` unconditionally into `[dependencies]` even when `plotly` binary support is disabled (`GAP-007-03`) |
| `math-audio` Principle 2 & Rules `MA-1`, `MA-2`: Finite-input validation and thread-affine Flush-to-Zero ([FTZ](#glossary-ftz)) guards | Gap flagged | No FTZ guards are touched here, but `ackley(&[])` and `katsuura(&[])` produce `0.0 / 0.0` and `Inf - Inf` `NaN` values on empty finite slices, and `get_function_bounds_vec` corrupts 1-D bounds into 2-D (`GAP-007-01`, `GAP-007-02`) |
| `math-audio` Principle 3 & Rule `MA-3`: Cross-architecture Single Instruction, Multiple Data ([SIMD](#glossary-simd)) parity and `x86-64-v2` floor | Pass | Pure-Rust scalar `f64` evaluations cross-checked against Wolfram closed-form goldens within `1e-12` relative tolerance across `arm64` and `x86_64` |
| `math-audio` Principle 4: Bounded termination and oracle verification | Gap flagged | `qa-mathqa-smoke` skips 105 of 116 `tier = "smoke"` manifest cases, >100 manifest cases carry empty `allowance_sha256` digests, `verify_result_records` uses fragile exact float equality, and five workspace numerical modules lack Wolfram goldens (`GAP-007-04`..`GAP-007-06`) |
| `math-audio` Rule `MA-4`: Adjoint Jacobian check (`math-autodiff`) | Pass | `math-qa` hosts 17 `wolfram_ad_*` / `wolfram_autodiff_*` symbolic gradient checks |

## 3. Architecture, numerical invariants, and performance design { #architecture }

### 3.1 `math-test-functions` static registry, fallible arity API, and metadata reconciliation { #catalog-design }

1. **Zero-reallocation registry and callable metadata (`GAP-007-02`):**
   * Extend `FunctionMetadata` in `crates/math-test-functions/src/types.rs` with `pub func: fn(&Array1<f64>) -> f64` and `pub arity: AritySpec`.
   * Move the 126-entry map construction into a private `build_function_metadata()` initializer inside `METADATA_CACHE: LazyLock<HashMap<String, FunctionMetadata>>`.
   * Expose `pub fn function_metadata_registry() -> &'static HashMap<String, FunctionMetadata>` for zero-allocation lookups, and change `get_function_metadata()` to return `METADATA_CACHE.clone()` so existing callers stay source-compatible while avoiding fresh string formatting and vector construction.
2. **Fallible evaluation and empty-vector guards (`GAP-007-01`, `GAP-007-02`):**
   * Implement `pub fn try_evaluate(name: &str, x: &Array1<f64>) -> Result<f64, EvalError>` validating `meta.arity` (`Exact(d)`, `AtLeast(min)`, or `MultipleOf { min, step }`) before invoking `(meta.func)(x)`.
   * Add empty-slice early-return guards (`0.0` when `x.is_empty()`) to `ackley`, `katsuura`, `griewank`, `griewank2`, `levy`, `salomon`, `salomon_corrected`, `happycat`, `pinter`, `whitley`, and `expanded_griewank_rosenbrock` so direct calls on empty slices never divide by zero.
   * Fix `get_function_bounds_vec` in `src/get.rs:1914` to check `!bounds.is_empty()` instead of `bounds.len() >= 2`, preserving 1-D bounds for `forrester_2008`, `gramacy_lee_2012`, and `gramacy_lee_function` (updating `wolfram_test_functions.rs:75-81` to assert 1-D preservation!).
   * Reconcile metadata and docstrings for `beale` (`[-4.5, 4.5]^2`, `multimodal: true`), `katsuura` (documenting the implemented zero-minimum unexponentiated variant on `[-5, 5]^d`), `ackley_n3` (both `(±0.682584587365898, -0.36075325513719)` minima with full `f64` value `-195.62902823841935`), and `binh_korn_weighted` (`(0.0, 0.0)` with value `0.0`).
3. **Dependency gating and benchmark expansion (`GAP-007-03`):**
   * Make `clap` optional in `crates/math-test-functions/Cargo.toml` (`plotly = ["dep:plotly", "dep:directories", "dep:clap"]`), remove `#![allow(unused)]` from `src/lib.rs:30`, and expand `benches/eval.rs` with 30-D `katsuura`, 30-D `whitley`, 7-D `g09_objective`, and `function_metadata_registry` lookup benchmarks.

### 3.2 `math-qa` manifest bijection, tier runner, and atomic golden pipeline { #qa-harness-design }

1. **Bidirectional `qa_contract.rs` and manifest-driven tier execution (`GAP-007-04`):**
   * Upgrade `crates/math-qa/tests/qa_contract.rs` to validate:
     * Every `[[case]]` has a recognized workspace `owner`, a valid `tier` in `{"smoke", "deep"}`, an existing `wolfram/<script>`, an existing valid JSON `wolfram/goldens/<golden>` whose `"case"` field equals `id`, an existing `tests/<test>.rs`, and a matching `allowance_sha256` computed directly from the golden JSON (`allowance_digest(&golden_json) == case.allowance_sha256`).
     * Every `wolfram/*.wls` file, `wolfram/goldens/*.json` file, and `tests/wolfram_*.rs` file is referenced by at least one `[[case]]` (zero orphan oracles, goldens, or tests).
   * Add a manifest-tier runner mode (or `--tier smoke|deep` subcommand/helper in `math-qa`) invoked by `Justfile` `qa-mathqa-smoke` and `qa-mathqa-deep` so `qa-mathqa-smoke` executes all `tier == "smoke"` manifest cases instead of a stale 11-test list.
   * Harden `Justfile` `qa-goldens` (or a `math-qa` helper binary `regen-goldens`) to scan engine stdout backward for the last `{`-prefixed line matching `run_wolfram_script_with`, parse it with `serde_json` to verify `"case"`, write to a temporary file, and atomically rename into `crates/math-qa/wolfram/goldens/<base>.json`.
2. **Cached manifest parsing, round-trip-safe `verify_result_records`, and panic reduction (`GAP-007-05`):**
   * Cache the parsed `validation-manifest.toml` in a `LazyLock` inside `crates/math-qa/src/lib.rs` and add fallible `NormalizedErrors::try_new(case_id) -> Result<Self, String>` to eliminate repeated 1,550-line TOML re-parsing and shrink `math-qa`'s `unwrap_used` / `expect_used` baseline.
   * In `verify_result_records` (`src/lib.rs:451-465`), replace exact bit equality `ratio != numeric[0]` and `numeric[1] != *limit` with `(ratio - numeric[0]).abs() <= 1e-12 * ratio.max(1.0)` and `(numeric[1] - *limit).abs() <= 1e-12 * limit.max(1.0)` while retaining strict `numeric[0] <= *limit`.
   * Require every newly authored `.wls` oracle to include explicit `"tolerance"` (or `"*_tolerance*"`) numeric fields in its emitted JSON so `allowance_digest` produces a non-empty cryptographic pin.

### 3.3 New Wolfram `.wls` oracles for uncovered workspace modules { #new-oracles }

Author five new Computer Algebra System ([CAS](#glossary-cas)) `.wls` scripts, checked-in `.json` goldens (when `WOLFRAMSCRIPT` is available, or exact rational/high-precision engine-generated fixtures validated by `qa-goldens`), `tests/wolfram_*.rs` targets, and `validation-manifest.toml` entries (`GAP-007-06`):

1. `opt_continuous_area_cvar.wls` (`owner = "math-optimisation"`): 2-D and 3-D Gauss-Legendre polynomial exactness and analytical `ExpectedValue` / Conditional Value-at-Risk ([CVaR](#glossary-cvar)) integrals over uniform and truncated-Gaussian spatial priors.
2. `opt_rbf_surrogate_interp.wls` (`owner = "math-optimisation"`): Exact augmented saddle-point linear system `[[Phi, P], [P^T, 0]]` interpolation and linear-tail reproduction for cubic, Gaussian, and multiquadric kernels.
3. `opt_ehvi_hypervolume.wls` (`owner = "math-optimisation"`): Exact 2-D and 3-D dominated Pareto hypervolume and expected hypervolume improvement against analytical box decompositions.
4. `iir_lr_crossover_filtfilt.wls` (`owner = "math-iir-fir"`): Linkwitz-Riley 4th-order (`LR4`) and 8th-order (`LR8`) allpass/power-complementary magnitude sum and `filtfilt` zero-phase forward-reverse squared transfer response.
5. `rir_iso3382_metrics.wls` (`owner = "math-rir"`): Closed-form exponential-plus-early-reflection impulse responses cross-checking `EDT`, `T20`, `C50`, `C80`, `D50`, `Ts`, and Abel-Huang Gaussian echo-density mixing time.

## 4. Verification and benchmark gates { #verification }

Every implementation pull request executing `tasks.md` MUST pass the following deterministic workspace commands from `/Volumes/home_tmp/src/all_of_sotf/math-audio`:

1. **`math-test-functions` QA ladder (`just qa-test-functions`):**
   * `cargo fmt -p math-test-functions -- --check`
   * `cargo clippy -p math-test-functions --all-targets -- -D warnings` and `cargo clippy -p math-test-functions --features plotly --all-targets -- -D warnings`
   * `cargo test -p math-test-functions --lib --release`, `--tests --release`, and `--doc`
   * `CARGO_PROFILE_RELEASE_OPT_LEVEL=0 cargo llvm-cov -p math-test-functions --summary-only --release --fail-under-lines 90 --ignore-filename-regex 'rustlib/src/rust|registry/src'`
   * Examples + `plot-functions --features plotly` build + `cargo bench -p math-test-functions --bench eval -- --quick`
2. **`math-qa` QA ladder (`just qa-mathqa`, `just qa-mathqa-smoke`, `just qa-mathqa-deep`):**
   * `cargo fmt -p math-qa -- --check`
   * `cargo clippy -p math-qa --all-targets -- -D warnings`
   * `cargo test -p math-qa --lib --release` and `cargo test -p math-qa --doc`
   * `just qa-mathqa-records` (executes every `tests/*.rs` target with `--nocapture` and runs `verify-qa-results` over the captured log, certifying 100% manifest execution)
   * `CARGO_PROFILE_RELEASE_OPT_LEVEL=0 cargo llvm-cov -p math-qa --summary-only --release --fail-under-lines 90 --ignore-filename-regex 'rustlib/src/rust|registry/src'`
3. **Workspace guardrails:**
   * `python3 scripts/guardrails/panic_ratchet.py . --update` (confirming `math-test-functions` keeps zero `unwrap`/`expect`/`panic` and `math-qa` shrinks below `10 / 10 / 13`)
   * `python3 ../scripts/release/check_speckit.py`

---

## Annex A: Glossary and acronyms { #annex-a-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-cas"></a>**CAS** | Computer Algebra System. Wolfram Engine symbolic and arbitrary-precision numerical reference evaluator. | [Section 3.3](#new-oracles) |
| <a id="glossary-cvar"></a>**CVaR** | Conditional Value-at-Risk. Mean loss across the worst `alpha` tail quantile of spatial quadrature samples. | [Section 3.3](#new-oracles) |
| <a id="glossary-dag"></a>**DAG** | Directed Acyclic Graph. Acyclic four-layer dependency hierarchy across SOTF repositories and crates. | [Section 2](#constitution-check) |
| <a id="glossary-ftz"></a>**FTZ** | Flush-to-Zero. Thread-local CPU floating-point control register mode flushing subnormals to zero. | [Section 2](#constitution-check) |
| <a id="glossary-simd"></a>**SIMD** | Single Instruction, Multiple Data. Vectorized CPU instruction paths (`NEON`, `SSE4.2`, `AVX2`). | [Section 2](#constitution-check) |
