# Implementation plan: Hardening global, constrained, surrogate, and Pareto solvers

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Spec:** [spec.md](spec.md)
* **Contract:** [contracts/optim-solver-budgets-and-convergence.md](contracts/optim-solver-budgets-and-convergence.md)

## 1. Technical context { #technical-context }

* **Workspace and crate scope:** `math-audio` Layer 1 foundation workspace, scoped strictly to one library crate (`crates/math-optimisation`, library target `math_audio_optimisation` plus its four binary targets `run-de`, `plot-de`, `benchmark-convergence`, and `benchmark-constrained`) and shared cross-validation fixtures in `crates/math-qa` (two crates total, within Rule `SK-4`).
* **Toolchain and dependencies:** Rust Edition 2024 (`1.92.0`), `ndarray`, `nalgebra`, `oxiblas-ndarray`, `rand`, `chacha20` (`=0.10.2` pinned for `ChaCha12Rng` checkpoint serialization), `sha2`, `serde`, `rayon`, `thiserror`, and internal Layer 1 dependency `math-test-functions`.
* **Baseline health metrics:**
  * Per-crate coverage ratchet in `Justfile`: `qa_cov_optimisation := "62"` (lowest in `math-audio`, 19 points below the `81%` workspace aggregate gate due to untested CLI runner code and uncovered edge branches).
  * Production panic-ratchet baseline in `guardrails/panic-baseline.json`: `expect_used = 177`, `unwrap_used = 56`, `panic = 2`, `indexing_slicing = 1839`.
  * Existing Wolfram cross-checks in `math-qa`: 16 `owner = "math-optimisation"` manifest cases.

## 2. Constitution check { #constitution-check }

Tier 0 constitution: `all_of_sotf/.specify/memory/constitution.md` v1.1.0 (superproject root). Rule ids such as SK-4/T0-x resolve there.

| Rule / Principle | Status | Assessment and required action |
| :--- | :---: | :--- |
| Tier 0 Principle 1: Submodule boundary and Directed Acyclic Graph ([DAG](#glossary-dag)) ownership (`T0-1`, `SK-1`, `SK-2`) | Pass | `math-optimisation` remains strictly inside Layer 1 (`math-audio`). Additive fields (`LMConfig::maxeval`, `try_solve`, `try_build`) preserve downstream `autoeq` compatibility; any breaking signature change requires a prior Tier 0 `contract` spec |
| Tier 0 Principle 2: Real-time audio callback safety (`T0-3`, `SK-6`) | Pass | Non-linear solvers run exclusively on offline or background worker threads (never inside real-time audio callbacks), though inner-loop zero-allocation discipline (`GAP-005-01`, `GAP-005-06`, `GAP-005-07`, `GAP-005-09`) reduces worker contention |
| Tier 0 Principle 3: Defense-in-depth security boundaries | Pass | Checkpoint deserialization (`DECheckpoint`) validates version, SHA-256 build/source/run identities, canonical 68-bit `ChaCha12` cursor bits, and finite in-bounds vectors before resuming |
| Tier 0 Principle 4: Reproducible pins and standalone builds (`T0-2`) | Pass | `math-audio` compiles standalone with pinned `chacha20 =0.10.2` and zero unpinned Git dependencies |
| Tier 0 Principle 5: Red-to-green verification and TokenSave navigation (`T0-4`, `SK-7`) | Pass | Audited via TokenSave (`tokensave_status`, `tokensave_files`, `tokensave_search`, `tokensave_read`); `tasks.md` places failing budget, `NaN`-injection, wide-bound, and panic-freedom tests in Phase 1 ahead of Phase 2 fixes |
| `math-audio` Principle 1: Layer 1 zero-upward dependency isolation | Pass | `math-optimisation -> math-test-functions` only; zero UI, audio driver, or higher-layer SOTF dependencies |
| `math-audio` Principle 2 & Rules `MA-1`, `MA-2`: Finite-input validation and thread-affine Flush-to-Zero ([FTZ](#glossary-ftz)) guards | Gap flagged | No FTZ register mutation occurs in `math-optimisation`, but non-finite bounds/`x0`/hyperparameters currently bypass setup validation in `levenberg_marquardt`, `cma_es`, `isres`, `cobyla`, and unconstrained `bayesian_optimization` (`GAP-005-01`, `GAP-005-05`..`GAP-005-08`) |
| `math-audio` Principle 3 & Rule `MA-3`: Cross-architecture Single Instruction, Multiple Data ([SIMD](#glossary-simd)) parity and `x86-64-v2` floor | Pass | Pure-Rust scalar and `oxiblas-ndarray` linear algebra with runtime feature detection recorded in `DECheckpoint::target_identity` |
| `math-audio` Principle 4: Bounded solver termination without panicking on degenerate candidates | Gap flagged | Violated by 9 concrete source gaps (`GAP-005-01`..`GAP-005-09`): missing `LMConfig::maxeval`, zero-budget overruns in `cma_es`/`isres`, `NaN` acceptance in `DifferentialEvolution::polish` and `cobyla_native` final feasibility, sticky `NaN` incumbent in `isres`, wide-bound `NaN` injection in `cma_es`/`init_halton`, GP `NaN` target poisoning in `bayesian_optimization`, and panicking `DifferentialEvolution::solve` / `LMConfigBuilder::build` / `evaluate_area_loss` |
| `math-audio` Rule `MA-4`: Adjoint Jacobian check (`math-autodiff`) | Pass (N/A) | Governed by sibling specification `006` for `math-autodiff` |

## 3. Architecture, numerical invariants, and performance design { #architecture }

### 3.1 Unified setup validation and overflow-safe box mapping { #setup-and-bounds }

All eight solver families will share one internal bound-and-seed validation helper (`src/bounds_validation.rs`) enforcing:

1. Non-empty parameter dimension (`n >= 1`) and exact length agreement across `bounds`, `x0`, `integrality`, and per-dimension step vectors.
2. Finite endpoints `lo.is_finite() && hi.is_finite() && lo <= hi` on every coordinate, plus `lo.ceil() <= hi.floor()` whenever `integrality[i]` is `true` (`GAP-005-04`).
3. Overflow-safe linear interpolation `lerp_bounded(lo, hi, u)` across `init_halton`, `cmaes::denormalise_into`, `isres`, and `DifferentialEvolution::polish`: when `(hi - lo).is_finite()` holds, evaluate `(lo + u * (hi - lo)).clamp(lo, hi)`, and when `hi - lo` overflows `f64::MAX`, evaluate `((1.0 - u) * lo + u * hi).clamp(lo, hi)` so `u = 0.0` or `u = 1.0` never triggers `0.0 * f64::INFINITY = NaN` (`GAP-005-03`, `GAP-005-06`, `GAP-005-08`).

### 3.2 Strict evaluation-budget caps across derivatives, restarts, and polishers { #budget-architecture }

* **Levenberg-Marquardt (`GAP-005-01`, `GAP-005-02`):** Add `pub maxeval: Option<usize>` (default `None` for backwards source compatibility, configurable via `LMConfigBuilder::maxeval(usize)` and `LMConfigBuilder::try_build()`). Before evaluating `x0`, check `maxeval != Some(0)`. Inside `compute_jacobian`, clamp `x_plus = (x[j] + h).min(bounds[j].1)` and `x_minus = (x[j] - h).max(bounds[j].0)` on free dimensions (`bounds[j].1 > bounds[j].0`), skip fixed zero-width dimensions (`jac.column_mut(j).fill(0.0)` with zero evaluations), divide by `(x_plus - x_minus)` when positive, and stop Jacobian construction immediately if `*nfev + needed > limit`. In `solve_linear_system`, reject any non-finite matrix or right-hand-side element upfront before pivot norm computation, and discard `NaN` trial steps without poisoning `cached_normal`.
* **CMA-ES and ISRES zero-budget guards (`GAP-005-05`, `GAP-005-06`):** Check `config.maxeval == 0` at the top of `cma_es` and `isres`, returning `Err(DEError::InvalidConfig { .. })` before evaluating `initial_x` or parent `0`, and replace `population.last().cloned().unwrap()` in `isres` with checked `first`/`last` indexing via `?`.
* **DE, COBYLA, COBRA, and SCBO polish accounting (`GAP-005-03`, `GAP-005-07`):**
  * In `DifferentialEvolution::polish`, initialize `best_f = initial_fitness` and `nfev = 0` (eliminating the redundant re-evaluation of `best_x`), skip any coordinate with `self.upper[i] == self.lower[i]` or `x_clamped == original`, and evaluate candidates via `eval_penalized_energy` so `NaN` inequality and linear constraints map to `f64::INFINITY`.
  * In `cobyla_native_with_termination`, track the exact maximum user-constraint violation inside `calcfc` whenever the best vertex updates (mapping `v.is_nan()` to `f64::INFINITY`), eliminating the uncounted post-loop constraint sweep at `types.rs:232-235`.
  * In `cobra` and `constrained_bayesian_optimization`, record `nfev += report.nfev` from the local COBYLA polish plus `1` only when the lifted polished vector differs from already-archived points (or evaluate once within `remaining`), reporting the true evaluation count instead of hardcoding `nfev = config.maxeval`.

### 3.3 Non-finite target sanitization and single-pass constraints { #nan-and-performance }

* **ISRES and Bayesian Optimization (`GAP-005-05`, `GAP-005-08`):** Map every scalar evaluation through `finite_or_infinity` in `isres` and `bayesian::evaluate_and_store`. In `bayesian_optimization`, initialize `best_x` from `samples[0]` (guaranteed inside `bounds`), apply target sanitization (`finite_max + span`) before `fit_gp` when mixed finite/infinite observations exist, fall back to random/Halton acquisition while all observations are non-finite, and offset `candidate_pool` Halton indices by `ys.len()` so successive iterations sample fresh low-discrepancy points. In `bayesian_multi_objective_with_stop`, validate non-empty constant objective vector arity across every batch evaluation (returning `DEError::InvalidConfig` rather than indexing out of bounds) and sanitize non-finite objective components to `f64::INFINITY`.
* **Single-pass `NonlinearConstraintHelper` and hot-loop buffers (`GAP-005-01`, `GAP-005-07`, `GAP-005-09`):**
  * Replace the `2 * m` per-component closures in `NonlinearConstraintHelper::apply_to` with a single aggregated inequality penalty closure (weight `1.0`) that invokes `(self.fun)(x)` once, returns `f64::INFINITY` if `y.len() < m` or any `y[i].is_nan()`, accumulates `weight_eq * (y[i] - l)^2` on equality components and `weight_ineq * viol^2` on violated bound components, and returns `total_penalty.sqrt()` so `1.0 * viol^2 == total_penalty` inside `eval_penalized_energy`.
  * Replace per-evaluation `Array1::from(x.to_vec())` allocations in `cobyla.rs` with a thread-local `RefCell<Array1<f64>>` slice copy matching `X_SCRATCH` in DE and `CMA_X_SCRATCH` in CMA-ES.
  * Replace `(0..n_dims).collect::<Vec<usize>>()` in `apply_wls_in_place` with a thread-local `RefCell<Vec<usize>>` scratch permutation buffer, and replace `.lock().unwrap()` in `recorder.rs` with `unwrap_or_else(|e| e.into_inner())`.

## 4. Verification and benchmark gates { #verification }

Every implementation pull request executing `tasks.md` MUST pass the following deterministic workspace gates from `/Volumes/home_tmp/src/all_of_sotf/math-audio`:

1. **Primary crate QA ladder (`just qa-optimisation`):**
   * `cargo fmt -p math-optimisation -- --check`
   * `cargo clippy -p math-optimisation --all-targets -- -D warnings`
   * `cargo test -p math-optimisation --lib --release`
   * `cargo test -p math-optimisation --tests --release`
   * `cargo test -p math-optimisation --doc`
   * `cargo bench -p math-optimisation --no-run`
   * `CARGO_PROFILE_RELEASE_OPT_LEVEL=0 cargo llvm-cov -p math-optimisation --summary-only --release --fail-under-lines 75 --ignore-filename-regex 'rustlib/src/rust|registry/src'` (ratcheted upward from `62` to `>= 75`)
   * Example and binary compilation/smoke runs (`examples-optimisation`, `run-de`, `benchmark-convergence`, `benchmark-constrained`, `plot-de --features plotly`)
   * Quick Criterion benchmarks: `cargo bench -p math-optimisation --bench de_bench -- --quick` and `cargo bench -p math-optimisation --bench cmaes_bench -- --quick`
2. **Cross-validation and panic-ratchet gates:**
   * `just qa-mathqa` (verifying all `owner = "math-optimisation"` Wolfram oracle cases and `verify-qa-results` record completeness)
   * `python3 scripts/guardrails/panic_ratchet.py .` (confirming `math-optimisation` `unwrap_used`, `expect_used`, `panic`, and `indexing_slicing` counts shrink strictly below `56 / 177 / 2 / 1839`, followed by `--update` to lock in the lower ratchet)
   * `python3 ../scripts/release/check_speckit.py`

---

## Annex A: Glossary and acronyms { #annex-a-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-dag"></a>**DAG** | Directed Acyclic Graph. Four-layer cycle-free dependency topology across `all_of_sotf` submodules. | [Section 2](#constitution-check) |
| <a id="glossary-ftz"></a>**FTZ** | Flush-to-Zero. Thread-local CPU floating-point control mode flushing subnormal values to zero. | [Section 2](#constitution-check) |
| <a id="glossary-simd"></a>**SIMD** | Single Instruction, Multiple Data. Architecture-specific vector instruction sets (`NEON`, `SSE4.2`, `AVX2`). | [Section 2](#constitution-check) |
