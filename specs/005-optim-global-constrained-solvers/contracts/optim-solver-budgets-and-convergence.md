# Contract: Solver interfaces, evaluation budgets, and convergence invariants

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Parent spec:** [spec.md](../spec.md)
* **Crate:** `math-optimisation` (`lib` name: `math_audio_optimisation`, `src/mod.rs`)

## 1. Public Rust solver interfaces { #public-interfaces }

`math-optimisation` operates at Layer 1 depending only on `math-test-functions` internally (`ndarray`, `nalgebra`, `oxiblas-ndarray`, `rand`, `chacha20`, `sha2`, `serde`, `rayon`, `thiserror`). Every solver accepts box bounds as `&[(f64, f64)]` or `Vec<(f64, f64)>`, evaluates objective closures over `&ndarray::Array1<f64>`, and follows the inequality convention `g(x) <= 0` for feasibility.

```rust
// 1. Differential Evolution & L-SHADE (src/differential_evolution.rs, src/differential_evolution_mod/)
pub fn differential_evolution<F>(
    func: &F,
    bounds: &[(f64, f64)],
    config: DEConfig,
) -> Result<DEReport, DEError>
where
    F: Fn(&Array1<f64>) -> f64 + Sync;

impl<'a, F: Fn(&Array1<f64>) -> f64 + Sync> DifferentialEvolution<'a, F> {
    pub fn new(func: &'a F, lower: Array1<f64>, upper: Array1<f64>) -> Result<Self, DEError>;
    pub fn solve_with_checkpoint(
        &mut self,
        resume: Option<&DECheckpoint>,
        run_identity: &str,
        checkpoint_callback: Option<&mut DECheckpointCallback<'_>>,
    ) -> Result<DEReport, DEError>;
}

// 2. CMA-ES with IPOP restarts & adaptive-penalty constraints (src/cmaes/)
pub fn cma_es<F>(f: &F, config: CmaEsConfig) -> Result<CmaEsReport, DEError>
where
    F: Fn(&Array1<f64>) -> f64 + Sync;

// 3. Bounded Levenberg-Marquardt nonlinear least-squares (src/levenberg_marquardt/)
pub fn levenberg_marquardt<F>(
    residual_fn: &F,
    bounds: &[(f64, f64)],
    config: LMConfig,
) -> LMResult<LMReport>
where
    F: Fn(&Array1<f64>) -> Array1<f64>;

// 4. Native Powell COBYLA simplex trust-region LP solver (src/cobyla.rs, src/cobyla_native/)
pub fn cobyla<F>(
    f: &F,
    constraints: &[CobylaConstraint],
    config: CobylaConfig,
) -> Result<CobylaReport, DEError>
where
    F: Fn(&Array1<f64>) -> f64 + Sync;

pub fn cobyla_with_termination<F>(
    f: &F,
    constraints: &[CobylaConstraint],
    config: CobylaConfig,
) -> Result<(CobylaReport, CobylaTermination), DEError>
where
    F: Fn(&Array1<f64>) -> f64 + Sync;

// 5. ISRES stochastic-ranking evolution strategy (src/isres/)
pub fn isres<F>(
    f: &F,
    constraints: &[IsresConstraint],
    config: IsresConfig,
) -> Result<IsresReport, DEError>
where
    F: Fn(&Array1<f64>) -> f64 + Sync;

// 6. COBRA RBF-surrogate constrained solver & RbfSurrogate (src/cobra/, src/surrogate.rs)
pub fn cobra<F>(
    f: &F,
    constraints: &[CobraConstraint],
    config: CobraConfig,
) -> Result<CobraReport, DEError>
where
    F: Fn(&Array1<f64>) -> f64 + Sync;

// 7. Gaussian-Process Bayesian Optimization: EI, q-EI, qEHVI, SCBO (src/bayesian/)
pub fn bayesian_optimization<F>(f: &F, config: BayesOptConfig) -> Result<BayesOptReport, DEError>
where
    F: Fn(&Array1<f64>) -> f64 + Sync;

pub fn constrained_bayesian_optimization<F>(
    f: &F,
    constraints: &[BayesOptConstraint],
    config: ConstrainedBayesOptConfig,
) -> Result<ConstrainedBayesOptReport, DEError>
where
    F: Fn(&Array1<f64>) -> f64 + Sync;

pub fn bayesian_multi_objective_with_stop<F>(
    f: &F,
    config: BayesOptConfig,
    should_stop: &(dyn Fn() -> bool + Sync),
) -> Result<BayesOptParetoReport, DEError>
where
    F: Fn(&Array1<f64>) -> Vec<f64> + Sync;

// 8. NSGA-II / NSGA-III Pareto solvers & continuous-area loss (src/nsga/, src/continuous_area/)
pub fn nsga<F>(f: &F, config: NsgaConfig) -> Result<NsgaReport, DEError>
where
    F: Fn(&Array1<f64>) -> Vec<f64> + Sync;

pub fn try_evaluate_area_loss<F, const D: usize>(
    loss: &F,
    params: &[f64],
    prior: &Prior<D>,
    quadrature: &Quadrature<D>,
    scalarisation: AreaScalarisation,
) -> Result<f64, AreaError>
where
    F: Fn(&[f64], [f64; D]) -> f64 + Sync;
```

## 2. Evaluation budget, termination, and determinism contract { #budget-and-determinism }

### 2.1 Per-solver budget and complexity matrix { #solver-matrix }

| Solver | Minimum valid `maxeval` | Per-iteration evaluation cost | Per-iteration time and space complexity (`n` dims, `N` archive) | RNG stream and parallel determinism |
| :--- | :--- | :--- | :--- | :--- |
| Differential Evolution ([DE](#glossary-de)) / Linear Population Size Reduction SHADE ([L-SHADE](#glossary-l-shade)) | `1` when `n_free == 0`; else `NP_0 * (1 + usize::from(maxiter > 0)) + usize::from(x0.is_some())` | Indivisible generation `NP_g` (`NP_0 -> np_final` under L-SHADE); polish capped by `min(polish.maxeval, 200*n, maxeval - nfev)` | `O(NP_g * n)` time; `O(NP_0 * n)` pre-allocated `pop` and `trials_buf` + thread-local `X_SCRATCH` / `MUTANT_SCRATCH` | Main `ChaCha12Rng` for init/archive/checkpoint; per-trial `SmallRng::seed_from_u64(seed + (iter << 32) + i)` independent of Rayon worker count |
| Covariance Matrix Adaptation Evolution Strategy ([CMA-ES](#glossary-cma-es)) | `1` (`maxeval == 0` MUST return `DEError::InvalidConfig` before evaluating `initial_x`) | `min(lambda, maxeval - nfev)` offspring per generation; Increasing Population ([IPOP](#glossary-ipop)) restart requires `nfev + lambda_grown + 1 <= maxeval` | Full: `O(lambda * n^2 + n^3 / eig_gap)` time, `O(n^2 + lambda * n)` space; Diagonal: `O(lambda * n)` time, `O(lambda * n)` space | Sequential `StdRng::seed_from_u64(seed)` generates `y_pool[0..eval_budget]` prior to parallel Rayon scoring |
| Levenberg-Marquardt ([LM](#glossary-lm)) | `1` (`maxeval: Option<usize>` required on `LMConfig`; `Some(0)` returns `LMError::InvalidConfig`) | `1` initial + (`2 * n_free` central Finite-Difference ([FD](#glossary-fd)) or `0` analytic Jacobian) on uncached steps + `1` projected trial step | `O(m * n^2 + n^3)` normal-equation assembly and scale-pivoted Gaussian elimination; `O(m * n + n^2)` space | Deterministic single-threaded algebraic trajectory |
| Constrained Optimization BY Linear Approximations ([COBYLA](#glossary-cobyla)) | `1` (`maxeval == 0` terminates with `0` evaluations or returns setup error) | `n + 1` initial simplex vertices + `1` `calcfc` evaluation per trust-region Linear Programming ([LP](#glossary-lp)) step (zero post-loop uncounted calls) | `O(m_total * n^2)` active-set `trstlp` solver per trial; pre-allocated workspace slices of total size `O((m + n) * n)` | Deterministic state machine (`BodyState`, `TrLoopState`) with deterministic linear-congruential tie breaking (`lcg.rs`) |
| Improved Stochastic Ranking Evolution Strategy ([ISRES](#glossary-isres)) | `1` (`maxeval == 0` MUST return `DEError::InvalidConfig` without evaluating parent `0`) | Up to `mu` initial parents + up to `lambda` (`7 * mu` default) offspring truncated at `nfev == maxeval` | `O(lambda * n + lambda^2)` stochastic bubble sort (`<= lambda - 1` passes); `O(lambda * n)` space | Single-threaded `StdRng::seed_from_u64(seed)` |
| Constrained Optimization by Radial Basis Function Approximation ([COBRA](#glossary-cobra)) | `1` (`n_init = clamp(initial_samples, 1, maxeval)`; skips surrogate fit when `n_init < n_free + 1`) | `1` true evaluation per infill step; holds `reserve = floor(maxeval * clamp(polish_fraction, 0, 0.5)) + 1` for final COBYLA polish | `O(N_train^3)` Radial Basis Function ([RBF](#glossary-rbf)) LU solve (`N_train <= max_train = 400`) + `n_starts` inner COBYLA model runs | `StdRng::seed_from_u64(seed)` shuffling Halton design and random/kick pools |
| Gaussian-Process Bayesian Optimization ([BO](#glossary-bo): `EI`, `q-EI`, `qEHVI`, [SCBO](#glossary-scbo)) | `1` (`maxeval == 0` rejected by `validate_config` / `validate_constrained_config`) | `min(initial_samples, maxeval)` Halton + `x0` design, then `q = min(batch_size, remaining)` per iteration | `O(N^3)` jittered Cholesky GP fit (`N = nfev`) + `O(pool * N^2)` posterior variance evaluation | `StdRng::seed_from_u64(seed)` candidate pool and Monte-Carlo normal draws; parallel scoring preserves candidate index order |
| Non-dominated Sorting Genetic Algorithm ([NSGA-II](#glossary-nsga-ii), [NSGA-III](#glossary-nsga-iii)) | `pop_size = max(4, configured_or_10n)` (`maxeval < pop_size` rejected by `effective_population_size`) | `pop_size` initial individuals, then `min(pop_size, maxeval - nfev)` offspring per generation | `O(M * (2 * pop_size)^2)` fast non-dominated sort + `O(M^3)` Achievement Scalarizing Function ([ASF](#glossary-asf)) intercept solve | Single-threaded `StdRng::seed_from_u64(seed)` tournament, Simulated Binary Crossover ([SBX](#glossary-sbx)), and polynomial mutation |

### 2.2 Non-finite value and bound normalization rules { #finiteness-rules }

1. **Setup bound and seed checks:** Every solver MUST reject `bounds.is_empty()`, `!lo.is_finite() || !hi.is_finite() || lo > hi`, `x0` dimension mismatch, and any `!x0[j].is_finite()`. Surrogate and normalized-box solvers (`cma_es`, `isres`, `cobra`, `bayesian_*`, `nsga*`) MUST either reject `!(hi - lo).is_finite()` with `DEError::InvalidConfig` or compute convex combinations `(1.0 - u) * lo + u * hi` clamped to `[lo, hi]` so `0.0 * f64::INFINITY` never produces `NaN`.
2. **Objective and residual sanitization:** Scalar solvers map `!f(x).is_finite()` (including `NaN`, `+Inf`, and `-Inf` when `f(x).is_nan() || !f(x).is_finite()`) to `f64::INFINITY` before updating incumbents, population statistics, or surrogate targets. GP and RBF surrogates replace non-finite history entries with `finite_max + max(finite_max - finite_min, 1.0)` when at least one finite observation exists, and degrade to bounded random probing while zero finite observations exist.
3. **Constraint violation sanitization:** Every inequality constraint closure `g_k(x)` returning `NaN` or `+Inf` MUST map to violation `+Inf` (`feasible = false`) across DE main loop, DE `polish`, CMA-ES, COBYLA (`calcfc` and terminal violation report), ISRES, COBRA, and SCBO. `f64::max` reductions MUST convert `NaN` to `f64::INFINITY` prior to folding because `(0.0_f64).max(f64::NAN) == 0.0` in IEEE-754 / Rust.

## 3. Benchmark throughput and allocation contracts { #performance-contracts }

* **Criterion microbenchmarks (`just qa-optimisation`):**
  * `benches/de_bench.rs` (`de_sphere_30d`, `dim = 30`, `maxiter = 100`, `popsize = 15`, `seed = 42`): zero heap allocations per objective evaluation via `thread_local! { X_SCRATCH, MUTANT_SCRATCH }` and flat `trials_buf` slice partitioning (`par_chunks_mut(n)`).
  * `benches/cmaes_bench.rs` (`cmaes_sphere_20d`, `dim = 20`, `maxeval = 10_000`, `seed = 42`): zero per-offspring heap allocations during parallel evaluation via `CMA_X_SCRATCH` and pre-allocated `y_pool: Vec<DVector<f64>>`, with lazy `O(n^3)` eigendecomposition every `eig_gap = clamp(n / 4, 1, 10)` generations.
* **Required allocation fixes in inner loops:**
  * `cobyla::cobyla_with_termination`: replace `Array1::from(x.to_vec())` per objective and per constraint evaluation with a single reusable `Array1<f64>` buffer updated via `as_slice_mut().copy_from_slice(x)`.
  * `levenberg_marquardt::compute_jacobian`: replace `2 * n_params` `x.clone()` allocations per Jacobian with a single mutable `x_work: Array1<f64>` restoring `x_work[j] = x[j]` after probing clamped `x_plus` and `x_minus`.
  * `apply_wls::apply_wls_in_place`: accept or maintain a thread-local index scratch buffer rather than calling `(0..n_dims).collect::<Vec<usize>>()` inside the DE per-trial hot path.
  * `cmaes`: reuse `SymmetricEigen` or copy without allocating a fresh `DMatrix::zeros(n, n)` placeholder every `eig_gap` generations.

## 4. Discovered correctness and performance gaps { #discovered-gaps }

| Gap ID | File and lines | Symbol | Constitutional / performance impact | Required remediation |
| :--- | :--- | :--- | :--- | :--- |
| **GAP-005-01** | `src/levenberg_marquardt/types.rs:46-70, 144-165, 213, 329-374` | `LMConfig`, `levenberg_marquardt`, `compute_jacobian` | Violates Principle 4: no `maxeval` cap (FD Jacobian consumes `2 * n` unbudgeted calls/iter), FD steps `x[j] ± h` escape `bounds` on active constraints, non-finite `bounds`/`x0`/`weights` accepted, and `2 * n` heap clones per Jacobian | Add `maxeval: Option<usize>` to `LMConfig`, reject non-finite `bounds`/`x0`/negative `weights`, clamp FD probes to `[lo, hi]` (using actual denominator `x_plus - x_minus`), enforce `maxeval` before/during FD and trial steps, and reuse one `x_work` buffer |
| **GAP-005-02** | `src/levenberg_marquardt/misc.rs:40-47`, `lmconfig_builder.rs:114` | `solve_linear_system`, `LMConfigBuilder::build` | `(1.0_f64).max(NaN) == 1.0` hides `NaN` in `H`, causing `maxiter` futile damping retries on `NaN` residuals; `LMConfigBuilder::build` panics via `.expect(...)` | Return `None` immediately if any entry of `a` or `b` is `!is_finite()`, abort/reject `NaN` trial residuals before caching normal equations, and add fallible `try_build() -> LMResult<LMConfig>` |
| **GAP-005-03** | `src/impl_helpers.rs:11-51, 81-140` | `DifferentialEvolution::polish`, `penalty` | `v.max(0.0)` turns `NaN` inequality constraints into `0.0` (accepting infeasible `NaN` points during polish!), ignores `NaN` in linear penalties, wastes `1 + 2 * n_fixed * 14` evaluations re-scoring `x0` and perturbing fixed dims, and overflows `dim_step` on `[-1e308, 1e308]` | Route `polish` through `eval_penalized_energy`, seed `best_f = initial_fitness` with `nfev = 0`, skip dimensions with `upper[i] == lower[i]`, and compute overflow-safe finite `dim_step` |
| **GAP-005-04** | `src/differential_evolution_mod/differential_evolution.rs:161-164`, `src/apply_integrality.rs:11-24` | `DifferentialEvolution::solve`, `apply_integrality` | Public `solve()` panics via `.expect(...)` on underfunded `maxeval`; integer bounds `[0.2, 0.8]` (`lower.ceil() > upper.floor()`) round candidates to `0.0 < lower` (out of bounds) | Reject integer-masked dimensions where `lower[i].ceil() > upper[i].floor()` with `DEError::InvalidBounds` at setup, and provide/document non-panicking `try_solve()` delegation |
| **GAP-005-05** | `src/isres/individual.rs:25-33, 81-116, 178, 268, 308` | `isres`, `stochastic_rank`, `individual_better` | Evaluates parent 0 when `maxeval == 0` (budget overrun), unguarded `population.last().unwrap()`, accepts `NaN`/wide-overflow bounds, and unsanitized `NaN` objective permanently locks `best` (`finite < NaN == false`) | Reject `maxeval == 0` and non-finite/overflowing bounds at setup, remove `.unwrap()`, and sanitize `fun = finite_or_infinity(f(&x))` |
| **GAP-005-06** | `src/cmaes/types.rs:119-135, 200-225, 418-419, 503-507`, `src/cmaes/misc.rs:32-44` | `cma_es`, `denormalise_into` | Evaluates `initial_x` when `maxeval == 0`, injects `0.0 * Inf = NaN` into `f` on `[-1e308, 1e308]` bounds, allocates `DMatrix::zeros(n, n)` on every eigen refresh, and restarts IPOP from `initial_x` instead of `min_viol_x` when infeasible | Reject `maxeval == 0` and non-finite `bounds`/`x0`, use overflow-safe convex interpolation in `denormalise*`, reuse the eigensolver scratch matrix without reallocation, and restart IPOP from `min_viol_x` when `!found_feasible` |
| **GAP-005-07** | `src/cobyla.rs:231-240, 278-293`, `src/cobyla_native/types.rs:231-236`, `src/cobra/archive_entry.rs:295-303`, `src/bayesian/constrained.rs:486-493` | `cobyla_with_termination`, `cobyla_native_with_termination`, `cobra`, `constrained_bayesian_optimization` | Allocates `1 + m` `Vec<f64>`s per evaluation in `cobyla`, runs uncounted post-loop constraint evaluations folding `NaN` to `0.0` (`feasible = true`), and overwrites `nfev = config.maxeval` after early COBYLA convergence in COBRA/SCBO | Reuse one `Array1<f64>` scratch slice in `cobyla`, track `best_max_violation` inside `cobylb` (treating `NaN` as `+Inf`) with zero post-loop calls, and record exact `nfev += report.nfev` (skipping duplicate endpoint re-evaluation when possible or accounting `nfev` honestly) |
| **GAP-005-08** | `src/init_sobol.rs:14-30`, `src/bayesian/bayes_opt_config.rs:73-103, 170-203`, `src/bayesian/evaluate.rs:23-55` | `init_halton`, `validate_config`, `candidate_pool`, `evaluate_and_store`, `evaluate_multi_and_store` | `init_halton` overflows `upper - lower` on wide bounds; unconstrained/MO `BayesOptConfig` accepts non-finite bounds/`x0`/hyperparameters; `NaN`/`Inf` objectives poison GP `y_mean`/`alpha` and leave `best_x` out-of-bounds at `zeros(n)`; variable MO output lengths panic at `v[j]`; Halton prefix repeats every BO iter | Make `init_halton` overflow-safe, align `validate_config` with `validate_constrained_config`, sanitize `NaN`/`Inf` targets and initialize `best_x` from sample 0, validate consistent MO width, and advance Halton offset by `iter * sobol_count` |
| **GAP-005-09** | `src/nonlinear_constraint_helper.rs:21-65`, `src/continuous_area/types.rs:63-75`, `src/apply_wls.rs:38`, `src/recorder.rs:80-312`, `Cargo.toml:24-26` | `NonlinearConstraintHelper::apply_to`, `evaluate_area_loss`, `apply_wls_in_place`, `OptimizationRecorder` | Evaluates `m`-dim vector constraint `2 * m` times per point and panics if `y.len() < m`; `evaluate_area_loss` panics on error; `235` unwrap/expect/panic sites; `62%` coverage ratchet depressed by CLI binaries and unconditional `clap`/`directories` deps | Evaluate vector closure once per candidate via a combined scalar penalty closure with length/NaN guard, eliminate poisoned-lock `.unwrap()` in `recorder.rs` (`unwrap_or_else(PoisonError::into_inner)`), gate CLI deps where backwards-compatible, and add solver/CLI unit tests to raise coverage >= `75%` |

---

## Annex A: Glossary and acronyms { #annex-a-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-asf"></a>**ASF** | Achievement Scalarizing Function. Weighted maximum normalized objective used to extract NSGA-III hyperplane extreme points. | [Section 2.1](#solver-matrix) |
| <a id="glossary-bo"></a>**BO** | Bayesian Optimization. Gaussian-process surrogate global optimization (`EI`, `q-EI`, `qEHVI`, Thompson, `UCB`, `SCBO`). | [Section 2.1](#solver-matrix) |
| <a id="glossary-cma-es"></a>**CMA-ES** | Covariance Matrix Adaptation Evolution Strategy. Full or separable covariance evolutionary optimizer in `src/cmaes/`. | [Section 2.1](#solver-matrix) |
| <a id="glossary-cobra"></a>**COBRA** | Constrained Optimization by Radial Basis Function Approximation. RBF-surrogate constrained optimizer in `src/cobra/`. | [Section 2.1](#solver-matrix) |
| <a id="glossary-cobyla"></a>**COBYLA** | Constrained Optimization BY Linear Approximations. Native Rust Powell simplex trust-region LP optimizer in `src/cobyla_native/`. | [Section 2.1](#solver-matrix) |
| <a id="glossary-de"></a>**DE** | Differential Evolution. Population-based global evolutionary optimizer in `src/differential_evolution_mod/`. | [Section 2.1](#solver-matrix) |
| <a id="glossary-fd"></a>**FD** | Finite Difference. Numerical Jacobian approximation computed from perturbed residual evaluations in `levenberg_marquardt`. | [Section 2.1](#solver-matrix) |
| <a id="glossary-ipop"></a>**IPOP** | Increasing Population. CMA-ES restart scheme growing `lambda` by `restart_lambda_growth` after stagnation or step collapse. | [Section 2.1](#solver-matrix) |
| <a id="glossary-isres"></a>**ISRES** | Improved Stochastic Ranking Evolution Strategy. Constrained evolution strategy in `src/isres/`. | [Section 2.1](#solver-matrix) |
| <a id="glossary-l-shade"></a>**L-SHADE** | Linear Population Size Reduction Success-History Based Adaptive Differential Evolution. Adaptive DE variant shrinking population from `np_init` to `np_final`. | [Section 2.1](#solver-matrix) |
| <a id="glossary-lm"></a>**LM** | Levenberg-Marquardt. Bounded damped Gauss-Newton least-squares optimizer in `src/levenberg_marquardt/`. | [Section 2.1](#solver-matrix) |
| <a id="glossary-lp"></a>**LP** | Linear Programming. Trust-region linear approximation subproblem (`trstlp`) inside `cobyla_native`. | [Section 2.1](#solver-matrix) |
| <a id="glossary-nsga-ii"></a>**NSGA-II** | Non-dominated Sorting Genetic Algorithm II. Crowding-distance multi-objective evolutionary optimizer in `src/nsga/`. | [Section 2.1](#solver-matrix) |
| <a id="glossary-nsga-iii"></a>**NSGA-III** | Non-dominated Sorting Genetic Algorithm III. Reference-direction many-objective evolutionary optimizer in `src/nsga/`. | [Section 2.1](#solver-matrix) |
| <a id="glossary-rbf"></a>**RBF** | Radial Basis Function. Cubic, Gaussian, or multiquadric kernel interpolant with linear tail in `src/surrogate.rs`. | [Section 2.1](#solver-matrix) |
| <a id="glossary-sbx"></a>**SBX** | Simulated Binary Crossover. Parent recombination operator for bounded continuous variables in `src/nsga/misc.rs`. | [Section 2.1](#solver-matrix) |
| <a id="glossary-scbo"></a>**SCBO** | Scalable Constrained Bayesian Optimization. Single-trust-region GP constrained optimizer in `src/bayesian/constrained.rs`. | [Section 2.1](#solver-matrix) |
