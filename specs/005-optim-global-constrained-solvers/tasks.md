# Tasks: Hardening global, constrained, surrogate, and Pareto solvers

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Input:** [spec.md](spec.md), [plan.md](plan.md), [contracts/optim-solver-budgets-and-convergence.md](contracts/optim-solver-budgets-and-convergence.md)

## Phase 1: Failing regression and property tests (red)

- [X] T001 Add failing evaluation-budget property tests in `crates/math-optimisation/tests/solver_budgets_and_finiteness.rs` asserting `actual_calls == report.nfev` and `actual_calls <= maxeval` across `maxeval in 0..=60` (including `x0`, active-bound finite differences, Increasing Population ([IPOP](#glossary-ipop)) restarts, and local polishing) for Differential Evolution ([DE](#glossary-de)), Linear Population Size Reduction SHADE ([L-SHADE](#glossary-l-shade)), Covariance Matrix Adaptation Evolution Strategy ([CMA-ES](#glossary-cma-es)), Levenberg-Marquardt ([LM](#glossary-lm)), Constrained Optimization BY Linear Approximations ([COBYLA](#glossary-cobyla)), Improved Stochastic Ranking Evolution Strategy ([ISRES](#glossary-isres)), Constrained Optimization by Radial Basis Function Approximation ([COBRA](#glossary-cobra)), Bayesian Optimization ([BO](#glossary-bo)), and Non-dominated Sorting Genetic Algorithm ([NSGA-II](#glossary-nsga-ii), [NSGA-III](#glossary-nsga-iii)) (`GAP-005-01`, `GAP-005-03`, `GAP-005-05`..`GAP-005-07`).
- [X] T002 Add failing `NaN`/`±Inf` injection and degenerate-bound regression tests in `crates/math-optimisation/tests/solver_budgets_and_finiteness.rs` covering `NaN` inequality constraints during `DifferentialEvolution::polish` and `cobyla`, initial feasible `NaN` objectives in `isres`, all-non-finite initial samples and mismatched multi-objective vector lengths in `bayesian_optimization` / `bayesian_multi_objective`, `NaN` residual matrices in `levenberg_marquardt`, wide `[-1e308, 1e308]` bounds in `cma_es` and `init_halton`, and empty integer intervals `[0.2, 0.8]` (`GAP-005-01`..`GAP-005-08`).
- [X] T003 Add failing call-count and non-panicking API tests in `crates/math-optimisation/tests/constraint_and_api_hardening.rs` asserting `NonlinearConstraintHelper::apply_to` invokes an `m`-component vector closure at most once per candidate (and handles short/NaN outputs without panicking), `LMConfigBuilder::try_build` and `DifferentialEvolution::try_solve` return `Err` instead of panicking on invalid configs, and seeded sequential-vs-parallel runs match bit-for-bit across stochastic solvers (`GAP-005-02`, `GAP-005-04`, `GAP-005-09`).

## Phase 2: Production correctness and performance remediation (green)

- [X] T004 Implement shared setup bound, `x0`, span-overflow, and integer-interval validation (`lower.ceil() <= upper.floor()`) in `crates/math-optimisation/src/bounds_validation.rs`, wire overflow-safe `lerp_bounded` into `src/init_sobol.rs`, `src/cmaes/misc.rs`, and `src/isres/individual.rs`, and add fallible `DifferentialEvolution::try_solve` in `src/differential_evolution_mod/differential_evolution.rs` (`GAP-005-04`, `GAP-005-05`, `GAP-005-06`, `GAP-005-08`).
- [X] T005 Harden `crates/math-optimisation/src/levenberg_marquardt/` (`types.rs`, `misc.rs`, `lmconfig_builder.rs`, `error.rs`): add `LMConfig::maxeval: Option<usize>` and `LMConfigBuilder::try_build`, validate finite `bounds`/`x0`/non-negative `weights`, clamp central Finite-Difference ([FD](#glossary-fd)) steps to `bounds` while skipping fixed zero-width axes and reusing a single `x_work` buffer, and reject non-finite entries in `solve_linear_system` and trial residuals before updating `cached_normal` (`GAP-005-01`, `GAP-005-02`).
- [X] T006 Fix `DifferentialEvolution::polish` and `penalty` in `crates/math-optimisation/src/impl_helpers.rs` to delegate candidate scoring to `eval_penalized_energy` (mapping `NaN` constraints to `f64::INFINITY`), initialize `best_f = initial_fitness` with `nfev = 0`, skip fixed zero-width dimensions, and compute overflow-safe coordinate steps (`GAP-005-03`).
- [X] T007 Harden `crates/math-optimisation/src/isres/individual.rs` and `crates/math-optimisation/src/cmaes/types.rs`: reject `maxeval == 0` prior to initial evaluation, remove `population.last().cloned().unwrap()` in `isres`, sanitize `isres` objectives via `finite_or_infinity`, restart CMA-ES IPOP from `min_viol_x` when `!found_feasible`, and eliminate per-refresh `DMatrix::zeros(n, n)` reallocation (`GAP-005-05`, `GAP-005-06`).
- [X] T008 Eliminate per-evaluation `Array1::from(x.to_vec())` heap allocations in `crates/math-optimisation/src/cobyla.rs` via a thread-local scratch vector, track `NaN`-safe maximum user constraint violation inside `crates/math-optimisation/src/cobyla_native/` without post-loop uncounted calls, and report exact `nfev` after COBYLA local polish in `src/cobra/archive_entry.rs` and `src/bayesian/constrained.rs` (`GAP-005-07`).
- [X] T009 Harden `crates/math-optimisation/src/bayesian/` (`bayes_opt_config.rs`, `evaluate.rs`, `bayesian.rs`): enforce finite bound/span/`x0`/hyperparameter validation in `validate_config`, initialize `best_x` inside `bounds`, sanitize non-finite scalar and multi-objective targets before Gaussian-Process ([GP](#glossary-gp)) fitting, validate constant multi-objective arity without index panics, and advance `candidate_pool` Halton sequence offsets across iterations (`GAP-005-08`).
- [X] T010 Collapse `NonlinearConstraintHelper::apply_to` in `crates/math-optimisation/src/nonlinear_constraint_helper.rs` into a single-evaluation vector-penalty closure with length and `NaN` checks, reuse a thread-local permutation buffer in `src/apply_wls.rs`, replace poisoned-mutex `.unwrap()` calls in `src/recorder.rs`, and eliminate remaining avoidable `unwrap`/`expect` sites across `src/` (`GAP-005-09`).

## Phase 3: Coverage, benchmark, and guardrail verification gates

- [X] T011 Add unit tests covering `bin/benchmark_convergence`, `bin/benchmark_constrained`, `bin/run_de` helper logic and uncovered `continuous_area` / `surrogate` branches, and raise `qa_cov_optimisation` in `Justfile` from `"62"` to `"75"` (`GAP-005-09`, verified `76.44%` line coverage via `cargo llvm-cov --fail-under-lines 75`).
- [X] T012 Run `just qa-optimisation`, `just qa-mathqa`, `python3 scripts/guardrails/panic_ratchet.py . --update`, and `python3 ../scripts/release/check_speckit.py`, verifying zero test/clippy warnings, non-regressing Criterion throughput (`de_bench`, `cmaes_bench`), and strictly reduced `math-optimisation` counts in `guardrails/panic-baseline.json` (the single source for the `panic`, `unwrap_used`, `expect_used`, and `indexing_slicing` counts).

## Requirement traceability { #requirement-traceability }

Gap(s) are derived by matching each requirement in [spec.md](spec.md) sections 3 and 4 to the baseline gaps in spec.md section 5 (`GAP-005-01`..`GAP-005-09`, as defined in [plan.md](plan.md) and the contract gap table). Task(s) are derived from the `GAP-005-*` citations already present on each task line above, so a task covers the requirements of the gaps it cites. Phase 3 tasks verify measurable outcomes rather than fixing a single gap: `T011` (coverage ratchet) verifies `SC-005`, and `T012` (the `just qa-optimisation`, `just qa-mathqa`, panic-ratchet, and `check_speckit.py` gate run) verifies `SC-001`..`SC-005` and is listed on those rows on that basis.

| Requirement | Gap(s) | Task(s) |
| :--- | :--- | :--- |
| FR-001 | GAP-005-01, GAP-005-04, GAP-005-05, GAP-005-06, GAP-005-08 | T001, T002, T003, T004, T005, T007, T009 |
| FR-002 | GAP-005-03, GAP-005-05, GAP-005-06, GAP-005-08 | T001, T002, T004, T006, T007, T009 |
| FR-003 | GAP-005-01, GAP-005-03, GAP-005-05, GAP-005-06, GAP-005-07 | T001, T002, T004, T005, T006, T007, T008 |
| FR-004 | GAP-005-02, GAP-005-03, GAP-005-05, GAP-005-07, GAP-005-08 | T001, T002, T003, T004, T005, T006, T007, T008, T009 |
| FR-005 | GAP-005-02, GAP-005-04, GAP-005-05, GAP-005-09 | T001, T002, T003, T004, T005, T007, T010, T011 |
| FR-006 | baseline-compliant (no gap) | T003 (seeded sequential-vs-parallel parity test; no remediation task) |
| FR-007 | baseline-compliant (no gap) | None (checkpoint continuation was already compliant in the baseline; no remediation task) |
| FR-008 | GAP-005-09 | T003, T010, T011 |
| FR-009 | GAP-005-01, GAP-005-06, GAP-005-07, GAP-005-09 | T001, T002, T003, T004, T005, T007, T008, T010, T011 |
| FR-010 | GAP-005-09 | T003, T010, T011 |
| SC-001 | GAP-005-01, GAP-005-03, GAP-005-05, GAP-005-06, GAP-005-07 | T001, T002, T004, T005, T006, T007, T008, T012 (Phase 3 gate) |
| SC-002 | GAP-005-01, GAP-005-02, GAP-005-03, GAP-005-04, GAP-005-05, GAP-005-06, GAP-005-07, GAP-005-08, GAP-005-09 | T001, T002, T003, T004, T005, T006, T007, T008, T009, T010, T011, T012 (Phase 3 gate) |
| SC-003 | baseline-compliant (no gap) | T003 (seeded replay parity test), T012 (Phase 3 gate) |
| SC-004 | baseline-compliant (no gap) | T012 (`just qa-mathqa` CAS oracle gate; no remediation task) |
| SC-005 | GAP-005-09 | T003, T010, T011 (coverage ratchet), T012 (panic-ratchet gate) |

---

## Annex A: Sizing compliance { #annex-a-sizing }

* **Total tasks:** 12 (compliant with Rule `SK-4` maximum of 15 tasks per Tier 1 specification).
* **Modified crates:** 1 primary crate (`math-optimisation`) plus optional `Justfile` / `guardrails/panic-baseline.json` ratchets (compliant with Rule `SK-4` maximum of 3 crates).
* **Red-to-green ordering:** Phase 1 (`T001`..`T003`) lands failing regression and property tests for all nine discovered gaps prior to Phase 2 (`T004`..`T010`) production edits (compliant with Tier 0 Principle 5 and Rule `SK-7`).

## Annex B: Glossary and acronyms { #annex-b-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-bo"></a>**BO** | Bayesian Optimization. Gaussian-process surrogate global optimization (`src/bayesian/`). | [Phase 1](#phase-1-failing-regression-and-property-tests-red) |
| <a id="glossary-cma-es"></a>**CMA-ES** | Covariance Matrix Adaptation Evolution Strategy. Evolutionary covariance-adapting continuous solver (`src/cmaes/`). | [Phase 1](#phase-1-failing-regression-and-property-tests-red) |
| <a id="glossary-cobra"></a>**COBRA** | Constrained Optimization by Radial Basis Function Approximation. RBF-surrogate constrained solver (`src/cobra/`). | [Phase 1](#phase-1-failing-regression-and-property-tests-red) |
| <a id="glossary-cobyla"></a>**COBYLA** | Constrained Optimization BY Linear Approximations. Native simplex trust-region LP solver (`src/cobyla_native/`). | [Phase 1](#phase-1-failing-regression-and-property-tests-red) |
| <a id="glossary-de"></a>**DE** | Differential Evolution. Population-based global evolutionary solver (`src/differential_evolution_mod/`). | [Phase 1](#phase-1-failing-regression-and-property-tests-red) |
| <a id="glossary-fd"></a>**FD** | Finite Difference. Numerical Jacobian approximation from perturbed residual evaluations (`src/levenberg_marquardt/`). | [Phase 2](#phase-2-production-correctness-and-performance-remediation-green) |
| <a id="glossary-gp"></a>**GP** | Gaussian Process. Matérn-5/2 kernel surrogate regression model (`src/bayesian/gaussian_process.rs`). | [Phase 2](#phase-2-production-correctness-and-performance-remediation-green) |
| <a id="glossary-ipop"></a>**IPOP** | Increasing Population. CMA-ES population-growing restart scheme. | [Phase 1](#phase-1-failing-regression-and-property-tests-red) |
| <a id="glossary-isres"></a>**ISRES** | Improved Stochastic Ranking Evolution Strategy. Constrained evolutionary solver (`src/isres/`). | [Phase 1](#phase-1-failing-regression-and-property-tests-red) |
| <a id="glossary-l-shade"></a>**L-SHADE** | Linear Population Size Reduction Success-History Based Adaptive Differential Evolution. Adaptive DE variant with external archive. | [Phase 1](#phase-1-failing-regression-and-property-tests-red) |
| <a id="glossary-lm"></a>**LM** | Levenberg-Marquardt. Bounded damped Gauss-Newton least-squares solver (`src/levenberg_marquardt/`). | [Phase 1](#phase-1-failing-regression-and-property-tests-red) |
| <a id="glossary-nsga-ii"></a>**NSGA-II** | Non-dominated Sorting Genetic Algorithm II. Crowding-distance multi-objective solver (`src/nsga/`). | [Phase 1](#phase-1-failing-regression-and-property-tests-red) |
| <a id="glossary-nsga-iii"></a>**NSGA-III** | Non-dominated Sorting Genetic Algorithm III. Reference-direction many-objective solver (`src/nsga/`). | [Phase 1](#phase-1-failing-regression-and-property-tests-red) |
