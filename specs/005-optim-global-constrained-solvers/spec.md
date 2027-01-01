# Global, local, surrogate, and Pareto non-linear optimization solvers

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Status:** Implemented baseline (hardening landed in 7bfff42); see tasks.md
* **Track:** `optim` (`math-audio` Tier 1 specification)

## 1. Problem and specification scope { #scope }

Acoustic filter design, room-equalization curve fitting, transducer parameter identification, and spatial listening-area optimization require non-linear solvers that handle multimodal landscapes, box bounds, mixed-integer variables, non-linear inequality and equality constraints, expensive black-box evaluations, and conflicting multi-objective trade-offs. Because downstream equalization and calibration pipelines invoke these solvers on automated worker threads with user-supplied measurements, every solver must guarantee bounded evaluation counts, deterministic seeded replay, finite-value sanitization, and non-panicking execution on degenerate inputs.

This specification defines the mathematical contracts, budget invariants, convergence criteria, determinism guarantees, memory-allocation bounds, and hardening backlog for the eight non-linear optimization families and their shared evaluation utilities in the Layer 1 optimization package:

1. **Differential Evolution ([DE](#glossary-de)) and Linear Population Size Reduction Success-History Based Adaptive Differential Evolution ([L-SHADE](#glossary-l-shade)):** Global population-based search supporting classical mutation variants, Success-History Based Adaptive Differential Evolution ([SHADE](#glossary-shade)) parameter memories, external diversity archives, Latin Hypercube Sampling ([LHS](#glossary-lhs)) and uniform initialization, mixed-integer rounding, Cauchy Wrapper Local Search ([WLS](#glossary-wls)), coordinate-wise local polishing, and exact generation-barrier continuation checkpoints.
2. **Covariance Matrix Adaptation Evolution Strategy ([CMA-ES](#glossary-cma-es)):** Global continuous search in normalized box coordinates supporting full eigendecomposition or diagonal separable covariance updates, cumulative step-size adaptation, Increasing Population ([IPOP](#glossary-ipop)) restarts, and self-tuning adaptive-penalty inequality selection.
3. **Bounded Levenberg-Marquardt ([LM](#glossary-lm)):** Damped Gauss-Newton non-linear least-squares solver minimizing weighted sums of squared residuals under box projection using either caller-supplied analytical Jacobians or central Finite-Difference ([FD](#glossary-fd)) numerical Jacobians.
4. **Constrained Optimization BY Linear Approximations ([COBYLA](#glossary-cobyla)):** Derivative-free local simplex trust-region solver handling box bounds and non-linear inequality constraints through iterative Linear Programming ([LP](#glossary-lp)) subproblems on rescaled coordinates.
5. **Improved Stochastic Ranking Evolution Strategy ([ISRES](#glossary-isres)):** Global evolution strategy with per-coordinate log-normal step-size self-adaptation, boundary reflection, differential parent variation, and stochastic bubble-sort ranking balancing objective value against constraint violation.
6. **Constrained Optimization by Radial Basis Function Approximation ([COBRA](#glossary-cobra)) and Radial Basis Function ([RBF](#glossary-rbf)) surrogates:** Sample-efficient constrained solver fitting cubic, Gaussian, or multiquadric interpolating surrogates with a linear polynomial tail over normalized coordinates, paired with distance-requirement infill cycles and local trust-region polishing.
7. **Gaussian-Process ([GP](#glossary-gp)) Bayesian Optimization ([BO](#glossary-bo)):** Sequential and batch global optimization using Matérn-5/2 Automatic Relevance Determination ([ARD](#glossary-ard)) covariance kernels, jittered Cholesky factorization, Expected Improvement ([EI](#glossary-ei)), Monte-Carlo batch Expected Improvement ([q-EI](#glossary-q-ei)), Thompson sampling, Upper Confidence Bound ([UCB](#glossary-ucb)), Monte-Carlo batch Expected Hypervolume Improvement ([qEHVI](#glossary-qehvi)) with cooperative stop signaling, and single-trust-region Scalable Constrained Bayesian Optimization ([SCBO](#glossary-scbo)).
8. **Non-dominated Sorting Genetic Algorithm II and III ([NSGA-II](#glossary-nsga-ii), [NSGA-III](#glossary-nsga-iii)) and continuous-area losses:** Evolutionary Pareto-front solvers using Simulated Binary Crossover ([SBX](#glossary-sbx)), polynomial mutation, crowding distance, and Achievement Scalarizing Function ([ASF](#glossary-asf)) Das-Dennis reference directions, accompanied by continuous-prior spatial loss integration using Quasi-Monte Carlo ([QMC](#glossary-qmc)) Sobol sequences, LHS, Gauss-Legendre tensor quadrature, and Conditional Value-at-Risk ([CVaR](#glossary-cvar)) or worst-case minimax scalarization.

Out of scope are frequency-domain analytical adjoint operators (specified separately in specification `006`) and the benchmark function catalog and Computer Algebra System ([CAS](#glossary-cas)) oracle harness (specified in specification `007`).

## 2. User scenarios and acceptance criteria { #scenarios }

### Story 1: Strict evaluation-budget and iteration-cap enforcement across all solver stages (Priority: P1)

An acoustic optimization pipeline allocates a fixed call budget to a global, local, surrogate, or multi-objective solver and requires the total number of objective and residual evaluations across initial sampling, seed injection, finite-difference derivatives, restarts, and local polishing never to exceed that budget.

* **Independent test:** Execute each of the eight solver families with an instrumented evaluation counter across tiny budgets (zero, one, smaller than one population or initial design, exact integer multiples, and prime budgets) with initial guesses, restarts, finite-difference Jacobians, and final polishing enabled.
* **Expected outcome:** Every solver either returns a structured configuration error before invoking the objective when the requested budget cannot fund its minimum indivisible initialization unit, or terminates with an exact reported evaluation count equal to the instrumented counter and less than or equal to the configured maximum evaluation cap.

### Story 2: Non-finite objective, residual, constraint, and wide-bound resilience without panics (Priority: P1)

During filter and room-equalization fitting, candidate parameter vectors near stability boundaries or extreme dynamic ranges can yield non-finite (`NaN` or infinite) objective values, residuals, or constraint evaluations, or specify wide finite parameter intervals whose arithmetic difference overflows double-precision floating-point range.

* **Independent test:** Inject `NaN`, positive infinity, and negative infinity from objective, residual, and inequality/equality constraint callbacks at initialization, mid-search, and final polishing stages across all solvers, and test setup validation with inverted bounds, non-finite bounds, zero-width fixed bounds, wide finite bounds near floating-point limits, and infeasible integer intervals.
* **Expected outcome:** No solver panics, loops without progress past its budget, or reports a `NaN`-producing candidate as feasible or optimal. Non-finite bounds and non-finite initial guesses fail setup validation with a typed error, wide finite bounds sample interior finite points without overflow to `NaN`, and non-finite objective or constraint returns map to penalized infeasibility throughout both main search and local polishing.

### Story 3: Deterministic seeded replay and checkpoint continuation parity (Priority: P2)

A researcher or automated regression test supplies an explicit integer seed (and, for long evolutionary runs, saves and resumes generation-barrier checkpoints) and expects identical parameter trajectories, termination reasons, and optimum reports across single-threaded and multi-threaded worker pools on the same target build.

* **Independent test:** Run every stochastic solver twice with identical seeds (comparing sequential evaluation against parallel worker evaluation where supported), and execute a multi-generation evolutionary run interrupted and resumed at every generation barrier against an uninterrupted run with the same seed and run identity.
* **Expected outcome:** Seeded runs produce bit-identical best parameter vectors, objective values, evaluation counts, and Pareto fronts on a given target architecture independent of thread-pool worker scheduling, and resumed checkpoint runs match uninterrupted runs bit-for-bit while rejecting tampered or mismatched checkpoints with a typed validation error.

### Story 4: Allocation-disciplined inner loops and single-pass vector constraint evaluation (Priority: P2)

High-throughput parameter fitting executes thousands of generations over low-latency objective closures where per-candidate heap allocations or redundant vector-constraint calls dominate solver wall-clock time.

* **Independent test:** Benchmark 30-dimensional evolutionary search and 20-dimensional covariance-adaptation search under release optimization, measure per-evaluation scratch-buffer reuse in derivative-free local search, finite-difference least squares, and Cauchy local perturbation, and count invocations of a multi-output non-linear vector constraint per candidate evaluation.
* **Expected outcome:** Steady-state solver generations reuse pre-allocated population, covariance, Jacobian, and coordinate scratch buffers without per-evaluation heap allocation, and each multi-component vector constraint closure executes at most once per candidate point.

### Edge cases { #edge-cases }

* **Zero-width fixed dimensions:** When one or more coordinates have equal lower and upper bounds, solvers hold those coordinates exact at the bound value without dividing by zero during normalization, wasting local-polishing evaluations on zero-span perturbations, or collapsing surrogate design matrices. When all coordinates are fixed, solvers evaluate the single fixed point once (including penalties) and terminate immediately unless the evaluation cap is zero.
* **Empty integer intervals:** When a coordinate carries an integrality requirement on `[lower, upper]` with `ceil(lower) > floor(upper)` (for example `[0.2, 0.8]`), setup validation rejects the configuration with an invalid-bounds error instead of rounding candidates outside `[lower, upper]`.
* **Active-bound finite differences:** When bounded least-squares approximates a Jacobian at a parameter sitting on a lower or upper bound, finite-difference perturbations remain within `[lower, upper]` (using one-sided or clamped differences when central steps cross a bound) so domain-restricted objectives never receive out-of-bounds arguments.
* **All-infeasible or all-non-finite initial samples:** When every initial design evaluation returns non-finite objective values or positive constraint violations, solvers keep the incumbent inside configured bounds (never falling back to an unvalidated zero vector outside bounds) and rank candidates by minimum constraint violation until a feasible finite point appears or the budget expires.
* **Singular surrogate and covariance matrices:** Duplicate or collinear sample sets in RBF interpolation, GP Cholesky factorization, LM normal equations, or NSGA-III hyperplane intercept systems apply bounded diagonal regularization or fallback scaling and degrade to safe feasible or random infill without panicking.

## 3. Functional and performance requirements { #requirements }

* **FR-001 (Universal setup validation):** Every solver entry point MUST validate before the first objective or constraint call that the parameter dimension is at least one, every lower bound and upper bound is finite with `lower <= upper`, every initial guess or seed vector matches the parameter dimension and contains only finite values, and every integer-constrained coordinate encloses at least one integer (`ceil(lower) <= floor(upper)`).
* **FR-002 (Wide-bound overflow safety):** Every initialization sampler (LHS, uniform random, Halton quasi-random) and every coordinate normalizer/denormalizer across all solvers MUST handle finite bounds whose difference `upper - lower` overflows double-precision range without generating `NaN` or values outside `[lower, upper]`, or MUST reject overflowing spans explicitly at setup when normalized Euclidean surrogates require finite spans.
* **FR-003 (Strict evaluation budget accounting):** Every solver family (including bounded LM via an explicit maximum evaluation limit alongside its iteration cap) MUST count all objective and residual invocations across initial sampling, initial-guess evaluation, finite-difference derivatives, restarts, and final polishing, MUST never invoke the objective when remaining budget is zero, and MUST report the exact count of evaluations performed rather than overwriting the counter with the configured ceiling.
* **FR-004 (Unified non-finite sanitization):** Every solver MUST treat `NaN` and positive-infinite objective returns as worst-possible fitness, MUST treat negative-infinite objective returns as non-finite faults rather than valid improvements unless explicitly configured otherwise, and MUST treat `NaN` or positive-infinite constraint evaluations as infeasible across initial sampling, main-loop ranking, local coordinate/simplex polishing, and final feasibility reporting.
* **FR-005 (Fallible solver and utility APIs):** Public solver methods, configuration builders, linear-penalty stackers, surrogate predictors, and continuous-area loss evaluators MUST return typed results or preserve existing fallible entry points without panicking via unchecked unwraps, expectations, or out-of-bounds slice indexing on malformed caller configurations.
* **FR-006 (Seeded determinism and parallel invariance):** When an explicit 64-bit random seed is provided, every stochastic solver MUST derive all pseudo-random draws from deterministic seeded streams (independent of worker thread scheduling when parallel batch evaluation is enabled) so repeated runs on the same target architecture yield identical outputs.
* **FR-007 (Exact evolutionary checkpoint continuation):** Generation-barrier checkpoint serialization and resumption MUST verify format version, caller run identity, solver source digest, target architecture identity, build identity, configuration fingerprint, canonical random-generator state, population bounds, fitness validity, and L-SHADE archive invariants before restoring execution.
* **FR-008 (Single-pass vector constraint evaluation):** Applying a multi-output non-linear constraint `lb <= g(x) <= ub` MUST evaluate the vector closure `g(x)` once per candidate evaluation and compute componentwise equality and two-sided inequality penalties from that single output vector, returning a penalty of positive infinity if the returned vector length does not match `lb` and `ub` or contains `NaN`.
* **FR-009 (Inner-loop buffer reuse):** Steady-state solver iterations MUST reuse pre-allocated candidate buffers, thread-local objective vectors, covariance eigendecomposition workspaces, finite-difference perturbation vectors, and index permutation arrays without per-evaluation heap allocation in hot loops.
* **FR-010 (Layer 1 dependency isolation):** The optimization package MUST depend only on pure numerical, serialization, parallelism, and Layer 1 benchmark-function primitives, gating optional command-line and plotting dependencies so library consumers do not compile terminal-interface crates unnecessarily.

## 4. Measurable outcomes { #success-criteria }

* **SC-001 (Budget exactness):** Across 100% of property-test runs covering all eight solver families and budgets from `0` to `500` evaluations (with initial guesses, finite-difference Jacobians, IPOP restarts, and local polishing active), the actual objective and residual invocation count never exceeds the configured evaluation cap and equals the solver report's evaluation count.
* **SC-002 (Zero panics on adversarial inputs):** Property tests injecting `NaN`, `+Inf`, `-Inf`, zero-width bounds, `[-1e308, 1e308]` bounds, infeasible integer bounds `[0.2, 0.8]`, mismatched constraint dimensions, and singular residual/surrogate systems complete 100% of cases without unwinding panics and always return in-bounds finite parameter vectors whenever setup validation succeeds.
* **SC-003 (Deterministic replay parity):** 100% of seeded runs across DE, L-SHADE, CMA-ES, ISRES, COBRA, BO (`EI`, `q-EI`, `qEHVI`, `SCBO`), and NSGA-II/III produce bit-identical optimal parameter vectors, objective values, evaluation counts, and iteration counts across repeated executions and between sequential and parallel evaluation modes, and checkpoint-resumed DE/L-SHADE runs match uninterrupted runs bit-for-bit.
* **SC-004 (Convergence against mathematical oracles):** All 16+ CAS-backed optimization verification cases (covering L-SHADE sizing and archive sampling, CMA-ES IPOP evolution-path thresholds, COBYLA active-set LP bounds, small-scale LM normal equations, ISRES barrier crossing, COBRA scale disparity, SCBO non-finite sanitization, and NSGA-III ASF intercepts) pass within their manifest tolerances.
* **SC-005 (Coverage and panic-ratchet reduction):** Production panic-ratchet counts in the optimization package decrease strictly below the baseline (`56` unwraps, `177` expectations, `2` panics, `1839` unchecked indexing sites) with zero panicking public library entry points, and package line coverage rises from the `62%` baseline ratchet to at least `75%` toward the `81%` workspace aggregate gate.

## 5. Assumptions and discovered gaps { #assumptions-and-gaps }

### Standing assumptions { #assumptions }

* Caller-supplied objective, residual, and constraint closures are pure deterministic functions of their input coordinate vector when deterministic replay or parallel evaluation is requested, and are free of data races under concurrent read-only invocation.
* Inequality constraints across all constrained solvers follow the standard negative-feasible convention `g(x) <= 0`, where `max(0, g(x))` measures constraint violation magnitude.
* Cross-architecture (`arm64` versus `x86_64`) transcendental evaluations in standard math libraries can differ by 1 to 2 Units in the Last Place ([ULP](#glossary-ulp)), which can branch discrete tournament or acceptance ties on long evolutionary runs. Bit-exact checkpoint continuation is therefore scoped to identical build and target identities, while cross-architecture parity is governed by objective convergence tolerances.

### Discovered baseline gaps { #discovered-gaps-summary }

Reverse-engineering the current baseline uncovered nine concrete gaps between the implementation and Constitutional Principle 4:

1. **GAP-005-01, GAP-005-02 — Missing evaluation cap and out-of-bounds finite differences in LM:** Bounded LM enforces only an iteration limit with no maximum evaluation budget, perturbs coordinates outside `[lower, upper]` during central finite differences on active bounds, lacks non-finite bound and initial-guess checks, absorbs `NaN` in matrix norm calculation via IEEE-754 maximum reduction, panics in its configuration builder when an initial guess is omitted, and allocates two vector clones per parameter on every finite-difference Jacobian.
2. **GAP-005-03 — Inconsistent `NaN` constraint handling and wasted evaluations in DE local polishing:** The DE coordinate polisher bypasses the main loop's `NaN`-safe penalized energy helper, converting `NaN` inequality violations to `0.0` (feasible), re-evaluating the already-scored incumbent, perturbing zero-width fixed dimensions, and overflowing step sizes on wide `[-1e308, 1e308]` bounds.
3. **GAP-005-04 — Panicking DE method and unvalidated empty integer intervals:** The object-oriented DE solve entry point panics on underfunded evaluation caps instead of returning an error, and integer-constrained bounds containing no integer (`[0.2, 0.8]`) round candidates outside `[lower, upper]`.
4. **GAP-005-05 — Zero-budget overrun and sticky `NaN` incumbent in ISRES:** ISRES evaluates its first parent before checking a zero evaluation cap, retains an unchecked unwrap when padding under-filled populations, accepts non-finite or overflowing bounds, and leaves `NaN` objectives unsanitized so an initial feasible `NaN` parent can never be displaced.
5. **GAP-005-06 — Zero-budget overrun, wide-bound `NaN` injection, and matrix reallocation in CMA-ES:** CMA-ES evaluates its initial mean before checking a zero evaluation cap, injects `0.0 * Inf = NaN` into the objective at lower-bound-clamped coordinates when `upper - lower` overflows, reallocates an `n x n` zero matrix on every eigendecomposition refresh, and restarts IPOP from the initial mean instead of the least-violating point when no feasible solution exists yet.
6. **GAP-005-07 — Per-evaluation heap allocations, uncounted post-loop constraint sweep, and `NaN` feasibility masking in COBYLA and surrogate polishers:** The COBYLA wrapper allocates owned vectors on every objective and constraint call, runs an extra uncounted constraint pass after reaching the evaluation cap that folds `NaN` into `0.0` violation (reporting feasibility as true), and both COBRA and SCBO overwrite the reported evaluation counter with the configured cap after local polishing even when COBYLA converged early.
7. **GAP-005-08 — Overflowing Halton spans and unsanitized GP targets in unconstrained and multi-objective BO:** Halton initialization overflows `upper - lower` on wide bounds, unconstrained BO omits the non-finite bound and hyperparameter checks present in SCBO, unsanitized `NaN`/`Inf` objective returns poison GP Cholesky right-hand sides (or leave the tracked best vector at an out-of-bounds zero vector), inconsistent multi-objective vector lengths panic by index, and candidate pooling recomputes identical prefix Halton points every iteration.
8. **GAP-005-09 — Redundant `2 * m` vector-constraint evaluations and panicking area-loss facade:** The non-linear vector constraint helper invokes an `m`-component vector closure up to `2 * m` times per candidate (and indexes without length checks), Cauchy WLS allocates a dimension index vector inside the inner trial loop, and the public continuous-area loss wrapper panics on error.
9. **GAP-005-09 — Low test coverage ratchet (`62%`) and CLI dependency coupling:** Four large command-line binary targets and unconditional terminal and directory dependencies depress optimization-package line coverage to `62%` (19 percentage points below the `81%` workspace floor) while leaving `235` combined unwrap, expectation, and panic sites in non-test targets.

---

## Annex A: Interface contract reference { #annex-a-contract }

Concrete type signatures, configuration defaults, termination invariants, budget accounting formulas, complexity bounds, and file-and-line remediation mappings are specified in [contracts/optim-solver-budgets-and-convergence.md](contracts/optim-solver-budgets-and-convergence.md).

## Annex B: Glossary and acronyms { #annex-b-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-ard"></a>**ARD** | Automatic Relevance Determination. Per-dimension kernel lengthscale parameterization in Gaussian-process regression. | [Section 1](#scope) |
| <a id="glossary-asf"></a>**ASF** | Achievement Scalarizing Function. Weighted Chebyshev norm used by NSGA-III to identify extreme hyperplane-intercept points. | [Section 1](#scope) |
| <a id="glossary-bo"></a>**BO** | Bayesian Optimization. Surrogate-guided global optimization using posterior mean and uncertainty acquisition functions. | [Section 1](#scope) |
| <a id="glossary-cas"></a>**CAS** | Computer Algebra System. Symbolic and arbitrary-precision numerical oracle engine used for cross-validation. | [Section 1](#scope) |
| <a id="glossary-cma-es"></a>**CMA-ES** | Covariance Matrix Adaptation Evolution Strategy. Second-order evolutionary optimizer adapting a multivariate normal search distribution. | [Section 1](#scope) |
| <a id="glossary-cobra"></a>**COBRA** | Constrained Optimization by Radial Basis Function Approximation. Surrogate-assisted constrained solver modeling objective and constraints via RBF interpolants. | [Section 1](#scope) |
| <a id="glossary-cobyla"></a>**COBYLA** | Constrained Optimization BY Linear Approximations. Powell's derivative-free simplex trust-region solver using linear objective and constraint models. | [Section 1](#scope) |
| <a id="glossary-cvar"></a>**CVaR** | Conditional Value-at-Risk. Mean loss across the worst `alpha` tail fraction of spatial quadrature samples. | [Section 1](#scope) |
| <a id="glossary-de"></a>**DE** | Differential Evolution. Population-based stochastic global optimizer driven by scaled vector differences and crossover. | [Section 1](#scope) |
| <a id="glossary-ei"></a>**EI** | Expected Improvement. Analytical single-point acquisition criterion measuring expected reduction below the best observed value. | [Section 1](#scope) |
| <a id="glossary-fd"></a>**FD** | Finite Difference. Numerical derivative approximation computed from perturbed function evaluations. | [Section 1](#scope) |
| <a id="glossary-gp"></a>**GP** | Gaussian Process. Non-parametric Bayesian regression model defined by a positive-definite covariance kernel. | [Section 1](#scope) |
| <a id="glossary-ipop"></a>**IPOP** | Increasing Population. Restart strategy for CMA-ES that multiplies offspring population size after stagnation or step-size collapse. | [Section 1](#scope) |
| <a id="glossary-isres"></a>**ISRES** | Improved Stochastic Ranking Evolution Strategy. Evolution strategy ranking constrained candidates via randomized objective-versus-violation bubble sort. | [Section 1](#scope) |
| <a id="glossary-l-shade"></a>**L-SHADE** | Linear Population Size Reduction SHADE. Differential Evolution variant combining historical `F`/`CR` memories, an external archive, and linear population shrinkage. | [Section 1](#scope) |
| <a id="glossary-lhs"></a>**LHS** | Latin Hypercube Sampling. Stratified initial design placing exactly one sample per equal-probability interval on every free axis. | [Section 1](#scope) |
| <a id="glossary-lm"></a>**LM** | Levenberg-Marquardt. Damped Gauss-Newton iterative solver for non-linear least-squares residual problems. | [Section 1](#scope) |
| <a id="glossary-lp"></a>**LP** | Linear Programming. Constrained linear optimization subproblem solved inside COBYLA trust-region steps. | [Section 1](#scope) |
| <a id="glossary-nsga-ii"></a>**NSGA-II** | Non-dominated Sorting Genetic Algorithm II. Multi-objective evolutionary solver using Pareto front ranking and crowding-distance survival. | [Section 1](#scope) |
| <a id="glossary-nsga-iii"></a>**NSGA-III** | Non-dominated Sorting Genetic Algorithm III. Many-objective evolutionary solver replacing crowding distance with Das-Dennis reference-direction niching. | [Section 1](#scope) |
| <a id="glossary-q-ei"></a>**q-EI** | Batch Expected Improvement. Monte-Carlo joint-posterior acquisition criterion scoring `q` candidate points simultaneously. | [Section 1](#scope) |
| <a id="glossary-qehvi"></a>**qEHVI** | Batch Expected Hypervolume Improvement. Monte-Carlo multi-objective acquisition criterion scoring dominated hypervolume gain across `q` candidates. | [Section 1](#scope) |
| <a id="glossary-qmc"></a>**QMC** | Quasi-Monte Carlo. Low-discrepancy deterministic point sequences (Sobol, Halton) accelerating multi-dimensional numerical integration. | [Section 1](#scope) |
| <a id="glossary-rbf"></a>**RBF** | Radial Basis Function. Radially symmetric kernel interpolant augmented with a linear polynomial tail. | [Section 1](#scope) |
| <a id="glossary-sbx"></a>**SBX** | Simulated Binary Crossover. Real-coded parent recombination operator governed by distribution index `eta_c`. | [Section 1](#scope) |
| <a id="glossary-scbo"></a>**SCBO** | Scalable Constrained Bayesian Optimization. Trust-region Bayesian optimizer scoring candidates by expected improvement times feasibility probability. | [Section 1](#scope) |
| <a id="glossary-shade"></a>**SHADE** | Success-History Based Adaptive Differential Evolution. Adaptive DE scheme updating Lehmer-mean mutation and arithmetic-mean crossover memories. | [Section 1](#scope) |
| <a id="glossary-ucb"></a>**UCB** | Upper Confidence Bound. Optimistic acquisition criterion subtracting an exploration-scaled posterior standard deviation from the predicted mean. | [Section 1](#scope) |
| <a id="glossary-ulp"></a>**ULP** | Unit in the Last Place. Spacing between adjacent IEEE-754 floating-point numbers at a given magnitude. | [Section 5](#assumptions-and-gaps) |
| <a id="glossary-wls"></a>**WLS** | Wrapper Local Search. Heavy-tailed Cauchy coordinate perturbation applied probabilistically to trial vectors in adaptive DE. | [Section 1](#scope) |
