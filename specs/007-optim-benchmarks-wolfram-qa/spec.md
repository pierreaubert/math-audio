# Analytical optimization benchmark catalog and symbolic oracle validation harness

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Status:** Implemented baseline (hardening landed in 7bfff42); see tasks.md
* **Track:** `optim` (`math-audio` Tier 1 specification)

## 1. Problem and specification scope { #scope }

Verifying non-linear optimization solvers, differentiable audio operators, Digital Signal Processing ([DSP](#glossary-dsp)) analyzers, Infinite Impulse Response ([IIR](#glossary-iir)) and Finite Impulse Response ([FIR](#glossary-fir)) filter banks, analog circuit models, Room Impulse Response ([RIR](#glossary-rir)) estimators, and computational-geometry kernels requires two complementary ground-truth layers:

1. **Analytical optimization benchmark catalog:** A zero-upward-dependency mathematical library of closed-form test landscapes spanning unimodal bowls, ill-conditioned valleys, deceptive multimodal surfaces, Simon Fraser University ([SFU](#glossary-sfu)) metamodeling benchmarks, Congress on Evolutionary Computation ([CEC](#glossary-cec)) 2006 constrained inequality problems, multi-objective constraint fixtures, and modern composite benchmarks, paired with an authoritative metadata registry of domain bounds, dimensionalities, constraint callables, and global optima.
2. **Computer Algebra System ([CAS](#glossary-cas)) cross-validation harness:** A workspace-wide verification suite pairing closed-form symbolic and arbitrary-precision numerical oracle scripts against automated comparison tests, hermetic checked-in reference payloads, Secure Hash Algorithm 256-bit ([SHA-256](#glossary-sha-256)) tolerance digests, multi-metric normalized error accumulators, multi-rate acoustic sample-rate grids (6 kHz through 96 kHz), and a fail-closed execution-record auditor.

This specification defines the mathematical accuracy contracts, arity and boundary-regime invariants, metadata completeness rules, evaluation throughput expectations, oracle manifest governance, tolerance-pinning semantics, and hardening backlog across both packages.

## 2. User scenarios and acceptance criteria { #scenarios }

### Story 1: Exact benchmark function evaluation and consistent metadata discovery (Priority: P1)

A solver benchmark or automated convergence test queries the benchmark catalog by function identifier to retrieve its canonical domain bounds, dimensionality, objective callable, constraint callables, and literature global minima, then evaluates the landscape millions of times per second across interior and boundary coordinates.

* **Independent test:** Evaluate every registered benchmark and constraint function at its declared global optima and at asymmetric probe coordinates against independent symbolic closed-form values, inspect every metadata entry for domain consistency and callable presence, and query 1-dimensional, fixed-dimensional, and variable-dimensional bounds helpers.
* **Expected outcome:** 100% of registered functions agree with symbolic reference values within `1e-12` relative error (`1e-9` absolute error at exact zeros), every metadata record exposes the objective callable alongside accurate literature bounds and all symmetric global minima, 1-dimensional bounds helpers preserve 1-dimensional bounds without expanding them to 2 dimensions, and cached metadata lookups perform zero redundant table rebuilds.

### Story 2: Safe arity validation and zero-dimension boundary protection (Priority: P1)

A fuzzer, property test, or dynamic command-line runner invokes variable-dimension or fixed-dimension benchmark functions with an empty (`0`-dimensional) coordinate vector, a `1`-dimensional vector on a coupled valley function, or a mismatched coordinate count.

* **Independent test:** Invoke fallible evaluation entry points across all 126+ benchmark and constraint functions with `0`-dimensional, `1`-dimensional, exact-arity, and oversized vectors, and evaluate all variable-dimension functions directly on `0`-dimensional and `1`-dimensional inputs where mathematically defined.
* **Expected outcome:** Fallible evaluation returns a structured arity or domain error without unwinding panics on mismatched dimensions, and no variable-dimension function divides by zero (`0 / 0 = NaN`) or subtracts infinities (`Inf - Inf = NaN`) on empty vectors.

### Story 3: Fail-closed symbolic oracle verification in both hermetic and live-engine modes (Priority: P1)

Continuous Integration ([CI](#glossary-ci)) pipelines run without a licensed symbolic engine installed and rely on checked-in golden reference files, whereas release qualification and golden regeneration run against a live symbolic engine and must verify that every manifest-registered comparison executed, met its pinned numeric tolerances, and emitted an untampered result record.

* **Independent test:** Run the cross-validation suite both in hermetic golden mode and with a simulated or live symbolic engine executable, then feed complete, truncated, duplicated, tolerance-drifted, and self-contradictory test logs into the result-record auditor.
* **Expected outcome:** Missing engines (when explicitly requested), missing or corrupt goldens, missing or duplicate manifest execution records, mismatched tolerance digests, and recorded errors exceeding manifest limits all fail closed with a non-zero exit status. Valid runs verify 100% of manifest cases across both smoke and deep tiers without fragile 1-Unit in the Last Place ([ULP](#glossary-ulp)) decimal round-trip false rejections.

### Story 4: Multi-rate acoustic and cross-crate oracle coverage without tier drift (Priority: P2)

Maintainers run fast smoke checks during inner-loop development and deep direct-summation checks in full qualification, expecting every manifest case tagged for a tier to execute and every core mathematical subsystem across the workspace to have symbolic oracle coverage.

* **Independent test:** Compare the set of cases executed by the smoke and deep workflow targets against the tier declarations in the validation manifest, scan the oracle and test directories for unregistered orphan scripts or tests, and verify newly added symbolic oracles for previously uncovered optimization, crossover, and room-acoustics modules.
* **Expected outcome:** Smoke and deep runner targets execute 100% of manifest cases matching their tier with zero unregistered orphan scripts or goldens, multi-rate DSP oracles validate across low-rate (6 to 16 kHz), standard (44.1 and 48 kHz), and high-rate (88.2 and 96 kHz) sample-rate families, and new symbolic oracles cover continuous-area quadrature, radial-basis interpolation, multi-objective hypervolume, Linkwitz-Riley crossovers, and ISO 3382 room-acoustics metrics.

### Edge cases { #edge-cases }

* **Boundary singularities inside declared domains:** Rational benchmark objectives with denominator zeroes on a domain corner (for example `x_1 = 0` on `[0, 10]^2` in CEC `g08`) document their singular boundary locus explicitly and return deterministic IEEE-754 non-finite values at the pole while remaining finite on `(0, 10]^2`.
* **Zero-reference relative error:** When an oracle reference value is exact zero (or complex `0 + 0i`), relative error returns `0.0` if and only if the measured value is also exact zero, returns positive infinity for any non-zero measured value, and propagates `NaN` if either side is `NaN`, requiring near-zero assertions to use explicit absolute tolerances.
* **Trailing engine stdout noise during golden regeneration:** When a symbolic engine prints license banners, warnings, or trailing blank lines before or after its JSON payload, golden regeneration extracts and validates the JSON object line atomically rather than overwriting checked-in goldens with empty or malformed text.
* **Pinned tolerance drift:** When a contributor loosens an entry tolerance inside a golden payload or a test constant without updating the validation manifest's SHA-256 allowance digest and named allowance map, the contract test and result auditor reject the run immediately.

## 3. Functional and performance requirements { #requirements }

* **FR-001 (Benchmark catalog completeness and callable metadata):** Every public benchmark objective and constraint function in the catalog MUST have a corresponding metadata record exposing its canonical identifier, per-dimension finite `(lower, upper)` bounds, supported dimensions, multimodality flag, literature global minima `(x*, f*)`, objective callable, and associated inequality and equality constraint callables.
* **FR-002 (Literature fidelity of bounds and minima):** Every metadata record's declared global-minimum coordinates MUST lie within its declared domain bounds, evaluate to the recorded `f*` within `1e-6` absolute or relative error, include symmetric global minima where closed-form symmetry holds, and match the function documentation's stated domain and formula.
* **FR-003 (Dimension-preserving bounds queries and cached registry access):** Querying vector bounds for a 1-dimensional registered function MUST return its 1-dimensional bounds vector rather than substituting a 2-dimensional fallback, and metadata lookups MUST read from a single once-initialized registry without reconstructing the full catalog map on each call.
* **FR-004 (Fallible arity-checked evaluation and empty-slice safety):** The benchmark catalog MUST provide a fallible evaluation interface that validates input vector length against each function's required fixed or minimum dimensionality before indexing, and variable-dimension functions MUST guard against `0`-dimensional division by zero (`0 / 0` or `Inf - Inf`).
* **FR-005 (Pure Layer 1 library dependencies and clean lint surface):** The benchmark library target MUST compile without pulling command-line argument parsers or filesystem-directory packages unless its optional plotting binary is enabled, and MUST compile without package-global unused-code warning suppression.
* **FR-006 (Manifest-to-filesystem bijection):** Every entry in the validation manifest MUST map one-to-one to an existing symbolic oracle script, an existing valid JSON golden payload, and an existing comparison test target, and the contract gate MUST fail if any orphan oracle script, orphan golden payload, or unregistered symbolic comparison test exists outside the manifest.
* **FR-007 (Tier-synchronized execution targets):** Every validation manifest entry MUST declare an explicit execution tier (`smoke` or `deep`) and a valid workspace package owner, and tier runner commands MUST derive or verify their executed test list directly from the manifest so zero `smoke` or `deep` cases are omitted.
* **FR-008 (Non-trivial tolerance digest pinning):** Every manifest case MUST bind its effective numeric acceptance tolerances (both per-entry oracle allowances and single-scalar case limits) into its SHA-256 allowance digest or verified manifest limit so no comparison test can relax an assertion threshold without failing manifest verification.
* **FR-009 (Round-trip-safe result record auditing):** The execution-record auditor MUST verify that every manifest case emitted exactly one passing structured result record matching the manifest's metric, unit, provenance (live engine or checked-in golden), allowance digest, limit, and normalized component maxima, comparing recomputed component ratios within `1e-12` relative tolerance to prevent spurious 1-ULP decimal serialization failures while strictly enforcing `error <= tolerance`.
* **FR-010 (Atomic golden regeneration):** Regenerating checked-in goldens from the symbolic engine MUST locate the JSON object line, parse and validate it as well-formed JSON containing the expected `case` identifier, and write the target golden atomically so engine errors or trailing blank lines never corrupt checked-in fixtures.
* **FR-011 (Expanded multi-domain symbolic oracle coverage):** The symbolic validation suite MUST extend oracle-backed coverage to continuous-area Gauss-Legendre and Conditional Value-at-Risk ([CVaR](#glossary-cvar)) integration, radial-basis-function augmented polynomial interpolation, multi-objective box-decomposition hypervolume, Linkwitz-Riley fourth-order and eighth-order crossover power-complementary sums, and ISO 3382 room-acoustics clarity and decay metrics.

## 4. Measurable outcomes { #success-criteria }

* **SC-001 (Symbolic parity across all benchmark functions):** 100% of the 126+ benchmark and constraint functions and optima helpers match symbolic reference evaluations within `1e-12` relative error (`1e-9` absolute at zeros), and 100% of non-empty metadata global minima match actual function evaluations within `1e-6`.
* **SC-002 (Zero panics on arbitrary arity via fallible API):** Property tests feeding vectors of length `0` through `32` (including `NaN` and extreme finite coordinates) into the fallible catalog evaluator and variable-dimension functions complete 100% of cases with zero panics and zero `0 / 0` or `Inf - Inf` `NaN` artifacts on finite empty inputs.
* **SC-003 (100% manifest execution and zero tier or orphan drift):** The execution-record auditor certifies 100% of manifest cases (118 baseline cases plus newly added cross-package oracles), and contract tests confirm zero orphan scripts, goldens, or tests and 100% agreement between manifest execution-tier tags and runner targets. (manifest: `crates/math-qa/validation-manifest.toml` as of `7bfff42`)
* **SC-004 (Evaluation and registry throughput):** Automated throughput benchmarks cover representative unimodal, multimodal, trigonometric-product, rational-foxholes, CEC-constrained, and metadata-lookup workloads at 30 dimensions with zero heap allocations per function evaluation and sub-microsecond cached metadata lookup.
* **SC-005 (Coverage and panic-ratchet discipline):** Both packages maintain line coverage at or above their `90%` coverage ratchets, the benchmark catalog preserves zero unchecked unwrap, expectation, and explicit panic operations in non-asserting library paths while reducing unchecked slice indexing below `113`, and the validation harness reduces its unwrap, expectation, and panic baseline counts below `10 / 10 / 13`.

## 5. Assumptions and discovered gaps { #assumptions-and-gaps }

### Standing assumptions { #assumptions }

* Checked-in JSON goldens under version control are the authoritative hermetic reference when no live symbolic engine path is configured in sandboxed or offline CI runners, and are regenerated exclusively via an activated symbolic engine installation during oracle updates.
* Multi-rate acoustic and Time Difference of Arrival ([TDOA](#glossary-tdoa)) / Direction of Arrival ([DOA](#glossary-doa)) oracles evaluate independent mathematical formulations in the symbolic engine (for example direct-summation correlation or symbolic transfer-function evaluation) rather than transliterating fast Fourier or recursive implementation shortcuts.

### Discovered baseline gaps { #discovered-gaps-summary }

Reverse-engineering the two packages uncovered six concrete correctness, governance, and performance gaps:

1. **GAP-007-01 — Empty-vector `NaN` divisions and panic-only arity enforcement in benchmark functions:** Variable-dimension functions such as Ackley (`sum / 0.0`) and Katsuura (`100 / 0^2 * (1 - 1) = Inf - Inf`) produce `NaN` on empty vectors, while fixed-dimension functions panic via assertions with no fallible evaluation entry point for dynamic callers.
2. **GAP-007-02 — Uncached full-map reconstruction, missing objective pointers, 1-D bounds corruption, and metadata drift:** Calling the public metadata catalog constructor rebuilds all 126 entries and hundreds of heap strings from scratch on every call instead of cloning or borrowing from the internal cache. Metadata records omit the objective function pointer (forcing the optimization package to duplicate a separate 90-function registry), the vector bounds helper overwrites valid 1-D bounds (`[0, 1]`) with a 2-D default pair, Beale's metadata domain (`[-10, 10]^2`, unimodal) contradicts its documented textbook definition (`[-4.5, 4.5]^2`, multimodal), Katsuura's documentation states `f(0) = 1` on `[0, 100]^d` while the code returns `0` on `[-5, 5]^d`, and Ackley N.3 omits its symmetric negative-`x_1` global minimum and truncates `f*` to three decimal places.
3. **GAP-007-03 — Unconditional CLI dependencies, global unused-code suppression, and narrow benchmark coverage:** The benchmark catalog compiles command-line parser dependencies even for pure library consumers, suppresses all unused-symbol compiler warnings at the package root, and benchmarks only 4 of the 126 functions in its throughput suite.
4. **GAP-007-04 — Severe smoke-tier drift (`11` versus `116` cases) and unvalidated last-line golden regeneration:** The validation manifest marks 116 cases as `smoke` tier, yet the workspace smoke recipe runs only 11 hardcoded tests (skipping 105 smoke cases). Contract tests neither validate tier and owner fields nor detect orphan oracle scripts, golden payloads, or comparison test files, and golden regeneration captures only the final output line without JSON validation or reverse JSON-object scanning.
5. **GAP-007-05 — Empty SHA-256 allowance digests on >85% of cases, exact float equality in record auditing, and repeated manifest parsing:** Because the tolerance-digest function hashes only JSON keys containing the substring `"tolerance"`, over 100 of 118 manifest cases hash zero bytes (`e3b0c442...`) while actual tolerances remain unpinned in test constants. Furthermore, the execution-record auditor uses exact floating-point inequality on serialized component ratios and limits, and the normalized error accumulator re-parses the entire 1,550-line manifest on every call via unchecked expectations and unwraps.
6. **GAP-007-06 — Missing symbolic oracles for high-value numerical modules:** Continuous-area Gauss-Legendre and CVaR integration, radial-basis interpolation with linear tails, multi-objective Batch Expected Hypervolume Improvement ([qEHVI](#glossary-qehvi)), separable diagonal covariance adaptation, Linkwitz-Riley crossovers, zero-phase forward-reverse filtering, and full ISO 3382 room-acoustics metrics (clarity `C50`/`C80`, definition `D50`, center time `Ts`, and echo-density mixing time) lack manifest-registered symbolic oracles.

---

## Annex A: Interface contract reference { #annex-a-contract }

Concrete function signatures, metadata record layouts, validation manifest schemas, result-record JSON payloads, tolerance tables, and exact file-and-line gap remediations are specified in [contracts/test-functions-and-wolfram-oracles.md](contracts/test-functions-and-wolfram-oracles.md).

## Annex B: Glossary and acronyms { #annex-b-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-cas"></a>**CAS** | Computer Algebra System. Symbolic and arbitrary-precision numerical engine (Wolfram Engine) generating independent oracle references. | [Section 1](#scope) |
| <a id="glossary-cec"></a>**CEC** | Congress on Evolutionary Computation. Standard constrained and composite numerical optimization benchmark suites (such as CEC 2006 `g04`..`g24`). | [Section 1](#scope) |
| <a id="glossary-ci"></a>**CI** | Continuous Integration. Automated build, lint, coverage, and oracle verification pipelines. | [Section 2](#scenarios) |
| <a id="glossary-cvar"></a>**CVaR** | Conditional Value-at-Risk. Expected loss over the worst `alpha` tail quantile of a spatial prior distribution. | [Section 3](#requirements) |
| <a id="glossary-doa"></a>**DOA** | Direction of Arrival. Acoustic source angle estimation from multi-microphone array delays. | [Section 5](#assumptions-and-gaps) |
| <a id="glossary-dsp"></a>**DSP** | Digital Signal Processing. Time-domain and frequency-domain audio signal generation, filtering, and spectral analysis. | [Section 1](#scope) |
| <a id="glossary-fir"></a>**FIR** | Finite Impulse Response. Non-recursive convolution filter and crossover architecture. | [Section 1](#scope) |
| <a id="glossary-iir"></a>**IIR** | Infinite Impulse Response. Recursive biquad, state-variable, warped, and Kautz filter architectures. | [Section 1](#scope) |
| <a id="glossary-qehvi"></a>**qEHVI** | Batch Expected Hypervolume Improvement. Monte-Carlo multi-objective acquisition criterion scoring dominated Pareto hypervolume gain. | [Section 5](#assumptions-and-gaps) |
| <a id="glossary-rir"></a>**RIR** | Room Impulse Response. Acoustic transfer measurement analyzed for decay times, clarity, Speech Transmission Index, and mixing time. | [Section 1](#scope) |
| <a id="glossary-sfu"></a>**SFU** | Simon Fraser University. Curated virtual library of simulation and optimization test functions (Forrester, Gramacy-Lee, Hartman, Branin). | [Section 1](#scope) |
| <a id="glossary-sha-256"></a>**SHA-256** | Secure Hash Algorithm 256-bit. Cryptographic digest pinning ordered oracle tolerance paths and IEEE-754 little-endian byte values. | [Section 1](#scope) |
| <a id="glossary-tdoa"></a>**TDOA** | Time Difference of Arrival. Sub-sample inter-channel delay and clock-skew estimation from swept-sine measurements. | [Section 5](#assumptions-and-gaps) |
| <a id="glossary-ulp"></a>**ULP** | Unit in the Last Place. Minimal representable spacing between adjacent floating-point values at a given exponent. | [Section 2](#scenarios) |
