# Tasks: Benchmark function catalog and Wolfram QA harness hardening

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Input:** [spec.md](spec.md), [plan.md](plan.md), [contracts/test-functions-and-wolfram-oracles.md](contracts/test-functions-and-wolfram-oracles.md)

## Phase 1: Failing regression, property, and contract tests (red)

- [X] T001 Add failing arity and empty-slice property tests in `crates/math-test-functions/tests/arity_and_registry_contract.rs` asserting `ackley(&[])`, `katsuura(&[])`, and all variable-dimension functions return finite values without `0.0 / 0.0` or `Inf - Inf` `NaN` results, `try_evaluate` returns `Err(EvalError::InvalidArity { .. })` instead of panicking on mismatched fixed-dimension vectors, and `get_function_bounds_vec` preserves 1-D bounds for `forrester_2008`, `gramacy_lee_2012`, and `gramacy_lee_function` (`GAP-007-01`, `GAP-007-02`).
- [X] T002 Add failing metadata-fidelity assertions in `crates/math-test-functions/tests/arity_and_registry_contract.rs` checking that every `FunctionMetadata` entry exposes `func` and `arity`, `beale` matches its textbook `[-4.5, 4.5]^2` multimodal metadata, `ackley_n3` lists both symmetric `(±0.682584587365898, -0.36075325513719)` minima at full `f64` precision, and `binh_korn_weighted` records its `(0.0, 0.0)` minimum (`GAP-007-02`).
- [X] T003 Expand `crates/math-qa/tests/qa_contract.rs` and `crates/math-qa/tests/audit_regressions.rs` with failing contract checks requiring bidirectional bijection between `validation-manifest.toml` and `wolfram/*.wls`, `wolfram/goldens/*.json`, and `tests/wolfram_*.rs` (zero orphan files), valid `owner` and `tier` (`"smoke"` or `"deep"`) fields, pre-verified `allowance_digest(&golden) == case.allowance_sha256` on checked-in goldens, and 1-Unit in the Last Place ([ULP](#glossary-ulp)) decimal round-trip resilience in `verify_result_records` (`GAP-007-04`, `GAP-007-05`).

## Phase 2: Production catalog, harness, and oracle implementation (green)

- [X] T004 Guard empty input slices across variable-dimension functions in `crates/math-test-functions/src/functions/` (`ackley.rs`, `katsuura.rs`, `griewank.rs`, `griewank2.rs`, `levy.rs`, `salomon.rs`, `salomon_corrected.rs`, `happycat.rs`, `pinter.rs`, `whitley.rs`, `expanded_griewank_rosenbrock.rs`) and reconcile `katsuura.rs` and `beale.rs` docstrings (`GAP-007-01`, `GAP-007-02`).
- [X] T005 Add `AritySpec`, `EvalError`, `FunctionMetadata::func`, `FunctionMetadata::arity`, `function_metadata_registry() -> &'static HashMap<String, FunctionMetadata>`, and `try_evaluate` in `crates/math-test-functions/src/types.rs` and `src/get.rs`, back `get_function_metadata()` with `METADATA_CACHE.clone()`, preserve 1-D bounds in `get_function_bounds_vec`, and fix `beale`, `ackley_n3`, and `binh_korn_weighted` metadata (`GAP-007-01`, `GAP-007-02`).
- [X] T006 Gate `clap` behind `features = ["plotly"]` in `crates/math-test-functions/Cargo.toml`, remove crate-wide `#![allow(unused)]` from `crates/math-test-functions/src/lib.rs`, and expand `crates/math-test-functions/benches/eval.rs` to benchmark `katsuura_30d`, `whitley_30d`, `g09_objective_7d`, and `function_metadata_registry` lookup (`GAP-007-03`).
- [X] T007 Harden `crates/math-qa/src/lib.rs`: cache parsed `validation-manifest.toml` in a `LazyLock`, add fallible `NormalizedErrors::try_new`, apply `1e-12` relative round-trip tolerance on recomputed `ratio` and `limit` comparisons in `verify_result_records` (keeping strict `error <= limit`), and replace avoidable `.unwrap()` / `.expect()` sites (`GAP-007-05`).
- [X] T008 Synchronize `Justfile` (`qa-mathqa-smoke`, `qa-mathqa-deep`, and `qa-goldens`) with `crates/math-qa/validation-manifest.toml` so tier recipes execute 100% of manifest cases for their `tier`, golden regeneration extracts and JSON-validates the `{...}` payload line atomically, and `crates/math-qa/tests/wolfram_test_functions.rs` asserts the updated 1-D bounds and symmetric optima (`GAP-007-02`, `GAP-007-04`).
- [X] T009 Add Computer Algebra System ([CAS](#glossary-cas)) `.wls` oracles, engine-blessed `.json` goldens with explicit `"tolerance"` fields, `tests/wolfram_*.rs` targets, and `validation-manifest.toml` entries for `opt_continuous_area_cvar` (Gauss-Legendre + Conditional Value-at-Risk ([CVaR](#glossary-cvar))), `opt_rbf_surrogate_interp` (Radial Basis Function ([RBF](#glossary-rbf)) saddle-point interpolation), and `opt_ehvi_hypervolume` (2-D/3-D Pareto hypervolume) (`GAP-007-06`).
- [X] T010 Add CAS `.wls` oracles, engine-blessed `.json` goldens with explicit `"tolerance"` fields, `tests/wolfram_*.rs` targets, and `validation-manifest.toml` entries for `iir_lr_crossover_filtfilt` (Linkwitz-Riley `LR4`/`LR8` power-complementary sum and zero-phase `filtfilt`) and `rir_iso3382_metrics` (ISO 3382 `EDT`, `T20`, `C50`, `C80`, `D50`, `Ts`, and Abel-Huang mixing time) (`GAP-007-06`).

## Phase 3: Benchmarks, record verification, and guardrail gates

- [X] T011 Run `just qa-test-functions` (including `--features plotly` clippy/build, `90%` `llvm-cov` line ratchet, and `eval` Criterion quick benchmarks) and verify zero `unwrap_used`, `expect_used`, and `panic` hits in `math-test-functions`.
- [X] T012 Run `just qa-mathqa`, `just qa-mathqa-smoke`, `just qa-mathqa-deep`, `python3 scripts/guardrails/panic_ratchet.py . --update`, and `python3 ../scripts/release/check_speckit.py`, verifying `verify-qa-results` passes across 100% of manifest cases, `90%` `math-qa` line coverage holds, and `guardrails/panic-baseline.json` ratchets downward. Baseline ratified in 7bfff42 (guardrails/panic-baseline.json).

---

## Requirement traceability { #requirement-traceability }

Gap(s) are derived by matching each requirement in spec.md section 3 to the baseline gaps in spec.md section 5 (`GAP-007-01` through `GAP-007-06`, in listed order). Task(s) are derived from the `GAP-007-*` citations already present on each task line above, so a task covers the requirements of the gaps it cites. Phase 3 tasks T011 and T012 carry no gap citations: they are verification gates, and each success criterion row names the Phase 3 task(s) that plausibly verify it.

| Requirement | Gap(s) | Task(s) |
| :--- | :--- | :--- |
| FR-001 | GAP-007-02 | T001, T002, T004, T005, T008 |
| FR-002 | GAP-007-02 | T001, T002, T004, T005, T008 |
| FR-003 | GAP-007-02 | T001, T002, T004, T005, T008 |
| FR-004 | GAP-007-01 | T001, T004, T005 |
| FR-005 | GAP-007-03 | T006 |
| FR-006 | GAP-007-04 | T003, T008 |
| FR-007 | GAP-007-04 | T003, T008 |
| FR-008 | GAP-007-05 | T003, T007 |
| FR-009 | GAP-007-05 | T003, T007 |
| FR-010 | GAP-007-04 | T003, T008 |
| FR-011 | GAP-007-06 | T009, T010 |
| SC-001 | GAP-007-02 | T001, T002, T004, T005, T008; verified by T011, T012 |
| SC-002 | GAP-007-01 | T001, T004, T005; verified by T011 |
| SC-003 | GAP-007-04, GAP-007-05 | T003, T007, T008; verified by T012 |
| SC-004 | GAP-007-02, GAP-007-03 | T001, T002, T004, T005, T006, T008; verified by T011 |
| SC-005 | GAP-007-03, GAP-007-05 | T003, T006, T007; verified by T011, T012 |

## Annex A: Sizing compliance { #annex-a-sizing }

* **Total tasks:** 12 (compliant with Rule `SK-4` maximum of 15 tasks per Tier 1 specification).
* **Modified crates:** 2 workspace crates (`math-test-functions` and `math-qa`) plus `Justfile` / `guardrails/panic-baseline.json` (compliant with Rule `SK-4` maximum of 3 crates).
* **Red-to-green ordering:** Phase 1 (`T001`..`T003`) establishes failing property, metadata, and manifest-contract tests ahead of Phase 2 (`T004`..`T010`) catalog, harness, and oracle implementations (compliant with Tier 0 Principle 5 and Rule `SK-7`).

## Annex B: Glossary and acronyms { #annex-b-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-cas"></a>**CAS** | Computer Algebra System. Wolfram Engine symbolic and arbitrary-precision numerical reference evaluator. | [Phase 2](#phase-2-production-catalog-harness-and-oracle-implementation-green) |
| <a id="glossary-cvar"></a>**CVaR** | Conditional Value-at-Risk. Mean loss over the worst `alpha` tail fraction of spatial quadrature samples. | [Phase 2](#phase-2-production-catalog-harness-and-oracle-implementation-green) |
| <a id="glossary-rbf"></a>**RBF** | Radial Basis Function. Radially symmetric kernel interpolant with augmented linear polynomial tail. | [Phase 2](#phase-2-production-catalog-harness-and-oracle-implementation-green) |
| <a id="glossary-ulp"></a>**ULP** | Unit in the Last Place. Minimal representable spacing between adjacent IEEE-754 floating-point values. | [Phase 1](#phase-1-failing-regression-property-and-contract-tests-red) |
