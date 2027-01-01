# Specification quality checklist: 007-optim-benchmarks-wolfram-qa

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Purpose:** Validate Tier 1 `optim` specification completeness, oracle contract rigor, and constitutional compliance for `math-test-functions` and `math-qa`
* **Feature:** [spec.md](../spec.md)

## Content quality

- [x] Focused on analytical benchmark-catalog invariants, symbolic oracle cross-validation, tolerance pinning, and fail-closed Quality Assurance ([QA](#glossary-qa)) governance
- [x] Technology-agnostic `spec.md` compliant with Rule `SK-5` (zero Rust struct/trait/module names, Cargo features, or third-party crate names in `spec.md`, with concrete symbols and TOML/JSON schemas isolated in `contracts/test-functions-and-wolfram-oracles.md`)
- [x] All mandatory sections, header metadata (`Author`, `Date`, `Version`), and linked glossary annexes completed
- [x] Main body free of em-dashes, prose semicolons, and banned filler phrases (`DOC-2`, `DOC-4`, `DOC-11`)

## Requirement completeness

- [x] Zero unresolved clarification markers remain
- [x] Every functional requirement (`FR-001` through `FR-011`) is testable and unambiguous
- [x] Measurable outcomes (`SC-001` through `SC-005`) define quantitative accuracy, coverage, throughput, and completeness thresholds
- [x] Edge cases (boundary poles such as Congress on Evolutionary Computation ([CEC](#glossary-cec)) `g08` at `x_1 = 0`, zero-reference relative error, empty `0`-D input slices, 1-D bounds lookup preservation, trailing engine stdout lines during golden regeneration, and tolerance drift detection) are covered
- [x] Scope is bounded to `math-test-functions` and `math-qa` within `math-audio` (2 crates, 12 tasks `<= 15`, compliant with Rule `SK-4`)

## Feature readiness

- [x] Verified against `all_of_sotf/.specify/memory/constitution.md` v1.0.0 and `math-audio/.specify/memory/constitution.md` v1.0.0 (Principles 1 through 4)
- [x] All six source-confirmed baseline gaps (`GAP-007-01` through `GAP-007-06`) mapped to red-to-green remediation tasks in `tasks.md`

---

## Annex A: Notes { #annex-a-notes }

`007-optim-benchmarks-wolfram-qa` documents the reverse-engineered baseline across the 126-function `math-test-functions` catalog and the 118-case `math-qa` Wolfram harness, and schedules red-to-green tasks to close arity/empty-vector `NaN` bugs, metadata and 1-D bounds drift, unconditional CLI dependencies, `qa-mathqa-smoke` tier omissions (`11` versus `116` cases), empty `allowance_sha256` pins, and cross-crate symbolic oracle gaps.

## Annex B: Glossary and acronyms { #annex-b-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-cec"></a>**CEC** | Congress on Evolutionary Computation. Standard constrained numerical optimization benchmark suite (`g04`..`g24`). | [Requirement completeness](#requirement-completeness) |
| <a id="glossary-qa"></a>**QA** | Quality Assurance. Automated cross-validation, coverage-ratchet, and result-record verification gates. | [Content quality](#content-quality) |
