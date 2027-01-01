# Specification quality checklist: `002-iir-fir-analog-coloration`

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Purpose:** Validate Tier 1 `math-analog` specification completeness, physical-solver numerical rigor, real-time callback safety, and writing-rule compliance
* **Feature:** [spec.md](../spec.md)

## Content quality and Rule SK-5 separation

- [x] Focused on nonlinear signal-model equations, physical KCL/flux invariants, real-time callback determinism, and honest stylized-versus-fitted provenance
- [x] Technology-agnostic `spec.md` compliant with Rule `SK-5` (zero Rust struct/enum/trait identifiers, Cargo feature names, or CPU intrinsic names in `spec.md`, with all Rust signatures isolated in [analog-models-and-realtime.md](../contracts/analog-models-and-realtime.md))
- [x] All mandatory sections, headers (`Author`, `Date`, `Version`), sentence-case topic headings, and linked glossary annexes completed
- [x] Zero main-body em-dashes, prose semicolons, or banned filler phrases (`audit_doc.py` exit code `0`)

## Requirement completeness and numerical precision

- [x] Zero `[NEEDS CLARIFICATION]` or unreplaced template placeholders remain
- [x] Every functional and performance requirement (`FR-001` through `FR-012`) is testable and unambiguous across all nine model families, six physical/oversampling engines, and offline analysis/fitting workflows
- [x] Measurable outcomes (`SC-001` through `SC-008`) bind concrete quantitative gates (`1e-10 V` diode KCL, `0.02 V` Koren triode, `1e-9` Faraday core, `1e-6`..`1e-4` Antiderivative Antialiasing ([ADAA](#glossary-adaa)) and hysteresis goldens, `0` steady-state allocations, `<= 25%` real-time callback CPU budget, `>= 78%` line coverage)
- [x] Edge cases cover ADAA close-sample Gauss-Legendre switching, `1e200` LUT boundary straddling, Newton rounding-floor stalls, `0.0.max(NaN)` fake solver convergence, quiescent asymmetry envelope subtraction, and unprepared/oversized buffer refusal

## Discovered gap traceability and red-to-green readiness

- [x] All eight baseline correctness and performance gaps (`GAP-ANA-01` through `GAP-ANA-08`) discovered during source audit are summarized in domain terms in `spec.md` and mapped to exact file paths, line ranges, and symbols in `contracts/analog-models-and-realtime.md`
- [x] `plan.md` includes `## 2. Constitution check` auditing Tier 0 Principles `1` through `5`, `math-audio` Principles `1` through `4`, and Rules `MA-1` through `MA-4`
- [x] `tasks.md` contains `12` tasks (`<= 15` limit) ordered strictly red-to-green (Phase 1 failing tests `T001`..`T004` before Phase 2 fixes `T005`..`T010` and Phase 3 verification `T011`..`T012`)

---

## Annex A: Notes { #annex-a-notes }

No Rust source, test, benchmark, `Cargo.toml`, `AGENTS.md`, or `.specify/*` file was modified during this reverse-engineering specification pass. Implementation landed after the specification pass; all tasks in tasks.md are checked (updated 2027-01-01).

## Annex B: Glossary and acronyms { #annex-b-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-adaa"></a>**ADAA** | Antiderivative Antialiasing. Continuous-time antiderivative evaluation reducing memoryless and implicit waveshaping aliasing. | [Requirement completeness](#requirement-completeness-and-numerical-precision) |
