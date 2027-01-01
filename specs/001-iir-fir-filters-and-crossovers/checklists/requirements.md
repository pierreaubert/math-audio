# Specification quality checklist: `001-iir-fir-filters-and-crossovers`

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Purpose:** Validate Tier 1 `math-iir-fir` specification completeness, numerical rigor, real-time safety coverage, and writing-rule compliance
* **Feature:** [spec.md](../spec.md)

## Content quality and Rule SK-5 separation

- [x] Focused on mathematical transfer functions, numerical stability, real-time determinism, and user-observable filter behavior
- [x] Technology-agnostic `spec.md` compliant with Rule `SK-5` (zero Rust type/module/trait identifiers, Cargo feature flags, or CPU intrinsic names in `spec.md`, with all Rust signatures and intrinsics isolated in [iir-fir-numerical-and-realtime.md](../contracts/iir-fir-numerical-and-realtime.md))
- [x] All mandatory sections, headers (`Author`, `Date`, `Version`), sentence-case topic headings, and linked glossary annexes completed
- [x] Zero main-body em-dashes, prose semicolons, or banned filler phrases (`audit_doc.py` exit code `0`)

## Requirement completeness and numerical precision

- [x] Zero `[NEEDS CLARIFICATION]` or unreplaced template placeholders remain
- [x] Every functional and performance requirement (`FR-001` through `FR-014`) is testable and unambiguous
- [x] Measurable outcomes (`SC-001` through `SC-008`) specify exact quantitative tolerances (`1e-9` to `1e-3` Wolfram oracle bounds, `100 * epsilon` vector-scalar parity, `0` steady-state allocations, `>= 80%` line coverage)
- [x] Edge cases cover degenerate/non-finite parameters, DC/Nyquist endpoint cancellation, `+1000 dB` Kirkeby overflow clamping, unsorted/duplicate/non-finite phase grids, bypassed modal bank sample spikes, and `!Send`/`!Sync` thread-local Flush-to-Zero ([FTZ](#glossary-ftz)) guards

## Discovered gap traceability and red-to-green readiness

- [x] All eight baseline correctness and performance gaps (`GAP-IIR-01` through `GAP-IIR-08`) discovered during source audit are documented behaviorally in `spec.md` and mapped to exact file paths, line ranges, and symbols in `contracts/iir-fir-numerical-and-realtime.md`
- [x] `plan.md` includes `## 2. Constitution check` auditing Tier 0 Principles `1` through `5`, `math-audio` Principles `1` through `4`, and Rules `MA-1` through `MA-4`
- [x] `tasks.md` contains `12` tasks (`<= 15` limit) ordered strictly red-to-green (Phase 1 failing tests `T001`..`T004` before Phase 2 fixes `T005`..`T010` and Phase 3 verification `T011`..`T012`)

---

## Annex A: Notes { #annex-a-notes }

No Rust source, test, benchmark, `Cargo.toml`, `AGENTS.md`, or `.specify/*` file was modified during this reverse-engineering specification pass. Implementation landed after the specification pass; all tasks in tasks.md are checked (updated 2027-01-01).

## Annex B: Glossary and acronyms { #annex-b-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-ftz"></a>**FTZ** | Flush-to-Zero. Thread-local CPU floating-point mode flushing subnormals to zero (`ScopedFlushToZero`, Rule `MA-2`). | [Requirement completeness](#requirement-completeness-and-numerical-precision) |
