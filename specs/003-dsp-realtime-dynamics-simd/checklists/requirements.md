# Requirements quality checklist: `003-dsp-realtime-dynamics-simd`

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Specification:** [../spec.md](../spec.md)
* **Plan:** [../plan.md](../plan.md)
* **Tasks:** [../tasks.md](../tasks.md)

## 1. Specification completeness and technology agnosticism { #spec-quality }

- [x] **CHK-001 (Technology-agnostic prose, Rule SK-5):** `spec.md` defines mathematical equations, IEEE 754 binary32/binary64 precision domains, vector-vs-scalar tolerances, thread-local floating-point register affinity, and zero-allocation invariants without naming Rust types, modules, traits, Cargo features, or CPU intrinsics.
- [x] **CHK-002 (Prioritized testable user stories):** Section 2 of `spec.md` contains four prioritized stories (`P1` and `P2`) with explicit independent test procedures, expected outcomes, and five edge-case boundary conditions.
- [x] **CHK-003 (Traceable functional requirements):** `FR-001` through `FR-010` map 1-to-1 to concrete public contracts and remediation items in `contracts/dsp-realtime-simd-and-dynamics.md`.
- [x] **CHK-004 (Quantitative measurable outcomes):** `SC-001` through `SC-005` specify exact numeric thresholds (`0` steady-state allocations, `18` fuzzed kernels over `0..=4097` frames, pinned symbolic oracle error bounds from $10^{-6}$ to $0.05\text{ s}$, `1`-sample non-finite recovery, and $\ge 82\%$ line coverage).

## 2. Constitutional and numerical governance { #constitutional-quality }

- [x] **CHK-005 (Layer 1 isolation, Principle 1):** `plan.md` verifies `math-dsp` depends only on `math-iir-fir` within `math-audio` and introduces zero upward dependencies.
- [x] **CHK-006 (Finite parameter validation and recovery, Principle 2 & Rule MA-1):** `GAP-003-01`, `GAP-003-02`, `GAP-003-03`, `GAP-003-04`, and `GAP-003-07` document every unguarded `NaN`/`±Inf` parameter and sample path across `EnvelopeFollower`, `Smoother`, `LinearSmoother`, `LogSmoother`, Antiderivative Anti-Aliasing ([ADAA](#glossary-adaa)), `DynamicsCore`, Feedback Delay Network ([FDN](#glossary-fdn)), `fast_math`, and `signals`.
- [x] **CHK-007 (Thread-affine Flush-to-Zero ([FTZ](#glossary-ftz)) guard, Rule MA-2):** `ScopedFtz` `!Send` and `!Sync` enforcement via `PhantomData<*mut ()>` and `compile_fail` doctests is verified and locked by an explicit unit test task (`T001`).
- [x] **CHK-008 (Scalar-vs-Single Instruction, Multiple Data ([SIMD](#glossary-simd)) parity, Principle 3 & Rule MA-3):** `GAP-003-05` identifies all `6` missing `simd-fuzzer` kernels, missing unaligned tail tests in `simd/analog.rs`, missing `x86_64` FMA dispatch, and missing `aarch64` NEON kernels, with `T003`, `T008`, and `T010` closing them across the `x86-64-v2` and `AVX2`/`FMA` matrix.
- [x] **CHK-009 (Zero callback allocations and panics, Tier 0 Principle 2 & Rule T0-3):** `GAP-003-03` (`DynamicsCore::reset` heap allocation) and `GAP-003-06` (release-build slice mismatch panics) are flagged honestly in `plan.md` and scheduled in red-to-green order.
- [x] **CHK-010 (Sizing and red-to-green task ordering, Rule SK-4 & Tier 0 Principle 5):** `tasks.md` contains `12` unchecked tasks (`<= 15` cap), touches `1` crate (`<= 3` cap), and orders failing tests (`T001` to `T004`) ahead of production fixes (`T005` to `T009`) and QA gates (`T010` to `T012`).

---

## Annex A: Notes { #annex-a-notes }

* All public signatures in `math-dsp` remain backward-compatible during `GAP-003-01`..`GAP-003-07` remediation, so downstream `sotf-daw`, `autoeq`, `sotf-capture`, and `sotf` call sites require no cross-submodule Tier 0 contract migration.
* Every Markdown artifact in `specs/003-dsp-realtime-dynamics-simd/` passes `audit_doc.py` with `0` errors and `check_speckit.py` validation.

## Annex B: Glossary and acronyms { #annex-b-glossary }

| Term | Expansion and definition |
| :--- | :--- |
| <a id="glossary-adaa"></a>**ADAA** | Antiderivative Anti-Aliasing. Continuous-time analytical waveshaping anti-aliasing processor. |
| <a id="glossary-fdn"></a>**FDN** | Feedback Delay Network. Unitary multi-delay artificial reverberation processor. |
| <a id="glossary-ftz"></a>**FTZ** | Flush-to-Zero. Thread-local CPU floating-point mode flushing subnormal values to zero. |
| <a id="glossary-simd"></a>**SIMD** | Single Instruction, Multiple Data. Vectorized CPU instruction execution with scalar fallback parity. |
