# Tasks: `math-rir` acoustic correctness, numerical guards, and workspace performance

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Input:** [spec.md](spec.md), [plan.md](plan.md), [contracts/rir-ssir-and-iso3382.md](contracts/rir-ssir-and-iso3382.md)

## Phase 1: Red-phase failing regression, edge-case, and allocation tests

- [X] T001 Add failing non-finite sample-rate (`NaN`, `+inf`, `-inf`, `0.0`, `-48_000.0`) and non-finite waveform (`NaN`, `+inf`, `-inf` at direct peak and late tail) regression tests in `crates/math-rir/tests/audit_regressions.rs` covering `analyze_iso3382`, `schroeder_curve`, `early_reflection_table`, `analyze_t60_octaves`, `analyze_rir`, and `analyze_srir` (`RIR-G1`, `RIR-G3`).
- [X] T002 Add failing Nyquist and non-finite center-frequency regression tests in `crates/math-rir/tests/audit_regressions.rs` verifying that `analyze_iso3382_bands` and `compute_adaptive_t20_td_octaves` drop `f64::NAN` and above-Nyquist centers, and that `bandpass` and `reflection_bandpass` never leak unfiltered broadband signal when band edges exceed Nyquist (`RIR-G2`).
- [X] T003 Add failing Spatial Segmentation of Impulse Response ([SSIR](#glossary-ssir)) config-extremes and B-format tests in `crates/math-rir/tests/rir_core.rs` covering negative, `NaN`, and `+inf` millisecond fields in `SsirConfig`, sub-1 Hz sample rates, and `NaN` samples in B-format `X`, `Y`, `Z` channels (`RIR-G3`).
- [X] T004 Extend `crates/math-rir/tests/workspace_allocations.rs` with failing `stats_alloc` assertions requiring zero heap allocations on warm `analyze_iso3382_with_workspace` and warm `early_reflection_table_with_workspace` calls at 480,000 samples (`RIR-G4`, `RIR-G5`).

## Phase 2: Production correctness, allocation, parallelism, and panic-hygiene fixes

- [X] T005 Implement unified finite-input and finite-rate validation across `crates/math-rir/src/metrics/iso3382_metrics.rs`, `crates/math-rir/src/metrics/decay_curve.rs`, `crates/math-rir/src/report/reflection_table.rs`, `crates/math-rir/src/report/t60_batch.rs`, `crates/math-rir/src/config.rs`, and `crates/math-rir/src/lib/analyze.rs`, fixing `ms_to_samples` saturation and sub-1 Hz mixing-time scaling (`RIR-G1`, `RIR-G3`).
- [X] T006 Harden Nyquist and `NaN` band-frequency filtering in `crates/math-rir/src/bands.rs`, `crates/math-rir/src/metrics/iso3382_metrics.rs`, and `crates/math-rir/src/report/reflection_table.rs` so non-finite centers are excluded and above-Nyquist `order > 0` bandpass requests output zeroed buffers rather than unfiltered broadband input (`RIR-G2`).
- [X] T007 Replace allocating `log10` direct-sound detection with a zero-allocation streaming linear-threshold plateau scan in `crates/math-rir/src/detection/misc.rs`, switch `median_of` to $O(W)$ `select_nth_unstable_by`, and remove per-reflection `Vec<f64>` allocation in `crates/math-rir/src/segmentation.rs` (`RIR-G4`).
- [X] T008 Wire `early_reflection_table_with_workspace` in `crates/math-rir/src/report/reflection_table.rs` through reusable `BandpassWorkspace` buffers and sliding boxcar accumulation, parallelize `compute_adaptive_t20_td_octaves` over a worker-bounded `BandAnalysisContext` pool in `crates/math-rir/src/metrics/iso3382_metrics.rs`, and reuse `FiltfiltWorkspace<f64>` across bands in `crates/math-rir/src/sti_direct.rs` (`RIR-G5`).
- [X] T009 Eliminate remaining production `.unwrap()` and `.expect()` sites in `crates/math-rir/src/segmentation.rs`, `crates/math-rir/src/continuous_krr.rs`, and `crates/math-rir/src/modal_lscf.rs`, and synchronize dependency and module documentation in `crates/README.md` and `crates/math-rir/AGENTS.md` (`RIR-G6`, `RIR-G7`).

## Phase 3: Wolfram QA, benchmark, coverage, and panic-ratchet verification

- [X] T010 Execute all eight `math-rir` Wolfram oracle cross-validation tests (`wolfram_schroeder_t60`, `wolfram_comb_first_dip`, `wolfram_comb_ripple`, `wolfram_bands_edge`, `wolfram_sti`, `wolfram_rir_sti_direct`, `wolfram_rir_multi_slope`, `wolfram_rir_ssir_edge_cases`) and `qa_contract` in `crates/math-qa` to verify zero numerical regression against golden limits (`SC-001`).
- [X] T011 Run `cargo test -p math-rir --test workspace_allocations --release` and `cargo bench -p math-rir --bench iso3382 -- --quick` to verify zero-allocation warm workspace passes and multi-band throughput gains (`SC-002`, `SC-003`).
- [X] T012 Run `just qa-rir` (formatting, strict Clippy, unit/integration/doc tests, and $\ge 94\%$ line-coverage ratchet) and update `guardrails/panic-baseline.json` to lock reduced `unwrap_used`, `expect_used`, and `indexing_slicing` counts for `math-rir`, with `guardrails/panic-baseline.json` as the single source for those counts (`SC-004`, `SC-005`). Baseline ratified in 7bfff42 (guardrails/panic-baseline.json).

## Requirement traceability { #requirement-traceability }

Gap(s) are derived by semantically matching each FR/SC text in spec.md section 3/4 to the baseline gap clusters in spec.md section 5 (subdivided as `RIR-G1` through `RIR-G7` in plan.md). Task(s) are derived from the `RIR-G*` citations already present on each task line above (a task covers the FRs of the gaps it cites); Phase 3 tasks T010-T012 verify SCs and are mapped to the SCs they plausibly verify (T010 also verifies otherwise baseline-compliant FRs via its oracle cases).

| Requirement | Gap(s) | Task(s) |
| :--- | :--- | :--- |
| FR-001 | RIR-G1, RIR-G3 | T001, T003, T005 |
| FR-002 | RIR-G4 | T004, T007 |
| FR-003 | RIR-G3, RIR-G4, RIR-G6 | T003, T005, T007, T009 |
| FR-004 | RIR-G3 | T001, T003, T005 |
| FR-005 | RIR-G1 | T001, T005 |
| FR-006 | RIR-G1, RIR-G2, RIR-G5 | T001, T002, T005, T006, T008 |
| FR-007 | RIR-G2 | T002, T006 |
| FR-008 | baseline-compliant (no gap) | T010 |
| FR-009 | RIR-G5 | T008 |
| FR-010 | RIR-G2, RIR-G3, RIR-G5 | T001, T002, T004, T005, T006, T008 |
| FR-011 | RIR-G6, RIR-G7 | T009 |
| FR-012 | RIR-G4, RIR-G5 | T004, T007, T008, T011 |
| FR-013 | RIR-G6 | T009, T012 |
| SC-001 | baseline-compliant (no gap) | T010 |
| SC-002 | RIR-G4, RIR-G5 | T004, T007, T008, T011 |
| SC-003 | RIR-G5 | T008, T011 |
| SC-004 | RIR-G1, RIR-G2, RIR-G3 | T001, T002, T003, T005, T006, T012 |
| SC-005 | RIR-G6, RIR-G7 | T009, T012 |

---

## Annex A: Sizing compliance { #annex-a-sizing }

* **Modified crates:** 1 (`math-rir`, plus documentation line in `crates/README.md` and ratchet count in `guardrails/panic-baseline.json`), satisfying the Tier 1 limit of at most 3 crates.
* **Total tasks:** 12 (`T001` through `T012`), satisfying the Tier 1 Rule `SK-4` ceiling of at most 15 tasks and ordering red-phase tests (`T001` through `T004`) strictly before production changes (`T005` through `T009`).

## Annex B: Glossary and acronyms { #annex-b-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-ssir"></a>**SSIR** | Spatial Segmentation of Impulse Response. Early-reflection detection and variable-length event segmentation method in `math-rir`. | [Phase 1](#phase-1-red-phase-failing-regression-edge-case-and-allocation-tests) |
