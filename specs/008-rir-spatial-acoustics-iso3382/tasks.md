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
- [X] T012 Run `just qa-rir` (formatting, strict Clippy, unit/integration/doc tests, and $\ge 94\%$ line-coverage ratchet) and update `guardrails/panic-baseline.json` to lock reduced `unwrap_used` (0), `expect_used` (0), and `indexing_slicing` (493) counts for `math-rir` (`SC-004`, `SC-005`).

---

## Annex A: Sizing compliance { #annex-a-sizing }

* **Modified crates:** 1 (`math-rir`, plus documentation line in `crates/README.md` and ratchet count in `guardrails/panic-baseline.json`), satisfying the Tier 1 limit of at most 3 crates.
* **Total tasks:** 12 (`T001` through `T012`), satisfying the Tier 1 Rule `SK-4` ceiling of at most 15 tasks and ordering red-phase tests (`T001` through `T004`) strictly before production changes (`T005` through `T009`).

## Annex B: Glossary and acronyms { #annex-b-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-ssir"></a>**SSIR** | Spatial Segmentation of Impulse Response. Early-reflection detection and variable-length event segmentation method in `math-rir`. | [Phase 1](#phase-1-red-phase-failing-regression-edge-case-and-allocation-tests) |
