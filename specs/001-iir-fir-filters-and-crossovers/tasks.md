# Tasks: `math-iir-fir` numerical hardening and hot-path optimization

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Input:** [spec.md](spec.md), [plan.md](plan.md), [contracts/iir-fir-numerical-and-realtime.md](contracts/iir-fir-numerical-and-realtime.md)

## Phase 1: Failing regression, property, parity, and zero-allocation tests (Red)

- [X] T001 Add failing finiteness and non-panic property tests in `crates/math-iir-fir/tests/property_tests.rs` covering `SvfFilter::new`/`update_params` (`sample_rate <= 2.0`, negative, `NaN`, `freq = NaN`, extreme/non-finite `gain_db`), `KautzSection::new` (`q = NaN`, invalid rate/pole/gain), `WarpedBiquad::new`/`update_params`, `BiquadBank::update_params`, `Lr4Crossover`/`Lr8Crossover::set_frequency` (`NaN` and `0.05 Hz` step), and `Fir::try_*` (`srate = Infinity`, non-finite custom taps and `kaiser_beta`) (`GAP-IIR-01`, `GAP-IIR-03`..`07`).
- [X] T002 Add failing non-finite sample recovery and denormal tests in `crates/math-iir-fir/tests/audit_regressions.rs` injecting `NaN` and `±Infinity` samples into `SvfFilter`, `BiquadBank`, `WarpedBiquad`, `KautzFilter`, `KautzCorrection` (both active and `bypass = true`), `Fir`, and `FirCrossover`, plus static `!Send`/`!Sync` and MXCSR/FPCR round-trip assertions for `ScopedFlushToZero` (`GAP-IIR-02`..`07`).
- [X] T003 Expand `crates/math-iir-fir/tests/prepared_processing.rs` (`stats_alloc`) to assert zero heap allocations across `SvfFilter::process_block`, `BiquadBank::process_interleaved_block`, `WarpedBiquad::process_block`, `KautzCorrection::process_block`, symmetric and asymmetric `Fir::process_block`, `Crossover`/`Lr4Crossover`/`Lr8Crossover`/`FirCrossover::process_frame`, and warmed `FirDesignContext` scratch buffers (`GAP-IIR-02`..`08`).
- [X] T004 Add cross-architecture Single Instruction, Multiple Data ([SIMD](#glossary-simd)) vs scalar parity tests in `crates/math-iir-fir/src/fir/tests.rs` and `src/iir/biquad/tests.rs` covering `f32` and `f64` symmetric and asymmetric `Fir::process_block`, `FirCrossover`, and `Biquad::process_block` across prime tap counts (`1, 3, 7, 31, 127, 128, 512, 1025`) and unaligned block lengths within `100 * T::epsilon()` (`GAP-IIR-06`, `GAP-IIR-07`).

## Phase 2: Production numerical correctness and hot-path fixes (Green)

- [X] T005 Harden `crates/math-iir-fir/src/svf.rs` (`SvfFilter::new`, `update_params`, `update_coefficients`, `process`, `process_block`) with finite sample-rate/frequency/Q/gain clamping (eliminating the `Float::clamp` panic), non-finite sample sanitization, block-level `ScopedFlushToZero`, and register-hoisted Topology-Preserving Transform ([TPT](#glossary-tpt)) State-Variable Filter ([SVF](#glossary-svf)) block loop (`GAP-IIR-01`, `GAP-IIR-02`).
- [X] T006 Harden `crates/math-iir-fir/src/iir/biquad_bank.rs` and `src/iir/biquad.rs` by sanitizing non-finite per-channel samples in `BiquadBank`, installing `ScopedFlushToZero` in `process_interleaved_block`, preserving sanitized metadata in `BiquadBank::update_params`, and hoisting constant AVX2 coefficient vectors above the 4-sample loop in `Biquad::process_block_df1_avx2` (`GAP-IIR-03`, `GAP-IIR-06`).
- [X] T007 Harden `crates/math-iir-fir/src/iir/kautz/kautz_section.rs`, `kautz_filter.rs`, and `correction.rs` with finite parameter guards in `KautzSection::new`, non-finite input sample sanitization across active and bypassed processing, block-level `ScopedFlushToZero`, and `unwrap`-free `f64` response conversions (`GAP-IIR-04`, `GAP-IIR-08`).
- [X] T008 Optimize and harden `crates/math-iir-fir/src/iir/warped_biquad.rs` and `warped_biquad/canonical.rs` by storing sanitized prototype metadata, sanitizing non-finite input samples, installing `ScopedFlushToZero` in `process_block`, and replacing the four per-sample auxiliary `allpass_step` calls with lazy 2x2 state inversion on `update_params` and serialization (`GAP-IIR-05`, `GAP-IIR-08`).
- [X] T009 Harden and vectorize `crates/math-iir-fir/src/fir/check.rs` and `src/fir.rs` by rejecting infinite sample rates and non-finite taps/`kaiser_beta`, sanitizing non-finite input samples, implementing linearized `scratch` + `coeffs_rev` block convolution in `process_block_general`, and adding `f32`/`f64` AVX2 and NEON block kernels with scalar fallbacks (`GAP-IIR-06`).
- [X] T010 Optimize and harden `crates/math-iir-fir/src/fir_crossover.rs`, `lr4_crossover.rs`, `lr8_crossover.rs`, `fir_design/context.rs`, `iir/peq.rs`, and `traits.rs` by backing `FirCrossover` with symmetric-folded `Fir<T>` convolution, using `Biquad::reset()` and `std::mem::swap` in `Lr4`/`Lr8` crossovers with finite `0.001 Hz`-deadband `set_frequency`, reusing `FirDesignContext` internal vectors without per-call allocations, and removing production `.unwrap()` calls (`GAP-IIR-07`, `GAP-IIR-08`).

## Phase 3: Oracle cross-validation, benchmarks, and guardrail ratification

- [X] T011 Run `just qa-iir-fir`, the `+avx2,+fma` / `+avx2,-fma` / `-avx2,-fma` SIMD parity matrix, `python3 qa/fir-negative-controls/run.py`, and all `math-qa` Wolfram tests (`wolfram_biquad_response`, `wolfram_shelf_q`, `wolfram_filters_edge_cases`, `wolfram_svf_response`, `wolfram_warped_guard`, `wolfram_kautz_correction`, `wolfram_kirkeby_window`, `wolfram_iir_kirkeby_overflow`, `wolfram_iir_phase_dc_interp`, `wolfram_iir_phase_smooth_degeneracy`, `wolfram_peq_loudness_gain`).
- [X] T012 Run Criterion benchmarks (`biquad_bench`, `audit_hot_paths`, `response_bench`, `fir_design_bench`) to verify hot-path speedups. Baseline ratified in 7bfff42 (guardrails/panic-baseline.json). The `unwrap_used`/`expect_used`/`indexing_slicing` counts are taken from `guardrails/panic-baseline.json` as the single source. Verify `python3 scripts/release/check_speckit.py` passes from the superproject root.

## Requirement traceability { #requirement-traceability }

Gap(s) are derived by matching each requirement in [spec.md](spec.md) section 3 to the baseline gaps in spec.md section 5, and Task(s) are derived from the `GAP-IIR-*` citations on the task lines above. Phase 3 tasks T011 and T012 verify the measurable outcomes listed in their rows: T011 runs the oracle, parity, allocation, and quality-assurance gates, and T012 runs the benchmarks and panic-baseline ratification.

| Requirement | Gap(s) | Task(s) |
| :--- | :--- | :--- |
| FR-001 | baseline-compliant (no gap) | — (verified by T011) |
| FR-002 | baseline-compliant (no gap) | — (verified by T011) |
| FR-003 | GAP-IIR-01, GAP-IIR-03, GAP-IIR-04, GAP-IIR-05, GAP-IIR-06, GAP-IIR-07 | T001, T005, T006, T007, T008, T009, T010 |
| FR-004 | GAP-IIR-02, GAP-IIR-03, GAP-IIR-04, GAP-IIR-05, GAP-IIR-06, GAP-IIR-07 | T002, T005, T006, T007, T008, T009, T010 |
| FR-005 | GAP-IIR-02, GAP-IIR-03, GAP-IIR-04, GAP-IIR-05 | T002, T003, T005, T006, T007, T008 |
| FR-006 | GAP-IIR-05 | T001, T002, T008 |
| FR-007 | GAP-IIR-04 | T001, T002, T007 |
| FR-008 | GAP-IIR-01, GAP-IIR-02 | T001, T002, T005 |
| FR-009 | GAP-IIR-06 | T001, T009 |
| FR-010 | GAP-IIR-06, GAP-IIR-07 | T004, T006, T009, T010 |
| FR-011 | GAP-IIR-08 | T003, T010 |
| FR-012 | GAP-IIR-07 | T001, T003, T004, T010 |
| FR-013 | baseline-compliant (no gap) | — (verified by T011) |
| FR-014 | GAP-IIR-08 | T010 |
| SC-001 | GAP-IIR-01, GAP-IIR-02, GAP-IIR-04, GAP-IIR-05 | T005, T007, T008 (verified by T011) |
| SC-002 | GAP-IIR-08 | T010 (verified by T011) |
| SC-003 | GAP-IIR-02, GAP-IIR-03, GAP-IIR-04, GAP-IIR-05, GAP-IIR-06, GAP-IIR-07, GAP-IIR-08 | T003, T005, T006, T007, T008, T009, T010 (verified by T011) |
| SC-004 | GAP-IIR-06, GAP-IIR-07 | T004, T009, T010 (verified by T011) |
| SC-005 | GAP-IIR-07 | T010 (verified by T011) |
| SC-006 | GAP-IIR-01, GAP-IIR-02, GAP-IIR-03, GAP-IIR-04, GAP-IIR-05, GAP-IIR-06, GAP-IIR-07 | T001, T002, T005, T006, T007, T008, T009, T010 (verified by T011) |
| SC-007 | baseline-compliant (no gap) | — (verified by T011) |
| SC-008 | GAP-IIR-08 | T007, T008, T010 (verified by T012) |

---

## Annex A: Sizing compliance { #annex-a-sizing }

Total tasks: `12` (within the Tier 1 `math-audio` constitutional maximum of `15` tasks and scoped to `1` crate, `math-iir-fir`).

## Annex B: Glossary and acronyms { #annex-b-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-simd"></a>**SIMD** | Single Instruction, Multiple Data. Runtime-dispatched vector kernels (`AVX2`/`FMA`, `NEON`) verified against scalar fallbacks. | [Phase 1](#phase-1-failing-regression-property-parity-and-zero-allocation-tests-red) |
| <a id="glossary-svf"></a>**SVF** | State-Variable Filter. Zero-delay feedback filter implementation in `crates/math-iir-fir/src/svf.rs`. | [Phase 2](#phase-2-production-numerical-correctness-and-hot-path-fixes-green) |
| <a id="glossary-tpt"></a>**TPT** | Topology-Preserving Transform. Bilinear trapezoidal integrator discretization used by `SvfFilter`. | [Phase 2](#phase-2-production-numerical-correctness-and-hot-path-fixes-green) |
