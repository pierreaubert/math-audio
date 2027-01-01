# Tasks: `math-analog` numerical hardening and solver optimization

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Input:** [spec.md](spec.md), [plan.md](plan.md), [contracts/analog-models-and-realtime.md](contracts/analog-models-and-realtime.md)

## Phase 1: Failing regression, property, partition, and zero-allocation tests (Red)

- [X] T001 Add failing non-finite sample recovery and parameter-bound tests in `crates/math-analog/tests/nonlinear_models.rs` injecting `NaN` and `±Infinity` samples and infinite/negative component parameters into `DkCircuit` (`process_sample`, `rc_shunt_nonlinear`), `WdfDiodeClipper` and `Wdf*` ports, `StatefulAdaaDiodeClipper`, `HalfBand2x`, `Oversampler4x`, and `DryDelayAligner::HalfSample` (`GAP-ANA-01`, `GAP-ANA-02`).
- [X] T002 Expand `crates/math-analog/tests/realtime.rs` (`stats_alloc`) to assert zero heap allocations when calling `HammersteinModel::set_pre_filter`, `set_defects`, and `TapeModel::set_tape_eq_curve` on already-prepared processors, and add Nyquist-boundary (`frequency_hz == nyquist`) and `NaN` `HammersteinPreFilter` rejection tests in `crates/math-analog/src/hammerstein/tests.rs` (`GAP-ANA-03`, `GAP-ANA-08`).
- [X] T003 Add failing callback-partition automation tests in `crates/math-analog/tests/contracts.rs` covering `StaticColorModel` (`TanhStyle`, `SoftClipStyle`, `HardClipStyle`) and `HammersteinModel` across all three `AntiAliasing` modes (`Off`, `Adaa1`, `Adaa2`) when block boundaries straddle smoother settling (`GAP-ANA-04`).
- [X] T004 Add failing edge-case and solver-budget tests in `crates/math-analog/tests/stateful_effects.rs` and `tests/analysis.rs` covering infinite bounds/`NaN` queries in `HermiteAdaaTable`, infinite rate/duration and ragged harmonic vectors in `SynchronizedSweep` / `harmonics_to_monomial_branches`, `±Infinity` inputs to `PowerSupplySag` and `SlewRateLimiter`, `DiodeClipperModel` transient iteration count (`<= 6` avg), and `+36 dB` driven `TriodeStageModel` zero-fallback Lookup Table ([LUT](#glossary-lut)) coverage (`GAP-ANA-06`, `GAP-ANA-07`).

## Phase 2: Production numerical correctness and hot-path fixes (Green)

- [X] T005 Harden `crates/math-analog/src/dk.rs` (`DkCircuit::process_sample`, `rc_shunt_nonlinear`, `solve_small_linear`) by sanitizing non-finite `u` to `0.0`, guarding `max_res` and `solve_small_linear` against `NaN` residuals/pivots so `self.state` and `self.v_last` stay finite, and clamping `r_ohm`, `c_farad`, and `sample_rate` to finite positive intervals (`GAP-ANA-01`).
- [X] T006 Harden `crates/math-analog/src/wdf.rs`, `src/stateful_adaa.rs`, `src/oversample.rs`, and `src/hermite_lut.rs` (`DryDelayAligner`) by enforcing finite component bounds in constructors/setters and sanitizing non-finite sample inputs, nonlinear closure outputs, and recursive wave/capacitor/allpass intermediates (`GAP-ANA-02`).
- [X] T007 Eliminate post-`prepare` heap allocations and fix parameter bounds in `crates/math-analog/src/hammerstein/hammerstein_model.rs`, `hammerstein_pre_filter.rs`, `stateful.rs`, `console_preamp.rs`, `diode_clipper.rs`, `triode_stage.rs`, and `tonestack/tone_stack_model.rs` by pre-allocating per-channel pre-filter and defect delay slots during `prepare()`, updating them in place without resetting active smoothers, and enforcing strict `0 < frequency_hz < nyquist` (`GAP-ANA-03`, `GAP-ANA-08`).
- [X] T008 Fix `AntiAliasing::Off` partition independence in `crates/math-analog/src/static_color.rs` and `src/process.rs` (unifying `f32` curve evaluation and exact post-snap smoother settling between `process_frame` and `process_off_batch`) and install `ScopedFlushToZero::new()` Flush-to-Zero ([FTZ](#glossary-ftz)) guards at entry of all nine `AnalogProcessor::process_interleaved` implementations (`GAP-ANA-04`, `GAP-ANA-05`).
- [X] T009 Accelerate `crates/math-analog/src/diode_clipper.rs` (`ClipperChannelState::solve_node` sign-restricted bracketing and logarithmic Shockley `asinh` warm-start) and `crates/math-analog/src/triode_stage.rs` (closed-form negative-grid cutoff rail plus extended positive-grid Hermite LUT covering `[-1024, +1024] V` in `O(1)`) (`GAP-ANA-06`).
- [X] T010 Harden `crates/math-analog/src/hermite_lut.rs` (`HermiteAdaaTable::build` finiteness and `eval*` `NaN` guards), `src/swept_sine.rs` (`SynchronizedSweep::new` finiteness/sample-cap assertions and `harmonics_to_monomial_branches` min-length guard), `src/effects.rs` (`!is_finite()` checks in `PowerSupplySag` and `SlewRateLimiter`), and replace `.expect(...)` in `src/analysis/measure.rs:203` (`GAP-ANA-07`, `GAP-ANA-08`).

## Phase 3: Oracle cross-validation, benchmarks, and guardrail ratification

- [X] T011 Run `just qa-analog` (including `--features fitting`, `78%` line-coverage ratchet, and all six report examples) plus all `math-qa` Wolfram tests (`wolfram_analog_circuits`, `wolfram_analog_distortion`, `wolfram_analog_effects_edge`, `wolfram_analog_faraday_core`, `wolfram_analog_hammerstein_ad2`, `wolfram_analog_harmonics_ad2`, `wolfram_analog_hermite_adaa2`, `wolfram_analog_hermite_extreme`, `wolfram_analog_jiles_atherton`, `wolfram_analog_window_chirp`, `wolfram_halfband_response`, `wolfram_synchronized_sweep`).
- [X] T012 Run `cargo test -p math-analog --test performance --release` and `cargo bench -p math-analog --bench harmonics -- --quick` to record `DiodeClipperModel` and `TriodeStageModel` callback speedups, ratify `math-analog` guardrail counts against `guardrails/panic-baseline.json` as the single source. Baseline ratified in 7bfff42 (guardrails/panic-baseline.json). Verify `python3 scripts/release/check_speckit.py` passes from the superproject root.

---

## Requirement traceability { #requirement-traceability }

Gap(s) are derived by semantically matching each requirement in spec.md section 3 to the baseline gaps in spec.md section 5; Task(s) are derived from the GAP citations on each task line above (a task covers the requirements of the gaps it cites). Phase 3 tasks T011 and T012 verify success criteria directly (T010 is a Phase 2 fix task in this spec): T011 verifies SC-001 and SC-007, and T012 verifies SC-005, SC-006, and SC-008.

| Requirement | Gap(s) | Task(s) |
| :--- | :--- | :--- |
| FR-001 | baseline-compliant (no gap) | — (no gap-driven task; T011 verifies the `fitting` build) |
| FR-002 | baseline-compliant (no gap) | — (no gap-driven task) |
| FR-003 | baseline-compliant (no gap) | — (no gap-driven task) |
| FR-004 | `GAP-ANA-03`, `GAP-ANA-05`, `GAP-ANA-08` | T002, T007, T008, T010 |
| FR-005 | `GAP-ANA-04` | T003, T008 |
| FR-006 | `GAP-ANA-03`, `GAP-ANA-06`, `GAP-ANA-08` | T002, T004, T007, T009, T010 |
| FR-007 | `GAP-ANA-01`, `GAP-ANA-02`, `GAP-ANA-07` | T001, T004, T005, T006, T010 |
| FR-008 | `GAP-ANA-01`, `GAP-ANA-06` | T001, T004, T005, T009 |
| FR-009 | `GAP-ANA-07` | T004, T010 |
| FR-010 | `GAP-ANA-08` | T002, T007, T010 |
| FR-011 | `GAP-ANA-07` | T004, T010 |
| FR-012 | baseline-compliant (no gap) | — (no gap-driven task) |
| SC-001 | `GAP-ANA-01`, `GAP-ANA-06`, `GAP-ANA-07` | T001, T004, T005, T009, T010, T011 |
| SC-002 | `GAP-ANA-03`, `GAP-ANA-08` | T002, T007, T010 |
| SC-003 | `GAP-ANA-04` | T003, T008 |
| SC-004 | `GAP-ANA-01`, `GAP-ANA-02`, `GAP-ANA-07` | T001, T004, T005, T006, T010 |
| SC-005 | `GAP-ANA-06` | T004, T009, T012 |
| SC-006 | `GAP-ANA-04` | T003, T008, T012 |
| SC-007 | baseline-compliant (no gap) | T011 |
| SC-008 | `GAP-ANA-08` | T002, T007, T010, T012 |

---

## Annex A: Sizing compliance { #annex-a-sizing }

Total tasks: `12` (within the Tier 1 `math-audio` constitutional maximum of `15` tasks and scoped to `1` crate, `math-analog`).

## Annex B: Glossary and acronyms { #annex-b-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-ftz"></a>**FTZ** | Flush-to-Zero. Thread-local CPU floating-point mode flushing subnormal values to zero (`ScopedFlushToZero`). | [Phase 2](#phase-2-production-numerical-correctness-and-hot-path-fixes-green) |
| <a id="glossary-lut"></a>**LUT** | Lookup Table. Precomputed cubic Hermite spline table in `hermite_lut.rs` and `triode_stage.rs`. | [Phase 1](#phase-1-failing-regression-property-partition-and-zero-allocation-tests-red) |
