# Tasks: Differentiable audio DSP hardening and zero-allocation adjoints

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Input:** [spec.md](spec.md), [plan.md](plan.md), [contracts/autodiff-adjoints-and-zero-alloc.md](contracts/autodiff-adjoints-and-zero-alloc.md)

## Phase 1: Red-phase failing regression, Jacobian, SIMD-parity, and allocation tests { #phase-1 }

- [X] T001 Add failing Rule `MA-1` non-finite and invalid-domain regression tests for `Biquad`, `ParallelBiquad` (`GAP-006-01`), `Delay::with_alias_decay_db`, `ParallelDelay` contour damping, `LogFrequency`, `SchurCohnBiquad`, subnormal `implicit_root_1d_vjp` pivots, and non-positive `DiffDiodeClipperParams` (`GAP-006-02`) in `crates/math-autodiff/tests/iir_biquad.rs`, `crates/math-autodiff/tests/delay_tests.rs`, and `crates/math-autodiff/tests/gain_matrix_param.rs`.
- [X] T002 Add failing numerical-stability regression tests for high-order ($K \ge 10$) `Biquad::forward` cascade overflow (`GAP-006-03`), near-singular $1 \times 1$ and $N \ge 3$ Multiple-Input Multiple-Output ([MIMO](#glossary-mimo)) `Recursion` conditioning rejection (`GAP-006-04`), and long-block ($N = 8192$) Linear Time-Varying ([LTV](#glossary-ltv)) `ltv_one_pole_forward` and `ltv_one_pole_backward` near-unit-circle finiteness (`GAP-006-05`) in `crates/math-autodiff/tests/iir_biquad.rs`, `crates/math-autodiff/tests/sys_rec.rs`, and `crates/math-autodiff/tests/iir_sos_time.rs`.
- [X] T003 Add failing Rule `MA-4` central finite-difference numerical Jacobian tests for multi-branch Directed Acyclic Graph ([DAG](#glossary-dag)) `Graph<T>` topologies (covering `Biquad`, `Delay`, `Recursion`, `Magnitude`, `skip_non_trainable`, and `f32`/`f64`) and missing `f32` backward paths (`MatrixType::Orthogonal`, `ParallelGain`, `ParallelDelay`, `Magnitude`, `time_iir`, and Bark/Equivalent Rectangular Bandwidth ([ERB](#glossary-erb))/multi-scale spectral losses, `GAP-006-11`) in `crates/math-autodiff/tests/graph_tests.rs` and `crates/math-autodiff/tests/f32_tests.rs`.
- [X] T004 Add failing Rule `MA-3` deterministic scalar-versus-Single Instruction, Multiple Data ([SIMD](#glossary-simd)) parity tests comparing `FftScalar::copy_real_parts` and `FftScalar::store_real_as_complex` against unconditional scalar reference helpers across aligned, odd, and prime buffer lengths (`GAP-006-10`) in `crates/math-autodiff/tests/fft.rs`.
- [X] T005 Add failing counting-allocator zero-allocation steady-state tests asserting zero heap allocations after one warm-up step across `forward_into`, `backward_into`, `backward_params_only`, and `Graph` execution for all sixteen `DiffModule` types, `Shell`, `time_iir`, and `implicit` (`GAP-006-06`, `GAP-006-07`, `GAP-006-08`, `GAP-006-09`) in `crates/math-autodiff/tests/into_api_tests.rs`.

## Phase 2: Green-phase numerical hardening, zero-allocation `_into` paths, and panic reduction { #phase-2 }

- [X] T006 Enforce Rule `MA-1` finiteness and domain validation across `crates/math-autodiff/src/iir/biquad.rs`, `crates/math-autodiff/src/iir/biquad/parallel_biquad.rs`, `crates/math-autodiff/src/delay.rs` (adding `ParallelDelay::with_alias_decay_db`), `crates/math-autodiff/src/param.rs`, and `crates/math-autodiff/src/implicit.rs`, and switch `Biquad::forward` to per-section `complex_div` accumulation (`GAP-006-01`, `GAP-006-02`, `GAP-006-03`).
- [X] T007 Unify scale-relative singularity and reciprocal-condition checks across $1 \times 1$, $2 \times 2$, and $N \ge 3$ matrices in `crates/math-autodiff/src/recursion.rs`, and add finiteness-validated zero-allocation `*_into` sequential and overflow-guarded scan kernels in `crates/math-autodiff/src/time_iir.rs` and `crates/math-autodiff/src/implicit.rs` (`GAP-006-04`, `GAP-006-05`).
- [X] T008 Remove `work_grad_input` `mem::replace` eviction and heap `to_vec()` shape copies, preallocate Second-Order Section ([SOS](#glossary-sos)) Vector-Jacobian Product ([VJP](#glossary-vjp)) workspaces and diagonal equalizer evaluation buffers, cache `Arc<FftPlans<T>>` on Fast Fourier Transform ([FFT](#glossary-fft)) and Inverse Fast Fourier Transform ([IFFT](#glossary-ifft)) structs, and implement non-allocating `forward_into`, `backward_into`, and `backward_params_only` across `crates/math-autodiff/src/{module,fft,gain,delay,matrix,recursion,system,graph}.rs` and `crates/math-autodiff/src/iir/*.rs` (`GAP-006-06`, `GAP-006-07`, `GAP-006-08`, `GAP-006-09`).
- [X] T009 Implement `TransferModule<T>` on `ZContour<T>` for LTI leaf modules (`Gain`, `ParallelGain`, `Delay`, `ParallelDelay`, `Matrix`, `Biquad`, `ParallelBiquad`, `SosFilter`, `GraphicEq`, `ParametricEq`, `SvFilter`) and wire `Recursion` and `Shell::get_freq_response` to evaluate `TransferModule` without impulse-batch fabrication (`GAP-006-09`) in `crates/math-autodiff/src/{transfer,gain,delay,matrix,recursion,system}.rs` and `crates/math-autodiff/src/iir/*.rs`.
- [X] T010 Expose unconditional scalar copy helpers in `crates/math-autodiff/src/fft/misc.rs` for Rule `MA-3` parity (`GAP-006-10`), add fallible `try_*` constructors and slice adjoints returning `Result<_, AutodiffError>`, and remove `.unwrap()` and `.expect()` calls across `crates/math-autodiff/{src,examples,benches}` (`GAP-006-12`).

## Phase 3: Verification, Wolfram oracle regression, and benchmark gates { #phase-3 }

- [X] T011 Execute `just qa-autodiff` and all seventeen `math-autodiff` Wolfram oracle integration tests in `crates/math-qa/tests/wolfram_ad_*.rs` and `wolfram_autodiff_*.rs`, confirming zero warnings and line coverage at or above the `76%` ratchet.
- [X] T012 Benchmark steady-state `forward_into` and `backward_into` throughput across `Biquad`, `SosFilter`, `Fft`, `Recursion`, `Shell`, and `Graph` in `crates/math-autodiff/benches/biquad_bench.rs`, lock strictly reduced `math-autodiff` panic-ratchet counts, with `guardrails/panic-baseline.json` as the single source for `unwrap_used`, `expect_used`, and `indexing_slicing` counts (baseline ratified in 7bfff42), and pass `python3 ../scripts/release/check_speckit.py`.

## Requirement traceability { #requirement-traceability }

Gap(s) are matched semantically from [spec.md](spec.md) section 5 (five clusters subdivided into `GAP-006-01` through `GAP-006-12` in [plan.md](plan.md)). Task(s) are derived from the gap citations already present on each task line above, so a task covers the requirements of the gaps it cites. Phase 3 tasks T011 and T012 cite no gaps; they verify the success criteria noted below (T011 runs the full QA ladder and Wolfram oracles, and T012 benchmarks steady-state throughput and locks the panic ratchet).

| Requirement | Gap(s) | Task(s) |
| :--- | :--- | :--- |
| FR-001 | `GAP-006-09`, `GAP-006-10`, `GAP-006-12` | T004, T005, T008, T009, T010 |
| FR-002 | `GAP-006-02`, `GAP-006-09`, `GAP-006-11` | T001, T003, T005, T006, T008, T009 |
| FR-003 | `GAP-006-04`, `GAP-006-06`, `GAP-006-09` | T002, T005, T007, T008, T009 |
| FR-004 | `GAP-006-01`, `GAP-006-03`, `GAP-006-08` | T001, T002, T005, T006, T008 |
| FR-005 | `GAP-006-01`, `GAP-006-02` | T001, T006 |
| FR-006 | `GAP-006-11`, `GAP-006-12` | T003, T010 |
| FR-007 | `GAP-006-05`, `GAP-006-11` | T002, T003, T007 |
| FR-008 | `GAP-006-02`, `GAP-006-12` | T001, T006, T010 |
| FR-009 | `GAP-006-07`, `GAP-006-09`, `GAP-006-11` | T003, T005, T008, T009 |
| FR-010 | `GAP-006-11` | T003 |
| FR-011 | baseline-compliant (no gap) | — (verified by T011) |
| FR-012 | `GAP-006-05`, `GAP-006-06`, `GAP-006-07`, `GAP-006-08`, `GAP-006-09`, `GAP-006-12` | T002, T005, T007, T008, T009, T010 |
| SC-001 | `GAP-006-11` | T003; verified by T011 |
| SC-002 | baseline-compliant (no gap) | verified by T011 |
| SC-003 | `GAP-006-06`, `GAP-006-07`, `GAP-006-08`, `GAP-006-09` | T005, T008, T009; verified by T011, T012 |
| SC-004 | `GAP-006-01`, `GAP-006-02`, `GAP-006-04`, `GAP-006-12` | T001, T002, T006, T007, T010; verified by T011 |
| SC-005 | `GAP-006-10`, `GAP-006-12` | T004, T010; verified by T011, T012 |

---

## Annex A: Sizing compliance { #annex-a-sizing }

Total tasks: 12 (strictly within the Tier 1 ceiling of 15 tasks across 2 workspace crates: `math-autodiff` and `math-qa`).

## Annex B: Glossary and acronyms { #annex-b-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-dag"></a>**DAG** | Directed Acyclic Graph. Arena-indexed multi-consumer computation graph (`Graph<T>`). | [Phase 1](#phase-1) |
| <a id="glossary-erb"></a>**ERB** | Equivalent Rectangular Bandwidth. Psychoacoustic critical-band frequency weighting scale. | [Phase 1](#phase-1) |
| <a id="glossary-fft"></a>**FFT** | Fast Fourier Transform. Real-to-complex block spectral transform. | [Phase 2](#phase-2) |
| <a id="glossary-ifft"></a>**IFFT** | Inverse Fast Fourier Transform. Complex-to-real block spectral inverse transform. | [Phase 2](#phase-2) |
| <a id="glossary-ltv"></a>**LTV** | Linear Time-Varying. First-order time-varying affine recurrence in `time_iir`. | [Phase 1](#phase-1) |
| <a id="glossary-mimo"></a>**MIMO** | Multiple-Input Multiple-Output. Multi-channel coupled transfer-matrix topology. | [Phase 1](#phase-1) |
| <a id="glossary-simd"></a>**SIMD** | Single Instruction, Multiple Data. Vectorized CPU copy/pack intrinsics in `fft/misc.rs`. | [Phase 1](#phase-1) |
| <a id="glossary-sos"></a>**SOS** | Second-Order Section. Cascaded biquadratic rational filter stage. | [Phase 2](#phase-2) |
| <a id="glossary-vjp"></a>**VJP** | Vector-Jacobian Product. Reverse-mode analytical gradient pullback. | [Phase 2](#phase-2) |
