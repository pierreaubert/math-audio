# Tasks: Real-time SIMD, dynamics, FDN, and signal hardening

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Crate:** `math-dsp`
* **Plan:** [plan.md](./plan.md)
* **Specification:** [spec.md](./spec.md)

## Phase 1: Failing regression, parity, and zero-allocation tests (Red) { #phase-1-red }

All Phase 1 tasks add failing tests reproducing `GAP-003-01` through `GAP-003-07` before any production source file in `crates/math-dsp/src/` or `crates/math-dsp/bin/` is edited (Tier 0 Principle 5).

- [X] T001 Add failing finiteness and recovery regression tests in `crates/math-dsp/tests/audit_regressions.rs` covering `EnvelopeFollower` and `Smoother`/`LinearSmoother`/`LogSmoother` with `NaN` and `+Inf` time constants and targets (`GAP-003-01`), `Adaa1`/`Adaa2` single-sample recovery after `NaN` and `±Inf` inputs (`GAP-003-02`), static `!Send` + `!Sync` compile assertions for `ScopedFtz` (Rule MA-2), and `fast_log2` subnormal/negative inputs (`GAP-003-07`).
- [X] T002 Add failing `stats_alloc` zero-allocation and parameter-bound tests in `crates/math-dsp/tests/dynamics.rs` and `crates/math-dsp/tests/fdn_fdw_tonal.rs` asserting `0` heap allocations during `DynamicsCore::reset()` with active sidechain High-Pass Filter ([HPF](#glossary-hpf)) and tilt filters (`GAP-003-03`), finite clamping on `+Inf` sidechain/expand/Feedback Delay Network ([FDN](#glossary-fdn)) room parameters (`GAP-003-03`, `GAP-003-04`), and bounded memory on extreme `LevelDetector`, `LookaheadBuffer`, and `Fdn::new` capacities.
- [X] T003 Add failing Single Instruction, Multiple Data ([SIMD](#glossary-simd)) unaligned-tail (`0..=257` lengths), mismatched-slice non-panic (`GAP-003-06`), and scalar-vs-vector parity tests in `crates/math-dsp/src/simd/tests.rs` for `chebyshev_basis_simd`, `softclip_static_simd`, `hardclip_static_simd`, `scale_add_simd_inplace`, `interleave_stereo`, `deinterleave_stereo`, `compute_covariance_simd`, and `apply_per_channel_gain_simd` (`1`, `2`, `4`, `8` channels) (`GAP-003-05`), plus mismatched-slice release tests for `compute_linked_levels`, `LookaheadBuffer::process_frame`, and `DcBlocker::process_block_interleaved`.
- [X] T004 Add failing signal-synthesis regression tests in `crates/math-dsp/src/signals/tests.rs` verifying `gen_tone` and `gen_two_tone` zero-sample-rate finiteness and long-buffer double-precision phase accuracy, `frames_for` precision above $2^{24}$ frames and overflow saturation, `apply_fade_out` exact `0.0` final-sample endpoint, and `gen_m_noise_seeded` stability at `8 kHz`, `16 kHz`, `22.05 kHz`, and `44.1 kHz` sample rates (`GAP-003-07`).

## Phase 2: Production numerical correctness and performance fixes (Green) { #phase-2-green }

- [X] T005 Remediate `GAP-003-01`, `GAP-003-02`, and `fast_log2` in `crates/math-dsp/src/envelope_follower.rs`, `crates/math-dsp/src/smoothing.rs`, `crates/math-dsp/src/adaa.rs`, and `crates/math-dsp/src/fast_math.rs`: enforce `is_finite()` on all time constants and smoother targets, compute smoother deltas/ratios in `f64` and clamp `next_n` exponents, sanitize non-finite inputs at `Adaa1::process` and `Adaa2::process` entry, and rescale subnormals while rejecting non-positive inputs in `fast_log2`.
- [X] T006 Remediate `GAP-003-03` and release slice safety in `crates/math-dsp/src/dynamics_core.rs`, `crates/math-dsp/src/detector.rs`, `crates/math-dsp/src/lookahead.rs`, `crates/math-dsp/src/channel_linking.rs`, and `crates/math-dsp/src/dc_blocker.rs`: zero sidechain `Biquad` states in place inside `DynamicsCore::reset()` without heap allocation, validate sidechain/expand parameters against `NaN`/`±Inf`/Nyquist, cap RMS/lookahead sample capacities, and replace release-panicking slice indexing with safe prefix bounds and hoisted channel loops.
- [X] T007 Remediate `GAP-003-04` in `crates/math-dsp/src/fdn.rs`: clamp `num_lines` to `2..=256`, flatten `delay_lines` into a single contiguous `Vec<f32>` delay slab with per-line offsets, remove $N^2$ heap allocations from `set_feedback_matrix_kind` by computing matrix entries on demand in `is_feedback_matrix_unitary`, and enforce `rt60.is_finite()` and `size.is_finite()` in `set_room_params`.
- [X] T008 Remediate `GAP-003-05` and `GAP-003-06` across `crates/math-dsp/src/simd/{analog.rs,apply.rs,complex.rs,flush.rs,misc.rs,scale.rs,window.rs}` and `crates/math-dsp/bin/simd_fuzzer.rs`: replace panicking slice assertions with safe `min`-length or no-op guards, add `has_avx2_fma()` Fused Multiply-Add ([FMA](#glossary-fma)) kernels to `scale_add_simd` and `chebyshev_basis_simd`, add `aarch64` NEON kernels to `deinterleave_stereo`, `interleave_stereo`, and `compute_covariance_simd`, vectorize `1`, `4`, and `8`-channel gains in `apply_per_channel_gain_simd`, and register all `18` public `simd` kernels in `simd-fuzzer`.
- [X] T009 Remediate `GAP-003-07` in `crates/math-dsp/src/signals/{gen_.rs,misc.rs,apply.rs,prepare.rs}`: sanitize non-finite inputs in `clip`, compute `frames_for` and `gen_tone`/`gen_two_tone` phases in `f64` with checked frame caps and `sample_rate == 0` empty-return guards, fix `apply_fade_in`/`apply_fade_out` endpoint divisors so outer boundary samples reach `0.0`, and bypass or clamp above-Nyquist biquad stages in `gen_m_noise_seeded`.

## Phase 3: Cross-architecture QA, benchmarks, and ratchet verification { #phase-3-verify }

- [X] T010 Run `cargo run --release --bin simd-fuzzer -p math-dsp -- --iterations 10000 --seed 42` across all `18` kernels (verified 180,000/180,000 PASS on `aarch64` NEON, with the `x86_64` `+avx2,+fma`, `+avx2,-fma`, and `-avx2,-fma` matrix running on `x86_64` CI) to verify Rule MA-3 vector-vs-scalar equivalence.
- [X] T011 Run all manifest-pinned Wolfram golden tests in `crates/math-qa` (`wolfram_adaa2_tent_kernel`, `wolfram_dynamics_static`, `wolfram_smoother_recurrence`, `wolfram_dsp_dc_blocker`, `wolfram_dsp_detector_db_floor`, `wolfram_dsp_dynamics_nan_peak`, `wolfram_dsp_dynamics_time_constants`, `wolfram_dsp_fdn_edge_cases`, `wolfram_dsp_mls_dc`) and add a Criterion real-time dynamics/FDN/SIMD hot-path group to `crates/math-dsp/benches/audit_hot_paths.rs`.
- [X] T012 Execute `math-dsp` QA gates (`cargo fmt --check`, `cargo clippy -p math-dsp --all-targets -- -D warnings`, release unit/integration/doc tests, Criterion `--quick` benchmarks) and lock reduced `math-dsp` counts in `guardrails/panic-baseline.json` via `panic_ratchet.py . --update`.

## Requirement traceability { #requirement-traceability }

Gap(s) below come from matching each requirement and outcome in `spec.md` Sections 3 and 4 to the baseline
defects in `spec.md` Section 5; Task(s) come from the `GAP-003-*` citations already
written on each task line above, so a task covers the requirements of the gaps it cites.
Phase 3 tasks T010 to T012 verify the success criteria they plausibly exercise:
T010 the SIMD parity criterion, T011 the symbolic-oracle and non-finite-recovery
criteria, and T012 the zero-allocation and panic-baseline criteria.

| Requirement | Gap(s) | Task(s) |
| :--- | :--- | :--- |
| FR-001 (Thread-affine denormal control) | baseline-compliant (no gap) | T001 |
| FR-002 (Vector-scalar equivalence and tail coverage) | GAP-003-05 | T003, T008; verified by T010 |
| FR-003 (Panic-free real-time slice handling) | GAP-003-06 | T003, T006, T008 |
| FR-004 (Transcendental approximation error bounds and domain safety) | GAP-003-07 (subnormal/negative `fast_log2` part) | T001, T005 |
| FR-005 (Continuous-time anti-aliased waveshaping) | GAP-003-02 | T001, T005 |
| FR-006 (Tree-accumulated peak and RMS level detection) | GAP-003-03 (unbounded RMS detector capacity part) | T002, T006 |
| FR-007 (Dynamics gain-computer, ballistics, and zero-allocation reset) | GAP-003-03 | T002, T006 |
| FR-008 (Parameter smoother finiteness and step invariance) | GAP-003-01 | T001, T005 |
| FR-009 (Unitary FDN reverberation and sparse velvet decorrelation) | GAP-003-04 | T002, T007 |
| FR-010 (Double-precision phase synthesis and bounded signal generation) | GAP-003-07 (phase drift, frame sizing, fade endpoint, low-rate M-noise part) | T004, T009 |
| SC-001 (Zero steady-state heap allocation) | GAP-003-03 | T002, T006; verified by T012 |
| SC-002 (Full vector kernel parity across unaligned tails) | GAP-003-05 | T003, T008; verified by T010 |
| SC-003 (Symbolic oracle tolerances) | baseline-compliant (no gap) | T011 |
| SC-004 (Deterministic single-frame non-finite recovery) | GAP-003-01, GAP-003-02, GAP-003-03, GAP-003-04, GAP-003-07 | T001, T002, T004, T005, T006, T007, T009; verified by T011 |
| SC-005 (Coverage and panic-site ratchet) | GAP-003-05, GAP-003-06 | T003, T008; verified by T012 |

---

## Annex A: Sizing compliance { #annex-a-sizing }

* **Crates touched:** `1` (`math-dsp`, with read-only verification in `math-qa`), satisfying the Tier 1 limit of at most `3` crates.
* **Total tasks:** `12` (`T001` through `T012`), satisfying the Tier 1 Rule SK-4 limit of at most `15` tasks.
* **Red-to-green ordering:** `T001` through `T004` establish failing tests prior to production changes in `T005` through `T009`, followed by verification gates in `T010` through `T012`.

## Annex B: Glossary and acronyms { #annex-b-glossary }

| Term | Expansion and definition |
| :--- | :--- |
| <a id="glossary-fdn"></a>**FDN** | Feedback Delay Network. Unitary multi-delay reverberator in `crates/math-dsp/src/fdn.rs`. |
| <a id="glossary-fma"></a>**FMA** | Fused Multiply-Add. Single-rounding floating-point `a * b + c` vector instruction (`_mm256_fmadd_ps` / `vfmaq_f32`). |
| <a id="glossary-hpf"></a>**HPF** | High-Pass Filter. Butterworth biquad cascade attenuating low-frequency energy in the dynamics sidechain. |
| <a id="glossary-simd"></a>**SIMD** | Single Instruction, Multiple Data. Vectorized CPU execution kernels in `crates/math-dsp/src/simd/`. |
