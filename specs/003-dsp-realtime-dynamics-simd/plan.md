# Implementation plan: Real-time SIMD, dynamics, FDN, and signal hardening

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Crate:** `math-dsp` (`crates/math-dsp`)
* **Specification:** [spec.md](./spec.md)
* **Contract:** [contracts/dsp-realtime-simd-and-dynamics.md](./contracts/dsp-realtime-simd-and-dynamics.md)

## 1. Technical context { #technical-context }

`math-dsp` (`math_audio_dsp` v0.7.0, Rust 2024 edition, toolchain `1.92.0`) supplies real-time audio building blocks to `autoeq`, `sotf-capture`, `sotf-daw`, and `sotf`. Within `math-audio`, `math-dsp` depends only on `math-iir-fir` plus pinned numerical and utility crates (`rustfft`, `realfft`, `num-complex`, `ndarray`, `nalgebra`, `hound`, `serde`, `rand`, `rayon`).

Reverse-engineering audit of the real-time track (`simd`, `fast_math`, `adaa`, `dynamics_core`, `detector`, `envelope`, `envelope_follower`, `lookahead`, `auto_makeup`, `channel_linking`, `dc_blocker`, `delta_monitor`, `smoothing`, `fdn`, `velvet`, `signals`, and `bin/simd_fuzzer.rs`) confirmed strong existing foundations (thread-affine `ScopedFtz`, $O(\log W)$ binary-tree Root Mean Square ([RMS](#glossary-rms)) detection, Landen-identity dilogarithm second-order Antiderivative Anti-Aliasing ([ADAA](#glossary-adaa)), and Jot per-line Feedback Delay Network ([FDN](#glossary-fdn)) gains) alongside seven concrete correctness and performance gaps (`GAP-003-01` through `GAP-003-07`).

## 2. Constitution check { #constitution-check }

Tier 0 constitution: `all_of_sotf/.specify/memory/constitution.md` v1.1.0 (superproject root). Rule ids such as SK-4/T0-x resolve there.

Every Tier 0 (`all_of_sotf/.specify/memory/constitution.md` v1.0.0) and Tier 1 (`math-audio/.specify/memory/constitution.md` v1.0.0) principle and rule is audited below against the reverse-engineered `math-dsp` baseline.

| Governance rule | Baseline status | Audit evidence and remediation plan |
| :--- | :--- | :--- |
| **Tier 0 Principle 1 & Tier 1 Principle 1:** Layer 1 zero-upward dependency isolation | **Pass** | `crates/math-dsp/Cargo.toml` depends only on `math-iir-fir` internally, with zero upward SOTF, UI, hardware audio, or network dependencies. |
| **Tier 0 Principle 2 & Rule T0-3:** Real-time callback zero-allocation and panic prohibition | **Gap flagged** | Steady-state `process` loops are allocation-free, but `DynamicsCore::reset()` reallocates `Vec<Biquad>` when sidechain filters are active (`GAP-003-03`), and `9` `simd` helpers plus `compute_linked_levels`, `LookaheadBuffer::process_frame`, and `DcBlocker::process_block_interleaved` panic on mismatched slice lengths (`GAP-003-06`). Remediated in Phase 2 (`T006`, `T008`). |
| **Tier 0 Principle 3:** Defense-in-depth untrusted input bounds | **Gap flagged** | Extreme finite millisecond or line-count inputs in `LevelDetector`, `LookaheadBuffer`, `frames_for`, `prepare_signal_for_playback`, and `Fdn::new` (`1 << 16` fallback allocating `17.18 GB` in `hadamard_flat`) can overflow integer casts or exhaust memory (`GAP-003-03`, `GAP-003-04`, `GAP-003-07`). Remediated with checked bounds in Phase 2 (`T006`, `T007`, `T009`). |
| **Tier 0 Principle 4 & Rule T0-2:** Reproducible pins and standalone builds | **Pass** | `math-audio` builds and tests standalone via `cargo test -p math-dsp` and `just qa-dsp` with zero unpinned Git dependencies. |
| **Tier 0 Principle 5:** Red-to-green verification and TokenSave navigation | **Pass** | Codebase audited via TokenSave MCP (`tokensave_status`, `tokensave_files`, `tokensave_read`), and `tasks.md` places failing regression, parity, and `stats_alloc` zero-allocation tests (`T001` to `T004`) strictly ahead of production edits (`T005` to `T009`). |
| **Tier 1 Principle 2 & Rule MA-1:** Finite-input parameter validation and non-finite recovery | **Gap flagged** | `EnvelopeFollower::ms_to_coeff` and `Smoother::calculate_coeff` poison state on `NaN` `time_ms` (`GAP-003-01`), `Adaa1`/`Adaa2` persist `NaN`/`±Inf` across `2` to `3` samples (`GAP-003-02`), `DynamicsCore::set_sidechain_hpf`/`set_expand_params` and `Fdn::set_room_params` accept `+Inf`/`NaN` (`GAP-003-03`, `GAP-003-04`), and `signals::clip(NaN)` returns `NaN` (`GAP-003-07`). Remediated in `T005` to `T009`. |
| **Tier 1 Principle 2 & Rule MA-2:** Thread-affine `!Send` + `!Sync` Flush-to-Zero ([FTZ](#glossary-ftz)) guards | **Pass** | `ScopedFtz` (`crates/math-dsp/src/simd/scoped_ftz.rs`) embeds `PhantomData<*mut ()>` with `compile_fail` doctests for `Send` and `Sync` and restores `MXCSR`/`FPCR` on `Drop`. Explicit static-assertion unit test added in `T001` to lock the compile-time guarantee under `--lib`. |
| **Tier 1 Principle 3 & Rule MA-3:** Cross-architecture Single Instruction, Multiple Data ([SIMD](#glossary-simd)) parity and `x86-64-v2` floor | **Gap flagged** | Runtime `is_x86_feature_detected!` preserves the `x86-64-v2` baseline floor, but `bin/simd_fuzzer.rs` omits `6` public `simd` kernels and `simd/analog.rs` lacks unaligned tail tests (`GAP-003-05`). Remediated in `T003` and `T008`. |
| **Tier 1 Principle 4 & Rule MA-4:** Solver termination and `math-autodiff` adjoint Jacobians | **Not applicable** | Owned by `math-optimisation` and `math-autodiff` (`optim` track). |

## 3. Architecture, numerical invariants, and performance design { #architecture }

All changes remain strictly internal to `crates/math-dsp` (preserving public function signatures for downstream workspaces so no Tier 0 cross-repo contract prerequisite is triggered under Rule T0-1).

1. **Parameter finiteness and double-precision intermediate promotion (`GAP-003-01`, `GAP-003-07`):**
   * Unify one-pole coefficient validation across `EnvelopeFollower`, `Smoother`, `DualRelease`, `MeasuredMakeup`, and `dynamics_core::misc::time_to_coeff` so `!time_ms.is_finite() || time_ms <= 0.0 || !sample_rate.is_finite() || sample_rate <= 0.0` always returns `0.0`.
   * In `LinearSmoother::set_target` and `LogSmoother::set_target`, ignore or clamp non-finite targets, promote `target` and `current` to `f64` prior to subtraction or division, and clamp `n` to `i32::MAX as usize` in `Smoother::next_n`.
   * In `fast_log2(x)`, return `f32::NAN` for `x.is_nan()`, `f32::NEG_INFINITY` for `x <= 0.0`, `f32::INFINITY` for `x == f32::INFINITY`, and rescale positive subnormals (`x < f32::MIN_POSITIVE`) by `8_388_608.0` ($2^{23}$) with an exponent offset of `-23` so accuracy holds down to $1.4 \times 10^{-45}$.
   * In `signals`, guard `clip(x)` so `!x.is_finite()` maps to `0.0` (or signed bound for `±Inf`), compute `frames_for` and `gen_tone`/`gen_two_tone` phase increments in `f64` with capped maximum allocation frames, change `apply_fade_in`/`apply_fade_out` endpoint parameterization so sample `fade_len - 1` of `apply_fade_out` hits exact `0.0`, and skip or clamp ITU-R 468 biquad stages in `gen_m_noise_seeded` whose center frequency exceeds `0.45 * sample_rate`.
2. **Deterministic single-sample non-finite recovery and zero-allocation reset (`GAP-003-02`, `GAP-003-03`):**
   * At entry to `Adaa1::process` and `Adaa2::process`, replace `!x.is_finite()` with `0.0` before evaluating `ad1`/`ad2` so `x_prev`, `ad1_prev`, `ad2_prev`, and `prev_tail` remain finite on every sample, and fall back to midpoint/third-point quadrature if `ad2_b - ad2_a` or `delta * delta` overflows `f64`.
   * Add a zero-allocation `reset_state()` sweep over `self.sidechain_hpf_biquads` and `self.sidechain_tilt_biquads` inside `DynamicsCore::reset()` (resetting each `Biquad`'s internal delay registers in place without rebuilding `Vec` containers), clamp `sidechain_hpf_hz` to `(0.0, 0.49 * sample_rate)`, sanitize `hysteresis_db` and `range_db` in `set_expand_params`, and cap `LevelDetector` and `LookaheadBuffer` sample counts to a safe upper bound (`<= 1 << 22` samples).
3. **Contiguous FDN delay slab and matrix-free scattering (`GAP-003-04`):**
   * Clamp `Fdn::new` line count to `2..=256` (covering all practical `4` to `64`-line spatial reverberators while bounding memory), replace `delay_lines: Vec<Vec<f32>>` with a single contiguous `delay_slab: Vec<f32>` indexed via `line_offsets: Vec<usize>` to eliminate $N$ pointer indirections per stereo sample in `process_stereo`, avoid $N^2$ heap allocation in `set_feedback_matrix_kind` by computing matrix rows on demand in `is_feedback_matrix_unitary`, and require finite `rt60` and `size` in `set_room_params`.
4. **Cross-architecture SIMD completion and panic-free slice bounds (`GAP-003-05`, `GAP-003-06`):**
   * Replace panicking `assert_eq!` checks in `simd` real-time slice operations, `compute_linked_levels`, `LookaheadBuffer::process_frame`, and `DcBlocker::process_block_interleaved` with `min`-prefix clamping (or early no-op return when `channels == 0` or buffers cannot form a complete stereo pair).
   * Add `has_avx2_fma()` `_mm256_fmadd_ps` / `_mm256_fmsub_ps` paths to `scale_add_simd` and `chebyshev_basis_simd` on `x86_64`, add `aarch64` NEON intrinsics (`vld2q_f32` / `vst2q_f32` and `vfmaq_f32` complex accumulation) to `deinterleave_stereo`, `interleave_stereo`, and `compute_covariance_simd`, add `1`, `4`, and `8`-channel vectorized loops to `apply_per_channel_gain_simd`, and register all `18` public `simd` functions in `bin/simd_fuzzer.rs`.

## 4. Verification and benchmark gates { #verification }

1. **Unit, property, allocation, and doc tests:**
   * `cargo test -p math-dsp --lib --release`
   * `cargo test -p math-dsp --tests --release` (including `stats_alloc::Region` zero-allocation assertions on `DynamicsCore::reset`, `Adaa1`, `Adaa2`, `Fdn::process_stereo`, `LevelDetector::process`, `Smoother`, and `DcBlocker`)
   * `cargo test -p math-dsp --doc` (verifying `ScopedFtz` `compile_fail` `!Send` and `!Sync` doctests)
2. **SIMD fuzzer and `x86_64` feature-matrix verification:**
   * `cargo run --release --bin simd-fuzzer -p math-dsp -- --iterations 10000 --seed 42`
   * On `x86_64` runners, execute `cargo test -p math-dsp` and `simd-fuzzer` across all three feature regimes: `RUSTFLAGS="-C target-feature=+avx2,+fma"`, `RUSTFLAGS="-C target-feature=+avx2,-fma"`, and `RUSTFLAGS="-C target-feature=-avx2,-fma"` (verifying `x86-64-v2` scalar fallback and FMA vs non-FMA parity).
3. **Wolfram `math-qa` golden gates:**
   * `cargo test -p math-qa --test wolfram_adaa2_tent_kernel --test wolfram_dynamics_static --test wolfram_smoother_recurrence --test wolfram_dsp_dc_blocker --test wolfram_dsp_detector_db_floor --test wolfram_dsp_dynamics_nan_peak --test wolfram_dsp_dynamics_time_constants --test wolfram_dsp_fdn_edge_cases --test wolfram_dsp_mls_dc`
4. **Criterion microbenchmarks, coverage ratchet (`82%`), and panic-baseline ratchet:**
   * `just qa-dsp` (enforcing `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `simd-fuzzer`, `wav2csv` build, Criterion `--quick` benches including `audit_hot_paths`, and `cargo llvm-cov --fail-under-lines 82`)
   * `python3 ../scripts/guardrails/panic_ratchet.py` confirming `math-dsp` counts stay at or below `guardrails/panic-baseline.json` (`expect_used <= 30`, `unwrap_used <= 35`, `indexing_slicing <= 3200`) and ratcheting down removed panic sites.

---

## Annex A: Glossary and acronyms { #annex-a-glossary }

| Term | Expansion and definition |
| :--- | :--- |
| <a id="glossary-adaa"></a>**ADAA** | Antiderivative Anti-Aliasing. Analytical continuous-time waveshaping anti-aliasing filter in `crates/math-dsp/src/adaa.rs`. |
| <a id="glossary-fdn"></a>**FDN** | Feedback Delay Network. Unitary multi-delay reverberator in `crates/math-dsp/src/fdn.rs`. |
| <a id="glossary-ftz"></a>**FTZ** | Flush-to-Zero. Scoped thread-local floating-point denormal suppression mode in `crates/math-dsp/src/simd/scoped_ftz.rs`. |
| <a id="glossary-rms"></a>**RMS** | Root Mean Square. Sliding binary-tree energy level detection mode in `crates/math-dsp/src/detector.rs`. |
| <a id="glossary-simd"></a>**SIMD** | Single Instruction, Multiple Data. Runtime-dispatched `AVX2`/`FMA` and `NEON`/`FCMA` vector kernels in `crates/math-dsp/src/simd/`. |
