# Implementation plan: Differentiable audio DSP hardening and zero-allocation adjoints

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Spec:** [spec.md](spec.md)
* **Contract:** [contracts/autodiff-adjoints-and-zero-alloc.md](contracts/autodiff-adjoints-and-zero-alloc.md)

## 1. Technical context { #technical-context }

`math-autodiff` (`crates/math-autodiff`, version `0.6.1`, Rust 2024 edition, pinned toolchain `1.92.0`) provides frequency-domain Linear Time-Invariant ([LTI](#glossary-lti)), time-domain Infinite Impulse Response ([IIR](#glossary-iir)), and nonlinear Implicit Function Theorem ([IFT](#glossary-ift)) differentiable Digital Signal Processing ([DSP](#glossary-dsp)) building blocks for offline and control-thread optimization in `math-audio`.

* **Workspace crate footprint:** Scoped to two crates inside `math-audio` (`crates/math-autodiff` and `crates/math-qa` oracle regression tests), respecting the three-crate Tier 1 bound.
* **Dependency isolation:** `math-autodiff` depends internally only on `math-iir-fir` and `math-dsp`, plus external numerical crates (`ndarray`, `nalgebra`, `num-complex`, `num-traits`, `rustfft`, `realfft`, `thiserror`, `rand`).
* **Precision and verification baseline:** Supports generic `f32` and `f64` frequency-domain execution (`Scalar`, `FftScalar`, `BasisCache`), seventeen Wolfram Engine goldens in `crates/math-qa/validation-manifest.toml`, a `76%` line-coverage ratchet in `Justfile` (`qa_cov_autodiff`), and `guardrails/panic-baseline.json` (`107` `unwrap_used`, `49` `expect_used`, `1871` `indexing_slicing`).

## 2. Constitution check { #constitution-check }

Tier 0 constitution: `all_of_sotf/.specify/memory/constitution.md` v1.1.0 (superproject root). Rule ids such as SK-4/T0-x resolve there.

| Principle or rule | Status | Baseline assessment and remediation gate |
| :--- | :---: | :--- |
| Tier 0 Principle 1: Submodule boundary and Directed Acyclic Graph ([DAG](#glossary-dag)) ownership (`T0-1`) | Pass | Pure Layer 1 internal specification touching `math-autodiff` and `math-qa` with zero incompatible signature changes to downstream `autoeq`, `sotf-capture`, or `sotf-daw` consumers. |
| Tier 0 Principle 2: Real-time audio callback safety and allocation-free hot loops (`T0-3`) | Gap flagged | `math-autodiff` executes on offline or control fitting threads rather than hardware audio callbacks, but `work_grad_input` `mem::replace` eviction (`GAP-006-06`) and fourteen missing `*_into` overrides (`GAP-006-07`, `GAP-006-08`, `GAP-006-09`) allocate heap memory on every solver step. Phase 2 restores zero-allocation steady-state `*_into` execution. |
| Tier 0 Principle 3: Defense-in-depth security boundaries | Pass | In-memory numerical library with zero Inter-Process Communication ([IPC](#glossary-ipc)), filesystem, subprocess, or network surfaces. |
| Tier 0 Principle 4: Reproducible pins and standalone workspace builds (`T0-2`) | Pass | Zero unpinned Git dependencies in `Cargo.toml` manifests, verified standalone via `just qa-autodiff` and `scripts/release/check_speckit.py`. |
| Tier 0 Principle 5: Red-to-green verification and TokenSave navigation (`T0-4`) | Pass | Codebase audited via `tokensave_status`, `tokensave_files`, `tokensave_search`, and `tokensave_read`. `tasks.md` schedules failing tests (`T001` through `T005`) strictly ahead of production fixes (`T006` through `T010`). |
| `math-audio` Principle 1: Layer 1 zero-upward dependency isolation | Pass | `crates/math-autodiff/Cargo.toml` depends only on sibling Layer 1 crates `math-dsp` and `math-iir-fir`. |
| `math-audio` Principle 2 and Rule `MA-1`: Finite-input validation | Gap flagged | `ParametricEq`, `GraphicEq`, and `SvFilter` reject non-finite `param` values, whereas `Biquad`, `ParallelBiquad` (`GAP-006-01`), `LogFrequency`, `SchurCohnBiquad`, `Delay::with_alias_decay_db`, `ParallelDelay`, `implicit_root_1d_vjp`, and `diode_clipper_*` (`GAP-006-02`) lack complete finiteness or positive-bound checks. Phase 1/2 closes every `MA-1` gap. |
| `math-audio` Principle 2 and Rule `MA-2`: Thread-affine Flush-to-Zero ([FTZ](#glossary-ftz)) guards | Pass | `math-autodiff` defines zero RAII floating-point control-register guards (subnormal numerators in Second-Order Section ([SOS](#glossary-sos)) Vector-Jacobian Product ([VJP](#glossary-vjp)) are handled algebraically via prefix-suffix fallback). |
| `math-audio` Principle 3 and Rule `MA-3`: Cross-architecture Single Instruction, Multiple Data ([SIMD](#glossary-simd)) parity | Gap flagged | `src/fft/misc.rs` defines `aarch64` NEON `copy_real_parts_neon` and `store_real_as_complex_neon` (`GAP-006-10`) while compiling out the scalar loop on ARM64, leaving no deterministic scalar-versus-SIMD parity test across odd/unaligned lengths. Phase 1/2 exposes the scalar reference and verifies parity. |
| `math-audio` Principle 4 and Rule `MA-4`: Bounded solver termination and analytical gradient verification | Gap flagged | `Lbfgs` (100 iters, 50 line-search steps), `GaussNewtonLm` (50 iters, 16 damping steps), and `diode_clipper_forward` (64 Newton-bisection steps) enforce hard iteration caps, and most `f64` operators have finite-difference tests, but `Recursion` $N \ge 3$ lacks condition-number rejection (`GAP-006-04`) and `Graph<T>` plus several `f32` backward paths lack finite-difference Jacobian tests (`GAP-006-11`). |

## 3. Architecture, numerical invariants, and performance design { #architecture }

### 3.1 Numerical finiteness, cascade scaling, and feedback conditioning { #numerical-design }

1. **Unified parameter finiteness and physical domain checks (`GAP-006-01`, `GAP-006-02`):**
   - Extend `Biquad::validate_scalars` and `ParallelBiquad::validate_scalars` to reject any non-finite element in `self.param` before forward evaluation or backward cache rebuilds, matching `ParametricEq`, `GraphicEq`, and `SvFilter` (`wolfram_ad_peq_nonfinite`).
   - Add `LogFrequency::try_new` (and harden `LogFrequency::new`) to require `f_min.is_finite() && f_max.is_finite() && f_min > 0 && f_max > f_min`, return error or safe zero-gradient clamped bounds on non-finite raw inputs in `LogFrequency` and `SchurCohnBiquad`, validate finiteness in `Delay::with_alias_decay_db`, add `ParallelDelay::with_alias_decay_db` so diagonal delay lines share the exact radial contour $\gamma$ of `FftAntiAlias`, guard subnormal pivots (`|df_dv| <= 1e-18` or non-finite $\lambda$) in `implicit_root_1d_vjp`, and validate `r_ohm > 0`, `eta_vt > 0`, `sample_rate > 0`, `c_farad >= 0`, `i_sat >= 0`, and input finiteness in `diode_clipper_forward` and `diode_clipper_backward`.
2. **Per-section scale-safe biquad forward accumulation (`GAP-006-03`):**
   - Replace the separate `num_slice` and `den_slice` product accumulators in `Biquad::forward` with a single `h_slice` accumulator multiplying `complex_div(numerator, denominator)` at each section $s \in [0, K)$, eliminating deep-cascade overflow and matching `sos_frequency_response` and `Biquad::backward`.
3. **Scale-relative MIMO feedback conditioning and Linear Time-Varying ([LTV](#glossary-ltv)) scan bounds (`GAP-006-04`, `GAP-006-05`):**
   - Unify `invert_complex_matrix` in `src/recursion.rs` so $1 \times 1$, $2 \times 2$, and $N \ge 3$ all enforce scale-relative invertibility: for $N \ge 3$, compute the singular values (or LU pivot and norm-1 reciprocal condition estimate) of $M_k = I - H_{\text{fb},k}$ in `f64` and return `Err(AutodiffError::Message)` whenever $\kappa^{-1}(M_k) \le 10^{-12}$ or any entry is non-finite.
   - In `src/time_iir.rs`, check input finiteness up front, provide direct $O(N)$ sequential slice kernels (`ltv_one_pole_forward_into`, `ltv_one_pole_backward_into`) that avoid power-of-two padding and `0.0 * Inf = NaN` tree-product corruption on single-threaded CPU execution, and guard non-finite intermediate affine compositions in the Blelloch scan when $|a[n]| > 1$.

### 3.2 Zero-allocation `_into` execution and `TransferModule` wiring { #performance-design }

1. **Direct caller-buffer writes without `mem::replace` eviction (`GAP-006-06`, `GAP-006-07`):**
   - Remove `std::mem::replace(&mut self.work_grad_input, ArrayD::zeros(IxDyn(&[])))` from `Biquad`, `SosFilter`, and `Recursion`. Implement `forward_into`, `backward_into`, and `backward_params_only` across all sixteen `DiffModule<T>` implementations plus `Shell<T>` (implementing `DiffModule<T>` for `Shell<T>` as well), writing outputs directly into caller-provided `DiffTensor<T>` buffers resized once via a zero-allocation shape-comparison helper (comparing axis slices directly without `input_shape.to_vec()`).
   - Rewrite allocating `forward` and `backward` methods as thin wrappers allocating one destination `DiffTensor` and delegating to `forward_into` and `backward_into`.
2. **Preallocated SOS VJP, diagonal equalizer fast paths, FFT plan fields, and DAG arenas (`GAP-006-08`, `GAP-006-09`):**
   - Add a reusable `SosVjpScratch<T>` struct holding `db`, `da`, `pair_needs_safe_vjp`, `pair_nonzero_b_count`, and `prefix`, stored inside `SosFilter`, `Biquad`, and `ParallelBiquad` so `sos_coefficient_vjp_with_basis` allocates zero heap memory after its first call.
   - Replace per-call `SosFilter::new` allocation in `GraphicEq::forward`, `ParametricEq::forward`, and `SvFilter::forward` with direct evaluation against cached or preallocated coefficient buffers, using diagonal $O(M C (K + B))$ 3-D evaluation for `GraphicEq` and `ParametricEq` instead of dense $O(M C^2 (K + B))$ zero-padded MIMO evaluation.
   - Store `Arc<FftPlans<T>>` directly inside `Fft`, `Ifft`, `FftAntiAlias`, and `IfftAntiAlias` on construction so `forward_into` and `backward_into` bypass the global `FFT_PLAN_CACHE_*` `Mutex`.
   - Equip `Graph<T>` with persistent per-node activation and cotangent `DiffTensor<T>` slots populated via child `forward_into` and `backward_into` calls (`Graph::forward_into`, `Graph::backward_into`).
3. **First-class `TransferModule<T>` integration (`GAP-006-09`):**
   - Implement `TransferModule<T>` on `ZContour<T>` for `Gain`, `ParallelGain`, `Delay`, `ParallelDelay`, `Matrix`, `Biquad`, `ParallelBiquad`, `SosFilter`, `GraphicEq`, `ParametricEq`, and `SvFilter`, and allow `Recursion` and `Shell::get_freq_response` to evaluate child `(M, C_out, C_in)` transfer matrices directly without fabricating `(C_in, M, C_in)` identity-spectrum batches.

### 3.3 Cross-architecture SIMD parity and panic-ratchet reduction { #simd-and-panics }

* **SIMD parity (`GAP-006-10`):** Keep `copy_real_parts_scalar` and `store_real_as_complex_scalar` compiled unconditionally on all targets in `src/fft/misc.rs` and test direct parity against `FftScalar::copy_real_parts` and `FftScalar::store_real_as_complex` (which dispatch to NEON on `aarch64`) across lengths $0, 1, 2, 3, 7, 15, 16, 257, 4096$ and non-unit scale factors.
* **Panic-ratchet paydown (`GAP-006-12`):** Add non-panicking `try_new` / `try_*` constructors and time-domain/implicit slice adjoints returning `Result<_, AutodiffError>`, replace production `.expect(...)` calls on ndarray contiguity with strided fallback branches or structured errors, and convert `.unwrap()`/`.expect()` calls in `crates/math-autodiff/examples/*.rs` and `benches/biquad_bench.rs` to `Result` returns so `scripts/guardrails/panic_ratchet.py . --update` ratchets `math-autodiff` strictly downward.

## 4. Verification and benchmark gates { #verification }

Every phase in [tasks.md](tasks.md) is gated by the following reproducible commands executed from `/Volumes/home_tmp/src/all_of_sotf/math-audio`:

1. **Focused red-to-green unit, property, and allocation tests:**
   ```bash
   cargo test -p math-autodiff --release
   cargo test -p math-autodiff --doc
   ```
2. **Wolfram Engine golden cross-validation (`17` `math-autodiff` oracle cases):**
   ```bash
   cargo test -p math-qa --release --test qa_contract \
     --test wolfram_autodiff_gradients --test wolfram_autodiff_bandpass \
     --test wolfram_ad_adamw_beta_edge --test wolfram_ad_biquad_f32_dc_cache \
     --test wolfram_ad_biquad_variants --test wolfram_ad_fft_ifft_endpoints \
     --test wolfram_ad_householder_scale --test wolfram_ad_implicit_diode_edge \
     --test wolfram_ad_loss_edge_scales --test wolfram_ad_optim_scales \
     --test wolfram_ad_peq_endpoint_margin --test wolfram_ad_peq_nonfinite \
     --test wolfram_ad_recursion_2x2_scale --test wolfram_ad_recursion_wide_rect \
     --test wolfram_ad_sos_pole_scaling --test wolfram_ad_sos_vjp_scaling \
     --test wolfram_ad_svf_f32_stability
   ```
3. **Full crate QA ladder (`fmt`, strict `clippy`, `76%` `llvm-cov` ratchet, 6 examples, and Criterion `--quick` bench):**
   ```bash
   just qa-autodiff
   ```
4. **Panic-ratchet and Spec-Kit governance checks:**
   ```bash
   python3 scripts/guardrails/panic_ratchet.py .
   python3 ../scripts/release/check_speckit.py
   ```

---

## Annex A: Glossary and acronyms { #annex-a-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-dag"></a>**DAG** | Directed Acyclic Graph. Acyclic dependency ordering across SOTF layers and multi-branch `Graph<T>` topologies. | [Section 2](#constitution-check) |
| <a id="glossary-dsp"></a>**DSP** | Digital Signal Processing. Discrete-time audio filtering, spectral transformation, and circuit modeling. | [Section 1](#technical-context) |
| <a id="glossary-ftz"></a>**FTZ** | Flush-to-Zero. Thread-local CPU floating-point control mode flushing subnormals to zero. | [Section 2](#constitution-check) |
| <a id="glossary-ift"></a>**IFT** | Implicit Function Theorem. Root differentiation solving $(\partial F/\partial v)^T \lambda = g_v$ at converged circuit states. | [Section 1](#technical-context) |
| <a id="glossary-iir"></a>**IIR** | Infinite Impulse Response. Recursive rational filter structures in frequency and time domains. | [Section 1](#technical-context) |
| <a id="glossary-ipc"></a>**IPC** | Inter-Process Communication. Local socket, pipe, or shared-memory transport across OS processes. | [Section 2](#constitution-check) |
| <a id="glossary-lti"></a>**LTI** | Linear Time-Invariant. Transfer-matrix audio modules evaluated on a complex $z$-plane contour. | [Section 1](#technical-context) |
| <a id="glossary-ltv"></a>**LTV** | Linear Time-Varying. Sample-varying recursive difference equations in `time_iir`. | [Section 3.1](#numerical-design) |
| <a id="glossary-simd"></a>**SIMD** | Single Instruction, Multiple Data. Architecture-specific vector intrinsics (`NEON` on `aarch64`). | [Section 2](#constitution-check) |
| <a id="glossary-sos"></a>**SOS** | Second-Order Section. Cascaded biquadratic rational filter stages. | [Section 2](#constitution-check) |
| <a id="glossary-vjp"></a>**VJP** | Vector-Jacobian Product. Reverse-mode adjoint gradient contraction. | [Section 2](#constitution-check) |
