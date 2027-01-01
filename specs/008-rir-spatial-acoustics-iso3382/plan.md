# Implementation plan: `math-rir` acoustic correctness, numerical guards, and workspace performance

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Spec:** [spec.md](spec.md)
* **Contract:** [contracts/rir-ssir-and-iso3382.md](contracts/rir-ssir-and-iso3382.md)

## 1. Technical context { #technical-context }

* **Target crate:** `crates/math-rir` (`math_rir` v0.7.0, Rust Edition 2024, pinned toolchain `1.92.0`).
* **Internal and external dependencies:** Depends internally on `math-iir-fir` (`filtfilt::FiltfiltWorkspace`, `BiquadCoefficients`, `peq_butterworth_highpass`, `peq_butterworth_lowpass`) and externally on `nalgebra`, `num-complex`, `rayon`, and `rustfft`, with `criterion`, `proptest`, and `stats_alloc` in `[dev-dependencies]`.
* **Downstream ecosystem impact:** Consumed by Layer 2 `autoeq` (`roomeq-engine` and `roomeq-workflow` for Spatial Segmentation of Impulse Response ([SSIR](#glossary-ssir)), early-reflection tables, batched $T_{60}$, indirect Speech Transmission Index ([STI](#glossary-sti)), Multiple-Input Multiple-Output ([MIMO](#glossary-mimo)) Least-Squares Complex Frequency ([LSCF](#glossary-lscf)), and Kernel Ridge Regression ([KRR](#glossary-krr))) and Layer 3 `sotf-capture` (adaptive $T_d$, indirect STI, direct Speech Transmission Index for Public Address Systems ([STIPA](#glossary-stipa)), SSIR, and KRR). All remediations preserve existing public function signatures so no Tier 0 cross-submodule breaking contract is required before hardening.

## 2. Constitution check { #constitution-check }

Tier 0 constitution: `all_of_sotf/.specify/memory/constitution.md` v1.1.0 (superproject root). Rule ids such as SK-4/T0-x resolve there.

| Rule / Principle | Status | Verification and baseline assessment |
| :--- | :---: | :--- |
| Tier 0 Principle 1: Submodule boundary and Directed Acyclic Graph ([DAG](#glossary-dag)) ownership (`T0-1`) | Pass | `math-rir` resides in Layer 1 `math-audio` with zero upward dependencies; public signatures remain backward-compatible for `autoeq` and `sotf-capture` |
| Tier 0 Principle 2: Real-time audio callback safety (`T0-3`) | Pass | `math-rir` provides offline post-capture analysis on worker threads, and `BandAnalysisContext` / `DecayWorkspace` support zero-allocation warm execution |
| Tier 0 Principle 3: Defense-in-depth security boundaries | Pass | Pure in-memory numerical library with zero network, Inter-Process Communication ([IPC](#glossary-ipc)), or filesystem I/O; untrusted float buffers require finite-input hardening below |
| Tier 0 Principle 4: Reproducible pins and standalone builds (`T0-2`) | Pass | Compiles and passes `just qa-rir` standalone inside `math-audio` with zero unpinned Git dependencies |
| Tier 0 Principle 5: Red-to-green verification and TokenSave navigation (`T0-4`) | Pass | Audited via TokenSave code-graph tools; `tasks.md` orders failing regression, non-finite, Nyquist, and allocation tests ahead of fixes |
| `math-audio` Principle 1: Layer 1 zero-upward dependency isolation | Gap flagged | `Cargo.toml` obeys acyclic `math-iir-fir -> math-rir` flow, but `crates/README.md:67` erroneously documents `math-rir (independent)` (`RIR-G7`) |
| `math-audio` Principle 2 & Rule `MA-1`: Finite-input validation and denormal thread safety | Gap flagged | `compute_iso3382_metrics`, `schroeder_curve`, `early_reflection_table`, `analyze_t60_octaves`, and band Nyquist filters miss `!sample_rate.is_finite()`, non-finite Room Impulse Response ([RIR](#glossary-rir)) samples, `NaN` band centers, and above-Nyquist broadband passthrough (`RIR-G1`, `RIR-G2`, `RIR-G3`); no thread-local Flush-to-Zero ([FTZ](#glossary-ftz)) guards modified (`MA-2` N/A) |
| `math-audio` Principle 3 & Rule `MA-3`: Cross-architecture Single Instruction, Multiple Data ([SIMD](#glossary-simd)) parity and baseline floor | Pass | Pure scalar `f32`/`f64` and `rayon` data-parallel loops with deterministic tolerances across `arm64` and `x86_64-v2` |
| `math-audio` Principle 4 & Rule `MA-4`: Bounded solver termination and gradient verification | Pass | Lundeby cutoff capped at 6 rounds, Non-Negative Least Squares ([NNLS](#glossary-nnls)) coordinate descent capped at 4,000 sweeps, LSCF orders bounded by `LscfConfig`; no `math-autodiff` operators (`MA-4` N/A) |

## 3. Architecture, numerical invariants, and performance design { #architecture }

### 3.1 Finite-input and Nyquist boundary hardening (`RIR-G1`, `RIR-G2`, `RIR-G3`) { #design-finiteness }

1. **Unified finite entry predicate:** Introduce an internal `is_valid_rir(rir: &[f32], sample_rate: f64) -> bool` helper verifying `!rir.is_empty() && sample_rate.is_finite() && sample_rate > 0.0 && rir.iter().all(|s| s.is_finite())`. Apply it at the top of `compute_iso3382_metrics`, `schroeder_curve`, `analyze_rir`, `early_reflection_table`, and `analyze_t60_octaves`, and extend `analyze_srir` to verify finiteness across all four B-format channels (`W`, `X`, `Y`, `Z`) when `channels.len() >= 4` and channel lengths match.
2. **Strict fractional-octave Nyquist gate:** In `analyze_iso3382_bands_with_contexts` and `compute_adaptive_t20_td_octaves`, require `fc.is_finite() && fc > 0.0 && sample_rate.is_finite() && sample_rate > 0.0` before computing `(f_low, f_high) = width.bandedges(fc)`, and reject any band with `!f_low.is_finite() || !f_high.is_finite() || f_low <= 0.0 || f_high >= nyquist`.
3. **Eliminating above-Nyquist broadband passthrough:** Separate the intentional `order == 0` broadband passthrough used by `analyze_iso3382_with_workspace` from out-of-band frequency rejection in `BandpassWorkspace::process` and `reflection_bandpass`. When `order > 0` and `!sample_rate.is_finite() || sample_rate <= 0.0 || !fc.is_finite() || fc <= 0.0 || f_low >= nyquist * 0.99`, resize `output` to `rir.len()` filled with `0.0` rather than returning the unfiltered broadband waveform.
4. **Overflow-safe millisecond conversion:** Update `SsirConfig::ms_to_samples` to return `0` whenever `!ms.is_finite() || ms <= 0.0 || !self.sample_rate.is_finite() || self.sample_rate <= 0.0`, and clamp `(ms * self.sample_rate / 1000.0).round()` against `usize::MAX as f64` while removing the `.max(1.0)` denominator distortion in `analyze.rs`.

### 3.2 Zero-allocation hot paths and parallel octave reuse (`RIR-G4`, `RIR-G5`) { #design-performance }

1. **Streaming zero-allocation `find_direct_sound_toa`:** Because $20 \log_{10}(|x| / x_{\max}) \ge -11.0$ holds if and only if $|x| \ge x_{\max} \cdot 10^{-11/20}$ (`0.281_838_293_126_445_37`), compute `peak_abs` in one SIMD-autovectorizable pass, compute `amp_threshold = peak_abs * 0.281_838_293_126_445_37`, and scan `rir` once in $O(N)$ streaming plateau order to return the first local maximum of `|x|` satisfying `|x| >= amp_threshold`. This removes two $O(N)$ heap allocations and $N$ transcendental `log10` evaluations from every broadband and per-band International Organization for Standardization ([ISO](#glossary-iso)) 3382 call, making warm `analyze_iso3382_with_workspace` completely allocation-free.
2. **In-place onset search and linear-time LER median:** Replace the per-reflection `Vec<f64>` allocation in `segmentation::find_onset_after` with a direct two-line scalar check (`peak_energy = (rir[toa] as f64).powi(2)`, scan `start..=toa` for `(rir[i] as f64).powi(2) >= 0.1 * peak_energy`), and replace `values[..valid_len].sort_by(...)` in `detection::misc::median_of` with `select_nth_unstable_by` ($O(W)$ quickselect, averaging the maximum of the lower partition for even `valid_len`).
3. **Workspace-backed `early_reflection_table_with_workspace`:** Extend `BandpassWorkspace` with a `process_edges(rir, f_low, f_high, sample_rate, order) -> &[f32]` method sharing the existing `coeff_cache`, `scratch`, `FiltfiltWorkspace<f64>`, and `output` buffers, and compute the centered boxcar envelope via a sliding window accumulator instead of allocating `rect`, `prefix`, and `envelope` vectors on each call.
4. **Parallel `compute_adaptive_t20_td_octaves` and reusable STIPA envelope workspace:** Dispatch `compute_adaptive_t20_td_octaves` across a worker-bounded `BandAnalysisContext` pool (matching `analyze_iso3382_bands`), and hoist one `FiltfiltWorkspace<f64>` plus one reusable `squared: Vec<f64>` outside the 7-band loop in `sti_direct::analyze_stipa_direct`.

### 3.3 Production panic-site elimination (`RIR-G6`) { #design-panic-free }

* In `segmentation.rs:68-69, 144`: replace `refined_onsets.last().unwrap()` and `refined_events.last().unwrap()` by tracking `(mut last_onset, mut last_event_idx)` in local scalar variables, and remove `window.last().unwrap()` via the in-place `rir[toa]` energy read.
* In `continuous_krr.rs:945`: replace `.expect("blocks non-empty")` with pattern matching on `blocks.iter().min_by(...)` returning `0.0` when `blocks` is empty.
* In `modal_lscf.rs:260`: replace `self.cached_fft.as_ref().expect(...)` with `get_or_insert_with` returning `&mut Arc<dyn Fft<f64>>` and cloning without fallible unwrap.

## 4. Verification and benchmark gates { #verification }

1. **Per-crate quality ladder (`just qa-rir`):**
   * `cargo fmt -p math-rir -- --check`
   * `cargo clippy -p math-rir --all-targets -- -D warnings`
   * `cargo test -p math-rir --lib --release`, `cargo test -p math-rir --tests --release`, and `cargo test -p math-rir --doc`
   * `CARGO_PROFILE_RELEASE_OPT_LEVEL=0 cargo llvm-cov -p math-rir --summary-only --release --fail-under-lines 94 --ignore-filename-regex 'rustlib/src/rust|registry/src'`
2. **Instrumented allocation gate (`tests/workspace_allocations.rs`):** Assert `0` heap allocations on warm `analyze_iso3382_with_workspace` and warm `BandpassWorkspace::process` + `DecayWorkspace::compute` at $N = 480\,000$, and assert worker-bounded retained bytes on 21-band `analyze_iso3382_bands` and `compute_adaptive_t20_td_octaves`.
3. **Wolfram reference validation (`math-qa`):** Run all eight `math-rir` Wolfram tests (`wolfram_schroeder_t60`, `wolfram_comb_first_dip`, `wolfram_comb_ripple`, `wolfram_bands_edge`, `wolfram_sti`, `wolfram_rir_sti_direct`, `wolfram_rir_multi_slope`, `wolfram_rir_ssir_edge_cases`) plus `qa_contract`.
4. **Criterion benchmark gate:** Run `cargo bench -p math-rir --bench iso3382 -- --quick` to confirm throughput improvement from zero-allocation `find_direct_sound_toa` across broadband, 8-band octave, 21-band third-octave, and workspace-pool matrices.
5. **Panic-baseline ratchet:** Verify zero production `unwrap_used` and `expect_used` in `crates/math-rir/src/` (outside `#[cfg(test)]`) and ratchet `guardrails/panic-baseline.json` downward.

---

## Annex A: Glossary and acronyms { #annex-a-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-dag"></a>**DAG** | Directed Acyclic Graph. Four-layer dependency ordering across SOTF repositories. | [Section 2](#constitution-check) |
| <a id="glossary-ftz"></a>**FTZ** | Flush-to-Zero. CPU control-register mode flushing subnormal floats to zero on real-time audio threads. | [Section 2](#constitution-check) |
| <a id="glossary-ipc"></a>**IPC** | Inter-Process Communication. Socket, pipe, or shared-memory transport across OS processes. | [Section 2](#constitution-check) |
| <a id="glossary-iso"></a>**ISO** | International Organization for Standardization. Standards body for ISO 3382 room-acoustic metrics. | [Section 3.2](#design-performance) |
| <a id="glossary-krr"></a>**KRR** | Kernel Ridge Regression. Continuous spacetime Helmholtz pressure-field solver in `continuous_krr.rs`. | [Section 1](#technical-context) |
| <a id="glossary-lscf"></a>**LSCF** | Least-Squares Complex Frequency. Sub-band modal pole-residue identification solver in `modal_lscf.rs`. | [Section 1](#technical-context) |
| <a id="glossary-mimo"></a>**MIMO** | Multiple-Input Multiple-Output. Synchronized multi-source, multi-receiver RIR array modal formulation. | [Section 1](#technical-context) |
| <a id="glossary-nnls"></a>**NNLS** | Non-Negative Least Squares. Constrained multi-slope decay solver in `multi_slope.rs`. | [Section 2](#constitution-check) |
| <a id="glossary-rir"></a>**RIR** | Room Impulse Response. Sampled acoustic impulse response buffer. | [Section 2](#constitution-check) |
| <a id="glossary-simd"></a>**SIMD** | Single Instruction, Multiple Data. Vector CPU instruction execution (`NEON`, `SSE4.2`, `AVX2`). | [Section 2](#constitution-check) |
| <a id="glossary-ssir"></a>**SSIR** | Spatial Segmentation of Impulse Response. Early-reflection segmentation pipeline. | [Section 1](#technical-context) |
| <a id="glossary-sti"></a>**STI** | Speech Transmission Index. Indirect modulation-transfer intelligibility metric in `sti.rs`. | [Section 1](#technical-context) |
| <a id="glossary-stipa"></a>**STIPA** | Speech Transmission Index for Public Address Systems. Direct dual-modulated test-signal scorer in `sti_direct.rs`. | [Section 1](#technical-context) |
