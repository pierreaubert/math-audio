# Implementation plan: Spectral analysis, loudness, psychoacoustics, and capture hardening

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Crate:** `math-dsp` (`crates/math-dsp`)
* **Specification:** [spec.md](./spec.md)
* **Contract:** [contracts/dsp-spectral-loudness-and-capture.md](./contracts/dsp-spectral-loudness-and-capture.md)

## 1. Technical context { #technical-context }

`math-dsp` (`math_audio_dsp` v0.7.0, Rust 2024 edition, toolchain `1.92.0`) implements the spectral analysis, time-frequency processing, International Telecommunication Union ([ITU](#glossary-itu)) BS.1770-4 / European Broadcasting Union ([EBU](#glossary-ebu)) R128 / ReplayGain 2.0 loudness metering, International Organization for Standardization ([ISO](#glossary-iso)) 226:2023 and European Computer Manufacturers Association ([ECMA](#glossary-ecma)) 418-2 psychoacoustics, binaural Crosstalk Cancellation ([CTC](#glossary-ctc)) matrix inversion, and multi-microphone Time Difference of Arrival ([TDOA](#glossary-tdoa)), resampling, and Direction of Arrival ([DOA](#glossary-doa)) capture primitives for the SOTF ecosystem.

Code audit across `analysis/`, `response.rs`, `stft/`, `rtpghi/`, `tonal_transient.rs`, `esprit.rs`, `instantaneous_frequency.rs`, `fdw.rs`, `rir_early_late.rs`, `rir_waterfall.rs`, `rir_wavelet.rs`, `ebur128/`, `binaural_loudness/`, `replaygain.rs`, `true_peak.rs`, `audio_features/`, `psychoacoustics/`, `binaural_matrix/`, `capture_tdoa.rs`, `capture_resample.rs`, `capture_array.rs`, `waveform.rs`, and `benches/{audit_hot_paths,welch_spectrum,audio_features}.rs` identified six high-impact numerical correctness and performance gaps (`GAP-004-01` through `GAP-004-06`).

## 2. Constitution check { #constitution-check }

Tier 0 constitution: `all_of_sotf/.specify/memory/constitution.md` v1.1.0 (superproject root). Rule ids such as SK-4/T0-x resolve there.

Compliance of the `004-dsp-spectral-loudness-capture` baseline and planned changes against Tier 0 (`all_of_sotf/.specify/memory/constitution.md` v1.0.0) and Tier 1 (`math-audio/.specify/memory/constitution.md` v1.0.0) governance is recorded below.

| Governance rule | Baseline status | Audit evidence and remediation plan |
| :--- | :--- | :--- |
| **Tier 0 Principle 1 & Tier 1 Principle 1:** Layer 1 zero-upward dependency isolation | **Pass** | `math-dsp` depends solely on `math-iir-fir` within `math-audio` and introduces zero upward SOTF, UI, audio driver, or network dependencies. |
| **Tier 0 Principle 2 & Rule T0-3:** Real-time callback zero-allocation and panic prohibition | **Gap flagged** | `SpectrumAnalyzer::welch_into`, `RtpghiProcessor::process_frame_into`, `TonalTransientSeparator::process`, and `CommonClockResampler::process_into` allocate zero heap bytes, but `RealFftProcessor::inverse` and `BatchedRealFftProcessor::inverse_all` panic via `.expect("FFT inverse failed")` inside `DualWindowStft::process_block` whenever a callback leaves imaginary residue on DC or Nyquist bins (`GAP-004-01`). Remediated in `T005`. |
| **Tier 0 Principle 3:** Defense-in-depth untrusted input bounds | **Gap flagged** | `waterfall_grid_at` panics on `sample_rate = +Inf` (`next_power_of_two` overflow), `esprit` passes `NaN`/`Inf` into `nalgebra::SVD`, and thread-local `WELCH_BUFFER_CACHE` / Fast Fourier Transform ([FFT](#glossary-fft)) planner caches grow without an entry cap on arbitrary buffer lengths (`GAP-004-03`, `GAP-004-06`). Remediated in `T006` and `T009`. |
| **Tier 0 Principle 4 & Rule T0-2:** Reproducible pins and standalone workspace builds | **Pass** | `math-dsp` and `math-qa` build and pass standalone with pinned workspace dependencies. |
| **Tier 0 Principle 5:** Red-to-green verification and TokenSave navigation | **Pass** | Audited via TokenSave MCP (`tokensave_status`, `tokensave_files`, `tokensave_read`), and `tasks.md` schedules failing regression and allocation tests (`T001` to `T004`) ahead of production fixes (`T005` to `T009`). |
| **Tier 1 Principle 2 & Rule MA-1:** Finite-input validation and deterministic non-finite handling | **Gap flagged** | `TruePeakDetector` exhibits a `+120 dB` jump at `1e-12` and latches `+Inf`/`NaN` (`GAP-004-02`), `EbuR128` album-gating helpers drop `NaN` blocks instead of surfacing `NaN` (`GAP-004-02`), `rir_waterfall` and `rir_wavelet` select `NaN` as direct-sound arrival via `total_cmp` (`GAP-004-03`), and `binaural_matrix`, `response`, `iso226`, and `ecma_critical_bandwidth_hz` miss finiteness guards (`GAP-004-04`). Remediated in `T005` to `T008`. |
| **Tier 1 Principle 2 & Rule MA-2:** Thread-affine `!Send` + `!Sync` Flush-to-Zero ([FTZ](#glossary-ftz)) guards | **Pass** | Owned by `simd::ScopedFtz` (verified compliant in companion spec `003-dsp-realtime-dynamics-simd`). |
| **Tier 1 Principle 3 & Rule MA-3:** Cross-architecture Single Instruction, Multiple Data ([SIMD](#glossary-simd)) parity and `x86-64-v2` floor | **Pass** | Reuses `math_audio_dsp::simd` runtime-dispatched kernels (`window_mul_simd`, `window_mul_simd_inplace`, `scale_add_simd`) in `DualWindowStft` and `compute_welch_spectrum_into` without introducing raw target-specific intrinsics outside `simd/`. |
| **Tier 1 Principle 4 & Rule MA-4:** Bounded solvers and analytical gradients | **Not applicable** | Owned by `math-optimisation` and `math-autodiff` (`optim` track). |

## 3. Architecture, numerical invariants, and performance design { #architecture }

All modifications preserve existing public signatures in `crates/math-dsp` so downstream workspaces require no API migration.

1. **Fault-tolerant real IFFT and vectorized modulo-free DualWindowStft (`GAP-004-01`):**
   * In `RealFftProcessor::inverse` and `BatchedRealFftProcessor::inverse_all`, enforce real symmetry on endpoint bins by setting `freq[0].im = 0.0` (and `freq[fft_size / 2].im = 0.0` when `fft_size.is_multiple_of(2)`) immediately before `process_with_scratch`, preventing `realfft::FftError::InputValues` panics during arbitrary STFT callbacks.
   * In `DualWindowStft::new`, fold the `1.0 / analysis_size as f32` IFFT normalization factor directly into `synthesis_window` once at construction. In `analyze`, replace the scalar loop with `simd::window_mul_simd_inplace(&mut self.fft.time_buffer, &self.analysis_window)`. In `synthesize_in_place`, multiply `self.fft.time_buffer` by `self.synthesis_window` in place via `simd::window_mul_simd_inplace` and accumulate into `self.output_accum` across at most two contiguous slices (`output_read_pos..end1` and `0..rem`) via `simd::scale_add_simd(..., 1.0)` (or vector addition), eliminating $N_a$ 64-bit modulo divisions per hop.
2. **Continuous `-120 dB` true-peak floor, doubled FIR history, and EBU R128 NaN parity (`GAP-004-02`):**
   * In `crates/math-dsp/src/true_peak.rs`, sanitize non-finite inputs (`let sample = if sample.is_finite() { sample } else { 0.0 }`), align the decibel floor threshold to `1e-6` (`if linear <= 1e-6 { -120.0 } else { (20.0 * linear.log10()).max(-120.0) }`) in both `process` and `peak_db`, and replace the 12-element `f64` `history` array with a doubled 24-element `f64` buffer (`history[pos] = x`, `history[pos + 12] = x`) so all four 12-tap polyphase dot products read contiguous `&history[next_pos..next_pos + 12]` slices with zero modulo operations.
   * In `crates/math-dsp/src/ebur128/ebu_r128.rs` and `true_peak_detector.rs`, return `None` from `gating_block_count_and_energy` when any block in `self.gating_blocks` is `NaN`, retain `NaN` sentinels in `gating_blocks_above_absolute_gate` (and reject `NaN` blocks in `compute_album_gain_pooled` by returning `None`), and propagate `NaN` into `sample_peak` / `prev_sample_peak` / `true_peak_detector` when an input sample is `NaN`.
3. **Finiteness validation across RIR diagnostics, subspace estimators, and waveform (`GAP-004-03`):**
   * Add `!sample_rate.is_finite() || sample_rate <= 0.0` and `ir.iter().any(|s| !s.is_finite())` guards returning empty/error outputs across `waterfall_grid`, `waterfall_grid_at`, `wavelet_heatmap_impl`, `esprit`, `analytic_signal`, `instantaneous_frequency`, `subband_instantaneous_frequency`, `estimate_sro_cross_spectrum_phase_slope`, and `detect_onset_sta_lta_kurtosis` (plus `!sta_lta_threshold.is_finite()`).
   * Guard `num_snapshots == 0` in `esprit::estimate_model_order` (returning `0`), and accumulate chunk squares in `f64` after filtering non-finite samples in `waveform::compute_waveform`.
4. **Conditioned multi-position CTC inversion, 3D coplanarity, and Horner FIR response (`GAP-004-04`):**
   * In `binaural_matrix::solve_weighted_regularized_inverse_bin`, validate finiteness of all `TransferMatrixBin::values`, `target`, and `max_gain_db` (`Some(db)` requires `db.is_finite()`), solve the Hermitian positive-definite normal system via Cholesky when well-conditioned and fall back to stacked SVD/QR on $\begin{bmatrix} \sqrt{w_p} H_p \\ \sqrt{\beta} I \end{bmatrix}$ when Cholesky fails or $\beta = 0$ is near-singular (preventing $\kappa(H)^2$ loss), and compute `MatrixInverseBin.condition_number` from the singular values of the stacked multi-position weighted operator $\sum_p w_p H_p^{\mathsf{H}} H_p$ ($\sqrt{\lambda_{\max} / \lambda_{\min}}$).
   * In `capture_array::MicArray::is_coplanar(tol_m)`, return `false` when `!tol_m.is_finite() || tol_m < 0.0`, return `true` when `positions.len() <= 3`, and for $M \ge 4$ compute the centroid-centered $3 \times 3$ scatter matrix or orthogonal plane thickness $2\sqrt{\lambda_{\min} / M}$ (or max signed distance to the minor eigenvector plane $\le \text{tol}_m$) so coplanarity holds under arbitrary 3D rotations, and reject `!tol_samples.is_finite() || tol_samples < 0.0` in `check_geometry`.
   * In `response.rs`, guard `!biquad.srate.is_finite() || biquad.srate <= 0.0` and `!sample_rate.is_finite() || sample_rate <= 0.0` (returning `Complex64::new(f64::NAN, f64::NAN)` or `0.0` on singular denominator), evaluate `fir_complex_response` via a single `z_inv = Complex64::from_polar(1.0, -omega)` and Horner's backward recurrence ($1$ `sin_cos` call instead of $N$), and add `phon.is_finite()` and `z.is_finite()` guards in `iso226_spl_for_phon` and `ecma_critical_bandwidth_hz`.
5. **Bin-major tonal/transient layout, factored polyphase resampler, and FFT workspace discipline (`GAP-004-05`, `GAP-004-06`):**
   * Flatten `TonalTransientSeparator::time_history` into bin-major `Vec<f32>` of length `num_bins * time_kernel_size` plus a single `sanitized_frame: Vec<f32>` of length `num_bins` so `compute_time_median(bin)` copies a contiguous `K_t`-float slice from L1 cache and `compute_freq_median(bin)` slices `&self.sanitized_frame[start..end]` with zero redundant `is_finite` checks, while clamping `set_mask_power` to finite `[0.1, 64.0]`.
   * Refactor `CommonClockResampler::process_into` to compute two contiguous `129`-tap dot products `dot_lo` and `dot_hi` and combine `dot_lo * one_minus_mix + dot_hi * mix` outside the inner loop (`33%` fewer floating-point operations and clean auto-vectorization).
   * In `GammatoneBankState::compute_analytic`, cache forward/inverse plans per power-of-two `needed_fft` (up to `18` slots) while slicing `&mut self.analytic_fft_buf[..needed_fft]` so `prepare(max_n)` retains zero-allocation capacity without forcing oversized FFTs on smaller frames.
   * Use `simd::window_mul_simd` in `compute_welch_spectrum_into`, fuse analytic Hilbert bin weighting directly into `cross_correlate_envelope` (eliminating `2` of `5` FFTs), add `f64` max-abs pre-scaling and `RealFftPlanner` + scratch reuse to `estimate_chirp_tdoa` and `waterfall_grid_at`, stream `estimate_sro_cross_spectrum_phase_slope` using a flat `stride * bins` ring buffer, hoist `predicted_delay` outside the sample loop in `delay_and_sum_power`, parallelize `rir_wavelet` frequency rows with `rayon::par_iter`, and cap `WELCH_BUFFER_CACHE` to `16` distinct FFT sizes.

## 4. Verification and benchmark gates { #verification }

1. **Unit, integration, allocation, and property suites:**
   * `cargo test -p math-dsp --lib --release`
   * `cargo test -p math-dsp --tests --release` (including `stats_alloc` zero-allocation tests for `SpectrumAnalyzer::welch_into`, `DualWindowStft::process_block`, `RtpghiProcessor::process_frame_into`, `TonalTransientSeparator::process`, `TruePeakDetector::process`, `GammatoneBankState::compute_analytic`, and `CommonClockResampler::process_into`)
2. **Manifest-pinned Wolfram golden suite (`crates/math-qa`):**
   * Execute every `math-dsp`-owned Wolfram test in `crates/math-qa/tests/`: `wolfram_fft_peak`, `wolfram_third_octave_spl`, `wolfram_third_octave_partition`, `wolfram_waterfall_spots`, `wolfram_morlet_spots`, `wolfram_windowed_fr`, `wolfram_smooth_response`, `wolfram_average_response`, `wolfram_group_delay`, `wolfram_clarity_spectrum`, `wolfram_tukey_window`, `wolfram_iso226_contours`, `wolfram_bark_inverse`, `wolfram_zwicker_sharpness`, `wolfram_geometric_mean`, `wolfram_capture_tdoa`, `wolfram_capture_array`, and all `wolfram_dsp_*` spectral/loudness/psychoacoustic/RTPGHI/Wiener/FDW/WAV tests.
3. **Criterion benchmarks, coverage ratchet (`82%`), and panic-baseline verification:**
   * `cargo bench -p math-dsp --bench audit_hot_paths` (`welch_into_48k_4096`, `capture_resampling`, `stft_identity`, `tonal_separation`)
   * `cargo bench -p math-dsp --bench welch_spectrum` and `cargo bench -p math-dsp --bench audio_features`
   * `just qa-dsp` (`cargo fmt --check`, `cargo clippy -p math-dsp --all-targets -- -D warnings`, `simd-fuzzer`, `wav2csv`, `x86_64` `+avx2` pass, Criterion `--quick`, and `cargo llvm-cov --fail-under-lines 82`)
   * `python3 ../scripts/guardrails/panic_ratchet.py` verifying `guardrails/panic-baseline.json` compliance.

---

## Annex A: Glossary and acronyms { #annex-a-glossary }

| Term | Expansion and definition |
| :--- | :--- |
| <a id="glossary-ctc"></a>**CTC** | Crosstalk Cancellation. Multi-position regularized binaural inverse filtering in `crates/math-dsp/src/binaural_matrix/`. |
| <a id="glossary-doa"></a>**DOA** | Direction of Arrival. Least-squares 3D plane-wave source direction estimator in `crates/math-dsp/src/capture_array.rs`. |
| <a id="glossary-ebu"></a>**EBU** | European Broadcasting Union. Broadcast loudness standard EBU R128 implemented in `crates/math-dsp/src/ebur128/`. |
| <a id="glossary-ecma"></a>**ECMA** | European Computer Manufacturers Association. ECMA-418-2 hearing-model standard in `crates/math-dsp/src/psychoacoustics/`. |
| <a id="glossary-fft"></a>**FFT** | Fast Fourier Transform. Forward and inverse Fourier transform planners and scratch workspaces across `math-dsp`. |
| <a id="glossary-ftz"></a>**FTZ** | Flush-to-Zero. Thread-local CPU floating-point subnormal suppression mode. |
| <a id="glossary-iso"></a>**ISO** | International Organization for Standardization. ISO 226:2023 and ISO 3382 acoustic standards implemented in `math-dsp`. |
| <a id="glossary-itu"></a>**ITU** | International Telecommunication Union. ITU-R BS.1770-4 and BS.775 loudness and downmix standards. |
| <a id="glossary-simd"></a>**SIMD** | Single Instruction, Multiple Data. Runtime-dispatched vector kernels in `crates/math-dsp/src/simd/`. |
| <a id="glossary-tdoa"></a>**TDOA** | Time Difference of Arrival. Sub-sample delay estimator in `crates/math-dsp/src/capture_tdoa.rs`. |
