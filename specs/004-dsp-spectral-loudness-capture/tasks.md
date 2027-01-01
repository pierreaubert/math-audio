# Tasks: Spectral analysis, loudness, psychoacoustics, and capture hardening

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Crate:** `math-dsp`
* **Plan:** [plan.md](./plan.md)
* **Specification:** [spec.md](./spec.md)

## Phase 1: Failing regression, conditioning, and zero-allocation tests (Red) { #phase-1-red }

All Phase 1 tasks add failing tests reproducing `GAP-004-01` through `GAP-004-06` prior to editing production modules in `crates/math-dsp/src/` (Tier 0 Principle 5).

- [X] T001 Add failing Short-Time Fourier Transform ([STFT](#glossary-stft)) and hot-path allocation/regression tests in `crates/math-dsp/src/stft/tests.rs` and `crates/math-dsp/tests/fdn_fdw_tonal.rs` verifying `DualWindowStft::process_block` and `BatchedRealFftProcessor::inverse_all` do not panic when callbacks leave non-zero imaginary residues on Direct Current ([DC](#glossary-dc)) and Nyquist bins (`GAP-004-01`), `TonalTransientSeparator::set_mask_power(+Inf)` stays finite (`GAP-004-05`), and `SpectrumAnalyzer::welch_into`, `DualWindowStft::process_block`, `RtpghiProcessor::process_frame_into`, and `TonalTransientSeparator::process` perform `0` heap allocations under `stats_alloc`.
- [X] T002 Add failing loudness and psychoacoustic regression tests in `crates/math-dsp/tests/loudness_psycho.rs` reproducing the `+120 dB` discontinuity at `1e-12` and `NaN`/`+Inf` latching in `true_peak::TruePeakDetector` (`GAP-004-02`), `NaN` block dropping in `EbuR128::gating_block_count_and_energy` / `compute_album_gain_pooled` / peak trackers (`GAP-004-02`), `iso226_spl_for_phon(1000.0, NaN)` and `ecma_critical_bandwidth_hz(+Inf)` edge cases (`GAP-004-04`), and oversized Fast Fourier Transform ([FFT](#glossary-fft)) execution in `GammatoneBankState::compute_analytic` after a large `prepare()` (`GAP-004-06`).
- [X] T003 Add failing non-finite and numerical-conditioning tests in `crates/math-dsp/tests/audit_regressions.rs` and `crates/math-dsp/src/binaural_matrix/tests.rs` covering `waterfall_grid_at` on `sample_rate = +Inf` and `NaN` impulse samples (`GAP-004-03`), `wavelet_heatmap` `NaN` argmax (`GAP-004-03`), `esprit` and `subband_instantaneous_frequency` on `NaN` signals/rates and `num_snapshots == 0` (`GAP-004-03`), `compute_waveform` on `1e20` amplitudes (`GAP-004-03`), `fir_complex_response` on `sample_rate <= 0` (`GAP-004-04`), and `solve_weighted_regularized_inverse_bin` with ill-conditioned $\beta = 0$, multi-position condition numbers, and `NaN` matrices/`max_gain_db` (`GAP-004-04`).
- [X] T004 Add failing acoustic-capture geometry and scale tests in `crates/math-dsp/src/capture_array.rs` and `crates/math-dsp/src/capture_tdoa.rs` verifying `MicArray::is_coplanar` returns `true` for vertical ($x = 0$) and $45^{\circ}$-tilted planar 4-mic arrays (`GAP-004-04`), `check_geometry` rejects `NaN`/negative tolerances, `estimate_chirp_tdoa` succeeds at $10^{-20}$ signal amplitude (`GAP-004-06`), `estimate_sro_cross_spectrum_phase_slope` and `detect_onset_sta_lta_kurtosis` reject `NaN`/`Inf` inputs (`GAP-004-03`), and `CommonClockResampler::process_into` performs `0` heap allocations.

## Phase 2: Production numerical correctness and performance fixes (Green) { #phase-2-green }

- [X] T005 Remediate `GAP-004-01` and `GAP-004-05` (STFT & tonal/transient) in `crates/math-dsp/src/stft/{real_fft_processor.rs,batched_real_fft_processor.rs,dual_window_stft.rs}` and `crates/math-dsp/src/tonal_transient.rs`: project DC and even-Nyquist imaginary residues to `0.0` before real inverse FFT, pre-scale `synthesis_window` by `1/N` and vectorize `DualWindowStft` windowing and two-slice overlap-add via `simd::{window_mul_simd_inplace,scale_add_simd}`, flatten `TonalTransientSeparator::time_history` to bin-major `Vec<f32>` with single-pass frame sanitization, and clamp `set_mask_power` to finite `[0.1, 64.0]`.
- [X] T006 Remediate `GAP-004-02` in `crates/math-dsp/src/true_peak.rs` and `crates/math-dsp/src/ebur128/{ebu_r128.rs,true_peak_detector.rs}` plus `crates/math-dsp/src/replaygain.rs`: fix `TruePeakDetector` linear floor threshold to `1e-6` (`-120.0 dB`), sanitize non-finite samples, double `history` to a 24-element `f64` array to remove all `48` `% 12` modulo divisions per sample, and propagate `NaN` contamination consistently across `EbuR128` album-gating queries, `compute_album_gain_pooled`, and peak trackers.
- [X] T007 Remediate `GAP-004-03` across `crates/math-dsp/src/{rir_waterfall.rs,rir_wavelet.rs,esprit.rs,instantaneous_frequency.rs,waveform.rs}`: enforce finite positive `sample_rate` and finite input sample checks before argmax/FFT/Singular Value Decomposition ([SVD](#glossary-svd)), guard `num_snapshots == 0` in `estimate_model_order`, switch `waterfall_grid_at` to `RealFftPlanner::<f64>` with reused scratch, parallelize `rir_wavelet` frequency rows via `rayon::par_iter`, and accumulate `compute_waveform` chunk energy in `f64`.
- [X] T008 Remediate `GAP-004-04` and `GammatoneBankState` sizing (`GAP-004-06`) in `crates/math-dsp/src/binaural_matrix/{solve.rs,transfer_matrix_bin.rs}`, `crates/math-dsp/src/response.rs`, and `crates/math-dsp/src/psychoacoustics/{iso226.rs,gammatone_bark.rs}`: validate finiteness in binaural Crosstalk Cancellation ([CTC](#glossary-ctc)) solvers, solve via Hermitian Cholesky with stacked SVD/QR fallback and multi-position condition-number reporting, evaluate `fir_complex_response` via Horner's rule with finite `sample_rate` checks, guard `NaN`/`+Inf` in `iso226_spl_for_phon` and `ecma_critical_bandwidth_hz`, and dispatch `GammatoneBankState::compute_analytic` on `needed_fft` rather than sticky `cached_fft_size`.
- [X] T009 Remediate `GAP-004-04` (capture geometry), `GAP-004-05` (polyphase resampler), and `GAP-004-06` (FFT/correlation paths) in `crates/math-dsp/src/{capture_array.rs,capture_resample.rs,capture_tdoa.rs}` and `crates/math-dsp/src/analysis/{compute.rs,plan.rs,estimate.rs}`: implement 3D rotation-invariant plane-thickness coplanarity in `MicArray::is_coplanar`, hoist `predicted_delay` out of `delay_and_sum_power`, factor `(1 - mix) * dot(lo, x) + mix * dot(hi, x)` outside the 129-tap loop in `CommonClockResampler::process_into`, add `f64` scale normalization + real-FFT scratch reuse to `estimate_chirp_tdoa` and `cross_correlate_envelope` (fusing analytic Hilbert bin weights), stream `estimate_sro_cross_spectrum_phase_slope` with bounded memory and finiteness guards, vectorize Welch windowing via `simd::window_mul_simd`, and bound `WELCH_BUFFER_CACHE` entries.

## Phase 3: Wolfram golden QA, Criterion benchmarks, and ratchet verification { #phase-3-verify }

- [X] T010 Run all `math-dsp`-owned Wolfram golden tests in `crates/math-qa` (`wolfram_fft_peak`, `wolfram_third_octave_spl`, `wolfram_third_octave_partition`, `wolfram_waterfall_spots`, `wolfram_morlet_spots`, `wolfram_windowed_fr`, `wolfram_smooth_response`, `wolfram_average_response`, `wolfram_group_delay`, `wolfram_clarity_spectrum`, `wolfram_tukey_window`, `wolfram_iso226_contours`, `wolfram_bark_inverse`, `wolfram_zwicker_sharpness`, `wolfram_geometric_mean`, `wolfram_capture_tdoa`, `wolfram_capture_array`, and all `wolfram_dsp_*` spectral/loudness/psychoacoustic tests) and verify zero allowance drift against `crates/math-qa/validation-manifest.toml`.
- [X] T011 Run Criterion benchmark suites `cargo bench -p math-dsp --bench audit_hot_paths`, `cargo bench -p math-dsp --bench welch_spectrum`, and `cargo bench -p math-dsp --bench audio_features` to confirm throughput gains on `welch_into_48k_4096`, `stft_identity`, `tonal_separation`, and `capture_resampling`.
- [X] T012 Execute `just qa-dsp` (`cargo fmt --check`, `cargo clippy -p math-dsp --all-targets -- -D warnings`, release unit/integration/doc tests, `simd-fuzzer`, `wav2csv`, Criterion `--quick`, and `82%` `cargo llvm-cov` line-coverage gate) and verify `math-dsp` counts against `guardrails/panic-baseline.json` (single source for `unwrap_used`/`expect_used`/`indexing_slicing`/`panic` counts) via `scripts/guardrails/panic_ratchet.py`. Baseline ratified in 7bfff42 (guardrails/panic-baseline.json).

---

## Requirement traceability { #requirement-traceability }

Gap(s) are derived by semantically matching each requirement in spec.md section 3 and section 4 to the baseline gaps in spec.md section 5 (`GAP-004-01` through `GAP-004-06`). Task(s) are derived from the gap citations already present on each task line above (a task covers the requirements of the gaps it cites). Phase 3 tasks `T010` through `T012` verify the measurable outcomes; the outcome rows below mark the plausibly verifying Phase 3 task as Phase 3 verification (`T010` covers the Wolfram golden accuracy outcome, `T011` covers the throughput outcome, and `T012` covers the allocation, panic-elimination, coverage, and panic-ratchet outcomes by re-running those suites).

| Requirement | Gap(s) | Task(s) |
| :--- | :--- | :--- |
| FR-001 | GAP-004-06 | T002, T004, T008, T009 |
| FR-002 | GAP-004-06 | T002, T004, T008, T009 |
| FR-003 | GAP-004-01 | T001, T005 |
| FR-004 | GAP-004-05 | T001, T005, T009 |
| FR-005 | GAP-004-03 | T003, T004, T007 |
| FR-006 | GAP-004-03, GAP-004-06 | T002, T003, T004, T007, T008, T009 |
| FR-007 | GAP-004-02 | T002, T006 |
| FR-008 | GAP-004-02 | T002, T006 |
| FR-009 | GAP-004-04, GAP-004-06 | T002, T003, T004, T008, T009 |
| FR-010 | GAP-004-04 | T002, T003, T004, T008, T009 |
| FR-011 | GAP-004-03, GAP-004-04, GAP-004-05, GAP-004-06 | T001, T002, T003, T004, T005, T007, T008, T009 |
| SC-001 | GAP-004-01, GAP-004-05, GAP-004-06 | T001, T004, T005, T009, T012 (Phase 3 verification) |
| SC-002 | GAP-004-02, GAP-004-03, GAP-004-04, GAP-004-06 | T002, T003, T004, T006, T007, T008, T009, T010 (Phase 3 verification) |
| SC-003 | GAP-004-01, GAP-004-02, GAP-004-03, GAP-004-04 | T001, T002, T003, T004, T005, T006, T007, T008, T009, T012 (Phase 3 verification) |
| SC-004 | GAP-004-01, GAP-004-05, GAP-004-06 | T001, T002, T004, T005, T008, T009, T011 (Phase 3 verification) |
| SC-005 | baseline-compliant (no gap) | T012 (Phase 3 verification) |

## Annex A: Sizing compliance { #annex-a-sizing }

* **Crates touched:** `1` (`math-dsp`, with read-only verification in `math-qa`), complying with the Tier 1 limit of at most `3` crates.
* **Total tasks:** `12` (`T001` through `T012`), complying with the Tier 1 Rule SK-4 limit of at most `15` tasks.
* **Red-to-green ordering:** `T001` through `T004` land failing regression and zero-allocation tests before production implementation tasks `T005` through `T009` and verification gates `T010` through `T012`.

## Annex B: Glossary and acronyms { #annex-b-glossary }

| Term | Expansion and definition |
| :--- | :--- |
| <a id="glossary-ctc"></a>**CTC** | Crosstalk Cancellation. Regularized binaural transfer-matrix inversion in `crates/math-dsp/src/binaural_matrix/`. |
| <a id="glossary-dc"></a>**DC** | Direct Current. Zero-frequency (`k = 0`) real-valued Fourier bin. |
| <a id="glossary-fft"></a>**FFT** | Fast Fourier Transform. $O(N \log N)$ discrete Fourier transform algorithm. |
| <a id="glossary-stft"></a>**STFT** | Short-Time Fourier Transform. Windowed hop-stepped Fourier transform in `crates/math-dsp/src/stft/`. |
| <a id="glossary-svd"></a>**SVD** | Singular Value Decomposition. Orthogonal matrix factorization used for conditioning and subspace estimation. |
