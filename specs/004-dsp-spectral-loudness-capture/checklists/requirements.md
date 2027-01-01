# Requirements quality checklist: `004-dsp-spectral-loudness-capture`

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Specification:** [../spec.md](../spec.md)
* **Plan:** [../plan.md](../plan.md)
* **Tasks:** [../tasks.md](../tasks.md)

## 1. Specification completeness and technology agnosticism { #spec-quality }

- [x] **CHK-001 (Technology-agnostic prose, Rule SK-5):** `spec.md` expresses spectral calibration, Cauchy-Riemann phase integration, Wiener median separation, perceptual loudness/psychoacoustic equations, Tikhonov matrix conditioning, and Cramér-Rao capture bounds in pure domain language without Rust type/module/trait names, Cargo features, or CPU intrinsics.
- [x] **CHK-002 (Prioritized testable user stories):** Section 2 of `spec.md` defines four prioritized stories (`P1` and `P2`) covering spectral/room diagnostics, streaming Short-Time Fourier Transform ([STFT](#glossary-stft))/phase/subspace analysis, perceptual loudness/psychoacoustics/Crosstalk Cancellation ([CTC](#glossary-ctc)), and multi-microphone Time Difference of Arrival ([TDOA](#glossary-tdoa))/resampling/Direction of Arrival ([DOA](#glossary-doa)), plus five explicit edge cases.
- [x] **CHK-003 (Traceable functional requirements):** `FR-001` through `FR-011` map directly to reverse-engineered signatures, mathematical invariants, and remediation items in `contracts/dsp-spectral-loudness-and-capture.md`.
- [x] **CHK-004 (Quantitative measurable outcomes):** `SC-001` through `SC-005` specify exact verification thresholds (`0` steady-state allocations on streaming analyzers/resamplers, all `38` `math-dsp` Wolfram manifest tolerances, `0` non-finite/callback panics, Criterion hot-path benchmarks, and $\ge 82\%$ line coverage).

## 2. Constitutional, numerical, and performance governance { #constitutional-quality }

- [x] **CHK-005 (Layer 1 isolation, Principle 1):** `plan.md` confirms `math-dsp` remains isolated at Layer 1 (`math-dsp` -> `math-iir-fir` only).
- [x] **CHK-006 (Callback safety and real-IFFT fault tolerance, Tier 0 Principle 2 & Rule T0-3):** `GAP-004-01` flags the `RealFftProcessor::inverse` / `BatchedRealFftProcessor::inverse_all` callback panic when DC or Nyquist bins acquire imaginary residues, with `T001` and `T005` closing it alongside zero-allocation `stats_alloc` assertions.
- [x] **CHK-007 (Finiteness and conditioning discipline, Principle 2 & Rule MA-1):** `GAP-004-02`, `GAP-004-03`, and `GAP-004-04` document the `+120 dB` `TruePeakDetector` floor jump, `EbuR128` album-gating `NaN` inconsistency, `total_cmp` `NaN`-argmax arrival corruption in `rir_waterfall`/`rir_wavelet`, `esprit` SVD and $\ln(0)$ edge cases, $\kappa(H)^2$ normal-equation conditioning loss in `binaural_matrix`, and 3D rotation failure in `MicArray::is_coplanar`.
- [x] **CHK-008 (Cache locality, inner-loop vectorization, and FFT workspace reuse):** `GAP-004-05` and `GAP-004-06` address frame-major pointer chasing in `TonalTransientSeparator`, inner-loop phase-weight mixing in `CommonClockResampler::process_into`, sticky oversized FFT execution in `GammatoneBankState::compute_analytic`, redundant complex-on-real FFTs, and unbounded thread-local caches.
- [x] **CHK-009 (Sizing and red-to-green task ordering, Rule SK-4 & Tier 0 Principle 5):** `tasks.md` contains `12` unchecked tasks (`<= 15` limit), scopes `1` crate (`<= 3` limit), and orders failing tests (`T001` to `T004`) strictly before production fixes (`T005` to `T009`) and verification gates (`T010` to `T012`).

---

## Annex A: Notes { #annex-a-notes }

* All remediations preserve existing public types and function signatures in `crates/math-dsp`, maintaining drop-in compatibility with `autoeq`, `sotf-capture`, `sotf-daw`, and `sotf`.
* All five Markdown files in `specs/004-dsp-spectral-loudness-capture/` pass `audit_doc.py` with `0` issues and `check_speckit.py` validation.

## Annex B: Glossary and acronyms { #annex-b-glossary }

| Term | Expansion and definition |
| :--- | :--- |
| <a id="glossary-ctc"></a>**CTC** | Crosstalk Cancellation. Multi-speaker regularized binaural inverse filtering. |
| <a id="glossary-doa"></a>**DOA** | Direction of Arrival. Unit 3D acoustic source direction estimated from microphone-array pair delays. |
| <a id="glossary-stft"></a>**STFT** | Short-Time Fourier Transform. Windowed hop-stepped time-frequency transform. |
| <a id="glossary-tdoa"></a>**TDOA** | Time Difference of Arrival. Sub-sample propagation or clock delay between two signals. |
