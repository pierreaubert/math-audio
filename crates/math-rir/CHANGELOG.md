# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.7.0] - 2026-12-24

### Added
- Adaptive `T20` reverberation decay metric (`compute_adaptive_t20_td`) in `metrics::{decay_curve,iso3382_metrics}`.
- `25 Hz` sub-band MIMO LSCF modal estimator (`modal_lscf`) with `0.5 Hz` voting and `50 Hz` Tikhonov + MAD outlier rejection.
- Continuous spatial kernel ridge regression (`continuous_krr`, `Cs-KRR`) with `Si(x)` kernel and RFF/block fallback for `N > 12,000`.

## [0.6.17] - 2026-12-13

### Fixed
- `BandpassWorkspace` now zero-pads 250 ms at both ends before
  filtfilt (as the STI caller already did). Odd reflection of an RIR
  starting at the direct arrival invented a constant pre-step whose
  ringing peaked 52x the true zero-phase band peak (0.398 vs the
  Parseval value 0.00759 for the 250 Hz octave at 48 kHz). Proven by
  the `math-qa.bands-edge.v1` Wolfram case. The
  `bandpass_dc_is_suppressed` unit test now measures the settled
  middle of a 1 s record, since zero-extension correctly rings at
  the record edges.

## [0.5.15] - 2026-12-06

### Fixed
- Normalized Abel–Huang echo density in `estimate_mixing_time` by `erfc(1/sqrt(2))` (`~0.3173`), passed computed `mixing_time_samples` into `detect_reflections`, and enforced `end >= onset` in `build_segments`.
- Truncated ISO 3382 `C50`/`C80`/`D50`/`Ts` energy integration at the Lundeby `noise_cutoff_sample`.

### Added & Performance
- Added NNLS multi-slope room decay estimation (`multi_slope::estimate_multi_slope_decay`) with joint stationary noise-floor modeling.
- Binned squared octave energy in `analyze_sti` and decimated the 30 Hz lowpassed envelope in `analyze_stipa_direct` before demodulation.

## [Unreleased]

### Fixed
- Noise cutoff now uses Lundeby-style iterative refinement with a pre-fit
  SNR gate (15 dB) instead of the ±20 ms Chu approximation, so T30 on
  noisy/short RIRs no longer fits noise.
- `linear_fit_indexed` centers the time base per fit window to reduce
  subtractive cancellation in late windows.
- `report::early_reflection_table` now measures envelope-peak prominence
  topographically (expand left to higher ground, valley is the minimum
  over that interval, 3 ms horizon). A fixed narrow valley both missed
  merged reflections and admitted smoothing-ripple crests on decay tails.

### Added
- `sti_direct` module (`requirements-stipa-direct-math-audio.md`):
  direct-method STIPA scoring of a recorded test signal
  (`analyze_stipa_direct` with optional loopback reference), sharing
  the `sti` module's transmission-index and Annex A helpers. Without a
  reference, depths compare against the 0.55 sent depth of the
  `math-dsp` STIPA generator; a loopback reference is preferred
  because it cancels generator coloration and sideband cutting.
- `Iso3382Metrics::quality_verdict()` returning an `Iso3382QualityVerdict`
  (`usable`, `decay_fits_valid`, `finite_metric_count`, `issues`),
  aggregating the NaN-sentinel and r² acceptance checks into one verdict
  so callers no longer assemble fit thresholds themselves.
- Per-band ISO 3382 metrics wired through the `bands` filterbank
  (octave/third-octave with per-band fit quality).
- `report` module with RoomEQ report primitives (`req-math-audio-report.md`):
  `reflection_table` (1–8 kHz bandpass → envelope/peak picking < 15 ms
  post-direct with gain vs direct, time→distance at c = 343 m/s, first-dip
  frequency, and comb ripple) and `t60_batch` (batched octave-band T60 over
  63 Hz–16 kHz with T30→T20→EDT fit policy and per-band validity flags
  including a B·T60 ≥ 8 filter-ring guard).

## [0.5.14] - 2026-10-31

### Fixed
- `DecayCurve::fit_db_range` rejects window fits with r² < 0.95 (the
  ISO 3382-1 acceptance threshold), so double-slope decays and late
  reflection clusters inside the window no longer yield a biased
  single-slope reverberation time. The omitted-tail headroom estimate
  now uses the slower of the full-window and upper-half decay rates.
- `analyze_iso3382_bands` bounds live band workspaces by worker
  parallelism instead of allocating one retained context per band;
  results and band order are unchanged. The 36 bytes/sample retained
  workspace model is asserted by the allocation tests.

## [0.5.13] - 2026-10-18

### Fixed
- Decay fits reject insufficient tail-energy headroom even when a truncated
  record produces a high r². The documented 10 dB check returns no fit instead
  of a biased T30; it does not claim to compensate missing decay energy.

### Performance and tests
- Band filtering borrows reusable filtfilt output without an intermediate copy.
- `DecayWorkspace::compute` retains and lends curve samples across calls;
  internal ISO analysis uses the borrowed result.
- `analyze_iso3382_bands_with_pool` bounds concurrent long-record workspaces.
- Added duration/SNR/rate/gain regressions, long-record allocation accounting,
  pool equivalence tests, and record-length/pool-size benchmarks.

## [0.5.12]

### Added
- `sti::analyze_sti`: full indirect IR-only STI using IEC 60268-16:2020
  Annex A weighting and redundancy, octave-band energy MTF, apparent SNR
  limited to ±15 dB, 14 × 7 modulation/TI values and octave MTI. Invalid
  input, inadequate Nyquist coverage and missing band energy return errors.
  Operational noise, auditory masking and hearing thresholds are not applied.
- Analytical exponential/echo, impulse, gain/time-shift invariance, input
  validation and full octave-filter exponential-decay regressions.

## [0.5.6] - 2026-05-30

### Added
- Added `SsirResult::direct_sound_doa()` for callers that need the detected
  direct-sound direction without indexing the first segment.
- Added `schroeder_curve()` as a public direct-sound-anchored convenience
  wrapper around `DecayCurve::from_rir`.

### Fixed
- `detection::find_direct_sound_toa` now follows the SSIR 11 dB rule using
  unsuppressed local maxima in time order, so a stronger nearby reflection can
  no longer hide the earlier direct arrival through min-distance suppression.
- Short-RIR direct-sound fallback now prefers the earliest sample when absolute
  peak magnitudes tie.
- Plateau local maxima now report the first plateau sample, avoiding a
  one-sample-late bias on broadened arrivals.
- LER reflection detection now excludes the direct-sound window from the local
  median and can emit multiple local maxima from the same analysis window,
  leaving TOA/DOA validation to merge only non-distinct candidates.
- Reflection merging now re-checks the previous neighbor after replacing an
  event with a higher-energy later event, removing order-dependent leftovers.

### Changed
- Clarified LER window behavior, the peak-relative onset heuristic, and the
  Abel-Huang echo-density mixing-time documentation.

### Tests
- Added regression coverage for direct-sound min-distance suppression,
  short-RIR ties, plateau peaks, same-window reflections, merge re-anchoring,
  direct-sound DOA access, and the public Schroeder curve helper.

## [0.5.5] - 2025-05-13

### Added
- **ISO 3382 room-acoustic metrics** (`metrics.rs`). Computes reverberation
  time (EDT, T20, T30), clarity (C50, C80), definition (D50), and centre
  time (Ts) from a measured RIR. Each fitted reverberation time carries an
  `r²` so callers can flag non-linear decays (coupled rooms, noise-dominated
  tails). Time integration is anchored at the detected direct-sound arrival
  to keep pre-trigger silence out of the result.
- **Octave-band and third-octave-band analysis** (`bands.rs`). ISO/IEC 61260
  centre frequencies plus zero-phase Butterworth bandpasses (HP ∘ LP cascade
  through `filtfilt`), parallelised per band via rayon.

### Fixed
- `detection::find_direct_sound_toa`: peak-suppression order corrected.
  Previously returned the *first* peak above `−11 dB` in time order, which
  let an early pre-blip shadow the actual direct-sound peak. Now returns the
  **earliest peak within a 1 dB tie band of the global maximum**.
- `compute_bformat_doa`: documented the `+I/|I|` sign convention used for
  first-order Ambisonics pseudo-intensity DOA and added plane-wave test
  fixtures (`+X`, `+Y`) that verify it.

### Performance
- `compute_bformat_doa`: cut allocation count from ~8 large `Vec`s per call
  to 0 in the no-filter branch and 2 per channel in the filter branch.

### Tests
- Added 10 ISO 3382 unit tests: linear-fit primitive, Schroeder
  monotonicity, T20/T30/EDT against synthetic exponential decay, anechoic
  D50/C50/C80, closed-form clarity on a uniform-energy RIR, empty-input
  handling, `fit_is_valid` threshold.
- Added 5 band-filter tests: log-symmetric edges, DC suppression, in-band
  pass-through, out-of-band rejection (> 40 dB), octave dispatch smoke test.
- Added 4 review-driven tests: plane-wave B-format DOA from `+X` and `+Y`;
  `find_direct_sound_toa` tie-band behaviour on two synthetic peak fixtures.
- All 43 lib tests + 1 doctest pass; clippy clean with `-D warnings`.

## [0.5.4] - 2025-05-13

### Fixed
- `segmentation::build_segments`: Fixed short-segment merge logic. The condition `i > 1`
  incorrectly exempted the first reflection from merging; changed to `i > 0` so that only
  the direct sound is always kept, matching the documented behavior.
- `detection::find_direct_sound_toa`: Signals with fewer than 3 samples now fall back
  to the global maximum instead of returning `None`, allowing very short RIRs to be analyzed.
- `detection::median_of`: NaN values no longer corrupt the median. Non-finite values
  are partitioned out before sorting; if no finite values remain, `NaN` is returned.

### Tests
- Added `test_first_reflection_merged_when_too_short` (segmentation).
- Added `test_find_direct_sound_toa_short_rir` (detection).
- Added `test_median_of_with_nan` (detection).
- All 27 lib tests + 1 doctest pass; clippy clean.

## [0.5.3] - 2025-05-13

### Performance
- Local Energy Ratio windows now run in parallel.
- Echo-density windows are computed in parallel.
- Reflection onset refinement is parallelized.
- SRIR B-format channel filtering and DOA vector generation now use Rayon.
- Added Rayon dependency.

## [0.5.2] - 2025-05-13

### Fixed
- Bumped math crates to 0.5: iir-fir now also works with f32, rir is band limited and linear phase.
- Moved many functions from sotf-host to math-dsp and math-iir-fir.
