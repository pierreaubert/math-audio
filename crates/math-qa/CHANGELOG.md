# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.8] - 2026-12-13

### Added
- 16 Wolfram cases from the 2026-12-13 bug-fix sweep, each failing on
  the pre-fix code and passing after (except group-delay, which pins
  the dense-grid differentiation strategy at the public boundary; its
  two production call sites are pinned by failing-pre-fix in-crate
  tests in math-dsp), with live-regenerated goldens:
  dynamics-static, smoother-recurrence, halfband-response,
  windowed-fr, bands-edge, delaunay-bbox, warped-guard,
  kirkeby-window, smooth-response, shelf-q, autodiff-bandpass,
  third-octave-partition, phase-interp, de-min-population,
  group-delay, voronoi-collinear. `test_functions` gained 10 points
  (ackley_n2, levy_n13, xin_she_yang_n3, perm_d_beta, ridge).
- `math-delaunay` added as a dev-dependency for the new geometry cases.

## [0.5.6] - 2026-12-06

### Added
- Four new Wolfram Engine cross-validation oracles, checked-in goldens,
  manifest entries, and comparison tests closing the audit coverage gaps:
  - `math-qa.adaa2-tent-kernel.v1` (`adaa2_tent_kernel.wls`): symbolic `tanh`
    `F1`/`F2` antiderivatives (`HermiteAdaaTable`) and direct `NIntegrate` of
    the continuous-time tent kernel (`math-dsp::adaa::adaa2_tanh`).
  - `math-qa.filters-edge-cases.v1` (`filters_edge_cases.wls`): exact
    bilinear-transformed odd-order Butterworth LP/HP (orders 1, 3, 5) plus
    `FirPhase::Minimum` and 3-way `MultibandFirCrossover` invariants.
  - `math-qa.analog-circuits.v1` (`analog_circuits.wls`): `FindRoot`
    verification of trapezoidal RC Shockley diode clippers (`WdfDiodeClipper`,
    `DkCircuit::rc_shunt_nonlinear`) and the Koren 12AX7A plate load line
    (`TriodeStageModel::plate_curve_table`).
  - `math-qa.autodiff-gradients.v1` (`autodiff_gradients.wls`): symbolic
    Mathematica `D[...]` verification of `biquad_backward_tdf2` and damped
    `Delay::with_alias_decay_db` analytical gradients.
- Expanded `math-qa.test-functions.v1` (`test_functions.wls`) from 4 to 9
  benchmark functions (15 points), adding `katsuura`, `pinter`,
  `xin_she_yang_n4`, `expanded_griewank_rosenbrock`, and
  `binh_korn_constraint1`.
- Non-Wolfram systems QA gates (`tests/systems_qa_gates.rs`) covering
  `FftAntiAlias -> IfftAntiAlias` full-vector round-trips, `Delay` cache
  invalidation on sign flip, COBYLA negative objectives, LM active box bounds,
  L-SHADE convergence, Abel–Huang diffuse-tail mixing time, and multi-slope
  decay separation.
- Capture QA oracles go multi-rate (schema 2): `capture_tdoa.wls` and
  `capture_array.wls` emit one C1/C4/C5/C6/C3 block per rate (6, 12,
  44.1, 48, 88.2, 96 kHz) with rate-scaled bands and tones; comparison
  tests loop over every rate entry. C2 stays single-entry: pure
  sample-domain arithmetic with no rate input.
## [0.5.5] - 2026-10-31

### Fixed
- `verify_result_records` rejects a record whose `max_rel_error`
  exceeds its recorded tolerance; the self-reported `pass` flag alone
  no longer certifies a comparison.

## [0.5.4] - 2026-10-18

### Fixed
- Missing selected Wolfram executables or required goldens fail comparisons;
  successful test exits can no longer conceal missing references.
- The validation manifest includes both capture comparison targets.

### Added
- `verify-qa-results` and `qa-mathqa-records` require exactly one successful,
  well-formed comparison record for each manifest case during full QA.
- Regression tests cover missing references and incomplete/duplicate/invalid
  comparison records.

## [0.5.3] - 2026-09-23

### Added
- Kautz correction QA case (`req-math-audio-kautz.md`, shipped in 0.1.3):
  `kautz_correction.wls` (direct z-domain dry-plus-bank response at
  44.1/48/96 kHz) with checked-in engine golden and the
  `wolfram_kautz_correction` comparison test, including a
  streamed-impulse DTFT leg against oracle values.

### Changed
- Re-versioned 0.1.3 → 0.5.3 to align with the workspace 0.5 line; no
  functional changes.

## [0.1.2] - 2026-09-22

### Added
- Capture QA cases (`req-math-audio-capture.md`): `capture_tdoa.wls`
  (direct-summation C1 offsets, C2 skew arithmetic, C4 bound evaluation)
  and `capture_array.wls` (LinearSolve C5 DOA, C6 scale calibration,
  direct textbook C3 interpolation) with checked-in engine goldens and
  `wolfram_capture_tdoa` / `wolfram_capture_array` comparison tests.

## [0.1.1] - 2026-09-22

### Added
- Hermetic harness unit tests: golden load/skip/corrupt branches,
  fixture-engine live-runner tests (last-JSON-line parsing, missing
  binary, failing engine, non-JSON output), assert diagnostics, and
  golden-dir override resolution.

### Changed
- `reference`/`run_wolfram_script` split into env-wired thin wrappers
  over explicit `reference_with`/`run_wolfram_script_with` entry points
  so every branch is unit-testable without the live engine.
- Coverage ratchet raised 70 → 90 (lib at 98% lines).

## [0.1.0] - 2026-09-22

### Added
- Initial `math-qa` crate: Wolfram Engine cross-validation harness
  (`rel_error` metrics, live/golden reference loader, `QA_RESULT:`
  emitter) with 9 manifest cases covering biquad/SVF responses, FFT
  peak, Schroeder/T30, M1 comb dip, M2 third-octave SPL, M4 waterfall
  spots, M5 Morlet spots, and optimisation test functions.
