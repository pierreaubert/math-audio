# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.9] - 2026-12-13

### Fixed
- `HalfBand2x::downsample` paired the even polyphase branch with the
  same-pair odd sample instead of the previous one: the implemented
  filter was missing the `z^-1` in `H(z) = Ae(z^2) + z^-1 Ao(z^2)`,
  passing 0.94 at 0.30 F_up where the design gives 0.040. Proven by
  the `math-qa.halfband-response.v1` Wolfram case (allpass-branch
  phase closed form vs measured sine gain, error 1.5e-15).
- Corrected the documented response of the 4+4 coefficient set
  (was "~95 dB stopband, 8th-order elliptic"): measured flat to
  0.20 F_up, -3.01 dB at 0.25 F_up, about -28 dB at 0.30 F_up.

## [0.5.7] - 2026-12-06

### Fixed
- Replaced 200-term `dilog_neg` with Landen's identity to eliminate ADAA2 zero-crossing discontinuities.
- Added causal center delay offset in `DefectState` to prevent ring-buffer wrap clicks.
- Used ULP-aware settle tolerance in `ControlSmoother` for `|target| >= 16.0`.
- Fixed `fit_hammerstein` LM `jacobian_epsilon` for `f32` evaluation and fixed-length spectral residuals.
- Applied Hammerstein `pre_filters` in SIMD batch path, propagated `TapeModel` setters to prepared channels, and fixed `HysteresisState::JilesAtherton` pinning gate and susceptibility.
- Fixed `ConsolePreampModel` asymmetry/silence envelope, `DiodeClipperModel` fallback current, clamped FD span, negative drive clip, and upgraded `TriodeStageModel` 8 Hz coupling HPFs to `Biquad<f64>`.

### Added & Performance
- Added port-adapted Wave Digital Filter primitives (`wdf`) and const-generic Nodal DK-Method engine (`dk`).
- Added precomputed cubic Hermite ADAA1/ADAA2 lookup tables (`hermite_lut`) with `DryDelayAligner`, wired into `TriodeStageModel`.
- Added `StatefulAdaaDiodeClipper` with optional 1-tap AA-IIR HF compensation (`stateful_adaa`), zero-allocation polyphase `HalfBand2x`/`Oversampler4x` (`oversample`), physical $V/f$ `FaradayCoreModel` (`faraday`), and Novak `SynchronizedSweep` single-FFT Hammerstein deconvolution (`swept_sine` + `fitting::initialize_hammerstein_from_sweep`).
- Skipped disabled `DefectState` per-sample work, used single-`exp` analytic Newton in `DiodeClipperModel`, and cached linear dB gains in `ControlSmoother::advance_db_gain` across all models.

## [Unreleased]

### Tests
- Driven small-callback performance test: the absolute 25% callback
  budget (work, wall median, p95, worst) is now enforced only with
  `MATH_AUDIO_ENFORCE_REALTIME=1` on calibrated/isolated runners.
  Shared CI runners vary several-fold in single-thread throughput
  (the diode clipper's 12-channel/32-frame CPU median measures ~3x
  slower on `ubuntu-latest` than on a desktop CPU, sustained across
  median/p95/worst rather than scheduling noise), which made the
  tight budget fail despite the models meeting it on target
  hardware. A hard ceiling of one full callback period remains
  enforced everywhere, so solver blowups are still caught.

## [0.5.6] - 2026-10-31

### Fixed
- Driven small-callback performance test asserts the wall-clock median
  against the 25% callback budget by default; p95 and worst-sample
  wall deadlines remain opt-in via `MATH_AUDIO_ENFORCE_REALTIME=1`
  for isolated runners.

## [0.5.5] - 2026-10-18

### Fixed
- Triode load-line solving uses an analytic derivative and safeguarded Newton
  steps inside a maintained root bracket. Large grid transitions no longer
  exhaust rail-to-rail restarts and hold an incorrect previous plate value;
  the original residual tolerance and iteration cap remain unchanged.
- Added independent f64 bisection and derivative checks alongside the driven
  small-buffer CPU budget that exposed the slow/failing transitions.
- Tone-stack automation builds identical channel coefficients once per frame,
  retaining independent capacitor/defect histories. A bit-exact independent-mono
  comparison covers smoothed changes, reset, and structural value-set changes.

### Tests
- Added an independent f64 harmonic waveform and complex-DFT oracle across
  rates, levels, drive, frequencies, and ten harmonic/alias components.
- Allocation checks include the first prepared callback, 32/64/128/256 frames,
  parameter changes, reset, driven input, and denormal tails.
- Callback tests report wall and thread CPU timing separately, enforcing the
  25% work budget in uninstrumented release builds, including small buffers.
  `MATH_AUDIO_ENFORCE_REALTIME=1` additionally enforces wall deadlines on an
  isolated runner. Linux/macOS use the current-thread CPU clock; other platforms
  retain wall-time enforcement. The SIMD report also times the portable compiler
  baseline without inhibiting its vectorization.

## [0.5.4] - 2026-09-27

### Added
- `fitting`: documented capture-fit-validate loop with numeric acceptance
  thresholds (`FIT_RMS_ACCEPTANCE`, `FitQualityReport::meets_acceptance_criteria`).
- `stateful`: oversampling guidance in model API docs (when to run 2x/4x,
  latency reporting, prepared-capture time constants).
- Component tier from published classical references (frozen in
  `references/component-references.md`): `DiodeClipperModel` (append-only
  ID 6, Shockley shunt clipper with silicon/germanium flavors),
  `TriodeStageModel` (append-only ID 7, Koren-12AX7A common-cathode stage
  at the documented 350 V / 150 kΩ operating point), and `ToneStackModel`
  (append-only ID 8, Yeh DAFx-06 FMV/TMB network with schematic and
  production value sets). All existing presets keep their meaning.
- `component_report` example with clipper threshold/symmetry, triode
  gain/THD/solver-stat, and tone-stack scoop/sweep evidence rows, plus a
  checked-in `reports/components.md` artifact.
- `solve_stats` accessors on the Newton-solved models reporting total
  solves and loose/hold fallbacks.

### Fixed
- `effects::solve_bounded_nonlinear`: a stalled iterate that already
  satisfies the tolerance now reports convergence (matching the
  exhausted-budget exit) instead of always reporting failure.

### Tests
- Pinned `ControlSmoother` reconfiguration across sample rates.
- Component gates: clipper DC/threshold/symmetry/passivity checks, triode
  Q-point/gain/inversion/THD checks, tone-stack response-shape agreement
  against the Yeh symbolic oracle, and a finite alias characterization
  for IDs 6-8 (the 50% folded-energy guard stays scoped to IDs 0-5).

## [0.5.2] - 2026-08-18

### Added
- FFT-backed offline analysis with window variants, log-chirp generation and
  deconvolution, harmonic/IMD measurements, transient metrics, and calibrated
  level matching.
- ADAA1 and ADAA2 paths across the memoryless, Hammerstein, tape, transformer,
  and console/preamp model families, with derivative regression coverage.
- Feature-gated measurement fitting with independent held-out captures,
  FFT magnitude/phase objectives, differential-evolution plus Levenberg–Marquardt
  fitting, provenance hashes, and fit-quality reports.
- Wiener–Hammerstein console/preamp processing with an optional prepared
  Hammerstein pre-filter and level-matched comparison reporting.
- Tape EQ, head bump, level-dependent high-frequency loss, configurable time
  constants, optional hysteresis, and normalized Jiles–Atherton behavior.
- Optional transformer bounded-flux behavior and individually gated defect
  modules for tape, transformer, and console/preamp models.
- Runtime-dispatched SIMD Chebyshev and static-curve helpers, prepared batch
  processing, denormal stress coverage, and release callback/SIMD performance
  criteria for six- and twelve-channel processing.

### Changed
- Corrected fifth-order Hammerstein ADAA antiderivatives and expanded the
  analysis, spectral, realtime, and model-contract reports.
