# Changelog

Notable changes across the math-audio workspace, newest first.
Per-crate details live in `crates/<name>/CHANGELOG.md`.

## [0.5.6] - 2026-12-06

Workspace-wide audit remediation, performance upgrades, and next-generation analog/autodiff engines:

- `math-dsp` 0.5.38: runtime bounds/NaN fixes in SIMD kernels, tent-kernel `Adaa2`, `DynamicsCore`/`DualRelease` ballistics, `binaural_matrix` condition number/minimax/Nyquist fixes, dynamic max-heap `rtpghi`, adjacent-phase `instantaneous_frequency`, Farina THD `k * f` emission indexing, FWHT Hadamard & Householder `Fdn` scattering, and cached `Adaa1` / phasor `fdw_complex_half_spectrum`.
- `math-iir-fir` 0.5.30: right-half causal minimum-phase FIR windowing & Kaiser beta default, `MultibandFirCrossover` band delay alignment, odd-order Butterworth 1st-order sections, `filtfilt` right-edge reflection, `WarpedBiquad` lambda clamping, O(N) `smooth_octave`, precomputed `KautzSection` `b0`, and `f32` NEON + symmetric folded FIR convolution.
- `math-analog` 0.5.7: Landen `dilog_neg`, `DefectState` center delay & inactive early-exit, ULP-aware `ControlSmoother` + cached `advance_db_gain`, `fit_hammerstein` LM fixes + `SynchronizedSweep` initializer, `f64` `TriodeStageModel` HPFs + 512-interval `HermiteAdaaTable` LUT, plus new `wdf`, `dk`, `hermite_lut`, `stateful_adaa`, `oversample`, `faraday`, and `swept_sine` modules.
- `math-autodiff` 0.6.0 *(breaking: `Delay::alias_decay_db`)*: SplitMix64 cache hashing, `IfftAntiAlias` undamping, `Ifft` sub-`1e-12` DC/Nyquist clamp, `Delay` channel guard & `alias_decay_db`, frequency-axis `multi_scale_spectral_loss` & broadcast Bark/ERB weights, forward-mode `Dual<T, P>` wired into `SvFilter`/`ParametricEq`/`GraphicEq`, exact time-domain TDF-II IIR adjoint + Blelloch LTV scan (`time_iir`), IFT nonlinear adjoints (`implicit`), `LogFrequency`/`SchurCohnBiquad`/`Householder` (`param`), `AdamW`/`Lbfgs`/`GaussNewtonLm` (`optim`), `ZContour`/`TransferModule` (`transfer`), Wengert DAG `Graph<T>` (`graph`), and fast `1x1`/`2x2` `Recursion` inverses.
- `math-optimisation` 0.6.1: COBYLA default `stopval` & `trstlp` fixes, L-SHADE `adaptive_state` activation & `x0` worst replacement, LM projected bound step & cached normal equations, sep-CMA-ES $O(1/n)$ rates & $O(n)$ diagonal updates, COBRA `n_starts`/cached `xn`, BO hoisted Cholesky/`q=1` analytic EI/Phase I log-CDF, ISRES `NaN` handling, and RBF `NaN`/`Inf` guard.
- `math-rir` 0.5.15: Abel–Huang echo density normalization, `mixing_time_samples` propagation, Lundeby truncation for `C50`/`C80`/`D50`/`Ts`, NNLS multi-slope decay estimation (`multi_slope`), and decimated STI/STIPA demodulation.
- `math-convex-hull` 0.3.5, `math-delaunay` 0.5.5, `math-test-functions` 0.5.5: Quickhull `furthest_point` fixes, 1–2 point `circumcenter` guards, 5 benchmark formula fixes, and `LazyLock` metadata caching.

## [Unreleased]

Work present in the tree but not yet committed or released:

- `math-optimisation` 0.6.0: differential evolution gains an optional
  absolute objective-evaluation cap (`DEConfig::maxeval`) covering
  initialization, complete generations, and polishing without changing
  the population or L-SHADE schedule. The release is breaking for
  exhaustive `DEConfig` literals and serialized DE checkpoints, which move
  to format version 2. See `crates/math-optimisation/CHANGELOG.md`.
- `math-rir`: early-reflection picker threshold now lives in the envelope
  domain (relative to the direct burst's envelope peak instead of its
  waveform peak). The old comparison rejected every reflection in sparse
  deconvolved IRs, whose direct envelope sits far below its peak; gains
  remain reported relative to the direct peak.
- `math-rir`: the STIPA analytical-MTF test no longer effectively hangs
  in debug builds: its fixture convolution is FFT-based (was a naive
  ~5e9-operation double loop per channel) and the 64 independent channel
  realizations run in parallel via rayon. Assertions, realization count,
  and tolerances are unchanged; the test now completes in ~1 minute in
  debug instead of running for tens of minutes.

- `math-optimisation`: SACOBRA-style `cobra` surrogate constrained
  optimiser, single-trust-region constrained BO arm, shared
  `RbfSurrogate` models, CMA-ES native inequality constraints with
  adaptive-penalty merit + IPOP restarts + diagonal mode, and the
  `benchmark-constrained` suite (COBRA solves 5/6 vs 2/6 CMA-ES
  baseline).
- `math-test-functions`: CEC constrained fixtures `g04`, `g06`, `g08`,
  `g09`, `g24` (objectives + inequalities, registry metadata, known
  optima).
- `math-analog`: Shockley diode-clipper, Koren-12AX7A triode-stage, and
  Yeh FMV tone-stack component models (IDs 6–8) with the
  `component_report` characterization example.
- `math-optimisation`: COBYLA no longer misses the DRC distance and COBRA
  refusals are handled; `binh_korn_constraint1` metadata corrected (minimum
  -25 at (5, 0)).
- THD: harmonics emitted outside the sweep band are excluded from the
  measurement.
- `math-dsp`/`math-iir-fir`: biquad and FDN non-finite hardening; FTZ guards
  are `!Send`; cross-path tolerance tests added.
- Localization refine uses relative Marquardt damping with no fake
  convergence and a pruning floor.
- Differential evolution parallel path uses safe `par_chunks_mut`
  partitioning with checked extents; the `parallel_eval` slice path uses
  scoped threads with zero unsafe (Miri-clean).
- `math-qa`: 4 Wolfram oracles added, `test_functions` expanded, and systems
  QA gates added (v0.5.6).
- Crate versions aligned across the workspace; `rust-version = "1.99.0"`
  declared; the `nalgebra` patch is removed after updating.

## [0.5.5] - 2026-10-31

Follow-up fixes from the review of the 2026-10-18 audit implementation:

- `math-qa`: the comparison record gate now rejects records whose
  `max_rel_error` exceeds their recorded tolerance instead of trusting
  the self-reported pass flag.
- `math-rir`: decay fits reject r² < 0.95 and use the slower upper-half
  decay rate for the omitted-tail headroom estimate; default band
  analysis bounds live workspaces by worker parallelism rather than
  band count, and the retained-workspace figure is asserted in tests.
- `math-iir-fir`: `FilterFloat` is sealed to `f32`/`f64`, so downstream
  numeric types can no longer reach primitive-specific SIMD dispatch.
- `math-dsp`: median selection defines NaN ordering via `total_cmp`;
  subnormal clarity and true-peak regressions now assert against
  independent oracles with a tightened 0.25 dB true-peak bound.
- `math-analog`: small-callback wall-median timing is asserted by
  default (p95/worst remain opt-in for isolated runners).

## [0.5.4] - 2026-10-18

- Implemented the code audit's DSP correctness fixes: sound FIR SIMD type/feature
  boundaries, exact custom taps, whole-program and near-threshold loudness,
  decay-fit headroom, FIR true peaks, clarity invariance, and complete STFT streams.
- Driven small-buffer validation also exposed incorrect held triode plate values
  after grid jumps. The triode solver now uses an analytic derivative and
  safeguarded monotone root bracket, checked against independent f64 bisection.
- Added prepared/reusable FIR, Welch, common-clock resampling, filtfilt, and decay
  APIs; reduced median-selection work and bounded multiband workspace concurrency.
- Made required QA references fail visibly and verified executed comparison
  records against the complete manifest. Isolated hull exports and strengthened
  numerical, allocation, callback-size, and maintained benchmark coverage.
- Versions: math-dsp 0.5.35, math-iir-fir 0.5.27, math-rir 0.5.13,
  math-qa 0.5.4, math-analog 0.5.5, math-convex-hull 0.3.4.
- Broadband clarity now infers arrival by default; use the new explicit-start API
  for an existing array-origin convention. True-peak reconstruction has FIR delay
  and finite-tail completion. Unsupported decay fits now return no measurement.

## math-rir 0.5.12

- `math-rir`: full indirect IR-only Speech Transmission Index using the
  IEC 60268-16:2020 model, with 14 × 7 modulation transfer values and octave MTI.

## 2026-09

- 2026-09-27 — `math-autodiff`: full `f32`/`f64` generics, contiguous
  fast paths (17–156x), FNV-1a fingerprints, fused MSE,
  `forward_into`/`backward_into` allocation-free passes, `evo_bench`
  timing harness.
- 2026-09-23 — `math-dsp`: C1–C6 drift-correction + array primitives
  (chirp TDOA, clock-skew, polyphase resampler, DOA multilateration)
  with Wolfram QA cross-validation; `rir_wavelet` magnitudes go
  peak-relative.
- 2026-09-23 — `math-iir-fir`: faithful Kautz room correction
  (dry-plus-bank model, guarded Gauss-Newton fitting, versioned
  `kautz-correction-v1` bank spec).
- 2026-09-23 — `math-qa`: Kautz correction QA case; capture oracles go
  multi-rate (schema 2, 6–96 kHz); crate re-versioned 0.1.3 → 0.5.3.
- 2026-09-22 — `math-qa`: new crate — Wolfram Engine cross-validation
  harness (oracle scripts + comparison tests + checked-in goldens),
  capture TDOA/array cases, hermetic unit tests.
- 2026-09-22 — `math-dsp`: RoomEQ report primitives (`rir_early_late`,
  `rir_waterfall`, `rir_wavelet`).
- 2026-09-22 — `math-rir`: `report` module (early-reflection table +
  batched octave-band T60).
- 2026-09-09 — `math-iir-fir`: Kirkeby/minimum-phase fixes (original
  frequency coordinates, even-periodic mirroring, SPL-calibration
  invariance). `math-optimisation`: DE uses seeded RNG for
  full-archive replacement (`ExternalArchive::add_with_rng`).
- 2026-09-08 — `math-iir-fir`: unified `Crossover` API (Butterworth,
  Linkwitz–Riley, cascaded Bessel, Neville–Thiele). `math-optimisation`
  0.5.13: CMA-ES lazy eigendecomposition, Levenberg-Marquardt analytic
  Jacobian.
- 2026-09-04 — Workspace: CI coverage gates + per-crate `qa-*` recipes.
  `math-autodiff`: Bark/ERB, spectral-convergence, log-magnitude, and
  multi-scale losses (`Array5` API deprecated for VJP).
  `math-convex-hull`: wrong-hull-on-duplicates fix, scale-aware
  epsilon, degenerate-face rejection. `math-delaunay` 0.5.4: Voronoi
  bounds sanitization, bounds-checked queries. `math-rir`: Lundeby
  noise cutoff, per-band ISO 3382 metrics. `math-dsp`: `true_peak`
  running maximum, FDN saturation reporting. `math-test-functions`
  0.5.3: dimension arity asserts, `happy_cat` alias fix.

## 2026-08

- 2026-08-25 — `math-optimisation` 0.5.12: pre-allocated generation
  buffers, flaky caller-pool test fixed. `math-iir-fir`: pre-ringing
  suppression switches to a smooth cosine time-envelope cap.
- 2026-08-22 — `math-dsp`: in-room slope tilt + subwoofer mode in
  analysis and `wav2csv`; truncated-WAV robustness.
- 2026-08-18 — Major correctness batch. `math-dsp`: RTPGHI
  cross-validated against phaseret (coherence 0.04 → 1.00), AVX2
  covariance sign fix (+avx2 CI job), EBU R128 exact −10 LU gate,
  inverted-C80 fix, ESPRIT MDL/AIC fix, ADAA2 Landen dilog, ~15
  panic/NaN paths closed, broad speedups. `math-autodiff` 0.5.2:
  FFT/shape/saturation/noise fixes, shared plans, cached responses.
  `math-analog` 0.5.2: FFT-backed analysis, ADAA1/ADAA2, feature-gated
  DE→LM fitting with provenance, console preamp, tape/transformer
  defects. Workspace: `qa` aggregator + per-crate recipes, workspace
  clippy, 90% coverage gates.
- 2026-08-17 — `math-dsp`: canonical ESS measurement pipeline (lag
  confidence, tail-aware deconvolution, averaging, quality reports),
  MLS deconvolution, clock-drift estimation. `math-rir`:
  `Iso3382QualityVerdict`.

## 2026-07

- 2026-07-15 — `math-optimisation` 0.5.11: ~7.3x DE/CMA-ES hot-path
  speedups, criterion benches, `rand::RngExt` migration.
- 2026-07-13 — `math-autodiff` 0.5.1: numerical-correctness pass and
  hot-path optimisation (FFT/biquad/recursion), evo throughput merge.
  `math-dsp`: Welch/chroma/audio-features move to real-to-complex FFT
  (4.64 → 1.72 ms).
- 2026-07-10 — `math-dsp` 0.5.26/0.5.22: analysis invariant fixes
  (dBFS calibration, lag-alias rejection, THD levels, STFT COLA).
  `math-iir-fir` 0.5.16: biquad sanitisation, windowed-sinc
  normalization, Kirkeby transition tracking.

## 2026-06

- 2026-06-21 — Memory-copy removal + criterion benches across
  `math-optimisation`, `math-convex-hull`, `math-delaunay`,
  `math-test-functions` (incl. allocation-free `levy`);
  `math-iir-fir` AVX2/FMA + NEON fast paths (~2x filter throughput).
- 2026-06-14 — Proptest property suites + eval benches across
  optimisation, hull, delaunay, and test-functions.
- 2026-06-12 — SotF merge: `math-optimisation` gains the Bayesian
  backend, `continuous_area` loss integration, L-SHADE fixes, and
  ISRES/native COBYLA (nlopt dropped); `math-test-functions`
  literature-formula corrections; `math-delaunay` 0.5.3.

## Earlier

- 2026-05-30 — `math-rir` 0.5.6: `direct_sound_doa()`, public
  `schroeder_curve()`, SSIR 11 dB direct-sound rule, LER multi-maxima.
- 2026-05-13 — `math-rir` 0.5.5: ISO 3382 metrics module
  (EDT/T20/T30/C50/C80/D50/Ts with r²) and octave/third-octave band
  analysis; B-format DOA conventions.
- 2026-01 — Code moved into `crates/`, 0.3 re-versioning,
  `math_audio_*` naming made consistent.
- 2025-12-21 — Imported from AUTOEQ as a standalone workspace.
