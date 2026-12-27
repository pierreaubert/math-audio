<!-- markdownlint-disable-file MD013 -->

# Math-Audio: audio DSP and acoustics libraries

Math-Audio is a Rust workspace of numerical libraries for audio processing
and acoustic analysis. The crates cover DSP utilities, IIR and FIR filters,
optimisation algorithms, analog-style coloration models, test functions,
computational geometry, and room-acoustics analysis.

> **Note:** This version is still maintained, but it will be deleted soon.
> The project has moved to [Sonium](https://github.com/pierreaubert/sonium),
> which is a larger superset. Sonium is GPL licensed. Math-Audio is ISC
> licensed.

## Install

Install [rustup](https://rustup.rs/) first, then:

```shell
cargo install just
just
```

## Build and test

```shell
just build   # release build
just dev     # debug build
just test    # cargo check + cargo test --lib --release
just ntest   # nextest, parallel and no-fail-fast
just fmt     # format all code
```

Run the QA suite:

```shell
just qa
```

## Toolkit

### [math-convex-hull](crates/math-convex-hull/README.md) (stable)

3D convex hulls from point sets, using the Quickhull algorithm of Barber
et al. (1996), ported from Leo McCormack's `convhull_3d`.

- `ConvexHull3D::build(&[Vertex])` returns triangular faces. `volume()`
  and `surface_area()` report hull measurements. Expected complexity is
  O(n log n).
- Robustness: duplicate-point deduplication, scale-aware visibility
  epsilon, degenerate zero-area face rejection.
- Export: OBJ for 3D software, plus interactive HTML with synchronized
  point-cloud and mesh views.
- Test-data generators: Platonic solids, random, Fibonacci, and T-design
  spheres, interior-point fixtures, and OBJ fixtures.

### [math-delaunay](crates/math-delaunay/README.md) (stable)

2D Delaunay triangulation and Voronoi diagrams, a faithful port of
`d3-delaunay` on the `delaunator` backend.

- `Delaunay::from_points` triangulates a point set and answers
  point-location queries. `Voronoi` derives clipped cells with
  per-cell polygon extraction.
- Robustness: coordinate-magnitude-scaled collinearity and circumcenter
  epsilons, bounds-relative edge-code and deduplication epsilons,
  deterministic NaN and collinear handling.
- Contracts: release-mode sanitization of non-finite or unordered
  Voronoi bounds, documented `find` greedy-descent and `cell_polygon`
  scale assumptions.

### [math-dsp](crates/math-dsp/README.md) (stable)

Signal generation, FFT-based analysis, loudness measurement, dynamics,
and feature extraction for audio applications.

- **signals**: tones, log sweeps, white and pink noise, MLS, probes,
  fades, padding, and channel utilities.
- **analysis**: Welch and single-FFT response, recording-vs-reference
  transfer function, RT60, C50/C80, THD, group delay, microphone
  compensation, and CSV I/O.
- **capture_tdoa, capture_resample, capture_array**: chirp time-delay
  of arrival, clock-skew estimation, polyphase resampling, and array
  direction-of-arrival multilateration.
- **rir_early_late, rir_waterfall, rir_wavelet**: early/late split,
  STFT decay grid, and Morlet continuous-wavelet-transform heatmap.
- **ebur128, binaural_loudness, replaygain, true_peak**: BS.1770-4,
  binaural, ReplayGain, and true-peak metering.
- **dynamics_core** (with adaa, detector, envelope, lookahead):
  compressor, limiter, and gate building blocks.
- **stft, rtpghi, esprit, instantaneous_frequency, tonal_transient,
  fdn, fdw**: time-frequency tools, dynamic max-heap RTPGHI, ESPRIT
  estimation, FWHT Hadamard and Householder feedback delay networks,
  and frequency-dependent windowing.
- **audio_features, psychoacoustics, binaural_matrix, response**:
  chroma, spectral and tempo features, loudness models, CTC inverses,
  and filter-response helpers.
- Binaries: `wav2csv` converts WAV to CSV analysis output. `simd-fuzzer`
  validates SIMD paths.

### [math-analog](crates/math-analog/README.md) (alpha)

Host-independent analog-style coloration models for realtime audio.
The crate owns model math and per-channel state. Plugin schemas and
oversampling wrappers live outside it.

- Nine model families: Chebyshev H2/H3 harmonic baseline, memoryless
  static curves (tanh, soft, hard clip), at most five-branch
  Hammerstein, stylized tape and transformer with memory-flux
  equations, Wiener-Hammerstein console preamp, Shockley diode
  clipper, Koren 12AX7A triode stage with a precomputed cubic Hermite
  lookup table, and Yeh FMV tone stack.
- Circuit and physical engines: port-adapted Wave Digital Filters
  (`wdf`), const-generic Nodal DK-Method (`dk`), precomputed cubic
  Hermite ADAA1/ADAA2 lookup tables (`hermite_lut`, with
  `DryDelayAligner`), stateful ADAA diode clipper with optional AA-IIR
  high-frequency compensation (`stateful_adaa`), zero-allocation 2x
  and 4x polyphase oversampling (`oversample`), and a physical V/f
  Faraday magnetic core (`faraday`).
- Realtime contract: checked prepare and reset, allocation-free
  steady state, deterministic reset, NaN and Inf sanitization, DC
  blocker, cached dB-gain smoothing.
- Offline analysis and identification: windowed FFT harmonics and IMD
  with alias marking, transient metrics, Novak synchronized
  swept-sine single-FFT Hammerstein deconvolution (`swept_sine`),
  BS.1770 level-matched comparison, and feature-gated measurement
  fitting (DE, then LM, with a swept-sine initializer) with held-out
  validation.

### [math-autodiff](crates/math-autodiff/README.md) (beta)

Differentiable audio DSP. Frequency-domain LTI modules, exact
time-domain IIR and LTV adjoints, and implicit nonlinear circuit
gradients, with no external automatic-differentiation framework.

- Building blocks: real FFT and IFFT (`Fft`, `Ifft`, damped
  `FftAntiAlias` and `IfftAntiAlias`), gain matrices, damped
  MIMO and per-channel delays (`alias_decay_db`), dense and
  orthogonal Householder learnable matrices, `Recursion` closed-loop
  feedback with specialized 1x1 and 2x2 inverses, `ZContour` and
  `TransferModule`.
- Differentiable filters: RBJ biquad, generic SOS cascade, SVF
  (`fc`, `R`, gain), graphic EQ (ISO bands), and parametric EQ
  (frequency, Q, and gain per section). All use exact forward-mode
  `Dual<T, P>` coefficient differentiation, with no finite
  differences.
- Time-domain and nonlinear adjoints: exact TDF-II biquad and SOS
  adjoints, and an O(log N) Blelloch associative prefix scan for LTV
  1-pole recurrences (`time_iir`). Implicit Function Theorem (IFT)
  nonlinear adjoints are in `implicit`.
- Composition: `Series`, `Parallel`, and `Shell` (forward caching and
  `backward_params_only`), plus an index-based Wengert DAG `Graph<T>`
  (`graph`).
- Parameterizations: `LogFrequency`, `SchurCohnBiquad`,
  `householder_matrix`. Losses: MSE, broadcast Bark and ERB-weighted,
  spectral-convergence, log-magnitude, and multi-scale. Optimizers:
  `Sgd`, `AdamW`, `Lbfgs`, `GaussNewtonLm`, plus flat vector bridges.
- Full `f32` and `f64` generics, allocation-free `_into` passes,
  contiguous fast paths. Six magnitude-matching examples cover FDN,
  biquad, PEQ, SVF, GEQ, and FDN plus direct.

### [math-optimisation](crates/math-optimisation/README.md) (stable)

Pure-Rust nonlinear and global optimisation.

- **Differential Evolution**: rand, best, current-to-best, and pbest
  mutations, binomial and exponential crossover, SHADE-style adaptive
  F and CR, and an external archive.
- **L-SHADE**: linear population reduction from 18 times the
  dimension to 4, with current-to-pbest/1.
- **CMA-ES**: native inequality constraints with an adaptive-penalty
  merit function, IPOP restarts, and a diagonal-covariance mode.
- **Constrained solvers**: SACOBRA-style `cobra` RBF-surrogate
  optimiser, single-trust-region constrained Bayesian optimisation,
  and shared `RbfSurrogate` models.
- **Local and least-squares solvers**: Levenberg-Marquardt with
  analytic Jacobian support, pure-Rust COBYLA, ISRES, Gaussian-process
  Bayesian optimisation (EI, q-EI, Thompson, qEHVI), and NSGA-II/III.
- **Constraints**: linear and nonlinear helpers, penalty stacking,
  mixed-integer rounding. The `continuous_area` module integrates
  losses over continuous priors.
- **Tooling**: run recording and replay (`recorder`, `run_recorded`),
  parallel evaluation, a `benchmark-constrained` suite, and the
  `plot-de` and `run-de` binaries.

### [math-iir-fir](crates/math-iir-fir/README.md) (stable)

Biquads, PEQ, crossovers, FIR design, and offline filtering for
audio, generic over `f32` and `f64`.

- **Biquads**: Peak, Lowpass, Highpass (with VariableQ), Lowshelf,
  Highshelf, Bandpass, Notch, AllPass. Orfanidis shelves and
  PeakMatched (Vicanek) variants included.
- **SVF**: Zavalishin TPT zero-delay-feedback state-variable filter.
- **PEQ**: multi-band EQ with SPL response, loudness compensation,
  preamp gain, and 9 export formats (APO, RME, CamillaDSP,
  EasyEffects, and others).
- **Crossovers**: unified `Crossover` API (Butterworth,
  Linkwitz-Riley, cascaded Bessel, Neville-Thiele) plus LR4 and LR8
  and linear-phase FIR crossovers.
- **FIR design**: windowed-sinc banks, design from frequency response,
  Kirkeby correction, and pre-ringing suppression.
- **Kautz**: resonant-basis room correction with a dry-plus-bank model
  and Gauss-Newton fitting.
- **Offline**: zero-phase `filtfilt` and `sosfilt`, warped LPC, and
  phase smoothing via group delay.
- **Robustness**: `FirError` and fallible constructors, denormal
  (FTZ/DAZ) policy, x86_64 AVX2/FMA and NEON fast paths.

### [math-rir](crates/math-rir/README.md) (beta)

Segments measured room impulse responses into directional sound
events and reports ISO 3382 room-acoustic metrics and RoomEQ report
primitives.

- **SSIR segmentation**: direct sound and early reflections as
  variable-length events with constant direction of arrival
  (Pawlak and Lee, 2026).
- **Detection**: 11 dB log-magnitude onset detection, Local Energy
  Ratio reflection picking with DOA and TOA validation, and onset
  refinement.
- **Mixing time**: Abel and Huang echo-density estimation.
- **ISO 3382 and multi-slope decay**: EDT, T20, T30 (with Lundeby
  noise cutoff, r squared, and quality verdicts), C50, C80, D50, and
  centre time (Ts). NNLS multi-slope room decay with joint noise-floor
  estimation is in `multi_slope`. Per-band octave and third-octave
  analysis is included. STI and direct STIPA are in `sti` and
  `sti_direct`.
- **report**: 1 to 8 kHz reflection table (less than 15 ms after the
  direct sound, with gain, distance, first-dip, and comb ripple),
  batched 63 Hz to 16 kHz octave T60 with validity flags.
- **Bands**: ISO/IEC 61260 octave and third-octave zero-phase
  Butterworth filterbank, parallelized with rayon.

### [math-test-functions](crates/math-test-functions/README.md) (stable)

More than 100 benchmark functions for optimisation testing.

- **Unimodal**: `sphere`, `rosenbrock`, `elliptic`, `cigar`,
  `zakharov`, `powell`, `dixons_price`. These measure convergence
  speed and precision.
- **Multimodal**: `ackley`, `rastrigin`, `griewank`, `schwefel`,
  `eggholder`, `michalewicz`, Hartman 3, 4, and 6-D, `branin`,
  `six_hump_camel`. These measure global search.
- **Constrained**: CEC fixtures `g04`, `g06`, `g08`, `g09`, and
  `g24` (objectives plus inequalities, with known optima), Keane's
  bump, Binh-Korn, and Rosenbrock-disk.
- **Composite and modern**: `happycat`, `katsuura`, `vincent`,
  Xin-She-Yang, expanded Griewank-Rosenbrock, Gramacy-Lee, and
  Forrester.
- **Catalog hygiene**: registry metadata, bounds helpers, documented
  aliases and near-duplicates (`step` and `de_jong_step2`, `tablet`
  and `discus`).
- **Validation**: fixed-dimension arity asserts, literature-formula
  fixes, proptest property tests, criterion eval benches, and the
  `plot-functions` binary.

### [math-qa](crates/math-qa/README.md) (new)

Wolfram Engine cross-validation harness for math-audio.

- **Oracle pairs**: each case is a closed-form `wolfram/*.wls`
  script plus a Rust comparison test (`tests/wolfram_*.rs`).
  References resolve live when `WOLFRAMSCRIPT` is set, and otherwise
  from checked-in `wolfram/goldens/`.
- **Coverage**: biquad and SVF responses, Kautz correction, FFT
  peak, Schroeder and T30, M1 comb first-dip, M2 third-octave SPL,
  M4 waterfall spots, M5 Morlet spots, capture TDOA and array
  (C1-C6), and optimisation test functions.
- **Multi-rate oracles**: capture cases emit per-rate blocks
  (6 to 96 kHz).
- **Harness**: `rel_error` metrics, `QA_RESULT:` emitter, hermetic
  unit tests, and a `validation-manifest.toml` case list with tiers
  and tolerances.

## Key dependency flow

```text
math-dsp → math-iir-fir
math-rir → math-iir-fir
math-optimisation → math-test-functions
math-analog → math-dsp
math-autodiff → math-dsp, math-iir-fir
math-qa → math-dsp, math-iir-fir, math-rir, math-test-functions
```

## Repository

<https://github.com/pierreaubert/math-audio>

## License

ISC
