# Changelog

Notable changes across the math-audio workspace, newest first.
Per-crate details live in `crates/<name>/CHANGELOG.md`.

## [0.7.1] - 2027-01-01

Reverse-engineered Spec-Kit Tier 1 catalog (`specs/001` through `specs/009`) and workspace-wide correctness, real-time safety, and performance hardening (`guardrails/panic-baseline.json` ratcheted from `10,695` to `9,966` hits, workspace line coverage `86.50%`):

- `math-iir-fir` 0.7.1: eliminated `SvfFilter` clamp panics and non-finite coefficient poisoning, `bessel_i0(NaN)` infinite loops, `WarpedBiquad` redundant per-sample allpass work, `FirCrossover` modulo loops, and `FirDesignContext` scratch reallocations; unified `ScopedFlushToZero` and non-finite sample sanitization across `SvfFilter`, `BiquadBank` (`as_chunks_mut::<2>()`), `Kautz*`, `WarpedBiquad`, and `Fir`.
- `math-analog` 0.6.10: fixed `DkCircuit` `(0.0).max(NaN)` fake Newton convergence, non-finite recovery in `Wdf*`/`StatefulAdaa*`/`HalfBand2x`/`Oversampler4x`/`DryDelayAligner`, zero-allocation live `set_pre_filter`/`set_defects`/`set_tape_eq_curve`, `StaticColorModel` callback-partition invariance, `ScopedFlushToZero` across all 9 models, Shockley `asinh` warm-start in `DiodeClipperModel`, and `O(1)` log-warped Hermite LUT coverage up to `+36 dB` drive in `TriodeStageModel`.
- `math-dsp` 0.7.1: guarded non-finite smoother/envelope constants and `Adaa1`/`Adaa2` state; made `DynamicsCore::reset()` zero-allocation; flattened `Fdn` delay lines into a contiguous slab without dense $N^2$ matrix allocation; expanded `simd-fuzzer` to all 18 public SIMD kernels and vectorized NEON interleave/deinterleave/covariance and 1/4/8-channel gains; fixed `DualWindowStft` DC/Nyquist inverse panics, `TruePeakDetector` `-120 dB` discontinuity, `EbuR128` `NaN` gating parity, `binaural_matrix` SVD fallback, 3D rotation-invariant `MicArray::is_coplanar`, Horner `fir_complex_response`, flat bin-major `TonalTransientSeparator`, factored `CommonClockResampler`, size-matched `GammatoneBankState`, bounded FFT/Welch caches, and `rayon`-parallel block-sparse TSQR in `state_space_hrtf` (`~12.3x` faster).
- `math-optimisation` 0.6.4: added `LMConfig::maxeval`, active-bound FD clamping, and `NaN`-safe normal equations; fixed `NaN` constraint acceptance in DE `polish` and COBYLA; enforced `maxeval == 0` and wide-bound arithmetic in ISRES/CMA-ES/Halton; eliminated COBYLA per-eval `Vec` clones, CMA-ES `DMatrix` reallocations, and redundant `NonlinearConstraintHelper` evaluations; lifted line coverage ratchet from `62%` to `75%` (`76.44%` measured).
- `math-autodiff` 0.6.2: enforced parameter finiteness across `Biquad`, `ParallelBiquad`, `LogFrequency`, `SchurCohnBiquad`, `Delay`, `ParallelDelay`, and `implicit`; switched `Lowshelf`/`Highshelf` `b1`/`a1` to consistent half-angle identities; added scale-safe `Biquad` division, unified `Recursion` conditioning, and overflow-safe $O(N)$ `time_iir`; fixed `mem::replace` buffer eviction, cached `Arc<FftPlans>`, implemented `TransferModule` on all 11 LTI leaves, achieved zero steady-state allocations across all 16 `DiffModule` types, `Shell`, and `Graph`, and added unconditional scalar `fft::misc` NEON parity plus `Graph`/`f32` FD Jacobian tests.
- `math-test-functions` 0.6.8 & `math-qa` 0.6.10: guarded empty slices across variable-D benchmarks, added `AritySpec`/`EvalError`/`try_evaluate`/`function_metadata_registry()`, preserved 1-D bounds, fixed `beale`/`ackley_n3`/`binh_korn_weighted` metadata, and gated `clap` behind `plotly`; cached `validation-manifest.toml` in `LazyLock`, enforced bidirectional manifest-to-file bijection, synchronized `Justfile` `qa-mathqa-smoke`/`deep`/`goldens`, and added 5 new CAS oracles (`123/123` verified).
- `math-rir` 0.7.1: guarded non-finite `sample_rate`/`rir`/`fc` and above-Nyquist zero-fill; rewrote `find_direct_sound_toa` to a zero-allocation streaming scan and wired zero-allocation warm `early_reflection_table_with_workspace`; parallelized `compute_adaptive_t20_td_octaves` and reused `FiltfiltWorkspace` in `sti_direct`.
- `math-convex-hull` 0.6.7 & `math-delaunay` 0.6.8: replaced $\Theta(n^2)$ 3D deduplication with $O(n)$ 27-neighbor voxel hashing + half-edge Quickhull (`quickhull_10k` `3.80 s -> 13.14 ms`), compacted hull vertices, escaped HTML export, and made `Vertex::add_noise` deterministic; fixed Voronoi ULP bounds above $2^{53}$, sub-nanometer box scaling, `1e160` circumcenter overflow, $O(n^2)$ collinear queries, and added reusable `ClipScratch` (`cell_polygon_into`).

## [0.7.0] - 2026-12-24

Forum Acusticum 2026 and ECMA-418-2 psychoacoustic, FIR, RIR, and spatial-audio upgrades:

- `math-dsp` 0.7.0: modular ECMA-418-2 psychoacoustics (`psychoacoustics/` submodules with Pascal `20 uPa` outer/middle-ear & 53 half-Bark gammatone filterbank, zero-alloc `process_with_scratch`, `R_90` roughness in `asper`, `tu_HMS`, tonal/noise sharpness in `acum`, Table 1 roughness JND & audibility evaluation, deprecated `spectral_roughness`), overlapping ESS decomposition & 24-Bark SNR / harmonic energy ratio (`analysis::{ess_decomposition,capture_quality}`), 32-pulse `SpatializedVelvetNoise` and `Fdn::with_spatialized_velvet`, state-space HRTF ERA compression (`state_space_hrtf`), and CTC separation / optimal regularization (`expected_ctc_separation_db`, `optimal_ctc_beta`).
- `math-iir-fir` 0.7.0: selective all-pass pre-ringing suppression (`PreRingingMethod::SelectiveAllpass`, retaining `TimeEnvelopeClip` as default).
- `math-rir` 0.7.0: adaptive `T20` decay evaluation (`compute_adaptive_t20_td`), `25 Hz` sub-band MIMO LSCF modal estimator (`modal_lscf`), and continuous spatial kernel ridge regression (`continuous_krr`, `Cs-KRR` with RFF/block fallback for `N > 12,000`).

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
- Bug-fix sweep (2026-12-13), every fix proven against a new `math-qa`
  Wolfram Engine oracle (checked-in golden regenerated live, case IDs in
  `crates/math-qa/validation-manifest.toml`):
  - `math-test-functions` 0.6.7: corrected `ackley_n2` (removed spurious
    cosine factors), `levy_n13` (dropped the Levy w-transform),
    `xin_she_yang_n3` (full BenchmarkFcns formula), `perm_d_beta`
    (`(x_j/j)^i - 1`, minimum 0 at (1, 2, ...)), and `ridge` metadata
    (minimum -5 at (-5, 0, ...)).
  - `math-analog` 0.6.9: `HalfBand2x::downsample` paired the even branch
    with the wrong odd sample (missing `z^-1` in
    `H(z) = Ae(z^2) + z^-1 Ao(z^2)`), passing ~94% at 0.30 F_up instead of
    4%; documented stopband corrected to the measured response.
  - `math-dsp` 0.6.40: windowed IR frequency response no longer scales by
    1/FFT-size (unit delta read -48..-78 dB instead of 0 dB); expander
    attenuation uses `(R - 1)` per dB below threshold (was compression
    slope); `Smoother::next_n(0)` is the identity; `smooth_response`
    returns the paired prefix when octaves = 0; third-octave bands now
    partition the spectrum (geometric-mean boundaries, gap tones lost
    18 dB) and the segment window no longer zeroes the direct arrival
    (flat-top IR window); excess group delay is differentiated on the
    dense FFT grid before log resampling (sparse-grid unwrap flipped
    its sign); documented that bliss-compatible loudness intentionally
    keeps upstream's `10*log10(rms)` scaling.
  - `math-iir-fir` 0.6.32: RBJ low/high shelves honor Q
    (`2*sqrt(A)*alpha` with `alpha = sin(w)/(2Q)`; Q was stored/exported
    but had zero effect); Kirkeby correction honors `config.window`
    (was hardcoded Hann); `WarpedBiquad::update_params` applies the
    constructor's lambda clamp; new `interpolate_phase_unwrapped` keeps
    phase winding when interpolating smoothed phase in Kirkeby design.
  - `math-autodiff` 0.6.1: shelf Q fix as above (its gradient was
    exactly 0); RBJ bandpass uses the geometric centre
    `sqrt(f1*f2)` (was arithmetic mean, peak at 1650 Hz instead of
    949 Hz for 300/3000 Hz edges), gradients updated.
  - `math-rir` 0.6.17: octave/third-octave `bandpass` zero-pads 250 ms
    before filtfilt; odd reflection of an RIR starting at the direct
    arrival invented a pre-step 52x the true band peak.
  - `math-delaunay` 0.6.7: odd-length flat coordinates no longer panic
    (complete-pairs iteration, as documented); collinear Voronoi cells
    are exact bisector strips (were wrong or missing) and circumcenters
    use the jittered triangulation coordinates as in d3-delaunay.
  - `math-optimisation` 0.6.3: DE rejects populations that cannot form
    the mutant (`Strategy::min_population`: rand/2 needs NP >= 6,
    best/2 NP >= 5) instead of silently reusing index 0.
  - `math-qa` 0.6.8: 16 new Wolfram cases (dynamics-static,
    smoother-recurrence, halfband-response, windowed-fr, bands-edge,
    delaunay-bbox, warped-guard, kirkeby-window, smooth-response,
    shelf-q, autodiff-bandpass, third-octave-partition, phase-interp,
    de-min-population, group-delay, voronoi-collinear) and 10 new
    `test_functions` points, each failing on the pre-fix code except
    group-delay: that Wolfram case pins the dense-grid differentiation
    strategy at the public `compute_group_delay` boundary (correct
    before and after), while the two fixed production call sites are
    pinned by the failing-pre-fix in-crate ESS and legacy FFT
    pure-delay tests in `math-dsp`.
- Version alignment to 0.6: every `0.5.x` crate moved to `0.6.(x+1)`
  (and `math-convex-hull` 0.3.5 to 0.6.6, version-only, no code
  change); crates already on `0.6.x` (`math-autodiff` 0.6.1,
  `math-optimisation` 0.6.3) are unchanged. Workspace dependency
  requirements updated to `0.6` to match.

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
