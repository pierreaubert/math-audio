# Real-time dynamics, nonlinear waveshaping, and vector audio primitives

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Status:** Implemented baseline (hardening landed in 7bfff42); see tasks.md
* **Track:** `dsp` (`math-audio` Tier 1 specification)

## 1. Problem and specification scope { #scope }

Real-time audio engines require deterministic sample-rate primitives for gain scaling, windowing, stereo channel routing, denormal suppression, transcendental approximations, anti-aliased waveshaping, dynamic range control, artificial reverberation, and acoustic test-signal synthesis. Any unbounded memory allocation, lock acquisition, thread-unsafe floating-point control mutation, unguarded non-finite parameter, or runtime abort inside these primitives disrupts hardware audio deadlines or corrupts downstream recursive feedback networks.

This specification establishes the mathematical contracts, numerical accuracy bounds, thread-affinity invariants, non-finite recovery rules, and asymptotic complexity guarantees for the real-time sample-processing subsystem. Offline spectral estimation, perceptual loudness standards, crosstalk-cancellation matrix inversion, and multi-microphone acoustic capture belong to companion specification `004-dsp-spectral-loudness-capture`.

## 2. User scenarios and acceptance criteria { #scenarios }

### Story 1: Vectorized buffer kernels and thread-affine denormal suppression (Priority: P1)

An audio host executes per-block gain scaling, linear crossfading, overlap-add accumulation, window multiplication, stereo interleaving, subband covariance accumulation, polynomial waveshaping, and subnormal flushing across 4-lane and 8-lane Single Instruction, Multiple Data ([SIMD](#glossary-simd)) execution units while arming scoped Flush-to-Zero ([FTZ](#glossary-ftz)) and Denormals-Are-Zero ([DAZ](#glossary-daz)) hardware floating-point modes on the callback thread.

* **Independent test:** Execute randomized buffer comparisons across lengths from `0` to `4097` frames (covering every unaligned vector tail length) and amplitude scales from $10^{-39}$ to $10^{6}$, and verify at compile time that scoped floating-point control guards cannot cross thread boundaries.
* **Expected outcome:** Vectorized kernels match the scalar reference path within relative error $10^{-4}$ or absolute error $\max(10^{-10}, 10^{-5} \cdot R)$ for signal range $R$, flush IEEE 754 binary32 subnormals ($|x| < 1.17549435 \times 10^{-38}$) to zero while preserving every normal magnitude at or above the minimum normal threshold, and restore thread-local floating-point control state on the originating thread without panicking on mismatched buffer lengths.

### Story 2: Anti-aliased nonlinear waveshaping and dynamic range control (Priority: P1)

A dynamics or saturation processor shapes audio samples using first-order and second-order Antiderivative Anti-Aliasing ([ADAA](#glossary-adaa)), peak and Root Mean Square ([RMS](#glossary-rms)) level detection, soft-knee compression and downward expansion with hysteresis gating, program-dependent dual release, circular lookahead delay, exponential parameter smoothing, Direct Current ([DC](#glossary-dc)) blocking, channel linking, and measured auto-makeup gain.

* **Independent test:** Compare static gain-reduction curves, one-pole ballistic recurrences, detector decibel floors, DC step-decay curves, and continuous-time tent-kernel second-order anti-aliasing outputs against high-precision symbolic reference values, then inject isolated Not-a-Number ([NaN](#glossary-nan)) and infinite samples and parameters during active processing.
* **Expected outcome:** Static compression and expansion curves match analytical formulas within $10^{-5}\text{ dB}$, second-order tent-kernel waveshaping matches continuous-time convolution within $10^{-6}$ amplitude units with a `1.0`-sample group delay, one-pole smoothers match $y[n] = y_{\text{target}} + \alpha^n (y[0] - y_{\text{target}})$ within $5 \times 10^{-6}$, steady-state processing and state reset perform zero heap allocations, and non-finite inputs or parameters cannot poison persistent state.

### Story 3: Unitary feedback delay network reverberation and velvet-noise decorrelation (Priority: P2)

A spatial reverberator extends early room reflections into a diffuse late stereo tail using an $N$-line Feedback Delay Network ([FDN](#glossary-fdn)) with mutually prime delay lengths, unitary Fast Walsh-Hadamard Transform ([FWHT](#glossary-fwht)) or Householder scattering, per-line Reverberation Time ([RT60](#glossary-rt60)) gains, first-order high-frequency damping, and optional sparse Spatialized Velvet Noise ([SVN](#glossary-svn)) or Non-Decaying Velvet Noise ([NVN](#glossary-nvn)) output decorrelation.

* **Independent test:** Verify scattering-matrix unitarity ($M M^{\mathsf{T}} = I$), measure the least-squares energy decay slope of an impulse excitation against the requested RT60, evaluate third-octave spectral flatness and pairwise channel cross-correlation of velvet-noise tap banks, and inject extreme amplitude and non-finite stereo inputs.
* **Expected outcome:** Unitary matrices satisfy $\|M M^{\mathsf{T}} - I\|_{\max} \le 10^{-5}$, undamped decay matches requested RT60 within $0.05\text{ s}$ (or $10\%$ relative error), NVN sequences achieve third-octave spectral deviation at most $0.45\text{ dB}$ and pairwise cross-correlation magnitude at most $0.22$, stereo outputs remain bounded within $[-4.0, +4.0]$ with sticky saturation telemetry, and steady-state sample processing performs zero heap allocations.

### Story 4: Deterministic acoustic test-signal synthesis and lock-in phase coherence (Priority: P2)

An acoustic measurement workflow generates pure tones, two-tone Intermodulation Distortion ([IMD](#glossary-imd)) stimuli, exponential and octave-scaled logarithmic sweeps, seeded white, pink, and International Telecommunication Union ([ITU](#glossary-itu)) 468-weighted M-noise, Fibonacci Linear-Feedback Shift Register ([LFSR](#glossary-lfsr)) Maximum Length Sequences ([MLS](#glossary-mls)), Dirac impulses, allpass frequency-domain probes, window fades, and cycle-snapped single-bin Discrete Fourier Transform ([DFT](#glossary-dft)) phasor coherence.

* **Independent test:** Synthesize each signal family across sample rates from `6 kHz` to `192 kHz` with fixed seeds, verify bit-exact reproducibility, verify pink-noise spectral slope and RMS level, check MLS sequence length $2^m - 1$ and DC balance, and test lock-in phasor coherence across sub-cycle and multi-cycle buffers.
* **Expected outcome:** Seeded generators produce bit-identical waveforms across runs, all generated samples stay strictly within $[-0.999999, +0.999999]$ without NaN propagation, logarithmic sweeps preserve double-precision phase accuracy over multi-second durations, fade-in and fade-out tapers reach exact zero at outer endpoints, and invalid parameters return explicit errors or empty buffers without overflowing allocation sizes.

### Edge cases { #edge-cases }

* **Unaligned and mismatched buffer slices:** Vector kernels receiving lengths not divisible by `4` or `8` process the trailing `1` to `7` elements through the scalar recurrence. Kernels receiving mismatched source and destination slice lengths or zero channel counts MUST clamp to the shared prefix or return without modifying memory rather than triggering a process abort.
* **Subnormal and negative inputs to fast transcendentals:** Base-2 logarithm approximations receiving zero, negative, subnormal, or non-finite values MUST return $-\infty$ for non-positive arguments and avoid large exponent-bias errors on subnormals or bit-reinterpretation spikes on negative inputs.
* **Non-finite parameters and feedback inputs:** Smoothers, envelope followers, detectors, waveshapers, DC blockers, FDN delay lines, and dynamics sidechains receiving NaN, $\pm\infty$, zero sample rates, or non-positive time constants MUST clamp or fall back to safe finite coefficients and zeroed sample substitutes so feedback states recover deterministically on the very next finite frame.
* **Extreme window durations and line counts:** Delay buffers, sliding RMS trees, signal frame calculators, and FDN constructors receiving extreme finite durations or line counts MUST enforce upper capacity bounds with checked integer arithmetic so buffer sizing never wraps or exhausts process memory.
* **Low-sample-rate weighted noise:** ITU-R 468 M-noise filtering at sample rates where Nyquist is at or below `22 kHz` (`44.1 kHz`, `22.05 kHz`, `16 kHz`, `8 kHz`) MUST bypass or clamp filter stages whose center frequency approaches or exceeds Nyquist so cascaded biquad states remain stable and finite.

## 3. Functional and performance requirements { #requirements }

* **FR-001 (Thread-affine denormal control):** The subsystem MUST provide a lexically scoped floating-point control guard that enables hardware FTZ and DAZ modes on construction, restores prior register state on scope exit, and is statically unsendable and unshareable across threads.
* **FR-002 (Vector-scalar equivalence and tail coverage):** Every vectorized buffer operation (gain scaling, per-channel gain, multiply-accumulate, window multiplication, linear blend, stereo deinterleaving and interleaving, subband covariance, Chebyshev polynomial basis evaluation, static soft/hard clipping, and subnormal flushing) MUST maintain a portable scalar reference path and agree with it across all unaligned tail lengths within relative error $10^{-4}$ or absolute error $\max(10^{-10}, 10^{-5} \cdot R)$.
* **FR-003 (Panic-free real-time slice handling):** In-place and slice-to-slice real-time buffer primitives (vector kernels, lookahead frame processors, channel-linking mixers, delta monitors, and interleaved DC blockers) MUST validate slice bounds in release builds without panicking, clamping to the safe common frame count or returning as a documented no-op on malformed lengths.
* **FR-004 (Transcendental approximation error bounds and domain safety):** Base-2 logarithm, exponential, power, sine, cosine, and four-quadrant arctangent approximations MUST achieve maximum errors of $10^{-3}$ for $\log_2(x)$ on finite positive normals, $10^{-3}$ relative error for $2^x$ on $[-126, 126]$ (saturating outside $[-126, 126]$), $10^{-2}$ absolute error for $\sin(x)$ and $\cos(x)$, and $7 \times 10^{-3}\text{ rad}$ for $\operatorname{atan2}(y, x)$, while handling subnormal and non-positive logarithm inputs without bit-reinterpretation corruption.
* **FR-005 (Continuous-time anti-aliased waveshaping):** First-order ADAA MUST evaluate $(F_1(x[n]) - F_1(x[n-1])) / (x[n] - x[n-1])$ in double precision with midpoint fallback $f((x[n] + x[n-1])/2)$ for $|x[n] - x[n-1]| < 10^{-5}$. Second-order ADAA MUST evaluate the continuous-time triangular tent-kernel integral over $[x[n-2], x[n-1], x[n]]$ in double precision with `1.0`-sample group delay, third-point quadrature fallback for $|\Delta x| < 10^{-4}$, Landen-identity dilogarithm evaluation for $\tanh$, and entry sanitization so non-finite input samples never persist in previous-sample or antiderivative history registers.
* **FR-006 (Tree-accumulated peak and RMS level detection):** Level detection MUST support instantaneous peak and sliding-window RMS modes with a $-120.0\text{ dB}$ floor at linear amplitude $\le 10^{-6}$, computing sliding RMS via a power-of-two binary energy tree in double precision ($O(\log W)$ time per sample for window length $W$, zero drift from catastrophic subtraction) and bounding maximum window allocation size.
* **FR-007 (Dynamics gain-computer, ballistics, and zero-allocation reset):** The dynamics processor MUST implement soft-knee compression above threshold with slope $1 - 1/R$, downward expansion below threshold with slope $R - 1$ capped at the configured decibel range limit, a three-state hysteresis gate (`Open`, `Hold`, `Closing`), optional program-dependent dual release (blending fast and slow release over a `200 ms` sustain tracker at a `480 dB/s` derivative threshold), circular lookahead up to `20 ms`, exponential auto-makeup tracking, and mutually exclusive sidechain high-pass or `1 kHz` spectral-tilt filtering. State reset operations MUST clear all filter and detector histories in $O(C + W)$ time with zero heap allocations.
* **FR-008 (Parameter smoother finiteness and step invariance):** Exponential, linear, and logarithmic parameter smoothers and envelope followers MUST validate target values, time constants, and sample rates for finiteness and positivity, compute multi-sample leaps $n \ge 0$ without integer cast overflow or single-precision subtraction overflow, and snap immediately when time constants or sample rates are non-positive or non-finite.
* **FR-009 (Unitary FDN reverberation and sparse velvet decorrelation):** The FDN processor MUST round line counts to a bounded power of two $N \in [2, 256]$, select mutually prime delay lengths in the `20 ms` to `80 ms` baseline window scaled by room size, apply unitary Hadamard scattering in $O(N \log N)$ time or Householder reflection in $O(N)$ time, set per-line gains $g_i = \min(0.999, 10^{-3 m_i / (\text{RT60} \cdot f_s)})$ for finite positive RT60, bound internal delay states and clamp stereo outputs to $[-4.0, +4.0]$ with sticky saturation counters, and support zero-allocation sparse velvet-noise output convolution.
* **FR-010 (Double-precision phase synthesis and bounded signal generation):** Signal generators MUST compute frame counts in double precision with checked capacity bounds, advance sinusoidal and sweep phases in double precision to prevent long-buffer frequency drift, clamp all output samples to $[-0.999999, +0.999999]$ while mapping non-finite values to `0.0`, adapt M-noise biquad cascades to sample rates below `44.1 kHz`, and ensure window fades reach exact zero at their outer boundary sample.

## 4. Measurable outcomes { #success-criteria }

* **SC-001 (Zero steady-state heap allocation):** Allocation-instrumented tests confirm `0` heap allocations and `0` deallocations across `10,000` frames of steady-state sample processing and state-reset invocations for ADAA1, ADAA2, level detection, envelope following, dual release, parameter smoothers, DC blocking, lookahead delay, dynamics core (including active sidechain filters), and FDN reverberation (including active velvet-noise decorrelation).
* **SC-002 (Full vector kernel parity across unaligned tails):** Automated fuzzing across all `18` public vector buffer kernels (including Chebyshev basis, static soft/hard clippers, in-place scale, stereo interleave, and complex subnormal flush) passes `10,000` randomized iterations per kernel across `0..=4097` lengths under baseline scalar, 4-lane vector, and 8-lane vector (with and without fused multiply-add) execution modes.
* **SC-003 (Symbolic oracle tolerances):** Release validation cases pass against symbolic reference outputs: tent-kernel ADAA2 absolute error $\le 10^{-6}$, dynamics static gain curve error $\le 10^{-5}\text{ dB}$, one-pole smoother recurrence error $\le 5 \times 10^{-6}$, detector floor monotonicity and RMS error $\le 10^{-4}\text{ dB}$, dynamics time-constant and dual-release error $\le 5 \times 10^{-4}$, DC blocker response and recovery error $\le 10^{-4}$, FDN RT60 decay error $\le 0.05\text{ s}$, and MLS deconvolution DC relative error $\le 10^{-4}$.
* **SC-004 (Deterministic single-frame non-finite recovery):** Property and regression tests injecting NaN and $\pm\infty$ into every parameter setter and sample input confirm `0` panics and confirm finite output recovery within `1` sample after finite input resumes (and zero persistent state corruption).
* **SC-005 (Coverage and panic-site ratchet):** Line test coverage for the crate remains at or above the `82%` verification floor while total non-test panic and unchecked-indexing sites decrease monotonically relative to the workspace panic baseline.

## 5. Assumptions and discovered gaps { #assumptions-and-gaps }

### Standing assumptions { #assumptions }

* Real-time audio callbacks operate on finite-channel interleaved or planar IEEE 754 binary32 sample slices pre-allocated on setup or control threads, while filter coefficients, RMS energy trees, phase accumulators, and antiderivative quotients use binary64 arithmetic where single-precision rounding would violate accuracy or stability bounds.
* Setup and reconfiguration operations that change maximum delay capacity, channel count, or velvet-noise tap design run outside real-time audio callbacks, whereas per-sample processing, parameter target updates, and state resets may run inside real-time callbacks.
* Hardware FTZ/DAZ register control is available on 64-bit x86 and ARM architectures and degrades to a deterministic software no-op on other targets, with explicit buffer-level subnormal flushing available on all targets.

### Baseline gaps requiring remediation { #discovered-gaps }

* **GAP-003-01 (Non-finite time constants in envelope followers and smoothers):** Envelope follower and exponential smoother coefficient calculators test non-positivity without testing finiteness, allowing NaN time constants to poison feedback coefficients to NaN and infinite time constants to freeze state at coefficient `1.0`. Linear and logarithmic smoothers also lack finiteness checks on target values, compute wide target differences in single precision before double-precision division, and cast multi-sample step counts to signed 32-bit integers without overflow clamping.
* **GAP-003-02 (Non-finite sample persistence in anti-aliased waveshapers):** First-order and second-order ADAA processors write raw non-finite input samples and antiderivative evaluations into their delay state, causing a single NaN or infinite sample to corrupt `2` consecutive outputs in ADAA1 and `3` consecutive outputs in ADAA2 after valid audio resumes.
* **GAP-003-03 (Heap allocation inside dynamics reset and unbounded time-to-sample casts):** Invoking state reset on the dynamics processor when a sidechain high-pass or tilt filter is active rebuilds and reallocates heap arrays of biquad sections instead of zeroing existing biquad delay registers in place. Sidechain high-pass and gate expansion setters also accept non-finite parameters, and millisecond-to-sample conversions in the RMS detector and lookahead buffer lack upper capacity bounds before power-of-two rounding.
* **GAP-003-04 (FDN infinite-parameter edge cases, quadratic matrix allocation, and fragmented delay storage):** The FDN room-parameter updater accepts $+\infty$ for RT60 (clamping gains to `0.999`) and $+\infty$ for room size (resizing delay buffers to `100x` length), while construction and matrix-kind switching allocate an $N \times N$ flattened matrix (reaching `17.18 GB` if the delay-line count hits the $2^{16}$ overflow fallback) even though real-time scattering uses $O(N \log N)$ and $O(N)$ matrix-free transforms, and store $N$ separate heap arrays rather than a single contiguous delay slab.
* **GAP-003-05 (Incomplete vector fuzzer coverage and asymmetric architecture dispatch):** The vector fuzzing harness omits `6` public kernels (Chebyshev basis, static softclip, static hardclip, in-place scale, stereo interleave, and complex subnormal flush), unit tests for analog polynomial/clipper kernels only test lengths divisible by `8`, 8-lane x86 multiply-accumulate and Chebyshev kernels omit fused multiply-add dispatch, 64-bit ARM lacks vectorized stereo deinterleave/interleave and covariance kernels, and per-channel gain vectorization handles `2` channels while falling back to nested scalar loops for `1`, `4`, and `8` channels.
* **GAP-003-06 (Release-build panic paths on mismatched slice lengths):** Nine vector buffer functions abort via equality assertions on slice length mismatches, and channel linking, lookahead frame processing, and interleaved DC blocking rely on debug-only assertions that turn into out-of-bounds slice panics in optimized release builds.
* **GAP-003-07 (Subnormal fast-log error, single-precision tone phase drift, fade-out endpoint step, and low-rate M-noise biquads):** The fast base-2 logarithm misdecodes positive subnormal inputs by up to `22.5` octaves and maps negative inputs to large positive values, sine and two-tone generators accumulate phase in single precision and propagate NaN through sample clipping when sample rate is zero, fade-out tapering stops one step short of `0.0` at the final sample, and M-noise synthesis instantiates fixed `12 kHz` and `22 kHz` biquads without clamping when Nyquist is at or below `22 kHz`.

---

## Annex A: Interface contract reference { #annex-a-contract }

Concrete type signatures, mathematical recurrence equations, symbolic oracle tolerances, complexity bounds, and file-level defect locations for this specification are maintained in [contracts/dsp-realtime-simd-and-dynamics.md](./contracts/dsp-realtime-simd-and-dynamics.md).

| Functional capability area | Requirement IDs | Contract section |
| :--- | :--- | :--- |
| Thread-affine FTZ/DAZ guards and vector buffer kernels | FR-001, FR-002, FR-003 | Section 1.1 and Section 3 |
| Fast polynomial and rational transcendental approximations | FR-004 | Section 1.2 |
| First-order and second-order ADAA waveshapers | FR-005 | Section 1.3 and Section 2.1 |
| Level detection, dynamics core, lookahead, and smoothers | FR-006, FR-007, FR-008 | Section 1.4 and Section 2.2 |
| Unitary FDN reverberation and sparse velvet-noise decorrelation | FR-009 | Section 1.5 and Section 2.3 |
| Test-signal synthesis, window fades, and lock-in phasors | FR-010 | Section 1.6 and Section 2.4 |

## Annex B: Glossary and acronyms { #annex-b-glossary }

| Term | Expansion and definition |
| :--- | :--- |
| <a id="glossary-adaa"></a>**ADAA** | Antiderivative Anti-Aliasing. Continuous-time convolution waveshaping technique suppressing nonlinear aliasing without oversampling. |
| <a id="glossary-daz"></a>**DAZ** | Denormals-Are-Zero. Hardware floating-point mode treating subnormal input operands as exact zero. |
| <a id="glossary-dc"></a>**DC** | Direct Current. Zero-frequency (`0 Hz`) mean offset component of a discrete-time audio signal. |
| <a id="glossary-dft"></a>**DFT** | Discrete Fourier Transform. Inner-product projection of a finite discrete-time sequence onto complex sinusoidal basis vectors. |
| <a id="glossary-fdn"></a>**FDN** | Feedback Delay Network. Recursive artificial reverberator coupling multiple delay lines through a unitary scattering matrix. |
| <a id="glossary-ftz"></a>**FTZ** | Flush-to-Zero. Hardware floating-point mode replacing subnormal arithmetic results with zero to prevent microcode stalls. |
| <a id="glossary-fwht"></a>**FWHT** | Fast Walsh-Hadamard Transform. In-place $O(N \log N)$ butterfly transform multiplying a vector by a Sylvester-Hadamard matrix. |
| <a id="glossary-imd"></a>**IMD** | Intermodulation Distortion. Nonlinear sum-and-difference distortion products measured under two-tone excitation. |
| <a id="glossary-itu"></a>**ITU** | International Telecommunication Union. Standards body defining ITU-R 468 noise weighting and broadcast audio recommendations. |
| <a id="glossary-lfsr"></a>**LFSR** | Linear-Feedback Shift Register. Binary state machine over $GF(2)$ generating maximal-period pseudorandom bit sequences. |
| <a id="glossary-mls"></a>**MLS** | Maximum Length Sequence. Bipolar deterministic sequence of period $2^m - 1$ with an impulse-like circular autocorrelation. |
| <a id="glossary-nan"></a>**NaN** | Not-a-Number. IEEE 754 floating-point sentinel representing an undefined or unrepresentable numerical result. |
| <a id="glossary-nvn"></a>**NVN** | Non-Decaying Velvet Noise. Sparse ternary-like impulse sequence optimized for flat third-octave magnitude response. |
| <a id="glossary-rms"></a>**RMS** | Root Mean Square. Square root of the mean squared signal amplitude over a discrete window. |
| <a id="glossary-rt60"></a>**RT60** | Reverberation Time 60 dB. Time in seconds required for reverberant sound energy to decay by `60 dB` after source cessation. |
| <a id="glossary-simd"></a>**SIMD** | Single Instruction, Multiple Data. Data-parallel vector CPU execution operating on multiple 32-bit floating-point lanes per instruction. |
| <a id="glossary-svn"></a>**SVN** | Spatialized Velvet Noise. Multi-channel decorrelator distributing an optimized velvet-noise sequence across spatial output channels. |
