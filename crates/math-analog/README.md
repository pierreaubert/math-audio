# math-analog

* **Author:** Pierre F. Aubert pierre@spinorama.org
* **Date:** 2026-12-27
* **Version:** 0.6

`math-analog` contains host-independent analog-style coloration models for realtime audio. It owns model mathematics and per-channel state. It does not own SOTF parameter metadata, plugin schemas, graph topology, or oversampling wrappers.

## Model families

The crate provides nine model families. `HarmonicModel` gives a controlled second and third harmonic (H2/H3) baseline, `StaticColorModel` gives bounded memoryless curves, and `HammersteinModel` combines Chebyshev branches with output filters. `TapeModel` and `TransformerModel` are bounded stateful stylized targets with explicit slow memory and flux equations. `ConsolePreampModel` is a bounded Wiener-Hammerstein style structure. `DiodeClipperModel`, `TriodeStageModel`, and `ToneStackModel` are component models built from published circuit equations. The annex gives the equation and provenance note for each family.

The common `character` macro is neutral at `0.5`. For memoryless and Hammerstein families it applies a bounded pre-curve bias. Stateful families map it to their documented memory and flux equations.

## Realtime contract

Every model has checked preparation, deterministic reset, in-place interleaved processing, sample-rate-aware control smoothing, finite-input sanitization, a final DC blocker, and zero reported latency. Preparation is the allocation boundary. Processing does not grow buffers or change channel topology.

The stateful targets do not include an internal resampler. A host integration must own 2x/4x oversampling and report any wrapper latency exactly once. SOTF plugin integration is deliberately outside this crate. Hardware-specific coefficients still require a measured reference, while the included stateful models remain explicitly stylized targets.

## Offline analysis and fitting

Offline helpers record sample rate, record length, bin spacing, one-sided normalization, declared rectangular, Hann, Blackman, or flat-top windows, and coherent gain for harmonic and two-tone intermodulation reports. They report out-of-band components at their folded bins and mark them as aliases. None of these helpers uses zero-padding as evidence of increased resolution.

`generate_log_chirp` and `deconvolve_log_chirp` provide an offline swept-sine capture path. The feature-gated `fitting` module accepts independent training and held-out captures, fits FFT magnitude and phase residuals with differential evolution followed by Levenberg-Marquardt, and emits immutable coefficient provenance without changing the default runtime graph. Generate the synthetic fit and held-out harmonic, intermodulation, and transient report with:

```shell
cargo run -p math-analog --features fitting --example fitting_report
```

## Examples

The `model_matrix_report` example applies one declared synthetic fixture to all nine serialized model families and records harmonic, THD/THD+N, intermodulation, transient, DC, and finite-output rows. `console_preamp_report` adds an explicit loudness-matched H2/H3 baseline comparison, and `component_report` records clipper thresholds and symmetry, triode gain, THD, and solver statistics, and tone-stack scoop and sweep evidence against the frozen references. These are characterization evidence, not hardware-validation or listening claims.

## Verification surface

The verification surface includes a 44.1/48/96/192 kHz harmonic matrix at -36/-24/-18/-12/-6/-1 dBFS and 50/100/1k/5k/near-Nyquist test frequencies, H2-H10 in-band checks, direct-versus-ADAA alias reports, 1/2/6/12-channel benchmarks, callback-partition tests, a worst-callback timing report, and an allocation counter around warmed steady-state processing. The benchmark and allocation setup are outside the processing contract. They never run on the audio callback.

## Annex A: Model family details

- `HarmonicModel`. A controlled H2/H3 baseline using `u = tanh(drive * x)` and `v = u + h2 * (2u² - 1) + h3 * (4u³ - 3u)`. H2/H3 are branch strengths relative to the fundamental, not independent spectral oscillators.
- `StaticColorModel`. Bounded `tanh`, `x / (1 + |x|)`, and clamp curves. These are memoryless style curves, not tube, tape, or transformer models.
- `HammersteinModel`. At most five user-supplied Chebyshev branches followed by first-order output filters or bounded biquad/SOS sections. It is a generic model until fitted coefficients and measurement provenance are supplied. `AnalogModel::from_id(2)` selects a documented synthetic generic coloration preset. It is not fitted hardware and has no measurement provenance, while `HammersteinModel::new()` remains the unity identity-branch constructor.
- Public memoryless curve helpers preserve the legacy normalized soft-clip, tube-style, tape-style, and asymmetric equations. The SOTF Saturation wrapper delegates to these helpers rather than duplicating the equations.
- `TapeModel` and `TransformerModel`. Bounded stateful stylized targets with explicit slow memory and flux equations. Their names describe the target family, not a measured hardware claim.
- `ConsolePreampModel`. A bounded Wiener-Hammerstein-style structure with synthetic defaults, append-only model ID 5, and prepared biquad poles. It is not a hardware claim without fitted provenance.
- `DiodeClipperModel`. A Shockley-diode shunt clipper component model (append-only model ID 6) with trapezoidal capacitor integration and a per-sample bounded Newton solve. Silicon and germanium flavors are illustrative documented defaults, not datasheet values.
- `TriodeStageModel`. A Koren-12AX7A common-cathode stage component model (append-only model ID 7) with an implicit plate solve at the documented 350 V / 150 kΩ operating point, normalized to unity small-signal gain. No grid current is modeled. Fixed bias only.
- `ToneStackModel`. The Yeh (DAFx-06) FMV/TMB passive network component model (append-only model ID 8) as an exact state-space discretization with schematic ('59, default) or production value sets. Bass sweeps linearly in v1. Yeh's log taper is deferred.

Memoryless tanh and clipping branches reuse `math-dsp` ADAA1/ADAA2 processors where available.

Tape has optional prepared record and replay EQ shelves, head-bump, level-dependent HF loss, bounded-loop or normalized Jiles-Atherton hysteresis, and sample-rate-aware envelope and memory time constants. Tape, Transformer, and Console/Preamp expose individually gated wow/flutter, noise, hum, and crosstalk defects. Every defect defaults to zero and is excluded from the serialized model defaults. `PowerSupplySag`, `SlewRateLimiter`, and the capped nonlinear solver are reusable component primitives for future measured models.

Settled Off-mode Hammerstein and SoftClip/HardClip static blocks use the runtime-dispatched `math-dsp::simd` helpers with scalar fallbacks. Exact tanh, ADAA, and changing-control paths retain their scalar or stateful semantics.

`level_match_candidate` is an offline listening-test helper. It uses the existing BS.1770/EBU R128 integrated loudness meter to compute a candidate gain relative to a reference, then limits that gain by an explicit sample-peak ceiling. It creates no preference or discrimination result. Human listening must still be blinded, randomized, and recorded separately.

The offline analysis helpers report a transient peak, RMS, peak position, and DC. `downsample_reference` and `compare_alias_reference` provide a separate 127-tap Blackman-windowed sinc reference path for comparing base-rate renders with 2x/4x high-rate renders. Their result is an aliasing proxy and includes the declared reconstruction filter transition band.

## Annex B: Glossary and acronyms

- ADAA. Antiderivative anti-aliasing, a method that reduces aliasing by integrating a nonlinearity.
- BS.1770. ITU-R broadcast loudness measurement standard.
- DAFx. Digital Audio Effects conference series.
- DC. Direct current, the mean value of a signal.
- EBU R128. European Broadcasting Union loudness recommendation.
- FFT. Fast Fourier transform.
- H2/H3. Second and third harmonic distortion components relative to the fundamental.
- IMD. Intermodulation distortion.
- SOS. Second-order section, a biquad filter stage.
- THD. Total harmonic distortion.
- THD+N. Total harmonic distortion plus noise.
