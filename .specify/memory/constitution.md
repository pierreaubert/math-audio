<!-- Sync Impact Report: template -> v1.0.0 | Inherited Tier 0 v1.0.0 + added math-audio numerical, SIMD, and solver invariants | Templates: .specify/templates/*.md compatible -->
# math-audio Tier 1 constitution

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-27
* **Version:** 1.0.0
* **Ratified:** 2026-12-27
* **Last amended:** 2026-12-27
* **Parent governance:** Tier 0 constitution: `all_of_sotf/.specify/memory/constitution.md` v1.0.0 (Layer 1 foundation workspace)

## Core principles { #core-principles }

### 1. Layer 1 zero-upward dependency isolation { #principle-layer1 }

`math-audio` sits at Layer 1 of the SOTF ecosystem and supplies numerical primitives to `autoeq`, `sotf-capture`, `sotf-daw`, and `sotf`. Crates in `math-audio` MUST NOT depend on any higher-layer SOTF workspace, UI toolkit, audio hardware backend, or network client. Internal crate dependencies MUST respect the acyclic flow from `math-iir-fir` and `math-test-functions` into `math-dsp`, `math-rir`, `math-optimisation`, and `math-autodiff`.

### 2. Finite-input validation and denormal thread safety { #principle-numerical }

Filter constructors and parameter updaters across `math-iir-fir`, `math-dsp`, and `math-analog` (including infallible `Biquad` and State-Variable Filter ([SVF](#glossary-svf)) paths) MUST check frequency, gain, and quality-factor (`Q`) arguments for finiteness and positive bounds so a non-finite parameter cannot poison feedback coefficients. Recursive Infinite Impulse Response ([IIR](#glossary-iir)) and Feedback Delay Network ([FDN](#glossary-fdn)) processors MUST define deterministic non-finite sample recovery.

Scoped Flush-to-Zero ([FTZ](#glossary-ftz)) CPU control-register guards (`MXCSR` on `x86_64`, `FPCR` on `aarch64`) MUST carry a `!Send` and `!Sync` marker (`PhantomData<*mut ()>`) so a guard can never restore floating-point state on a different thread from the one that armed it.

### 3. Cross-architecture SIMD parity and baseline floor { #principle-simd }

Single Instruction, Multiple Data ([SIMD](#glossary-simd)) kernels (`NEON` on `arm64`, `AVX2`/`SSE4.2` on `x86_64`) MUST retain a pure-Rust scalar reference path and MUST agree with that scalar path within explicit, tested floating-point tolerances. Compiled Linux `x86_64` artifacts MUST respect the `x86-64-v2` instruction floor without emitting unconditional `AVX`, `AVX-512`, or AMD-only `SSE4a` instructions outside runtime CPUID dispatch.

### 4. Bounded solver termination and analytical gradient verification { #principle-solvers }

Non-linear solvers in `math-optimisation` (Differential Evolution, Levenberg-Marquardt, COBYLA, ISRES, CMA-ES) MUST honor explicit evaluation budgets, iteration caps, and finite-objective checks without panicking on degenerate candidate vectors. Differentiable Digital Signal Processing ([DSP](#glossary-dsp)) operators in `math-autodiff` MUST verify analytical adjoint gradients against finite-difference numerical Jacobians in unit tests.

## Domain tracks and sizing bounds { #domain-tracks }

Every specification under `math-audio/specs/` MUST use a `NNN-<track>-<feature>` slug from the four registered tracks below, modify at most three crates, and contain at most fifteen tasks in `tasks.md`:

* **`dsp`:** `math-dsp` signal generation, Fast Fourier Transform ([FFT](#glossary-fft)) analysis, EBU R128 loudness, dynamics cores, FDN, psychoacoustics, and SIMD helpers.
* **`iir-fir`:** `math-iir-fir` and `math-analog` biquads, Parametric Equalizer ([PEQ](#glossary-peq)) banks, SVF, Finite Impulse Response ([FIR](#glossary-fir)) design, Kirkeby inversion, and crossovers.
* **`optim`:** `math-optimisation`, `math-autodiff`, `math-test-functions`, and `math-qa` reference validation.
* **`rir-spatial`:** `math-rir`, `math-convex-hull`, and `math-delaunay` room impulse response segmentation, ISO 3382 metrics, and computational geometry.

## Verification gates and governance { #governance }

This constitution inherits all rules from `all_of_sotf/.specify/memory/constitution.md` v1.0.0. Every `plan.md` MUST pass a **Constitution Check** covering numerical finiteness, `!Send` FTZ guards, zero real-time heap allocation in sample-processing loops, and red-to-green test ordering.

Workspace changes MUST pass `cargo test --manifest-path Cargo.toml`, `cargo clippy --manifest-path Cargo.toml --workspace --all-targets -- -D warnings`, and `cargo fmt --all -- --check` (or `just qa-{crate}`). Any public signature or behavioral change in `math-dsp`, `math-iir-fir`, `math-rir`, or `math-optimisation` MUST be preceded by a Tier 0 `contract` spec when downstream `autoeq`, `sotf-capture`, or `sotf-daw` consumers are affected.

---

## Annex A: Normative `math-audio` rules { #annex-a-rules }

### Rule MA-1: Infallible filter constructor finiteness

Public filter constructors and `update_params` methods MUST reject or clamp non-finite and non-positive frequency or `Q` inputs so coefficient arrays never contain `NaN` or infinity.
Enforcement: `cargo test -p math-iir-fir` property and edge-case tests.

### Rule MA-2: Thread-affine FTZ guards

Every RAII guard modifying thread-local floating-point control registers MUST be `!Send` and `!Sync`.
Enforcement: Compile-time static assertion tests in `math-dsp` and `math-iir-fir`.

### Rule MA-3: Scalar-vs-SIMD equivalence

Every architecture-specific SIMD kernel MUST have a deterministic parity test comparing its output against the scalar fallback across unaligned lengths and non-trivial inputs.
Enforcement: `just test` on `arm64` and `x86_64` CI runners.

### Rule MA-4: Adjoint Jacobian check

Every new differentiable operator in `math-autodiff` MUST include a finite-difference gradient check test.
Enforcement: `cargo test -p math-autodiff`.

## Annex B: Glossary and acronyms { #annex-b-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-dsp"></a>**DSP** | Digital Signal Processing. Numerical transformation and analysis of audio signals. | [Principle 4](#principle-solvers) |
| <a id="glossary-fdn"></a>**FDN** | Feedback Delay Network. Recursive multi-delay reverberation and room-modeling structure in `math-dsp`. | [Principle 2](#principle-numerical) |
| <a id="glossary-fft"></a>**FFT** | Fast Fourier Transform. Block frequency-domain transform used across `math-dsp`, `math-rir`, and `math-autodiff`. | [Domain tracks](#domain-tracks) |
| <a id="glossary-fir"></a>**FIR** | Finite Impulse Response. Non-recursive convolution filter structure in `math-iir-fir`. | [Domain tracks](#domain-tracks) |
| <a id="glossary-ftz"></a>**FTZ** | Flush-to-Zero. CPU floating-point mode flushing subnormal values to zero to prevent denormal stalls. | [Principle 2](#principle-numerical) |
| <a id="glossary-iir"></a>**IIR** | Infinite Impulse Response. Recursive filter structure (biquad, SOS, SVF, Kautz) with internal feedback state. | [Principle 2](#principle-numerical) |
| <a id="glossary-peq"></a>**PEQ** | Parametric Equalizer. Cascaded biquad filter bank parameterized by center frequency, gain, and `Q`. | [Domain tracks](#domain-tracks) |
| <a id="glossary-simd"></a>**SIMD** | Single Instruction, Multiple Data. Vectorized CPU instructions (`NEON`, `SSE4.2`, `AVX2`) accelerating DSP loops. | [Principle 3](#principle-simd) |
| <a id="glossary-svf"></a>**SVF** | State-Variable Filter. Zero-delay feedback topology-preserving filter in `math-iir-fir` and `math-autodiff`. | [Principle 2](#principle-numerical) |
