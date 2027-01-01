# math-audio Blueprint

* **Author:** Pierre F. Aubert
* **Date:** 2027-01-01
* **Version:** 0.7.1

This file is the EGM (Elephant-Goldfish Model) Repository Blueprint (Hay) for
`math-audio`. It records the workspace-level contract; the human-maintained
[README.md](./README.md) and the Tier 1 constitution at
[.specify/memory/constitution.md](./.specify/memory/constitution.md) remain
the detailed references.

## System Overview

`math-audio` is the Layer 1 foundation of the SOTF ecosystem: ten pure-Rust
numerical libraries for audio DSP, filter design, optimisation, room
acoustics, and computational geometry. It has no UI, no audio-hardware, and
no network surface; downstream workspaces (`autoeq`, `sotf-daw`,
`sotf-capture`, `sotf`) consume it through pinned revisions. Every crate is
governed by a Spec-Kit specification under `specs/001`–`specs/009`, each
with `spec.md`, `plan.md`, `tasks.md`, and a requirement-traceability table.

## Subdirectories & System Boundaries

- [math-iir-fir](./crates/math-iir-fir/README.md) — IIR/FIR foundation: biquads, SVF, PEQ preset export, crossovers, FIR design; generic over `f32`/`f64`.
- [math-dsp](./crates/math-dsp/README.md) — DSP utilities: signal generation, FFT/Welch analysis, loudness, dynamics, STFT, SIMD kernels. Depends on `math-iir-fir`.
- [math-analog](./crates/math-analog/README.md) — analog-style coloration models with a realtime prepare/reset/process contract. Depends on `math-dsp`, `math-iir-fir` (plus `math-optimisation` under `fitting`).
- [math-autodiff](./crates/math-autodiff/README.md) — frequency-domain differentiable DSP with exact analytical adjoints. Depends on `math-dsp`, `math-iir-fir`.
- [math-optimisation](./crates/math-optimisation/README.md) — nonlinear solvers (DE, CMA-ES, LM, COBYLA, GP-BO, NSGA). Depends on `math-test-functions`.
- [math-test-functions](./crates/math-test-functions/README.md) — 100+ benchmark functions with known minima.
- [math-rir](./crates/math-rir/README.md) — room impulse response analysis: SSIR segmentation, ISO 3382 metrics. Depends on `math-iir-fir`.
- [math-convex-hull](./crates/math-convex-hull/README.md) — 3D Quickhull, volume/surface area, OBJ/HTML export.
- [math-delaunay](./crates/math-delaunay/README.md) — 2D Delaunay triangulation and Voronoi diagrams.
- [math-qa](./crates/math-qa/README.md) — Wolfram Engine cross-validation harness; observes the other nine crates through dev-dependencies only.
- [crates/README.md](./crates/README.md) — crate index, build/test commands, publish order.
- Governance: [.specify/memory/constitution.md](./.specify/memory/constitution.md), specifications in `specs/`, guardrails in `scripts/guardrails/`.

The dependency graph is acyclic: foundations (`math-iir-fir`,
`math-test-functions`, `math-convex-hull`, `math-delaunay`) feed
`math-dsp`, `math-rir`, and `math-optimisation`, which feed `math-analog`
and `math-autodiff`; `math-qa` only observes.

## Global Invariants

- Layer 1 isolation: no upward dependency on SOTF applications, UI, audio hardware, or networking.
- Finite-input discipline (Rule MA-1): infallible constructors and parameter updaters clamp or reject non-finite values so filter coefficients never contain NaN or infinity; recursive processors define deterministic non-finite sample recovery.
- Thread-affine FTZ (Rule MA-2): flush-to-zero RAII guards are `!Send + !Sync` and restore the prior CPU register state on drop, on the arming thread.
- SIMD parity (Rule MA-3): every NEON/AVX2 kernel keeps a scalar reference and a parity test; baseline binaries respect the `x86-64-v2` floor outside runtime CPUID dispatch.
- Bounded solvers and verified adjoints (Rule MA-4): optimisers honour evaluation budgets without panicking on non-finite objectives; every `math-autodiff` operator carries a finite-difference Jacobian test.
- Zero heap allocation in sample-processing loops; red-to-green (tests before fixes) ordering in every specification.
- Specification sizing: at most three crates and fifteen tasks per spec, track-prefixed slugs (`iir-fir`, `dsp`, `optim`, `rir-spatial`).

## Global Side Effects

- Filesystem, caller-supplied paths only: WAV/CSV analysis I/O (`math-dsp`), FIR-design WAV export (`math-iir-fir`), OBJ/HTML mesh export (`math-convex-hull`), optimisation checkpoints and run records (`math-optimisation`).
- Subprocess: exactly one production spawn site — `math-qa` optionally invokes the Wolfram Engine (via `WOLFRAMSCRIPT`/`WolframKernel` environment variables) and otherwise reads checked-in goldens.
- CPU state: scoped, thread-local FTZ/DAZ register writes behind `ScopedFlushToZero` and `ScopedFtz`.
- Network: none in library code; network access exists only in developer install recipes in the `Justfile`.

## System Verification

- Run: `just test` (workspace check + release library tests)
- Run: `just lint` (`cargo clippy --all --features plotly -- -D warnings`)
- Run: `just qa` (per-crate format/clippy/test/coverage ladder plus oracle QA); `just qa-goldens` additionally requires a Wolfram Engine.
