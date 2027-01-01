# Math Audio

* **Author:** Pierre F. Aubert pierre@spinorama.org
* **Date:** 2026-12-27
* **Version:** 0.7

Mathematical and DSP libraries for the SOTF audio processing project.

## Crates

| Crate | Lib Name | Description |
|---|---|---|
| [math-iir-fir](math-iir-fir/) | `math_audio_iir_fir` | IIR (Biquad) and FIR filter design, PEQ operations, 9 export formats, SVF |
| [math-dsp](math-dsp/) | `math_audio_dsp` | Signal generation, FFT analysis, acoustic metrics, SIMD, audio features, STFT |
| [math-optimisation](math-optimisation/) | `math_audio_optimisation` | Differential Evolution optimizer, L-SHADE, Levenberg-Marquardt |
| [math-test-functions](math-test-functions/) | `math_audio_test_functions` | 100+ benchmark functions for optimizer validation |
| [math-delaunay](math-delaunay/) | `math_delaunay` | Delaunay triangulation and Voronoi diagrams (port of d3-delaunay) |
| [math-rir](math-rir/) | `math_rir` | Room Impulse Response analysis: SSIR reflection detection, segmentation, mixing time |
| [math-autodiff](math-autodiff/) | `math_audio_autodiff` | Frequency-domain differentiable audio DSP |
| [math-analog](math-analog/) | `math_audio_analog` | Analog-style coloration models for realtime audio |
| [math-convex-hull](math-convex-hull/) | `math_convex_hull` | 3D convex hull via the Quickhull algorithm |
| [math-qa](math-qa/) | `math_qa` | Wolfram Engine cross-validation harness |

## Build and test

```bash
# Build all binaries
just prod

# Run all tests
cargo test --workspace --lib

# Run benchmarks
just bench-math

# Run examples
just examples-math
```

## Publish order

Due to dependency ordering, publish in this sequence:

This mirrors the `publish-math` recipe in the root `Justfile`; `math-qa` is never published.

1. `math-test-functions`
2. `math-optimisation`
3. `math-iir-fir`
4. `math-dsp`
5. `math-rir`
6. `math-delaunay`
7. `math-convex-hull`
8. `math-autodiff`
9. `math-analog`

## Annex A: Dependency graph

```
math-test-functions  (independent)
        |
        v
math-optimisation  (depends on math-test-functions)

math-iir-fir  (independent)
        |
        v
math-dsp  (depends on math-iir-fir)

math-delaunay  (independent)

math-rir  (depends on math-iir-fir)

math-autodiff  (depends on math-iir-fir, math-dsp)

math-analog  (depends on math-dsp and math-iir-fir, with an optional
             math-optimisation dependency behind the `fitting` feature)

math-convex-hull  (independent)

math-qa  (dev-dependencies on all other workspace crates)
```

## Annex B: Glossary and acronyms

- DSP. Digital signal processing.
- FFT. Fast Fourier transform.
- FIR. Finite impulse response filter.
- IIR. Infinite impulse response filter.
- PEQ. Parametric equalizer.
- SSIR. Spatial Segmentation of Impulse Response.
- STFT. Short-time Fourier transform.
- SVF. State variable filter.
