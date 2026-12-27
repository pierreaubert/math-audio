# math-autodiff

* **Author:** Pierre F. Aubert pierre@spinorama.org
* **Date:** 2026-12-27
* **Version:** 0.6

Frequency-domain differentiable audio DSP.

`math-autodiff` provides linear time-invariant audio modules whose complex frequency response is differentiable with respect to their parameters. Optimization runs in the frequency domain using analytical gradients, so no time-domain automatic differentiation framework is required.

All modules implement `DiffModule<f64>` and expose `forward`, `backward`, `parameters`, `parameters_mut`, `gradients`, and `zero_grad`.

## Example: FDN magnitude-response matching

The `fdn_match` example learns an FDN core that matches a target magnitude response. The model is a `Shell` composed as `Fft -> FDN -> Magnitude`:

```bash
cargo run --release -p math-autodiff --example fdn_match
```

The example builds a 4-channel FDN from `ParallelDelay` delay lines, an orthogonal feedback matrix, and a scalar feedback gain wrapped in `Recursion`. It optimizes the delay values and feedback matrix to minimize the mean squared error (MSE) between the predicted and target magnitude responses.

Five further examples fit single units to target magnitude responses: `biquad_match` fits a single biquad section, `peq_match` fits a parametric EQ cascade, `svf_match` fits a State Variable Filter, `geq_match` fits a graphic EQ, and `fdn_direct_match` matches an FDN core plus a separate direct path using the `Parallel` combiner.

```bash
cargo run --release -p math-autodiff --example biquad_match
cargo run --release -p math-autodiff --example peq_match
cargo run --release -p math-autodiff --example svf_match
cargo run --release -p math-autodiff --example geq_match
cargo run --release -p math-autodiff --example fdn_direct_match
```

## Benchmarks

```bash
cargo bench -p math-autodiff --bench biquad_bench
```

## Tests

```bash
cargo test -p math-autodiff --release
```

## Annex A: Modules

| Module | Description |
|--------|-------------|
| `fft` | Real-to-complex FFT / inverse-FFT differentiable wrapper. |
| `gain` | Frequency-independent real gain matrices and magnitude output. |
| `delay` | MIMO (`Delay`) and diagonal per-channel (`ParallelDelay`) frequency-domain delays. |
| `matrix` | Learnable real matrices: dense (`Dense`) and orthogonal (`Orthogonal`) parameterizations. |
| `recursion` | Closed-loop composition (`Recursion`) for feedback systems such as FDNs. |
| `iir::biquad` | Differentiable RBJ biquad filter. |
| `iir::sos_filter` | Generic learnable cascade of second-order sections. |
| `iir::svf` | State Variable Filter parameterized by `fc`/`R`/`gain`. |
| `iir::geq` | Graphic EQ with fixed ISO frequencies and learnable per-band gains. |
| `iir::peq` | Parametric EQ with learnable frequency, Q, and gain per section. |
| `system` | `Series`, `Parallel`, and `Shell` compositions. |
| `signals` | Signal generators: impulse, sine, linear sweep, uniform white noise, exponential decay, velvet noise. |
| `loss` | MSE loss and backward helper. |
| `optim` | Simple SGD optimizer. |

## Annex B: Glossary and acronyms

- EQ. Equalizer.
- FDN. Feedback Delay Network, a reverberation structure built from delay lines and a feedback matrix.
- FFT. Fast Fourier transform.
- IIR. Infinite impulse response filter.
- ISO. International Organization for Standardization.
- LTI. Linear time-invariant.
- MIMO. Multiple-input, multiple-output.
- MSE. Mean squared error.
- RBJ. Robert Bristow-Johnson biquad filter cookbook.
- SGD. Stochastic gradient descent.
- SVF. State variable filter.
