//! Frequency-domain differentiable audio DSP.
//!
//! Math-autodiff provides LTI audio modules whose parameters carry exact
//! analytical gradients of the complex frequency response. A fit loop
//! builds a chain of modules, runs a forward pass in the frequency
//! domain, scores the output with a loss, and backpropagates the gradient
//! into the module parameters. No external automatic-differentiation
//! framework is involved.
//!
//! Building blocks include real FFT and IFFT modules with anti-aliasing
//! envelopes ([`fft`]), gain and delay modules ([`gain`], [`delay`]),
//! learnable dense and orthogonal matrices ([`matrix`]), and feedback
//! recurrences ([`recursion`]). Differentiable filters live in [`iir`]:
//! RBJ biquad, SOS cascade, SVF, graphic EQ, and parametric EQ.
//! [`system`] composes modules in series, parallel, or a shell, and
//! [`graph`] builds index-based Wengert DAGs. [`loss`] provides MSE,
//! log-magnitude, and spectral-convergence losses, and [`optim`] provides
//! `Sgd`, `AdamW`, `LBFGS`, and Gauss-Newton LM optimizers.
//!
//! # Example: build a differentiable biquad
//!
//! ```rust
//! use math_audio_autodiff::iir::biquad::Biquad;
//! use math_audio_iir_fir::BiquadFilterType;
//!
//! // One peak section, one input and one output channel, 1024-point FFT.
//! let mut biquad = Biquad::new(
//!     1024,
//!     48_000.0,
//!     1,
//!     BiquadFilterType::Peak,
//!     1,
//!     1,
//!     30.0,
//! )
//! .expect("valid biquad configuration");
//!
//! // The trainable parameters are (sections, params per section, out, in).
//! assert_eq!(biquad.param.shape(), &[1, 3, 1, 1]);
//! ```
//!
//! # Example: optimize a plain objective with LBFGS
//!
//! The [`optim`] module also optimizes plain `f64` objectives. This
//! minimizes the Rosenbrock function from `(-1.2, 1.0)`:
//!
//! ```rust
//! use math_audio_autodiff::optim::Lbfgs;
//!
//! let result = Lbfgs::default().minimize(&[-1.2, 1.0], |x| {
//!     let (x0, x1) = (x[0], x[1]);
//!     let f = (1.0 - x0).powi(2) + 100.0 * (x1 - x0 * x0).powi(2);
//!     let grad = vec![
//!         -2.0 * (1.0 - x0) - 400.0 * x0 * (x1 - x0 * x0),
//!         200.0 * (x1 - x0 * x0),
//!     ];
//!     (f, grad)
//! });
//!
//! assert!(result.loss < 1e-8);
//! assert!((result.params[0] - 1.0).abs() < 1e-4);
//! assert!((result.params[1] - 1.0).abs() < 1e-4);
//! ```
//!
//! # Runnable examples
//!
//! The `examples/` directory contains complete magnitude-matching fits
//! (FDN, biquad, PEQ, SVF, GEQ, FDN plus direct) that drive the modules
//! above with SGD and print the fitted loss. Run one with:
//!
//! ```shell
//! cargo run --release -p math-autodiff --example biquad_match
//! ```

#![warn(clippy::pedantic)]

pub mod delay;
pub mod dual;
pub mod error;
pub mod fft;
pub mod gain;
pub mod graph;
pub mod iir;
pub mod implicit;
pub mod loss;
pub mod matrix;
pub mod module;
pub mod optim;
pub mod param;
pub mod recursion;
pub mod signals;
pub mod system;
pub mod tensor;
pub mod time_iir;
pub mod transfer;

pub use error::AutodiffError;
