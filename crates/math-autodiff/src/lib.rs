//! Frequency-domain differentiable audio DSP.
//!
//! This crate provides LTI audio modules whose parameters can be optimized
//! via analytical gradients of the complex frequency response.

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
