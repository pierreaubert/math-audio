//! Benchmark functions for optimisation testing.
//!
//! The crate provides more than 100 test functions over `ndarray::Array1<f64>`:
//! unimodal functions such as `sphere` and `rosenbrock`, multimodal functions
//! such as `ackley`, `rastrigin`, and `griewank`, constrained CEC fixtures,
//! and modern composite functions. `get_function_metadata` lists every
//! function with its dimensionality, bounds, and known optimum.
//!
//! # Example
//!
//! ```rust
//! use math_audio_test_functions::{ackley, rosenbrock, sphere};
//! use ndarray::Array1;
//!
//! // The sphere function is zero at the origin.
//! let origin = Array1::<f64>::zeros(3);
//! assert_eq!(sphere(&origin), 0.0);
//!
//! // Rosenbrock has its global minimum at the all-ones vector.
//! let optimum = Array1::from_vec(vec![1.0, 1.0]);
//! assert!(rosenbrock(&optimum).abs() < 1e-12);
//!
//! // Ackley is bounded between 0 and 22, so a random point scores higher.
//! let far = Array1::from_vec(vec![5.0, -5.0]);
//! assert!(ackley(&far) > ackley(&Array1::<f64>::zeros(2)));
//! ```

#![doc = include_str!("../README.md")]
#![doc = include_str!("../REFERENCES.md")]
#![allow(unused)]

pub use functions::*;
use ndarray::{Array1, Array2};
use std::collections::HashMap;

pub mod functions;

mod get;
mod misc;
mod types;

pub use get::*;
pub use misc::*;
pub use types::*;
