use ndarray::Array1;
use std::fmt;

/// Canonical arity rule for a benchmark or constraint function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AritySpec {
    /// Function requires an exact coordinate count (e.g. `2` for `beale`, `7` for `g09_objective`).
    Exact(usize),
    /// Function requires at least `min` coordinates (e.g. `min = 1` for `sphere`, `min = 2` for `rosenbrock`).
    AtLeast(usize),
    /// Function requires a positive multiple of `step` (e.g. `step = 4` for full-block `powell`).
    MultipleOf { min: usize, step: usize },
}

impl AritySpec {
    /// Returns `true` when `len` satisfies this arity specification.
    #[must_use]
    pub const fn matches(self, len: usize) -> bool {
        match self {
            Self::Exact(n) => len == n,
            Self::AtLeast(min) => len >= min,
            Self::MultipleOf { min, step } => step > 0 && len >= min && len.is_multiple_of(step),
        }
    }
}

impl fmt::Display for AritySpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Exact(n) => write!(f, "exact({n})"),
            Self::AtLeast(min) => write!(f, "at least {min}"),
            Self::MultipleOf { min, step } => {
                write!(f, "multiple of {step} (at least {min})")
            }
        }
    }
}

/// Non-panicking evaluation error for dynamic or untrusted coordinate vectors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvalError {
    /// The requested function identifier is not present in the catalog.
    UnknownFunction { name: String },
    /// Input vector length does not satisfy the function's required arity.
    InvalidArity {
        name: &'static str,
        expected: AritySpec,
        got: usize,
    },
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownFunction { name } => write!(f, "unknown test function: '{name}'"),
            Self::InvalidArity {
                name,
                expected,
                got,
            } => write!(
                f,
                "invalid arity for '{name}': expected {expected}, got {got}"
            ),
        }
    }
}

impl std::error::Error for EvalError {}

/// Metadata for a test function including bounds, constraints, and other properties
#[derive(Debug, Clone)]
pub struct FunctionMetadata {
    /// Function name
    pub name: String,
    /// Callable objective or constraint function pointer
    pub func: fn(&Array1<f64>) -> f64,
    /// Canonical input arity specification enforced by [`crate::try_evaluate`]
    pub arity: AritySpec,
    /// Bounds for each dimension (min, max)
    pub bounds: Vec<(f64, f64)>,
    /// Global minima locations and values
    pub global_minima: Vec<(Vec<f64>, f64)>,
    /// Inequality constraint functions (should be <= 0 when satisfied)
    pub inequality_constraints: Vec<fn(&Array1<f64>) -> f64>,
    /// Equality constraint functions (should be = 0 when satisfied)
    pub equality_constraints: Vec<fn(&Array1<f64>) -> f64>,
    /// Description of the function
    pub description: String,
    /// Whether the function is multimodal
    pub multimodal: bool,
    /// Typical dimension(s) for the function
    pub dimensions: Vec<usize>,
}
