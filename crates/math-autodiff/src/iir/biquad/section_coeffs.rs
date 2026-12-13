/// Coefficients and their parameter derivatives for a single biquad section.
#[derive(Debug, Clone, Copy)]
pub(super) struct SectionCoeffs {
    pub(super) b: [f64; 3],
    pub(super) a: [f64; 3],
    /// `db_dparam[tap][param]` w.r.t. physical parameters.
    pub(super) db_dparam: [[f64; 3]; 3],
    /// `da_dparam[tap][param]` w.r.t. physical parameters.
    pub(super) da_dparam: [[f64; 3]; 3],
}

impl SectionCoeffs {
    /// Allocate a zeroed coefficient set.
    pub(super) const fn zeros() -> Self {
        Self {
            b: [0.0; 3],
            a: [0.0; 3],
            db_dparam: [[0.0; 3]; 3],
            da_dparam: [[0.0; 3]; 3],
        }
    }
}
