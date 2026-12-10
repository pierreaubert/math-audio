mod differential_evolution;

#[cfg(test)]
pub(crate) use differential_evolution::checked_trial_flat_len;
pub use differential_evolution::*;
