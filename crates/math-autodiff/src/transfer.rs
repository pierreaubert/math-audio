//! Unified complex z-plane contour [`ZContour`] and [`TransferModule`] trait
//! for frequency-domain LTI audio systems.
//!
//! Threading a single [`ZContour`] through `Shell`, `Recursion`, `Delay`, and
//! `Biquad`/`SosFilter` guarantees every module evaluates its transfer function
//! on the exact same circle `z_k = gamma^{-1} * exp(j * 2 * pi * k / nfft)`
//! (FLAMO, Dal Santo et al., ICASSP 2025).

use ndarray::Array3;
use num_complex::Complex;

use crate::error::AutodiffError;
use crate::module::{Scalar, fconst, to_f64};

/// Complex evaluation contour `z^{-1}_k = gamma * exp(-j * 2 * pi * k / nfft)`
/// for `k = 0 ..= nfft / 2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZContour<T: Scalar = f64> {
    /// Full FFT size (`n_bins = nfft / 2 + 1`).
    pub nfft: usize,
    /// Anti-aliasing radial damping factor `gamma = 10^(-|alias_decay_db| / (20 * nfft))`.
    pub gamma: T,
}

impl<T: Scalar> ZContour<T> {
    /// Construct a `ZContour` from `nfft` and `alias_decay_db >= 0`.
    ///
    /// # Errors
    ///
    /// Returns an error if `nfft == 0` or `alias_decay_db` is non-finite.
    pub fn from_alias_decay(nfft: usize, alias_decay_db: T) -> Result<Self, AutodiffError> {
        if nfft == 0 {
            return Err(AutodiffError::Message(
                "ZContour: nfft must be greater than 0".to_string(),
            ));
        }
        let decay = to_f64(alias_decay_db);
        if !decay.is_finite() {
            return Err(AutodiffError::Message(
                "ZContour: alias_decay_db must be finite".to_string(),
            ));
        }
        #[allow(
            clippy::cast_precision_loss,
            reason = "nfft fits comfortably in f64 mantissa"
        )]
        let gamma = 10.0_f64.powf(-decay.abs() / (20.0 * nfft as f64));
        Ok(Self {
            nfft,
            gamma: fconst::<T>(gamma),
        })
    }

    /// Number of one-sided RFFT frequency bins (`nfft / 2 + 1`).
    #[must_use]
    pub const fn n_bins(&self) -> usize {
        self.nfft / 2 + 1
    }

    /// Evaluate `z^{-1}_k = gamma * exp(-j * 2 * pi * k / nfft)` for all
    /// one-sided bins `k = 0..n_bins()`, enforcing exact real endpoints at DC
    /// (`k = 0`) and Nyquist (`k = nfft / 2` for even `nfft`).
    #[must_use]
    pub fn z_inv_grid(&self) -> Vec<Complex<T>> {
        let n_bins = self.n_bins();
        let g = to_f64(self.gamma);
        let mut grid = Vec::with_capacity(n_bins);
        #[allow(
            clippy::cast_precision_loss,
            reason = "nfft and bin indices fit comfortably in f64 mantissa"
        )]
        for k in 0..n_bins {
            let c = if k == 0 {
                Complex::new(g, 0.0)
            } else if self.nfft.is_multiple_of(2) && k == self.nfft / 2 {
                Complex::new(-g, 0.0)
            } else {
                let omega = std::f64::consts::TAU * k as f64 / self.nfft as f64;
                let (s, c_val) = omega.sin_cos();
                Complex::new(g * c_val, -g * s)
            };
            grid.push(Complex::new(fconst::<T>(c.re), fconst::<T>(c.im)));
        }
        grid
    }
}

/// First-class frequency-domain LTI transfer-matrix module.
///
/// Unlike signal-level `DiffModule<T>` (which transforms `(batch, bins, ch)`),
/// a [`TransferModule`] directly produces its `(n_bins, out_ch, in_ch)`
/// complex transfer matrix on a [`ZContour`], eliminating impulse-batch
/// fabrication in `Recursion`.
pub trait TransferModule<T: Scalar> {
    /// Number of input channels.
    fn input_channels(&self) -> usize;
    /// Number of output channels.
    fn output_channels(&self) -> usize;

    /// Evaluate the `(n_bins, out_ch, in_ch)` transfer matrix on `contour`.
    ///
    /// # Errors
    ///
    /// Returns an error if the contour is incompatible with the module.
    fn transfer_response(&self, contour: &ZContour<T>)
    -> Result<Array3<Complex<T>>, AutodiffError>;
}

#[cfg(test)]
mod tests {
    use super::ZContour;

    #[test]
    fn z_contour_endpoints_are_exact_real_with_gamma_radius() {
        let contour = ZContour::<f64>::from_alias_decay(64, 60.0).expect("valid");
        let grid = contour.z_inv_grid();
        assert_eq!(grid.len(), 33);
        assert_eq!(grid[0].im, 0.0);
        assert_eq!(grid[32].im, 0.0);
        assert!((grid[0].re - contour.gamma).abs() < 1e-15);
        assert!((grid[32].re + contour.gamma).abs() < 1e-15);
        for z in &grid {
            assert!((z.norm() - contour.gamma).abs() < 1e-14);
        }
    }
}
