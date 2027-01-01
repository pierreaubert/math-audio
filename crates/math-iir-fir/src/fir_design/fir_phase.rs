use super::super::fir::{WindowType, generate_window_into};
use super::pre_ringing_config::{PreRingingConfig, PreRingingMethod, suppress_pre_ringing};

/// Phase type for FIR generation
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
pub enum FirPhase {
    /// Linear phase (symmetrical impulse response, constant delay)
    #[default]
    Linear,
    /// Minimum phase (causal, minimum delay, concentrates energy at start)
    Minimum,
    /// Kirkeby regularized inversion (mixed phase, good for room correction)
    Kirkeby,
}

impl FirPhase {
    /// Returns the short string representation of the phase type.
    pub fn short_name(&self) -> &'static str {
        match self {
            FirPhase::Linear => "LIN",
            FirPhase::Minimum => "MIN",
            FirPhase::Kirkeby => "KIRK",
        }
    }

    /// Returns the long string representation of the phase type.
    pub fn long_name(&self) -> &'static str {
        match self {
            FirPhase::Linear => "Linear",
            FirPhase::Minimum => "Minimum",
            FirPhase::Kirkeby => "Kirkeby",
        }
    }
}

/// Finalize impulse response with windowing and centering, reusing `window_buf`
/// to avoid intermediate window allocations.
pub(super) fn finalize_impulse_response(
    ir: &[f64],
    n_taps: usize,
    phase: FirPhase,
    window_type: &WindowType,
    pre_ringing: Option<&PreRingingConfig>,
    sample_rate: f64,
    window_buf: &mut Vec<f64>,
) -> Vec<f64> {
    let fft_size = ir.len();
    let mut final_ir;

    if phase == FirPhase::Linear {
        // Rotate to center for linear phase
        let center = n_taps / 2;
        final_ir = vec![0.0; n_taps];

        for (i, val) in final_ir.iter_mut().enumerate().take(n_taps) {
            let shift = i as isize - center as isize;
            let ir_idx = if shift < 0 {
                fft_size as isize + shift
            } else {
                shift
            };
            *val = ir[ir_idx as usize];
        }
    } else {
        // Minimum phase: Impulse is already at 0. Just truncate.
        final_ir = ir[..n_taps].to_vec();
    }

    // Apply window: linear-phase IRs peak at n_taps / 2 (symmetric two-sided window),
    // while minimum-phase IRs peak at index 0 and require a right-half causal window
    // starting at 1.0 so the main impulse is not zeroed out.
    let kaiser_beta = 5.0;
    if phase == FirPhase::Linear {
        if let Some(config) = pre_ringing
            && matches!(config.method, PreRingingMethod::SelectiveAllpass { .. })
            && *window_type != WindowType::Rectangular
            && n_taps > 0
        {
            // Keep the interior flat at 1.0 to preserve the shifted causal tail
            // produced by selective all-pass pole reflection.
            let edge = (n_taps / 7).max(1);
            let taper_len = 2 * edge;
            if window_buf.len() < taper_len {
                window_buf.resize(taper_len, 0.0);
            }
            generate_window_into(taper_len, *window_type, kaiser_beta, window_buf);
            for i in 0..edge {
                final_ir[i] *= window_buf[i];
                final_ir[n_taps - 1 - i] *= window_buf[i];
            }
        } else {
            if window_buf.len() < n_taps {
                window_buf.resize(n_taps, 0.0);
            }
            generate_window_into(n_taps, *window_type, kaiser_beta, window_buf);
            for (x, &w) in final_ir.iter_mut().zip(window_buf[..n_taps].iter()) {
                *x *= w;
            }
        }
    } else if n_taps > 0 {
        let full_len = 2 * n_taps - 1;
        if window_buf.len() < full_len {
            window_buf.resize(full_len, 0.0);
        }
        generate_window_into(full_len, *window_type, kaiser_beta, window_buf);
        for (x, &w) in final_ir
            .iter_mut()
            .zip(window_buf[n_taps - 1..full_len].iter())
        {
            *x *= w;
        }
    }

    // Apply pre-ringing time-envelope suppression if configured.
    // SelectiveAllpass is applied in the frequency domain prior to IFFT/windowing.
    if let Some(config) = pre_ringing
        && matches!(config.method, PreRingingMethod::TimeEnvelopeClip)
    {
        suppress_pre_ringing(&mut final_ir, config, sample_rate);
    }

    final_ir
}
