//! Frequency-response helpers for linear DSP models.

use math_audio_iir_fir::{Biquad, BiquadFilterType};
use num_complex::Complex64;
use std::f64::consts::PI;

/// Complex response of an IIR biquad at `freq_hz`.
pub fn biquad_complex_response(biquad: &Biquad<f64>, freq_hz: f64) -> Complex64 {
    if !biquad.srate.is_finite() || biquad.srate <= 0.0 || !freq_hz.is_finite() {
        return Complex64::new(f64::NAN, f64::NAN);
    }
    let (a1, a2, b0, b1, b2) = biquad.constants();
    let omega = 2.0 * PI * freq_hz / biquad.srate;
    let (sin_w, cos_w) = omega.sin_cos();
    let z_inv = Complex64::new(cos_w, -sin_w);
    let z_inv2 = z_inv * z_inv;
    let num = b0 + b1 * z_inv + b2 * z_inv2;
    let den = 1.0 + a1 * z_inv + a2 * z_inv2;
    if den.norm_sqr() == 0.0 {
        return Complex64::new(f64::NAN, f64::NAN);
    }
    num / den
}

/// Complex response of an FIR impulse at `freq_hz`, evaluated via Horner's rule.
pub fn fir_complex_response(taps: &[f64], freq_hz: f64, sample_rate: f64) -> Complex64 {
    if !sample_rate.is_finite() || sample_rate <= 0.0 || !freq_hz.is_finite() {
        return Complex64::new(f64::NAN, f64::NAN);
    }
    if taps.is_empty() {
        return Complex64::new(1.0, 0.0);
    }
    let omega = 2.0 * PI * freq_hz / sample_rate;
    let (sin_w, cos_w) = omega.sin_cos();
    let z_inv = Complex64::new(cos_w, -sin_w);
    let mut acc = Complex64::new(0.0, 0.0);
    for &tap in taps.iter().rev() {
        acc = acc * z_inv + tap;
    }
    acc
}

/// Approximate the runtime LR4 crossover response for one output band.
///
/// The crossover plugin currently uses LR4 internally regardless of the
/// configured type string, so this helper models two cascaded second-order
/// Butterworth sections.
///
/// # Errors
/// Returns an error for invalid sample rate, frequency, cutoff, or output mode.
pub fn lr4_crossover_response(
    output: &str,
    cutoff_hz: f64,
    freq_hz: f64,
    sample_rate: f64,
) -> Result<Complex64, String> {
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Err(format!(
            "sample rate must be finite and positive, got {sample_rate}"
        ));
    }
    let nyquist = sample_rate / 2.0;
    if !cutoff_hz.is_finite() || cutoff_hz <= 0.0 || cutoff_hz >= nyquist {
        return Err(format!(
            "crossover cutoff must be between zero and Nyquist ({nyquist} Hz), got {cutoff_hz}"
        ));
    }
    if !freq_hz.is_finite() || freq_hz < 0.0 || freq_hz > nyquist {
        return Err(format!(
            "response frequency must be between zero and Nyquist ({nyquist} Hz), got {freq_hz}"
        ));
    }
    let filter_type = match output.to_ascii_lowercase().as_str() {
        "low" | "lowpass" | "lp" => BiquadFilterType::Lowpass,
        "high" | "highpass" | "hp" => BiquadFilterType::Highpass,
        "both" => return Ok(Complex64::new(1.0, 0.0)),
        other => return Err(format!("unsupported crossover output mode '{other}'")),
    };
    let section = Biquad::new(
        filter_type,
        cutoff_hz,
        sample_rate,
        std::f64::consts::FRAC_1_SQRT_2,
        0.0,
    );
    let response = biquad_complex_response(&section, freq_hz);
    Ok(response * response)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fir_response_tracks_delay_phase() {
        let taps = [0.0, 1.0];
        let response = fir_complex_response(&taps, 12_000.0, 48_000.0);
        assert!(response.re.abs() < 1e-12);
        assert!((response.im + 1.0).abs() < 1e-12);
    }

    #[test]
    fn lr4_low_high_sum_near_unity_at_crossover() {
        let low = lr4_crossover_response("low", 1_000.0, 1_000.0, 48_000.0).unwrap();
        let high = lr4_crossover_response("high", 1_000.0, 1_000.0, 48_000.0).unwrap();
        assert!((low.norm() - 0.5).abs() < 0.05);
        assert!((high.norm() - 0.5).abs() < 0.05);
        // Defining LR4 property: low + high sums to an allpass of unit
        // magnitude (phase -180° at the crossover frequency).
        let sum = low + high;
        assert!(
            (sum.norm() - 1.0).abs() < 1e-9,
            "|low + high| at fc should be 1, got {}",
            sum.norm()
        );
    }
}
