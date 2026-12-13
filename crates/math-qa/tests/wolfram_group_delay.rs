//! Wolfram cross-check: group delay of a pure delay on a dense grid.
//!
//! Oracle: `wolfram/group_delay.wls` (tau = 10 ms everywhere). The
//! production order (differentiate on the dense FFT grid, then
//! resample the delay) is exercised here at its public boundary,
//! `compute_group_delay`; the two production callers are pinned by
//! the in-crate tests `ess_adapter_group_delay_of_pure_delay_is_flat`
//! and `legacy_fft_group_delay_of_pure_delay_is_flat` (the latter
//! also covers the Nyquist bin in the top averaging band).

use math_audio_dsp::compute_group_delay;
use math_qa::{QaResult, emit_result, provenance, reference};

const CASE: &str = "group_delay";
const CASE_ID: &str = "math-qa.group-delay.v1";
// f32 frequency/phase grids quantize the central difference to a
// few 1e-2 ms; the sparse-grid aliasing this guards against is a
// 15 ms sign-flipping error, three orders larger.
const TOL_MS: f64 = 0.05;

#[test]
fn wolfram_group_delay() {
    let Some(ref_json) = reference(CASE, "group_delay.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let tau_ms: f64 = serde_json::from_value(ref_json["delay_ms"].clone()).unwrap();
    let want_freqs: Vec<f64> = serde_json::from_value(ref_json["freqs_hz"].clone()).unwrap();
    let want: Vec<f64> = serde_json::from_value(ref_json["group_delay_ms"].clone()).unwrap();

    // Dense FFT grid: 2^15 bins at 48 kHz (phase step 5.3 degrees,
    // far below the 180-degree unwrap limit, while keeping f32
    // frequency-grid quantization small).
    let fs = 48_000.0f32;
    let n_fft = 32_768usize;
    let df = fs / n_fft as f32;
    let tau = (tau_ms / 1000.0) as f32;
    let dense_freqs: Vec<f32> = (0..=n_fft / 2).map(|k| k as f32 * df).collect();
    // Phase generated in f64: in f32 the argument reduction of
    // 2*pi*f*tau (~1177 rad at 18.7 kHz) alone would swamp the
    // 0.01 ms tolerance before compute_group_delay even runs.
    let dense_phase: Vec<f32> = dense_freqs
        .iter()
        .map(|&f| {
            let wrapped = (-2.0 * std::f64::consts::PI * f64::from(f) * f64::from(tau))
                .rem_euclid(2.0 * std::f64::consts::PI);
            let deg = wrapped.to_degrees();
            (if deg > 180.0 { deg - 360.0 } else { deg }) as f32
        })
        .collect();
    let dense_gd = compute_group_delay(&dense_freqs, &dense_phase);

    let mut max_err = 0.0f64;
    for (f, expected) in want_freqs.iter().zip(want.iter()) {
        let bin = ((*f as f32 / df).round() as usize).min(dense_gd.len() - 1);
        let got = f64::from(dense_gd[bin]);
        let err = (got - expected).abs();
        assert!(
            err <= TOL_MS,
            "group delay at {f} Hz: {got} ms vs {expected} ms"
        );
        max_err = max_err.max(err);
    }
    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "ms".to_string(),
        error: max_err,
        tolerance: TOL_MS,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
