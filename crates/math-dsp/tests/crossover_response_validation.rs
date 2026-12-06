// Rust guideline compliant 2026-10-09

use math_audio_dsp::response::lr4_crossover_response;

#[test]
fn rejects_invalid_rate_and_out_of_band_frequencies() {
    for output in ["low", "high", "both"] {
        for (cutoff, frequency, sample_rate) in [
            (1_000.0, 1_000.0, 0.0),
            (1_000.0, 1_000.0, f64::NAN),
            (24_000.0, 1_000.0, 48_000.0),
            (1_000.0, -1.0, 48_000.0),
            (1_000.0, 24_001.0, 48_000.0),
            (1_000.0, f64::NAN, 48_000.0),
        ] {
            assert!(lr4_crossover_response(output, cutoff, frequency, sample_rate).is_err());
        }
    }
}

#[test]
fn dc_and_nyquist_are_valid_response_frequencies() {
    for frequency in [0.0, 24_000.0] {
        for output in ["low", "high", "both"] {
            let response = lr4_crossover_response(output, 1_000.0, frequency, 48_000.0).unwrap();
            assert!(response.re.is_finite() && response.im.is_finite());
        }
    }
}
