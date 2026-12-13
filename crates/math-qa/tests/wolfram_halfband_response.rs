//! Wolfram cross-check: polyphase half-band decimation magnitude.
//!
//! Oracle: `wolfram/halfband_response.wls` (closed-form allpass-branch
//! phases, `|H| = 0.5 |Ae(e^{j2w}) + e^{-jw} Ao(e^{j2w})|`). The Rust
//! side measures the downsampler's steady-state sine gain by DFT at
//! the (possibly aliased) output frequency. Tolerance 2e-3 absolute
//! (sine-fit over finite settling).

use math_audio_analog::oversample::HalfBand2x;
use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};

const CASE: &str = "halfband_response";
const CASE_ID: &str = "math-qa.halfband-response.v1";
const TOL: f64 = 2e-3;

fn measured_gain(freq: f64) -> f64 {
    let mut hb = HalfBand2x::new();
    let settle_pairs = 4096usize;
    let measure_pairs = 2000usize;
    // Output cycles per pair: 2f below the decimated Nyquist (f < 1/4),
    // aliased to 1 - 2f above it. All case frequencies complete whole
    // cycles in `measure_pairs` pairs.
    let f_out = if freq < 0.25 {
        2.0 * freq
    } else {
        1.0 - 2.0 * freq
    };
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    for k in 0..(settle_pairs + measure_pairs) {
        let n0 = 2 * k;
        let pair = [
            (2.0 * std::f64::consts::PI * freq * n0 as f64).cos(),
            (2.0 * std::f64::consts::PI * freq * (n0 + 1) as f64).cos(),
        ];
        let y = hb.downsample(pair);
        if k >= settle_pairs {
            let m = (k - settle_pairs) as f64;
            let angle = 2.0 * std::f64::consts::PI * f_out * m;
            re += y * angle.cos();
            im -= y * angle.sin();
        }
    }
    2.0 / measure_pairs as f64 * (re * re + im * im).sqrt()
}

#[test]
fn wolfram_halfband_response() {
    let Some(ref_json) = reference(CASE, "halfband_response.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);
    let freqs: Vec<f64> =
        serde_json::from_value(ref_json["freqs_cycles_per_up_sample"].clone()).unwrap();
    let expected: Vec<f64> = serde_json::from_value(ref_json["magnitude"].clone()).unwrap();
    assert_eq!(freqs.len(), expected.len());

    let mut max_err = 0.0f64;
    for (freq, want) in freqs.iter().zip(expected.iter()) {
        let got = measured_gain(*freq);
        assert_close_abs(got, *want, TOL, &format!("|H| at f/Fup={freq}"));
        max_err = max_err.max((got - want).abs());
    }
    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "amplitude".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
