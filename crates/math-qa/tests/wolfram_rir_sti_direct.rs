//! Wolfram cross-check: IEC 60268-16:2020 direct-method STIPA (`analyze_stipa_direct`).
//!
//! Oracle: `wolfram/rir_sti_direct.wls` (7x2 STIPA modulation matrix, sent
//! depth 0.55, analytical exponential MTF, Annex A TI mapping, MTI, and STI).
//! Also verifies `MissingBandEnergy` rejection on single-band (1 kHz) input.

use math_qa::{QaResult, assert_close_abs, emit_result, provenance, reference};
use math_rir::sti::STI_OCTAVE_CENTERS_HZ;
use math_rir::sti_direct::{
    STIPA_MODULATION_FREQUENCIES_HZ, STIPA_SENT_MODULATION_DEPTH, StipaDirectError, StipaOptions,
    analyze_stipa_direct,
};

const CASE: &str = "rir_sti_direct";
const CASE_ID: &str = "math-qa.rir-sti-direct.v1";
const TOL_CONST: f64 = 1e-15;
const TOL_STI: f64 = 0.03;

fn build_stipa_carriers(
    sr: f64,
    duration_s: f64,
    mtf_override: Option<&[[f64; 2]; 7]>,
) -> Vec<f32> {
    let frames = (sr * duration_s).round() as usize;
    let mut signal = vec![0.0_f32; frames];
    let levels_db = [-2.5_f64, 0.5, 0.0, -6.0, -12.0, -18.0, -24.0];
    for (band, &fc) in STI_OCTAVE_CENTERS_HZ.iter().enumerate() {
        let gain = 10.0_f64.powf(levels_db[band] / 20.0);
        let [f1, f2] = STIPA_MODULATION_FREQUENCIES_HZ[band];
        let [m1, m2] = mtf_override.map_or([1.0, 1.0], |m| m[band]);
        let d1 = STIPA_SENT_MODULATION_DEPTH * m1;
        let d2 = STIPA_SENT_MODULATION_DEPTH * m2;
        let wc = std::f64::consts::TAU * fc / sr;
        let w1 = std::f64::consts::TAU * f1 / sr;
        let w2 = std::f64::consts::TAU * f2 / sr;
        for (n, s) in signal.iter_mut().enumerate() {
            let t = n as f64;
            let carrier = (wc * t).sin();
            // Pure sinusoidal intensity modulation at both STIPA frequencies (sum <= 1.1 -> *0.45 keeps positive).
            let intensity = 1.0 + 0.8 * (d1 * (w1 * t).sin() + d2 * (w2 * t).cos());
            *s += (gain * carrier * intensity.max(0.0).sqrt()) as f32;
        }
    }
    signal
}

#[test]
fn wolfram_rir_sti_direct() {
    let Some(ref_json) = reference(CASE, "rir_sti_direct.wls") else {
        return;
    };
    assert_eq!(ref_json["case"], CASE_ID);

    let oracle_mods: [[f64; 2]; 7] =
        serde_json::from_value(ref_json["modulation_frequencies_hz"].clone()).unwrap();
    let oracle_depth = ref_json["sent_depth"].as_f64().unwrap();
    assert_close_abs(
        STIPA_SENT_MODULATION_DEPTH,
        oracle_depth,
        TOL_CONST,
        "STIPA_SENT_MODULATION_DEPTH",
    );
    for (band, (got_pair, want_pair)) in STIPA_MODULATION_FREQUENCIES_HZ
        .iter()
        .zip(oracle_mods.iter())
        .enumerate()
    {
        for (cell, (&g, &w)) in got_pair.iter().zip(want_pair.iter()).enumerate() {
            assert_close_abs(g, w, TOL_CONST, &format!("mod[{band}][{cell}]"));
        }
    }

    let sr = ref_json["sample_rate_hz"].as_f64().unwrap();
    let reference_sig = build_stipa_carriers(sr, 11.0, None);
    let opts = StipaOptions::default();

    let mut max_sti_err = 0.0_f64;
    for entry in ref_json["entries"].as_array().unwrap() {
        let name = entry["name"].as_str().unwrap();
        let expected_mtf: [[f64; 2]; 7] = serde_json::from_value(entry["mtf"].clone()).unwrap();
        let expected_sti = entry["sti"].as_f64().unwrap();

        let received_sig = build_stipa_carriers(sr, 11.0, Some(&expected_mtf));
        let res = analyze_stipa_direct(&received_sig, Some(&reference_sig), sr, &opts)
            .unwrap_or_else(|e| panic!("{name}: analyze_stipa_direct failed: {e}"));

        let sti_err = (res.sti - expected_sti).abs();
        assert_close_abs(res.sti, expected_sti, TOL_STI, &format!("{name} STI"));
        max_sti_err = max_sti_err.max(sti_err);
    }

    // Single-band 1 kHz modulated tone must be rejected as MissingBandEnergy,
    // not scored on stopband leakage.
    let frames = (sr * 11.0).round() as usize;
    let single_band: Vec<f32> = (0..frames)
        .map(|n| {
            let t = n as f64;
            let carrier = (std::f64::consts::TAU * 1000.0 * t / sr).sin();
            let env = (1.0
                + 0.4 * (std::f64::consts::TAU * 2.0 * t / sr).sin()
                + 0.4 * (std::f64::consts::TAU * 10.0 * t / sr).cos())
            .sqrt();
            (carrier * env) as f32
        })
        .collect();
    assert_eq!(
        analyze_stipa_direct(&single_band, None, sr, &opts),
        Err(StipaDirectError::MissingBandEnergy),
        "single-band signal must fail with MissingBandEnergy"
    );

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "STI".to_string(),
        error: max_sti_err,
        tolerance: TOL_STI,
        allowance_sha256: math_qa::allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
