//! Legacy psychoacoustics unit and characterization tests.

use super::*;

#[test]
fn bark_roundtrip_is_close() {
    for &f in &[100.0, 1000.0, 4000.0, 10000.0] {
        let back = bark_to_hz(hz_to_bark(f));
        assert!((back - f).abs() / f < 0.02);
    }
}

#[test]
fn flat_response_has_low_roughness() {
    let freqs = (0..1000)
        .map(|i| 20.0 + (16000.0 - 20.0) * i as f64 / 999.0)
        .collect::<Vec<_>>();
    let spl = vec![70.0; freqs.len()];
    assert!(roughness_from_spectrum(&freqs, &spl) < 1e-10);
}

#[test]
fn listening_level_calibrates_loudness() {
    let freqs = (0..1000)
        .map(|i| 20.0 + (16000.0 - 20.0) * i as f64 / 999.0)
        .collect::<Vec<_>>();
    let relative = vec![0.0; freqs.len()];
    let quiet = total_loudness(&specific_loudness(&freqs, &relative, 50.0));
    let loud = total_loudness(&specific_loudness(&freqs, &relative, 80.0));
    assert!(loud > quiet * 2.0, "loud={loud}, quiet={quiet}");
}

#[test]
fn b12_iso532_one_khz_40_phon_equals_one_sone_and_doubles_per_10_phon() {
    let freqs = BARK_CENTER_FREQUENCIES.to_vec();
    let mut spl = vec![-100.0; freqs.len()];
    let idx_1k = freqs
        .iter()
        .position(|&f| (f - 1_000.0).abs() < 1e-9)
        .expect("1 kHz band");
    spl[idx_1k] = 40.0;
    let l40 = total_loudness(&specific_loudness(&freqs, &spl, 40.0));
    assert!(
        (l40 - 1.0).abs() < 0.05,
        "1 kHz / 40 phon tone should equal ~1.0 sone, got {l40:.4}"
    );
    spl[idx_1k] = 50.0;
    let l50 = total_loudness(&specific_loudness(&freqs, &spl, 50.0));
    let ratio = l50 / l40;
    assert!(
        (1.6..=2.4).contains(&ratio),
        "+10 phon should ~double loudness, got ratio={ratio:.3} ({l40:.3} -> {l50:.3})"
    );
}

#[test]
fn b12_threshold_13_5khz_and_broadband_anchor_are_fixed() {
    const {
        assert!(
            THRESHOLD_IN_QUIET[23] < 25.0,
            "13.5 kHz hearing threshold must follow ISO 226 (~16.5 dB)",
        );
    }
    let freqs: Vec<f64> = (0..256)
        .map(|i| 20.0 * (20_000.0_f64 / 20.0).powf(i as f64 / 255.0))
        .collect();
    let flat = vec![70.0; freqs.len()];
    let mut notched = flat.clone();
    let idx_1k = freqs
        .iter()
        .enumerate()
        .min_by(|a, b| (a.1 - 1_000.0).abs().total_cmp(&(b.1 - 1_000.0).abs()))
        .unwrap()
        .0;
    notched[idx_1k] = 50.0;
    let l_flat = total_loudness(&specific_loudness(&freqs, &flat, 70.0));
    let l_notched = total_loudness(&specific_loudness(&freqs, &notched, 70.0));
    assert!(
        ((l_notched - l_flat) / l_flat).abs() < 0.05,
        "single-bin 1 kHz notch shifted total loudness excessively: {l_flat:.3} vs {l_notched:.3}"
    );
    let l_ltass = total_loudness(&specific_loudness_ltass(&freqs, &flat, 70.0));
    assert!(l_ltass.is_finite() && l_ltass > 0.0 && l_ltass < l_flat);
}

#[test]
fn close_prominent_components_are_rougher_than_wide_components() {
    let freqs = (0..4000)
        .map(|i| 20.0 + (3000.0 - 20.0) * i as f64 / 3999.0)
        .collect::<Vec<_>>();
    let close = peaked_response(&freqs, &[1000.0, 1070.0]);
    let wide = peaked_response(&freqs, &[1000.0, 1800.0]);
    let close_r = roughness_from_spectrum(&freqs, &close);
    let wide_r = roughness_from_spectrum(&freqs, &wide);
    assert!(
        close_r > wide_r,
        "close partials should be rougher: close={close_r}, wide={wide_r}"
    );
}

#[test]
fn convolution_matches_manual_result() {
    let y = convolve_time_domain(&[1.0, 2.0, 3.0], &[0.5, 1.0]);
    assert_eq!(y, vec![0.5, 2.0, 3.5, 3.0]);
}

#[test]
fn fft_convolution_matches_naive_reference() {
    fn naive(signal: &[f64], impulse: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; signal.len() + impulse.len() - 1];
        for (i, &x) in signal.iter().enumerate() {
            for (j, &h) in impulse.iter().enumerate() {
                out[i + j] += x * h;
            }
        }
        out
    }

    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f64 / u32::MAX as f64) * 2.0 - 1.0
    };
    for &(n, m) in &[(1usize, 1usize), (7, 3), (100, 1), (1, 64), (300, 129)] {
        let signal: Vec<f64> = (0..n).map(|_| next()).collect();
        let impulse: Vec<f64> = (0..m).map(|_| next()).collect();
        let got = convolve_time_domain(&signal, &impulse);
        let expected = naive(&signal, &impulse);
        assert_eq!(got.len(), expected.len());
        let peak = expected.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
        for (idx, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (g - e).abs() <= 1e-5 * peak.max(1e-12),
                "n={n} m={m} idx={idx}: got {g}, expected {e}"
            );
        }
    }
}

#[test]
fn bark_spectrum_matches_per_band_scan_reference() {
    fn reference(freqs: &[f64], spl_db: &[f64]) -> [f64; 24] {
        let mut result = [-100.0_f64; 24];
        for band in 0..24 {
            let lo = BARK_BAND_EDGES[band];
            let hi = BARK_BAND_EDGES[band + 1];
            let mut energy_sum = 0.0_f64;
            let mut count = 0u32;
            for (&f, &level) in freqs.iter().zip(spl_db.iter()) {
                if f >= lo && f < hi {
                    energy_sum += 10.0_f64.powf(level / 10.0);
                    count += 1;
                }
            }
            if count > 0 {
                result[band] = 10.0 * (energy_sum / count as f64).log10();
            }
        }
        result
    }

    let sorted: Vec<f64> = (0..1000)
        .map(|i| 20.0 + (16000.0 - 20.0) * i as f64 / 999.0)
        .collect();
    let mut unsorted: Vec<f64> = sorted.iter().step_by(7).copied().collect();
    unsorted.extend(sorted.iter().skip(3).step_by(11));
    unsorted.extend([0.0, 100.0, 15500.0, -5.0, 20000.0]);
    for freqs in [&sorted, &unsorted] {
        let spl: Vec<f64> = freqs
            .iter()
            .map(|&f| 60.0 + 15.0 * (f * 0.01).sin())
            .collect();
        let got = bark_spectrum(freqs, &spl);
        let expected = reference(freqs, &spl);
        for band in 0..24 {
            assert!(
                (got[band] - expected[band]).abs() < 1e-12,
                "band {band}: got {}, expected {}",
                got[band],
                expected[band]
            );
        }
    }
}

#[test]
fn from_response_specific_loudness_matches_standalone() {
    let freqs: Vec<f64> = (0..1000)
        .map(|i| 20.0 + (16000.0 - 20.0) * i as f64 / 999.0)
        .collect();
    let spl: Vec<f64> = freqs
        .iter()
        .map(|&f| 60.0 + 15.0 * (f * 0.01).sin())
        .collect();
    let features = PsychoacousticFeatures::from_response(&freqs, &spl, 75.0);
    let standalone = specific_loudness(&freqs, &spl, 75.0);
    for (band, (&from_features, &standalone_value)) in features
        .specific_loudness
        .iter()
        .zip(standalone.iter())
        .enumerate()
    {
        assert_eq!(
            from_features.to_bits(),
            standalone_value.to_bits(),
            "band {band} should be bit-identical"
        );
    }
}

fn peaked_response(freqs: &[f64], peaks: &[f64]) -> Vec<f64> {
    freqs
        .iter()
        .map(|&f| {
            let peak = peaks
                .iter()
                .map(|&center| {
                    let distance = (f - center) / 8.0;
                    24.0 * (-0.5 * distance * distance).exp()
                })
                .fold(0.0, f64::max);
            60.0 + peak
        })
        .collect()
}
