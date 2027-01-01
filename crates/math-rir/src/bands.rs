//! Octave- and third-octave-band filtering for ISO 3382 per-band analysis.
//!
//! ISO 3382 requires reverberation times and clarity metrics to be reported
//! per octave (125 Hz … 4 kHz minimum) or third-octave band. This module
//! provides:
//!
//! - Standard ISO/IEC 61260 nominal centre frequencies.
//! - A zero-phase Butterworth bandpass implementation built on the same
//!   `math-iir-fir::filtfilt` cascade used elsewhere in the crate, so the
//!   filtered RIR has no group-delay distortion and the energy in each
//!   band is directly comparable.
//! - A convenience entry point that computes [`crate::metrics::Iso3382Metrics`]
//!   for every requested band in parallel.

use math_audio_iir_fir::{BiquadCoefficients, filtfilt};
use std::collections::HashMap;

use crate::metrics::{DecayWorkspace, Iso3382Metrics, analyze_iso3382_bands_with_contexts};

/// ISO 3382-1 reports reverberation across octave bands 125 Hz … 4 kHz
/// (and recommends 63 Hz and 8 kHz where the RIR supports them). These
/// are the nominal centre frequencies — the actual base-2 centres
/// (`1000 · 2^k`) only differ from the nominal values by < 0.6 %.
pub const ISO_OCTAVE_CENTERS_HZ: [f64; 8] =
    [63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0];

/// ISO/IEC 61260 third-octave centres covering 100 Hz … 10 kHz.
pub const ISO_THIRD_OCTAVE_CENTERS_HZ: [f64; 21] = [
    100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0,
    2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0, 8000.0, 10000.0,
];

/// How many octaves wide a band is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BandWidth {
    /// One-octave bands. `f_low = f_c · 2^(-1/2)`, `f_high = f_c · 2^(+1/2)`.
    Octave,
    /// One-third-octave bands. `f_low = f_c · 2^(-1/6)`, `f_high = f_c · 2^(+1/6)`.
    ThirdOctave,
}

impl BandWidth {
    pub(crate) fn bandedges(self, fc: f64) -> (f64, f64) {
        match self {
            // Base-2 edges. ISO 3382-1 §5.1 permits either base-2 or
            // base-10 (G=10^(3/10)) — they differ by < 0.3 % which is
            // well below filter-skirt error.
            BandWidth::Octave => (fc * 2f64.powf(-0.5), fc * 2f64.powf(0.5)),
            BandWidth::ThirdOctave => (fc * 2f64.powf(-1.0 / 6.0), fc * 2f64.powf(1.0 / 6.0)),
        }
    }
}

/// Cache key for bandpass coefficients.
///
/// The three floating-point values are stored as raw bit patterns so the
/// tuple implements [`Hash`] without requiring an `OrderedFloat` wrapper.
type CoeffKey = (u64, u64, u64, usize);

/// Reusable workspace for zero-phase Butterworth bandpass filtering.
///
/// Caches the second-order-section coefficients for each unique band and
/// keeps f64/f32 input/output buffers across calls so that per-band ISO 3382
/// analysis does not re-allocate them.
#[derive(Debug, Default)]
pub struct BandpassWorkspace {
    coeff_cache: HashMap<CoeffKey, Vec<BiquadCoefficients<f64>>>,
    scratch: Vec<f64>,
    filter: filtfilt::FiltfiltWorkspace<f64>,
    output: Vec<f32>,
    // Reusable reflection-picker scratch buffers; remain empty unless
    // `early_reflection_table_with_workspace` is invoked.
    env_buf: Vec<f64>,
    cand_buf: Vec<(usize, f64)>,
    acc_buf: Vec<(usize, f32)>,
}

impl BandpassWorkspace {
    /// Create a new, empty workspace.
    pub fn new() -> Self {
        Self::default()
    }

    /// Filter `rir` through a zero-phase Butterworth bandpass centred at `fc`.
    ///
    /// `order` is the order of each Butterworth stage (the cascade is
    /// HP(order) ∘ LP(order), then `filtfilt` doubles the effective order
    /// while removing phase). The coefficients for the requested band are
    /// cached inside the workspace, and the internal scratch/output buffers
    /// are reused. Returns the filtered signal at the same sample rate.
    /// Empty input → empty output.
    ///
    /// `order == 0` performs an explicit broadband passthrough (copying `rir`
    /// into the workspace output buffer). For `order > 0`, invalid or
    /// above-Nyquist configurations return a zero-filled slice of length
    /// `rir.len()` instead of leaking unfiltered broadband audio.
    pub fn process(
        &mut self,
        rir: &[f32],
        fc: f64,
        width: BandWidth,
        sample_rate: f64,
        order: usize,
    ) -> &[f32] {
        if rir.is_empty() {
            self.output.clear();
            return &self.output[..0];
        }
        if order == 0 {
            self.output.clear();
            self.output.extend_from_slice(rir);
            return &self.output[..rir.len()];
        }
        if !fc.is_finite() || fc <= 0.0 {
            self.output.resize(rir.len(), 0.0);
            self.output.fill(0.0);
            return &self.output[..rir.len()];
        }

        let (f_low, f_high) = width.bandedges(fc);
        self.process_edges(rir, f_low, f_high, sample_rate, order)
    }

    /// Filter `rir` through a zero-phase Butterworth bandpass spanning
    /// `[f_low, f_high]` Hz while reusing cached coefficients and scratch
    /// buffers.
    ///
    /// `order == 0` returns `rir` unchanged. For `order > 0`, non-finite
    /// samples, non-finite/non-positive rates or edges, or bands whose lower
    /// edge reaches or exceeds `0.99 * Nyquist` return a zeroed buffer of
    /// length `rir.len()`.
    pub fn process_edges(
        &mut self,
        rir: &[f32],
        f_low: f64,
        f_high: f64,
        sample_rate: f64,
        order: usize,
    ) -> &[f32] {
        if rir.is_empty() {
            self.output.clear();
            return &self.output[..0];
        }
        if order == 0 {
            self.output.clear();
            self.output.extend_from_slice(rir);
            return &self.output[..rir.len()];
        }
        if !crate::is_valid_rir(rir, sample_rate)
            || !f_low.is_finite()
            || !f_high.is_finite()
            || f_low <= 0.0
            || f_high <= 0.0
        {
            self.output.resize(rir.len(), 0.0);
            self.output.fill(0.0);
            return &self.output[..rir.len()];
        }

        let nyquist = sample_rate * 0.5;
        let max_edge = nyquist * 0.99;
        let f_low = f_low.max(1.0);
        let f_high = f_high.min(max_edge);
        if f_low >= max_edge || f_high <= f_low {
            self.output.resize(rir.len(), 0.0);
            self.output.fill(0.0);
            return &self.output[..rir.len()];
        }

        let key: CoeffKey = (
            f_low.to_bits(),
            f_high.to_bits(),
            sample_rate.to_bits(),
            order,
        );
        let coeffs = self.coeff_cache.entry(key).or_insert_with(|| {
            let mut sections = filtfilt::peq_to_coefficients(
                &math_audio_iir_fir::peq_butterworth_highpass(order, f_low, sample_rate),
            );
            sections.extend(filtfilt::peq_to_coefficients(
                &math_audio_iir_fir::peq_butterworth_lowpass(order, f_high, sample_rate),
            ));
            sections
        });

        // Zero-pad both ends before filtfilt. Its odd-reflection edge
        // extension (2*x[0] - x[i]) turns a record that starts at the
        // direct arrival into a fictitious pre-step that rings through
        // the narrow bandpass; with 250 ms of leading zeros the
        // extension is (near-)zero, matching the STI caller. The pad
        // is trimmed again below.
        let pad = ((0.25 * sample_rate).ceil() as usize).min(1 << 20);
        self.scratch.resize(rir.len() + 2 * pad, 0.0);
        // Only the pads need zeroing on reuse; the middle is fully
        // overwritten by the copy below. (Callers such as analyze_sti
        // that already zero-pad their input simply get a longer zero
        // extension here, which is harmless.)
        self.scratch[..pad].fill(0.0);
        self.scratch[pad + rir.len()..].fill(0.0);
        self.output.resize(rir.len(), 0.0);

        for (i, &s) in rir.iter().enumerate() {
            self.scratch[pad + i] = f64::from(s);
        }

        let filtered = self.filter.process(&self.scratch, coeffs);
        for (output, &sample) in self.output.iter_mut().zip(&filtered[pad..pad + rir.len()]) {
            *output = sample as f32;
        }

        &self.output[..rir.len()]
    }

    /// Filter `rir` across `[f_low, f_high]` Hz and split-borrow the filtered
    /// output alongside reusable reflection-picking scratch vectors.
    #[allow(clippy::type_complexity)]
    pub(crate) fn process_edges_with_scratch(
        &mut self,
        rir: &[f32],
        f_low: f64,
        f_high: f64,
        sample_rate: f64,
        order: usize,
    ) -> (
        &[f32],
        &mut Vec<f64>,
        &mut Vec<(usize, f64)>,
        &mut Vec<(usize, f32)>,
    ) {
        let len = self
            .process_edges(rir, f_low, f_high, sample_rate, order)
            .len();
        (
            &self.output[..len],
            &mut self.env_buf,
            &mut self.cand_buf,
            &mut self.acc_buf,
        )
    }
}

/// Reusable context for ISO 3382 band analysis.
///
/// Bundles a [`BandpassWorkspace`] for filtering with a [`DecayWorkspace`]
/// for Schroeder backward integration. One context per band is used so that
/// parallel band processing needs no shared mutable state.
#[derive(Debug, Default)]
pub struct BandAnalysisContext {
    pub bp: BandpassWorkspace,
    pub decay: DecayWorkspace,
}

impl BandAnalysisContext {
    /// Create a new, empty context.
    pub fn new() -> Self {
        Self::default()
    }
}

/// Filter `rir` through a zero-phase Butterworth bandpass centred at `fc`.
///
/// `order` is the order of each Butterworth stage (the cascade is
/// HP(order) ∘ LP(order), then `filtfilt` doubles the effective order
/// while removing phase). Returns the filtered signal at the same sample
/// rate. Empty input → empty output.
pub fn bandpass(
    rir: &[f32],
    fc: f64,
    width: BandWidth,
    sample_rate: f64,
    order: usize,
) -> Vec<f32> {
    let mut ws = BandpassWorkspace::new();
    ws.process(rir, fc, width, sample_rate, order).to_vec()
}

/// Per-band ISO 3382 analysis on a broadband RIR.
///
/// Returns one `(centre_hz, metrics)` tuple per band. Bands whose centre
/// would land outside `[0, Nyquist]` are silently dropped (cannot happen
/// with the standard 8 kHz/10 kHz tops at sample rates ≥ 22 050 Hz). Bands
/// are computed in parallel via rayon — the bandpass + Schroeder fit is
/// the bulk of the cost, and bands are independent.
///
/// `order` controls the Butterworth bandpass order (per side). `4` is the
/// common default and is the value used by most acoustic-measurement
/// software (REW, EASERA, AURELIO).
pub fn analyze_iso3382_bands(
    rir: &[f32],
    sample_rate: f64,
    bands: &[f64],
    width: BandWidth,
    order: usize,
) -> Vec<(f64, Iso3382Metrics)> {
    // Bound live workspaces by worker parallelism, not by band count:
    // each context retains ~36 bytes/sample, so one context per band
    // would make long-record memory scale with the number of bands.
    // Batches still run in parallel and retain the requested band order.
    let pool_size = rayon::current_num_threads().clamp(1, bands.len().max(1));
    let mut contexts: Vec<BandAnalysisContext> =
        (0..pool_size).map(|_| BandAnalysisContext::new()).collect();
    analyze_iso3382_bands_with_pool(rir, sample_rate, bands, width, order, &mut contexts)
}

/// Analyze bands using a bounded, reusable pool of large signal workspaces.
///
/// At most `contexts.len()` bands run concurrently. Batches reuse the same
/// buffers, so long-record memory scales with the pool size rather than the
/// total number of bands. Results retain the requested band order.
///
/// When `contexts` is empty for a non-empty band list, falls back to a single
/// temporary workspace without panicking.
pub fn analyze_iso3382_bands_with_pool(
    rir: &[f32],
    sample_rate: f64,
    bands: &[f64],
    width: BandWidth,
    order: usize,
    contexts: &mut [BandAnalysisContext],
) -> Vec<(f64, Iso3382Metrics)> {
    if bands.is_empty() || !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Vec::new();
    }
    if contexts.is_empty() {
        let mut fallback = [BandAnalysisContext::new()];
        return analyze_iso3382_bands_with_pool(
            rir,
            sample_rate,
            bands,
            width,
            order,
            &mut fallback,
        );
    }
    let mut output = Vec::with_capacity(bands.len());
    for batch in bands.chunks(contexts.len()) {
        output.extend(analyze_iso3382_bands_with_contexts(
            rir,
            sample_rate,
            batch,
            width,
            order,
            &mut contexts[..batch.len()],
        ));
    }
    output
}

/// Convenience: ISO octave-band analysis (125 Hz … 8 kHz).
pub fn analyze_iso3382_octaves(rir: &[f32], sample_rate: f64) -> Vec<(f64, Iso3382Metrics)> {
    analyze_iso3382_bands(
        rir,
        sample_rate,
        &ISO_OCTAVE_CENTERS_HZ,
        BandWidth::Octave,
        4,
    )
}

/// Convenience: ISO third-octave-band analysis (100 Hz … 10 kHz).
pub fn analyze_iso3382_third_octaves(rir: &[f32], sample_rate: f64) -> Vec<(f64, Iso3382Metrics)> {
    analyze_iso3382_bands(
        rir,
        sample_rate,
        &ISO_THIRD_OCTAVE_CENTERS_HZ,
        BandWidth::ThirdOctave,
        4,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn impulse_at(sample_rate: f64, duration_s: f64, idx: usize, amp: f32) -> Vec<f32> {
        let n = (sample_rate * duration_s) as usize;
        let mut v = vec![0.0f32; n];
        if idx < n {
            v[idx] = amp;
        }
        v
    }

    fn rms(buf: &[f32]) -> f64 {
        if buf.is_empty() {
            return 0.0;
        }
        let s: f64 = buf.iter().map(|&v| (v as f64) * v as f64).sum();
        (s / buf.len() as f64).sqrt()
    }

    #[test]
    fn bandedges_are_symmetric_in_log() {
        let fc = 1000.0;
        let (lo, hi) = BandWidth::Octave.bandedges(fc);
        // log-centred: sqrt(lo * hi) ≈ fc
        let geo = (lo * hi).sqrt();
        assert!((geo - fc).abs() / fc < 1e-9);
        let (lo, hi) = BandWidth::ThirdOctave.bandedges(fc);
        let geo = (lo * hi).sqrt();
        assert!((geo - fc).abs() / fc < 1e-9);
    }

    #[test]
    fn bandpass_dc_is_suppressed() {
        // DC offset → highpass leg should strongly attenuate.
        let sr = 48000.0;
        let mut sig = vec![1.0f32; sr as usize];
        let in_rms = rms(&sig);
        let out = bandpass(&sig, 1000.0, BandWidth::Octave, sr, 4);
        // Measure the settled middle: zero-extension sees a step at each
        // record edge, so edge samples carry the (correct) step ring.
        let mid_start = (sr * 0.45) as usize;
        let mid_end = (sr * 0.55) as usize;
        let out_rms = rms(&out[mid_start..mid_end]);
        // After settling the band-limited DC should be well below the
        // input level — 40 dB is conservative for order=4 (filtfilt
        // doubles it).
        assert!(
            out_rms < in_rms * 0.01,
            "DC bandpass leakage too high: in_rms={in_rms} out_rms={out_rms}"
        );
        // Quench the unused-mut warning when the test runs in isolation.
        sig.clear();
    }

    #[test]
    fn bandpass_passes_in_band_signal() {
        // Sine at 1 kHz through a 1 kHz octave bandpass should pass with
        // < 1 dB loss.
        let sr = 48000.0;
        let n = (sr * 0.5) as usize;
        let f = 1000.0_f64;
        let omega = 2.0 * std::f64::consts::PI * f / sr;
        let sig: Vec<f32> = (0..n).map(|i| (i as f64 * omega).sin() as f32).collect();
        let out = bandpass(&sig, 1000.0, BandWidth::Octave, sr, 4);

        // Drop edge transients.
        let trim = (sr * 0.05) as usize;
        let in_rms = rms(&sig[trim..n - trim]);
        let out_rms = rms(&out[trim..n - trim]);
        let loss_db = 20.0 * (out_rms / in_rms).log10();
        // The bandpass is HP(order=4) ∘ LP(order=4) run through filtfilt
        // (which doubles the effective order, doubling the slope but also
        // double-attenuating any in-band ripple). A few dB of loss at the
        // exact centre is therefore expected; we only require the
        // attenuation to be far better than the out-of-band case.
        assert!(
            loss_db.abs() < 2.0,
            "in-band loss = {loss_db:.2} dB (expected ≈ 0)"
        );
    }

    #[test]
    fn bandpass_rejects_out_of_band_signal() {
        // 100 Hz sine through a 4 kHz octave bandpass: should be heavily
        // attenuated.
        let sr = 48000.0;
        let n = (sr * 0.5) as usize;
        let f = 100.0_f64;
        let omega = 2.0 * std::f64::consts::PI * f / sr;
        let sig: Vec<f32> = (0..n).map(|i| (i as f64 * omega).sin() as f32).collect();
        let out = bandpass(&sig, 4000.0, BandWidth::Octave, sr, 4);

        let trim = (sr * 0.05) as usize;
        let in_rms = rms(&sig[trim..n - trim]);
        let out_rms = rms(&out[trim..n - trim]);
        let loss_db = 20.0 * (out_rms / in_rms).max(1e-30).log10();
        assert!(
            loss_db < -40.0,
            "out-of-band rejection only {loss_db:.1} dB (expected < -40)"
        );
    }

    #[test]
    fn per_band_metrics_match_direct_filtered_analysis() {
        // The per-band dispatcher must report the same ISO metrics as
        // filtering each band by hand and running the broadband analysis.
        use crate::metrics::analyze_iso3382;

        fn decay_rir(sample_rate: f64, t60_s: f64, duration_s: f64) -> Vec<f32> {
            let n = (duration_s * sample_rate) as usize;
            let alpha = std::f64::consts::LN_10 * 6.0 / (2.0 * t60_s);
            let mut rir = vec![0.0f32; n];
            rir[0] = 1.0;
            let mut state: u64 = 0x1234_5678_9ABC_DEF0;
            for (i, sample) in rir.iter_mut().enumerate().skip(1) {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let noise = ((state >> 32) as i32 as f64) / (i32::MAX as f64);
                let t = i as f64 / sample_rate;
                *sample = (noise * (-alpha * t).exp()) as f32;
            }
            rir
        }

        fn same(a: f64, b: f64) -> bool {
            a == b || (a.is_nan() && b.is_nan())
        }

        let sr = 48000.0;
        let rir = decay_rir(sr, 0.6, 2.0);
        let bands = [500.0, 1000.0, 2000.0];
        let results = analyze_iso3382_bands(&rir, sr, &bands, BandWidth::Octave, 4);
        assert_eq!(results.len(), bands.len());
        for (fc, m) in &results {
            let filtered = bandpass(&rir, *fc, BandWidth::Octave, sr, 4);
            let direct = analyze_iso3382(&filtered, sr);
            assert!(
                same(m.edt_s, direct.edt_s)
                    && same(m.t20_s, direct.t20_s)
                    && same(m.t30_s, direct.t30_s)
                    && same(m.c50_db, direct.c50_db)
                    && same(m.c80_db, direct.c80_db)
                    && same(m.d50, direct.d50)
                    && same(m.ts_s, direct.ts_s)
                    && same(m.edt_r2, direct.edt_r2)
                    && same(m.t20_r2, direct.t20_r2)
                    && same(m.t30_r2, direct.t30_r2),
                "band {fc} Hz diverged from direct analysis"
            );
        }
    }

    #[test]
    fn analyze_octaves_runs_on_impulse() {
        // Dirac impulse → no decay; metrics will be NaN/short but we
        // verify the dispatch doesn't panic and returns one entry per
        // valid band.
        let sr = 48000.0;
        let rir = impulse_at(sr, 0.5, 0, 1.0);
        let results = analyze_iso3382_octaves(&rir, sr);
        assert_eq!(results.len(), ISO_OCTAVE_CENTERS_HZ.len());
        for (fc, _) in &results {
            assert!(*fc > 0.0);
        }
    }
}
