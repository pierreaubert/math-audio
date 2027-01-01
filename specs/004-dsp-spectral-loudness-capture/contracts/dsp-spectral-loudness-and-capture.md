# Contract: `math-dsp` spectral analysis, loudness, psychoacoustics, and capture

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Crate:** `math-dsp` (library target `math_audio_dsp` v0.7.0)
* **Specification:** [../spec.md](../spec.md)

## 1. Reverse-engineered Rust API surface { #api-surface }

The spectral, perceptual, matrix-inversion, and acoustic-capture track of `math-dsp` builds strictly on `math-iir-fir`, `rustfft`, `realfft`, `ndarray`, `nalgebra`, `hound`, and `rayon` with zero upward SOTF dependencies.

### 1.1 Spectral analysis, linear responses, and system identification (`analysis`, `response`, `waveform`) { #api-analysis }

```rust
// response.rs
pub fn biquad_complex_response(biquad: &Biquad<f64>, freq_hz: f64) -> Complex64;
pub fn fir_complex_response(taps: &[f64], freq_hz: f64, sample_rate: f64) -> Complex64;
pub fn lr4_crossover_response(
    output: &str, cutoff_hz: f64, freq_hz: f64, sample_rate: f64,
) -> Result<Complex64, String>;

// analysis/analyzer.rs & analysis/
pub struct SpectrumAnalyzer { /* cached RealToComplex<f32>, Hann & scaled windows, scratch, accumulators */ }
impl SpectrumAnalyzer {
    pub fn new(fft_size: usize) -> Self;
    pub fn welch(&mut self, signal: &[f32], sample_rate: u32, overlap: f32) -> SpectrumResult;
    pub fn welch_into(
        &mut self, signal: &[f32], sample_rate: u32, overlap: f32,
        frequencies: &mut [f32], magnitudes_db: &mut [f32], phases_deg: &mut [f32],
    ) -> Result<(), String>;
}

pub fn analyze_wav_buffer(samples: &[f32], sample_rate: u32, config: &WavAnalysisConfig) -> Result<WavAnalysisOutput, String>;
pub fn analyze_wav_file(path: &Path, config: &WavAnalysisConfig) -> Result<WavAnalysisOutput, String>;
pub fn compute_h1_transfer_response(reference: &[f32], recorded: &[f32], sample_rate: u32, fft_size: usize, overlap: f32) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>), String>;
pub fn compute_group_delay(frequencies: &[f32], phases_deg: &[f32]) -> Vec<f32>;
pub fn compute_rt60_broadband(impulse: &[f32], sample_rate: f32) -> f32;
pub fn compute_rt60_spectrum(impulse: &[f32], sample_rate: f32, frequencies: &[f32]) -> Vec<f32>;
pub fn compute_clarity_spectrum(impulse: &[f32], sample_rate: f32, frequencies: &[f32]) -> (Vec<f32>, Vec<f32>);
pub fn compute_impulse_response_from_fr(frequencies: &[f32], magnitudes_db: &[f32], phases_deg: Option<&[f32]>, sample_rate: u32, fft_size: usize) -> Result<Vec<f32>, String>;
pub fn compute_windowed_fr(ir: &[f32], sample_rate: f32, window_ms: f32, fft_size: usize) -> Result<WindowedFrequencyResponse, String>;
pub fn compute_spectrogram(signal: &[f32], sample_rate: u32, window_size: usize, hop_size: usize) -> (Vec<Vec<f32>>, Vec<f32>, Vec<f32>);
pub fn estimate_lag_with_confidence(reference: &[f32], recorded: &[f32]) -> Result<LagEstimate, String>;
pub fn cross_correlate_envelope(probe: &[f32], recorded: &[f32], sample_rate: u32) -> Result<CrossCorrelationEnvelopeResult, String>;
pub fn deconvolve_sweep(recording: &[f32], reference: &[f32]) -> Result<Vec<f32>, String>;
pub fn deconvolve_mls_to_ir(recorded: &[f32], order: u8) -> Result<Vec<f32>, String>;
pub fn smooth_response_f32(frequencies: &[f32], values: &[f32], octaves: f32) -> Vec<f32>;
pub fn smooth_response_f64(frequencies: &[f64], values: &[f64], octaves: f64) -> Vec<f64>;
pub struct MicrophoneCompensation { pub frequencies: Vec<f32>, pub spl_db: Vec<f32> }
pub fn compute_waveform(mono_samples: &[f32]) -> Vec<u8>;
```

### 1.2 Time-frequency, phase-integration, and modal estimators (`stft`, `rtpghi`, `tonal_transient`, `esprit`, `instantaneous_frequency`) { #api-tf }

```rust
// stft/
pub struct RealFftProcessor { pub fft_size: usize, pub spectrum_size: usize, pub time_buffer: Vec<f32>, pub freq_buffer: Vec<Complex<f32>> }
pub struct BatchedRealFftProcessor { /* contiguous channel-major time_buffers and freq_buffers */ }
pub struct DualWindowStft { /* COLA analysis_window, synthesis_window, RingAccumulator, output_accum */ }
impl DualWindowStft {
    pub fn new(analysis_size: usize, synthesis_size: usize, hop_size: usize) -> Self;
    pub fn analyze(&mut self, sample: f32) -> bool;
    pub fn freq_buffer_mut(&mut self) -> &mut [Complex<f32>];
    pub fn synthesize_in_place(&mut self);
    pub fn read_output(&mut self) -> f32;
    pub fn process_block<F: FnMut(&mut [Complex<f32>])>(&mut self, input: &[f32], output: &mut [f32], process_fn: F);
    pub fn finish_into<F: FnMut(&mut [Complex<f32>])>(&mut self, output: &mut [f32], process_fn: F);
    pub fn latency_samples(&self) -> usize;
    pub fn reset(&mut self);
}
pub fn design_dual_windows(analysis_size: usize, synthesis_size: usize, hop_size: usize) -> (Vec<f32>, Vec<f32>);

// rtpghi/, tonal_transient.rs, esprit.rs, instantaneous_frequency.rs
pub struct RtpghiProcessor { /* Cauchy-Riemann gradients + pre-allocated scratch_heap */ }
impl RtpghiProcessor {
    pub fn new(fft_size: usize, hop_size: usize) -> Self;
    pub fn process_frame(&mut self, magnitudes: &[f32]) -> Vec<f32>;
    pub fn process_frame_into(&mut self, magnitudes: &[f32], phases_out: &mut [f32]);
}
pub struct TonalTransientSeparator { /* rolling time_history + freq median + scale-invariant Wiener masks */ }
impl TonalTransientSeparator {
    pub fn new(num_bins: usize, time_kernel: usize, freq_kernel: usize) -> Self;
    pub fn set_mask_power(&mut self, power: f32);
    pub fn process(&mut self, magnitudes: &[f32], mask_tonal: &mut [f32], mask_transient: &mut [f32]);
    pub fn reset(&mut self);
}
pub fn esprit(signal: &[f32], sample_rate: f32, model_order: Option<usize>, window_size: Option<usize>) -> Vec<SinusoidEstimate>;
pub fn estimate_model_order(singular_values: &[f64], num_snapshots: usize, criterion: ModelOrderCriterion) -> usize;
pub fn analytic_signal(signal: &[f32]) -> Vec<Complex<f32>>;
pub fn instantaneous_frequency(signal: &[f32], sample_rate: f32) -> InstantaneousFrequencyResult;
pub fn subband_instantaneous_frequency(signal: &[f32], sample_rate: f32, num_bands: Option<usize>) -> Vec<f32>;
```

### 1.3 Room impulse response spectral diagnostics (`fdw`, `rir_early_late`, `rir_waterfall`, `rir_wavelet`) { #api-rir-spectral }

```rust
pub fn analyze_impulse_response_fdw(
    impulse_response: &[f32], sample_rate: f32, direct_sound_sample: Option<usize>, config: &FdwConfig,
) -> Result<FdwAnalysis, String>;

pub fn envelope_peak(signal: &[f32], sample_rate: f64) -> (usize, f32);
pub fn sub_lowpass_envelope_peak(ir: &[f32], sample_rate: f64) -> (usize, f32);
pub fn split_early_late(ir: &[f32], direct_sample: usize, sample_rate: f64, split_ms: f64) -> (Vec<f32>, Vec<f32>);
pub fn third_octave_spl(early: &[f32], late: &[f32], sample_rate: f64) -> Vec<ThirdOctaveSpl>;
pub fn third_octave_contributions(early: &[f32], late: &[f32], sample_rate: f64) -> Vec<ThirdOctaveContribution>;

pub fn waterfall_grid(ir: &[f32], sample_rate: f64, config: &WaterfallConfig) -> WaterfallGrid;
pub fn waterfall_grid_at(ir: &[f32], sample_rate: f64, direct_sample: usize, config: &WaterfallConfig) -> WaterfallGrid;
pub fn detect_resonances(ir: &[f32], sample_rate: f64, config: &WaterfallConfig) -> Vec<Resonance>;

pub fn wavelet_heatmap(ir: &[f32], sample_rate: f64, config: &WaveletConfig) -> WaveletHeatmap;
pub fn wavelet_heatmap_at(ir: &[f32], sample_rate: f64, direct_sample: usize, config: &WaveletConfig) -> WaveletHeatmap;
pub fn wavelet_heatmap_detailed(ir: &[f32], sample_rate: f64, config: &WaveletConfig) -> WaveletHeatmap;
```

### 1.4 Loudness metering, ReplayGain, true peak, and audio features (`ebur128`, `binaural_loudness`, `replaygain`, `true_peak`, `audio_features`) { #api-loudness }

```rust
pub struct EbuR128 { /* KWeightFilter per channel, SubBlockRing(4, 30), VecDeque<f64> gating_blocks, TruePeakDetector */ }
impl EbuR128 {
    pub fn new<S: Into<f64>>(channels: u32, sample_rate: S, mode: Mode) -> Result<Self, String>;
    pub fn reserve_gating_blocks(&mut self, total_blocks: usize);
    pub fn add_frames_f32(&mut self, samples: &[f32]) -> Result<(), String>;
    pub fn loudness_momentary(&self) -> Result<f64, String>;
    pub fn loudness_shortterm(&self) -> Result<f64, String>;
    pub fn loudness_global(&self) -> Result<f64, String>;
    pub fn sample_peak(&self, channel: u32) -> Result<f64, String>;
    pub fn prev_true_peak(&mut self, channel: u32) -> Result<f64, String>;
    pub fn finish_true_peak(&mut self);
    pub fn gating_block_count_and_energy(&self) -> Option<(u64, f64)>;
    pub fn gating_blocks_above_absolute_gate(&self) -> Vec<f64>;
    pub fn reset(&mut self);
}

pub struct BinauralLoudness { /* wraps 2-channel EbuR128 + cumulative true peak + BinauralDownmix */ }
pub struct BinauralDownmix { /* explicit or ITU-R BS.775 5.0/5.1/7.1 downmix gain matrix */ }

pub struct ReplayGainAnalyzer { /* Mode::I | Mode::SAMPLE_PEAK, -18.0 LUFS reference */ }
pub fn compute_album_gain(tracks: &[(f64, u64, f64)]) -> Option<(f64, f64)>;
pub fn compute_album_gain_pooled(tracks: &[(f64, Vec<f64>)]) -> Option<(f64, f64)>;

pub struct TruePeakDetector { /* 4x oversampled 48-tap BS.1770 polyphase FIR */ }
impl TruePeakDetector {
    pub fn new() -> Self;
    pub fn process(&mut self, sample: f32) -> f32;
    pub fn process_linear(&mut self, sample: f32) -> f32;
    pub fn finish(&mut self);
    pub fn peak_db(&self) -> f32;
    pub fn peak_linear(&self) -> f32;
    pub fn reset(&mut self);
}

pub struct FeatureExtractor { /* 512-sample f64 RealFft, spectral centroid/rolloff/flatness, onset tempo */ }
pub struct AudioFeatureExtractor { /* 23-element normalized [-1, 1] feature vector incl. 13 chroma features */ }
```

### 1.5 Psychoacoustics and binaural CTC matrix (`psychoacoustics`, `binaural_matrix`, `state_space_hrtf`) { #api-psycho-ctc }

```rust
// psychoacoustics/
pub fn iso226_hearing_threshold_db(freq_hz: f64) -> f64;
pub fn iso226_spl_for_phon(freq_hz: f64, phon: f64) -> f64;
pub fn sharpness(specific_loudness: &[f64; 24]) -> f64;
pub fn din45692_weight(bark_z: f64) -> f64;
pub fn ecma_bark_to_hz(z: f64) -> f64;
pub fn ecma_hz_to_bark(freq_hz: f64) -> f64;
pub fn ecma_critical_bandwidth_hz(z: f64) -> f64;
pub struct GammatoneBankState { /* 53 half-Bark 4th-order complex IIR bands + FFT Hilbert workspace */ }
pub struct Ecma418Analyzer { /* OuterMiddleEarFilter + Resampler48k + GammatoneBankState + Sottek tonal/noise/roughness */ }

// binaural_matrix/
pub struct TransferMatrixBin { pub num_ears: usize, pub num_speakers: usize, pub values: Vec<Complex64> }
pub struct MatrixInverseBin {
    pub values: Vec<Complex64>,
    pub condition_number: f64,
    pub reconstruction_error: f64,
    pub worst_position_error: f64,
}
pub fn solve_regularized_inverse_bin(positions: &[TransferMatrixBin], target: &[Complex64], beta: f64, max_gain_db: Option<f64>) -> Result<MatrixInverseBin, String>;
pub fn solve_weighted_regularized_inverse_bin(positions: &[TransferMatrixBin], weights: &[f64], target: &[Complex64], beta: f64, max_gain_db: Option<f64>) -> Result<MatrixInverseBin, String>;
pub fn solve_minimax_regularized_inverse_bin(positions: &[TransferMatrixBin], target: &[Complex64], beta: f64, max_gain_db: Option<f64>, iterations: usize) -> Result<MatrixInverseBin, String>;
pub fn condition_number(matrix: &TransferMatrixBin) -> f64;
pub fn expected_ctc_separation_db(sigma1: f64, sigma2: f64, beta: f64, mismatch_variance_s2: f64) -> f64;
pub fn optimal_ctc_beta(sigma1: f64, sigma2: f64, mismatch_variance_s2: f64, max_gain_db: Option<f64>) -> f64;
```

### 1.6 Acoustic capture TDOA, resampling, and array DOA (`capture_tdoa`, `capture_resample`, `capture_array`, `capture_localization`) { #api-capture }

```rust
// capture_tdoa.rs
pub fn estimate_chirp_tdoa(reference: &[f32], recorded: &[f32], config: &TdoaConfig) -> TdoaEstimate;
pub fn estimate_clock_skew(first: &TdoaEstimate, second: &TdoaEstimate, chirp_spacing_samples: f64) -> ClockSkew;
pub fn post_correction_uncertainty_us(
    first: &TdoaEstimate, second: &TdoaEstimate, skew: &ClockSkew,
    chirp_spacing_samples: f64, eval_time_samples: f64, config: &TdoaConfig,
) -> f64;
pub fn validate_drift_series(estimates: &[TdoaEstimate], chirp_spacing_samples: f64, tol_ppm: f64) -> (f64, bool);
pub fn estimate_sro_cross_spectrum_phase_slope(reference: &[f32], recorded: &[f32], sample_rate_hz: f64) -> Option<CrossSpectrumSroEstimate>;
pub fn detect_onset_sta_lta_kurtosis(envelope: &[f64], sample_rate_hz: f64, peak_idx: usize, sta_lta_threshold: f64) -> Option<usize>;

// capture_resample.rs
pub struct CommonClockResampler { /* 1025 x 129 Kaiser (beta = 9.0) sinc polyphase table */ }
impl CommonClockResampler {
    pub fn new(skew: &ClockSkew) -> Option<Self>;
    pub fn process_into(&self, input: &[f32], offset_samples: f64, output: &mut [f32]) -> Option<()>;
}
pub fn resample_to_common_clock(input: &[f32], skew: &ClockSkew, out_len: usize) -> Option<Vec<f32>>;

// capture_array.rs
pub struct MicArray { /* M >= 1 finite 3D positions in metres, sample_rate_hz > 0 */ }
impl MicArray {
    pub fn new(positions: Vec<[f64; 3]>, sample_rate_hz: f64) -> Result<Self, String>;
    pub fn is_coplanar(&self, tol_m: f64) -> bool;
}
pub fn tdoa_residuals(array: &MicArray, dir: &[f64; 3], pairs: &[PairDelay]) -> Result<Vec<f64>, String>;
pub fn check_geometry(array: &MicArray, dir: &[f64; 3], pairs: &[PairDelay], tol_samples: f64) -> Result<f64, String>;
pub fn calibrate_geometry_scale(array: &MicArray, dir: &[f64; 3], pairs: &[PairDelay]) -> Result<(f64, f64), String>;
pub fn estimate_doa_ls(array: &MicArray, pairs: &[PairDelay]) -> Result<DoaEstimate, String>;
pub fn delay_and_sum_power(channels: &[Vec<f32>], array: &MicArray, dir: &[f64; 3]) -> Result<f64, String>;
pub fn pairwise_tdoas_vs_first(channels: &[Vec<f32>], config: &TdoaConfig) -> Vec<Option<PairDelay>>;
```

## 2. Mathematical formulas and Wolfram golden tolerances { #math-and-goldens }

### 2.1 Peak-calibrated Welch spectrum and COLA dual-window STFT { #math-welch-stft }

* **Welch amplitude calibration:** With symmetric Hann window $w[n]$ of coherent sum $S = \sum_{n=0}^{N-1} w[n]$ and pre-scaled window $\tilde{w}[n] = (2 / S) w[n]$, averaging $|X_m[k]|^2$ over $M$ frames yields RMS peak amplitude $A[k] = \sqrt{\frac{1}{M}\sum_{m=1}^M |X_m[k]|^2}$ for $1 \le k < N/2$, and $A[0] = \frac{1}{2}\sqrt{\frac{1}{M}\sum_{m=1}^M |X_m[0]|^2}$ at Direct Current ([DC](#glossary-dc)). Phase is zeroed unless mean-phasor coherence $|\bar{X}[k]| / \max(A[k], 10^{-10}) \ge 0.1$.
* **Pointwise COLA dual windows:** For Short-Time Fourier Transform ([STFT](#glossary-stft)) hop $H$ and centered synthesis support $N_s \le N_a$, each residue class $r = n \bmod H$ satisfies $C[r] = \sum_{k} w_a[r + kH] w_{s,\text{raw}}[r + kH - \text{offset}] > 0$, and $w_s[n] = w_{s,\text{raw}}[n - \text{offset}] / C[n \bmod H]$ enforces exact unity Constant Overlap-Add ([COLA](#glossary-cola)) reconstruction with latency $N_a - 1$ samples.

### 2.2 RTPGHI gradients, Wiener median masks, and Morlet CWT { #math-tf }

* **Real-Time Phase Gradient Heap Integration ([RTPGHI](#glossary-rtpghi)) Cauchy-Riemann gradients (Gaussian constant $\gamma = 0.25645 N^2$ for Hann):** Time gradient $\Delta_t \phi[k] = \frac{2\pi k H}{N} + \frac{H N}{2\gamma}(\ln|X[k+1]| - \ln|X[k-1]|)$ and frequency gradient $\Delta_f \phi[k] = -\frac{\gamma}{H N}(\ln|X_t[k]| - \ln|X_{t-1}[k]|)$, integrated via trapezoidal rule from a binary max-heap frontier above $\max_k \ln|X_t[k]| + \ln(10^{-6})$.
* **Scale-invariant FitzGerald Wiener masks:** Given time-median $T[k]$ and frequency-median $P[k]$, let $m = \max(T[k], P[k])$. For $m > 10^{-30}$, $\tilde{T} = (T[k]/m)^p$ and $\tilde{P} = (P[k]/m)^p$, giving $M_{\text{tonal}}[k] = \tilde{T} / (\tilde{T} + \tilde{P}) \in [0, 1]$ without overflow or underflow for arbitrary scale or exponent $p$, while Hankel Singular Value Decomposition ([SVD](#glossary-svd)) resolves sinusoidal subspaces in `esprit`.
* **3-cycle Morlet Continuous Wavelet Transform ([CWT](#glossary-cwt)) (`rir_wavelet`):** Gaussian width $\sigma(f_c) = \frac{3 f_s}{2\pi f_c}$ samples over $[-2\sigma, +2\sigma]$, calibrated against a unit sinusoid at $f_c$ and normalized to the full-grid peak cell ($[-30, 0]\text{ dB}$).

### 2.3 ITU-R BS.1770-4 loudness, ReplayGain 2.0, and ISO 226:2023 / ECMA-418-2 { #math-loudness-psycho }

* **BS.1770-4 gated loudness:** Channel-weighted 400 ms block energy $z_j = \sum_c G_c E_{j,c}$ converts to Loudness Units relative to Full Scale ([LUFS](#glossary-lufs)) via $L_j = -0.691 + 10 \log_{10}(z_j)$. Pass 1 retains $z_j > 10^{(-70 + 0.691)/10}$, and Pass 2 retains $z_j > \max(z_{\text{abs}}, 0.1 \bar{z}_{\text{Pass 1}})$. ReplayGain 2.0 gain is $-18.0 - L_{\text{integrated}}\text{ dB}$.
* **ISO 226:2023 Eq. (1):** $L_p(f, L_N) = \frac{10}{\alpha_f}\log_{10}\!\left((4 \times 10^{-10})^{0.3 - \alpha_f}(10^{0.03 L_N} - 10^{0.072}) + 10^{\alpha_f (T_f + L_U)/10}\right) - L_U$.
* **ECMA-418-2 Bark mapping:** $f_c(z) = (\Delta f_0 / \alpha)\sinh(\alpha z)$ and $z(f) = \alpha^{-1}\operatorname{asinh}(\alpha f / \Delta f_0)$ with $\Delta f_0 = 81.9289\text{ Hz}$ and $\alpha = 0.1618$.

### 2.4 Regularized binaural CTC and capture synchronization { #math-ctc-capture }

* **Optimal CTC regularization (Veronesi et al. FA2026 `000545`):** With singular filter gains $\zeta_m(\beta) = \sigma_m / (\sigma_m^2 + \beta)$ and plant perturbation variance $s^2$, expected Crosstalk Cancellation ([CTC](#glossary-ctc)) separation is $10 \log_{10}\!\left(\frac{\frac{1}{4}(\sigma_1 \zeta_1 + \sigma_2 \zeta_2)^2 + \frac{1}{2}s^2(\zeta_1^2 + \zeta_2^2)}{\frac{1}{4}(\sigma_1 \zeta_1 - \sigma_2 \zeta_2)^2 + \frac{1}{2}s^2(\zeta_1^2 + \zeta_2^2)}\right)$, maximized in closed form at $\beta^{\star} \in (0, \sigma_1 \sigma_2)$ floored by $\beta_{\min}(G_{\max})$.
* **Cramér-Rao timing uncertainty and 129-tap Kaiser resampler:** For chirp Time Difference of Arrival ([TDOA](#glossary-tdoa)) and Sampling-Rate Offset ([SRO](#glossary-sro)) clock drift, the post-correction bound is $(3 \sigma_{\text{total}} + 0.5) / f_s \times 10^6\ \mu\text{s}$ where $\sigma_{\text{chirp}} = f_s / (2\pi \beta_{\text{rms}} \sqrt{2 \cdot \text{SNR}})$ and $\beta_{\text{rms}} = (f_{\text{hi}} - f_{\text{lo}}) / \sqrt{12}$. Common-clock index mapping $n(m) = \tau_0 + m(1 + \epsilon \cdot 10^{-6})$ evaluates linear phase interpolation across a $1025 \times 129$ Kaiser ($\beta = 9.0$) sinc table.
* **Subspace Direction of Arrival ([DOA](#glossary-doa)) multilateration (`capture_array`):** Symmetric eigendecomposition of $A^{\mathsf{T}} A$ ($3 \times 3$ scaled baseline outer products) solves in rank-3 space or projects rank-2 planar arrays onto the unit sphere along the plane normal while flagging `elevation_ambiguous = true`.

### 2.5 Manifest-pinned Wolfram validation cases (`crates/math-qa/validation-manifest.toml`) { #wolfram-goldens }

| Manifest ID | Test binary | Pinned tolerance |
| :--- | :--- | :--- |
| `math-qa.fft-peak.v1` | `wolfram_fft_peak` | Peak relative error $\le 10^{-6}$, off-peak $\le 0.05$ |
| `math-qa.third-octave-spl.v1` / `third-octave-partition.v1` | `wolfram_third_octave_spl` / `partition` | `2 kHz` band $\le 0.3\text{ dB}$, partition conservation $\le 0.75\text{ dB}$ |
| `math-qa.waterfall-spots.v1` / `morlet-spots.v1` | `wolfram_waterfall_spots` / `morlet_spots` | Spot absolute error $\le 10^{-3}\text{ dB}$ |
| `math-qa.windowed-fr.v1` / `smooth-response.v1` / `average-response.v1` | `wolfram_windowed_fr` / `smooth_response` / `average_response` | Windowed FR $\le 0.01\text{ dB}$, 1-oct smooth $\le 10^{-12}$, average $\le 10^{-4}\text{ dB}$ |
| `math-qa.group-delay.v1` / `clarity-spectrum.v1` / `tukey-window.v1` | `wolfram_group_delay` / `clarity_spectrum` / `tukey_window` | Group delay $\le 0.05\text{ ms}$, $C_{50}/C_{80} \le 0.5\text{ dB}$, Tukey $\le 10^{-5}$ |
| `math-qa.iso226-contours.v1` / `bark-inverse.v1` / `zwicker-sharpness.v1` / `dsp-psycho-calibration.v1` | `wolfram_iso226_contours` / `bark_inverse` / `zwicker_sharpness` / `dsp_psycho_calibration` | ISO 226 $\le 10^{-6}\text{ dB}$, Bark roundtrip $\le 10^{-4}\text{ Hz}$, sharpness $\le 10^{-6}\text{ acum}$, calibration $\le 10^{-6}$ |
| `math-qa.dsp-binaural-downmix.v1` / `dsp-replaygain-album.v1` | `wolfram_dsp_binaural_downmix` / `dsp_replaygain_album` | BS.775 + 4x true-peak $\le 10^{-5}$, ReplayGain 2.0 album $\le 10^{-9}\text{ dB}$ |
| `math-qa.dsp-chroma-scale.v1` / `dsp-spectral-loudness-scale.v1` / `geometric-mean.v1` | `wolfram_dsp_chroma_scale` / `dsp_spectral_loudness_scale` / `geometric_mean` | Chroma $\le 2 \times 10^{-3}$, spectral/loudness $\le 10^{-4}$, geometric mean $\le 10^{-4}$ |
| `math-qa.dsp-coherence.v1` / `dsp-h1-scale.v1` / `dsp-ir-from-fr.v1` / `dsp-hammerstein-fit.v1` | `wolfram_dsp_coherence` / `dsp_h1_scale` / `dsp_ir_from_fr` / `dsp_hammerstein_fit` | Coherence $\le 10^{-6}$, $H_1 \le 10^{-5}$ rel, IR from FR $\le 10^{-4}$, Hammerstein $\le 10^{-8}$ |
| `math-qa.dsp-lag-scale.v1` / `dsp-sweep-lag-scale.v1` / `dsp-xcorr-envelope-scale.v1` / `dsp-sweep-duration.v1` | `wolfram_dsp_lag_scale` / `dsp_sweep_lag_scale` / `dsp_xcorr_envelope_scale` / `dsp_sweep_duration` | Lag $\le 10^{-4}$, sweep lag $\le 10^{-4}$, envelope lag $\le 10^{-3}$ samples, sweep dur $\le 10^{-6}\text{ s}$ |
| `math-qa.dsp-rtpghi-heap.v1` / `dsp-tonal-wiener-scale.v1` / `dsp-fdw-edge-cases.v1` / `dsp-schroeder-scale.v1` / `dsp-spectrogram.v1` / `dsp-wav-buffer-short.v1` | `wolfram_dsp_rtpghi_heap` / `dsp_tonal_wiener_scale` / `dsp_fdw_edge_cases` / `dsp_schroeder_scale` / `dsp_spectrogram` / `dsp_wav_buffer_short` | RTPGHI $\le 10^{-4}\text{ rad}$, Wiener $\le 10^{-5}$, FDW $\le 10^{-3}\text{ dB}$, Schroeder $\le 0.03\text{ s}$, spectrogram $\le 0.05\text{ dB}$, short WAV $\le 10^{-2}\text{ dB}$ |
| `math-qa.capture-tdoa.v1` / `capture-array.v1` | `wolfram_capture_tdoa` / `wolfram_capture_array` | Offset $\le 0.03$ samples, skew/uncertainty $\le 10^{-9}$, DOA angle $\le 0.05^{\circ}$, resample $\le 3 \times 10^{-3}$ |

## 3. Complexity and memory-allocation contracts { #complexity }

| Processor or routine | Time complexity | Steady-state heap allocations | Working space |
| :--- | :--- | :--- | :--- |
| `SpectrumAnalyzer::welch_into` ($M$ frames, size $N$) | $O(M \cdot N \log N)$ | `0` | $O(N)$ pre-allocated |
| `DualWindowStft::process_block` ($B$ samples, hop $H$, size $N_a$) | $O((B / H) N_a \log N_a + B)$ | `0` | $O(N_a)$ (`3 N_a` output ring) |
| `RtpghiProcessor::process_frame_into` ($K = N/2 + 1$ bins) | $O(K \log K)$ heap operations | `0` | $O(K)$ pre-allocated |
| `TonalTransientSeparator::process` ($K$ bins, kernels $K_t, K_f$) | $O(K (K_t + K_f))$ via `select_nth_unstable` | `0` | $O(K \cdot K_t)$ (target: flat `Vec<f32>`) |
| `EbuR128::add_frames_f32` ($F$ frames, $C$ channels) | $O(F \cdot C)$ (`48` MAC/sample if `TRUE_PEAK`) | `0` (with `reserve_gating_blocks`) | $O(C + B_{\text{accepted}})$ (`8 B` per 100 ms block) |
| `TruePeakDetector::process_linear` | $O(1)$ (`4 \times 12 = 48` `f64` MACs) | `0` | $O(1)$ (`192 B` doubled array) |
| `CommonClockResampler::process_into` ($L$ output samples) | $O(129 \cdot L)$ (`2 \times 129` dot products/sample) | `0` | `1,057,800 B` table (`0` per call) |
| `esprit` ($N$ samples, window $M \approx N/3$, order $P$) | $O(N M^2 + M^3)$ Hankel SVD + Schur eigenvalues | Offline batch | $O(N \cdot M)$ |

## 4. Discovered correctness and performance gaps { #discovered-gaps }

| Gap ID | File path and symbol | Constitutional or performance impact | Required remediation |
| :--- | :--- | :--- | :--- |
| **GAP-004-01** | `crates/math-dsp/src/stft/real_fft_processor.rs` (`inverse`), `batched_real_fft_processor.rs` (`inverse_all`), `dual_window_stft.rs` (`analyze`, `synthesize_in_place`) | **Violates Tier 0 Rule T0-3 & hot-path SIMD performance:** `realfft` inverse `expect("FFT inverse failed")` panics on the audio thread whenever a spectral callback leaves a non-zero imaginary value at DC (`bin 0`) or even Nyquist (`bin N/2`). `DualWindowStft` also runs a scalar analysis-window loop and executes $N_a$ 64-bit modulo divisions (`% (3 * N_a)`) per hop during overlap-add. | Zero `freq_buffer[0].im` (and `freq_buffer[fft_size / 2].im` for even `fft_size`) before `process_with_scratch`, pre-scale `synthesis_window` by `1.0 / analysis_size`, use `simd::window_mul_simd_inplace`, and split circular overlap-add into at most two contiguous `simd::scale_add_simd` slices. |
| **GAP-004-02** | `crates/math-dsp/src/true_peak.rs` (`process`, `process_linear`, `peak_db`), `crates/math-dsp/src/ebur128/{ebu_r128.rs,true_peak_detector.rs}` | **Mathematical `+120 dB` discontinuity, non-finite latching, & `NaN` gating inconsistency:** `true_peak.rs` compares linear amplitude to `1e-12` (`-240 dB`) but returns `-120.0 dB` below `1e-12` (`+120 dB` jump), allows `NaN`/`+Inf` into `history` and `peak`, and executes `48` `% 12` divisions/sample. `EbuR128::gating_block_count_and_energy` and `gating_blocks_above_absolute_gate` drop `NaN` blocks instead of surfacing `NaN` like `loudness_global`, and `sample_peak`/`TruePeakDetector` ignore `NaN` via `>`. | Change `true_peak.rs` linear floor threshold to `1e-6` with `.max(-120.0)`, sanitize non-finite samples to `0.0`, double `history` to `[f64; 24]` for contiguous dot products without `% 12`, and propagate `NaN` contamination consistently in `EbuR128` album-gating helpers and peak trackers. |
| **GAP-004-03** | `crates/math-dsp/src/rir_waterfall.rs` (`waterfall_grid`, `waterfall_grid_at`), `rir_wavelet.rs` (`wavelet_heatmap`, `wavelet_heatmap_detailed`), `esprit.rs` (`esprit`, `estimate_model_order`), `instantaneous_frequency.rs` (`subband_instantaneous_frequency`), `capture_tdoa.rs` (`estimate_sro_cross_spectrum_phase_slope`, `detect_onset_sta_lta_kurtosis`), `waveform.rs` (`compute_waveform`) | **Non-finite panics and `total_cmp` NaN-argmax corruption:** `waterfall_grid_at(+Inf)` panics on `next_power_of_two()`. `waterfall_grid` and `wavelet_heatmap` use `abs().total_cmp`, selecting `NaN` as the direct arrival (`t = 0`). `esprit` feeds `NaN`/`Inf` into `nalgebra::SVD` and computes `0.0.ln()` for `num_snapshots == 0`. `subband_instantaneous_frequency` runs `NaN` biquads on `sample_rate = NaN`. `SRO` and `STA/LTA` lack finiteness checks. `compute_waveform` overflows `s * s` in `f32` above `1.84e19`. | Reject non-finite `sample_rate` and non-finite signal/envelope inputs across `rir_waterfall`, `rir_wavelet`, `esprit`, `instantaneous_frequency`, `estimate_sro_cross_spectrum_phase_slope`, and `detect_onset_sta_lta_kurtosis`, guard `num_snapshots == 0` in `estimate_model_order`, and accumulate `compute_waveform` chunk squares in `f64` with non-finite sanitization. |
| **GAP-004-04** | `crates/math-dsp/src/binaural_matrix/{solve.rs,transfer_matrix_bin.rs}`, `capture_array.rs` (`MicArray::is_coplanar`, `check_geometry`), `response.rs` (`biquad_complex_response`, `fir_complex_response`), `psychoacoustics/{iso226.rs,gammatone_bark.rs}` | **Conditioning squaring, 3D geometry bug, & finiteness gaps:** `solve_weighted_regularized_inverse_bin` omits finiteness checks on matrices/targets/`max_gain_db`, squares conditioning $\kappa(H)^2$ via normal-equation `LU` when $\beta \to 0$, and reports `condition_number(&positions[0])` only. `MicArray::is_coplanar` checks only `max(z) - min(z) <= tol_m` (failing on vertical/tilted planes). `fir_complex_response` runs $N$ `sin_cos` calls without `sample_rate` guard. `iso226_spl_for_phon(f, NaN)` returns `0 phon`, and `ecma_critical_bandwidth_hz(+Inf)` returns `+Inf`. | Validate finiteness across `binaural_matrix`, use Cholesky with stacked SVD/QR fallback when normal equations are ill-conditioned, compute system conditioning from the weighted multi-position operator, compute `MicArray::is_coplanar` from the smallest singular value / covariance eigenvalue of centered 3D positions, evaluate `fir_complex_response` via Horner's rule with finite `sample_rate > 0` checks, and guard `NaN`/`Inf` in `iso226` and `ecma_critical_bandwidth_hz`. |
| **GAP-004-05** | `crates/math-dsp/src/tonal_transient.rs` (`TonalTransientSeparator`), `crates/math-dsp/src/capture_resample.rs` (`CommonClockResampler::process_into`) | **Hot-path cache thrashing & inner-loop overhead (`audit_hot_paths`):** `TonalTransientSeparator` stores `Vec<Vec<f32>>` in `[frame][bin]` order (`4 KB` pointer-chasing stride per bin) and re-runs `is_finite` `31,775` times/frame in `compute_freq_median`, plus `set_mask_power` accepts `+Inf`. `CommonClockResampler::process_into` mixes `(l * (1 - mix) + h * mix) * x` inside the 129-tap loop (`387` ops/sample). | Flatten `time_history` to bin-major `Vec<f32>` (`[bin * K_t + slot]`), read the already-sanitized current frame for `compute_freq_median`, clamp `set_mask_power` to finite `[0.1, 64.0]`, and refactor `CommonClockResampler::process_into` to `(1.0 - mix) * dot(lo, slice) + mix * dot(hi, slice)` (`258` ops/sample, vectorizable). |
| **GAP-004-06** | `crates/math-dsp/src/psychoacoustics/gammatone_bark.rs` (`GammatoneBankState::compute_analytic`), `analysis/{compute.rs,plan.rs,estimate.rs}`, `capture_tdoa.rs` (`estimate_chirp_tdoa`, `estimate_sro_cross_spectrum_phase_slope`), `capture_array.rs` (`delay_and_sum_power`), `rir_waterfall.rs`, `rir_wavelet.rs` | **Sticky oversized FFTs & redundant allocations/FFTs:** `GammatoneBankState::compute_analytic` always runs `cached_fft_size` even on short buffers after a large `prepare()` (`32x` waste). `cross_correlate_envelope` runs `5` complex FFTs where `3` real/complex transforms suffice. `deconvolve_sweep_f64_spectrum`, `estimate_lag_with_confidence`, `estimate_chirp_tdoa` (also missing tiny-scale normalization), and `waterfall_grid_at` use complex FFTs on real inputs without scratch reuse. `compute_welch_spectrum_into` uses scalar windowing, `SRO` allocates `n_frames` `Vec`s, `delay_and_sum_power` recomputes geometry per sample, `rir_wavelet` is single-threaded, and thread-local caches have no entry bound. | Select `needed_fft` plan dynamically from a cached power-of-two table in `GammatoneBankState` while reusing pre-allocated capacity, fuse Hilbert analytic filtering into `cross_correlate_envelope`, switch real-input correlation/waterfall paths to `RealFftPlanner` with scratch reuse and scale normalization in `estimate_chirp_tdoa`, use `simd::window_mul_simd` in Welch, stream `SRO` with flat/ring storage, hoist `predicted_delay` out of `delay_and_sum_power`, parallelize `rir_wavelet` rows with `rayon`, and bound thread-local cache entries. |

---

## Annex A: Glossary and acronyms { #annex-a-glossary }

| Term | Expansion and definition |
| :--- | :--- |
| <a id="glossary-cola"></a>**COLA** | Constant Overlap-Add. Pointwise analysis/synthesis window normalization guaranteeing unity STFT reconstruction. |
| <a id="glossary-ctc"></a>**CTC** | Crosstalk Cancellation. Multi-speaker regularized inverse filtering for binaural ear-signal reproduction. |
| <a id="glossary-cwt"></a>**CWT** | Continuous Wavelet Transform. Multi-resolution Morlet wavelet time-frequency decomposition in `rir_wavelet.rs`. |
| <a id="glossary-dc"></a>**DC** | Direct Current. Zero-frequency (`k = 0`) Fourier bin constrained to real values for real time-domain signals. |
| <a id="glossary-doa"></a>**DOA** | Direction of Arrival. Unit 3D source direction estimated by least-squares TDOA multilateration in `capture_array.rs`. |
| <a id="glossary-lufs"></a>**LUFS** | Loudness Units relative to Full Scale. K-weighted gated loudness unit defined by ITU-R BS.1770-4 and EBU R128. |
| <a id="glossary-rtpghi"></a>**RTPGHI** | Real-Time Phase Gradient Heap Integration. Causal magnitude-only STFT phase reconstructor in `rtpghi/`. |
| <a id="glossary-sro"></a>**SRO** | Sampling-Rate Offset. Clock-rate drift in parts per million estimated by timing chirps or STFT cross-spectrum phase slope. |
| <a id="glossary-stft"></a>**STFT** | Short-Time Fourier Transform. Streaming and batch windowed Fourier transform primitives in `stft/`. |
| <a id="glossary-svd"></a>**SVD** | Singular Value Decomposition. Matrix factorization used for conditioning diagnostics, CTC fallback, and ESPRIT subspaces. |
| <a id="glossary-tdoa"></a>**TDOA** | Time Difference of Arrival. Sub-sample inter-channel or stimulus-to-recording propagation offset. |
