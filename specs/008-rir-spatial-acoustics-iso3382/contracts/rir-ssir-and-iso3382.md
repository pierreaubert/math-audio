# Contract: `math-rir` SSIR segmentation, ISO 3382 metrics, and room-acoustic solvers

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Parent spec:** [spec.md](../spec.md)
* **Crate:** `math-rir` (`lib` name: `math_rir`, v0.7.0)

## 1. Crate dependency boundary and public API surface { #api-surface }

`math-rir` belongs to Layer 1 (`math-audio`) and depends internally only on `math-iir-fir` (for `BiquadCoefficients`, `peq_butterworth_highpass`, `peq_butterworth_lowpass`, and `filtfilt::FiltfiltWorkspace`), plus external workspace dependencies `nalgebra`, `num-complex`, `rayon`, and `rustfft`. Downstream consumers span Layer 2 `autoeq` (`roomeq-engine` and `roomeq-workflow`) and Layer 3 `sotf-capture` (`capture_session` and `signal_recorder`), so all public signatures below are stability-critical under Tier 0 Rule `T0-1`.

### 1.1 Spatial Segmentation of Impulse Response ([SSIR](#glossary-ssir)) { #api-ssir }

```rust
// crates/math-rir/src/config.rs, types.rs, lib/analyze.rs
pub struct SsirConfig {
    pub sample_rate: f64,
    pub direct_sound_window_ms: (f64, f64), // default (0.5, 3.5)
    pub ler_window_ms: f64,                 // default 1.0
    pub energy_threshold: f64,              // default 3.0
    pub doa_threshold_deg: f64,             // default 9.0
    pub toa_threshold_ms: f64,              // default 0.5
    pub min_segment_ms: f64,                // default 0.5
    pub mixing_time_ms: Option<f64>,        // default None (auto Abel & Huang 2006, fallback 38.0 ms)
    pub onset_window_ms: f64,               // default 0.5
    pub final_segment_ms: f64,              // default 2.0
    pub min_peak_distance_ms: f64,          // default 0.1 (legacy compatibility field)
    pub doa_bandpass_hz: (f64, f64),        // default (500.0, 4000.0)
    pub doa_bandpass_order: u32,            // default 4 (effective 8th-order zero-phase)
}

pub struct RirSegment {
    pub onset_sample: usize,
    pub end_sample: usize,
    pub toa_sample: usize,
    pub doa: Option<[f32; 3]>,
    pub peak_energy: f64,
    pub is_direct_sound: bool,
}

pub struct SsirResult {
    pub segments: Vec<RirSegment>,
    pub mixing_time_samples: usize,
    pub sample_rate: f64,
}

pub fn analyze_rir(rir: &[f32], config: &SsirConfig) -> SsirResult;
pub fn analyze_srir(channels: &[&[f32]], config: &SsirConfig) -> SsirResult;
```

### 1.2 International Organization for Standardization ([ISO](#glossary-iso)) 3382 decay, clarity, and filterbanks { #api-iso3382 }

```rust
// crates/math-rir/src/metrics.rs, bands.rs
pub const ISO_OCTAVE_CENTERS_HZ: [f64; 8] =
    [63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0];
pub const ISO_THIRD_OCTAVE_CENTERS_HZ: [f64; 21]; // 100.0 ..= 10_000.0

pub enum BandWidth { Octave, ThirdOctave }

pub struct BandpassWorkspace { /* coeff_cache, scratch, FiltfiltWorkspace<f64>, output */ }
pub struct DecayWorkspace { /* energy: Vec<f64>, curve: DecayCurve */ }
pub struct BandAnalysisContext { pub bp: BandpassWorkspace, pub decay: DecayWorkspace }

pub struct DecayCurve {
    pub samples: Vec<f64>,
    pub sample_rate: f64,
    pub noise_cutoff_sample: usize,
}

pub struct Iso3382Metrics {
    pub edt_s: f64,  pub t20_s: f64,  pub t30_s: f64,
    pub c50_db: f64, pub c80_db: f64, pub d50: f64, pub ts_s: f64,
    pub edt_r2: f64, pub t20_r2: f64, pub t30_r2: f64,
}

pub struct Iso3382QualityVerdict {
    pub usable: bool,
    pub decay_fits_valid: bool,
    pub finite_metric_count: usize,
    pub issues: Vec<String>,
}

pub fn estimate_noise_cutoff(rir: &[f32], start_sample: usize) -> usize;
pub fn schroeder_curve(rir: &[f32], sample_rate: f64) -> DecayCurve;
pub fn bandpass(rir: &[f32], fc: f64, width: BandWidth, sample_rate: f64, order: usize) -> Vec<f32>;
pub fn analyze_iso3382(rir: &[f32], sample_rate: f64) -> Iso3382Metrics;
pub fn analyze_iso3382_with_workspace(
    rir: &[f32], sample_rate: f64, ctx: &mut BandAnalysisContext,
) -> Iso3382Metrics;
pub fn analyze_iso3382_octaves(rir: &[f32], sample_rate: f64) -> Vec<(f64, Iso3382Metrics)>;
pub fn analyze_iso3382_third_octaves(rir: &[f32], sample_rate: f64) -> Vec<(f64, Iso3382Metrics)>;
pub fn analyze_iso3382_bands(
    rir: &[f32], sample_rate: f64, bands: &[f64], width: BandWidth, order: usize,
) -> Vec<(f64, Iso3382Metrics)>;
pub fn analyze_iso3382_bands_with_pool(
    rir: &[f32], sample_rate: f64, bands: &[f64], width: BandWidth, order: usize,
    contexts: &mut [BandAnalysisContext],
) -> Vec<(f64, Iso3382Metrics)>;
pub fn analyze_iso3382_bands_with_contexts(
    rir: &[f32], sample_rate: f64, bands: &[f64], width: BandWidth, order: usize,
    contexts: &mut [BandAnalysisContext],
) -> Vec<(f64, Iso3382Metrics)>;

// Distance-adapted T_d (Karsai et al., FA2026 000951)
pub struct AdaptiveRtConfig {
    pub distance_m: f64, pub room_volume_m3: f64, pub directivity_q: f64,
    pub sound_speed_m_s: f64, pub noise_floor_buffer_db: f64,
    pub t_hat_override_s: Option<f64>,
}
pub struct AdaptiveRtEstimate { /* t20_td_s, r2, standard_t20_s, d_min_m, delta_db, ... */ }
pub fn compute_adaptive_t20_td(
    rir: &[f32], sample_rate: f64, config: &AdaptiveRtConfig,
) -> AdaptiveRtEstimate;
pub fn compute_adaptive_t20_td_from_curve(
    curve: &DecayCurve, t_hat_s: f64, config: &AdaptiveRtConfig,
) -> AdaptiveRtEstimate;
pub fn compute_adaptive_t20_td_octaves(
    rir: &[f32], sample_rate: f64, bands: &[f64], config: &AdaptiveRtConfig,
) -> Vec<(f64, AdaptiveRtEstimate)>;
```

### 1.3 Multi-slope Non-Negative Least Squares ([NNLS](#glossary-nnls)), Speech Transmission Index ([STI](#glossary-sti)), report primitives, and spatial field solvers { #api-advanced }

```rust
// crates/math-rir/src/multi_slope.rs
pub fn estimate_multi_slope_decay(
    rir: &[f32], sample_rate_hz: f64, config: &MultiSlopeConfig,
) -> MultiSlopeResult;

// crates/math-rir/src/sti.rs, sti_direct.rs
pub fn analyze_sti(rir: &[f32], sample_rate_hz: f64) -> Result<StiResult, StiError>;
pub fn analyze_stipa_direct(
    recording: &[f32], reference: Option<&[f32]>, sample_rate_hz: f64, options: &StipaOptions,
) -> Result<StipaDirectResult, StipaDirectError>;

// crates/math-rir/src/report/{reflection_table.rs, t60_batch.rs}
pub fn reflection_bandpass(rir: &[f32], sample_rate: f64) -> Vec<f32>;
pub fn early_reflection_table(
    rir: &[f32], sample_rate: f64, config: &ReflectionTableConfig,
) -> ReflectionTable;
pub fn early_reflection_table_with_workspace(
    rir: &[f32], sample_rate: f64, config: &ReflectionTableConfig, ws: &mut BandpassWorkspace,
) -> ReflectionTable;
pub fn analyze_t60_octaves(
    rir: &[f32], sample_rate: f64, config: &T60BatchConfig,
) -> Vec<OctaveT60>;

// crates/math-rir/src/modal_lscf.rs, continuous_krr.rs
pub fn extract_mimo_modal_basis(
    rirs: &[&[f64]], sample_rate: f64, f_sch_hz: f64, config: &LscfConfig,
) -> Result<MimoModalBasis, String>;
pub fn extract_mimo_modal_basis_with_workspace(
    rirs: &[&[f64]], sample_rate: f64, f_sch_hz: f64, config: &LscfConfig, ws: &mut LscfWorkspace,
) -> Result<MimoModalBasis, String>;
pub fn sine_integral_si(x: f64) -> f64;
pub fn spacetime_kernel(
    r1: [f64; 3], t1: f64, r2: [f64; 3], t2: f64, omega_max: f64, sound_speed_m_s: f64,
) -> f64;
impl ContinuousWaveKrr {
    pub fn fit_mixed_rirs(
        observations: &[StationaryRirObservation<'_>], config: &KrrConfig,
    ) -> Result<Self, String>;
    pub fn fit_moving_mic(data: &MovingMicData<'_>, config: &KrrConfig) -> Result<Self, String>;
    pub fn evaluate(&self, position: [f64; 3], time_s: f64) -> f64;
    pub fn evaluate_rir_into(&self, position: [f64; 3], out: &mut [f64]);
}
```

## 2. Mathematical invariants and Wolfram golden tolerances { #invariants-and-goldens }

### 2.1 Core mathematical invariants { #math-invariants }

* **Partition and ordering invariant (`SsirResult`):** Whenever `segments` is non-empty, `segments[0].is_direct_sound == true`, `segments[0].onset_sample == 0`, every segment satisfies `onset_sample <= toa_sample < end_sample <= rir.len()`, and consecutive segments satisfy `segments[k].end_sample == segments[k + 1].onset_sample`.
* **Scale invariance:** Multiplying all Room Impulse Response ([RIR](#glossary-rir)) channels by any positive scalar $\alpha \in [10^{-15}, 10^{6}]$ preserves `find_direct_sound_toa`, `estimate_mixing_time`, normalized Direction of Arrival ([DOA](#glossary-doa)) vectors (above the $10^{-60}$ squared-intensity floor), Schroeder `DecayCurve` dB values, `Iso3382Metrics`, `MultiSlopeResult::slopes`, `StiResult`, and `StipaDirectResult`.
* **Schroeder regression conditioning:** `linear_fit_indexed` centers time around the fit-window midpoint $u_i = (i_{\text{start}} + i - \bar{i}) \Delta t$ so $n \sum u_i^2 - (\sum u_i)^2$ avoids catastrophic cancellation on late $T_{30}$ windows. A fit is accepted by `DecayCurve::fit_db_range` if and only if $r^2 \ge 0.95$, `slope < 0.0`, and terminal 5 ms omitted-tail energy fraction satisfies $10^{\text{lower\_db}/10} \ge 10^{\text{min\_headroom\_db}/10} \cdot E_{\text{omitted}}$ using the slower of the full-window and upper-half decay rates.
* **Bounded iteration caps:** Lundeby noise-floor refinement (`estimate_noise_cutoff`) runs at most `6` iterations after the Chu seed. Projected Gauss-Seidel NNLS (`estimate_multi_slope_decay`) runs at most `4_000` coordinate sweeps over `grid_size + 1` columns.

### 2.2 Wolfram oracle cross-validation contract (`crates/math-qa/validation-manifest.toml`) { #wolfram-goldens }

| Manifest ID | Golden file | Rust test | Metric | Limit | Verified acoustic property |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `math-qa.schroeder-t60.v1` | `schroeder_t60.json` | `wolfram_schroeder_t60` | `t30_relative_error` | `1e-4` (curve `<= 1e-6` dB) | Exact backward integration and $[-5, -35]\text{ dB}$ least-squares $T_{30}$ |
| `math-qa.comb-first-dip.v1` | `comb_first_dip.json` | `wolfram_comb_first_dip` | `max_error_over_entry_tolerance` | `5e-3` at 2 ms, `1e-5` above | Two-delta early-reflection delay, gain, path $c \Delta t$, dip $1/(2\Delta t)$, ripple |
| `math-qa.comb-ripple.v1` | `comb_ripple.json` | `wolfram_comb_ripple` | `max_absolute_error` | `1.0` dB | Focusing reflection ($g \in \{0.5, 1.5, 1.8\}$) finite ripple $20\log_{10}((1+g)/\|1-g\|)$ |
| `math-qa.bands-edge.v1` | `bands_edge.json` | `wolfram_bands_edge` | `max_absolute_error` | `2e-3` peak, `0.02` ratio | Bilinear Butterworth `filtfilt` Parseval peak and zero-padded edge energy share |
| `math-qa.sti.v1` | `sti.json` | `wolfram_sti` | `max_error_over_entry_tolerance` | `0.002` to `0.005` STI | IEC 60268-16:2020 indirect Schroeder Modulation Transfer Function ([MTF](#glossary-mtf)), Table A.1 $\alpha/\beta$ |
| `math-qa.rir-sti-direct.v1` | `rir_sti_direct.json` | `wolfram_rir_sti_direct` | `max_absolute_error` | `0.03` STI | Direct Speech Transmission Index for Public Address Systems ([STIPA](#glossary-stipa)) $7 \times 2$ demodulation and `MissingBandEnergy` gate |
| `math-qa.rir-multi-slope.v1` | `rir_multi_slope.json` | `wolfram_rir_multi_slope` | `t60_relative_error` | `0.15` | Coupled-room truncated EDC double-slope NNLS recovery at unity and $10^{-15}$ scale |
| `math-qa.rir-ssir-edge-cases.v1` | `rir_ssir_edge_cases.json` | `wolfram_rir_ssir_edge_cases` | `max_absolute_error` | `1e-3` | Pre-delayed anechoic TOA bounds, LER ramp boundary, B-format DOA at $10^{-8}$, mixing-time scale invariance |

Note that `third_octave_partition.json` and `third_octave_spl.json` validate `math_audio_dsp::rir_early_late` and complement `bands_edge.json` across the acoustic report pipeline.

## 3. Complexity, parallelism, and memory-allocation contract { #complexity-and-memory }

| Operation | Time complexity | Retained / scratch memory | Parallelism |
| :--- | :--- | :--- | :--- |
| `BandpassWorkspace::process` + `DecayWorkspace::compute` ($N$ samples, pad $P = \min(\lceil 0.25 f_s \rceil, 2^{20})$, order $p$) | $O(p(N + 2P))$ | $\le 16(N + 2P) + 20N + 64\text{ KiB}$ cold; **0 allocations warm** (`tests/workspace_allocations.rs`) | Single-band worker unit |
| `analyze_iso3382_bands` ($B$ bands, $T$ `rayon` threads) | $O(B \cdot p(N + 2P) / \min(B, T))$ | $\min(B, T)$ live `BandAnalysisContext` instances ($\approx 36\text{ B/sample}$ each + pad) | `rayon` parallel chunks of size $\min(B, T)$, deterministic band order |
| `analyze_rir` / `analyze_srir` ($N$ samples, $W$ Local Energy Ratio ([LER](#glossary-ler)) window, $K$ raw peaks) | Target $O(N)$ after Gap RIR-4 fix (currently $O(N + (M_{\text{mix}}/W) W \log W + K \log K)$) | B-format filtered DOA: $4 \times$ `Vec<f32>` + temporary `f64` `filtfilt` buffers; unfiltered B-format borrows slices | 4-way `rayon::join` on `W,X,Y,Z` filtering + `par_iter` on DOA, LER windows, and onset search |
| `estimate_multi_slope_decay` ($N$ samples, $M$ points, $G$ grid rates) | $O(N + M G^2 + 4000 G^2)$ | $O(N + M G + G^2)$ | Sequential (Gram matrix $49 \times 49$ solves in $< 1\text{ ms}$) |
| `analyze_sti` ($N$ samples, $B_{\text{bin}} \approx f_s / 2000$) | $O(7 p (N + 2P) + 98 (N + 2P) / B_{\text{bin}})$ | 1 padded `Vec<f32>` + 1 `BandpassWorkspace` + binned `Vec<f64>` | Currently sequential over 7 bands (candidate for bounded parallel pool) |
| `analyze_stipa_direct` ($N \ge 10 f_s$ post-trim, decimation stride $S \approx f_s / 400$) | $O(7 p (N + 2P) + 14 N / S)$ (doubled with `reference`) | Normalized `Vec<f32>` + 1 `BandpassWorkspace` + per-band envelope `Vec<f64>` | Currently sequential over 7 bands |

Criterion benchmarks in `crates/math-rir/benches/iso3382.rs` cover `analyze_iso3382_broadband`, `analyze_iso3382_octaves`, `analyze_iso3382_third_octaves` (48,000 samples), and `iso3382_workspace_pool` across $N \in \{4\,800, 48\,000, 480\,000\}$ and pool sizes $\{1, 2, 6\}$.

## 4. Discovered correctness and performance gaps { #discovered-gaps }

Current panic-baseline inventory in `guardrails/panic-baseline.json` for `math-rir`: `unwrap_used = 6`, `expect_used = 4`, `indexing_slicing = 507`.

| Gap ID | File and symbol | Constitutional or performance impact | Required remediation |
| :--- | :--- | :--- | :--- |
| **RIR-G1** | `crates/math-rir/src/metrics/iso3382_metrics.rs:108-180` (`compute_iso3382_metrics`), `crates/math-rir/src/metrics/decay_curve.rs:251-263` (`schroeder_curve`) | Violates Principle 2 & Rule `MA-1`: missing `!sample_rate.is_finite()` and non-finite `rir` sample check. `sample_rate = NaN` or `INFINITY` emits bogus finite `c50_db`/`c80_db` (`±3084.5 dB`) and `d50` (`0.0`/`1.0`), and `rir` containing `INFINITY` yields `±INFINITY` instead of `EMPTY_METRICS` `NaN` sentinels | Reject `!sample_rate.is_finite() \|\| sample_rate <= 0.0` and `rir.iter().any(\|x\| !x.is_finite())` up front in `compute_iso3382_metrics` and `schroeder_curve`, returning `EMPTY_METRICS` / empty `DecayCurve` |
| **RIR-G2** | `crates/math-rir/src/metrics/iso3382_metrics.rs:236-239, 552-555` (`analyze_iso3382_bands_with_contexts`, `compute_adaptive_t20_td_octaves`), `crates/math-rir/src/bands.rs:98-121` (`BandpassWorkspace::process`), `crates/math-rir/src/report/reflection_table.rs:146-155` (`reflection_bandpass`) | Violates Principle 2 & Rule `MA-1`: `f_low <= 0.0 \|\| f_high >= nyquist` evaluates to `false` when `fc` is `NaN`, passing `NaN` to `BandpassWorkspace::process` which returns the **unfiltered broadband RIR** under `(NaN, metrics)`. Direct `bandpass()` or `reflection_bandpass()` calls where `f_low >= 0.99 * nyquist` also return unfiltered broadband signal instead of zeroed/empty output | Guard `!fc.is_finite() \|\| !sample_rate.is_finite() \|\| sample_rate <= 0.0` in all band dispatchers, and when `f_low >= nyquist` (above-Nyquist band) in `BandpassWorkspace::process` / `reflection_bandpass` zero-fill `output` (keeping `order == 0` as explicit broadband passthrough for `analyze_iso3382_with_workspace`) |
| **RIR-G3** | `crates/math-rir/src/report/reflection_table.rs:175-188` (`early_reflection_table`), `crates/math-rir/src/report/t60_batch.rs:100-117` (`analyze_t60_octaves`), `crates/math-rir/src/config.rs:117-119` (`SsirConfig::ms_to_samples`), `crates/math-rir/src/lib/analyze.rs:18-50, 80-135` (`analyze_rir`, `analyze_srir`) | Missing `!sample_rate.is_finite()` and non-finite `ReflectionTableConfig`/`T60BatchConfig`/`SsirConfig` window checks (`f64::INFINITY as usize` saturates to `usize::MAX`). `analyze_rir`/`analyze_srir` divide by `sample_rate.max(1.0)` (corrupting valid rates in `(0, 1)`), run `estimate_mixing_time` before checking non-finite samples, and do not reject `NaN`/`Inf` in B-format `X, Y, Z` channels | Validate finiteness of `sample_rate`, config fields, and all active channels at entry in `analyze_rir`, `analyze_srir`, `early_reflection_table`, and `analyze_t60_octaves`; clamp negative/non-finite `ms_to_samples` inputs safely; divide by `config.sample_rate` directly |
| **RIR-G4** | `crates/math-rir/src/detection/misc.rs:14-45, 135-158` (`find_direct_sound_toa`, `median_of`), `crates/math-rir/src/segmentation.rs:128-160` (`find_onset_after`) | Performance & allocation hotspot: `find_direct_sound_toa` allocates `Vec<f64>` (`N` samples) + `Vec<usize>` and computes `log10` on every sample during every band pass (breaking zero-allocation warm runs of `analyze_iso3382_with_workspace`). `find_onset_after` allocates `Vec<f64>` per reflection inside `par_iter`; `median_of` sorts full windows in $O(W \log W)$ | Rewrite `find_direct_sound_toa` as a zero-allocation streaming plateau scan against linear threshold `peak_abs * 10.0_f64.powf(-11.0 / 20.0)`; scan `rir[start..=toa]` in place in `find_onset_after`; use `select_nth_unstable_by` in `median_of` |
| **RIR-G5** | `crates/math-rir/src/report/reflection_table.rs:370-380` (`early_reflection_table_with_workspace`), `crates/math-rir/src/metrics/iso3382_metrics.rs:531-565` (`compute_adaptive_t20_td_octaves`), `crates/math-rir/src/sti_direct.rs:461-470` (`intensity_envelope`) | Performance hotspot: `early_reflection_table_with_workspace` ignores `_ws` and allocates 6 full-length vectors per call; `compute_adaptive_t20_td_octaves` runs sequentially instead of using a bounded parallel `BandAnalysisContext` pool; `sti_direct::intensity_envelope` re-allocates `squared` and `FiltfiltWorkspace` 7 to 14 times per call | Reuse `BandpassWorkspace` buffers (with cached `(f_low, f_high)` section lookup) in `early_reflection_table_with_workspace`; parallelize `compute_adaptive_t20_td_octaves` over a bounded context pool; reuse a single `FiltfiltWorkspace<f64>` and scratch `Vec<f64>` in `analyze_stipa_direct` |
| **RIR-G6** | `crates/math-rir/src/segmentation.rs:68, 69, 144`, `crates/math-rir/src/continuous_krr.rs:945`, `crates/math-rir/src/modal_lscf.rs:260`, `crates/math-rir/src/bands.rs:250`, `crates/math-rir/src/metrics/iso3382_metrics.rs:225` | Panic-hygiene backlog: 3 production `.unwrap()` calls, 2 production `.expect()` calls, and 2 public slice-length `assert!` panics when caller supplies empty or mismatched `contexts` slice | Replace `last().unwrap()` and `.expect()` with pattern matching (`if let Some(...)` / `get_or_insert_with`), and handle mismatched/empty `contexts` gracefully or document/test invariant while driving production `unwrap_used` and `expect_used` to `0` |
| **RIR-G7** | `crates/README.md:67`, `crates/math-rir/AGENTS.md:12-45` | Documentation drift: `crates/README.md` Annex A lists `math-rir (independent)` despite `math-iir-fir` dependency in `Cargo.toml:17`; `crates/math-rir/AGENTS.md` omits Lundeby 6-round refinement, `multi_slope`, `sti`, `sti_direct`, `report`, `modal_lscf`, and `continuous_krr` | Synchronize dependency graph and module inventory during implementation phase (no source/doc edits permitted during specification phase) |

---

## Annex A: Glossary and acronyms { #annex-a-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-doa"></a>**DOA** | Direction of Arrival. Unit 3D vector `[x, y, z]` derived from B-format pseudo-intensity. | [Section 2.1](#math-invariants) |
| <a id="glossary-iso"></a>**ISO** | International Organization for Standardization. Governing body for ISO 3382 room-acoustic metrics. | [Section 1.2](#api-iso3382) |
| <a id="glossary-ler"></a>**LER** | Local Energy Ratio. Per-window energy-to-median detector in Pawlak and Lee SSIR reflection picking. | [Section 3](#complexity-and-memory) |
| <a id="glossary-mtf"></a>**MTF** | Modulation Transfer Function. $14 \times 7$ octave-band modulation reduction matrix in indirect STI. | [Section 2.2](#wolfram-goldens) |
| <a id="glossary-nnls"></a>**NNLS** | Non-Negative Least Squares. Projected coordinate descent solver in `estimate_multi_slope_decay`. | [Section 1.3](#api-advanced) |
| <a id="glossary-rir"></a>**RIR** | Room Impulse Response. Single-channel `f32` or `f64` acoustic impulse response slice. | [Section 2.1](#math-invariants) |
| <a id="glossary-ssir"></a>**SSIR** | Spatial Segmentation of Impulse Response. Early-reflection event segmentation algorithm. | [Section 1.1](#api-ssir) |
| <a id="glossary-sti"></a>**STI** | Speech Transmission Index. IEC 60268-16 scalar intelligibility score on $[0, 1]$. | [Section 1.3](#api-advanced) |
| <a id="glossary-stipa"></a>**STIPA** | Speech Transmission Index for Public Address Systems. Direct dual-modulation intelligibility method. | [Section 2.2](#wolfram-goldens) |
