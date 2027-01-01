# math-rir

Room Impulse Response analysis: SSIR-based reflection detection, segmentation, mixing time estimation, and ISO 3382 room-acoustic metrics.

## Architecture

Two analysis paths share a common configuration and helper layer:

1. SSIR (Spatial Segmentation of Impulse Response) from Pawlak & Lee (Applied Acoustics 249, 2026).
2. ISO 3382-1/-2 room-acoustic parameters (EDT, T20, T30, C50, C80, D50, Ts) with optional octave / third-octave band filtering.

- `config.rs` — `SsirConfig`: analysis parameters (sample rate, thresholds, saturation-safe ms-to-samples conversion)
- `detection.rs` (`detection/`) — `detect_reflections()`, `find_direct_sound_toa()`: zero-allocation direct-sound TOA and $O(W)$ LER reflection picking
- `segmentation.rs` — `build_segments()`: splits RIR into variable-length sound events with in-place onset refinement
- `mixing_time.rs` — `estimate_mixing_time()`: Abel & Huang (2006) echo-density mixing time estimation
- `types.rs` — `RirSegment` (per-reflection data: start, end, TOA, energy), `SsirResult` (full analysis result)
- `metrics.rs` (`metrics/`) — Schroeder backward integration, 6-round Chu-seeded Lundeby noise cutoff, `DecayCurve`, `DecayWorkspace`, `Iso3382Metrics`, `analyze_iso3382()`, distance-adapted `compute_adaptive_t20_td()` and parallel `compute_adaptive_t20_td_octaves()`
- `bands.rs` — ISO/IEC 61260 octave & third-octave centres, zero-phase Butterworth `BandpassWorkspace` / `bandpass()`, `analyze_iso3382_octaves()`, `analyze_iso3382_third_octaves()`, `analyze_iso3382_bands()`
- `multi_slope.rs` — bounded projected Gauss-Seidel NNLS multi-slope decay decomposition (`estimate_multi_slope_decay()`)
- `sti.rs` — IEC 60268-16 indirect Schroeder MTF Speech Transmission Index (`analyze_sti()`)
- `sti_direct.rs` — direct STIPA dual-modulated intensity-envelope scoring (`analyze_stipa_direct()`)
- `report.rs` (`report/`) — 1–8 kHz early-reflection comb table (`early_reflection_table()`, `early_reflection_table_with_workspace()`, `reflection_bandpass()`) and 9-band octave $T_{60}$ batch summary (`analyze_t60_octaves()`)
- `modal_lscf.rs` — sub-band MIMO Least-Squares Complex Frequency (LSCF) modal pole extraction (`extract_mimo_modal_basis()`)
- `continuous_krr.rs` — spacetime Helmholtz Kernel Ridge Regression (`ContinuousWaveKrr`, `sine_integral_si()`, `spacetime_kernel()`)

## Key Public API

- `analyze_rir(rir, config) -> SsirResult` — SSIR segmentation entry point (`lib.rs`)
- `analyze_iso3382(rir, sr) -> Iso3382Metrics` — broadband ISO 3382 parameters (`metrics.rs`)
- `analyze_iso3382_with_workspace(rir, sr, ctx)` — zero-allocation warm workspace broadband ISO 3382 analysis (`metrics.rs`)
- `analyze_iso3382_octaves(rir, sr) -> Vec<(f64, Iso3382Metrics)>` — per-octave parallel analysis (`bands.rs`)
- `analyze_iso3382_third_octaves(rir, sr)` — per-third-octave version (`bands.rs`)
- `compute_adaptive_t20_td(rir, sr, cfg)` / `compute_adaptive_t20_td_octaves(...)` — distance-adapted $T_d$ (`metrics.rs`)
- `bandpass(rir, fc, BandWidth::Octave, sr, order)` — zero-phase Butterworth bandpass (`bands.rs`)
- `DecayCurve::from_rir(...)` — Schroeder backward-integrated decay curve in dB (`metrics.rs`)
- `estimate_multi_slope_decay(rir, sr, cfg)` — coupled-volume multi-slope NNLS decay solver (`multi_slope.rs`)
- `sti::analyze_sti(rir, sr)` / `sti_direct::analyze_stipa_direct(...)` — indirect STI and direct STIPA (`sti.rs`, `sti_direct.rs`)
- `report::early_reflection_table(...)` / `report::early_reflection_table_with_workspace(...)` / `report::analyze_t60_octaves(...)` — acoustic report primitives (`report/`)
- `extract_mimo_modal_basis(...)` / `ContinuousWaveKrr` — low-frequency modal and continuous wave-field solvers (`modal_lscf.rs`, `continuous_krr.rs`)
- `SsirConfig::new(sample_rate)` — SSIR config with defaults (`config.rs`)
- `SsirResult::num_events()`, `num_reflections()`, `mixing_time_ms()`, `reflections()` — result accessors (`types.rs`)
- `RirSegment::toa_ms(sr)`, `duration_ms(sr)` — per-reflection metrics (`types.rs`)
- Re-exports `filtfilt` from `math-iir-fir`

## Testing

```bash
cargo test -p math-rir
```

## Important Notes

- Mono RIR input only for ISO 3382 broadband analysis — multi-channel analysis requires per-channel calls
- SSIR multi-channel: `analyze_srir(channels, config)` takes a B-format RIR (W, X, Y, Z) and validates finiteness across all four channels
- Depends on `math-iir-fir` for the bandpass filtering used by both DOA band-limiting and octave-band analysis (`filtfilt`)
- Schroeder integration starts at the detected direct-sound arrival; noise-tail truncation uses Chu-seeded 6-round Lundeby iterative refinement with a 15 dB pre-fit SNR gate. Explicit cutoffs can still be supplied via `DecayCurve::from_rir`
- Each ISO 3382 reverberation time carries its linear-fit `r²`; treat `r² < 0.95` as a quality warning (per ISO 3382-1 Annex B)
