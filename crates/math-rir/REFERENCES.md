# References

* **Author:** Pierre F. Aubert pierre@spinorama.org
* **Date:** 2026-12-27
* **Version:** 0.7

Foundational papers and standards sit behind the room impulse response (RIR) analysis algorithms in `math-rir`, including spatial segmentation, decay curve estimation, fractional octave filtering, and speech transmission index (STI) estimation. The source file index below maps each implementation area to the references it uses. Each annex section names the implementation file, states what the source establishes, and gives the full citation in BibTeX form.

## Source-file index

| Source file | References used |
|---|---|
| `detection.rs`, `segmentation.rs` | [SSIR reflection detection & segmentation](#spatial-segmentation-of-impulse-response-ssir) |
| `mixing_time.rs` | [Echo-density mixing time](#mixing-time-estimation) |
| `metrics/decay_curve.rs`, `metrics/iso3382_metrics.rs` | [Schroeder integration, noise-floor truncation, and ISO 3382](#schroeder-decay-curve-noise-truncation-and-iso-3382), [Karsai et al. Distance/directivity-adapted T20 (`000951`)](#adaptive-reverberation-time-for-non-standard-conditions-fa2026-000951) |
| `modal_lscf.rs` | [Fratoni & Ducceschi sub-band MIMO LSCF modal RIRs (`000244`)](#sub-band-mimo-lscf-modal-rir-analysis-fa2026-000244) |
| `continuous_krr.rs` | [Brunnström continuous-time wave-equation KRR (`000115`)](#continuous-time-wave-equation-krr-fa2026-000115) |
| `bands.rs` | [IEC 61260 fractional-octave filter banks](#fractional-octave-band-filtering) |
| `sti.rs`, `sti_direct.rs` | [IEC 60268-16 Speech Transmission Index](#speech-transmission-index-sti-stipa) |
| Forum Acusticum 2026 roadmap candidates (no `src/` invocation yet) | [Rodrigues et al. Taylor-SWFT late reverb](#statistical-wave-field-theory-and-taylor-swft-fa2026-000119), [Matthesen et al. SpaDenRIR benchmark](#spadenrir-densely-sampled-rir-dataset-fa2026-000248) |

## Purpose

The annex below holds one section per source area, in the order used by the source file index. Read the annex section for the citation and the implementation note for the source it supports.

## Annex A: Reference sections

### Spatial Segmentation of Impulse Response (SSIR)

`detection.rs` and `segmentation.rs` implement direct-sound onset detection and variable-length early-reflection segmentation from Pawlak & Lee.

```bibtex
@article{pawlak2026ssir,
  author  = {Pawlak, Kacper and Lee, Hyunkook},
  title   = {Spatial segmentation of impulse response for room reflection analysis and auralization},
  journal = {Applied Acoustics},
  volume  = {249},
  year    = {2026}
}
```

### Mixing time estimation

`mixing_time.rs` estimates perceptual/echo-density transition from deterministic early reflections to diffuse reverberation.

```bibtex
@inproceedings{abel2006simple,
  author    = {Abel, Jonathan S. And Huang, Patty},
  title     = {A Simple, Robust Measure of Reverberation Echo Density},
  booktitle = {Audio Engineering Society Convention 121},
  year      = {2006},
  url       = {https://www.aes.org/e-lib/browse.cfm?elib=13756}
}
```

### Schroeder decay curve, noise truncation, and ISO 3382

`metrics/decay_curve.rs` and `metrics/iso3382_metrics.rs` compute backward-integrated Schroeder decay curves with Chu/Lundeby noise-floor truncation and fit `EDT`, `T20`, `T30`, `C50`, `C80`, `D50`, and `Ts`.

```bibtex
@article{schroeder1965new,
  author  = {Schroeder, Manfred R.},
  title   = {New Method of Measuring Reverberation Time},
  journal = {The Journal of the Acoustical Society of America},
  volume  = {37},
  number  = {3},
  pages   = {409--412},
  year    = {1965},
  doi     = {10.1121/1.1909343}
}

@article{chu1978comparison,
  author  = {Chu, W. T.},
  title   = {Comparison of reverberation measurements using {Schroeder's} impulse method and decay-curve averaging method},
  journal = {The Journal of the Acoustical Society of America},
  volume  = {63},
  number  = {5},
  pages   = {1444--1450},
  year    = {1978},
  doi     = {10.1121/1.381885}
}

@article{lundeby1995uncertainties,
  author  = {Lundeby, Anders and Vigran, Tor Erik and Bietz, Heinrich and Vorl{\"a}nder, Michael},
  title   = {Uncertainties of Measurements in Room Acoustics},
  journal = {Acustica},
  volume  = {81},
  number  = {4},
  pages   = {344--355},
  year    = {1995}
}

@techreport{iso3382-1,
  author      = {{International Organization for Standardization}},
  title       = {{ISO 3382-1:2009 — Acoustics — Measurement of room acoustic parameters — Part 1: Performance spaces}},
  institution = {ISO},
  year        = {2009}
}

@techreport{iso3382-2,
  author      = {{International Organization for Standardization}},
  title       = {{ISO 3382-2:2008 — Acoustics — Measurement of room acoustic parameters — Part 2: Reverberation time in ordinary rooms}},
  institution = {ISO},
  year        = {2008}
}
```

### Fractional-octave band filtering

```bibtex
@techreport{iec61260,
  author      = {{International Electrotechnical Commission}},
  title       = {{IEC 61260-1:2014 — Electroacoustics — Octave-band and fractional-octave-band filters — Part 1: Specifications}},
  institution = {IEC},
  year        = {2014}
}
```

### Speech Transmission Index (STI / STIPA)

```bibtex
@techreport{iec60268-16,
  author      = {{International Electrotechnical Commission}},
  title       = {{IEC 60268-16:2020 — Sound system equipment — Part 16: Objective rating of speech intelligibility by speech transmission index}},
  institution = {IEC},
  edition     = {5},
  year        = {2020}
}
```

### Adaptive reverberation time for non-standard conditions (FA2026 000951)

Implemented in `metrics/decay_curve.rs` and `metrics/iso3382_metrics.rs` (`compute_adaptive_t20_td`). Shifts the `[-25, -5] dB` Schroeder regression window downward by `Δ = max(0, 10 log10(Q · d_min² / d²))` whenever source-microphone distance `d < d_min = 2√(V / (c T̂))` or source directivity `Q > 1` elevates direct-sound energy around `-5 dB` (a ubiquitous condition in domestic RoomEQ captures).

```bibtex
@inproceedings{karsai2026adaptive,
  author    = {Karsai, Aron and Kaiser, Leon and Frank, Matthias and Pohler, Benjamin and Sontacchi, Alois},
  title     = {Evaluating Adaptive Reverberation Time Estimation For Non-Standard Conditions},
  booktitle = {Documenta Acousticorum — 12th Convention of the European Acoustics Association (Forum Acusticum 2026)},
  address   = {Graz, Austria},
  pages     = {2138--2143},
  year      = {2026},
  doi       = {10.61782/fa.2026.0951},
  url       = {https://dael.euracoustics.org/confs/fa2026/paper/000951.html}
}
```

### Sub-band MIMO LSCF modal RIR analysis (FA2026 000244)

Implemented in `modal_lscf.rs` (`extract_mimo_modal_basis`) for parametric low-frequency modal decay extraction below the Schroeder frequency without narrowband analysis-filter ringing, consolidating poles across multi-source/multi-receiver RIRs via `0.5 Hz` bin voting (`>= 40%` majority vote) and `50 Hz` banded Tikhonov residue fitting with MAD outlier rejection.

```bibtex
@inproceedings{fratoni2026mimo,
  author    = {Fratoni, Giulia and Ducceschi, Michele},
  title     = {{MIMO} Room Impulse Response Analysis and Synthesis through a Modal-Domain Approach: Application to a Reverberation Chamber},
  booktitle = {Proceedings of the 12th Convention of the European Acoustics Association (Forum Acusticum 2026)},
  address   = {Graz, Austria},
  pages     = {303--308},
  year      = {2026},
  doi       = {10.61782/fa.2026.0244},
  url       = {https://dael.euracoustics.org/confs/fa2026/paper/000244.html}
}
```

### Continuous-time wave-equation KRR (FA2026 000115)

Implemented in `continuous_krr.rs` (`ContinuousWaveKrr`, `sine_integral_si`, `spacetime_kernel`). Enforces the homogeneous 3D wave equation by construction via the closed-form bandlimited spatio-temporal reproducing kernel `κ(r, t. R', t') = [Si(ω_max(Δt + τ)) - Si(ω_max(Δt - τ))] / (2πτ)` (`τ = ||r - r'||_2 / c`), supporting mixed-length stationary RIRs (`Cs-KRR`) and moving-microphone trajectories with block/RFF fallback above `N = 12,000`.

```bibtex
@inproceedings{brunnstrom2026continuous,
  author    = {Brunnstr{\"o}m, Jesper},
  title     = {Sound Field Estimation in Continuous Time using Kernel Ridge Regression},
  booktitle = {Proceedings of the 12th Convention of the European Acoustics Association (Forum Acusticum 2026)},
  address   = {Graz, Austria},
  pages     = {421--426},
  year      = {2026},
  doi       = {10.61782/fa.2026.0115},
  url       = {https://dael.euracoustics.org/confs/fa2026/paper/000115.html}
}
```

### Statistical Wave Field Theory and Taylor-SWFT (FA2026 000119)

Candidate reference for fast geometry-aware late-reverberation synthesis factoring frequency-dependent decay into an `O(M N log N)` Taylor-expanded FFT coloring step and a short position-dependent FIR.

```bibtex
@inproceedings{rodrigues2026taylorswft,
  author    = {Rodrigues, Marius and Lalay, Louis and Badeau, Roland and Richard, Ga{\"e}l and Fontaine, Mathieu},
  title     = {{Taylor-SWFT}: Fast Discrete Statistical Wave Field Theory Using {Taylor} Expansion for Late Reverberation},
  booktitle = {Proceedings of the 12th Convention of the European Acoustics Association (Forum Acusticum 2026)},
  address   = {Graz, Austria},
  pages     = {812--817},
  year      = {2026},
  doi       = {10.61782/fa.2026.0119},
  url       = {https://dael.euracoustics.org/confs/fa2026/paper/000119.html}
}
```

### SpaDenRIR densely sampled RIR dataset (FA2026 000248)

Open benchmark dataset (100 simulated polygonal rooms, 5 source regions, `22×22×22 = 10,648` microphones at `21.4 mm` spacing, aliasing-free up to `8 kHz`, `48 kHz`, first `100 ms`) for testing RIR reflection detection and spatial sound-field interpolation.

```bibtex
@inproceedings{matthesen2026spadenrir,
  author    = {Matthesen, Mads Lang and Ordo{\~n}ez, Rodrigo and Caviedes Nozal, Diego and Hassager, Henrik Gert},
  title     = {A Densely Sampled Dataset of Room Impulse Responses for Sound-Field Reconstruction},
  booktitle = {Proceedings of the 12th Convention of the European Acoustics Association (Forum Acusticum 2026)},
  address   = {Graz, Austria},
  pages     = {31--36},
  year      = {2026},
  doi       = {10.61782/fa.2026.0248},
  url       = {https://dael.euracoustics.org/confs/fa2026/paper/000248.html},
  note      = {Dataset DOI: 10.5281/zenodo.21618947}
}
```

## Annex B: Glossary and acronyms

- ISO. International Organization for Standardization.
- KRR. Kernel Ridge Regression.
- LSCF. Least Squares Complex Frequency method for modal analysis.
- MIMO. Multiple-input, multiple-output.
- RIR. Room impulse response, the measured response of a room to an impulse.
- SRIR. Spatial room impulse response, a multi-channel room impulse response.
- SSIR. Spatial Segmentation of Impulse Response.
- STI. Speech Transmission Index.
- STIPA. Speech Transmission Index for Alarms.
- SWFT. Statistical Wave Field Theory.
