# References

* **Author:** Pierre F. Aubert pierre@spinorama.org
* **Date:** 2026-12-27
* **Version:** 0.7

Foundational papers and standards sit behind the algorithms in `math-dsp`. The source file index below maps each `src/` module to the references it implements. Each annex section names the implementation file, states what the source establishes, and gives the full citation in BibTeX form. Acronyms used in the index are expanded in the glossary annex.

## Source-file index

| Source file | References used |
|---|---|
| `analysis.rs`, `analysis/compute.rs`, `analysis/estimate.rs` | [Welch's method](#welchs-method-fft-based-psd), [Schroeder / ISO 3382](#acoustic-metrics-rt60-c50c80-edt), [Farina / Novák swept-sine](#log-sweep-exponential-sine-sweep) |
| `analysis/ess_decomposition.rs`, `analysis/capture_quality.rs` | [Azaripasand & Seeber overlapping ESS harmonic subtraction & Bark SNR (`000867`)](#log-sweep-exponential-sine-sweep) |
| `ebur128.rs`, `replaygain.rs` | [EBU R128 / Tech 3341 / ITU-R BS.1770-4 / Replay Gain](#ebu-r128-loudness-lufs-and-replay-gain) |
| `binaural_loudness.rs` | [ITU-R BS.775-4 / BS.2051-3 / BS.2127-1](#binaural-loudness-and-surroundstereo-downmix) |
| `esprit.rs` | [Roy & Kailath ESPRIT](#esprit-frequency-estimation) |
| `rtpghi.rs` | [Průša et al. RTPGHI / Griffin-Lim / Portnoff](#stft-phase-reconstruction-rtpghi) |
| `instantaneous_frequency.rs` | [Boashash instantaneous frequency](#instantaneous-frequency) |
| `tonal_transient.rs` | [Fitzgerald / Driedger et al. HPSS](#tonal-transient-separation) |
| `velvet.rs`, `fdn.rs` | [Jot & Chaigne / Stautner & Puckette FDN](#feedback-delay-network-fdn-reverb), [Kaiser et al. Spatialized velvet-noise (`000513`)](#feedback-delay-network-fdn-reverb) |
| `audio_features.rs` | [Müller / Ellis MIR features](#audio-features-chroma-tempo-mir) |
| `signals.rs` | [McCartney & Voss pink noise](#pink-noise-voss-mccartney) |
| `psychoacoustics.rs`, `psychoacoustics/{outer_middle_ear,gammatone_bark,modulation_roughness,tonal_loudness,sharpness,jnd,legacy}.rs` | [ISO 226:2023](#psychoacoustics-ecma-418-2-sottek-hearing-model-roughness-jnds-tonality-and-sharpness), [ECMA-418-2:2025](#psychoacoustics-ecma-418-2-sottek-hearing-model-roughness-jnds-tonality-and-sharpness), [Hochbaum & Fiebig roughness JNDs (`000235`)](#psychoacoustics-ecma-418-2-sottek-hearing-model-roughness-jnds-tonality-and-sharpness), [Li & Parizet / Fiebig et al. Tonality (`000797`, `000242`)](#psychoacoustics-ecma-418-2-sottek-hearing-model-roughness-jnds-tonality-and-sharpness), [Bugl et al. Masking (`000150`)](#psychoacoustics-ecma-418-2-sottek-hearing-model-roughness-jnds-tonality-and-sharpness), [Torjussen et al. Tonal/noise sharpness (`000754`)](#psychoacoustics-ecma-418-2-sottek-hearing-model-roughness-jnds-tonality-and-sharpness) |
| `state_space_hrtf.rs` | [Pelling & Sarradj projected ERA state-space HRTF (`000662`)](#binaural-matrix-ctc-perturbation-bounds-and-state-space-hrtf-reduction) |
| `binaural_matrix/solve.rs` | [Veronesi, Fazi & Hollebon CTC SVD bounds (`000545`)](#binaural-matrix-ctc-perturbation-bounds-and-state-space-hrtf-reduction) |
| Forum Acusticum 2026 roadmap candidates (no `src/` invocation yet) | [Blayney & Coleman active regeneration (`000231`)](#feedback-delay-network-fdn-reverb) (`roomeq-engine`), [Röck & Zotter AMDDM (`000761`) / Tschavoll & Sarradj cepstral DOA (`000406`)](#array-direction-finding-cepstral-directivity-and-amddm) |

## Purpose

The annex below holds one section per source area, in the order used by the source file index. Read the annex section for the citation and the implementation note for the source it supports.

## Annex A: Reference sections

### Welch's method (FFT-based PSD)

```bibtex
@ARTICLE{1161901,
  author  = {Welch, Peter D.},
  journal = {IEEE Transactions on Audio and Electroacoustics},
  title   = {The use of fast {Fourier} transform for the estimation of power spectra: A method based on time averaging over short, modified periodograms},
  year    = {1967},
  volume  = {15},
  number  = {2},
  pages   = {70--73},
  doi     = {10.1109/TAU.1967.1161901}
}
```

### Acoustic metrics (RT60, C50/C80, EDT)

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

@techreport{iso3382,
  author      = {{International Organization for Standardization}},
  title       = {{ISO 3382-1:2009 — Acoustics — Measurement of room acoustic parameters — Part 1: Performance spaces}},
  institution = {ISO},
  year        = {2009}
}
```

### Log sweep / exponential sine sweep

```bibtex
@inproceedings{farina2000sweep,
  author    = {Farina, Angelo},
  title     = {Simultaneous Measurement of Impulse Response and Distortion with a Swept-Sine Technique},
  booktitle = {Audio Engineering Society Convention 108},
  year      = {2000},
  month     = {February},
  url       = {https://www.aes.org/e-lib/browse.cfm?elib=10211}
}

@article{novak2015synchronized,
  author  = {Nov{\'a}k, Anton{\'\i}n and Simon, Laurent and Lotton, Pierrick},
  title   = {Synchronized Swept-Sine: Theory, Application, and Implementation},
  journal = {Journal of the Audio Engineering Society},
  volume  = {63},
  number  = {10},
  pages   = {786--798},
  year    = {2015},
  doi     = {10.17743/jaes.2015.0071},
  note    = {Analytical harmonic deconvolution used in math-analog::swept\_sine and parallel\_hammerstein.}
}

@inproceedings{azaripasand2026nonlinear,
  author    = {Azaripasand, Payman and Seeber, Bernhard U.},
  title     = {Nonlinear Harmonic Prediction and Compensation in {HRTF} Measurements},
  booktitle = {Documenta Acousticorum — 12th Convention of the European Acoustics Association (Forum Acusticum 2026)},
  address   = {Graz, Austria},
  pages     = {1750--1755},
  year      = {2026},
  doi       = {10.61782/fa.2026.0867},
  url       = {https://dael.euracoustics.org/confs/fa2026/paper/000867.html},
  note      = {Implemented in analysis/ess\_decomposition.rs and analysis/capture\_quality.rs: deterministic harmonic and neighbor-sweep subtraction yielding deconvolved-IR wideband and Bark-band SNR without a separate quiet window.}
}
```

### EBU R128 loudness (LUFS) and Replay Gain

```bibtex
@techreport{ebu_r128,
  author      = {{European Broadcasting Union}},
  title       = {{EBU R 128 — Loudness normalisation and permitted maximum level of audio signals}},
  institution = {EBU},
  year        = {2020}
}

@techreport{ebu_tech3341,
  author      = {{European Broadcasting Union}},
  title       = {{EBU Tech 3341 — Loudness Metering: 'EBU Mode' metering to supplement EBU R 128 loudness normalisation}},
  institution = {EBU},
  year        = {2016}
}

@techreport{itu_bs1770,
  author      = {{ITU-R}},
  title       = {{Recommendation ITU-R BS.1770-4 — Algorithms to measure audio programme loudness and true-peak audio level}},
  institution = {International Telecommunication Union},
  year        = {2015}
}

@misc{robinson2001replaygain,
  author       = {Robinson, David},
  title        = {{Replay Gain — A Proposed Standard}},
  year         = {2001},
  howpublished = {\url{https://replaygain.hydrogenaud.io/}}
}
```

### Binaural loudness and surround→stereo downmix

```bibtex
@techreport{itu_bs775,
  author      = {{ITU-R}},
  title       = {{Recommendation ITU-R BS.775-4 — Multichannel stereophonic sound system with and without accompanying picture}},
  institution = {International Telecommunication Union},
  year        = {2022},
  note        = {Defines the L/R/C/Ls/Rs stereo downmix coefficients
                 (centre and surrounds at -3 dB) used by
                 \texttt{BinauralDownmix::bs775} as a level-only proxy
                 for binaural rendering when measuring multichannel
                 programme loudness.}
}

@techreport{itu_bs2051,
  author      = {{ITU-R}},
  title       = {{Recommendation ITU-R BS.2051-3 — Advanced sound system for programme production}},
  institution = {International Telecommunication Union},
  year        = {2022},
  note        = {Defines the standard channel orderings
                 (5.0, 5.1, 7.1, etc.) used by \texttt{SurroundLayout}.}
}

@techreport{itu_bs2127,
  author      = {{ITU-R}},
  title       = {{Recommendation ITU-R BS.2127-1 — Audio Definition Model renderer for advanced sound systems}},
  institution = {International Telecommunication Union},
  year        = {2023},
  note        = {Reference for object-based/ADM binaural rendering. Out
                 of scope for \texttt{math-dsp}; cited because true HRTF
                 binaural loudness should ideally pre-render via a
                 BS.2127-style renderer before applying BS.1770-4.}
}
```

### ESPRIT (frequency estimation)

```bibtex
@ARTICLE{32276,
  author  = {Roy, Richard and Kailath, Thomas},
  journal = {IEEE Transactions on Acoustics, Speech, and Signal Processing},
  title   = {{ESPRIT} — Estimation of signal parameters via rotational invariance techniques},
  year    = {1989},
  volume  = {37},
  number  = {7},
  pages   = {984--995},
  doi     = {10.1109/29.32276}
}
```

### STFT / phase reconstruction (RTPGHI)

```bibtex
@article{prusa2017rtpghi,
  author  = {Pr{\r{u}}{\v{s}}a, Zden{\v{e}}k and S{\o}ndergaard, Peter L. And Rajmic, Pavel},
  title   = {Real-Time Spectrogram Inversion Using Phase Gradient Heap Integration},
  journal = {Proceedings of the 20th International Conference on Digital Audio Effects (DAFx-17)},
  year    = {2017},
  pages   = {17--21}
}

@article{griffin1984signal,
  author  = {Griffin, Daniel W. And Lim, Jae S.},
  title   = {Signal estimation from modified short-time {Fourier} transform},
  journal = {IEEE Transactions on Acoustics, Speech, and Signal Processing},
  volume  = {32},
  number  = {2},
  pages   = {236--243},
  year    = {1984},
  doi     = {10.1109/TASSP.1984.1164317}
}

@article{portnoff1976implementation,
  author  = {Portnoff, Michael R.},
  title   = {Implementation of the digital phase vocoder using the fast {Fourier} transform},
  journal = {IEEE Transactions on Acoustics, Speech, and Signal Processing},
  volume  = {24},
  number  = {3},
  pages   = {243--248},
  year    = {1976},
  doi     = {10.1109/TASSP.1976.1162810}
}
```

### Instantaneous frequency

```bibtex
@article{boashash1992estimating,
  author  = {Boashash, Boualem},
  title   = {Estimating and interpreting the instantaneous frequency of a signal — Parts 1 \& 2},
  journal = {Proceedings of the IEEE},
  volume  = {80},
  number  = {4},
  pages   = {520--568},
  year    = {1992},
  doi     = {10.1109/5.135376}
}
```

### Tonal / transient separation

```bibtex
@inproceedings{fitzgerald2010harmonic,
  author    = {Fitzgerald, Derry},
  title     = {Harmonic/Percussive Separation Using Median Filtering},
  booktitle = {Proceedings of the 13th International Conference on Digital Audio Effects (DAFx-10)},
  year      = {2010},
  pages     = {246--253}
}

@inproceedings{driedger2014extending,
  author    = {Driedger, Jonathan and M{\"u}ller, Meinard and Disch, Sascha},
  title     = {Extending Harmonic-Percussive Separation of Audio Signals},
  booktitle = {Proceedings of the 15th International Society for Music Information Retrieval Conference (ISMIR)},
  year      = {2014},
  pages     = {611--616}
}
```

### Feedback Delay Network (FDN) reverb

```bibtex
@inproceedings{jot1991digital,
  author    = {Jot, Jean-Marc and Chaigne, Antoine},
  title     = {Digital Delay Networks for Designing Artificial Reverberators},
  booktitle = {Audio Engineering Society Convention 90},
  year      = {1991},
  url       = {https://www.aes.org/e-lib/browse.cfm?elib=5663}
}

@inproceedings{stautner1982designing,
  author    = {Stautner, John and Puckette, Miller},
  title     = {Designing Multi-Channel Reverberators},
  booktitle = {Computer Music Journal},
  volume    = {6},
  number    = {1},
  pages     = {52--65},
  year      = {1982},
  doi       = {10.2307/3680358}
}

@inproceedings{kaiser2026velvet,
  author    = {Kaiser, Leon and Frank, Matthias and G{\"o}lles, Lukas and Zotter, Franz},
  title     = {Efficient Diffuse Field Decorrelation: Spatialized Velvet-Noise},
  booktitle = {Documenta Acousticorum — 12th Convention of the European Acoustics Association (Forum Acusticum 2026)},
  address   = {Graz, Austria},
  pages     = {2336--2341},
  year      = {2026},
  doi       = {10.61782/fa.2026.0513},
  url       = {https://dael.euracoustics.org/confs/fa2026/paper/000513.html},
  note      = {Implemented in velvet.rs and fdn.rs: distributing one non-decaying optimized 32-pulse velvet-noise sequence across N channels cuts convolution cost by Nx while preserving envelopment and timbre.}
}

@inproceedings{blayney2026regeneration,
  author    = {Blayney, William and Coleman, Philip},
  title     = {On Regeneration and Colouration in Active Acoustics Systems},
  booktitle = {Proceedings of the 12th Convention of the European Acoustics Association (Forum Acusticum 2026)},
  address   = {Graz, Austria},
  pages     = {533--538},
  year      = {2026},
  doi       = {10.61782/fa.2026.0231},
  url       = {https://dael.euracoustics.org/confs/fa2026/paper/000231.html},
  note      = {Candidate reference for fdn.rs and active regeneration loops: closed-loop operator SVD and quarter-octave spectral selectivity metric predicting subcritical coloration.}
}
```

### Audio features (chroma, tempo, MIR)

```bibtex
@book{muller2015fundamentals,
  author    = {M{\"u}ller, Meinard},
  title     = {Fundamentals of Music Processing: Audio, Analysis, Algorithms, Applications},
  publisher = {Springer},
  year      = {2015},
  doi       = {10.1007/978-3-319-21945-5}
}

@article{ellis2007beat,
  author  = {Ellis, Daniel P. W.},
  title   = {Beat Tracking by Dynamic Programming},
  journal = {Journal of New Music Research},
  volume  = {36},
  number  = {1},
  pages   = {51--60},
  year    = {2007},
  doi     = {10.1080/09298210701653344}
}
```

### Pink noise (Voss-McCartney)

```bibtex
@misc{mccartney_pink,
  author       = {McCartney, James and Voss, Richard F.},
  title        = {{A New Shade of Pink — algorithm for pink noise generation by summing octave-band white noise}},
  howpublished = {\url{https://www.firstpr.com.au/dsp/pink-noise/}},
  note         = {Voss-McCartney algorithm}
}
```

### Psychoacoustics — ECMA-418-2 (Sottek Hearing Model), roughness JNDs, tonality, and sharpness

Implemented and candidate references for `psychoacoustics.rs` and `psychoacoustics/` (ISO 226:2023 equal-loudness contours, Zwicker ISO 532-1 specific loudness, DIN 45692 sharpness, and ECMA-418-2 Sottek Hearing Model `R_90` roughness in `asper`, `tu_HMS` tonal loudness, tonal/noise sharpness split, and `000235` JND evaluator).

```bibtex
@techreport{iso226_2023,
  author      = {{International Organization for Standardization}},
  title       = {{ISO 226:2023 — Acoustics — Normal equal-loudness-level contours}},
  institution = {ISO},
  year        = {2023}
}

@techreport{ecma418-2,
  author      = {{Ecma International}},
  title       = {{ECMA-418-2:2025 — Psychoacoustic metrics for ITT equipment — Part 2: Models based on human perception (Sottek Hearing Model)}},
  institution = {Ecma International},
  edition     = {4},
  year        = {2025},
  month       = {June},
  url         = {https://ecma-international.org/publications-and-standards/standards/ecma-418-2/},
  note        = {Implemented in psychoacoustics/: standardized critical-band loudness, R90 roughness (asper), and tonal loudness (tuHMS).}
}

@inproceedings{hochbaum2026roughness,
  author    = {Hochbaum, Felix and Fiebig, Andr{\'e}},
  title     = {Just noticeable difference and absolute thresholds of psychoacoustic roughness for simple reference and complex drone signals},
  booktitle = {Proceedings of the 12th Convention of the European Acoustics Association (Forum Acusticum 2026)},
  address   = {Graz, Austria},
  pages     = {37--42},
  year      = {2026},
  doi       = {10.61782/fa.2026.0235},
  url       = {https://dael.euracoustics.org/confs/fa2026/paper/000235.html},
  note      = {Implemented in psychoacoustics/jnd.rs: empirical absolute thresholds (0.045 asper tonal, 0.073 asper on pink noise above a 0.024 asper stochastic baseline in ECMA-418-2) and level-dependent roughness JNDs.}
}

@inproceedings{li2026tonality,
  author    = {Li, Zhenxian and Parizet, Etienne},
  title     = {Evaluation of Psychoacoustic Tonality Models for Cabin Noise Across Vehicle Powertrains},
  booktitle = {Documenta Acousticorum — 12th Convention of the European Acoustics Association (Forum Acusticum 2026)},
  address   = {Graz, Austria},
  pages     = {1282--1287},
  year      = {2026},
  doi       = {10.61782/fa.2026.0797},
  url       = {https://dael.euracoustics.org/confs/fa2026/paper/000797.html},
  note      = {Validates Sottek ECMA-418-2 tonality (r = 0.77 controlled, r = 0.59 unprocessed) over Aures tonality.}
}

@inproceedings{fiebig2026tonality,
  author    = {Fiebig, Andr{\'e} and Hochbaum, Felix and Doleschal, Florian and Verhey, Jesko and Treichel, Julia},
  title     = {Magnitude of tonal content as function of level},
  booktitle = {Proceedings of the 12th Convention of the European Acoustics Association (Forum Acusticum 2026)},
  address   = {Graz, Austria},
  pages     = {785--790},
  year      = {2026},
  doi       = {10.61782/fa.2026.0242},
  url       = {https://dael.euracoustics.org/confs/fa2026/paper/000242.html},
  note      = {Shows perceived tonal magnitude increases with overall SPL at constant tone-to-noise ratio, motivating partial/tonal loudness models (ECMA-418-2).}
}

@inproceedings{bugl2026dissonance,
  author    = {Bugl, Benedikt and Rabl, Hans-Peter and Freisleben, Sabrina and T{\"o}pken, Stephan and Claa{\ss}en, Eike and van de Par, Steven and Rieger, Anna},
  title     = {Perception of Dissonance in Time-Varying Technical Sounds},
  booktitle = {Proceedings of the 12th Convention of the European Acoustics Association (Forum Acusticum 2026)},
  address   = {Graz, Austria},
  pages     = {779--784},
  year      = {2026},
  doi       = {10.61782/fa.2026.0150},
  url       = {https://dael.euracoustics.org/confs/fa2026/paper/000150.html},
  note      = {Establishes background-masking clearance requirement and 70th--80th percentile temporal aggregation for time-varying dissonance/roughness.}
}

@inproceedings{torjussen2026sharpness,
  author    = {Torjussen, Matt and Sottek, Roland and Podwinska, Zuzanna and Torija Martinez, Antonio},
  title     = {Tonal vs. Noise-Like Sharpness: An Individual Vocabulary Profiling Study},
  booktitle = {Documenta Acousticorum — 12th Convention of the European Acoustics Association (Forum Acusticum 2026)},
  address   = {Graz, Austria},
  pages     = {1193--1198},
  year      = {2026},
  doi       = {10.61782/fa.2026.0754},
  url       = {https://dael.euracoustics.org/confs/fa2026/paper/000754.html},
  note      = {Implemented in psychoacoustics/sharpness.rs: splits DIN 45692 sharpness into tonal vs. Broadband noise-like sharpness components.}
}
```

### Binaural matrix, CTC perturbation bounds, and state-space HRTF reduction

Implemented in `state_space_hrtf.rs` (`000662`) and `binaural_matrix/solve.rs` (`000545`).

```bibtex
@inproceedings{pelling2026statespace,
  author    = {Pelling, Art J. R. And Sarradj, Ennes},
  title     = {State-space modelling of head-related transfer functions},
  booktitle = {Documenta Acousticorum — 12th Convention of the European Acoustics Association (Forum Acusticum 2026)},
  address   = {Graz, Austria},
  pages     = {1954--1959},
  year      = {2026},
  doi       = {10.61782/fa.2026.0662},
  url       = {https://dael.euracoustics.org/confs/fa2026/paper/000662.html},
  note      = {Loss-free projected Eigensystem Realization Algorithm (ERA) bounding MIMO HRIR virtual inputs by 2s independent of direction count, with ITD removal and a priori Frobenius error bounds.}
}

@inproceedings{veronesi2026ctc,
  author    = {Veronesi, Francesco and Fazi, Filippo Maria and Hollebon, Jacob},
  title     = {Analysis of Plant Matrix Perturbations on Crosstalk Cancellation Performance Based on Singular Value Decomposition},
  booktitle = {Documenta Acousticorum — 12th Convention of the European Acoustics Association (Forum Acusticum 2026)},
  address   = {Graz, Austria},
  pages     = {2494--2499},
  year      = {2026},
  doi       = {10.61782/fa.2026.0545},
  url       = {https://dael.euracoustics.org/confs/fa2026/paper/000545.html},
  note      = {Closed-form SVD prediction of expected crosstalk cancellation separation under Tikhonov regularization beta and diffuse plant perturbation variance s^2.}
}
```

### Array direction finding (cepstral directivity and AMDDM)

Candidate references for `capture_array.rs` and `sotf-capture`.

```bibtex
@inproceedings{roeck2026amddm,
  author    = {R{\"o}ck, Thomas and Zotter, Franz},
  title     = {Ambisonic Multi-Direction Decomposition Method for Resolving Coincident Acoustic Reflections},
  booktitle = {Documenta Acousticorum — 12th Convention of the European Acoustics Association (Forum Acusticum 2026)},
  address   = {Graz, Austria},
  pages     = {2609--2614},
  year      = {2026},
  doi       = {10.61782/fa.2026.0761},
  url       = {https://dael.euracoustics.org/confs/fa2026/paper/000761.html},
  note      = {Analytic Wigner-D rotation of maximum-determinant grids minimizing negative-kurtosis sparsity to resolve coincident correlated reflections.}
}

@inproceedings{tschavoll2026cepstral,
  author    = {Tschavoll, Jakob and Sarradj, Ennes},
  title     = {Cepstral Decomposition of Microphone Directivity in Arrays for Acoustic Direction Finding},
  booktitle = {Documenta Acousticorum — 12th Convention of the European Acoustics Association (Forum Acusticum 2026)},
  address   = {Graz, Austria},
  pages     = {1444--1449},
  year      = {2026},
  doi       = {10.61782/fa.2026.0406},
  url       = {https://dael.euracoustics.org/confs/fa2026/paper/000406.html},
  note      = {Phaseless 3D direction-of-arrival estimation (~2 deg single-source RMSE) from endfire/cardioid comb-notch cepstra when inter-channel phase coherence is unavailable.}
}
```

## Annex B: Glossary and acronyms

- ECMA. European Computer Manufacturers Association, publisher of the ECMA-418-2 hearing model standard.
- ESS. Exponential sine sweep, a measurement signal that sweeps frequency exponentially and supports deconvolution.
- FDN. Feedback Delay Network, a reverberation structure built from delay lines and a feedback matrix.
- FFT. Fast Fourier Transform, an efficient algorithm for the discrete Fourier transform.
- HPSS. Harmonic-percussive source separation.
- ISO. International Organization for Standardization.
- ITU. International Telecommunication Union.
- LUFS. Loudness Units relative to Full Scale, the loudness unit used by EBU R128.
- MIR. Music information retrieval.
- PSD. Power Spectral Density.
- RTPGHI. Real-time phase reconstruction using the Griffin-Lim and Portnoff algorithms.
- STFT. Short-time Fourier transform.
- Welch. Welch's method, averaged periodogram estimation of a power spectral density.
