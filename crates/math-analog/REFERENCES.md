# References

* **Author:** Pierre F. Aubert pierre@spinorama.org
* **Date:** 2026-12-27
* **Version:** 0.6

Foundational papers and Forum Acusticum 2026 roadmap candidate citations sit behind the nonlinear system identification and virtual analog modeling algorithms in `math-analog`. The frozen component circuit tolerances live separately in `references/component-references.md`. Each annex section names the implementation file, states what the source establishes, and gives the full citation in BibTeX form.

## Source-file index

| Source file | References used |
|---|---|
| `swept_sine.rs` | [Synchronized swept-sine & overlapping ESS harmonic subtraction](#synchronized-swept-sine-and-overlapping-harmonic-subtraction-fa2026-000867) |
| `wdf.rs` | [Wave Digital Filters](#wave-digital-filters-wdf), [Risse, Bilbao & Hélie non-iterative energy-balanced port-Hamiltonian scheme](#non-iterative-energy-balanced-port-hamiltonian-nonlinear-solver-fa2026-000176) |

## Purpose

The annex below holds one section per source area, in the order used by the source file index. Read the annex section for the citation and the implementation note for the source it supports.

## Annex A: Reference sections

### Synchronized swept-sine and overlapping harmonic subtraction (FA2026 000867)

`swept_sine.rs` implements Novak et al. (2015) phase-synchronized exponential sweeps and shifted Chebyshev Hammerstein deconvolution. Azaripasand & Seeber (`000867`) is implemented in [`math-dsp/src/analysis/ess_decomposition.rs`](../math-dsp/src/analysis/ess_decomposition.rs) for overlapping multi-channel ESS harmonic and neighbor-sweep subtraction with energy-consistent Bark-band SNR estimation.

```bibtex
@article{novak2015synchronized,
  author  = {Nov{\'a}k, Anton{\'\i}n and Simon, Laurent and Lotton, Pierrick},
  title   = {Synchronized Swept-Sine: Theory, Application, and Implementation},
  journal = {Journal of the Audio Engineering Society},
  volume  = {63},
  number  = {10},
  pages   = {786--798},
  year    = {2015},
  doi     = {10.17743/jaes.2015.0071}
}

@inproceedings{azaripasand2026nonlinear,
  author    = {Azaripasand, Payman and Seeber, Bernhard U.},
  title     = {Nonlinear Harmonic Prediction and Compensation in {HRTF} Measurements},
  booktitle = {Documenta Acousticorum — 12th Convention of the European Acoustics Association (Forum Acusticum 2026)},
  address   = {Graz, Austria},
  pages     = {1750--1755},
  year      = {2026},
  doi       = {10.61782/fa.2026.0867},
  url       = {https://dael.euracoustics.org/confs/fa2026/paper/000867.html}
}
```

### Wave Digital Filters (WDF)

```bibtex
@article{fettweis1986wdf,
  author  = {Fettweis, Alfred},
  title   = {Wave digital filters: Theory and practice},
  journal = {Proceedings of the IEEE},
  volume  = {74},
  number  = {2},
  pages   = {270--327},
  year    = {1986},
  doi     = {10.1109/PROC.1986.13458}
}
```

### Non-iterative energy-balanced port-Hamiltonian nonlinear solver (FA2026 000176)

Candidate reference for iteration-free, unconditionally passive simulation of stiff nonlinear analog circuits and transducer suspensions alongside `wdf.rs`. Combines a Scalar Auxiliary Variable (`r = √(2 E_nl(q))`) for non-quadratic potentials with a linearly implicit update for nonlinear dissipation, reducing each sample step to a closed-form Woodbury rank-`k` solve satisfying discrete power balance to machine precision without Newton-Raphson iteration.

```bibtex
@inproceedings{risse2026noniterative,
  author    = {Risse, Thomas and Bilbao, Stefan and H{\'e}lie, Thomas},
  title     = {Non-iterative energy balanced scheme for vocal and reed instrument synthesis},
  booktitle = {Proceedings of the 12th Convention of the European Acoustics Association (Forum Acusticum 2026)},
  address   = {Graz, Austria},
  pages     = {285--290},
  year      = {2026},
  doi       = {10.61782/fa.2026.0176},
  url       = {https://dael.euracoustics.org/confs/fa2026/paper/000176.html}
}
```

## Annex B: Glossary and acronyms

- BibTeX. Plain-text citation format used for the entries in the annex.
- ESS. Exponential sine sweep, a measurement signal that sweeps frequency exponentially and supports deconvolution.
- FA2026. Forum Acusticum 2026 candidate citation identifier used in this repository.
- WDF. Wave Digital Filter, a modeling technique that propagates traveling waves through a network of components.
