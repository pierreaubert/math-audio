# EGM drift report — math-audio (2027-01-01)

Computed with the `egm-drift-report` method over the top-level design
documents (`README.md`, `crates/README.md`, `AGENTS.md`, `docs/*.md`)
against the tree at `7bfff42`. Only divergences are listed. Every item
below was fixed in the same session (see the accompanying `fix(docs)`
commits); `docs/` remains empty.

## README.md

- Dependency flow drew `math-qa → math-dsp, math-iir-fir, math-rir, math-test-functions` as a runtime edge; `crates/math-qa/Cargo.toml` has those crates (all nine siblings) as dev-dependencies only.
- Dependency flow gave `math-analog` the sole edge `→ math-dsp`; `crates/math-analog/Cargo.toml` also depends on `math-iir-fir` directly and on `math-optimisation` under the `fitting` feature.
- The `math-dsp` binary list omitted `generate-audio-tests` (`crates/math-dsp/bin/generate_audio_tests.rs`, built by `just prod`).
- The lifecycle note claimed the version "will be deleted soon" above a workspace with fresh hardening activity; reworded and dated (maintenance as of 2026-12, new development in Sonium).

## crates/README.md

- "Build and test" invoked `just prod-math`, which does not exist; the recipes are `prod` / `prod-workspace` (alias `build`).
- The publish order listed seven crates; `publish-math` in the `Justfile` publishes nine (adding `math-convex-hull` and `math-analog`, excluding `math-qa`), and the documented `cargo test -p …` list omitted three crates.
- The `math-test-functions` row claimed "56+ benchmark functions" while `README.md` and `crates/math-test-functions/src/lib.rs` state 100+.

## AGENTS.md

- The workspace crate table listed nine crates and omitted `math-analog`; the dependency-flow block omitted the `math-analog` edges and the `math-qa` dev-dependency fan-in.
- The toolchain line claimed "1.92.0 (pinned in `rust-toolchain.toml`)"; that file pins `channel = "stable"` plus components, with no version number.
- The DSP architecture list presented single-file modules as directories (`esprit/`, `fdn/`, `fdw/`, `instantaneous_frequency/`, `replaygain/`, `tonal_transient/`, `waveform/`, plus `fast_math/` and `response/` found during the fix); in `crates/math-dsp/src/` these are `*.rs` files.

## docs/*.md

No drift detected (the `docs/` directory contains no documents; the
Blueprint in [EGM.md](./EGM.md) does not link into it).

## specs/ and .specify/ (Spec-Kit analysis cross-check)

Drift between the nine specifications and the code is tracked by the
`speckit-analyze` pass of the same date: gap identifiers in specs
005–009 did not appear in `spec.md`, no task cited a requirement id,
status lines still described an unimplemented backlog after `7bfff42`,
and three checked tasks still contained deferred panic-baseline
ratification. Those findings and their fixes live in the `specs/`
commits of the same session; they are not repeated here.
