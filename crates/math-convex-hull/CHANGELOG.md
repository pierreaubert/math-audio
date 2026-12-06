# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.5] - 2026-12-06

### Fixed
- Maintained `furthest_point` during `assign_points_parallel` (`N >= 100`) and cleared stale `furthest_point` when removing an invisible vertex in Quickhull.

## [Unreleased]

### Fixed
- Quickhull furthest-point search now uses the deduplicated vertex slice,
  fixing wrong-hull selection on inputs containing duplicates.
- Visibility epsilon is scale-aware throughout (`HullFace` and `Face`),
  fixing misclassification at very large/small coordinate magnitudes.
- Degenerate zero-area faces are rejected instead of falling back to a
  bogus `(0,0,1)` normal.

### Tests
- Added duplicate-points hull regression coverage and
  translated/large-scale property tests.

## [0.3.4] - 2026-10-18

### Tests
- Numerical integration tests no longer write to the user's cache. Export
  checks use isolated temporary directories, including optional model exports.
- Cube volume and area have exact quantitative expectations. Property inputs
  include full-rank anchors so unexpected hull-construction errors fail tests.

## [0.3.2] - 2026-06-21

### Added
- Criterion benchmark (`benches/quickhull.rs`) and removal of memory
  copies in hot loops.

### Tests
- Proptest property-test suite with regression file.
