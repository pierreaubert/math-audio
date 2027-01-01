# Tasks: `math-convex-hull` and `math-delaunay` geometric conditioning and scaling

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Input:** [spec.md](spec.md), [plan.md](plan.md), [contracts/convex-hull-and-voronoi.md](contracts/convex-hull-and-voronoi.md)

## Phase 1: Red-phase failing regression, scale-conditioning, security, and scaling tests

- [X] T001 Add failing extreme-scale ($10^{-150}$ with duplicates and $10^{150}$ cube/tetrahedron), interior-point vertex-compaction ($V - E + F = 2$ with `hull.num_vertices() == V`), and out-of-bounds `Face::normal`/`centroid` regression tests in `crates/math-convex-hull/tests/scale_translation.rs` and `crates/math-convex-hull/tests/review_regression.rs` (`GEO-G1`, `GEO-G2`, `GEO-G3`).
- [X] T002 Add failing HyperText Markup Language ([HTML](#glossary-html)) Cross-Site Scripting ([XSS](#glossary-xss)) title-escaping (`<script>`, `&`, `"`) and micro/macro-scale camera-frustum tests in `crates/math-convex-hull/tests/integration_tests.rs`, plus deterministic `Vertex::add_noise` repeatability tests (`GEO-G3`).
- [X] T003 Add failing Unit in the Last Place ([ULP](#glossary-ulp)) equal-bounds (`[1e20, 0.0, 1e20, 1.0]` and `[f64::MAX, 0.0, f64::MAX, 1.0]`) and sub-nanometer Axis-Aligned Bounding Box ([AABB](#glossary-aabb)) (`[0.0, 0.0, 1e-12, 1e-12]`) Voronoi area-conservation tests in `crates/math-delaunay/src/voronoi/tests.rs` (`GEO-G4`).
- [X] T004 Add failing extreme-scale ($10^{160}$) non-collinear Delaunay triangulation tests, `±Infinity` `find`/`contains` query tests, and large-$N$ ($N = 5\,000$) collinear `find` and `cell_polygons` complexity tests in `crates/math-delaunay/src/delaunay/tests.rs` (`GEO-G5`).

## Phase 2: Production correctness, conditioning, complexity, and panic-hygiene fixes

- [X] T005 Replace quadratic `deduplicate_vertices` and raw `eps_sq` in `crates/math-convex-hull/src/lib.rs` with overflow-safe half-extent normalization and expected $O(n)$ 27-neighbor 3D spatial-grid hashing (`GEO-G1`).
- [X] T006 Hoist cone-healing scratch collections (`visible_stamp`, `horizon_rev`, `adj_faces`, `to_absorb`, and flat horizon degree/cycle tables) into `ScratchBuffers` and compact `ConvexHull3D` vertices to referenced hull-boundary extreme points in `crates/math-convex-hull/src/quickhull.rs` (`GEO-G2`).
- [X] T007 Escape HTML special characters and scale WebGL camera `near`/`far` planes in `crates/math-convex-hull/src/export.rs`, make `Vertex::add_noise` deterministic via `splitmix64` (removing unused `rand` dependency if applicable), and guard `Face` slice indexing in `crates/math-convex-hull/src/types.rs` (`GEO-G3`).
- [X] T008 Fix ULP-aware equal-bound expansion in `Voronoi::sanitize_bounds` and remove the `1.0` floor in `Voronoi::bbox_scale` inside `crates/math-delaunay/src/voronoi.rs` so sub-nanometer and $> 2^{53}$ boxes maintain strict ordering and proportional tolerances (`GEO-G4`).
- [X] T009 Implement `hypot`-normalized overflow-safe collinearity, jitter, and circumcenter scaling in `crates/math-delaunay/src/delaunay/misc.rs` and `crates/math-delaunay/src/delaunay.rs`, precompute `collinear_unique` and `collinear_pos` for $O(1)$/`O(\log n)` collinear queries, reject `±Infinity` in `find`/`contains`, add reusable `ClipScratch` + `cell_polygon_into`, and eliminate all 9 production `.unwrap()` sites in `crates/math-delaunay/src/` (`GEO-G5`, `GEO-G6`).

## Phase 3: Wolfram QA, benchmark scaling, coverage, and panic-ratchet verification

- [X] T010 Execute all five geometry Wolfram oracle tests (`wolfram_convex_hull_3d`, `wolfram_delaunay_bbox`, `wolfram_delaunay_degenerate`, `wolfram_voronoi_clipping`, `wolfram_voronoi_collinear`) and `qa_contract` in `crates/math-qa`, plus verify Layer 2 `autoeq` `helmholtz_field` compatibility (`SC-001`).
- [X] T011 Run `cargo bench -p math-convex-hull --bench quickhull -- --quick` and `cargo bench -p math-delaunay --bench voronoi -- --quick` to verify $T(10\text{k}) / T(1\text{k}) \le 18\times$ 3D Quickhull scaling and reduced `voronoi_cell_polygons_1k` allocation overhead (`SC-002`, `SC-004`).
- [X] T012 Run `just qa-convex-hull` ($\ge 90\%$ line coverage) and `just qa-delaunay` ($\ge 88\%$ line coverage), and ratchet `guardrails/panic-baseline.json` downward to lock zero production `unwrap_used` and `expect_used` in `src/` and strictly reduced total counts across both crates (`SC-003`, `SC-005`).

---

## Annex A: Sizing compliance { #annex-a-sizing }

* **Modified crates:** 2 (`math-convex-hull` and `math-delaunay`, plus ratchet counts in `guardrails/panic-baseline.json`), satisfying the Tier 1 limit of at most 3 crates.
* **Total tasks:** 12 (`T001` through `T012`), satisfying the Tier 1 Rule `SK-4` ceiling of at most 15 tasks and ordering red-phase tests (`T001` through `T004`) strictly before production changes (`T005` through `T009`).

## Annex B: Glossary and acronyms { #annex-b-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-aabb"></a>**AABB** | Axis-Aligned Bounding Box. Planar clipping rectangle `[xmin, ymin, xmax, ymax]` in `Voronoi`. | [Phase 1](#phase-1-red-phase-failing-regression-scale-conditioning-security-and-scaling-tests) |
| <a id="glossary-html"></a>**HTML** | HyperText Markup Language. Standalone Three.js viewer document generated by `export_html`. | [Phase 1](#phase-1-red-phase-failing-regression-scale-conditioning-security-and-scaling-tests) |
| <a id="glossary-ulp"></a>**ULP** | Unit in the Last Place. Minimal spacing between adjacent IEEE 754 `f64` floats at a given exponent. | [Phase 1](#phase-1-red-phase-failing-regression-scale-conditioning-security-and-scaling-tests) |
| <a id="glossary-xss"></a>**XSS** | Cross-Site Scripting. Unescaped HTML markup injection vulnerability in `export_html`. | [Phase 1](#phase-1-red-phase-failing-regression-scale-conditioning-security-and-scaling-tests) |
