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

## Requirement traceability { #requirement-traceability }

Gap(s) are derived by semantically matching each requirement in spec.md section 3 to the baseline gaps in spec.md section 5 (`GEO-G1` through `GEO-G6`, matching plan.md). Task(s) are derived from the gap citations already present on each task line above: a task covers the requirements of the gaps it cites. Phase 3 tasks verify success criteria directly: T010 verifies SC-001, T011 verifies SC-002 and SC-004, and T012 verifies SC-003 and SC-005, as cited on those task lines.

| Requirement | Gap(s) | Task(s) |
| :--- | :--- | :--- |
| FR-001 | baseline-compliant (no gap) | verified by T010, T012 (no gap task; finite/rank validation was already compliant in the baseline) |
| FR-002 | GEO-G1 | T001, T005 |
| FR-003 | baseline-compliant (no gap) | verified by T010, T012 (cone-healing allocation churn is tracked under FR-010 / GEO-G2; healing correctness itself was baseline-compliant) |
| FR-004 | GEO-G2 (interior vertices in OBJ/HTML exports), GEO-G3 (XSS escaping, camera planes) | T001, T002, T006, T007 |
| FR-005 | baseline-compliant (no gap) | verified by T010 (no gap task; checked/sanitizing construction was already compliant in the baseline) |
| FR-006 | GEO-G5 | T004, T009 |
| FR-007 | GEO-G5 | T004, T009 |
| FR-008 | GEO-G4 | T003, T008 |
| FR-009 | baseline-compliant (no gap) | verified by T010 (clipping termination and simplification bounds were baseline-compliant; per-cell allocation churn is tracked under FR-010 / GEO-G6) |
| FR-010 | GEO-G2, GEO-G3 (non-deterministic noise), GEO-G6 | T001, T002, T006, T007, T009 |
| FR-011 | GEO-G3 (unguarded `Face` indexing), GEO-G6 (production panic sites) | T001, T007, T009; verified by T012 |
| SC-001 | GEO-G1, GEO-G2, GEO-G3, GEO-G4, GEO-G5, GEO-G6 (oracle cases span all gaps) | T010 verifies SC-001; production via T005, T006, T007, T008, T009 |
| SC-002 | GEO-G1, GEO-G2 | T005, T006; T011 verifies SC-002 |
| SC-003 | GEO-G1, GEO-G4, GEO-G5 | T001, T003, T004, T005, T008, T009; T012 verifies SC-003 |
| SC-004 | GEO-G6 | T009; T011 verifies SC-004 |
| SC-005 | GEO-G3 (HTML escaping), GEO-G6 (panic ratchet) | T002, T007, T009; T012 verifies SC-005 |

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
