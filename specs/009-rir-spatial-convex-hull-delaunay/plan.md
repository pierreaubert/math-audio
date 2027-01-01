# Implementation plan: `math-convex-hull` and `math-delaunay` geometric conditioning and scaling

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Spec:** [spec.md](spec.md)
* **Contract:** [contracts/convex-hull-and-voronoi.md](contracts/convex-hull-and-voronoi.md)

## 1. Technical context { #technical-context }

* **Target crates:** `crates/math-convex-hull` (`math_convex_hull` v0.6.6) and `crates/math-delaunay` (`math_delaunay` v0.6.7), Rust Edition 2024, pinned toolchain `1.92.0`.
* **Internal and external dependencies:** Zero internal `math-audio` crate dependencies. `math-convex-hull` depends on `serde`, `thiserror`, `rayon`, `log`, and `rand` (to be evaluated for deterministic replacement), and `math-delaunay` depends solely on `delaunator`.
* **Downstream ecosystem impact:** Consumed by Layer 2 `autoeq` (`roomeq-engine::analysis::helmholtz_field`) for 3D measurement-hull containment (`ConvexHull3D::build`, `faces`, `vertices`, `Face::normal`) and coplanar 2D fallback (`Delaunay::from_points`, `hull`, `point`). Note that `helmholtz_field.rs` accesses `hull.vertices()[face.v0]` exclusively through `hull.faces()`, so compacting `ConvexHull3D::vertices` to referenced hull-boundary extreme vertices preserves full source and behavioral compatibility with `autoeq` while fixing `num_vertices()` and mesh exports.

## 2. Constitution check { #constitution-check }

Tier 0 constitution: `all_of_sotf/.specify/memory/constitution.md` v1.1.0 (superproject root). Rule ids such as SK-4/T0-x resolve there.

| Rule / Principle | Status | Verification and baseline assessment |
| :--- | :---: | :--- |
| Tier 0 Principle 1: Submodule boundary and Directed Acyclic Graph ([DAG](#glossary-dag)) ownership (`T0-1`) | Pass | Both crates reside in Layer 1 `math-audio` with zero upward or sibling dependencies; public signatures remain backward-compatible for `autoeq` |
| Tier 0 Principle 2: Real-time audio callback safety (`T0-3`) | Pass (N/A: no real-time sample loop in scope) | Geometry construction runs offline during speaker-layout and room-field setup, never on real-time audio callbacks |
| Tier 0 Principle 3: Defense-in-depth security boundaries | Gap flagged | `math-convex-hull::export_html` interpolates untrusted `title` strings raw into HyperText Markup Language ([HTML](#glossary-html)) without Cross-Site Scripting ([XSS](#glossary-xss)) escaping (`GEO-G3`) |
| Tier 0 Principle 4: Reproducible pins and standalone builds (`T0-2`) | Pass | Both crates compile and pass `just qa-convex-hull` and `just qa-delaunay` standalone with zero unpinned Git dependencies |
| Tier 0 Principle 5: Red-to-green verification and TokenSave navigation (`T0-4`) | Pass | Audited via TokenSave code-graph tools; `tasks.md` orders failing regression, scale, XSS, and benchmark-allocation tests ahead of implementation |
| `math-audio` Principle 1: Layer 1 zero-upward dependency isolation | Pass | Both `Cargo.toml` manifests and `crates/README.md` agree that `math-convex-hull` and `math-delaunay` are independent leaf crates |
| `math-audio` Principle 2 & Rule `MA-1`: Finite-input validation and denormal thread safety | Gap flagged | `ConvexHull3D::build` and `Delaunay::try_new` reject non-finite inputs, but `Voronoi::sanitize_bounds` panics `debug_assert!` on equal bounds $\ge 2^{53}$, extreme scales overflow $\epsilon^2$ / `bbox_scale_sq`, and `Delaunay::find` accepts `±Infinity` queries (`GEO-G1`, `GEO-G4`, `GEO-G5`); Flush-to-Zero ([FTZ](#glossary-ftz)) Rule `MA-2` N/A |
| `math-audio` Principle 3 & Rule `MA-3`: Cross-architecture Single Instruction, Multiple Data ([SIMD](#glossary-simd)) parity and baseline floor | Gap flagged | Pure scalar `f64` math obeys `x86-64-v2`, but `Vertex::add_noise` uses non-deterministic OS-seeded `rand::rng()` (`GEO-G3`) |
| `math-audio` Principle 4 & Rule `MA-4`: Bounded solver termination and gradient verification | Pass | Quickhull capped at `100_000` outer iterations and `active_face_count` healing steps, `Delaunay::find` capped at `len()`, Cohen-Sutherland capped at `20` steps, and corner walk capped at `8` steps (`MA-4` N/A) |

## 3. Architecture, numerical invariants, and performance design { #architecture }

### 3.1 Linear-time scale-safe 3D deduplication and scratch-buffer cone healing (`GEO-G1`, `GEO-G2`) { #design-quickhull }

1. **Scale-normalized $O(n)$ spatial-hash deduplication:**
   * Compute bounding-box axis half-extents $h_x = 0.5 x_{\max} - 0.5 x_{\min}$ (and $h_y, h_z$) so `half_extent = hx.max(hy).max(hz)` never overflows `f64::MAX` even across `[-1e308, +1e308]`.
   * When `half_extent == 0.0`, all input vertices are identical and collapse immediately to `vec![vertices[0]]`.
   * Otherwise define normalized coordinates $\hat{\mathbf{p}} = (\mathbf{p} - \mathbf{p}_{\min}) / (2 \cdot \text{half\_extent}) \in [0, 1]^3$ and fixed normalized tolerance $\hat{\epsilon} = 10^{-10}$ (`hat_eps_sq = 1e-20`, completely immune to underflow or overflow at every finite `f64` scale!).
   * Quantize each point into integer grid cell $(\lfloor \hat{x} / \hat{\epsilon} \rfloor, \lfloor \hat{y} / \hat{\epsilon} \rfloor, \lfloor \hat{z} / \hat{\epsilon} \rfloor)$ in a `HashMap<(i64, i64, i64), Vec<usize>>` and probe only the 27 neighboring cells in insertion order, preserving exact first-occurrence semantics in expected $O(n)$ time.
2. **Zero-churn `ScratchBuffers` in `refine_visible_and_build_cone_faces`:**
   * Extend `ScratchBuffers` with `visible_stamp: Vec<u32>`, `stamp_gen: u32`, `horizon_rev: HashMap<(usize, usize), usize>`, `adj_faces: Vec<Option<(usize, usize)>>`, `to_absorb: Vec<usize>`, and flat cycle-walk tables `vertex_out_edge: HashMap<usize, usize>` + `pinched_vertex: Option<usize>` (detecting any vertex with out-degree $> 1$ on insertion without allocating an inner `Vec<usize>` per horizon vertex!).
3. **Hull vertex compaction:**
   * At the end of `quickhull_3d`, compact `unique_vertices` down to the ordered subset of vertices actually referenced by surviving `hull_faces` and remap each `Face`'s `(v0, v1, v2)` indices. This ensures `hull.num_vertices()` equals true polyhedral vertex count $V$ in Euler's $V - E + F = 2$, shrinks retained memory from $O(n)$ to $O(V)$, and prevents interior points from polluting Wavefront Object Geometry Format ([OBJ](#glossary-obj)) and Three.js exports.

### 3.2 Export hardening, deterministic noise, and safe `Face` indexing (`GEO-G3`) { #design-export-safety }

1. **HTML escaping and scale-adaptive WebGL camera:** Add an internal `escape_html(s: &str) -> String` helper replacing `&`, `<`, `>`, `"`, and `'` with HTML entities before rendering `<title>` and `<h2>` in `export_html`, and set Three.js camera planes dynamically from `maxDim` (`near = Math.max(maxDim * 1e-4, 1e-12)`, `far = Math.max(maxDim * 100.0, 10.0)`).
2. **Deterministic `Vertex::add_noise` and total `Face` accessors:** Replace `rand::rng()` in `Vertex::add_noise` with a deterministic bit-mixed hash of `(self.x.to_bits(), self.y.to_bits(), self.z.to_bits(), epsilon.to_bits())` (allowing removal of `rand` from `math-convex-hull` production dependencies if unused elsewhere), and guard `Face::normal`, `Face::centroid`, and `Face::is_visible_from_with_epsilon` with `.get(...)` returning zero vectors / `false` when caller-constructed indices exceed `vertices.len()`.

### 3.3 Scale-conditioned 2D Delaunay-Voronoi, $O(1)$ collinear tables, and clipping scratch reuse (`GEO-G4`, `GEO-G5`, `GEO-G6`) { #design-delaunay-voronoi }

1. **Unit in the Last Place ([ULP](#glossary-ulp))-safe `Voronoi::sanitize_bounds` and floor-free `epsilon()`:**
   * When `xmin >= xmax` after swapping or fallback: if `xmin == f64::MAX`, shift `xmin` downward to `(f64::MAX * (1.0 - 1e-9)).min(f64::MAX.next_down())` and keep `xmax = f64::MAX`, and otherwise set `xmax` to `(xmin + (xmin.abs() * 1e-9).max(1.0).max(xmin.next_up() - xmin)).min(f64::MAX)`. Apply the symmetric rule to `(ymin, ymax)` so `xmin < xmax` and `ymin < ymax` hold strictly for every finite `f64`.
   * Change `Voronoi::bbox_scale(&self)` from `w.max(h).max(1.0)` to `(self.xmax - self.xmin).abs().max((self.ymax - self.ymin).abs()).max(f64::MIN_POSITIVE)` so sub-nanometer Axis-Aligned Bounding Box ([AABB](#glossary-aabb)) domains retain proportional `1e-9 * max(w, h)` tolerance without collapsing cells.
2. **Overflow-free 2D collinearity and precomputed collinear topology:**
   * In `delaunay/misc.rs`, replace `dx * dx + dy * dy` with `diag = (0.5 * xmax - 0.5 * xmin).hypot(0.5 * ymax - 0.5 * ymin) * 2.0` and compare normalized triangle cross products `((cx - ax) / diag) * ((by - ay) / diag) - ((bx - ax) / diag) * ((cy - ay) / diag)` against `1e-10` so coordinates at $10^{150}$ never overflow. Apply the same max-edge normalization in `Delaunay::circumcenter` and `Delaunay::new` jitter radius `r`.
   * Store `collinear_unique: Vec<usize>` (deduplicated canonical site indices along the line) and `collinear_pos: Vec<usize>` (`NO_EDGE` for secondary duplicates, `0..unique.len()` for canonical owners) on `Delaunay`. This turns `neighbors(i)` and `step(i, x, y)` into $O(1)$ array lookups with zero intermediate allocations, accelerates `find(x, y, start)` on collinear sets to $O(\log n)$ projection binary search, and makes `Voronoi::strip_cell_polygon(i)` $O(1)$ per cell!
   * Tighten `Delaunay::find` and `Voronoi::contains` from `x.is_nan() || y.is_nan()` to `!x.is_finite() || !y.is_finite()` (returning `NO_EDGE` / `false` on `±Infinity` queries).
3. **Reusable Voronoi clipping buffer and zero production `.unwrap()`:**
   * Introduce `ClipScratch { raw: Vec<f64>, work: Vec<f64>, clipped: Vec<f64> }` reused across all cells in `Voronoi::cell_polygons()` and exposed via `pub fn cell_polygon_into(&self, i: usize, out: &mut Vec<(f64, f64)>) -> bool`, eliminating 3 to 4 temporary `Vec<f64>` allocations per cell and replacing `p.insert(0, ...)` front-shifts in `clip_infinite` with pre-reserved push order.
   * Replace all 9 production `.unwrap()` calls in `crates/math-delaunay/src/{delaunay.rs, voronoi.rs}` with `if let Some(...)` / slice-pattern destructuring.

## 4. Verification and benchmark gates { #verification }

1. **Per-crate quality ladders (`just qa-convex-hull` and `just qa-delaunay`):**
   * `cargo fmt -p math-convex-hull -p math-delaunay -- --check`
   * `cargo clippy -p math-convex-hull -p math-delaunay --all-targets -- -D warnings`
   * Release unit, integration, property, metamorphic, and doc tests for both crates
   * Line-coverage ratchets: `>= 90%` for `math-convex-hull` and `>= 88%` for `math-delaunay` via `cargo llvm-cov`
2. **Wolfram reference validation (`math-qa`):**
   * `cargo test -p math-qa --release --test wolfram_convex_hull_3d --test wolfram_delaunay_bbox --test wolfram_delaunay_degenerate --test wolfram_voronoi_clipping --test wolfram_voronoi_collinear --test qa_contract`
3. **Criterion benchmark gates:**
   * `cargo bench -p math-convex-hull --bench quickhull -- --quick` (confirming elimination of quadratic `deduplicate_vertices` overhead between `quickhull_1k` and `quickhull_10k`)
   * `cargo bench -p math-delaunay --bench voronoi -- --quick` (confirming allocation and throughput improvement on `voronoi_cell_polygons_1k`)
4. **Panic-baseline ratchet:** Verify zero production `unwrap_used` and `expect_used` in `crates/math-convex-hull/src/` and `crates/math-delaunay/src/` (outside `#[cfg(test)]`) and ratchet `guardrails/panic-baseline.json` downward.

---

## Annex A: Glossary and acronyms { #annex-a-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-aabb"></a>**AABB** | Axis-Aligned Bounding Box. Planar clipping rectangle `[xmin, ymin, xmax, ymax]`. | [Section 3.3](#design-delaunay-voronoi) |
| <a id="glossary-dag"></a>**DAG** | Directed Acyclic Graph. Four-layer dependency ordering across SOTF submodules. | [Section 2](#constitution-check) |
| <a id="glossary-ftz"></a>**FTZ** | Flush-to-Zero. CPU floating-point subnormal flush mode for real-time audio threads. | [Section 2](#constitution-check) |
| <a id="glossary-html"></a>**HTML** | HyperText Markup Language. Standalone browser visualization output of `export_html`. | [Section 2](#constitution-check) |
| <a id="glossary-obj"></a>**OBJ** | Wavefront Object Geometry Format. Plain-text 3D mesh file output of `export_obj`. | [Section 3.1](#design-quickhull) |
| <a id="glossary-simd"></a>**SIMD** | Single Instruction, Multiple Data. Vectorized CPU arithmetic execution. | [Section 2](#constitution-check) |
| <a id="glossary-ulp"></a>**ULP** | Unit in the Last Place. Minimal representable step between adjacent `f64` values at a given exponent. | [Section 3.3](#design-delaunay-voronoi) |
| <a id="glossary-xss"></a>**XSS** | Cross-Site Scripting. Unescaped HTML markup injection vulnerability in generated documents. | [Section 2](#constitution-check) |
