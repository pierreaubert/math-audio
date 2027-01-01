# Contract: `math-convex-hull` 3D Quickhull and `math-delaunay` 2D Delaunay-Voronoi

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Parent spec:** [spec.md](../spec.md)
* **Crates:** `math-convex-hull` (`math_convex_hull` v0.6.6) and `math-delaunay` (`math_delaunay` v0.6.7)

## 1. Crate dependency boundaries and public API surfaces { #api-surface }

Both crates sit at Layer 1 (`math-audio`) with **zero internal workspace dependencies**:
* `math-convex-hull` depends externally on `serde`, `thiserror`, `rayon`, `log`, and `rand` (with `criterion`, `proptest`, and `tempfile` in `[dev-dependencies]`).
* `math-delaunay` depends externally only on `delaunator` (with `criterion` and `proptest` in `[dev-dependencies]`).
* Downstream consumer in the superproject: Layer 2 `autoeq` (`autoeq/crates/roomeq-engine/src/analysis/helmholtz_field.rs` uses `math_convex_hull::{ConvexHull3D, Vertex}` for 3D measurement-hull containment and falls back to coplanar projection with `math_delaunay::Delaunay` for 2D convex-hull containment). All public signatures below remain backward-compatible under Tier 0 Rule `T0-1`.

### 1.1 `math-convex-hull` public Rust API { #api-convex-hull }

```rust
// crates/math-convex-hull/src/{lib.rs, types.rs, export.rs, testdata.rs}
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Vertex {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vertex {
    pub fn new(x: f64, y: f64, z: f64) -> Self;
    pub fn from_spherical(azimuth: f64, elevation: f64, radius: f64) -> Self;
    pub fn from_spherical_deg(azimuth_deg: f64, elevation_deg: f64, radius: f64) -> Self;
    pub fn dot(&self, other: &Vertex) -> f64;
    pub fn cross(&self, other: &Vertex) -> Vertex;
    pub fn sub(&self, other: &Vertex) -> Vertex;
    pub fn add(&self, other: &Vertex) -> Vertex;
    pub fn scale(&self, s: f64) -> Vertex;
    pub fn magnitude(&self) -> f64;
    pub fn normalize(&self) -> Vertex;
    pub fn try_normalize(&self) -> Option<Vertex>;
    pub fn distance(&self, other: &Vertex) -> f64;
    pub fn add_noise(&self, epsilon: f64) -> Vertex;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Face {
    pub v0: usize,
    pub v1: usize,
    pub v2: usize,
}

impl Face {
    pub fn new(v0: usize, v1: usize, v2: usize) -> Self;
    pub fn indices(&self) -> [usize; 3];
    pub fn contains(&self, v: usize) -> bool;
    pub fn normal(&self, vertices: &[Vertex]) -> Vertex;
    pub fn centroid(&self, vertices: &[Vertex]) -> Vertex;
    pub fn is_visible_from(&self, point: &Vertex, vertices: &[Vertex]) -> bool;
    pub fn is_visible_from_with_epsilon(
        &self, point: &Vertex, vertices: &[Vertex], epsilon: f64,
    ) -> bool;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConvexHull3D { /* vertices: Vec<Vertex>, faces: Vec<Face> */ }

impl ConvexHull3D {
    pub fn build(vertices: &[Vertex]) -> Result<Self>;
    pub fn vertices(&self) -> &[Vertex];
    pub fn faces(&self) -> &[Face];
    pub fn num_faces(&self) -> usize;
    pub fn num_vertices(&self) -> usize;
    pub fn volume(&self) -> f64;
    pub fn surface_area(&self) -> f64;
}

#[derive(Debug, thiserror::Error)]
pub enum ConvexHullError {
    InsufficientVertices,
    NonFiniteVertex { index: usize },
    DegenerateConfiguration,
    MaxIterationsExceeded,
    IoError(#[from] std::io::Error),
    InvalidFace(String),
}

pub type Result<T> = std::result::Result<T, ConvexHullError>;

pub fn export_obj<P: AsRef<Path>>(hull: &ConvexHull3D, path: P) -> std::io::Result<()>;
pub fn export_html<P: AsRef<Path>>(
    hull: &ConvexHull3D, path: P, title: &str,
) -> std::io::Result<()>;
```

### 1.2 `math-delaunay` public Rust API { #api-delaunay }

```rust
// crates/math-delaunay/src/{lib.rs, delaunay.rs, voronoi.rs}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoordinateError {
    OddLength,
    NonFinite { index: usize },
}

pub struct Delaunay { /* encapsulated pub(crate) flat buffers + jittered_points */ }

impl Delaunay {
    pub fn try_from_points(points: &[(f64, f64)]) -> Result<Self, CoordinateError>;
    pub fn try_new(points: Vec<f64>) -> Result<Self, CoordinateError>;
    pub fn from_points(points: &[(f64, f64)]) -> Self;
    pub fn new(points: Vec<f64>) -> Self;

    pub fn len(&self) -> usize;
    pub fn is_empty(&self) -> bool;
    pub fn point(&self, i: usize) -> (f64, f64);
    pub fn points(&self) -> &[f64];
    pub fn triangles(&self) -> &[usize];
    pub fn halfedges(&self) -> &[usize];
    pub fn hull(&self) -> &[usize];
    pub fn inedges(&self) -> &[usize];
    pub fn hull_index(&self) -> &[usize];
    pub fn collinear(&self) -> &[usize];

    pub fn voronoi(&self, bounds: [f64; 4]) -> Voronoi<'_>;
    pub fn neighbors(&self, i: usize) -> Vec<usize>;
    pub fn find(&self, x: f64, y: f64, start: usize) -> usize;
    pub fn step(&self, i: usize, x: f64, y: f64) -> usize;
    pub fn circumcenter(&self, t: usize) -> (f64, f64);
}

pub struct Voronoi<'a> { /* delaunay: &'a Delaunay, xmin..ymax, circumcenters, vectors */ }

impl<'a> Voronoi<'a> {
    pub fn new(delaunay: &'a Delaunay, bounds: [f64; 4]) -> Self;
    pub fn delaunay(&self) -> &Delaunay;
    pub fn bounds(&self) -> [f64; 4];
    pub fn xmin(&self) -> f64;
    pub fn ymin(&self) -> f64;
    pub fn xmax(&self) -> f64;
    pub fn ymax(&self) -> f64;
    pub fn circumcenters(&self) -> &[f64];
    pub fn vectors(&self) -> &[f64];
    pub fn cell_polygon(&self, i: usize) -> Option<Vec<(f64, f64)>>;
    pub fn cell_polygons(&self) -> Vec<(usize, Vec<(f64, f64)>)>;
    pub fn contains(&self, i: usize, x: f64, y: f64) -> bool;
}
```

## 2. Geometric invariants and Wolfram golden tolerances { #invariants-and-goldens }

### 2.1 Topological and numerical invariants { #geometric-invariants }

* **3D closed convex 2-manifold invariant (`ConvexHull3D`):** Every `Ok(hull)` satisfies `hull.num_faces() >= 4`, unique directed half-edges $(u, v)$ across all faces (`directed.insert((u, v)) == true`), undirected edge incidence count identically equal to `2`, Counter-Clockwise ([CCW](#glossary-ccw)) outward normal orientation ($\mathbf{n}_f \cdot (\mathbf{c}_{\text{simplex}} - \mathbf{v}_{f,0}) < 0$), Euler characteristic $V_{\text{used}} - E + F = 2$, and half-space containment $\mathbf{n}_f \cdot (\mathbf{p}_i - \mathbf{v}_{f,0}) \le \epsilon_{\text{rel}}$ for every input point $\mathbf{p}_i$, where $\epsilon_{\text{rel}} = \max(\text{extent} \cdot 10^{-10}, \text{MIN\_POSITIVE})$.
* **2D triangulation and Voronoi partition conservation (`Delaunay`, `Voronoi`):**
  * When `hull().len() >= 3` and `!is_collinear`, $\sum_{t} \operatorname{area}(\triangle_t) = \operatorname{area}(\text{hull})$ within $10^{-9} \max(1, \operatorname{area}(\text{hull}))$.
  * For any sanitized Axis-Aligned Bounding Box ([AABB](#glossary-aabb)) `[xmin, ymin, xmax, ymax]` that encloses all Voronoi vertices or clips interior/infinite/collinear cells, active cells are pairwise interior-disjoint convex polygons with $\ge 3$ deduplicated vertices whose summed areas equal $(x_{\max} - x_{\min})(y_{\max} - y_{\min})$ within $10^{-6}$ (general) or $10^{-4}$ (collinear/thin-sliver).
* **Bounded iteration caps:**
  * `quickhull_3d` outer loop: `MAX_ITERATIONS = 100_000`.
  * `refine_visible_and_build_cone_faces` inner healing loop: bounded by `active_face_count`, monotonically absorbing at least one non-visible active face per pass.
  * `Delaunay::find`: at most `self.len().max(1)` steps.
  * `Voronoi::clip_segment`: at most `20` Cohen-Sutherland clipping rounds, and `Voronoi::edge`: at most `8` corner-walk state transitions.

### 2.2 Wolfram oracle cross-validation contract (`crates/math-qa/validation-manifest.toml`) { #wolfram-goldens }

| Manifest ID | Owner | Golden file | Rust test | Metric | Limit | Verified geometric property |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `math-qa.convex-hull-3d.v1` | `math-convex-hull` | `convex_hull_3d.json` | `wolfram_convex_hull_3d` | `max_absolute_error` | `1e-4` | Watertight convex manifold ($V - E + F = 2$), volume, and area on near-coplanar, pinched-horizon, and sliver 3D sets |
| `math-qa.delaunay-bbox.v1` | `math-delaunay` | `delaunay_bbox.json` | `wolfram_delaunay_bbox` | `max_absolute_error` | `1e-12` | Odd-length flat coordinate handling (retaining complete pairs only) and `NaN` Voronoi bounds sanitization |
| `math-qa.voronoi-collinear.v1` | `math-delaunay` | `voronoi_collinear.json` | `wolfram_voronoi_collinear` | `max_absolute_error` | `1e-4` | Horizontal, diagonal, corner-hitting, and corner-grazing collinear perpendicular-bisector strip polygons |
| `math-qa.voronoi-clipping.v1` | `math-delaunay` | `voronoi_clipping.json` | `wolfram_voronoi_clipping` | `max_absolute_error` | `1e-6` | Interior chord clipping, mirror infinite cells, corner circumcenter full-box ownership, and $4\times 10^{-4}$ small cell in $1000^2$ box |
| `math-qa.delaunay-degenerate.v1` | `math-delaunay` | `delaunay_degenerate.json` | `wolfram_delaunay_degenerate` | `max_absolute_error` | `1e-4` | Single-point queries, thin-triangle ($2 \times 10^{-10}$) circumcenter conditioning, closely spaced collinear `find`, and `-0.0` vs `+0.0` |

## 3. Complexity, parallelism, and memory-allocation contract { #complexity-and-memory }

| Operation | Expected time | Worst-case time | Memory / allocation contract | Parallelism |
| :--- | :--- | :--- | :--- | :--- |
| `deduplicate_vertices` ($n$ input vertices) | Target $O(n)$ via spatial grid hash (currently $\Theta(n^2)$!) | $O(n \cdot k_{\text{cell}})$ | 1 `Vec<Vertex>` + 1 spatial bucket map | Sequential deterministic order |
| `ConvexHull3D::build` ($n$ unique points, $f$ hull faces) | $O(n \log n)$ on random balls/polyhedra; $O(n f)$ when $f = \Theta(n)$ (sphere) | $O(n^2)$ (adversarial cone reassignment + horizon scan) | Reusable `ScratchBuffers` across outer and inner cone-healing loops; compact hull vertices or expose boundary indices | `rayon` parallel point assignment & visibility scan when `len >= 100` (`PARALLEL_THRESHOLD`) |
| `Delaunay::new` / `from_points` ($n$ 2D sites) | $O(n \log n)$ (`delaunator` sweep-hull; $2\times$ when collinear jitter triggers) | $O(n^2)$ degenerate hull sweep | Flat `points` ($2n$), `triangles` ($\le 6n$), `halfedges` ($\le 6n$), `inedges` ($n$), `hull_index` ($n$) | Sequential |
| `Delaunay::find` ($n$ sites) | $O(\sqrt{n})$ planar walk; target $O(\log n)$ on collinear (currently $O(n^2)$!) | $O(n \cdot \text{deg}_{\max})$ | **0 heap allocations** (currently allocates $O(n)$ per step on collinear!) | Sequential |
| `Voronoi::new` ($n$ sites, $T$ triangles) | $O(n + T)$ | $O(n + T)$ | `circumcenters` ($2T$ `f64`) + `vectors` ($4n$ `f64`) | Sequential |
| `Voronoi::cell_polygons` ($n$ sites) | $O(n)$ amortized over planar graph ($\sum \text{deg} = 6n - 12$) | $O(n^2)$ if collinear rebuilds `unique` per cell | Target: 1 reusable scratch buffer + 1 `Vec<(f64, f64)>` per valid cell (currently 3 to 4 intermediate `Vec<f64>` per cell) | Sequential (candidate for read-only parallel `par_iter`) |

Criterion benchmarks:
* `crates/math-convex-hull/benches/quickhull.rs`: `quickhull_1k` ($1\,000$ Fibonacci-sphere vertices) and `quickhull_10k` ($10\,000$ Fibonacci-sphere vertices).
* `crates/math-delaunay/benches/voronoi.rs`: `voronoi_cell_polygons_1k` ($1\,000$ pseudo-random sites clipped to $[0, 1]^2$).

## 4. Discovered correctness and performance gaps { #discovered-gaps }

Current panic-baseline inventory in `guardrails/panic-baseline.json`:
* `math-convex-hull`: `unwrap_used = 5`, `expect_used = 3`, `indexing_slicing = 213`.
* `math-delaunay`: `unwrap_used = 20`, `expect_used = 1`, `indexing_slicing = 280`.

| Gap ID | Crate, file, and symbol | Constitutional or performance impact | Required remediation |
| :--- | :--- | :--- | :--- |
| **GEO-G1** | `math-convex-hull`: `crates/math-convex-hull/src/lib.rs:73-113` (`compute_relative_epsilon`, `deduplicate_vertices`) | **Quadratic $\Theta(n^2)$ bottleneck & scale underflow/overflow:** Pairwise loop executes $5 \times 10^7$ checks at $n = 10\,000$ (`quickhull_10k`) before Quickhull starts. `eps_sq = epsilon * epsilon` underflows to `0.0` when `extent <= 1e-145` (failing to deduplicate exact duplicates since `0.0 < 0.0` is `false`), overflows to `+INFINITY` when `extent >= 1.35e164` (collapsing all points into 1 vertex), and `max.x - min.x` overflows to `+INFINITY` on `[-1e308, 1e308]` | Normalize deltas by `extent` (`dx / extent`) so normalized tolerance `EPSILON = 1e-10` never underflows or overflows `EPSILON * EPSILON = 1e-20`, guard `extent` overflow via half-scaled span, and index kept points in a 3D quantized voxel `HashMap<(i64, i64, i64), SmallVec>` probing the 27 neighbor cells for expected $O(n)$ first-occurrence deduplication |
| **GEO-G2** | `math-convex-hull`: `crates/math-convex-hull/src/quickhull.rs:146-172, 395-397, 645-786` (`ScratchBuffers`, `refine_visible_and_build_cone_faces`, `quickhull_3d`) | **Inner-loop heap churn & retained interior vertices:** `refine_visible_and_build_cone_faces` allocates `visible_flags: Vec<bool>`, `horizon_rev: HashMap`, `adj_faces: Vec`, `to_absorb: Vec`, and per-pass `out_next: HashMap<usize, Vec<usize>>` on every vertex addition instead of reusing `ScratchBuffers`. `ConvexHull3D` retains all interior non-hull points in `vertices`, inflating `num_vertices()` and emitting stray interior `v` records in Wavefront Object Geometry Format ([OBJ](#glossary-obj)) and Three.js exports | Move `visible_flags` (generation-stamped `Vec<u32>`), `horizon_rev`, `adj_faces`, `to_absorb`, and flat `out_head`/`out_degree` arrays into `ScratchBuffers`; compact `ConvexHull3D` to referenced hull extreme vertices (remapping `Face` indices `0..V_hull`) so `num_vertices()` equals true hull vertex count $V$ in $V - E + F = 2$ |
| **GEO-G3** | `math-convex-hull`: `crates/math-convex-hull/src/export.rs:54-85, 134-141, 194-268` (`export_html`), `crates/math-convex-hull/src/types.rs:106-114, 148-200` (`Vertex::add_noise`, `Face::normal`, `Face::centroid`) | **HTML Cross-Site Scripting ([XSS](#glossary-xss)), camera clipping, non-determinism, and unguarded `Face` indexing:** `export_html` interpolates `title` raw into `<title>` and `<h2>` without HTML escaping and hard-codes camera `near = 0.1, far = 1000` (clipping tiny or large hulls). `Vertex::add_noise` uses non-deterministic OS-seeded `rand::rng()`. Public `Face::normal` / `centroid` / `is_visible_from` index `vertices[self.v0]` directly without bounds check on user-built `Face::new` | Escape `&`, `<`, `>`, `"`, `'` in `export_html` (and JSON-escape title if needed), scale `near = (maxDim * 1e-4).max(1e-12)` and `far = (maxDim * 100.0).max(10.0)`, make noise deterministic (or deprecate/seed via `splitmix64`), and use `.get(...)` fallback in `Face` methods |
| **GEO-G4** | `math-delaunay`: `crates/math-delaunay/src/voronoi.rs:48-58, 164-170, 819-849` (`Voronoi::new`, `sanitize_bounds`, `bbox_scale`, `epsilon`, `edgecode`) | **Unit in the Last Place ([ULP](#glossary-ulp)) bound-expansion panic above $2^{53}$ & sub-nanometer cell collapse:** `if xmin >= xmax { xmax = xmin + 1.0; }` evaluates to `xmax == xmin` whenever `|xmin| >= 2^53` (`9.007e15`), panicking `debug_assert!(xmin < xmax)` in test/debug builds and violating strict ordering in release. `bbox_scale` floors `w.max(h).max(1.0)`, making `eps = 1e-9` larger than the entire box when `w, h <= 1e-9` and collapsing all `cell_polygon` queries to `None` | Expand equal bounds by `let pad = (xmin.abs() * 1e-9).max(1.0).max(xmin.next_up() - xmin);` (shifting `xmin` down if `xmin == f64::MAX`), and remove the `.max(1.0)` floor in `bbox_scale` in favor of `w.max(h).max(f64::MIN_POSITIVE)` so `epsilon()` scales purely with box dimensions |
| **GEO-G5** | `math-delaunay`: `crates/math-delaunay/src/delaunay/misc.rs:15-48, 79-107` (`bbox_scale_sq`, `is_collinear`), `crates/math-delaunay/src/delaunay.rs:269-295, 339-391` (`neighbors`, `find`, `step`), `crates/math-delaunay/src/voronoi.rs:270-310` (`strip_cell_polygon`) | **Extreme-scale overflow & $O(n^2)$ collinear query allocations:** `dx * dx + dy * dy` overflows to `+INFINITY` for extents $> 10^{154}$, causing `is_collinear` to misclassify valid large-scale triangles as collinear and inject `INFINITY` jitter (`NaN` coordinates). On collinear inputs, `neighbors`, `step`, and `strip_cell_polygon` each allocate `unique: Vec<usize>` and scan $O(n)$ per call ($O(n^2)$ total for `cell_polygons` and `find`). `find` and `contains` check `.is_nan()` instead of `!is_finite()` (stalling on `±INFINITY` queries) | Use `dx.hypot(dy)` (normalized half-deltas) for overflow-free scale comparison in `is_collinear` and `circumcenter`; precompute `collinear_unique: Vec<usize>` and `collinear_rank: Vec<usize>` once in `Delaunay::new` for $O(1)$ `neighbors`/`step`/`strip_cell_polygon` and $O(\log n)$ binary-search `find`; guard `!x.is_finite() \|\| !y.is_finite()` in `find` and `contains` |
| **GEO-G6** | `math-delaunay`: `crates/math-delaunay/src/delaunay.rs:315`, `crates/math-delaunay/src/voronoi.rs:77, 299, 336, 376, 418-630` (`cell`, `clip`, `clip_finite`, `clip_infinite`) | **Per-cell heap churn & 9 production `.unwrap()` sites:** `cell_polygon(i)` allocates 3 to 4 intermediate `Vec<f64>` buffers per cell (`3,000+` temporary allocations in `voronoi_cell_polygons_1k`), uses $O(k)$ front-insertions (`p.insert(0, ...)`), and relies on 9 production `.unwrap()` calls (including `p.as_ref().unwrap()` / `p.as_mut().unwrap()` across loop-state invariants in `clip_finite`) | Add internal reusable `ClipScratch` buffers (and public `cell_polygon_into(i, &mut Vec<(f64, f64)>)`) used by `cell_polygons()`, reserve capacity to avoid `insert(0, ...)` shifts, and replace all 9 production `.unwrap()` calls in `math-delaunay` (plus remaining production unwraps/expects in `math-convex-hull`) with pattern matching |

---

## Annex A: Glossary and acronyms { #annex-a-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-aabb"></a>**AABB** | Axis-Aligned Bounding Box. Planar clipping rectangle `[xmin, ymin, xmax, ymax]`. | [Section 2.1](#geometric-invariants) |
| <a id="glossary-ccw"></a>**CCW** | Counter-Clockwise. Right-hand outward-normal triangle vertex orientation. | [Section 2.1](#geometric-invariants) |
| <a id="glossary-obj"></a>**OBJ** | Wavefront Object Geometry Format. Text-based 3D mesh file format exported by `export_obj`. | [Section 4](#discovered-gaps) |
| <a id="glossary-ulp"></a>**ULP** | Unit in the Last Place. Distance between consecutive representable `f64` values at scale $|x|$. | [Section 4](#discovered-gaps) |
| <a id="glossary-xss"></a>**XSS** | Cross-Site Scripting. Unescaped HTML markup injection hazard in `export_html`. | [Section 4](#discovered-gaps) |
