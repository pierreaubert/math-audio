//! Quickhull algorithm implementation for 3D convex hulls
//!
//! Based on:
//! - Barber, C.B., Dobkin, D.P., and Huhdanpaa, H.T., "The Quickhull algorithm
//!   for convex hulls," ACM Trans. on Mathematical Software, 22(4):469-483, 1996.
//!
//! Performance optimizations:
//! - Parallel point visibility checks with rayon
//! - Generation-based face deletion (O(1) instead of O(n))
//! - Pre-allocated scratch buffers
//! - Reused HashMap for horizon computation
//! - Adaptive horizon detection (sorted vector for small sets)
//! - Track furthest point during assignment
//! - Adaptive compaction based on deleted face ratio

use crate::geometry::find_extreme_points;
use crate::types::{ConvexHull3D, Face, Vertex};
use crate::{ConvexHullError, Result, compute_relative_epsilon, deduplicate_vertices};
use rayon::prelude::*;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};

const MAX_ITERATIONS: usize = 100000;

/// Threshold for parallel processing (below this, sequential is faster)
const PARALLEL_THRESHOLD: usize = 100;

/// Deterministic fast hasher for integer/edge keys in hot Quickhull tables.
#[derive(Default)]
struct FastEdgeHasher(u64);

impl Hasher for FastEdgeHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(b);
        }
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = self.0.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (i as u64);
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastEdgeHasher>>;

/// Total-ordered wrapper around finite `f64` distances for `BinaryHeap`.
#[derive(Debug, Clone, Copy)]
struct OrderedDist(f64);

impl PartialEq for OrderedDist {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0).is_eq()
    }
}

impl Eq for OrderedDist {}

impl PartialOrd for OrderedDist {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedDist {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

#[inline]
fn register_face_edges(map: &mut FastMap<(usize, usize), usize>, face_idx: usize, v: [usize; 3]) {
    map.insert((v[0], v[1]), face_idx);
    map.insert((v[1], v[2]), face_idx);
    map.insert((v[2], v[0]), face_idx);
}

#[inline]
fn unregister_face_edges(map: &mut FastMap<(usize, usize), usize>, v: [usize; 3]) {
    map.remove(&(v[0], v[1]));
    map.remove(&(v[1], v[2]));
    map.remove(&(v[2], v[0]));
}

/// Internal representation of a face during hull construction
#[derive(Debug, Clone)]
struct HullFace {
    vertices: [usize; 3],
    normal: Vertex,
    origin: Vertex,
    outside_points: Vec<usize>,
    furthest_point: Option<usize>, // Track furthest point for O(1) access
    furthest_distance: f64,        // Distance of furthest point
    deleted: bool,                 // Mark as deleted instead of removing
    epsilon: f64,                  // Scale-aware relative tolerance for visibility
}

impl HullFace {
    /// Build a face, returning `None` for degenerate (zero-area) triangles
    /// instead of falling back to a dummy normal.
    fn new(v0: usize, v1: usize, v2: usize, vertices: &[Vertex], epsilon: f64) -> Option<Self> {
        let vertices_arr = [v0, v1, v2];
        let p0 = vertices.get(v0)?;
        let p1 = vertices.get(v1)?;
        let p2 = vertices.get(v2)?;

        // Compute normal; reject truly degenerate zero-area faces using a
        // symmetric scale across all three edges, normalized by max_edge so
        // extreme coordinate scales (<= 1e-150 or >= 1e150) cannot underflow
        // or overflow the cross product.
        let e1 = p1.sub(p0);
        let e2 = p2.sub(p0);
        let e3 = p2.sub(p1);
        let max_edge = e1.magnitude().max(e2.magnitude()).max(e3.magnitude());
        if !max_edge.is_finite() || max_edge == 0.0 {
            return None;
        }
        let e1_n = Vertex::new(e1.x / max_edge, e1.y / max_edge, e1.z / max_edge);
        let e2_n = Vertex::new(e2.x / max_edge, e2.y / max_edge, e2.z / max_edge);
        let cross_n = e1_n.cross(&e2_n);
        let mag_n = cross_n.magnitude();
        if !mag_n.is_finite() || mag_n <= 1e-15 {
            return None;
        }
        let normal = Vertex::new(cross_n.x / mag_n, cross_n.y / mag_n, cross_n.z / mag_n);

        Some(Self {
            vertices: vertices_arr,
            normal,
            origin: *p0,
            outside_points: Vec::new(),
            furthest_point: None,
            furthest_distance: 0.0,
            deleted: false,
            epsilon,
        })
    }

    /// Fast signed distance from point to plane (positive = outside)
    #[inline]
    fn signed_distance(&self, point: &Vertex) -> f64 {
        self.normal.dot(&point.sub(&self.origin))
    }

    #[inline]
    fn is_visible_from(&self, point: &Vertex) -> bool {
        self.signed_distance(point) > self.epsilon
    }

    fn assign_point(&mut self, point_idx: usize, distance: f64) {
        self.outside_points.push(point_idx);
        if distance > self.furthest_distance {
            self.furthest_point = Some(point_idx);
            self.furthest_distance = distance;
        }
    }

    fn recompute_furthest(&mut self, vertices: &[Vertex]) -> Option<(usize, f64)> {
        let mut max_distance = 0.0;
        let mut max_idx = None;
        for &idx in &self.outside_points {
            if let Some(v) = vertices.get(idx) {
                let distance = self.signed_distance(v);
                if distance > max_distance {
                    max_distance = distance;
                    max_idx = Some(idx);
                }
            }
        }
        self.furthest_point = max_idx;
        self.furthest_distance = max_distance;
        max_idx.map(|idx| (idx, max_distance))
    }
}

/// Oriented edge representation for horizon computation
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Edge {
    v0: usize,
    v1: usize,
}

impl Edge {
    /// Create with explicit orientation
    #[inline]
    fn oriented(v0: usize, v1: usize) -> Self {
        Self { v0, v1 }
    }
}

/// Scratch buffers to avoid allocations in hot loop
struct ScratchBuffers {
    visible_face_indices: Vec<usize>,
    orphaned_points: Vec<usize>,
    new_faces: Vec<HullFace>,
    horizon_edges: Vec<Edge>,
    visible_stamp: Vec<u32>,
    stamp_gen: u32,
    adj_faces: Vec<(usize, usize)>,
    to_absorb: Vec<usize>,
    vertex_out_edge: FastMap<usize, usize>,
    neighbor_ring: Vec<usize>,
}

impl ScratchBuffers {
    fn new() -> Self {
        Self {
            visible_face_indices: Vec::with_capacity(64),
            orphaned_points: Vec::with_capacity(256),
            new_faces: Vec::with_capacity(64),
            horizon_edges: Vec::with_capacity(64),
            visible_stamp: Vec::with_capacity(128),
            stamp_gen: 0,
            adj_faces: Vec::with_capacity(64),
            to_absorb: Vec::with_capacity(32),
            vertex_out_edge: FastMap::with_capacity_and_hasher(64, BuildHasherDefault::default()),
            neighbor_ring: Vec::with_capacity(32),
        }
    }

    fn clear(&mut self) {
        self.visible_face_indices.clear();
        self.orphaned_points.clear();
        self.new_faces.clear();
        self.horizon_edges.clear();
        self.adj_faces.clear();
        self.to_absorb.clear();
        self.neighbor_ring.clear();
    }

    /// Advance the visibility stamp generation in O(1) without zeroing the whole array.
    fn next_visible_stamp(&mut self, face_count: usize) -> u32 {
        if self.stamp_gen == u32::MAX {
            self.visible_stamp.fill(0);
            self.stamp_gen = 1;
        } else {
            self.stamp_gen += 1;
        }
        if self.visible_stamp.len() < face_count {
            self.visible_stamp.resize(face_count, 0);
        }
        self.stamp_gen
    }
}

/// Build a convex hull using the Quickhull algorithm
pub fn quickhull_3d(vertices: &[Vertex]) -> Result<ConvexHull3D> {
    if vertices.is_empty() {
        return Err(ConvexHullError::InsufficientVertices);
    }

    if let Some(index) = vertices
        .iter()
        .position(|v| !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite())
    {
        return Err(ConvexHullError::NonFiniteVertex { index });
    }

    if vertices.len() < 4 {
        return Err(ConvexHullError::InsufficientVertices);
    }

    // Compute scale-aware epsilon for this input
    let relative_eps = compute_relative_epsilon(vertices);

    // Deduplicate points to handle duplicates
    let unique_vertices = deduplicate_vertices(vertices, relative_eps);

    if unique_vertices.len() == 1 {
        return Err(ConvexHullError::DegenerateConfiguration);
    }
    if unique_vertices.len() < 4 {
        return Err(ConvexHullError::InsufficientVertices);
    }

    // Find initial simplex (tetrahedron)
    let initial_simplex = find_initial_simplex(&unique_vertices, relative_eps)?;

    // Compute the centroid of the initial simplex - guaranteed to be inside the hull
    let simplex_centroid = Vertex {
        x: 0.25 * unique_vertices[initial_simplex[0]].x
            + 0.25 * unique_vertices[initial_simplex[1]].x
            + 0.25 * unique_vertices[initial_simplex[2]].x
            + 0.25 * unique_vertices[initial_simplex[3]].x,
        y: 0.25 * unique_vertices[initial_simplex[0]].y
            + 0.25 * unique_vertices[initial_simplex[1]].y
            + 0.25 * unique_vertices[initial_simplex[2]].y
            + 0.25 * unique_vertices[initial_simplex[3]].y,
        z: 0.25 * unique_vertices[initial_simplex[0]].z
            + 0.25 * unique_vertices[initial_simplex[1]].z
            + 0.25 * unique_vertices[initial_simplex[2]].z
            + 0.25 * unique_vertices[initial_simplex[3]].z,
    };

    // Build initial hull from simplex
    let mut hull_faces = create_initial_hull(&initial_simplex, &unique_vertices, relative_eps);

    // Track which points are in the initial simplex
    let mut in_simplex = vec![false; unique_vertices.len()];
    for &idx in &initial_simplex {
        in_simplex[idx] = true;
    }

    // Collect unprocessed points
    let unprocessed_points: Vec<usize> = (0..unique_vertices.len())
        .filter(|&i| !in_simplex[i])
        .collect();

    // Initial point assignment - use parallel if enough points
    if unprocessed_points.len() >= PARALLEL_THRESHOLD {
        assign_points_parallel(&mut hull_faces, &unique_vertices, &unprocessed_points);
    } else {
        assign_points_sequential(&mut hull_faces, &unique_vertices, &unprocessed_points);
    }

    // Scratch buffers for the main loop
    let mut scratch = ScratchBuffers::new();

    // Persistent directed half-edge -> face map for O(1) BFS visibility and
    // horizon twin lookup across the closed 2-manifold.
    let mut directed_edge_to_face: FastMap<(usize, usize), usize> =
        FastMap::with_capacity_and_hasher(
            unique_vertices.len().saturating_mul(6).max(32),
            BuildHasherDefault::default(),
        );
    let mut furthest_heap: BinaryHeap<(OrderedDist, usize)> =
        BinaryHeap::with_capacity(unique_vertices.len().max(16));
    for (fi, face) in hull_faces.iter().enumerate() {
        register_face_edges(&mut directed_edge_to_face, fi, face.vertices);
        if face.furthest_point.is_some() {
            furthest_heap.push((OrderedDist(face.furthest_distance), fi));
        }
    }

    // Active and deleted face counts tracked in O(1)
    let mut active_face_count = hull_faces.len();
    let mut deleted_count = 0usize;

    // Main iteration loop
    let mut iterations = 0;
    loop {
        iterations += 1;
        if iterations > MAX_ITERATIONS {
            log::error!(
                "Max iterations exceeded after {} iterations with {} faces",
                iterations,
                active_face_count
            );
            return Err(ConvexHullError::MaxIterationsExceeded);
        }

        // Adaptive compaction when deleted tombstones exceed half of storage
        if deleted_count >= 128 && deleted_count * 2 > hull_faces.len() {
            compact_faces(&mut hull_faces);
            active_face_count = hull_faces.len();
            deleted_count = 0;
            directed_edge_to_face.clear();
            furthest_heap.clear();
            for (fi, face) in hull_faces.iter().enumerate() {
                register_face_edges(&mut directed_edge_to_face, fi, face.vertices);
                if face.furthest_point.is_some() {
                    furthest_heap.push((OrderedDist(face.furthest_distance), fi));
                }
            }
        }

        // Pop face with globally furthest outside point in amortized O(log F).
        let Some((face_idx, point_idx)) = (loop {
            let Some((OrderedDist(dist), fi)) = furthest_heap.pop() else {
                break None;
            };
            let Some(face) = hull_faces.get(fi) else {
                continue;
            };
            if face.deleted {
                continue;
            }
            if let Some(pt_idx) = face.furthest_point
                && face.furthest_distance.to_bits() == dist.to_bits()
            {
                break Some((fi, pt_idx));
            }
        }) else {
            break; // No more outside points
        };

        let point = unique_vertices[point_idx];

        // Clear scratch buffers and advance visibility generation stamp
        scratch.clear();
        let stamp = scratch.next_visible_stamp(hull_faces.len());

        // BFS from `face_idx` across twin half-edges to find the connected visible
        // patch in O(|visible|) instead of scanning all O(F) faces.
        if hull_faces[face_idx].is_visible_from(&point) {
            if let Some(slot) = scratch.visible_stamp.get_mut(face_idx) {
                *slot = stamp;
            }
            scratch.visible_face_indices.push(face_idx);
            let mut head = 0usize;
            while head < scratch.visible_face_indices.len() {
                let fi = scratch.visible_face_indices[head];
                head += 1;
                let [a, b, c] = hull_faces[fi].vertices;
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    if let Some(&nb) = directed_edge_to_face.get(&(v, u))
                        && scratch.visible_stamp.get(nb).copied() != Some(stamp)
                        && let Some(nb_face) = hull_faces.get(nb)
                        && !nb_face.deleted
                        && nb_face.is_visible_from(&point)
                    {
                        if let Some(slot) = scratch.visible_stamp.get_mut(nb) {
                            *slot = stamp;
                        }
                        scratch.visible_face_indices.push(nb);
                    }
                }
            }
        }

        if scratch.visible_face_indices.is_empty() {
            // Shouldn't happen, but handle gracefully: remove the point and
            // recompute furthest_point so the loop cannot spin forever.
            let face = &mut hull_faces[face_idx];
            face.outside_points.retain(|&p| p != point_idx);
            if let Some((_, d)) = face.recompute_furthest(&unique_vertices) {
                furthest_heap.push((OrderedDist(d), face_idx));
            }
            continue;
        }

        // Expand the visible set into a convex topological disk whose horizon
        // is a single simple closed cycle and whose cone faces are all valid,
        // outward-oriented, and convex against adjacent kept faces.
        let built_valid_cone = refine_visible_and_build_cone_faces(
            &hull_faces,
            &directed_edge_to_face,
            active_face_count,
            face_idx,
            point_idx,
            stamp,
            &unique_vertices,
            &simplex_centroid,
            relative_eps,
            &mut scratch,
        );
        if !built_valid_cone {
            // Degenerate point within hull tolerance: drop it cleanly without
            // disturbing the closed manifold.
            let face = &mut hull_faces[face_idx];
            face.outside_points.retain(|&p| p != point_idx);
            if let Some((_, d)) = face.recompute_furthest(&unique_vertices) {
                furthest_heap.push((OrderedDist(d), face_idx));
            }
            continue;
        }

        // Collect orphaned points from visible faces
        for &fi in &scratch.visible_face_indices {
            scratch
                .orphaned_points
                .extend(hull_faces[fi].outside_points.iter().copied());
        }
        scratch.orphaned_points.retain(|&p| p != point_idx);

        // Collect 1-ring (and 2-ring) kept neighbor faces around the horizon for
        // O(1) fallback reassignment of orphans without scanning all O(F) faces.
        scratch.neighbor_ring.clear();
        for &(adj_fi, _) in &scratch.adj_faces {
            if !scratch.neighbor_ring.contains(&adj_fi) {
                scratch.neighbor_ring.push(adj_fi);
            }
        }
        let ring1_len = scratch.neighbor_ring.len();
        for idx in 0..ring1_len {
            let fi = scratch.neighbor_ring[idx];
            let [a, b, c] = hull_faces[fi].vertices;
            for (u, v) in [(a, b), (b, c), (c, a)] {
                if let Some(&nb) = directed_edge_to_face.get(&(v, u))
                    && scratch.visible_stamp.get(nb).copied() != Some(stamp)
                    && !hull_faces[nb].deleted
                    && !scratch.neighbor_ring.contains(&nb)
                {
                    scratch.neighbor_ring.push(nb);
                }
            }
        }

        // Mark visible faces as deleted and remove their half-edges in O(1) per face.
        for &fi in &scratch.visible_face_indices {
            unregister_face_edges(&mut directed_edge_to_face, hull_faces[fi].vertices);
            hull_faces[fi].deleted = true;
            hull_faces[fi].outside_points.clear();
            hull_faces[fi].furthest_point = None;
            hull_faces[fi].furthest_distance = 0.0;
            active_face_count -= 1;
            deleted_count += 1;
        }

        // Reassign orphaned points to new cone faces first, then horizon neighbor ring.
        // By convexity of the hull, any point visible from a deleted face that remains
        // outside a kept face must be visible across the horizon boundary.
        for &orphan_idx in &scratch.orphaned_points {
            let orphan = &unique_vertices[orphan_idx];
            let mut assigned = false;

            for face in &mut scratch.new_faces {
                if face.is_visible_from(orphan) {
                    let distance = face.signed_distance(orphan);
                    face.assign_point(orphan_idx, distance);
                    assigned = true;
                    break;
                }
            }

            if !assigned {
                for &adj_fi in &scratch.neighbor_ring {
                    let face = &mut hull_faces[adj_fi];
                    if !face.deleted && face.is_visible_from(orphan) {
                        let old_dist = face.furthest_distance;
                        let distance = face.signed_distance(orphan);
                        face.assign_point(orphan_idx, distance);
                        if face.furthest_distance > old_dist || face.outside_points.len() == 1 {
                            furthest_heap.push((OrderedDist(face.furthest_distance), adj_fi));
                        }
                        break;
                    }
                }
            }
        }

        // Add new faces to hull, registering their half-edges and heap entries.
        let base_idx = hull_faces.len();
        for (offset, face) in scratch.new_faces.iter().enumerate() {
            let fi = base_idx + offset;
            register_face_edges(&mut directed_edge_to_face, fi, face.vertices);
            if face.furthest_point.is_some() {
                furthest_heap.push((OrderedDist(face.furthest_distance), fi));
            }
        }
        active_face_count += scratch.new_faces.len();
        hull_faces.append(&mut scratch.new_faces);
    }

    // Final compaction - remove all deleted faces
    compact_faces(&mut hull_faces);

    // Compact vertices down to the ordered subset actually referenced by
    // surviving hull faces so `num_vertices()` equals V in Euler's V - E + F = 2
    // and OBJ/HTML exports do not include interior non-hull points.
    let mut used = vec![false; unique_vertices.len()];
    for face in &hull_faces {
        for &v in &face.vertices {
            if let Some(flag) = used.get_mut(v) {
                *flag = true;
            }
        }
    }
    let mut remap = vec![0usize; unique_vertices.len()];
    let mut compacted_vertices = Vec::with_capacity(unique_vertices.len());
    for (old_idx, (&vert, &is_used)) in unique_vertices.iter().zip(used.iter()).enumerate() {
        if is_used {
            if let Some(slot) = remap.get_mut(old_idx) {
                *slot = compacted_vertices.len();
            }
            compacted_vertices.push(vert);
        }
    }

    // Convert to final format with remapped vertex indices
    let faces: Vec<Face> = hull_faces
        .iter()
        .map(|f| {
            let [a, b, c] = f.vertices;
            Face::new(
                remap.get(a).copied().unwrap_or(0),
                remap.get(b).copied().unwrap_or(0),
                remap.get(c).copied().unwrap_or(0),
            )
        })
        .collect();

    Ok(ConvexHull3D::new(compacted_vertices, faces))
}

/// Assign points to faces in parallel
fn assign_points_parallel(hull_faces: &mut [HullFace], vertices: &[Vertex], points: &[usize]) {
    // For each point, find which face (if any) it's visible from
    // Use atomic counter to track assigned points per face
    let face_assignments: Vec<AtomicUsize> =
        (0..hull_faces.len()).map(|_| AtomicUsize::new(0)).collect();

    // Parallel: find face index for each point
    let assignments: Vec<Option<usize>> = points
        .par_iter()
        .map(|&point_idx| {
            let vertex = &vertices[point_idx];
            for (face_idx, face) in hull_faces.iter().enumerate() {
                if face.is_visible_from(vertex) {
                    face_assignments[face_idx].fetch_add(1, Ordering::Relaxed);
                    return Some(face_idx);
                }
            }
            None
        })
        .collect();

    // Pre-allocate outside_points vectors based on counts
    for (face_idx, count) in face_assignments.iter().enumerate() {
        let c = count.load(Ordering::Relaxed);
        if c > 0 {
            hull_faces[face_idx].outside_points.reserve(c);
        }
    }

    // Sequential: actually assign points (maintaining deterministic order and furthest_point)
    for (i, &point_idx) in points.iter().enumerate() {
        if let Some(face_idx) = assignments[i] {
            let distance = hull_faces[face_idx].signed_distance(&vertices[point_idx]);
            hull_faces[face_idx].assign_point(point_idx, distance);
        }
    }
}

/// Assign points to faces sequentially
fn assign_points_sequential(hull_faces: &mut [HullFace], vertices: &[Vertex], points: &[usize]) {
    for &point_idx in points {
        let vertex = &vertices[point_idx];
        for face in hull_faces.iter_mut() {
            if face.is_visible_from(vertex) {
                let distance = face.signed_distance(vertex);
                face.assign_point(point_idx, distance);
                break;
            }
        }
    }
}

/// Find the initial simplex (tetrahedron) to start the algorithm
fn find_initial_simplex(vertices: &[Vertex], epsilon: f64) -> Result<[usize; 4]> {
    // Find the 6 extreme points
    let extremes = find_extreme_points(vertices);

    // Find the pair with maximum distance
    let mut max_distance = 0.0;
    let mut v0 = 0;
    let mut v1 = 0;

    for i in 0..6 {
        for j in (i + 1)..6 {
            let dist = vertices[extremes[i]].distance(&vertices[extremes[j]]);
            if dist > max_distance {
                max_distance = dist;
                v0 = extremes[i];
                v1 = extremes[j];
            }
        }
    }

    if max_distance < epsilon {
        // Try adding small jitter to break ties
        return Err(ConvexHullError::DegenerateConfiguration);
    }

    // Find the point furthest from the line v0-v1
    let line_dir = vertices[v1].sub(&vertices[v0]);
    let line_mag = line_dir.magnitude();
    if line_mag < epsilon || !line_mag.is_finite() {
        return Err(ConvexHullError::DegenerateConfiguration);
    }
    let line_dir = Vertex::new(
        line_dir.x / line_mag,
        line_dir.y / line_mag,
        line_dir.z / line_mag,
    );

    let mut max_distance = 0.0;
    let mut v2 = 0;

    for (i, vertex) in vertices.iter().enumerate() {
        if i == v0 || i == v1 {
            continue;
        }

        let to_point = vertex.sub(&vertices[v0]);
        let projection_len = to_point.dot(&line_dir);
        if projection_len < 0.0 {
            continue; // Point is behind v0
        }
        let projection = line_dir.scale(projection_len);
        let rejection = to_point.sub(&projection);
        let dist = rejection.magnitude();

        if dist > max_distance {
            max_distance = dist;
            v2 = i;
        }
    }

    if max_distance < epsilon {
        return Err(ConvexHullError::DegenerateConfiguration);
    }

    // Find the point furthest from the plane formed by v0, v1, v2.
    // Using the unit `line_dir` avoids squaring the coordinate extent in the
    // cross product, preventing underflow/overflow at extreme scales.
    let e2 = vertices[v2].sub(&vertices[v0]);
    let normal_raw = line_dir.cross(&e2);
    let normal_mag = normal_raw.magnitude();
    if normal_mag < epsilon || !normal_mag.is_finite() {
        return Err(ConvexHullError::DegenerateConfiguration);
    }
    let normal = Vertex::new(
        normal_raw.x / normal_mag,
        normal_raw.y / normal_mag,
        normal_raw.z / normal_mag,
    );

    let mut pos_dist = 0.0;
    let mut neg_dist = 0.0;
    let mut pos_idx = 0;
    let mut neg_idx = 0;
    let mut _v3 = 0;

    for (i, vertex) in vertices.iter().enumerate() {
        if i == v0 || i == v1 || i == v2 {
            continue;
        }

        let to_point = vertex.sub(&vertices[v0]);
        let dist = normal.dot(&to_point);

        if dist > pos_dist {
            pos_dist = dist;
            pos_idx = i;
        }
        if -dist > neg_dist {
            neg_dist = -dist;
            neg_idx = i;
        }
    }

    // Choose the point with larger absolute distance
    let v3 = if pos_dist >= neg_dist {
        max_distance = pos_dist;
        pos_idx
    } else {
        max_distance = neg_dist;
        neg_idx
    };

    if max_distance < epsilon {
        return Err(ConvexHullError::DegenerateConfiguration);
    }

    Ok([v0, v1, v2, v3])
}

/// Create the initial hull from the simplex
fn create_initial_hull(simplex: &[usize; 4], vertices: &[Vertex], epsilon: f64) -> Vec<HullFace> {
    let [v0, v1, v2, v3] = *simplex;

    // Create 4 faces of the tetrahedron, skipping degenerate zero-area faces.
    // (The initial simplex is validated non-degenerate, so all four are
    // expected to be present.)
    let mut faces: Vec<HullFace> = [(v0, v1, v2), (v0, v2, v3), (v0, v3, v1), (v1, v3, v2)]
        .into_iter()
        .filter_map(|(a, b, c)| HullFace::new(a, b, c, vertices, epsilon))
        .collect();

    // Ensure all normals point outward from the centroid
    let centroid = Vertex {
        x: 0.25 * vertices[v0].x
            + 0.25 * vertices[v1].x
            + 0.25 * vertices[v2].x
            + 0.25 * vertices[v3].x,
        y: 0.25 * vertices[v0].y
            + 0.25 * vertices[v1].y
            + 0.25 * vertices[v2].y
            + 0.25 * vertices[v3].y,
        z: 0.25 * vertices[v0].z
            + 0.25 * vertices[v1].z
            + 0.25 * vertices[v2].z
            + 0.25 * vertices[v3].z,
    };

    for face in &mut faces {
        let to_centroid = centroid.sub(&vertices[face.vertices[0]]);

        // If normal points inward, flip the face
        if face.normal.dot(&to_centroid) > 0.0 {
            face.vertices.swap(1, 2);
            face.normal = face.normal.scale(-1.0);
        }
    }

    faces
}

/// Expand `scratch.visible_face_indices` until the visible patch is a single
/// connected topological disk whose horizon is a simple closed cycle and every
/// horizon edge forms a valid, outward-oriented, convex cone face to `point_idx`.
///
/// Populates `scratch.new_faces` and `scratch.adj_faces` and returns `true` on
/// success, or returns `false` if expansion would consume the entire hull
/// (indicating `point_idx` is degenerate/coplanar and should be discarded without
/// modifying the mesh).
#[allow(clippy::too_many_arguments)]
fn refine_visible_and_build_cone_faces(
    hull_faces: &[HullFace],
    directed_edge_to_face: &FastMap<(usize, usize), usize>,
    active_face_count: usize,
    seed_face_idx: usize,
    point_idx: usize,
    stamp: u32,
    vertices: &[Vertex],
    simplex_centroid: &Vertex,
    relative_eps: f64,
    scratch: &mut ScratchBuffers,
) -> bool {
    let point = vertices[point_idx];
    if scratch.visible_stamp.get(seed_face_idx).copied() != Some(stamp) {
        if let Some(slot) = scratch.visible_stamp.get_mut(seed_face_idx) {
            *slot = stamp;
        }
        scratch.visible_face_indices.push(seed_face_idx);
    }

    for _ in 0..active_face_count {
        if scratch.visible_face_indices.len() >= active_face_count {
            return false;
        }

        // Single-pass O(|visible|) horizon + twin extraction using the persistent
        // directed half-edge table and generation-stamped visibility array.
        scratch.horizon_edges.clear();
        scratch.adj_faces.clear();
        for &fi in &scratch.visible_face_indices {
            let [a, b, c] = hull_faces[fi].vertices;
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let Some(&twin_fi) = directed_edge_to_face.get(&(v, u)) else {
                    return false;
                };
                if scratch.visible_stamp.get(twin_fi).copied() != Some(stamp) {
                    let Some(adj_face) = hull_faces.get(twin_fi) else {
                        return false;
                    };
                    if adj_face.deleted {
                        return false;
                    }
                    let [ta, tb, tc] = adj_face.vertices;
                    let opp = if ta == v && tb == u {
                        tc
                    } else if tb == v && tc == u {
                        ta
                    } else {
                        tb
                    };
                    scratch.horizon_edges.push(Edge::oriented(u, v));
                    scratch.adj_faces.push((twin_fi, opp));
                }
            }
        }
        if scratch.horizon_edges.len() < 3 {
            return false;
        }

        // Test every horizon edge for convexity, outward orientation, and non-degeneracy.
        scratch.to_absorb.clear();
        scratch.new_faces.clear();
        for (h_idx, e) in scratch.horizon_edges.iter().enumerate() {
            let Some(&(adj_fi, opposite_v)) = scratch.adj_faces.get(h_idx) else {
                return false;
            };
            let valid_cone = hull_faces
                .get(adj_fi)
                .is_some_and(|adj| adj.signed_distance(&point) < 0.0)
                .then(|| HullFace::new(e.v0, e.v1, point_idx, vertices, relative_eps))
                .flatten()
                .filter(|cone| {
                    let Some(v0) = vertices.get(e.v0) else {
                        return false;
                    };
                    let Some(opp) = vertices.get(opposite_v) else {
                        return false;
                    };
                    let to_interior = simplex_centroid.sub(v0);
                    cone.normal.dot(&to_interior) < 0.0 && cone.signed_distance(opp) <= relative_eps
                });
            if let Some(cone) = valid_cone {
                scratch.new_faces.push(cone);
            } else {
                scratch.to_absorb.push(adj_fi);
            }
        }

        if !scratch.to_absorb.is_empty() {
            for &fi in &scratch.to_absorb {
                if scratch.visible_stamp.get(fi).copied() != Some(stamp) {
                    if let Some(slot) = scratch.visible_stamp.get_mut(fi) {
                        *slot = stamp;
                    }
                    scratch.visible_face_indices.push(fi);
                }
            }
            continue;
        }

        // Check topological manifoldness: horizon must be a single simple closed cycle.
        scratch.vertex_out_edge.clear();
        let mut pinch_v = None;
        for (h_idx, e) in scratch.horizon_edges.iter().enumerate() {
            if scratch.vertex_out_edge.insert(e.v0, h_idx).is_some() {
                pinch_v = Some(e.v0);
                break;
            }
        }

        if pinch_v.is_none()
            && let Some(first_edge) = scratch.horizon_edges.first()
        {
            let mut visited = 0usize;
            let start_v = first_edge.v0;
            let mut cur_v = start_v;
            while let Some(&h_idx) = scratch.vertex_out_edge.get(&cur_v) {
                let Some(next_edge) = scratch.horizon_edges.get(h_idx) else {
                    break;
                };
                cur_v = next_edge.v1;
                visited += 1;
                if cur_v == start_v || visited > scratch.horizon_edges.len() {
                    break;
                }
            }
            if visited == scratch.horizon_edges.len() && cur_v == start_v {
                return true;
            }
        }

        // Horizon is pinched or has multiple loops: absorb the adjacent face most aligned
        // with `point` (restricted to edges touching `pinch_v` when pinched) to heal it.
        let best_adj = scratch
            .horizon_edges
            .iter()
            .enumerate()
            .filter(|(_, e)| pinch_v.is_none_or(|pv| e.v0 == pv || e.v1 == pv))
            .filter_map(|(h_idx, _)| scratch.adj_faces.get(h_idx).map(|&(fi, _)| fi))
            .filter(|&fi| scratch.visible_stamp.get(fi).copied() != Some(stamp))
            .max_by(|&a, &b| {
                let da = hull_faces
                    .get(a)
                    .map_or(f64::NEG_INFINITY, |f| f.signed_distance(&point));
                let db = hull_faces
                    .get(b)
                    .map_or(f64::NEG_INFINITY, |f| f.signed_distance(&point));
                da.total_cmp(&db)
            });
        let Some(adj_fi) = best_adj else {
            return false;
        };
        if let Some(slot) = scratch.visible_stamp.get_mut(adj_fi) {
            *slot = stamp;
        }
        scratch.visible_face_indices.push(adj_fi);
    }

    false
}

/// Remove deleted faces from the vector
fn compact_faces(hull_faces: &mut Vec<HullFace>) {
    hull_faces.retain(|f| !f.deleted);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simple_tetrahedron() {
        let vertices = vec![
            Vertex::new(0.0, 0.0, 0.0),
            Vertex::new(1.0, 0.0, 0.0),
            Vertex::new(0.0, 1.0, 0.0),
            Vertex::new(0.0, 0.0, 1.0),
        ];

        let hull = quickhull_3d(&vertices).unwrap();
        assert_eq!(hull.num_faces(), 4);
        assert_eq!(hull.num_vertices(), 4);
    }

    #[test]
    fn test_cube() {
        let vertices = vec![
            Vertex::new(0.0, 0.0, 0.0),
            Vertex::new(1.0, 0.0, 0.0),
            Vertex::new(1.0, 1.0, 0.0),
            Vertex::new(0.0, 1.0, 0.0),
            Vertex::new(0.0, 0.0, 1.0),
            Vertex::new(1.0, 0.0, 1.0),
            Vertex::new(1.0, 1.0, 1.0),
            Vertex::new(0.0, 1.0, 1.0),
        ];

        let hull = quickhull_3d(&vertices).unwrap();
        // A cube has 8 vertices and 12 triangular faces (2 per square face)
        assert_eq!(hull.num_vertices(), 8);
        assert_eq!(hull.num_faces(), 12);
    }

    #[test]
    fn test_insufficient_vertices() {
        let vertices = vec![
            Vertex::new(0.0, 0.0, 0.0),
            Vertex::new(1.0, 0.0, 0.0),
            Vertex::new(0.0, 1.0, 0.0),
        ];

        let result = quickhull_3d(&vertices);
        assert!(matches!(result, Err(ConvexHullError::InsufficientVertices)));
    }

    #[test]
    fn test_degenerate_configurations_rejected() {
        // Identical vertices
        let identical = vec![Vertex::new(1.0, 2.0, 3.0); 5];
        assert!(matches!(
            quickhull_3d(&identical),
            Err(ConvexHullError::DegenerateConfiguration)
        ));

        // Collinear vertices
        let collinear = vec![
            Vertex::new(0.0, 0.0, 0.0),
            Vertex::new(1.0, 0.0, 0.0),
            Vertex::new(2.0, 0.0, 0.0),
            Vertex::new(3.0, 0.0, 0.0),
        ];
        assert!(matches!(
            quickhull_3d(&collinear),
            Err(ConvexHullError::DegenerateConfiguration)
        ));

        // Coplanar vertices
        let coplanar = vec![
            Vertex::new(0.0, 0.0, 0.0),
            Vertex::new(1.0, 0.0, 0.0),
            Vertex::new(0.0, 1.0, 0.0),
            Vertex::new(1.0, 1.0, 0.0),
            Vertex::new(0.5, 0.5, 0.0),
        ];
        assert!(matches!(
            quickhull_3d(&coplanar),
            Err(ConvexHullError::DegenerateConfiguration)
        ));
    }

    #[test]
    fn test_near_coplanar_pinched_and_sliver_hulls_are_watertight_convex() {
        let cases = [
            vec![
                Vertex::new(0.0, 0.0, 0.0),
                Vertex::new(1.0, 0.0, 0.0),
                Vertex::new(0.0, 1.0, 0.0),
                Vertex::new(0.0, 0.0, 1.0),
                Vertex::new(1.0, 1.0, 0.0),
                Vertex::new(1.0, 1.0 - 1e-6, 1e-6),
                Vertex::new(0.0, 1.0, 1e-4),
            ],
            vec![
                Vertex::new(0.5000000346435421, 0.4999999798805345, 1.0000000372991371),
                Vertex::new(
                    1.0000000000038902,
                    1.4541849592414877e-11,
                    -3.5556792197503253e-12,
                ),
                Vertex::new(
                    0.9999999999963842,
                    -1.6291578320706982e-10,
                    0.49999999984623944,
                ),
                Vertex::new(0.9999999999146242, 7.569819468726226e-11, 0.999999999921249),
                Vertex::new(0.9999999997693069, 0.4999999996526921, 0.9999999995717366),
                Vertex::new(0.9999999998060689, 0.9999999998463268, 0.4999999998447154),
                Vertex::new(0.9999999994161892, 1.0000000005399663, 0.9999999990187822),
            ],
            vec![
                Vertex::new(
                    1.9636621916544405e-11,
                    -3.350846299562477e-12,
                    -1.3490262574196635e-11,
                ),
                Vertex::new(
                    -2.109670017749408e-08,
                    1.000000041978833,
                    -2.5042577125119557e-08,
                ),
                Vertex::new(
                    0.4999999999773456,
                    1.4479501905193872e-12,
                    1.4794470428359733e-11,
                ),
                Vertex::new(
                    1.000000000217926,
                    -1.6985601059488708e-10,
                    -2.854410805445258e-11,
                ),
                Vertex::new(
                    0.9999999975521467,
                    -8.125360786000927e-09,
                    0.4999999902935301,
                ),
                Vertex::new(1.0000000000705351, 0.9999999999234774, 0.4999999998950077),
                Vertex::new(0.9999999997467672, 1.000000000301663, 0.9999999997023032),
            ],
        ];

        for pts in &cases {
            let hull = quickhull_3d(pts).expect("watertight hull");
            let mut edges: HashMap<(usize, usize), usize> = HashMap::new();
            for f in hull.faces() {
                for (a, b) in [(f.v0, f.v1), (f.v1, f.v2), (f.v2, f.v0)] {
                    *edges
                        .entry(if a < b { (a, b) } else { (b, a) })
                        .or_insert(0) += 1;
                }
            }
            assert!(edges.values().all(|&c| c == 2), "non-manifold edge count");
            assert!(hull.volume() > 0.0);
        }
    }
}
