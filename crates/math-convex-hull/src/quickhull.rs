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
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

const MAX_ITERATIONS: usize = 100000;

/// Threshold for parallel processing (below this, sequential is faster)
const PARALLEL_THRESHOLD: usize = 100;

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
        let p0 = &vertices[v0];
        let p1 = &vertices[v1];
        let p2 = &vertices[v2];

        // Compute normal; reject truly degenerate zero-area faces using a
        // symmetric scale across all three edges so valid slivers are not
        // dropped asymmetrically.
        let e1 = p1.sub(p0);
        let e2 = p2.sub(p0);
        let e3 = p2.sub(p1);
        let cross = e1.cross(&e2);
        let mag = cross.magnitude();
        let max_edge = e1.magnitude().max(e2.magnitude()).max(e3.magnitude());
        if !mag.is_finite() || mag <= 1e-15 * max_edge * max_edge {
            return None;
        }
        let normal = cross.scale(1.0 / mag);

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

    fn furthest_point(&self, vertices: &[Vertex]) -> Option<(usize, f64)> {
        // Use cached furthest point if available
        if let Some(idx) = self.furthest_point {
            return Some((idx, self.furthest_distance));
        }
        // Fallback to linear search if no cached value
        let mut max_distance = 0.0;
        let mut max_idx = None;

        for &idx in &self.outside_points {
            let distance = self.signed_distance(&vertices[idx]);
            if distance > max_distance {
                max_distance = distance;
                max_idx = Some(idx);
            }
        }

        max_idx.map(|idx| (idx, max_distance))
    }

    fn to_face(&self) -> Face {
        Face::new(self.vertices[0], self.vertices[1], self.vertices[2])
    }
}

/// Edge representation for horizon computation
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Edge {
    v0: usize,
    v1: usize,
}

impl Edge {
    #[inline]
    fn new(v0: usize, v1: usize) -> Self {
        // Normalize edge orientation for consistent hashing
        if v0 < v1 {
            Self { v0, v1 }
        } else {
            Self { v0: v1, v1: v0 }
        }
    }

    /// Create with explicit orientation (don't normalize)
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
    edge_to_face: HashMap<Edge, usize>,
    horizon_edges: Vec<Edge>,
}

impl ScratchBuffers {
    fn new() -> Self {
        Self {
            visible_face_indices: Vec::with_capacity(64),
            orphaned_points: Vec::with_capacity(256),
            new_faces: Vec::with_capacity(64),
            edge_to_face: HashMap::with_capacity(128),
            horizon_edges: Vec::with_capacity(64),
        }
    }

    fn clear(&mut self) {
        self.visible_face_indices.clear();
        self.orphaned_points.clear();
        self.new_faces.clear();
        self.edge_to_face.clear();
        self.horizon_edges.clear();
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

    // Compute scale-aware epsilon for this input
    let relative_eps = compute_relative_epsilon(vertices);

    // Deduplicate points to handle duplicates
    let unique_vertices = deduplicate_vertices(vertices, relative_eps);

    if unique_vertices.len() < 4 {
        return Err(ConvexHullError::InsufficientVertices);
    }

    // Find initial simplex (tetrahedron)
    let initial_simplex = find_initial_simplex(&unique_vertices, relative_eps)?;

    // Compute the centroid of the initial simplex - guaranteed to be inside the hull
    let simplex_centroid = Vertex {
        x: (unique_vertices[initial_simplex[0]].x
            + unique_vertices[initial_simplex[1]].x
            + unique_vertices[initial_simplex[2]].x
            + unique_vertices[initial_simplex[3]].x)
            / 4.0,
        y: (unique_vertices[initial_simplex[0]].y
            + unique_vertices[initial_simplex[1]].y
            + unique_vertices[initial_simplex[2]].y
            + unique_vertices[initial_simplex[3]].y)
            / 4.0,
        z: (unique_vertices[initial_simplex[0]].z
            + unique_vertices[initial_simplex[1]].z
            + unique_vertices[initial_simplex[2]].z
            + unique_vertices[initial_simplex[3]].z)
            / 4.0,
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

    // Active face count (faces not marked as deleted)
    let mut active_face_count = hull_faces.len();
    let _total_faces = active_face_count;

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

        // Adaptive compaction: trigger when deleted face ratio exceeds threshold
        let deleted_count = hull_faces.iter().filter(|f| f.deleted).count();
        let deleted_ratio = deleted_count as f64 / hull_faces.len() as f64;

        if deleted_ratio > 0.3 || (iterations % 500 == 0 && deleted_count > 0) {
            compact_faces(&mut hull_faces);
            active_face_count = hull_faces.len();

            let total_outside_points: usize = hull_faces
                .iter()
                .filter(|f| !f.deleted)
                .map(|f| f.outside_points.len())
                .sum();
            log::debug!(
                "Iteration {}: {} faces, {} outside points remaining",
                iterations,
                active_face_count,
                total_outside_points
            );
        }

        // Find face with furthest outside point
        // NOTE: outside-point indices address `unique_vertices` (post-dedup),
        // so the distance lookup must use `unique_vertices`, not the
        // pre-dedup `vertices` slice.
        let (face_idx, point_idx, _) =
            match find_face_with_furthest_point(&hull_faces, &unique_vertices) {
                Some(result) => result,
                None => break, // No more outside points
            };

        let point = unique_vertices[point_idx];

        // Clear scratch buffers
        scratch.clear();

        // Find all visible faces (can be parallelized for large face counts)
        if hull_faces.len() >= PARALLEL_THRESHOLD {
            find_visible_faces_parallel(&hull_faces, &point, &mut scratch.visible_face_indices);
        } else {
            for (i, face) in hull_faces.iter().enumerate() {
                if !face.deleted && face.is_visible_from(&point) {
                    scratch.visible_face_indices.push(i);
                }
            }
        }

        if scratch.visible_face_indices.is_empty() {
            // Shouldn't happen, but handle gracefully: remove the point and
            // clear the cached furthest_point so the loop cannot spin forever.
            let face = &mut hull_faces[face_idx];
            face.outside_points.retain(|&p| p != point_idx);
            if face.furthest_point == Some(point_idx) {
                face.furthest_point = None;
                face.furthest_distance = 0.0;
            }
            continue;
        }

        // Expand the visible set into a convex topological disk whose horizon
        // is a single simple closed cycle and whose cone faces are all valid,
        // outward-oriented, and convex against adjacent kept faces.
        let built_valid_cone = refine_visible_and_build_cone_faces(
            &hull_faces,
            active_face_count,
            face_idx,
            point_idx,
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
            if face.furthest_point == Some(point_idx) {
                face.furthest_point = None;
                face.furthest_distance = 0.0;
            }
            continue;
        }

        // Collect orphaned points from visible faces
        for &face_idx in &scratch.visible_face_indices {
            scratch
                .orphaned_points
                .extend(hull_faces[face_idx].outside_points.iter().copied());
        }
        scratch.orphaned_points.retain(|&p| p != point_idx);

        // Mark visible faces as deleted (O(1) per face instead of O(n) removal)
        for &face_idx in &scratch.visible_face_indices {
            hull_faces[face_idx].deleted = true;
            hull_faces[face_idx].outside_points.clear(); // Free memory
            active_face_count -= 1;
        }

        // Reassign orphaned points to new faces first, then existing faces
        for &orphan_idx in &scratch.orphaned_points {
            let orphan = &unique_vertices[orphan_idx];
            let mut assigned = false;

            // Try new faces first (most likely)
            for face in &mut scratch.new_faces {
                if face.is_visible_from(orphan) {
                    let distance = face.signed_distance(orphan);
                    face.assign_point(orphan_idx, distance);
                    assigned = true;
                    break;
                }
            }

            // If not assigned, try existing non-deleted faces
            if !assigned {
                for face in hull_faces.iter_mut().filter(|f| !f.deleted) {
                    if face.is_visible_from(orphan) {
                        let distance = face.signed_distance(orphan);
                        face.assign_point(orphan_idx, distance);
                        break;
                    }
                }
            }
        }

        // Add new faces to hull
        active_face_count += scratch.new_faces.len();
        hull_faces.append(&mut scratch.new_faces);
    }

    // Final compaction - remove all deleted faces
    compact_faces(&mut hull_faces);

    // Convert to final format
    let faces: Vec<Face> = hull_faces.iter().map(|f| f.to_face()).collect();

    Ok(ConvexHull3D::new(unique_vertices, faces))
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

/// Find visible faces in parallel
fn find_visible_faces_parallel(hull_faces: &[HullFace], point: &Vertex, result: &mut Vec<usize>) {
    let visible: Vec<usize> = hull_faces
        .par_iter()
        .enumerate()
        .filter_map(|(i, face)| {
            if !face.deleted && face.is_visible_from(point) {
                Some(i)
            } else {
                None
            }
        })
        .collect();

    result.extend(visible);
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
    if line_mag < epsilon {
        return Err(ConvexHullError::DegenerateConfiguration);
    }
    let line_dir = line_dir.scale(1.0 / line_mag);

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

    // Find the point furthest from the plane formed by v0, v1, v2
    let normal = vertices[v1]
        .sub(&vertices[v0])
        .cross(&vertices[v2].sub(&vertices[v0]));
    let normal_mag = normal.magnitude();
    if normal_mag < epsilon * line_mag {
        return Err(ConvexHullError::DegenerateConfiguration);
    }
    let normal = normal.scale(1.0 / normal_mag);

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
        x: (vertices[v0].x + vertices[v1].x + vertices[v2].x + vertices[v3].x) / 4.0,
        y: (vertices[v0].y + vertices[v1].y + vertices[v2].y + vertices[v3].y) / 4.0,
        z: (vertices[v0].z + vertices[v1].z + vertices[v2].z + vertices[v3].z) / 4.0,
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

/// Find the face with the furthest outside point
fn find_face_with_furthest_point(
    hull_faces: &[HullFace],
    vertices: &[Vertex],
) -> Option<(usize, usize, f64)> {
    let mut max_distance = 0.0;
    let mut result = None;

    for (face_idx, face) in hull_faces.iter().enumerate() {
        if face.deleted {
            continue;
        }

        if let Some((point_idx, distance)) = face.furthest_point(vertices)
            && distance > max_distance
        {
            max_distance = distance;
            result = Some((face_idx, point_idx, distance));
        }
    }

    result
}

/// Expand `scratch.visible_face_indices` until the visible patch is a single
/// connected topological disk whose horizon is a simple closed cycle and every
/// horizon edge forms a valid, outward-oriented, convex cone face to `point_idx`.
///
/// Populates `scratch.new_faces` and returns `true` on success, or returns
/// `false` if expansion would consume the entire hull (indicating `point_idx`
/// is degenerate/coplanar and should be discarded without modifying the mesh).
#[allow(clippy::too_many_arguments)]
fn refine_visible_and_build_cone_faces(
    hull_faces: &[HullFace],
    active_face_count: usize,
    seed_face_idx: usize,
    point_idx: usize,
    vertices: &[Vertex],
    simplex_centroid: &Vertex,
    relative_eps: f64,
    scratch: &mut ScratchBuffers,
) -> bool {
    let point = vertices[point_idx];
    let mut visible_flags = vec![false; hull_faces.len()];
    for &fi in &scratch.visible_face_indices {
        visible_flags[fi] = true;
    }
    if !visible_flags[seed_face_idx] {
        visible_flags[seed_face_idx] = true;
        scratch.visible_face_indices.push(seed_face_idx);
    }

    let mut horizon_rev: HashMap<(usize, usize), usize> = HashMap::new();
    let mut adj_faces: Vec<Option<(usize, usize)>> = Vec::new();
    let mut to_absorb: Vec<usize> = Vec::new();

    for _ in 0..active_face_count {
        if scratch.visible_face_indices.len() >= active_face_count {
            return false;
        }

        find_horizon_optimized(
            hull_faces,
            &scratch.visible_face_indices,
            &mut scratch.edge_to_face,
            &mut scratch.horizon_edges,
        );
        if scratch.horizon_edges.len() < 3 {
            return false;
        }

        // Map each reverse directed horizon edge (v1, v0) -> horizon index so
        // one linear pass over non-visible active faces finds all twins.
        horizon_rev.clear();
        for (h_idx, e) in scratch.horizon_edges.iter().enumerate() {
            horizon_rev.insert((e.v1, e.v0), h_idx);
        }
        adj_faces.clear();
        adj_faces.resize(scratch.horizon_edges.len(), None);
        for (fi, face) in hull_faces.iter().enumerate() {
            if face.deleted || visible_flags[fi] {
                continue;
            }
            let [a, b, c] = face.vertices;
            for (u, v, w) in [(a, b, c), (b, c, a), (c, a, b)] {
                if let Some(&h_idx) = horizon_rev.get(&(u, v)) {
                    adj_faces[h_idx] = Some((fi, w));
                }
            }
        }

        // Test every horizon edge for convexity, outward orientation, and non-degeneracy.
        to_absorb.clear();
        scratch.new_faces.clear();
        for (h_idx, e) in scratch.horizon_edges.iter().enumerate() {
            let Some((adj_fi, opposite_v)) = adj_faces[h_idx] else {
                return false;
            };
            let valid_cone = (hull_faces[adj_fi].signed_distance(&point) < 0.0)
                .then(|| HullFace::new(e.v0, e.v1, point_idx, vertices, relative_eps))
                .flatten()
                .filter(|cone| {
                    let to_interior = simplex_centroid.sub(&vertices[e.v0]);
                    cone.normal.dot(&to_interior) < 0.0
                        && cone.signed_distance(&vertices[opposite_v]) <= relative_eps
                });
            if let Some(cone) = valid_cone {
                scratch.new_faces.push(cone);
            } else {
                to_absorb.push(adj_fi);
            }
        }

        if !to_absorb.is_empty() {
            for &fi in &to_absorb {
                if !visible_flags[fi] {
                    visible_flags[fi] = true;
                    scratch.visible_face_indices.push(fi);
                }
            }
            continue;
        }

        // Check topological manifoldness: horizon must be a single simple closed cycle.
        let mut out_next: HashMap<usize, Vec<usize>> =
            HashMap::with_capacity(scratch.horizon_edges.len());
        for (h_idx, e) in scratch.horizon_edges.iter().enumerate() {
            out_next.entry(e.v0).or_default().push(h_idx);
        }

        let pinch_v = out_next
            .iter()
            .find(|(_, list)| list.len() > 1)
            .map(|(&v, _)| v);

        if pinch_v.is_none() {
            let mut visited = 0usize;
            let start_v = scratch.horizon_edges[0].v0;
            let mut cur_v = start_v;
            while let Some(next_list) = out_next.get(&cur_v) {
                cur_v = scratch.horizon_edges[next_list[0]].v1;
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
            .filter_map(|(h_idx, _)| adj_faces[h_idx].map(|(fi, _)| fi))
            .filter(|&fi| !visible_flags[fi])
            .max_by(|&a, &b| {
                hull_faces[a]
                    .signed_distance(&point)
                    .total_cmp(&hull_faces[b].signed_distance(&point))
            });
        let Some(adj_fi) = best_adj else {
            return false;
        };
        visible_flags[adj_fi] = true;
        scratch.visible_face_indices.push(adj_fi);
    }

    false
}

/// Find horizon edges with optimized HashMap usage
fn find_horizon_optimized(
    hull_faces: &[HullFace],
    visible_faces: &[usize],
    edge_to_face: &mut HashMap<Edge, usize>,
    horizon: &mut Vec<Edge>,
) {
    edge_to_face.clear();
    horizon.clear();

    // Collect edges from visible faces
    for &face_idx in visible_faces {
        let face = &hull_faces[face_idx];
        let edges = [
            (face.vertices[0], face.vertices[1]),
            (face.vertices[1], face.vertices[2]),
            (face.vertices[2], face.vertices[0]),
        ];

        for (v0, v1) in edges {
            let normalized = Edge::new(v0, v1);
            match edge_to_face.entry(normalized) {
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(face_idx);
                }
                std::collections::hash_map::Entry::Occupied(e) => {
                    // Edge is shared by two visible faces - not a horizon edge
                    e.remove();
                }
            }
        }
    }

    // Remaining edges are horizon edges
    for (&normalized_edge, &face_idx) in edge_to_face.iter() {
        let face = &hull_faces[face_idx];

        // Find the actual oriented edge
        let edges = [
            (face.vertices[0], face.vertices[1]),
            (face.vertices[1], face.vertices[2]),
            (face.vertices[2], face.vertices[0]),
        ];

        for (v0, v1) in edges {
            if Edge::new(v0, v1) == normalized_edge {
                horizon.push(Edge::oriented(v0, v1));
                break;
            }
        }
    }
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
