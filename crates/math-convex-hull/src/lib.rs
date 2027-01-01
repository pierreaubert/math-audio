//! 3D Convex Hull and Computational Geometry Library
//!
//! This library implements the Quickhull algorithm for computing convex hulls
//! in 3D space.
//!
//! Based on the C implementation by Leo McCormack and the MATLAB Computational
//! Geometry Toolbox.
//!
//! # 3D Convex Hull Example
//! ```
//! use math_convex_hull::{ConvexHull3D, Vertex};
//!
//! let vertices = vec![
//!     Vertex::new(0.0, 0.0, 0.0),
//!     Vertex::new(1.0, 0.0, 0.0),
//!     Vertex::new(0.0, 1.0, 0.0),
//!     Vertex::new(0.0, 0.0, 1.0),
//! ];
//!
//! let hull = ConvexHull3D::build(&vertices).unwrap();
//! println!("Number of faces: {}", hull.num_faces());
//! assert_eq!(hull.num_faces(), 4);
//! assert_eq!(hull.num_vertices(), 4);
//! // Unit right tetrahedron: volume 1/6, surface area 3 + sqrt(3).
//! assert!((hull.volume() - 1.0 / 6.0).abs() < 1e-12);
//! assert!((hull.surface_area() - (1.5 + 3.0f64.sqrt() / 2.0)).abs() < 1e-12);
//! ```

mod export;
mod geometry;
mod quickhull;
mod types;

// Make testdata publicly available for tests
pub mod testdata;

// 3D types and functions
pub use export::{export_html, export_obj};
pub use types::{ConvexHull3D, Face, Vertex};

/// Error types for convex hull operations
#[derive(Debug, thiserror::Error)]
pub enum ConvexHullError {
    #[error("Not enough vertices to form a hull (minimum 4 required)")]
    InsufficientVertices,

    #[error("Vertex {index} has a non-finite coordinate")]
    NonFiniteVertex { index: usize },

    #[error("Vertices are coplanar or collinear")]
    DegenerateConfiguration,

    #[error("Maximum iterations exceeded")]
    MaxIterationsExceeded,

    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),

    #[error("Invalid face: {0}")]
    InvalidFace(String),
}

pub type Result<T> = std::result::Result<T, ConvexHullError>;

/// Numerical tolerance for floating-point comparisons
/// Used throughout the library for:
/// - Distance calculations
/// - Determinant checks
/// - Degeneracy detection
pub(crate) const EPSILON: f64 = 1e-10;

/// Compute a distance tolerance from the extent of the input.
pub(crate) fn compute_relative_epsilon(vertices: &[Vertex]) -> f64 {
    let Some(first) = vertices.first() else {
        return EPSILON;
    };
    let mut min = *first;
    let mut max = *first;
    for v in &vertices[1..] {
        min.x = min.x.min(v.x);
        min.y = min.y.min(v.y);
        min.z = min.z.min(v.z);
        max.x = max.x.max(v.x);
        max.y = max.y.max(v.y);
        max.z = max.z.max(v.z);
    }
    // Half-scaled extents prevent overflow even across [-f64::MAX, +f64::MAX].
    let hx = 0.5 * max.x - 0.5 * min.x;
    let hy = 0.5 * max.y - 0.5 * min.y;
    let hz = 0.5 * max.z - 0.5 * min.z;
    let half_extent = hx.max(hy).max(hz);
    (half_extent * (2.0 * EPSILON)).max(f64::MIN_POSITIVE)
}

#[derive(Default)]
struct GridHasher(u64);

impl std::hash::Hasher for GridHasher {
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
    fn write_i64(&mut self, i: i64) {
        self.0 = self.0.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (i as u64);
    }
}

/// Deduplicate vertices in expected O(n) time, keeping the first occurrence
/// of each unique point within relative distance `EPSILON` of the bounding-box
/// extent. Coordinates are normalized by half-extent before squaring so extreme
/// scales (`<= 1e-145` or `>= 1e164`) never underflow or overflow.
pub(crate) fn deduplicate_vertices(vertices: &[Vertex], _epsilon: f64) -> Vec<Vertex> {
    let Some(first) = vertices.first() else {
        return Vec::new();
    };

    let mut min = *first;
    let mut max = *first;
    for v in &vertices[1..] {
        min.x = min.x.min(v.x);
        min.y = min.y.min(v.y);
        min.z = min.z.min(v.z);
        max.x = max.x.max(v.x);
        max.y = max.y.max(v.y);
        max.z = max.z.max(v.z);
    }

    let hx = 0.5 * max.x - 0.5 * min.x;
    let hy = 0.5 * max.y - 0.5 * min.y;
    let hz = 0.5 * max.z - 0.5 * min.z;
    let half_extent = hx.max(hy).max(hz);
    if half_extent == 0.0 || !half_extent.is_finite() {
        return vec![*first];
    }

    // Normalized coordinates lie in [0, 1]^3; fixed normalized tolerance
    // EPSILON = 1e-10 gives norm_eps_sq = 1e-20, immune to underflow/overflow.
    let norm_eps = EPSILON;
    let norm_eps_sq = norm_eps * norm_eps;
    let inv_norm_eps = 1.0 / norm_eps;

    let mut unique_points: Vec<Vertex> = Vec::with_capacity(vertices.len());
    let mut unique_norm: Vec<[f64; 3]> = Vec::with_capacity(vertices.len());
    let mut grid: std::collections::HashMap<
        (i64, i64, i64),
        Vec<usize>,
        std::hash::BuildHasherDefault<GridHasher>,
    > = std::collections::HashMap::with_capacity_and_hasher(
        vertices.len(),
        std::hash::BuildHasherDefault::default(),
    );

    let half_min_x = 0.5 * min.x;
    let half_min_y = 0.5 * min.y;
    let half_min_z = 0.5 * min.z;

    for point in vertices {
        let ux = (0.5 * point.x - half_min_x) / half_extent;
        let uy = (0.5 * point.y - half_min_y) / half_extent;
        let uz = (0.5 * point.z - half_min_z) / half_extent;

        let cx = (ux * inv_norm_eps).floor() as i64;
        let cy = (uy * inv_norm_eps).floor() as i64;
        let cz = (uz * inv_norm_eps).floor() as i64;

        let mut is_duplicate = false;
        'probe: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &idx in bucket {
                            if let Some(&[ex, ey, ez]) = unique_norm.get(idx) {
                                let ddx = ux - ex;
                                let ddy = uy - ey;
                                let ddz = uz - ez;
                                if ddx * ddx + ddy * ddy + ddz * ddz < norm_eps_sq {
                                    is_duplicate = true;
                                    break 'probe;
                                }
                            }
                        }
                    }
                }
            }
        }

        if !is_duplicate {
            let new_idx = unique_points.len();
            unique_points.push(*point);
            unique_norm.push([ux, uy, uz]);
            grid.entry((cx, cy, cz)).or_default().push(new_idx);
        }
    }

    unique_points
}
