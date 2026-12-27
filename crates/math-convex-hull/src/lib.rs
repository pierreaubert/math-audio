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
    let extent = (max.x - min.x).max(max.y - min.y).max(max.z - min.z);
    (extent * EPSILON).max(f64::MIN_POSITIVE)
}

/// Deduplicate vertices, keeping the first occurrence of each unique point
pub(crate) fn deduplicate_vertices(vertices: &[Vertex], epsilon: f64) -> Vec<Vertex> {
    let mut unique_points: Vec<Vertex> = Vec::with_capacity(vertices.len());
    let eps_sq = epsilon * epsilon;

    for point in vertices {
        let mut is_duplicate = false;
        for existing in &unique_points {
            let dx = point.x - existing.x;
            let dy = point.y - existing.y;
            let dz = point.z - existing.z;
            if dx * dx + dy * dy + dz * dz < eps_sq {
                is_duplicate = true;
                break;
            }
        }
        if !is_duplicate {
            unique_points.push(*point);
        }
    }

    unique_points
}
