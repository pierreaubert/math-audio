//! Core data types for 3D convex hull computation

use crate::EPSILON;
use serde::{Deserialize, Serialize};
use std::fmt;

/// A 3D vertex/point
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Vertex {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vertex {
    /// Create a new vertex
    pub fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    /// Create a vertex from spherical coordinates (azimuth, elevation in radians, radius)
    pub fn from_spherical(azimuth: f64, elevation: f64, radius: f64) -> Self {
        let x = radius * elevation.cos() * azimuth.cos();
        let y = radius * elevation.cos() * azimuth.sin();
        let z = radius * elevation.sin();
        Self { x, y, z }
    }

    /// Create a vertex from spherical coordinates in degrees
    pub fn from_spherical_deg(azimuth_deg: f64, elevation_deg: f64, radius: f64) -> Self {
        Self::from_spherical(azimuth_deg.to_radians(), elevation_deg.to_radians(), radius)
    }

    /// Dot product with another vertex
    pub fn dot(&self, other: &Vertex) -> f64 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    /// Cross product with another vertex
    pub fn cross(&self, other: &Vertex) -> Vertex {
        Vertex {
            x: self.y * other.z - self.z * other.y,
            y: self.z * other.x - self.x * other.z,
            z: self.x * other.y - self.y * other.x,
        }
    }

    /// Subtract another vertex
    pub fn sub(&self, other: &Vertex) -> Vertex {
        Vertex {
            x: self.x - other.x,
            y: self.y - other.y,
            z: self.z - other.z,
        }
    }

    /// Add another vertex
    pub fn add(&self, other: &Vertex) -> Vertex {
        Vertex {
            x: self.x + other.x,
            y: self.y + other.y,
            z: self.z + other.z,
        }
    }

    /// Scale by a scalar
    pub fn scale(&self, s: f64) -> Vertex {
        Vertex {
            x: self.x * s,
            y: self.y * s,
            z: self.z * s,
        }
    }

    /// Compute the magnitude/length
    pub fn magnitude(&self) -> f64 {
        (self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }

    /// Normalize to unit length
    pub fn normalize(&self) -> Vertex {
        let mag = self.magnitude();
        if mag > EPSILON {
            self.scale(1.0 / mag)
        } else {
            *self
        }
    }

    /// Normalize to unit length, returning None for zero vector
    pub fn try_normalize(&self) -> Option<Vertex> {
        let mag = self.magnitude();
        if mag > EPSILON {
            Some(self.scale(1.0 / mag))
        } else {
            None
        }
    }

    /// Distance to another vertex
    pub fn distance(&self, other: &Vertex) -> f64 {
        self.sub(other).magnitude()
    }

    /// Add noise for numerical stability
    pub fn add_noise(&self, epsilon: f64) -> Vertex {
        use rand::RngExt;
        let mut rng = rand::rng();
        Vertex {
            x: self.x + epsilon * (rng.random::<f64>() - 0.5),
            y: self.y + epsilon * (rng.random::<f64>() - 0.5),
            z: self.z + epsilon * (rng.random::<f64>() - 0.5),
        }
    }
}

impl fmt::Display for Vertex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({:.6}, {:.6}, {:.6})", self.x, self.y, self.z)
    }
}

/// A face of the convex hull (triangle defined by 3 vertex indices)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Face {
    pub v0: usize,
    pub v1: usize,
    pub v2: usize,
}

impl Face {
    /// Create a new face from three vertex indices
    pub fn new(v0: usize, v1: usize, v2: usize) -> Self {
        Self { v0, v1, v2 }
    }

    /// Get vertex indices as an array
    pub fn indices(&self) -> [usize; 3] {
        [self.v0, self.v1, self.v2]
    }

    /// Check if this face contains a vertex index
    pub fn contains(&self, v: usize) -> bool {
        self.v0 == v || self.v1 == v || self.v2 == v
    }

    /// Compute the normal vector of this face
    pub fn normal(&self, vertices: &[Vertex]) -> Vertex {
        let v0 = &vertices[self.v0];
        let v1 = &vertices[self.v1];
        let v2 = &vertices[self.v2];

        let e1 = v1.sub(v0);
        let e2 = v2.sub(v0);
        let normal = e1.cross(&e2);
        let magnitude = normal.magnitude();
        if magnitude > 0.0 {
            normal.scale(1.0 / magnitude)
        } else {
            normal
        }
    }

    /// Compute the centroid of this face
    pub fn centroid(&self, vertices: &[Vertex]) -> Vertex {
        let v0 = &vertices[self.v0];
        let v1 = &vertices[self.v1];
        let v2 = &vertices[self.v2];

        Vertex {
            x: (v0.x + v1.x + v2.x) / 3.0,
            y: (v0.y + v1.y + v2.y) / 3.0,
            z: (v0.z + v1.z + v2.z) / 3.0,
        }
    }

    /// Check if a point is visible from this face
    ///
    /// Uses a scale-aware relative tolerance derived from `vertices`
    /// (see [`crate::compute_relative_epsilon`]).
    pub fn is_visible_from(&self, point: &Vertex, vertices: &[Vertex]) -> bool {
        self.is_visible_from_with_epsilon(
            point,
            vertices,
            crate::compute_relative_epsilon(vertices),
        )
    }

    /// Check if a point is visible from this face with an explicit tolerance.
    pub fn is_visible_from_with_epsilon(
        &self,
        point: &Vertex,
        vertices: &[Vertex],
        epsilon: f64,
    ) -> bool {
        let v0 = &vertices[self.v0];
        let normal = self.normal(vertices);
        let to_point = point.sub(v0);
        normal.dot(&to_point) > epsilon
    }
}

/// The result of a convex hull computation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConvexHull3D {
    /// Original vertices
    vertices: Vec<Vertex>,
    /// Faces of the convex hull (each face is a triangle)
    faces: Vec<Face>,
}

impl ConvexHull3D {
    /// Create a new convex hull from vertices and faces
    pub(crate) fn new(vertices: Vec<Vertex>, faces: Vec<Face>) -> Self {
        Self { vertices, faces }
    }

    /// Build a convex hull from vertices using the Quickhull algorithm
    pub fn build(vertices: &[Vertex]) -> crate::Result<Self> {
        // Use the 3D-specific quickhull implementation
        crate::quickhull::quickhull_3d(vertices)
    }

    /// Get the vertices
    pub fn vertices(&self) -> &[Vertex] {
        &self.vertices
    }

    /// Get the faces
    pub fn faces(&self) -> &[Face] {
        &self.faces
    }

    /// Get the number of faces
    pub fn num_faces(&self) -> usize {
        self.faces.len()
    }

    /// Get the number of vertices
    pub fn num_vertices(&self) -> usize {
        self.vertices.len()
    }

    /// Compute the volume of the convex hull
    pub fn volume(&self) -> f64 {
        let Some(origin) = self.vertices.first() else {
            return 0.0;
        };
        let mut volume = 0.0;

        for face in &self.faces {
            let v0 = self.vertices[face.v0].sub(origin);
            let v1 = self.vertices[face.v1].sub(origin);
            let v2 = self.vertices[face.v2].sub(origin);

            // A local origin avoids cancellation from large world coordinates.
            let tetrahedron_volume = v0.dot(&v1.cross(&v2)) / 6.0;
            volume += tetrahedron_volume;
        }

        volume.abs()
    }

    /// Compute the surface area of the convex hull
    pub fn surface_area(&self) -> f64 {
        let mut area = 0.0;

        for face in &self.faces {
            let v0 = &self.vertices[face.v0];
            let v1 = &self.vertices[face.v1];
            let v2 = &self.vertices[face.v2];

            let e1 = v1.sub(v0);
            let e2 = v2.sub(v0);
            let cross = e1.cross(&e2);
            area += cross.magnitude() / 2.0;
        }

        area
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: f64 = 1e-12;

    fn assert_vertex_eq(actual: &Vertex, expected: &Vertex) {
        assert!(
            (actual.x - expected.x).abs() < TOL
                && (actual.y - expected.y).abs() < TOL
                && (actual.z - expected.z).abs() < TOL,
            "expected {expected:?}, got {actual:?}"
        );
    }

    #[test]
    fn from_spherical_deg_matches_cardinal_axes() {
        assert_vertex_eq(
            &Vertex::from_spherical_deg(0.0, 0.0, 1.0),
            &Vertex::new(1.0, 0.0, 0.0),
        );
        assert_vertex_eq(
            &Vertex::from_spherical_deg(90.0, 0.0, 2.0),
            &Vertex::new(0.0, 2.0, 0.0),
        );
        assert_vertex_eq(
            &Vertex::from_spherical_deg(0.0, 90.0, 3.0),
            &Vertex::new(0.0, 0.0, 3.0),
        );
    }

    #[test]
    fn normalize_degenerate_and_try_normalize() {
        let zero = Vertex::new(0.0, 0.0, 0.0);
        assert_eq!(zero.normalize(), zero);
        assert_eq!(zero.try_normalize(), None);

        let unit = Vertex::new(0.0, 3.0, 4.0)
            .try_normalize()
            .expect("non-zero vector normalizes");
        assert_vertex_eq(&unit, &Vertex::new(0.0, 0.6, 0.8));
    }

    #[test]
    fn add_noise_stays_within_half_epsilon_per_axis() {
        let base = Vertex::new(1.0, -2.0, 0.5);
        assert_eq!(base.add_noise(0.0), base);

        let noisy = base.add_noise(0.1);
        assert!((noisy.x - base.x).abs() <= 0.05 + TOL);
        assert!((noisy.y - base.y).abs() <= 0.05 + TOL);
        assert!((noisy.z - base.z).abs() <= 0.05 + TOL);
    }

    #[test]
    fn display_formats_fixed_precision_tuple() {
        let vertex = Vertex::new(1.0, -2.5, 0.125);
        assert_eq!(format!("{vertex}"), "(1.000000, -2.500000, 0.125000)");
    }

    #[test]
    fn face_indices_and_contains() {
        let face = Face::new(2, 0, 1);
        assert_eq!(face.indices(), [2, 0, 1]);
        assert!(face.contains(0));
        assert!(face.contains(2));
        assert!(!face.contains(3));
    }

    #[test]
    fn face_centroid_averages_corners() {
        let vertices = vec![
            Vertex::new(0.0, 0.0, 0.0),
            Vertex::new(3.0, 0.0, 0.0),
            Vertex::new(0.0, 3.0, 0.0),
        ];
        let centroid = Face::new(0, 1, 2).centroid(&vertices);
        assert_vertex_eq(&centroid, &Vertex::new(1.0, 1.0, 0.0));
    }

    #[test]
    fn face_visibility_matches_half_space() {
        let vertices = vec![
            Vertex::new(0.0, 0.0, 0.0),
            Vertex::new(1.0, 0.0, 0.0),
            Vertex::new(0.0, 1.0, 0.0),
        ];
        let face = Face::new(0, 1, 2);
        let above = Vertex::new(0.25, 0.25, 1.0);
        let below = Vertex::new(0.25, 0.25, -1.0);

        assert!(face.is_visible_from_with_epsilon(&above, &vertices, 0.0));
        assert!(!face.is_visible_from_with_epsilon(&below, &vertices, 0.0));
        assert!(face.is_visible_from(&above, &vertices));
        assert!(!face.is_visible_from(&below, &vertices));
    }
}
