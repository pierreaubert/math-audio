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

    /// Compute the magnitude/length without intermediate squaring overflow or underflow.
    pub fn magnitude(&self) -> f64 {
        let m = self.x.abs().max(self.y.abs()).max(self.z.abs());
        if m == 0.0 || !m.is_finite() {
            return m;
        }
        let sx = self.x / m;
        let sy = self.y / m;
        let sz = self.z / m;
        m * (sx * sx + sy * sy + sz * sz).sqrt()
    }

    /// Normalize to unit length
    pub fn normalize(&self) -> Vertex {
        let mag = self.magnitude();
        if mag > EPSILON && mag.is_finite() {
            Vertex {
                x: self.x / mag,
                y: self.y / mag,
                z: self.z / mag,
            }
        } else {
            *self
        }
    }

    /// Normalize to unit length, returning None for zero vector
    pub fn try_normalize(&self) -> Option<Vertex> {
        let mag = self.magnitude();
        if mag > EPSILON && mag.is_finite() {
            Some(Vertex {
                x: self.x / mag,
                y: self.y / mag,
                z: self.z / mag,
            })
        } else {
            None
        }
    }

    /// Distance to another vertex
    pub fn distance(&self, other: &Vertex) -> f64 {
        self.sub(other).magnitude()
    }

    /// Add deterministic bounded noise in `[-epsilon/2, +epsilon/2)` per axis
    /// for numerical stability, derived from a `splitmix64` hash of the vertex
    /// coordinates and `epsilon`.
    pub fn add_noise(&self, epsilon: f64) -> Vertex {
        if epsilon == 0.0 {
            return *self;
        }
        let base_seed = self.x.to_bits().rotate_left(7)
            ^ self.y.to_bits().rotate_left(23)
            ^ self.z.to_bits().rotate_left(41)
            ^ epsilon.to_bits();
        let dx = hash_unit_signed(base_seed ^ 0x9e37_79b9_7f4a_7c15);
        let dy = hash_unit_signed(base_seed ^ 0xbf58_476d_1ce4_e5b9);
        let dz = hash_unit_signed(base_seed ^ 0x94d0_49bb_1331_11eb);
        Vertex {
            x: self.x + epsilon * dx,
            y: self.y + epsilon * dy,
            z: self.z + epsilon * dz,
        }
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn hash_unit_signed(seed: u64) -> f64 {
    let unit = ((splitmix64(seed) >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
    unit - 0.5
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

    /// Compute the normal vector of this face.
    ///
    /// Returns the zero vector if any vertex index is out of bounds or the
    /// triangle is degenerate.
    pub fn normal(&self, vertices: &[Vertex]) -> Vertex {
        let (Some(v0), Some(v1), Some(v2)) = (
            vertices.get(self.v0),
            vertices.get(self.v1),
            vertices.get(self.v2),
        ) else {
            return Vertex::new(0.0, 0.0, 0.0);
        };

        let e1 = v1.sub(v0);
        let e2 = v2.sub(v0);
        let max_edge = e1.magnitude().max(e2.magnitude());
        if !max_edge.is_finite() || max_edge == 0.0 {
            return Vertex::new(0.0, 0.0, 0.0);
        }
        let e1_n = Vertex::new(e1.x / max_edge, e1.y / max_edge, e1.z / max_edge);
        let e2_n = Vertex::new(e2.x / max_edge, e2.y / max_edge, e2.z / max_edge);
        let normal = e1_n.cross(&e2_n);
        let magnitude = normal.magnitude();
        if magnitude > 0.0 && magnitude.is_finite() {
            Vertex::new(
                normal.x / magnitude,
                normal.y / magnitude,
                normal.z / magnitude,
            )
        } else {
            Vertex::new(0.0, 0.0, 0.0)
        }
    }

    /// Compute the centroid of this face.
    ///
    /// Returns the zero vector if any vertex index is out of bounds.
    pub fn centroid(&self, vertices: &[Vertex]) -> Vertex {
        let (Some(v0), Some(v1), Some(v2)) = (
            vertices.get(self.v0),
            vertices.get(self.v1),
            vertices.get(self.v2),
        ) else {
            return Vertex::new(0.0, 0.0, 0.0);
        };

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
    ///
    /// Returns `false` if any vertex index is out of bounds.
    pub fn is_visible_from_with_epsilon(
        &self,
        point: &Vertex,
        vertices: &[Vertex],
        epsilon: f64,
    ) -> bool {
        let Some(v0) = vertices.get(self.v0) else {
            return false;
        };
        if vertices.get(self.v1).is_none() || vertices.get(self.v2).is_none() {
            return false;
        }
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
            let (Some(p0), Some(p1), Some(p2)) = (
                self.vertices.get(face.v0),
                self.vertices.get(face.v1),
                self.vertices.get(face.v2),
            ) else {
                continue;
            };
            let v0 = p0.sub(origin);
            let v1 = p1.sub(origin);
            let v2 = p2.sub(origin);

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
            let (Some(v0), Some(v1), Some(v2)) = (
                self.vertices.get(face.v0),
                self.vertices.get(face.v1),
                self.vertices.get(face.v2),
            ) else {
                continue;
            };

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
        assert_vertex_eq(&Vertex::new(0.0, 3.0, 4.0).normalize(), &unit);

        // Degenerate zero-area face normal returns zero vector
        let col = vec![
            Vertex::new(0.0, 0.0, 0.0),
            Vertex::new(0.0, 0.0, 0.0),
            Vertex::new(0.0, 0.0, 0.0),
        ];
        assert_eq!(Face::new(0, 1, 2).normal(&col), zero);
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
