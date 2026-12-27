//! Delaunay triangulation and Voronoi diagram.
//!
//! Faithful port of [d3-delaunay](https://github.com/d3/d3-delaunay) to Rust,
//! using [delaunator](https://crates.io/crates/delaunator) as the triangulation backend.
//!
//! # Example
//! ```
//! use math_delaunay::Delaunay;
//!
//! let points = vec![(0.0, 0.0), (1.0, 0.0), (0.5, 1.0)];
//! let d = Delaunay::from_points(&points);
//! let v = d.voronoi([0.0, 0.0, 2.0, 2.0]);
//! if let Some(cell) = v.cell_polygon(0) {
//!     println!("Cell 0 has {} vertices", cell.len());
//! }
//! ```
//!
//! # Example: point location and neighbors
//!
//! ```rust
//! use math_delaunay::Delaunay;
//!
//! let points = vec![(0.0, 0.0), (1.0, 0.0), (0.5, 1.0), (0.5, 0.4)];
//! let d = Delaunay::from_points(&points);
//!
//! // `find` returns the index of the site closest to a query point.
//! assert_eq!(d.find(0.48, 0.42, 0), 3);
//! assert_eq!(d.find(0.9, 0.1, 0), 1);
//!
//! // Interior site 3 is Delaunay-adjacent to every corner site.
//! let mut neighbors = d.neighbors(3);
//! neighbors.sort_unstable();
//! assert_eq!(neighbors, vec![0, 1, 2]);
//! ```

mod delaunay;
mod voronoi;

pub use delaunay::{CoordinateError, Delaunay};
pub use voronoi::Voronoi;
