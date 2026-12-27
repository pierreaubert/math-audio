//! Hull of points sampled on a sphere, and the gap to the true sphere volume.
//!
//! Fibonacci-lattice points lie exactly on the sphere, so the hull
//! approximates the sphere from inside: its volume stays below the exact
//! `4/3 * pi * r^3` and approaches it as the sample count grows.
//!
//! Run with:
//! ```shell
//! cargo run --release -p math-convex-hull --example sphere_hull
//! ```

use math_convex_hull::{ConvexHull3D, testdata};

fn main() {
    for n in [20usize, 200, 2_000] {
        let points = testdata::fibonacci_sphere_points(n, 1.0);
        let hull = ConvexHull3D::build(&points).expect("sphere points form a hull");
        let exact = 4.0 / 3.0 * std::f64::consts::PI;
        println!(
            "n={n:>5} hull vertices={:>4} faces={:>5} volume={:.6} (sphere {exact:.6}, {:.2}% of exact)",
            hull.num_vertices(),
            hull.num_faces(),
            hull.volume(),
            100.0 * hull.volume() / exact,
        );
        assert!(hull.volume() <= exact);
    }
}
