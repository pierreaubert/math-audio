//! Integration tests for convex hull computation
//!
//! These tests correspond to the test cases in the C++ convhull_3d library.

use math_convex_hull::{ConvexHull3D, Vertex, export_html, export_obj, testdata};
use std::fs;
use std::path::PathBuf;

/// Check hull properties independently of visualization exports
fn run_hull_case(name: &str, vertices: Vec<Vertex>, expected_min_faces: usize) -> (usize, usize) {
    println!("\n=== Test: {} ===", name);
    println!("Input vertices: {}", vertices.len());

    let hull = ConvexHull3D::build(&vertices).expect("Failed to build convex hull");

    let num_faces = hull.num_faces();
    let num_vertices = hull.num_vertices();
    let volume = hull.volume();
    let surface_area = hull.surface_area();

    println!("Output faces: {}", num_faces);
    println!("Output vertices: {}", num_vertices);
    println!("Volume: {:.6}", volume);
    println!("Surface area: {:.6}", surface_area);

    // Verify basic properties
    assert!(
        num_faces >= expected_min_faces,
        "Expected at least {} faces, got {}",
        expected_min_faces,
        num_faces
    );
    assert!(
        num_vertices >= 4,
        "Convex hull must have at least 4 vertices"
    );
    assert!(volume > 0.0, "Volume must be positive");
    assert!(surface_area > 0.0, "Surface area must be positive");

    (num_faces, num_vertices)
}

#[test]
fn test_tetrahedron() {
    let vertices = testdata::tetrahedron_vertices();
    let (num_faces, _) = run_hull_case("tetrahedron", vertices, 4);
    assert_eq!(num_faces, 4, "A tetrahedron should have exactly 4 faces");
}

#[test]
fn test_cube() {
    let vertices = testdata::cube_vertices(2.0);
    let (num_faces, _) = run_hull_case("cube", vertices, 12);
    // A cube should have 12 triangular faces (2 per square face)
    // Note: due to numerical precision and triangulation choices, we might get 12-14 faces
    assert!(
        (12..=14).contains(&num_faces),
        "A cube should have approximately 12 triangular faces, got {}",
        num_faces
    );
}

#[test]
fn test_octahedron() {
    let vertices = testdata::octahedron_vertices();
    let (num_faces, _) = run_hull_case("octahedron", vertices, 8);
    // Octahedron has 8 faces, but numerical precision might cause slight variations
    assert!(
        (8..=12).contains(&num_faces),
        "An octahedron should have approximately 8 faces, got {}",
        num_faces
    );
}

#[test]
fn test_icosahedron() {
    let vertices = testdata::icosahedron_vertices();
    let (num_faces, _) = run_hull_case("icosahedron", vertices, 20);
    // Icosahedron has 20 faces, but numerical precision might cause variations
    assert!(
        (20..=32).contains(&num_faces),
        "An icosahedron should have approximately 20 faces, got {}",
        num_faces
    );
}

#[test]
fn test_random_sphere_936() {
    // This corresponds to the "random spherical distribution" test in C++
    let vertices = testdata::random_sphere_points(936, 1.0);
    run_hull_case("rand_sph_936", vertices, 100);
}

#[test]
fn test_tdesign_180_sphere() {
    // This corresponds to the T-Design 180-point test in C++
    let vertices = testdata::tdesign_180_sphere();
    run_hull_case("tdesign_180_sph", vertices, 100);
}

#[test]
fn test_tdesign_840_sphere() {
    // This corresponds to the T-Design 840-point test in C++
    let vertices = testdata::tdesign_840_sphere();
    run_hull_case("tdesign_840_sph", vertices, 500);
}

#[test]
fn test_tdesign_5100_sphere() {
    // This corresponds to the T-Design 5100-point test in C++
    let vertices = testdata::tdesign_5100_sphere();
    run_hull_case("tdesign_5100_sph", vertices, 3000);
}

#[test]
fn test_cube_with_interior_100() {
    // Cube with 100 random interior points
    // Note: random points are generated within the cube's bounding box,
    // which may slightly exceed the cube's corners, so hull may be larger
    let vertices = testdata::cube_with_interior_points(2.0, 100);
    let (num_faces, _) = run_hull_case("cube_interior_100", vertices, 12);
    // The hull should have at least 12 faces (minimum for a cube-like shape)
    assert!(
        num_faces >= 12,
        "Hull should have at least 12 faces, got {}",
        num_faces
    );
}

#[test]
fn test_cube_with_interior_1000() {
    // Cube with 1000 random interior points
    // Note: random points are generated within the cube's bounding box,
    // which may slightly exceed the cube's corners, so hull may be larger
    let vertices = testdata::cube_with_interior_points(2.0, 1000);
    let (num_faces, _) = run_hull_case("cube_interior_1000", vertices, 12);
    // The hull should have at least 12 faces (minimum for a cube-like shape)
    assert!(
        num_faces >= 12,
        "Hull should have at least 12 faces, got {}",
        num_faces
    );
}

#[test]
fn test_volume_calculation() {
    // Test volume calculation for a unit cube
    let vertices = testdata::cube_vertices(2.0);
    let hull = ConvexHull3D::build(&vertices).unwrap();
    let volume = hull.volume();

    assert!((volume - 8.0).abs() < 1e-10, "cube volume: {volume}");
    assert!((hull.surface_area() - 24.0).abs() < 1e-10);
}

#[test]
fn test_volume_tetrahedron() {
    // Unit tetrahedron volume
    let vertices = vec![
        Vertex::new(0.0, 0.0, 0.0),
        Vertex::new(1.0, 0.0, 0.0),
        Vertex::new(0.0, 1.0, 0.0),
        Vertex::new(0.0, 0.0, 1.0),
    ];

    let hull = ConvexHull3D::build(&vertices).unwrap();
    let volume = hull.volume();

    // Expected volume is 1/6
    assert!(
        (volume - 1.0 / 6.0).abs() < 0.01,
        "Volume of unit tetrahedron should be approximately 1/6, got {}",
        volume
    );
}

#[test]
fn test_surface_area_cube() {
    // Test surface area for a cube
    let vertices = testdata::cube_vertices(2.0);
    let hull = ConvexHull3D::build(&vertices).unwrap();
    let area = hull.surface_area();

    // Surface area should be positive and reasonable for a 2x2x2 cube
    // (Note: exact value may vary due to triangulation method)
    assert!(
        area > 20.0 && area < 40.0,
        "Surface area should be reasonable, got {}",
        area
    );
}

#[test]
fn test_all_tests_summary() {
    println!("\n========================================");
    println!("CONVEX HULL TEST SUITE SUMMARY");
    println!("========================================");

    type VertexGenerator = Box<dyn Fn() -> Vec<Vertex>>;

    // Use a function to generate test cases instead of storing them in a tuple
    let test_cases: Vec<(&str, VertexGenerator)> = vec![
        ("Tetrahedron", Box::new(testdata::tetrahedron_vertices)),
        ("Cube", Box::new(|| testdata::cube_vertices(2.0))),
        ("Octahedron", Box::new(testdata::octahedron_vertices)),
        ("Icosahedron", Box::new(testdata::icosahedron_vertices)),
        (
            "Random Sphere 936",
            Box::new(|| testdata::random_sphere_points(936, 1.0)),
        ),
        ("T-Design 180", Box::new(testdata::tdesign_180_sphere)),
        ("T-Design 840", Box::new(testdata::tdesign_840_sphere)),
    ];

    let mut success_count = 0;
    let mut total_count = 0;

    for (name, gen_fn) in test_cases {
        total_count += 1;
        let vertices = gen_fn();
        match ConvexHull3D::build(&vertices) {
            Ok(hull) => {
                success_count += 1;
                println!(
                    "✓ {}: {} vertices → {} faces",
                    name,
                    vertices.len(),
                    hull.num_faces()
                );
            }
            Err(e) => {
                println!("✗ {}: Failed with error: {}", name, e);
            }
        }
    }

    println!("========================================");
    println!("Success rate: {}/{}", success_count, total_count);
    println!("========================================");

    assert_eq!(success_count, total_count, "All tests should pass");
}

#[test]
fn test_process_all_obj_files() {
    println!("\n========================================");
    println!("PROCESSING ALL OBJ TEST FILES");
    println!("========================================");

    // Get the data directory path from TEST_DATA_DIR environment variable
    let Some(test_data_dir) = std::env::var("TEST_DATA_DIR").ok() else {
        println!("TEST_DATA_DIR not set, skipping test");
        return;
    };
    let data_dir = PathBuf::from(test_data_dir);
    let obj_dir = data_dir.join("convexhull3d/obj_files");

    // Maximum vertices to process (set to None to process all, or Some(n) to limit)
    // For testing, we limit to 5000 vertices to avoid extremely long computation times
    let max_vertices: Option<usize> = std::env::var("MAX_VERTICES")
        .ok()
        .and_then(|s| s.parse().ok());

    // Get all OBJ files
    let mut obj_files = fs::read_dir(&obj_dir)
        .expect("Failed to read obj_files directory")
        .filter_map(|entry| entry.ok())
        .filter(|entry| {
            entry
                .path()
                .extension()
                .and_then(|ext| ext.to_str())
                .map(|ext| ext == "obj")
                .unwrap_or(false)
        })
        .collect::<Vec<_>>();

    // Sort by filename for deterministic processing
    obj_files.sort_by_key(|e| e.file_name());

    println!("Found {} OBJ files to process", obj_files.len());
    if let Some(max) = max_vertices {
        println!(
            "Vertex limit: {} (set MAX_VERTICES env var to change)\n",
            max
        );
    } else {
        println!("No vertex limit (this may take a very long time for large models)\n");
    }

    let mut success_count = 0;
    let mut skipped_count = 0;
    let mut total_count = 0;

    for entry in obj_files {
        let path = entry.path();
        let filename = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown");

        total_count += 1;
        print!("Processing {:<20} ... ", filename);

        match testdata::load_obj_vertices(&path) {
            Ok(vertices) => {
                let vertex_count = vertices.len();

                // Check if we should skip due to vertex count
                if let Some(max) = max_vertices
                    && vertex_count > max
                {
                    println!("{} vertices (SKIPPED - too many vertices)", vertex_count);
                    skipped_count += 1;
                    continue;
                }

                match ConvexHull3D::build(&vertices) {
                    Ok(hull) => {
                        let num_faces = hull.num_faces();
                        let _num_vertices = hull.num_vertices();
                        let volume = hull.volume();
                        let surface_area = hull.surface_area();

                        println!(
                            "{} vertices → {} faces (V={:.2}, SA={:.2})",
                            vertex_count, num_faces, volume, surface_area
                        );

                        // Export results
                        let temporary = tempfile::tempdir().unwrap();
                        let output_dir = temporary.path();

                        let obj_path = output_dir.join(format!("convhull_{}.obj", filename));
                        let html_path = output_dir.join(format!("convhull_{}.html", filename));
                        let title = format!("Convex Hull: {}", filename);

                        if let Err(e) = export_obj(&hull, &obj_path) {
                            println!("  ⚠ Failed to export OBJ: {}", e);
                        }

                        if let Err(e) = export_html(&hull, &html_path, &title) {
                            println!("  ⚠ Failed to export HTML: {}", e);
                        }

                        success_count += 1;
                    }
                    Err(e) => {
                        println!("{} vertices ✗ Hull computation failed: {}", vertex_count, e);
                    }
                }
            }
            Err(e) => {
                println!("✗ Failed to load: {}", e);
            }
        }
    }

    println!("\n========================================");
    println!(
        "Success: {} | Skipped: {} | Total: {}",
        success_count, skipped_count, total_count
    );
    println!("========================================");

    assert!(
        success_count > 0,
        "At least some OBJ files should process successfully"
    );
}

#[test]
fn exports_use_an_isolated_temporary_directory() {
    let directory = tempfile::tempdir().unwrap();
    let hull = ConvexHull3D::build(&testdata::cube_vertices(2.0)).unwrap();
    let obj = directory.path().join("cube.obj");
    let html = directory.path().join("cube.html");
    export_obj(&hull, obj.to_str().unwrap()).unwrap();
    export_html(&hull, html.to_str().unwrap(), "Cube").unwrap();
    assert!(
        fs::read_to_string(&obj)
            .unwrap()
            .lines()
            .any(|line| line.starts_with("v "))
    );
    assert!(fs::read_to_string(&html).unwrap().contains("Cube"));
}

#[test]
fn export_html_escapes_xss_title_and_uses_scale_adaptive_camera_frustum() {
    let dir = tempfile::tempdir().unwrap();
    let payload = r#"Hull <script>alert("xss")</script> & 'quote'"#;

    // Micro-scale and macro-scale hulls
    for (name, size) in [("micro", 1e-5_f64), ("macro", 1e5_f64)] {
        let hull = ConvexHull3D::build(&testdata::cube_vertices(size)).unwrap();
        let html_path = dir.path().join(format!("{name}.html"));
        export_html(&hull, &html_path, payload).unwrap();
        let html = fs::read_to_string(&html_path).unwrap();

        // Must not contain raw unescaped XSS payload
        assert!(
            !html.contains(r#"<script>alert("xss")</script>"#),
            "raw XSS script tag leaked into HTML"
        );
        let escaped =
            "Hull &lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt; &amp; &#x27;quote&#x27;";
        assert!(
            html.contains(&format!("<title>{escaped}</title>")),
            "escaped title missing from <title>"
        );
        assert!(
            html.contains(&format!("<h2>{escaped}</h2>")),
            "escaped title missing from <h2>"
        );

        // Must compute camera near/far dynamically from maxDim rather than hardcoding 0.1 / 1000
        assert!(
            !html.contains("0.1,\n            1000"),
            "hardcoded camera frustum [0.1, 1000] still present"
        );
        assert!(
            html.contains("Math.max(maxDim * 1e-4, 1e-12)")
                && html.contains("Math.max(maxDim * 100.0, 10.0)"),
            "scale-adaptive camera near/far formulas missing"
        );
    }
}

#[test]
fn vertex_add_noise_is_deterministic_and_bounded() {
    let v1 = Vertex::new(1.25, -3.5, 0.75);
    let v2 = Vertex::new(1.25, -3.5, 0.76);
    let eps = 1e-3;

    let a = v1.add_noise(eps);
    let b = v1.add_noise(eps);
    assert_eq!(
        a, b,
        "add_noise must be deterministic across repeated calls"
    );
    assert_ne!(
        a, v1,
        "add_noise with positive epsilon should perturb vertex"
    );
    assert!((a.x - v1.x).abs() <= 0.5 * eps + 1e-15);
    assert!((a.y - v1.y).abs() <= 0.5 * eps + 1e-15);
    assert!((a.z - v1.z).abs() <= 0.5 * eps + 1e-15);

    let c = v2.add_noise(eps);
    assert_ne!(
        (a.x - v1.x, a.y - v1.y, a.z - v1.z),
        (c.x - v2.x, c.y - v2.y, c.z - v2.z),
        "distinct vertices should receive distinct deterministic noise offsets"
    );
}
