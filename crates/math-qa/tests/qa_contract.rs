//! Contract: every manifest case has a `.wls` oracle, a checked-in
//! golden, and a comparison test target, and no orphan `.wls`, `.json`, or
//! `tests/wolfram_*.rs` files exist outside the manifest.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const VALID_OWNERS: &[&str] = &[
    "math-analog",
    "math-autodiff",
    "math-convex-hull",
    "math-delaunay",
    "math-dsp",
    "math-iir-fir",
    "math-optimisation",
    "math-rir",
    "math-test-functions",
];

const VALID_TIERS: &[&str] = &["smoke", "deep"];

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn collect_matching_filenames(
    dir: &Path,
    predicate: impl Fn(&str) -> bool,
) -> std::io::Result<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if predicate(&name) {
            names.insert(name);
        }
    }
    Ok(names)
}

#[test]
fn manifest_cases_are_complete() {
    let text = std::fs::read_to_string(manifest_dir().join("validation-manifest.toml")).unwrap();
    let manifest: toml::Value = toml::from_str(&text).unwrap();
    let cases = manifest["case"].as_array().unwrap();
    assert!(!cases.is_empty(), "manifest lists no cases");

    let mut missing_goldens = Vec::new();
    let mut manifest_scripts = BTreeSet::new();
    let mut manifest_goldens = BTreeSet::new();
    let mut manifest_tests = BTreeSet::new();
    let mut seen_ids = BTreeSet::new();

    for case in cases {
        let id = case["id"].as_str().unwrap();
        assert!(
            seen_ids.insert(id.to_string()),
            "duplicate manifest id {id}"
        );

        let owner = case
            .get("owner")
            .and_then(toml::Value::as_str)
            .unwrap_or_else(|| panic!("{id}: missing owner"));
        assert!(
            VALID_OWNERS.contains(&owner),
            "{id}: unrecognized owner '{owner}'"
        );

        let tier = case
            .get("tier")
            .and_then(toml::Value::as_str)
            .unwrap_or_else(|| panic!("{id}: missing tier"));
        assert!(
            VALID_TIERS.contains(&tier),
            "{id}: invalid tier '{tier}' (expected one of {VALID_TIERS:?})"
        );

        let script_name = case["script"].as_str().unwrap();
        manifest_scripts.insert(script_name.to_string());
        let script = manifest_dir().join("wolfram").join(script_name);
        assert!(
            script.is_file(),
            "{id}: missing oracle {}",
            script.display()
        );

        let test_name = case["test"].as_str().unwrap();
        let test_filename = format!("{test_name}.rs");
        manifest_tests.insert(test_filename.clone());
        let test = manifest_dir().join("tests").join(&test_filename);
        assert!(test.is_file(), "{id}: missing test {}", test.display());

        let golden_name = case["golden"].as_str().unwrap();
        manifest_goldens.insert(golden_name.to_string());
        let golden_path = manifest_dir().join("wolfram/goldens").join(golden_name);
        if !golden_path.is_file() {
            missing_goldens.push(id.to_string());
        } else {
            let raw = std::fs::read_to_string(&golden_path).unwrap_or_else(|e| {
                panic!("{id}: failed reading golden {}: {e}", golden_path.display())
            });
            let golden_json: serde_json::Value = serde_json::from_str(&raw).unwrap_or_else(|e| {
                panic!("{id}: invalid golden JSON {}: {e}", golden_path.display())
            });
            assert_eq!(
                golden_json["case"].as_str(),
                Some(id),
                "{id}: golden 'case' field does not match manifest id"
            );
            let expected_digest = case
                .get("allowance_sha256")
                .and_then(toml::Value::as_str)
                .unwrap_or_else(|| panic!("{id}: missing allowance_sha256"));
            let actual_digest = math_qa::allowance_digest(&golden_json)
                .unwrap_or_else(|e| panic!("{id}: allowance_digest failed: {e}"));
            assert_eq!(
                actual_digest, expected_digest,
                "{id}: checked-in golden allowance_sha256 does not match manifest"
            );
        }

        // Tolerance must be a non-empty recorded claim.
        assert!(
            !case["tolerance"].as_str().unwrap().is_empty(),
            "{id}: missing tolerance"
        );
    }

    assert!(
        missing_goldens.is_empty(),
        "cases without engine-blessed goldens (run `just qa-goldens`): {missing_goldens:?}"
    );

    // Bidirectional bijection: no orphan .wls, .json, or tests/wolfram_*.rs files.
    let disk_scripts = collect_matching_filenames(&manifest_dir().join("wolfram"), |name| {
        name.ends_with(".wls")
    })
    .unwrap();
    let orphan_scripts: Vec<_> = disk_scripts.difference(&manifest_scripts).collect();
    assert!(
        orphan_scripts.is_empty(),
        "orphan wolfram/*.wls scripts not listed in validation-manifest.toml: {orphan_scripts:?}"
    );

    let disk_goldens =
        collect_matching_filenames(&manifest_dir().join("wolfram/goldens"), |name| {
            name.ends_with(".json")
        })
        .unwrap();
    let orphan_goldens: Vec<_> = disk_goldens.difference(&manifest_goldens).collect();
    assert!(
        orphan_goldens.is_empty(),
        "orphan wolfram/goldens/*.json files not listed in validation-manifest.toml: {orphan_goldens:?}"
    );

    let disk_tests = collect_matching_filenames(&manifest_dir().join("tests"), |name| {
        name.starts_with("wolfram_") && name.ends_with(".rs")
    })
    .unwrap();
    let orphan_tests: Vec<_> = disk_tests.difference(&manifest_tests).collect();
    assert!(
        orphan_tests.is_empty(),
        "orphan tests/wolfram_*.rs targets not listed in validation-manifest.toml: {orphan_tests:?}"
    );
}
