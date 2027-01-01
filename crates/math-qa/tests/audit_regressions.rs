//! Reference availability must affect the validation result.

// Rust guideline compliant 2026-02-21
#[test]
fn audit_missing_explicit_engine_is_a_failure() {
    let missing = std::env::temp_dir().join(format!("missing-wolfram-{}", std::process::id()));
    assert!(!missing.exists());
    let result = std::panic::catch_unwind(|| {
        math_qa::run_wolfram_script_with(missing.as_os_str(), "schroeder_t60.wls")
    });
    assert!(
        result.is_err(),
        "an explicitly selected engine cannot silently skip"
    );
}

#[test]
fn audit_missing_golden_is_a_failure() {
    let missing = std::env::temp_dir().join(format!("missing-golden-{}", std::process::id()));
    assert!(!missing.exists());
    let result = std::panic::catch_unwind(|| math_qa::reference_with("absent-case", &missing));
    assert!(
        result.is_err(),
        "a required comparison needs an actual reference"
    );
}

#[test]
fn comparison_record_gate_rejects_missing_duplicate_unknown_and_failed_cases() {
    let manifest = "[[case]]\nid = 'one'\nmetric = 'peak_error'\nunit = 'dB'\nlimit = 0.01\nallowance_sha256 = 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'\n";
    let valid = "QA_RESULT: {\"case\":\"one\",\"pass\":true,\"metric\":\"peak_error\",\"unit\":\"dB\",\"error\":0.0,\"tolerance\":0.01,\"allowance_sha256\":\"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855\",\"provenance\":\"checked-in-golden\"}\n";
    assert_eq!(math_qa::verify_result_records(valid, manifest).unwrap(), 1);
    assert!(math_qa::verify_result_records(valid, &manifest.replace("0.01", "0.02")).is_err());
    for invalid in [
        String::new(),
        valid.repeat(2),
        valid.replace("one", "unknown"),
        valid.replace("true", "false"),
        valid.replace("checked-in-golden", "skipped"),
        valid.replace("0.01", "null"),
        valid.replace("0.01", "0.02"),
        valid.replace("peak_error", "wrong"),
        valid.replace("dB", "ratio"),
        valid.replace("\"metric\":\"peak_error\",", ""),
        valid.replace("0.0,", "null,"),
        "QA_RESULT: invalid\n".into(),
    ] {
        assert!(math_qa::verify_result_records(&invalid, manifest).is_err());
    }
}

#[test]
fn comparison_record_gate_rejects_error_above_tolerance() {
    let manifest = "[[case]]\nid = 'one'\nmetric = 'peak_error'\nunit = 'dB'\nlimit = 0.01\nallowance_sha256 = 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'\n";
    // Self-reported pass with an error far above its own tolerance must not
    // be certified by the record gate.
    let exceeding = "QA_RESULT: {\"case\":\"one\",\"pass\":true,\"metric\":\"peak_error\",\"unit\":\"dB\",\"error\":999.0,\"tolerance\":0.01,\"allowance_sha256\":\"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855\",\"provenance\":\"checked-in-golden\"}\n";
    assert!(math_qa::verify_result_records(exceeding, manifest).is_err());
    let at_tolerance = "QA_RESULT: {\"case\":\"one\",\"pass\":true,\"metric\":\"peak_error\",\"unit\":\"dB\",\"error\":0.01,\"tolerance\":0.01,\"allowance_sha256\":\"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855\",\"provenance\":\"live-engine\"}\n";
    assert_eq!(
        math_qa::verify_result_records(at_tolerance, manifest).unwrap(),
        1
    );
}

#[test]
fn comparison_record_gate_returns_errors_for_malformed_manifests() {
    for manifest in [
        "",
        "case = 3",
        "case = []",
        "[[case]]\nwrong = 'one'",
        "[[case]]\nid = 'one'\n[[case]]\nid = 'one'",
        "this is not toml",
    ] {
        assert!(math_qa::verify_result_records("", manifest).is_err());
    }
}

#[test]
fn reference_allowance_changes_are_rejected() {
    let reference = serde_json::json!({"entries": [{"tolerance": 0.01}, {"tolerance": 0.02}]});
    let digest = math_qa::allowance_digest(&reference).unwrap();
    let manifest = format!(
        "[[case]]\nid = 'one'\nmetric = 'error'\nunit = 'ratio'\nlimit = 1.0\nallowance_sha256 = '{digest}'\n"
    );
    let record = |value: &serde_json::Value| {
        format!(
            "QA_RESULT: {}",
            serde_json::json!({
                "case": "one", "pass": true, "metric": "error", "unit": "ratio",
                "error": 0.5, "tolerance": 1.0, "allowance_sha256": math_qa::allowance_digest(value).unwrap(),
                "provenance": "checked-in-golden"
            })
        )
    };
    assert!(math_qa::verify_result_records(&record(&reference), &manifest).is_ok());
    let changed = serde_json::json!({"entries": [{"tolerance": 0.02}, {"tolerance": 0.02}]});
    assert!(math_qa::verify_result_records(&record(&changed), &manifest).is_err());
    let missing = serde_json::json!({"entries": [{}, {"tolerance": 0.02}]});
    assert!(math_qa::verify_result_records(&record(&missing), &manifest).is_err());
}

#[test]
fn normalized_records_require_raw_components_and_recompute_the_ratio() {
    let digest = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    let manifest = format!(
        "[[case]]\nid = 'one'\nmetric = 'max_error_over_entry_tolerance'\nunit = 'ratio'\nlimit = 1.0\nallowance_sha256 = '{digest}'\nallowances = {{ angle = 0.1, rms = 0.01 }}\n"
    );
    let record = |error: f64, components: serde_json::Value| {
        format!(
            "QA_RESULT: {}",
            serde_json::json!({
                "case": "one", "pass": true, "metric": "max_error_over_entry_tolerance", "unit": "ratio", "error": error,
                "tolerance": 1.0, "allowance_sha256": digest, "provenance": "checked-in-golden", "components": components
            })
        )
    };
    let raw = serde_json::json!({"angle": 0.05, "rms": 0.001});
    let valid = record(0.5, raw.clone());
    assert!(math_qa::verify_result_records(&valid, &manifest).is_ok());
    assert!(math_qa::verify_result_records(&record(0.05, raw.clone()), &manifest).is_err());
    assert!(
        math_qa::verify_result_records(&valid, &manifest.replace("angle = 0.1", "angle = 1.0"))
            .is_err()
    );
    assert!(
        math_qa::verify_result_records(&record(0.5, serde_json::json!({"angle": 0.05})), &manifest)
            .is_err()
    );
    assert!(
        math_qa::verify_result_records(
            &record(0.5, serde_json::json!({"angle": 0.05, "unknown": 0.001})),
            &manifest
        )
        .is_err()
    );
    assert!(
        math_qa::verify_result_records(
            &record(0.5, serde_json::json!({"angle": -0.05, "rms": 0.001})),
            &manifest
        )
        .is_err()
    );
}

#[test]
fn record_gate_tolerates_one_ulp_roundtrip_while_rejecting_limit_violations() {
    let digest = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

    // 1-ULP decimal round-trip on single-metric tolerance vs manifest limit.
    let single_manifest = format!(
        "[[case]]\nid = 'single'\nmetric = 'peak_error'\nunit = 'dB'\nlimit = 0.01\nallowance_sha256 = '{digest}'\n"
    );
    let tol_plus_1ulp = f64::from_bits(0.01_f64.to_bits() + 1);
    let single_1ulp = format!(
        "QA_RESULT: {}",
        serde_json::json!({
            "case": "single",
            "pass": true,
            "metric": "peak_error",
            "unit": "dB",
            "error": 0.005,
            "tolerance": tol_plus_1ulp,
            "allowance_sha256": digest,
            "provenance": "checked-in-golden"
        })
    );
    assert_eq!(
        math_qa::verify_result_records(&single_1ulp, &single_manifest).unwrap(),
        1,
        "1-ULP round-trip on tolerance vs limit should pass"
    );

    // Genuine error > limit must still be rejected even if within 1e-12 of limit!
    let error_over_limit = format!(
        "QA_RESULT: {}",
        serde_json::json!({
            "case": "single",
            "pass": true,
            "metric": "peak_error",
            "unit": "dB",
            "error": tol_plus_1ulp,
            "tolerance": tol_plus_1ulp,
            "allowance_sha256": digest,
            "provenance": "checked-in-golden"
        })
    );
    assert!(
        math_qa::verify_result_records(&error_over_limit, &single_manifest).is_err(),
        "error strictly exceeding manifest limit must fail closed"
    );

    // 1-ULP decimal round-trip on recomputed normalized ratio vs recorded error.
    let norm_manifest = format!(
        "[[case]]\nid = 'norm'\nmetric = 'max_error_over_entry_tolerance'\nunit = 'ratio'\nlimit = 1.0\nallowance_sha256 = '{digest}'\nallowances = {{ angle = 0.1, rms = 0.01 }}\n"
    );
    let raw = serde_json::json!({"angle": 0.03, "rms": 0.001});
    let expected_ratio = 0.03_f64 / 0.1_f64;
    let ratio_plus_1ulp = f64::from_bits(expected_ratio.to_bits() + 1);
    let norm_1ulp = format!(
        "QA_RESULT: {}",
        serde_json::json!({
            "case": "norm",
            "pass": true,
            "metric": "max_error_over_entry_tolerance",
            "unit": "ratio",
            "error": ratio_plus_1ulp,
            "tolerance": 1.0,
            "allowance_sha256": digest,
            "provenance": "checked-in-golden",
            "components": raw
        })
    );
    assert_eq!(
        math_qa::verify_result_records(&norm_1ulp, &norm_manifest).unwrap(),
        1,
        "1-ULP round-trip on normalized ratio should pass"
    );

    // Macroscopic drift on normalized ratio must still fail.
    let norm_drift = format!(
        "QA_RESULT: {}",
        serde_json::json!({
            "case": "norm",
            "pass": true,
            "metric": "max_error_over_entry_tolerance",
            "unit": "ratio",
            "error": expected_ratio + 1e-6,
            "tolerance": 1.0,
            "allowance_sha256": digest,
            "provenance": "checked-in-golden",
            "components": raw
        })
    );
    assert!(
        math_qa::verify_result_records(&norm_drift, &norm_manifest).is_err(),
        "macroscopic normalized ratio mismatch must fail closed"
    );
}

#[test]
fn verify_qa_results_cli_lists_tiers_and_writes_goldens_atomically() {
    let bin = env!("CARGO_BIN_EXE_verify-qa-results");

    // 1. --list-tier smoke and --list-tier deep
    let smoke_out = std::process::Command::new(bin)
        .args(["--list-tier", "smoke"])
        .output()
        .expect("run verify-qa-results --list-tier smoke");
    assert!(smoke_out.status.success());
    let smoke_list = String::from_utf8_lossy(&smoke_out.stdout);
    assert!(smoke_list.lines().any(|l| l == "wolfram_biquad_response"));

    let deep_out = std::process::Command::new(bin)
        .args(["--list-tier", "deep"])
        .output()
        .expect("run verify-qa-results --list-tier deep");
    assert!(deep_out.status.success());
    let deep_list = String::from_utf8_lossy(&deep_out.stdout);
    assert!(deep_list.lines().any(|l| l == "wolfram_waterfall_spots"));
    assert!(deep_list.lines().any(|l| l == "wolfram_morlet_spots"));

    // 2. --write-golden extracts JSON payload atomically and rejects bad payloads.
    let dir = std::env::temp_dir().join(format!("math-qa-cli-golden-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let raw_file = dir.join("raw.txt");
    let dest_file = dir.join("biquad_response.json");
    std::fs::write(
        &raw_file,
        "banner noise\n{\"case\":\"math-qa.biquad-response.v1\",\"ok\":true}\n\n",
    )
    .expect("write raw");
    let ok = std::process::Command::new(bin)
        .arg("--write-golden")
        .arg(&raw_file)
        .arg(&dest_file)
        .output()
        .expect("run --write-golden");
    assert!(
        ok.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let written: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&dest_file).expect("read dest"))
            .expect("valid json");
    assert_eq!(written["case"], "math-qa.biquad-response.v1");

    // Wrong case id for a known manifest golden must fail closed.
    std::fs::write(&raw_file, "{\"case\":\"wrong.case.v1\"}\n").expect("write bad raw");
    let bad = std::process::Command::new(bin)
        .arg("--write-golden")
        .arg(&raw_file)
        .arg(&dest_file)
        .output()
        .expect("run bad --write-golden");
    assert!(!bad.status.success());

    // No-args usage error must fail closed.
    let no_args = std::process::Command::new(bin)
        .output()
        .expect("run without args");
    assert!(!no_args.status.success());

    // Missing log file fails closed.
    let bad_log = std::process::Command::new(bin)
        .arg(dir.join("missing.log"))
        .output()
        .expect("run with missing log");
    assert!(!bad_log.status.success());

    let _ = std::fs::remove_dir_all(&dir);
}
