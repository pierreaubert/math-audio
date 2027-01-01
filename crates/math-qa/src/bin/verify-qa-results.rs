//! Require executed comparison records for every validation-manifest case,
//! list manifest test targets by tier, or atomically validate/write goldens.

// Rust guideline compliant 2026-02-21
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    match args.first().and_then(|s| s.to_str()) {
        Some("--list-tier") => {
            let tier = args
                .get(1)
                .and_then(|s| s.to_str())
                .ok_or("usage: verify-qa-results --list-tier <smoke|deep>")?;
            for target in math_qa::manifest_tests_for_tier(tier)? {
                println!("{target}");
            }
            Ok(())
        }
        Some("--write-golden") => {
            let raw_path = args
                .get(1)
                .ok_or("usage: verify-qa-results --write-golden <raw-stdout> <dest-json>")?;
            let dest_path = args
                .get(2)
                .ok_or("usage: verify-qa-results --write-golden <raw-stdout> <dest-json>")?;
            let stdout = std::fs::read_to_string(raw_path)?;
            let dest = std::path::Path::new(dest_path);
            let expected_case = dest
                .file_name()
                .and_then(std::ffi::OsStr::to_str)
                .map(math_qa::manifest_case_id_for_golden)
                .transpose()?
                .flatten();
            math_qa::write_golden_atomic(&stdout, dest, expected_case.as_deref())?;
            Ok(())
        }
        Some(_) => {
            let path = args
                .first()
                .ok_or("usage: verify-qa-results <test-log>")?;
            let log = std::fs::read_to_string(path)?;
            let count = math_qa::verify_result_records(
                &log,
                include_str!("../../validation-manifest.toml"),
            )?;
            println!("Verified {count} executed comparisons against the validation manifest");
            Ok(())
        }
        None => Err(
            "usage: verify-qa-results <test-log> | --list-tier <smoke|deep> | --write-golden <raw-stdout> <dest-json>"
                .into(),
        ),
    }
}
