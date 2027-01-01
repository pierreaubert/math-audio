//! Verify in-memory QA_RESULT records against an in-memory manifest.

use math_qa::verify_result_records;
use sha2::{Digest, Sha256};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let digest = hex(Sha256::digest(b"example"));
    let manifest = format!(
        "[[case]]\nid = \"example.v1\"\nmetric = \"max_error\"\nunit = \"ratio\"\nlimit = 1.0\nallowance_sha256 = \"{digest}\"\n"
    );
    let log = format!(
        "QA_RESULT: {{\"case\": \"example.v1\", \"pass\": true, \"metric\": \"max_error\", \"unit\": \"ratio\", \"error\": 0.5, \"tolerance\": 1.0, \"allowance_sha256\": \"{digest}\", \"provenance\": \"checked-in-golden\"}}"
    );
    let count = verify_result_records(&log, &manifest)?;
    println!("verified {count} comparison(s)");
    assert_eq!(count, 1);
    assert!(verify_result_records("", &manifest).is_err());
    Ok(())
}

fn hex(bytes: impl AsRef<[u8]>) -> String {
    bytes.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}
