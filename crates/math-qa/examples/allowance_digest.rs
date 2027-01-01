//! Digest the tolerance entries of an in-memory reference payload.

use math_qa::allowance_digest;
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let reference = json!({
        "case": "example",
        "tolerance": 1e-6,
        "limits": {"max_tolerance": 0.01}
    });
    let digest = allowance_digest(&reference)?;
    println!("digest: {digest}");
    assert_eq!(digest.len(), 64);
    assert!(digest.bytes().all(|b| b.is_ascii_hexdigit()));

    let reordered = json!({
        "limits": {"max_tolerance": 0.01},
        "tolerance": 1e-6,
        "case": "example"
    });
    assert_eq!(digest, allowance_digest(&reordered)?);

    let bad = json!({"tolerance": "wide"});
    println!("non-numeric tolerance: {:?}", allowance_digest(&bad));
    assert!(allowance_digest(&bad).is_err());
    Ok(())
}
