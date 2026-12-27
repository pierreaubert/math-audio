//! Print a summary of the registered benchmark-function catalog.
//!
//! Run with:
//! ```shell
//! cargo run --release -p math-test-functions --example catalog_summary
//! ```

use math_audio_test_functions::get_function_metadata;

fn main() {
    let metadata = get_function_metadata();
    let mut names: Vec<&str> = metadata.keys().map(String::as_str).collect();
    names.sort_unstable();

    println!("{} benchmark functions registered", names.len());

    let mut constrained = 0usize;
    let mut with_minima = 0usize;
    for name in &names {
        let entry = &metadata[*name];
        if !entry.inequality_constraints.is_empty() || !entry.equality_constraints.is_empty() {
            constrained += 1;
        }
        if !entry.global_minima.is_empty() {
            with_minima += 1;
        }
        println!(
            "{:<24} dims={:<3} minima={:<2} description: {}",
            name,
            entry.bounds.len(),
            entry.global_minima.len(),
            entry.description.lines().next().unwrap_or("")
        );
    }
    println!();
    println!("{constrained} constrained, {with_minima} with known global minima");
}
