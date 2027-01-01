use clap::Parser;
use rand::SeedableRng;
use rand::rngs::StdRng;

#[path = "simd_fuzzer/check.rs"]
mod check;
#[path = "simd_fuzzer/fuzz.rs"]
mod fuzz;
#[path = "simd_fuzzer/max.rs"]
mod max;
#[path = "simd_fuzzer/rand_mod.rs"]
mod rand_mod;
#[path = "simd_fuzzer/scalar.rs"]
mod scalar;
#[path = "simd_fuzzer/types.rs"]
mod types;

use fuzz::fuzz_apply_gain;
use fuzz::fuzz_apply_per_channel_gain;
use fuzz::fuzz_blend;
use fuzz::fuzz_chebyshev_basis;
use fuzz::fuzz_complex_mul;
use fuzz::fuzz_complex_mul_add;
use fuzz::fuzz_complex_mul_inplace;
use fuzz::fuzz_compute_covariance;
use fuzz::fuzz_deinterleave_stereo;
use fuzz::fuzz_flush_denormals;
use fuzz::fuzz_flush_denormals_complex;
use fuzz::fuzz_hardclip_static;
use fuzz::fuzz_interleave_stereo;
use fuzz::fuzz_scale_add;
use fuzz::fuzz_scale_add_inplace;
use fuzz::fuzz_softclip_static;
use fuzz::fuzz_window_mul;
use fuzz::fuzz_window_mul_inplace;
use types::Args;
use types::FuzzFn;
use types::FuzzResult;

fn main() {
    let args = Args::parse();

    let seed = args.seed.unwrap_or_else(|| {
        let s = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u64;
        println!("Using random seed: {s} (reproduce with --seed {s})");
        s
    });

    let iterations = args.iterations;

    // Platform info
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        println!("Platform: x86_64 with AVX2");
    } else {
        println!("Platform: x86_64 scalar fallback (no AVX2)");
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    println!("Platform: aarch64 with NEON");
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    println!("Platform: scalar fallback (no SIMD)");

    println!("Running {iterations} iterations per function...\n");

    let all_functions: Vec<(&str, FuzzFn)> = vec![
        ("complex_mul_add", fuzz_complex_mul_add),
        ("complex_mul", fuzz_complex_mul),
        ("complex_mul_inplace", fuzz_complex_mul_inplace),
        ("scale_add", fuzz_scale_add),
        ("scale_add_inplace", fuzz_scale_add_inplace),
        ("blend", fuzz_blend),
        ("window_mul", fuzz_window_mul),
        ("window_mul_inplace", fuzz_window_mul_inplace),
        ("deinterleave_stereo", fuzz_deinterleave_stereo),
        ("interleave_stereo", fuzz_interleave_stereo),
        ("apply_gain", fuzz_apply_gain),
        ("apply_per_channel_gain", fuzz_apply_per_channel_gain),
        ("compute_covariance", fuzz_compute_covariance),
        ("flush_denormals", fuzz_flush_denormals),
        ("flush_denormals_complex", fuzz_flush_denormals_complex),
        ("chebyshev_basis", fuzz_chebyshev_basis),
        ("softclip_static", fuzz_softclip_static),
        ("hardclip_static", fuzz_hardclip_static),
    ];

    let functions: Vec<_> = if let Some(ref filter) = args.function {
        all_functions
            .into_iter()
            .filter(|(name, _)| name.contains(filter.as_str()))
            .collect()
    } else {
        all_functions
    };

    if functions.is_empty() {
        eprintln!("No functions matching filter '{}'", args.function.unwrap());
        eprintln!(
            "Available: complex_mul_add, complex_mul, complex_mul_inplace, scale_add, scale_add_inplace, blend, window_mul, window_mul_inplace, deinterleave_stereo, interleave_stereo, apply_gain, apply_per_channel_gain, compute_covariance, flush_denormals, flush_denormals_complex, chebyshev_basis, softclip_static, hardclip_static"
        );
        std::process::exit(1);
    }

    let mut results = Vec::new();

    for (name, fuzz_fn) in &functions {
        let mut rng = StdRng::seed_from_u64(seed);
        print!("  {name:<30}");
        let failures = fuzz_fn(&mut rng, iterations);
        if failures == 0 {
            println!("PASS ({iterations} iterations)");
        } else {
            println!("FAIL ({failures}/{iterations} failures)");
        }
        results.push(FuzzResult {
            name,
            iterations,
            failures,
        });
    }

    // Summary
    println!();
    let total_failures: usize = results.iter().map(|r| r.failures).sum();
    let total_tests: usize = results.iter().map(|r| r.iterations).sum();

    if total_failures == 0 {
        println!(
            "ALL PASSED: {total_tests} total tests across {} functions",
            results.len()
        );
    } else {
        println!("FAILURES: {total_failures}/{total_tests} tests failed");
        for r in &results {
            if r.failures > 0 {
                println!("  {} : {}/{} failed", r.name, r.failures, r.iterations);
            }
        }
        std::process::exit(1);
    }
}
