use std::process::Command;

#[test]
fn invalid_benchmark_dimensions_are_reported_before_optimization() {
    for (name, dim) in [
        ("rosenbrock", "1"),
        ("beale", "3"),
        ("levi13", "1"),
        ("powell", "5"),
        ("hartman_6d", "2"),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_run-de"))
            .args([
                "--function",
                name,
                "--dim",
                dim,
                "--maxiter",
                "1",
                "--no-parallel",
            ])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2), "{name}: {output:?}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains("dimension"), "{name}: {stderr}");
        assert!(!stderr.contains("panicked"), "{name}: {stderr}");
    }
}

#[test]
fn valid_variable_dimension_reaches_optimizer() {
    let output = Command::new(env!("CARGO_BIN_EXE_run-de"))
        .args([
            "--function",
            "rosenbrock",
            "--dim",
            "3",
            "--maxiter",
            "1",
            "--seed",
            "42",
            "--no-parallel",
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("rosenbrock' (3D)"), "{stdout}");
    assert!(stdout.contains("Optimization completed"), "{stdout}");
}

#[test]
fn constrained_benchmark_warns_that_constraints_are_not_applied() {
    let output = Command::new(env!("CARGO_BIN_EXE_run-de"))
        .args([
            "--function",
            "mishras_bird_objective",
            "--maxiter",
            "1",
            "--seed",
            "42",
            "--no-parallel",
        ])
        .output()
        .unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("constraints are not applied"), "{stderr}");
}

#[test]
fn registered_functions_do_not_panic_for_cli_dimension_overrides() {
    let registry = math_audio_optimisation::function_registry::FunctionRegistry::new();
    for name in registry.list_functions() {
        for dimension in [1, 3, 5] {
            let output = Command::new(env!("CARGO_BIN_EXE_run-de"))
                .args([
                    "--function",
                    &name,
                    "--dim",
                    &dimension.to_string(),
                    "--maxiter",
                    "1",
                    "--population",
                    "5",
                    "--seed",
                    "42",
                    "--no-parallel",
                ])
                .output()
                .unwrap();
            let stderr = String::from_utf8(output.stderr).unwrap();
            let stdout = String::from_utf8(output.stdout).unwrap();
            assert!(
                !stderr.contains("panicked"),
                "{name} ({dimension}D): {stderr}"
            );
            assert!(
                stdout.contains("Optimization completed") || stderr.contains("dimension"),
                "{name} ({dimension}D): {stdout}\n{stderr}"
            );
        }
    }
}
