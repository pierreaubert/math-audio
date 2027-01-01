use criterion::{Criterion, criterion_group, criterion_main};
use math_audio_test_functions::function_metadata_registry;
use math_audio_test_functions::functions::{
    ackley, g09_objective, g09_optimum, katsuura, levy, rastrigin, rosenbrock, whitley,
};
use ndarray::Array1;
use std::hint::black_box;

fn bench_rosenbrock(c: &mut Criterion) {
    let x = Array1::from_vec(vec![0.5; 30]);
    c.bench_function("rosenbrock_30d", |b| b.iter(|| rosenbrock(black_box(&x))));
}

fn bench_rastrigin(c: &mut Criterion) {
    let x = Array1::from_vec(vec![0.5; 30]);
    c.bench_function("rastrigin_30d", |b| b.iter(|| rastrigin(black_box(&x))));
}

fn bench_ackley(c: &mut Criterion) {
    let x = Array1::from_vec(vec![0.5; 30]);
    c.bench_function("ackley_30d", |b| b.iter(|| ackley(black_box(&x))));
}

fn bench_levy(c: &mut Criterion) {
    let x = Array1::from_vec(vec![0.5; 30]);
    c.bench_function("levy_30d", |b| b.iter(|| levy(black_box(&x))));
}

fn bench_katsuura(c: &mut Criterion) {
    let x = Array1::from_vec(vec![0.5; 30]);
    c.bench_function("katsuura_30d", |b| b.iter(|| katsuura(black_box(&x))));
}

fn bench_whitley(c: &mut Criterion) {
    let x = Array1::from_vec(vec![0.5; 30]);
    c.bench_function("whitley_30d", |b| b.iter(|| whitley(black_box(&x))));
}

fn bench_g09_objective(c: &mut Criterion) {
    let x = g09_optimum();
    c.bench_function("g09_objective_7d", |b| {
        b.iter(|| g09_objective(black_box(&x)))
    });
}

fn bench_metadata_lookup(c: &mut Criterion) {
    let _ = function_metadata_registry();
    c.bench_function("metadata_lookup_cached", |b| {
        b.iter(|| {
            let reg = function_metadata_registry();
            black_box(reg.get(black_box("rosenbrock")).map(|m| m.arity))
        })
    });
}

criterion_group!(
    benches,
    bench_rosenbrock,
    bench_rastrigin,
    bench_ackley,
    bench_levy,
    bench_katsuura,
    bench_whitley,
    bench_g09_objective,
    bench_metadata_lookup
);
criterion_main!(benches);
