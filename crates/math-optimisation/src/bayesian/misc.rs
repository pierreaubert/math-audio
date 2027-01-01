use nalgebra::DMatrix;
use ndarray::Array1;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

pub(super) fn make_rng(seed: Option<u64>) -> StdRng {
    match seed {
        Some(s) => StdRng::seed_from_u64(s),
        None => {
            let mut thread_rng = rand::rng();
            StdRng::from_rng(&mut thread_rng)
        }
    }
}

pub(super) fn is_new_point(
    x_norm: &Array1<f64>,
    existing_norm: &[Array1<f64>],
    pending_original: &[Array1<f64>],
    bounds: &[(f64, f64)],
) -> bool {
    let min_dist2 = 1e-12 / (x_norm.len().max(1) as f64);
    if existing_norm
        .iter()
        .any(|x| squared_distance(x_norm, x) < min_dist2)
    {
        return false;
    }
    !pending_original
        .iter()
        .map(|x| normalize(x, bounds))
        .any(|x| squared_distance(x_norm, &x) < min_dist2)
}

pub(super) fn matern52(
    a: &Array1<f64>,
    b: &Array1<f64>,
    lengthscales: &[f64],
    variance: f64,
) -> f64 {
    let r2: f64 = a
        .iter()
        .zip(b.iter())
        .zip(lengthscales.iter())
        .map(|((&ai, &bi), &ls)| ((ai - bi) / ls.max(1e-6)).powi(2))
        .sum();
    let r = r2.sqrt();
    let sqrt5r = 5.0_f64.sqrt() * r;
    variance * (1.0 + sqrt5r + 5.0 * r * r / 3.0) * (-sqrt5r).exp()
}

pub(super) fn kernel_matrix(
    x: &[Array1<f64>],
    lengthscales: &[f64],
    kernel_variance: f64,
) -> DMatrix<f64> {
    let n = x.len();
    let mut k = DMatrix::zeros(n, n);
    for (i, xi) in x.iter().enumerate() {
        for (j, xj) in x.iter().enumerate().skip(i) {
            let kij = matern52(xi, xj, lengthscales, kernel_variance);
            k[(i, j)] = kij;
            k[(j, i)] = kij;
        }
    }
    k
}

pub(super) fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-x * x).exp();
    sign * y
}

pub(super) fn standard_normal(rng: &mut StdRng) -> f64 {
    let u1 = rng.random::<f64>().clamp(1e-12, 1.0);
    let u2 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

pub(super) fn normalize(x: &Array1<f64>, bounds: &[(f64, f64)]) -> Array1<f64> {
    if bounds.is_empty() {
        return x.clone();
    }
    Array1::from_iter(x.iter().zip(bounds.iter()).map(|(&v, &(lo, hi))| {
        let span = (hi - lo).max(1e-12);
        ((v - lo) / span).clamp(0.0, 1.0)
    }))
}

pub(super) fn denormalize(x: &Array1<f64>, bounds: &[(f64, f64)]) -> Array1<f64> {
    Array1::from_iter(
        x.iter()
            .zip(bounds.iter())
            .map(|(&v, &(lo, hi))| lo + v.clamp(0.0, 1.0) * (hi - lo)),
    )
}

pub(super) fn clip_to_bounds(x: &Array1<f64>, bounds: &[(f64, f64)]) -> Array1<f64> {
    Array1::from_iter(
        x.iter()
            .zip(bounds.iter())
            .map(|(&v, &(lo, hi))| v.clamp(lo, hi)),
    )
}

pub(super) fn random_point(bounds: &[(f64, f64)], rng: &mut StdRng) -> Array1<f64> {
    Array1::from_iter(bounds.iter().map(|&(lo, hi)| {
        if hi <= lo {
            lo
        } else {
            rng.random_range(lo..=hi)
        }
    }))
}

pub(super) fn squared_distance(a: &Array1<f64>, b: &Array1<f64>) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).powi(2)).sum()
}

pub(super) fn dominates(a: &[f64], b: &[f64]) -> bool {
    a.iter().zip(b.iter()).all(|(x, y)| x <= y) && a.iter().zip(b.iter()).any(|(x, y)| x < y)
}

pub(super) fn reference_point(values: &[Vec<f64>]) -> Vec<f64> {
    let m = values.first().map(|v| v.len()).unwrap_or(0);
    let mut ideal = vec![f64::INFINITY; m];
    let mut nadir = vec![f64::NEG_INFINITY; m];
    for v in values {
        for ((lo, hi), &val) in ideal.iter_mut().zip(nadir.iter_mut()).zip(v.iter()) {
            if val.is_finite() {
                *lo = lo.min(val);
                *hi = hi.max(val);
            }
        }
    }
    ideal
        .iter()
        .zip(nadir.iter())
        .map(|(&lo, &hi)| {
            if !lo.is_finite() || !hi.is_finite() {
                1.0
            } else {
                let span = (hi - lo).abs().max(1.0);
                hi + 0.2 * span
            }
        })
        .collect()
}

pub(super) fn dominates_or_equal(a: &[f64], b: &[f64]) -> bool {
    a.iter().zip(b.iter()).all(|(x, y)| x <= y)
}
