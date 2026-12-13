use ndarray::{Array1, Array2};
use rayon::prelude::*;
use std::sync::Arc;

/// Parallel evaluation configuration
#[derive(Debug, Clone)]
pub struct ParallelConfig {
    /// Enable parallel evaluation
    pub enabled: bool,
    /// Requested worker count for application-owned pool construction.
    ///
    /// Solvers deliberately do not mutate Rayon's process-global pool. Callers
    /// that require an exact worker count must invoke the solver from inside a
    /// [`rayon::ThreadPool::install`] closure built with this value.
    pub num_threads: Option<usize>,
}

impl Default for ParallelConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            num_threads: None, // Use rayon's default (typically num_cpus)
        }
    }
}

/// Evaluate a population in parallel
///
/// # Arguments
/// * `population` - 2D array where each row is an individual
/// * `eval_fn` - Function to evaluate each individual
/// * `config` - Parallel configuration
///
/// # Returns
/// Array of fitness values for each individual
pub fn evaluate_population_parallel<F>(
    population: &Array2<f64>,
    eval_fn: Arc<F>,
    config: &ParallelConfig,
) -> Array1<f64>
where
    F: Fn(&Array1<f64>) -> f64 + Send + Sync,
{
    let npop = population.nrows();

    if !config.enabled || npop < 4 {
        // Sequential evaluation for small populations or when disabled
        let mut energies = Array1::zeros(npop);
        for i in 0..npop {
            let individual = population.row(i).to_owned();
            energies[i] = eval_fn(&individual);
        }
        return energies;
    }

    // Always use global thread pool (configured once in solver)
    let results = (0..npop)
        .into_par_iter()
        .map(|i| {
            let individual = population.row(i).to_owned();
            eval_fn(&individual)
        })
        .collect::<Vec<f64>>();

    Array1::from_vec(results)
}

/// Evaluate trials in parallel for differential evolution
///
/// This function evaluates multiple trial vectors in parallel, which is useful
/// during the main DE loop where we generate and evaluate one trial per individual.
///
/// # Arguments
/// * `trials` - Vector of trial vectors to evaluate
/// * `eval_fn` - Function to evaluate each trial
/// * `config` - Parallel configuration
///
/// # Returns
/// Vector of fitness values for each trial
pub fn evaluate_trials_parallel<F>(
    trials: &[Array1<f64>],
    eval_fn: Arc<F>,
    config: &ParallelConfig,
) -> Vec<f64>
where
    F: Fn(&Array1<f64>) -> f64 + Send + Sync,
{
    if !config.enabled || trials.len() < 4 {
        // Sequential evaluation for small batches or when disabled
        return trials.iter().map(|trial| eval_fn(trial)).collect();
    }

    // Always use global thread pool (configured once in solver)
    trials.par_iter().map(|trial| eval_fn(trial)).collect()
}

/// Evaluate rows of a 2-D population in parallel.
///
/// This avoids constructing a `Vec<Array1<f64>>` when the trials are already
/// stored as rows of an `Array2`.
pub fn evaluate_rows_parallel<F>(
    rows: &Array2<f64>,
    eval_fn: Arc<F>,
    config: &ParallelConfig,
) -> Vec<f64>
where
    F: Fn(&Array1<f64>) -> f64 + Send + Sync,
{
    let npop = rows.nrows();
    if !config.enabled || npop < 4 {
        return (0..npop)
            .map(|i| {
                let individual = rows.row(i).to_owned();
                eval_fn(&individual)
            })
            .collect();
    }

    (0..npop)
        .into_par_iter()
        .map(|i| {
            let individual = rows.row(i).to_owned();
            eval_fn(&individual)
        })
        .collect()
}

/// Slice-based variant of [`evaluate_population_parallel`] used by the DE hot
/// path.  The evaluator receives a contiguous row slice instead of an owned
/// `Array1`, avoiding a per-row heap allocation.
pub(crate) fn evaluate_population_parallel_slice<F>(
    population: &Array2<f64>,
    eval_fn: Arc<F>,
    config: &ParallelConfig,
) -> Array1<f64>
where
    F: Fn(&[f64]) -> f64 + Send + Sync,
{
    let npop = population.nrows();
    let dim = population.ncols();

    if !config.enabled || npop < 4 {
        let mut energies = Array1::zeros(npop);
        for i in 0..npop {
            let row = population.row(i);
            energies[i] = match row.as_slice() {
                Some(individual) => eval_fn(individual),
                None => {
                    let owned = row.to_owned();
                    let individual = owned.as_slice().expect("owned row is contiguous");
                    eval_fn(individual)
                }
            };
        }
        return energies;
    }

    // Parallel path: split the population rows and the output buffer into
    // disjoint chunks and hand each chunk to one scoped thread. Scoped
    // threads move an exclusive `&mut` output chunk plus a shared input
    // chunk into each task, and the scope joins every thread before the
    // results are read, so there are no raw pointers, no aliased mutable
    // slices, and no retained borrows. This also avoids the rayon /
    // crossbeam-epoch work-stealing path, which Miri flags with a
    // stacked-borrow violation inside crossbeam-epoch itself
    // (`internal.rs` retag during `Stealer::steal`). The output allocation
    // matches the `Vec` the previous parallel `collect` built.
    let mut results = vec![0.0_f64; npop];

    if dim == 0 {
        // Every row is the same empty slice; chunking by zero would panic.
        for result in &mut results {
            *result = eval_fn(&[]);
        }
        return Array1::from_vec(results);
    }

    // At most one worker per row, bounded by the available parallelism.
    // `npop >= 4` here, so the minimum of 1 never divides by zero below.
    let workers = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(npop);
    let rows_per_worker = npop.div_ceil(workers.max(1));

    match population.as_slice() {
        Some(flat) => {
            // `as_slice` on a standard-layout array guarantees
            // `flat.len() == npop * dim`; the checked multiplication only
            // restates that invariant so every row chunk holds whole rows.
            let expected_len = npop
                .checked_mul(dim)
                .expect("population extent overflowed usize");
            assert_eq!(
                flat.len(),
                expected_len,
                "contiguous population length mismatch: got {} elements, expected {npop} * {dim}",
                flat.len()
            );
            // Both chunk sizes are multiples of `dim`, so the final
            // short chunk still contains only whole rows.
            let flat_chunk_len = rows_per_worker * dim;
            std::thread::scope(|scope| {
                for (rows, out) in flat
                    .chunks(flat_chunk_len)
                    .zip(results.chunks_mut(rows_per_worker))
                {
                    let eval_fn = &eval_fn;
                    scope.spawn(move || {
                        for (row, result) in rows.chunks(dim).zip(out) {
                            *result = eval_fn(row);
                        }
                    });
                }
            });
        }
        None => {
            // Non-standard layout (for example column-major or a sliced
            // view): rows have no contiguous slice, so materialize each
            // row owned inside its worker. Output partitioning is the
            // same disjoint `chunks_mut` split as the contiguous path.
            std::thread::scope(|scope| {
                for (chunk_index, out) in results.chunks_mut(rows_per_worker).enumerate() {
                    let start = chunk_index * rows_per_worker;
                    let eval_fn = &eval_fn;
                    scope.spawn(move || {
                        for (offset, result) in out.iter_mut().enumerate() {
                            let row = population.row(start + offset).to_owned();
                            let individual = row.as_slice().expect("owned row is contiguous");
                            *result = eval_fn(individual);
                        }
                    });
                }
            });
        }
    }

    Array1::from_vec(results)
}

/// Structure to batch evaluate individuals with their indices.
pub struct IndexedEvaluation {
    /// Index of the individual in the population.
    pub index: usize,
    /// The individual's solution vector.
    pub individual: Array1<f64>,
    /// The computed fitness value.
    pub fitness: f64,
}

/// Evaluate population with indices preserved for tracking
pub fn evaluate_population_indexed<F>(
    population: &Array2<f64>,
    eval_fn: Arc<F>,
    config: &ParallelConfig,
) -> Vec<IndexedEvaluation>
where
    F: Fn(&Array1<f64>) -> f64 + Send + Sync,
{
    let npop = population.nrows();

    if !config.enabled || npop < 4 {
        // Sequential evaluation
        let mut results = Vec::with_capacity(npop);
        for i in 0..npop {
            let individual = population.row(i).to_owned();
            let fitness = eval_fn(&individual);
            results.push(IndexedEvaluation {
                index: i,
                individual,
                fitness,
            });
        }
        return results;
    }

    // Parallel evaluation (global thread pool)
    (0..npop)
        .into_par_iter()
        .map(|i| {
            let individual = population.row(i).to_owned();
            let fitness = eval_fn(&individual);
            IndexedEvaluation {
                index: i,
                individual,
                fitness,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parallel_evaluation() {
        // Simple quadratic function
        let eval_fn = Arc::new(|x: &Array1<f64>| -> f64 { x.iter().map(|&xi| xi * xi).sum() });

        // Create a small population
        let mut population = Array2::zeros((10, 3));
        for i in 0..10 {
            for j in 0..3 {
                population[[i, j]] = (i as f64) * 0.1 + (j as f64) * 0.01;
            }
        }

        // Test with parallel enabled
        let config = ParallelConfig {
            enabled: true,
            num_threads: Some(2),
        };
        let energies = evaluate_population_parallel(&population, eval_fn.clone(), &config);

        // Verify results
        assert_eq!(energies.len(), 10);
        for i in 0..10 {
            let expected = population.row(i).iter().map(|&x| x * x).sum::<f64>();
            assert!((energies[i] - expected).abs() < 1e-10);
        }

        // Test with parallel disabled
        let config_seq = ParallelConfig {
            enabled: false,
            num_threads: None,
        };
        let energies_seq = evaluate_population_parallel(&population, eval_fn, &config_seq);

        // Results should be identical
        for i in 0..10 {
            assert_eq!(energies[i], energies_seq[i]);
        }
    }

    fn slice_population(npop: usize, dim: usize) -> Array2<f64> {
        let mut population = Array2::zeros((npop, dim));
        for i in 0..npop {
            for j in 0..dim {
                population[[i, j]] = (i * 10 + j) as f64;
            }
        }
        population
    }

    fn expected_slice_energies(population: &Array2<f64>) -> Vec<f64> {
        (0..population.nrows())
            .map(|i| population.row(i).iter().sum())
            .collect()
    }

    #[test]
    fn test_parallel_slice_evaluation_edges() {
        let eval_fn = Arc::new(|x: &[f64]| x.iter().sum());
        // Edge row counts: empty, single row (sequential threshold),
        // below the parallel threshold, and a non-divisible parallel count.
        for &(npop, dim) in &[(0usize, 3usize), (1, 3), (3, 2), (7, 3), (5, 0), (13, 1)] {
            let population = slice_population(npop, dim);
            let expected = expected_slice_energies(&population);
            for enabled in [true, false] {
                let config = ParallelConfig {
                    enabled,
                    num_threads: None,
                };
                let got = evaluate_population_parallel_slice(&population, eval_fn.clone(), &config);
                assert_eq!(got.len(), npop, "npop={npop} dim={dim} enabled={enabled}");
                assert_eq!(
                    got.as_slice(),
                    Some(expected.as_slice()),
                    "npop={npop} dim={dim} enabled={enabled}"
                );
            }
        }
    }

    #[test]
    fn test_parallel_slice_evaluation_nonstandard_layout() {
        use ndarray::ShapeBuilder;
        // Column-major storage: the array has no single contiguous slice
        // in row order, so evaluation must go through owned rows.
        let mut population =
            Array2::from_shape_vec((7, 3).f(), vec![0.0; 21]).expect("valid shape and length");
        for i in 0..7 {
            for j in 0..3 {
                population[[i, j]] = (i * 10 + j) as f64;
            }
        }
        assert!(population.as_slice().is_none());

        let eval_fn = Arc::new(|x: &[f64]| x.iter().sum());
        for enabled in [true, false] {
            let config = ParallelConfig {
                enabled,
                num_threads: None,
            };
            let got = evaluate_population_parallel_slice(&population, eval_fn.clone(), &config);
            let expected = expected_slice_energies(&population);
            assert_eq!(got.as_slice(), Some(expected.as_slice()));
        }

        // Also test npop < 4 non-standard layout (triggers sequential slice fallback)
        let small = population
            .slice(ndarray::s![0..2, ..])
            .to_owned()
            .reversed_axes();
        let small_f = Array2::from_shape_vec((2, 3).f(), small.iter().copied().collect())
            .expect("valid shape");
        assert!(small_f.as_slice().is_none());
        let got_small = evaluate_population_parallel_slice(
            &small_f,
            eval_fn,
            &ParallelConfig {
                enabled: true,
                num_threads: None,
            },
        );
        assert_eq!(
            got_small.as_slice(),
            Some(expected_slice_energies(&small_f).as_slice())
        );
    }

    #[test]
    fn test_indexed_evaluation() {
        let eval_fn = Arc::new(|x: &Array1<f64>| -> f64 { x.iter().sum() });

        let mut population = Array2::zeros((5, 2));
        for i in 0..5 {
            population[[i, 0]] = i as f64;
            population[[i, 1]] = (i * 2) as f64;
        }

        let config = ParallelConfig::default();
        let results = evaluate_population_indexed(&population, eval_fn, &config);

        assert_eq!(results.len(), 5);
        for result in results {
            let expected = population.row(result.index).sum();
            assert_eq!(result.fitness, expected);
        }
    }
}
