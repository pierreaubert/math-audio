use super::assign::assign_crowding_distance_for_indices;
use super::assign::assign_rank_and_crowding;
use super::compare::compare_individuals;
use super::compare::compare_solutions;
use super::misc::clamp_to_bounds;
use super::misc::default_reference_partitions;
use super::misc::dominates;
use super::misc::nearest_reference;
use super::misc::normalise_with_intercepts;
use super::misc::polynomial_mutation;
use super::misc::random_in_bounds;
use super::misc::sbx_crossover;
use super::misc::solve_linear_system;
use super::nsga_config::NsgaConfig;
use super::nsga_config::effective_population_size;
use super::reference::reference_directions;
use super::types::Individual;
use super::types::NsgaReport;
use super::types::NsgaVariant;
use super::types::ParetoSolution;
use crate::error::{DEError, Result};
use ndarray::Array1;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Run NSGA-II or NSGA-III according to [`NsgaConfig::variant`].
pub fn nsga<F>(f: &F, config: NsgaConfig) -> Result<NsgaReport>
where
    F: Fn(&Array1<f64>) -> Vec<f64> + Sync,
{
    let pop_size = effective_population_size(&config)?;
    let mut rng: StdRng = match config.seed {
        Some(s) => StdRng::seed_from_u64(s),
        None => {
            let mut thread_rng = rand::rng();
            StdRng::from_rng(&mut thread_rng)
        }
    };

    let objective_width = AtomicUsize::new(0);
    let invalid_shape = AtomicBool::new(false);
    let checked = |x: &Array1<f64>| {
        let values = f(x);
        if values.is_empty() {
            invalid_shape.store(true, Ordering::Relaxed);
            return Vec::new();
        }
        let expected = match objective_width.compare_exchange(
            0,
            values.len(),
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => values.len(),
            Err(existing) => existing,
        };
        if values.len() == expected {
            values
        } else {
            invalid_shape.store(true, Ordering::Relaxed);
            vec![f64::INFINITY; expected]
        }
    };

    let mut population = initial_population(&checked, &config, pop_size, &mut rng);
    if invalid_shape.load(Ordering::Relaxed) {
        return Err(DEError::InvalidConfig {
            message: "objective vector must be nonempty and have consistent width".into(),
        });
    }
    let mut nfev = population.len();
    assign_rank_and_crowding(&mut population);

    let mut nit = 0usize;
    while nfev < config.maxeval {
        advance_generation(&checked, &config, &mut population, &mut rng, &mut nfev);
        if invalid_shape.load(Ordering::Relaxed) {
            return Err(DEError::InvalidConfig {
                message: "objective vector must be nonempty and have consistent width".into(),
            });
        }
        nit += 1;
    }

    Ok(make_report(population, nfev, nit))
}

pub(super) fn make_report(mut population: Vec<Individual>, nfev: usize, nit: usize) -> NsgaReport {
    assign_rank_and_crowding(&mut population);
    let mut final_solutions = to_solutions(&population);
    final_solutions.sort_by(compare_solutions);
    let pareto_front = final_solutions
        .iter()
        .filter(|s| s.rank == 0)
        .cloned()
        .collect::<Vec<_>>();

    NsgaReport {
        pareto_front,
        population: final_solutions,
        nfev,
        nit,
        success: nit > 0,
        message: if nit > 0 {
            String::from("evaluation budget reached")
        } else {
            String::from("initial population evaluated")
        },
    }
}

pub(super) fn initial_population<F>(
    f: &F,
    config: &NsgaConfig,
    pop_size: usize,
    rng: &mut impl rand::Rng,
) -> Vec<Individual>
where
    F: Fn(&Array1<f64>) -> Vec<f64> + Sync,
{
    let mut population = Vec::with_capacity(pop_size);
    if let Some(ref x0) = config.x0 {
        let x = clamp_to_bounds(x0.clone(), &config.bounds);
        population.push(evaluate(f, x));
    }
    while population.len() < pop_size {
        let x = random_in_bounds(&config.bounds, rng);
        population.push(evaluate(f, x));
    }
    population
}

fn evaluate<F>(f: &F, x: Array1<f64>) -> Individual
where
    F: Fn(&Array1<f64>) -> Vec<f64> + Sync,
{
    let objectives = f(&x)
        .into_iter()
        .map(|v| if v.is_finite() { v } else { f64::INFINITY })
        .collect();
    Individual {
        x,
        objectives,
        rank: usize::MAX,
        crowding_distance: 0.0,
    }
}

fn tournament_select<'a>(population: &'a [Individual], rng: &mut impl rand::Rng) -> &'a Individual {
    let a = rng.random_range(0..population.len());
    let b = rng.random_range(0..population.len());
    let ia = &population[a];
    let ib = &population[b];
    if ia.rank < ib.rank || (ia.rank == ib.rank && ia.crowding_distance > ib.crowding_distance) {
        ia
    } else {
        ib
    }
}

fn environmental_selection(
    mut combined: Vec<Individual>,
    pop_size: usize,
    config: &NsgaConfig,
) -> Vec<Individual> {
    let fronts = assign_rank_and_crowding(&mut combined);
    let mut next = Vec::with_capacity(pop_size);

    for front in fronts {
        if next.len() + front.len() <= pop_size {
            next.extend(front.into_iter().map(|idx| combined[idx].clone()));
            continue;
        }

        let remaining = pop_size - next.len();
        let splitting_front = front
            .into_iter()
            .map(|idx| combined[idx].clone())
            .collect::<Vec<_>>();
        match config.variant {
            NsgaVariant::Nsga2 => {
                let mut partial = splitting_front;
                let partial_indices = (0..partial.len()).collect::<Vec<_>>();
                assign_crowding_distance_for_indices(&mut partial, &partial_indices);
                partial.sort_by(compare_individuals);
                next.extend(partial.into_iter().take(remaining));
            }
            NsgaVariant::Nsga3 => {
                let chosen = nsga3_niching(&next, splitting_front, remaining, config);
                next.extend(chosen);
            }
        }
        break;
    }

    assign_rank_and_crowding(&mut next);
    next
}

pub(super) fn non_dominated_sort(population: &mut [Individual]) -> Vec<Vec<usize>> {
    let n = population.len();
    let mut dominates_set = vec![Vec::<usize>::new(); n];
    let mut domination_count = vec![0usize; n];
    let mut fronts: Vec<Vec<usize>> = Vec::new();
    let mut first = Vec::new();

    for p in 0..n {
        for q in 0..n {
            if p == q {
                continue;
            }
            if dominates(&population[p].objectives, &population[q].objectives) {
                dominates_set[p].push(q);
            } else if dominates(&population[q].objectives, &population[p].objectives) {
                domination_count[p] += 1;
            }
        }
        if domination_count[p] == 0 {
            population[p].rank = 0;
            first.push(p);
        }
    }
    fronts.push(first);

    let mut i = 0usize;
    while i < fronts.len() {
        let mut next = Vec::new();
        for &p in &fronts[i] {
            for &q in &dominates_set[p] {
                domination_count[q] = domination_count[q].saturating_sub(1);
                if domination_count[q] == 0 {
                    population[q].rank = i + 1;
                    next.push(q);
                }
            }
        }
        if !next.is_empty() {
            fronts.push(next);
        }
        i += 1;
    }

    fronts
}

fn nsga3_niching(
    selected: &[Individual],
    splitting_front: Vec<Individual>,
    slots: usize,
    config: &NsgaConfig,
) -> Vec<Individual> {
    if slots == 0 || splitting_front.is_empty() {
        return Vec::new();
    }
    let m = splitting_front[0].objectives.len();
    if m <= 1 {
        let mut sorted = splitting_front;
        sorted.sort_by(compare_individuals);
        return sorted.into_iter().take(slots).collect();
    }
    let partitions = if config.reference_partitions > 0 {
        config.reference_partitions
    } else {
        default_reference_partitions(m)
    };
    let references = reference_directions(m, partitions);
    if references.is_empty() {
        let mut sorted = splitting_front;
        sorted.sort_by(compare_individuals);
        return sorted.into_iter().take(slots).collect();
    }

    let mut all = selected.to_vec();
    all.extend(splitting_front.iter().cloned());
    let (ideal, intercepts) = asf_ideal_and_intercepts(&all, m);
    let mut niche_counts = vec![0usize; references.len()];
    for ind in selected {
        let norm = normalise_with_intercepts(&ind.objectives, &ideal, &intercepts);
        let (niche, _) = nearest_reference(&norm, &references);
        niche_counts[niche] += 1;
    }

    let mut candidates: Vec<(Individual, usize, f64)> = splitting_front
        .into_iter()
        .map(|ind| {
            let norm = normalise_with_intercepts(&ind.objectives, &ideal, &intercepts);
            let (niche, dist) = nearest_reference(&norm, &references);
            (ind, niche, dist)
        })
        .collect();

    let mut chosen = Vec::with_capacity(slots);
    while chosen.len() < slots && !candidates.is_empty() {
        let Some(target_niche) = references
            .iter()
            .enumerate()
            .filter(|(idx, _)| candidates.iter().any(|(_, niche, _)| niche == idx))
            .min_by_key(|(idx, _)| niche_counts[*idx])
            .map(|(idx, _)| idx)
        else {
            break;
        };

        let best_idx = candidates
            .iter()
            .enumerate()
            .filter(|(_, (_, niche, _))| *niche == target_niche)
            .min_by(|(_, a), (_, b)| a.2.total_cmp(&b.2))
            .map(|(idx, _)| idx)
            .unwrap_or(0);
        let (ind, niche, _) = candidates.swap_remove(best_idx);
        niche_counts[niche] += 1;
        chosen.push(ind);
    }
    chosen
}

fn asf_ideal_and_intercepts(population: &[Individual], m: usize) -> (Vec<f64>, Vec<f64>) {
    let mut ideal = vec![f64::INFINITY; m];
    for ind in population {
        for j in 0..m {
            let v = ind.objectives[j];
            if v.is_finite() {
                ideal[j] = ideal[j].min(v);
            }
        }
    }
    for v in &mut ideal {
        if !v.is_finite() {
            *v = 0.0;
        }
    }

    let finite_indices: Vec<usize> = population
        .iter()
        .enumerate()
        .filter(|(_, ind)| ind.objectives.iter().all(|v| v.is_finite()))
        .map(|(idx, _)| idx)
        .collect();

    if finite_indices.is_empty() {
        return (ideal, vec![1.0; m]);
    }

    // Deb & Jain (2014) ASF extreme points: w^(i)_i = 1, w^(i)_{k != i} = 1e-6.
    let mut g_matrix = Vec::with_capacity(m);
    for i in 0..m {
        let mut best_idx = finite_indices[0];
        let mut best_asf = f64::INFINITY;
        for &idx in &finite_indices {
            let obj = &population[idx].objectives;
            let mut asf = 0.0_f64;
            for k in 0..m {
                let w = if k == i { 1.0 } else { 1e-6 };
                let scaled = (obj[k] - ideal[k]).max(0.0) / w;
                if scaled > asf {
                    asf = scaled;
                }
            }
            if asf < best_asf {
                best_asf = asf;
                best_idx = idx;
            }
        }
        let extreme = (0..m)
            .map(|k| (population[best_idx].objectives[k] - ideal[k]).max(0.0))
            .collect::<Vec<_>>();
        g_matrix.push(extreme);
    }

    if let Some(u) = solve_linear_system(g_matrix, vec![1.0; m])
        && u.iter().all(|&ui| ui.is_finite() && ui > 0.0)
    {
        let intercepts: Vec<f64> = u.into_iter().map(|ui| 1.0 / ui).collect();
        if intercepts.iter().all(|&ai| ai.is_finite() && ai > 0.0) {
            return (ideal, intercepts);
        }
    }

    // Fallback: max translated objective over F_1 (then S_t) per Deb & Jain (2014).
    let mut intercepts = vec![0.0_f64; m];
    for j in 0..m {
        let f1_max = population
            .iter()
            .filter(|ind| ind.rank == 0 && ind.objectives[j].is_finite())
            .map(|ind| (ind.objectives[j] - ideal[j]).max(0.0))
            .fold(0.0_f64, f64::max);
        if f1_max > 0.0 && f1_max.is_finite() {
            intercepts[j] = f1_max;
        } else {
            let st_max = population
                .iter()
                .filter(|ind| ind.objectives[j].is_finite())
                .map(|ind| (ind.objectives[j] - ideal[j]).max(0.0))
                .fold(0.0_f64, f64::max);
            intercepts[j] = if st_max > 0.0 && st_max.is_finite() {
                st_max
            } else {
                0.0
            };
        }
    }
    (ideal, intercepts)
}

fn to_solutions(population: &[Individual]) -> Vec<ParetoSolution> {
    population
        .iter()
        .map(|ind| ParetoSolution {
            x: ind.x.clone(),
            objectives: ind.objectives.clone(),
            rank: ind.rank,
            crowding_distance: ind.crowding_distance,
        })
        .collect()
}

pub(super) fn advance_generation<F>(
    f: &F,
    config: &NsgaConfig,
    population: &mut Vec<Individual>,
    rng: &mut impl rand::Rng,
    nfev: &mut usize,
) where
    F: Fn(&Array1<f64>) -> Vec<f64> + Sync,
{
    let pop_size = population.len();
    let mutation_prob = config
        .mutation_prob
        .unwrap_or(1.0 / config.bounds.len() as f64)
        .clamp(0.0, 1.0);
    let mut offspring: Vec<Individual> = Vec::with_capacity(pop_size);
    while offspring.len() < pop_size && *nfev < config.maxeval {
        let p1 = tournament_select(population, rng);
        let p2 = tournament_select(population, rng);
        let (mut c1, mut c2) = if rng.random::<f64>() < config.crossover_prob {
            sbx_crossover(&p1.x, &p2.x, &config.bounds, config.eta_c.max(1.0), rng)
        } else {
            (p1.x.clone(), p2.x.clone())
        };
        polynomial_mutation(
            &mut c1,
            &config.bounds,
            mutation_prob,
            config.eta_m.max(1.0),
            rng,
        );
        polynomial_mutation(
            &mut c2,
            &config.bounds,
            mutation_prob,
            config.eta_m.max(1.0),
            rng,
        );

        offspring.push(evaluate(f, c1));
        *nfev += 1;
        if offspring.len() < pop_size && *nfev < config.maxeval {
            offspring.push(evaluate(f, c2));
            *nfev += 1;
        }
    }

    population.extend(offspring);
    *population = environmental_selection(std::mem::take(population), pop_size, config);
}
