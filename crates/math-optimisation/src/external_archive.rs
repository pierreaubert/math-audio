//! External Archive for L-SHADE
//!
//! Stores recently discarded good solutions to maintain population diversity.
//! Used by SHADE, L-SHADE, and their variants.

use crate::DEArchiveCheckpoint;
use ndarray::Array1;
use rand::RngExt;

/// External archive storing discarded solutions
#[derive(Debug, Clone)]
pub struct ExternalArchive {
    /// Stored solutions
    solutions: Vec<Array1<f64>>,
    /// Maximum archive size (typically 2.1 * initial_population or arc_rate * NP)
    max_size: usize,
}

impl ExternalArchive {
    /// Create a new empty archive
    pub fn new(max_size: usize) -> Self {
        Self {
            solutions: Vec::with_capacity(max_size.min(4096)),
            max_size,
        }
    }

    pub(crate) fn checkpoint_snapshot(&self) -> DEArchiveCheckpoint {
        DEArchiveCheckpoint {
            capacity: self.max_size,
            solutions: self
                .solutions
                .iter()
                .map(|solution| solution.to_vec())
                .collect(),
        }
    }

    pub(crate) fn from_checkpoint(checkpoint: &DEArchiveCheckpoint) -> Self {
        Self {
            solutions: checkpoint
                .solutions
                .iter()
                .take(checkpoint.capacity)
                .cloned()
                .map(Array1::from_vec)
                .collect(),
            max_size: checkpoint.capacity,
        }
    }

    /// Create archive with size proportional to population
    pub fn with_population_size(np: usize, arc_rate: f64) -> Self {
        if np == 0 || arc_rate.is_nan() || arc_rate <= 0.0 {
            return Self::new(0);
        }
        let max_size = (arc_rate * np as f64).ceil() as usize;
        Self::new(max_size)
    }

    /// Add a solution to the archive
    /// If archive is full, removes a random solution
    pub fn add(&mut self, solution: Array1<f64>) {
        self.add_with_rng(solution, &mut rand::rng());
    }

    /// Add using the caller's RNG, including replacement when full.
    pub fn add_with_rng<R: rand::Rng + ?Sized>(&mut self, solution: Array1<f64>, rng: &mut R) {
        if self.solutions.len() < self.max_size {
            self.solutions.push(solution);
        } else if self.max_size > 0 {
            let idx = rng.random_range(0..self.max_size);
            self.solutions[idx] = solution;
        }
    }

    /// Select a random solution from the archive
    /// Returns None if archive is empty
    pub fn random_select<R: rand::Rng + ?Sized>(&self, rng: &mut R) -> Option<&Array1<f64>> {
        if self.solutions.is_empty() {
            None
        } else {
            let idx = rng.random_range(0..self.solutions.len());
            Some(&self.solutions[idx])
        }
    }

    /// Get a random index for archive selection
    /// Returns None if archive is empty, otherwise returns a valid index into the archive
    pub fn random_index<R: rand::Rng + ?Sized>(&self, rng: &mut R) -> Option<usize> {
        if self.solutions.is_empty() {
            None
        } else {
            Some(rng.random_range(0..self.solutions.len()))
        }
    }

    /// Get solution at index (used after random_index)
    pub fn get(&self, idx: usize) -> Option<&Array1<f64>> {
        self.solutions.get(idx)
    }

    /// Number of solutions in archive
    pub fn len(&self) -> usize {
        self.solutions.len()
    }

    /// Check if archive is empty
    pub fn is_empty(&self) -> bool {
        self.solutions.is_empty()
    }

    /// Clear the archive
    pub fn clear(&mut self) {
        self.solutions.clear();
    }

    /// Resize the archive (keeps existing solutions if new size is larger)
    pub fn resize(&mut self, new_max_size: usize) {
        self.max_size = new_max_size;
        if self.solutions.len() > new_max_size {
            self.solutions.truncate(new_max_size);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn seeded_archive_replacement_uses_only_the_supplied_rng() {
        use rand::SeedableRng;
        let mut archive_rng = rand::rngs::StdRng::seed_from_u64(123);
        let mut expected_rng = rand::rngs::StdRng::seed_from_u64(123);
        let mut archive = ExternalArchive::new(2);
        let mut expected = Vec::new();
        for index in 0..32 {
            let solution = array![index as f64];
            archive.add_with_rng(solution.clone(), &mut archive_rng);
            if expected.len() < 2 {
                expected.push(solution);
            } else {
                let replaced = expected_rng.random_range(0..2);
                expected[replaced] = solution;
            }
            assert_eq!(archive.solutions, expected);
        }
    }

    #[test]
    fn seeded_zero_capacity_archive_is_empty_and_does_not_draw() {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(321);
        let mut untouched = rand::rngs::StdRng::seed_from_u64(321);
        let mut archive = ExternalArchive::new(0);
        archive.add_with_rng(array![1.0], &mut rng);
        assert!(archive.is_empty());
        assert_eq!(rng.random::<u64>(), untouched.random::<u64>());
    }

    #[test]
    fn test_archive_basic() {
        let mut archive = ExternalArchive::new(5);
        assert!(archive.is_empty());

        archive.add(array![1.0, 2.0]);
        archive.add(array![3.0, 4.0]);
        assert_eq!(archive.len(), 2);
    }

    #[test]
    fn test_archive_full() {
        let mut archive = ExternalArchive::new(2);
        archive.add(array![1.0]);
        archive.add(array![2.0]);
        archive.add(array![3.0]);
        assert_eq!(archive.len(), 2);
    }

    #[test]
    fn test_archive_select() {
        let mut archive = ExternalArchive::new(5);
        archive.add(array![1.0, 2.0]);
        archive.add(array![3.0, 4.0]);

        let mut rng = rand::rng();
        let selected = archive.random_select(&mut rng);
        assert!(selected.is_some());
    }
}
