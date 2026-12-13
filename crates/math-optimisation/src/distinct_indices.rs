use rand::{Rng, RngExt};

/// Stack-friendly variant that writes `count` distinct indices from
/// `0..pool_size` excluding `exclude` into a caller-supplied buffer.
///
/// The buffer must be large enough for the requested `count`; if it is smaller,
/// only the leading `out.len()` entries are filled.
///
/// Returns the number of indices actually written.
pub(crate) fn distinct_indices_into<R: Rng + ?Sized>(
    exclude: usize,
    count: usize,
    pool_size: usize,
    rng: &mut R,
    out: &mut [usize],
) -> usize {
    distinct_indices_with_excludes_into(std::slice::from_ref(&exclude), count, pool_size, rng, out)
}

/// Stack-friendly variant that writes `count` distinct indices from
/// `0..pool_size` excluding every index in `excludes` into a caller-supplied
/// buffer.
///
/// If `pool_size - excludes.len()` is smaller than `count`, only the available
/// distinct indices are written.
///
/// Returns the number of indices actually written.
pub(crate) fn distinct_indices_with_excludes_into<R: Rng + ?Sized>(
    excludes: &[usize],
    count: usize,
    pool_size: usize,
    rng: &mut R,
    out: &mut [usize],
) -> usize {
    let mut unique_excludes = 0usize;
    for (idx, &ex) in excludes.iter().enumerate() {
        if ex < pool_size && !excludes[..idx].contains(&ex) {
            unique_excludes += 1;
        }
    }
    let max_available = pool_size - unique_excludes;
    let target = count.min(max_available).min(out.len());
    let mut selected = 0usize;
    'outer: while selected < target {
        let idx = rng.random_range(0..pool_size);
        if excludes.contains(&idx) {
            continue;
        }
        if out[..selected].contains(&idx) {
            continue 'outer;
        }
        out[selected] = idx;
        selected += 1;
    }
    selected
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use std::collections::HashSet;

    #[test]
    fn tight_pool_and_duplicate_or_oob_excludes() {
        let mut rng = StdRng::seed_from_u64(42);

        // Tight pool: 6 elements, exclude 2, pick all 5 remaining.
        let mut buf = [0usize; 5];
        let n = distinct_indices_into(2, 5, 6, &mut rng, &mut buf);
        assert_eq!(n, 5);
        let set: HashSet<usize> = buf.iter().copied().collect();
        assert_eq!(set.len(), 5);
        assert!(!set.contains(&2));
        assert!(set.iter().all(|&x| x < 6));

        // Duplicate excludes &[1, 1] in pool_size = 3 must still yield 2 distinct indices.
        let mut buf2 = [0usize; 2];
        let n2 = distinct_indices_with_excludes_into(&[1, 1], 2, 3, &mut rng, &mut buf2);
        assert_eq!(n2, 2);
        assert_ne!(buf2[0], buf2[1]);
        assert!(buf2[0] != 1 && buf2[1] != 1);

        // Out-of-range exclude >= pool_size must not shrink available pool.
        let mut buf3 = [0usize; 3];
        let n3 = distinct_indices_with_excludes_into(&[0, 99], 3, 4, &mut rng, &mut buf3);
        assert_eq!(n3, 3);
        let set3: HashSet<usize> = buf3.iter().copied().collect();
        assert_eq!(set3, HashSet::from([1, 2, 3]));
    }

    #[test]
    fn exhausted_pool_and_zero_bounds_terminate() {
        let mut rng = StdRng::seed_from_u64(7);
        let mut buf = [0usize; 4];
        assert_eq!(distinct_indices_into(0, 3, 0, &mut rng, &mut buf), 0);
        assert_eq!(distinct_indices_into(0, 3, 1, &mut rng, &mut buf), 0);
        assert_eq!(
            distinct_indices_with_excludes_into(&[0, 1, 2, 3], 2, 4, &mut rng, &mut buf),
            0
        );
        assert_eq!(distinct_indices_into(0, 0, 5, &mut rng, &mut buf), 0);
        assert_eq!(distinct_indices_into(0, 3, 5, &mut rng, &mut []), 0);
    }
}
