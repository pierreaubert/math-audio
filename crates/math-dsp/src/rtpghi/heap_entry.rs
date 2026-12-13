/// A bin entry for the priority queue (max-heap by magnitude).
#[derive(PartialEq)]
pub(super) struct HeapEntry {
    pub(super) magnitude: f64,
    pub(super) bin: usize,
    /// `false` = time-step candidate `(bin, n-1) -> (bin, n)` keyed by `prev_log_mag[bin]`.
    /// `true` = already-integrated frequency-source `(bin, n)` propagating to `bin +/- 1`
    /// keyed by `log_mag[bin]`.
    pub(super) is_freq_source: bool,
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.magnitude
            .total_cmp(&other.magnitude)
            // On exact ties, prefer time-step propagation over frequency propagation.
            .then_with(|| other.is_freq_source.cmp(&self.is_freq_source))
            .then_with(|| other.bin.cmp(&self.bin))
    }
}
