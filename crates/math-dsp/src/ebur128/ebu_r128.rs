use super::consts::INITIAL_GATING_BLOCK_CAPACITY;
use super::consts::TRUE_PEAK_FIR_REFERENCE_SAMPLE_RATE;
use super::kweight_filter::KWeightFilter;
use super::misc::channel_weight;
use super::misc::energy_to_loudness;
use super::misc::loudness_to_energy;
use super::mode::Mode;
use super::sub_block_ring::SubBlockRing;
use super::true_peak_detector::TruePeakDetector;
use std::collections::VecDeque;

/// EBU R128 / ITU-R BS.1770-4 loudness meter.
pub struct EbuR128 {
    pub(super) channels: u32,
    #[allow(dead_code)]
    pub(super) sample_rate: f64,
    pub(super) mode: Mode,

    // K-weighting filters (one per channel)
    pub(super) filters: Vec<KWeightFilter>,
    pub(super) channel_weights: Vec<f64>,

    // Sub-block accumulation (100ms sub-blocks)
    pub(super) sub_block_frames: usize, // frames per 100ms sub-block
    pub(super) sub_block_accum: Vec<f64>, // per-channel energy accumulator
    pub(super) sub_block_pos: usize,    // frames accumulated in current sub-block

    // Momentary (400ms = 4 sub-blocks) and short-term (3s = 30 sub-blocks)
    pub(super) momentary_ring: SubBlockRing,
    pub(super) shortterm_ring: SubBlockRing,

    // Integrated gating: store all block energies for two-pass gating
    pub(super) gating_blocks: VecDeque<f64>,

    // Peak tracking
    pub(super) sample_peak: Vec<f64>,
    pub(super) prev_sample_peak: Vec<f64>,
    pub(super) true_peak_detector: Option<TruePeakDetector>,
}

impl EbuR128 {
    /// Create a new EBU R128 loudness meter.
    ///
    /// # Errors
    /// Returns an error if channels is 0 or if the finite sample rate is outside
    /// the libebur128-validated range 16..=2822400 Hz. (Below 16 Hz the
    /// 100 ms sub-block would contain 0 frames and produce NaN energies.)
    pub fn new<S: Into<f64>>(channels: u32, sample_rate: S, mode: Mode) -> Result<Self, String> {
        let sample_rate = sample_rate.into();
        if channels == 0 {
            return Err("channels must be > 0".into());
        }
        if !sample_rate.is_finite() || !(16.0..=2_822_400.0).contains(&sample_rate) {
            return Err(format!(
                "sample_rate must be in 16..=2822400 Hz, got {sample_rate}"
            ));
        }
        let nc = channels as usize;
        let sub_block_frames = (sample_rate / 10.0).floor() as usize; // whole frames near 100ms

        let filters: Vec<KWeightFilter> =
            (0..nc).map(|_| KWeightFilter::new(sample_rate)).collect();
        let channel_weights: Vec<f64> = (0..nc).map(|ch| channel_weight(ch, nc)).collect();

        if mode.has(Mode::TRUE_PEAK)
            && sample_rate != f64::from(TRUE_PEAK_FIR_REFERENCE_SAMPLE_RATE)
        {
            log::warn!(
                "EbuR128 true-peak mode uses the BS.1770-4 48 kHz FIR table; \
                 sample_rate={sample_rate} true-peak results are approximate"
            );
        }

        let true_peak_detector = if mode.has(Mode::TRUE_PEAK) {
            Some(TruePeakDetector::new(nc))
        } else {
            None
        };

        Ok(Self {
            channels,
            sample_rate,
            mode,
            filters,
            channel_weights,
            sub_block_frames,
            sub_block_accum: vec![0.0; nc],
            sub_block_pos: 0,
            momentary_ring: SubBlockRing::new(4), // 4 × 100ms = 400ms
            shortterm_ring: SubBlockRing::new(30), // 30 × 100ms = 3s
            gating_blocks: if mode.has(Mode::I) {
                VecDeque::with_capacity(INITIAL_GATING_BLOCK_CAPACITY)
            } else {
                VecDeque::new()
            },
            sample_peak: vec![0.0; nc],
            prev_sample_peak: vec![0.0; nc],
            true_peak_detector,
        })
    }

    /// Reserve storage for at least `total_blocks` accepted program blocks.
    ///
    /// Reserve ten blocks per second of the maximum program length before
    /// processing to prevent history growth from allocating in callbacks.
    /// Reset retains the reserved capacity. This does not limit history.
    pub fn reserve_gating_blocks(&mut self, total_blocks: usize) {
        self.gating_blocks
            .reserve(total_blocks.saturating_sub(self.gating_blocks.len()));
    }

    /// Feed interleaved f32 audio frames.
    pub fn add_frames_f32(&mut self, samples: &[f32]) -> Result<(), String> {
        let nc = self.channels as usize;
        if !samples.len().is_multiple_of(nc) {
            return Err("samples length must be a multiple of channel count".into());
        }

        // K-weighting only feeds the loudness paths (M/S/I). Peak-only
        // metering skips the per-sample biquads entirely.
        let k_weighting =
            self.mode.has(Mode::M) || self.mode.has(Mode::S) || self.mode.has(Mode::I);

        for frame in samples.chunks_exact(nc) {
            for (ch, &s) in frame.iter().enumerate() {
                let x = s as f64;

                // Sample peak (propagate NaN contamination)
                if self.mode.has(Mode::SAMPLE_PEAK) {
                    let abs_x = x.abs();
                    if abs_x.is_nan() || abs_x > self.sample_peak[ch] {
                        self.sample_peak[ch] = abs_x;
                    }
                    if abs_x.is_nan() || abs_x > self.prev_sample_peak[ch] {
                        self.prev_sample_peak[ch] = abs_x;
                    }
                }

                // True peak
                if let Some(ref mut tp) = self.true_peak_detector {
                    tp.process_frame(ch, x);
                }

                // K-weighting
                if k_weighting {
                    let y = self.filters[ch].process(x);
                    self.sub_block_accum[ch] += y * y;
                }
            }

            self.sub_block_pos += 1;

            // Complete a 100ms sub-block
            if self.sub_block_pos >= self.sub_block_frames {
                self.complete_sub_block();
            }
        }

        Ok(())
    }

    pub(super) fn complete_sub_block(&mut self) {
        let nc = self.channels as usize;
        let n = self.sub_block_frames as f64;

        // Weighted energy for this sub-block
        let mut block_energy = 0.0;
        for ch in 0..nc {
            block_energy += self.channel_weights[ch] * (self.sub_block_accum[ch] / n);
        }

        // Push to ring buffers
        self.momentary_ring.push(block_energy);
        self.shortterm_ring.push(block_energy);

        // For integrated loudness: store block energy when we have a full momentary window
        if self.mode.has(Mode::I)
            && self.momentary_ring.is_full()
            && let Some(mean_energy) = self.momentary_ring.mean()
        {
            // Whole-program integration cannot evict accepted history. Below
            // the absolute gate a block can never participate in either pass.
            // Keep NaNs so contamination remains visible to the caller.
            if mean_energy > loudness_to_energy(-70.0) || mean_energy.is_nan() {
                self.gating_blocks.push_back(mean_energy);
            }
        }

        // Reset accumulators
        self.sub_block_accum.fill(0.0);
        self.sub_block_pos = 0;
    }

    /// Momentary loudness (400ms window) in LUFS.
    ///
    /// Returns NaN if the measurement is NaN-contaminated (e.g. a NaN input
    /// sample poisoned the K-weighting filter state) rather than silently
    /// reporting -inf.
    pub fn loudness_momentary(&self) -> Result<f64, String> {
        match self.momentary_ring.mean() {
            Some(e) if e.is_nan() => Ok(f64::NAN),
            Some(e) if e > 0.0 => Ok(energy_to_loudness(e)),
            Some(_) => Ok(f64::NEG_INFINITY),
            None => Ok(f64::NEG_INFINITY),
        }
    }

    /// Short-term loudness (3s window) in LUFS.
    ///
    /// Returns NaN if the measurement is NaN-contaminated (see
    /// [`loudness_momentary`](Self::loudness_momentary)).
    pub fn loudness_shortterm(&self) -> Result<f64, String> {
        match self.shortterm_ring.mean() {
            Some(e) if e.is_nan() => Ok(f64::NAN),
            Some(e) if e > 0.0 => Ok(energy_to_loudness(e)),
            Some(_) => Ok(f64::NEG_INFINITY),
            None => Ok(f64::NEG_INFINITY),
        }
    }

    /// Integrated loudness (entire program) in LUFS, with EBU R128 two-pass gating.
    ///
    /// Above-absolute-gate blocks are retained until reset, using approximately
    /// 80 bytes per second of accepted audio. Storage grows past the initially
    /// reserved hour; use [`Self::reserve_gating_blocks`] before processing when
    /// the maximum program duration is known and callback allocation matters.
    pub fn loudness_global(&self) -> Result<f64, String> {
        if self.gating_blocks.is_empty() {
            return Ok(f64::NEG_INFINITY);
        }
        Ok(self.compute_gated_loudness())
    }

    /// Two-pass gating algorithm per EBU R128.
    /// Zero-allocation: computes means via running sum+count instead of collecting into Vecs.
    pub(super) fn compute_gated_loudness(&self) -> f64 {
        let blocks = &self.gating_blocks;
        if blocks.is_empty() {
            return f64::NEG_INFINITY;
        }
        // NaN-contaminated measurement: surface it instead of silently
        // dropping NaN blocks at the gates.
        if blocks.iter().any(|e| e.is_nan()) {
            return f64::NAN;
        }

        // Pass 1: Absolute gate at -70 LUFS
        let abs_gate_energy = loudness_to_energy(-70.0);
        let mut sum_abs = 0.0f64;
        let mut count_abs = 0usize;
        for &e in blocks {
            if e > abs_gate_energy {
                sum_abs += e;
                count_abs += 1;
            }
        }
        if count_abs == 0 {
            return f64::NEG_INFINITY;
        }

        let mean_above_abs = sum_abs / count_abs as f64;

        // Pass 2: Relative gate at mean - 10 LU.
        // Per BS.1770 / libebur128 the factor is 10^(-10/10) = 0.1 exactly;
        // the -0.691 absolute offset must not leak into the relative factor.
        let rel_gate_energy = (mean_above_abs * 0.1).max(abs_gate_energy);
        let mut sum_rel = 0.0f64;
        let mut count_rel = 0usize;
        for &e in blocks {
            if e > rel_gate_energy {
                sum_rel += e;
                count_rel += 1;
            }
        }
        if count_rel == 0 {
            return f64::NEG_INFINITY;
        }

        let mean_above_rel = sum_rel / count_rel as f64;
        energy_to_loudness(mean_above_rel)
    }

    /// Sample peak for a given channel (maximum absolute sample value seen).
    ///
    /// # Errors
    /// Returns an error if the channel is out of range or if
    /// [`Mode::SAMPLE_PEAK`] was not enabled for this meter.
    pub fn sample_peak(&self, channel: u32) -> Result<f64, String> {
        let ch = channel as usize;
        if ch >= self.channels as usize {
            return Err(format!("channel {} out of range", channel));
        }
        if !self.mode.has(Mode::SAMPLE_PEAK) {
            return Err("sample peak queried but Mode::SAMPLE_PEAK is not enabled".into());
        }
        Ok(self.sample_peak[ch])
    }

    /// Previous sample peak for a given channel (since last snapshot).
    /// Resets the stored value after reading (snapshot-and-reset semantics).
    ///
    /// # Errors
    /// Returns an error if the channel is out of range or if
    /// [`Mode::SAMPLE_PEAK`] was not enabled for this meter.
    pub fn prev_sample_peak(&mut self, channel: u32) -> Result<f64, String> {
        let ch = channel as usize;
        if ch >= self.channels as usize {
            return Err(format!("channel {} out of range", channel));
        }
        if !self.mode.has(Mode::SAMPLE_PEAK) {
            return Err("sample peak queried but Mode::SAMPLE_PEAK is not enabled".into());
        }
        let val = self.prev_sample_peak[ch];
        self.prev_sample_peak[ch] = 0.0;
        Ok(val)
    }

    /// Complete the true-peak FIR response at the end of a finite segment.
    ///
    /// Flushes eleven zero-input intervals through only the interpolation filter.
    /// Loudness clocks, K-weighting, gating and sample peaks are unchanged. Peaks
    /// remain available to `prev_true_peak`; repeated calls add no response.
    /// Later input starts a new interpolation segment within the current loudness
    /// epoch. Does nothing when `Mode::TRUE_PEAK` is disabled. This operation is
    /// bounded and allocation-free.
    pub fn finish_true_peak(&mut self) {
        if let Some(detector) = &mut self.true_peak_detector {
            detector.finish();
        }
    }

    /// Previous true peak for a given channel (since last snapshot).
    /// Resets the stored value after reading (snapshot-and-reset semantics).
    ///
    /// # Errors
    /// Returns an error if the channel is out of range or if
    /// [`Mode::TRUE_PEAK`] was not enabled for this meter.
    pub fn prev_true_peak(&mut self, channel: u32) -> Result<f64, String> {
        let ch = channel as usize;
        if ch >= self.channels as usize {
            return Err(format!("channel {} out of range", channel));
        }
        match &mut self.true_peak_detector {
            Some(tp) => {
                let val = tp.prev_peak[ch];
                tp.prev_peak[ch] = 0.0;
                Ok(val)
            }
            None => Err("true peak queried but Mode::TRUE_PEAK is not enabled".into()),
        }
    }

    /// Returns `(gating_block_count, total_weighted_energy)` for album gain computation.
    /// Returns `None` if no gating blocks have been accumulated or if any block is NaN.
    pub fn gating_block_count_and_energy(&self) -> Option<(u64, f64)> {
        if self.gating_blocks.is_empty() || self.gating_blocks.iter().any(|e| e.is_nan()) {
            return None;
        }

        // Use blocks above absolute gate for consistency with loudness_global.
        // Zero-allocation sum+count, same pattern as compute_gated_loudness.
        let abs_gate_energy = loudness_to_energy(-70.0);
        let mut sum_abs = 0.0f64;
        let mut count_abs = 0usize;
        for &e in &self.gating_blocks {
            if e > abs_gate_energy {
                sum_abs += e;
                count_abs += 1;
            }
        }
        if count_abs == 0 {
            return None;
        }
        let mean_above_abs = sum_abs / count_abs as f64;

        // Relative gate at mean - 10 LU (factor 10^(-10/10) = 0.1 exactly,
        // matching compute_gated_loudness and libebur128)
        let rel_gate_energy = (mean_above_abs * 0.1).max(abs_gate_energy);
        let mut count: u64 = 0;
        let mut total_energy: f64 = 0.0;
        for &e in &self.gating_blocks {
            if e > rel_gate_energy {
                count += 1;
                total_energy += e;
            }
        }

        if count == 0 {
            None
        } else {
            Some((count, total_energy))
        }
    }

    /// Weighted 400 ms block energies above the absolute gate (-70 LUFS),
    /// without applying the per-track relative gate.
    ///
    /// Used for strict BS.1770 pooled album gating: pool these blocks across
    /// all tracks of an album, then apply a single relative gate to the pool
    /// (see `replaygain::compute_album_gain_pooled`).
    pub fn gating_blocks_above_absolute_gate(&self) -> Vec<f64> {
        let abs_gate_energy = loudness_to_energy(-70.0);
        self.gating_blocks
            .iter()
            .copied()
            .filter(|&e| e > abs_gate_energy || e.is_nan())
            .collect()
    }

    /// Reset all state (filters, accumulators, peaks, gating blocks).
    pub fn reset(&mut self) {
        for f in &mut self.filters {
            f.reset();
        }
        self.sub_block_accum.fill(0.0);
        self.sub_block_pos = 0;
        self.momentary_ring.reset();
        self.shortterm_ring.reset();
        self.gating_blocks.clear();
        self.sample_peak.fill(0.0);
        self.prev_sample_peak.fill(0.0);
        if let Some(ref mut tp) = self.true_peak_detector {
            tp.reset();
        }
    }
}
