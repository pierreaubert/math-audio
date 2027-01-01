use super::consts::TRUE_PEAK_FIR_LEN;
use super::consts::TRUE_PEAK_FIR_PHASES;

pub(super) struct TruePeakDetector {
    /// Per-channel doubled circular history (`2 * TRUE_PEAK_FIR_LEN`) so each
    /// polyphase dot product reads a contiguous 12-element slice without wrap branches.
    pub(super) history: Vec<[f64; TRUE_PEAK_FIR_LEN * 2]>,
    /// Per-channel write position; the slot it points at holds the oldest
    /// sample once the buffer is full (zeros before that).
    pub(super) pos: Vec<usize>,
    pub(super) peak: Vec<f64>,
    pub(super) prev_peak: Vec<f64>,
}

impl TruePeakDetector {
    pub(super) fn new(channels: usize) -> Self {
        Self {
            history: vec![[0.0; TRUE_PEAK_FIR_LEN * 2]; channels],
            pos: vec![0; channels],
            peak: vec![0.0; channels],
            prev_peak: vec![0.0; channels],
        }
    }

    pub(super) fn process_frame(&mut self, ch: usize, sample: f64) {
        // Circular write into doubled buffer: overwrite oldest slot and mirror.
        let h = &mut self.history[ch];
        let start = self.pos[ch];
        h[start] = sample;
        h[start + TRUE_PEAK_FIR_LEN] = sample;
        let next_pos = if start + 1 == TRUE_PEAK_FIR_LEN {
            0
        } else {
            start + 1
        };
        self.pos[ch] = next_pos;

        // Evaluate 4 polyphase outputs on the contiguous oldest-to-newest window.
        let window = &h[next_pos..next_pos + TRUE_PEAK_FIR_LEN];
        for phase in &TRUE_PEAK_FIR_PHASES {
            let mut sum = 0.0;
            for (&coeff, &hist) in phase.iter().zip(window.iter()) {
                sum += coeff * hist;
            }
            let abs_val = sum.abs();
            if abs_val.is_nan() || abs_val > self.peak[ch] {
                self.peak[ch] = abs_val;
            }
            if abs_val.is_nan() || abs_val > self.prev_peak[ch] {
                self.prev_peak[ch] = abs_val;
            }
        }
    }

    pub(super) fn reset(&mut self) {
        for h in &mut self.history {
            h.fill(0.0);
        }
        self.pos.fill(0);
        self.peak.fill(0.0);
        self.prev_peak.fill(0.0);
    }

    pub(super) fn finish(&mut self) {
        for ch in 0..self.history.len() {
            for _ in 1..TRUE_PEAK_FIR_LEN {
                self.process_frame(ch, 0.0);
            }
            self.history[ch].fill(0.0);
        }
        self.pos.fill(0);
    }
}
