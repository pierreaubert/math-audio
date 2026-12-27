//! SSIR segmentation of a synthetic early-reflection impulse response.
//!
//! The RIR is a direct arrival at 1 ms followed by three reflections at
//! 12 ms, 28 ms, and 51 ms, decaying into a quiet noise tail. `analyze_rir`
//! should report the direct sound first and segment the early reflections.
//!
//! Run with:
//! ```shell
//! cargo run --release -p math-rir --example ssir_synthetic
//! ```

use math_rir::{SsirConfig, analyze_rir};

fn main() {
    let sample_rate = 48_000.0_f64;
    let duration = 0.4_f32;
    let n = (duration * sample_rate as f32) as usize;

    let mut rir = vec![0.0_f32; n];
    // (delay in samples, amplitude)
    for (delay_ms, amp) in [(1.0, 1.0), (12.0, 0.45), (28.0, 0.3), (51.0, 0.2)] {
        let idx = (delay_ms * sample_rate / 1000.0) as usize;
        rir[idx] = amp;
        // A short decaying burst after each arrival, like a real reflection.
        for k in 1..24 {
            if idx + k < n {
                rir[idx + k] += amp * 0.5 * (-(k as f32) / 6.0).exp() * ((k * 7) % 5) as f32 / 5.0;
            }
        }
    }

    let result = analyze_rir(&rir, &SsirConfig::new(sample_rate));
    println!(
        "{} events ({} reflections), mixing time at sample {}",
        result.num_events(),
        result.num_reflections(),
        result.mixing_time_samples
    );
    for seg in &result.segments {
        println!(
            "  onset {:>5} samples ({:>6.2} ms)  toa {:>5}  direct={}  peak_energy={:.4}",
            seg.onset_sample,
            seg.onset_sample as f64 / sample_rate * 1000.0,
            seg.toa_sample,
            seg.is_direct_sound,
            seg.peak_energy
        );
    }
    assert!(!result.segments.is_empty(), "no segments detected");
    assert!(
        result.segments[0].is_direct_sound,
        "first segment is the direct sound"
    );
}
