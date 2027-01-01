use super::check::check_complex;
use super::check::check_f32;
use super::max::max_abs_diff_complex;
use super::max::max_abs_diff_f32;
use super::rand_mod::rand_complex_vec;
use super::rand_mod::rand_f32_vec;
use super::rand_mod::rand_size;
use super::rand_mod::rand_value_range;
use super::scalar::scalar_apply_gain;
use super::scalar::scalar_apply_per_channel_gain;
use super::scalar::scalar_blend;
use super::scalar::scalar_complex_mul;
use super::scalar::scalar_complex_mul_add;
use super::scalar::scalar_complex_mul_inplace;
use super::scalar::scalar_compute_covariance;
use super::scalar::scalar_deinterleave_stereo;
use super::scalar::scalar_flush_denormals;
use super::scalar::scalar_flush_denormals_complex;
use super::scalar::scalar_hardclip;
use super::scalar::scalar_interleave_stereo;
use super::scalar::scalar_scale_add;
use super::scalar::scalar_scale_inplace;
use super::scalar::scalar_softclip;
use super::scalar::scalar_window_mul;
use super::scalar::scalar_window_mul_inplace;
use math_audio_dsp::simd;
use rand::RngExt;
use rand::rngs::StdRng;
use rustfft::num_complex::Complex;
use std::sync::atomic::{AtomicUsize, Ordering};

pub(super) fn fuzz_complex_mul_add(rng: &mut StdRng, iterations: usize) -> usize {
    let failures = AtomicUsize::new(0);
    for iter in 0..iterations {
        let size = rand_size(rng);
        let range = rand_value_range(rng);

        let src = rand_complex_vec(rng, size, range);
        let hrtf = rand_complex_vec(rng, size, range);
        let initial = rand_complex_vec(rng, size, range);

        let mut simd_dst = initial.clone();
        let mut scalar_dst = initial;

        simd::complex_mul_add_simd(&mut simd_dst, &src, &hrtf);
        scalar_complex_mul_add(&mut scalar_dst, &src, &hrtf);

        check_complex(
            "complex_mul_add",
            iter,
            size,
            range + range * range, // accumulator and product both contribute
            &simd_dst,
            &scalar_dst,
            &failures,
        );
    }
    failures.load(Ordering::Relaxed)
}

pub(super) fn fuzz_complex_mul(rng: &mut StdRng, iterations: usize) -> usize {
    let failures = AtomicUsize::new(0);
    for iter in 0..iterations {
        let size = rand_size(rng);
        let range = rand_value_range(rng);

        let src = rand_complex_vec(rng, size, range);
        let hrtf = rand_complex_vec(rng, size, range);

        let mut simd_dst = vec![Complex::new(0.0, 0.0); size];
        let mut scalar_dst = vec![Complex::new(0.0, 0.0); size];

        simd::complex_mul_simd(&mut simd_dst, &src, &hrtf);
        scalar_complex_mul(&mut scalar_dst, &src, &hrtf);

        check_complex(
            "complex_mul",
            iter,
            size,
            range * range,
            &simd_dst,
            &scalar_dst,
            &failures,
        );
    }
    failures.load(Ordering::Relaxed)
}

pub(super) fn fuzz_complex_mul_inplace(rng: &mut StdRng, iterations: usize) -> usize {
    let failures = AtomicUsize::new(0);
    for iter in 0..iterations {
        let size = rand_size(rng);
        let range = rand_value_range(rng);

        let data = rand_complex_vec(rng, size, range);
        let hrtf = rand_complex_vec(rng, size, range);

        let mut simd_dst = data.clone();
        let mut scalar_dst = data;

        simd::complex_mul_inplace_simd(&mut simd_dst, &hrtf);
        scalar_complex_mul_inplace(&mut scalar_dst, &hrtf);

        check_complex(
            "complex_mul_inplace",
            iter,
            size,
            range * range,
            &simd_dst,
            &scalar_dst,
            &failures,
        );
    }
    failures.load(Ordering::Relaxed)
}

pub(super) fn fuzz_scale_add(rng: &mut StdRng, iterations: usize) -> usize {
    let failures = AtomicUsize::new(0);
    for iter in 0..iterations {
        let size = rand_size(rng);
        let range = rand_value_range(rng);

        let src = rand_f32_vec(rng, size, range);
        let initial = rand_f32_vec(rng, size, range);
        let scale: f32 = rng.random_range(-range..range);

        let mut simd_dst = initial.clone();
        let mut scalar_dst = initial;

        simd::scale_add_simd(&mut simd_dst, &src, scale);
        scalar_scale_add(&mut scalar_dst, &src, scale);

        check_f32(
            "scale_add",
            iter,
            size,
            range * range,
            &simd_dst,
            &scalar_dst,
            &failures,
        );
    }
    failures.load(Ordering::Relaxed)
}

pub(super) fn fuzz_blend(rng: &mut StdRng, iterations: usize) -> usize {
    let failures = AtomicUsize::new(0);
    for iter in 0..iterations {
        let size = rand_size(rng);
        let range = rand_value_range(rng);

        let prev = rand_f32_vec(rng, size, range);
        let current = rand_f32_vec(rng, size, range);
        let alpha: f32 = rng.random_range(0.0..1.0);

        let mut simd_dst = current.clone();
        let mut scalar_dst = current;

        simd::blend_simd(&mut simd_dst, &prev, alpha);
        scalar_blend(&mut scalar_dst, &prev, alpha);

        check_f32(
            "blend",
            iter,
            size,
            range,
            &simd_dst,
            &scalar_dst,
            &failures,
        );
    }
    failures.load(Ordering::Relaxed)
}

pub(super) fn fuzz_window_mul(rng: &mut StdRng, iterations: usize) -> usize {
    let failures = AtomicUsize::new(0);
    for iter in 0..iterations {
        let size = rand_size(rng);
        let range = rand_value_range(rng);

        let src = rand_f32_vec(rng, size, range);
        // Window values are typically 0..1 but we fuzz with wider range
        let window = rand_f32_vec(rng, size, 1.0);

        let mut simd_dst = vec![0.0_f32; size];
        let mut scalar_dst = vec![0.0_f32; size];

        simd::window_mul_simd(&mut simd_dst, &src, &window);
        scalar_window_mul(&mut scalar_dst, &src, &window);

        check_f32(
            "window_mul",
            iter,
            size,
            range,
            &simd_dst,
            &scalar_dst,
            &failures,
        );
    }
    failures.load(Ordering::Relaxed)
}

pub(super) fn fuzz_window_mul_inplace(rng: &mut StdRng, iterations: usize) -> usize {
    let failures = AtomicUsize::new(0);
    for iter in 0..iterations {
        let size = rand_size(rng);
        let range = rand_value_range(rng);

        let data = rand_f32_vec(rng, size, range);
        let window = rand_f32_vec(rng, size, 1.0);

        let mut simd_dst = data.clone();
        let mut scalar_dst = data;

        simd::window_mul_simd_inplace(&mut simd_dst, &window);
        scalar_window_mul_inplace(&mut scalar_dst, &window);

        check_f32(
            "window_mul_inplace",
            iter,
            size,
            range,
            &simd_dst,
            &scalar_dst,
            &failures,
        );
    }
    failures.load(Ordering::Relaxed)
}

pub(super) fn fuzz_deinterleave_stereo(rng: &mut StdRng, iterations: usize) -> usize {
    let failures = AtomicUsize::new(0);
    for iter in 0..iterations {
        let num_frames = rand_size(rng);
        let range = rand_value_range(rng);

        let interleaved = rand_f32_vec(rng, num_frames * 2, range);

        let mut simd_left = vec![0.0_f32; num_frames];
        let mut simd_right = vec![0.0_f32; num_frames];
        let mut scalar_left = vec![0.0_f32; num_frames];
        let mut scalar_right = vec![0.0_f32; num_frames];

        simd::deinterleave_stereo(&interleaved, &mut simd_left, &mut simd_right);
        scalar_deinterleave_stereo(&interleaved, &mut scalar_left, &mut scalar_right);

        // Deinterleave should be bit-exact (no arithmetic, just copying)
        let left_diff = max_abs_diff_f32(&simd_left, &scalar_left);
        let right_diff = max_abs_diff_f32(&simd_right, &scalar_right);

        if left_diff > 0.0 || right_diff > 0.0 {
            failures.fetch_add(1, Ordering::Relaxed);
            eprintln!(
                "FAIL deinterleave_stereo iter={iter} frames={num_frames}: left_diff={left_diff:.2e} right_diff={right_diff:.2e}"
            );
        }
    }
    failures.load(Ordering::Relaxed)
}

pub(super) fn fuzz_apply_gain(rng: &mut StdRng, iterations: usize) -> usize {
    let failures = AtomicUsize::new(0);
    for iter in 0..iterations {
        let size = rand_size(rng);
        let range = rand_value_range(rng);

        let data = rand_f32_vec(rng, size, range);
        let gain: f32 = rng.random_range(-10.0..10.0);

        let mut simd_dst = data.clone();
        let mut scalar_dst = data;

        simd::apply_gain_simd(&mut simd_dst, gain);
        scalar_apply_gain(&mut scalar_dst, gain);

        check_f32(
            "apply_gain",
            iter,
            size,
            range * gain.abs(),
            &simd_dst,
            &scalar_dst,
            &failures,
        );
    }
    failures.load(Ordering::Relaxed)
}

pub(super) fn fuzz_apply_per_channel_gain(rng: &mut StdRng, iterations: usize) -> usize {
    let failures = AtomicUsize::new(0);
    for iter in 0..iterations {
        let channels = [1, 2, 4, 6, 8][rng.random_range(0..5)];
        let num_frames = rand_size(rng);
        let size = num_frames * channels;
        let range = rand_value_range(rng);

        let data = rand_f32_vec(rng, size, range);
        let gains: Vec<f32> = (0..channels).map(|_| rng.random_range(-5.0..5.0)).collect();
        let max_gain = gains.iter().map(|g| g.abs()).fold(0.0_f32, f32::max);

        let mut simd_dst = data.clone();
        let mut scalar_dst = data;

        simd::apply_per_channel_gain_simd(&mut simd_dst, channels, &gains);
        scalar_apply_per_channel_gain(&mut scalar_dst, channels, &gains);

        check_f32(
            "apply_per_channel_gain",
            iter,
            size,
            range * max_gain,
            &simd_dst,
            &scalar_dst,
            &failures,
        );
    }
    failures.load(Ordering::Relaxed)
}

pub(super) fn fuzz_compute_covariance(rng: &mut StdRng, iterations: usize) -> usize {
    let failures = AtomicUsize::new(0);
    for iter in 0..iterations {
        let size = rand_size(rng).max(1);
        let range = rand_value_range(rng);

        let left = rand_complex_vec(rng, size, range);
        let right = rand_complex_vec(rng, size, range);

        // Empty ranges (start == end) are valid and must return zeros.
        let start = rng.random_range(0..size);
        let end = rng.random_range(start..=size);

        let (simd_xx, simd_yy, simd_xy) = simd::compute_covariance_simd(&left, &right, start, end);
        let (scalar_xx, scalar_yy, scalar_xy) =
            scalar_compute_covariance(&left, &right, start, end);

        let result_range = range * range * (end - start) as f32;
        let abs_threshold = (result_range * 1e-5).max(1e-10);
        let rel_threshold = 1e-3; // covariance accumulates more error

        let xx_diff = (simd_xx - scalar_xx).abs();
        let yy_diff = (simd_yy - scalar_yy).abs();
        let xy_re_diff = (simd_xy.re - scalar_xy.re).abs();
        let xy_im_diff = (simd_xy.im - scalar_xy.im).abs();

        let xx_rel = xx_diff / scalar_xx.abs().max(1e-30);
        let yy_rel = yy_diff / scalar_yy.abs().max(1e-30);
        let xy_re_rel = xy_re_diff / scalar_xy.re.abs().max(1e-30);
        let xy_im_rel = xy_im_diff / scalar_xy.im.abs().max(1e-30);

        let max_abs = xx_diff.max(yy_diff).max(xy_re_diff).max(xy_im_diff);
        let max_rel = xx_rel.max(yy_rel).max(xy_re_rel).max(xy_im_rel);

        if max_abs > abs_threshold && max_rel > rel_threshold {
            failures.fetch_add(1, Ordering::Relaxed);
            eprintln!(
                "FAIL compute_covariance iter={iter} size={size} range={range:.0e} [{start}..{end}): abs={max_abs:.2e} rel={max_rel:.2e}"
            );
        }
    }
    failures.load(Ordering::Relaxed)
}

pub(super) fn fuzz_flush_denormals(rng: &mut StdRng, iterations: usize) -> usize {
    let failures = AtomicUsize::new(0);
    for iter in 0..iterations {
        let size = rand_size(rng);

        // Generate mix of normal, true subnormal, and zero values
        let data: Vec<f32> = (0..size)
            .map(|_| {
                let kind = rng.random_range(0..6);
                match kind {
                    0 => 0.0,
                    1 => rng.random_range(-1.0..1.0), // normal
                    2 => rng.random_range(1e-40..f32::MIN_POSITIVE), // positive subnormal
                    3 => -rng.random_range(1e-40..f32::MIN_POSITIVE), // negative subnormal
                    4 => rng.random_range(f32::MIN_POSITIVE..1e-35), // tiny normal
                    _ => rng.random_range(-100.0..100.0), // large normal
                }
            })
            .collect();

        let mut simd_dst = data.clone();
        let mut scalar_dst = data;

        simd::flush_denormals_inplace(&mut simd_dst);
        scalar_flush_denormals(&mut scalar_dst);

        // Should be bit-exact
        let diff = max_abs_diff_f32(&simd_dst, &scalar_dst);
        if diff > 0.0 {
            failures.fetch_add(1, Ordering::Relaxed);
            eprintln!("FAIL flush_denormals iter={iter} size={size}: diff={diff:.2e}");
        }
    }
    failures.load(Ordering::Relaxed)
}

pub(super) fn fuzz_flush_denormals_complex(rng: &mut StdRng, iterations: usize) -> usize {
    let failures = AtomicUsize::new(0);
    for iter in 0..iterations {
        let size = rand_size(rng);
        let mut pick = || {
            let kind = rng.random_range(0..6);
            match kind {
                0 => 0.0_f32,
                1 => rng.random_range(-1.0..1.0),
                2 => rng.random_range(1e-40..f32::MIN_POSITIVE),
                3 => -rng.random_range(1e-40..f32::MIN_POSITIVE),
                4 => rng.random_range(f32::MIN_POSITIVE..1e-35),
                _ => rng.random_range(-100.0..100.0),
            }
        };
        let data: Vec<Complex<f32>> = (0..size).map(|_| Complex::new(pick(), pick())).collect();
        let mut simd_dst = data.clone();
        let mut scalar_dst = data;

        simd::flush_denormals_complex_inplace(&mut simd_dst);
        scalar_flush_denormals_complex(&mut scalar_dst);

        let diff = max_abs_diff_complex(&simd_dst, &scalar_dst);
        if diff > 0.0 {
            failures.fetch_add(1, Ordering::Relaxed);
            eprintln!("FAIL flush_denormals_complex iter={iter} size={size}: diff={diff:.2e}");
        }
    }
    failures.load(Ordering::Relaxed)
}

pub(super) fn fuzz_scale_add_inplace(rng: &mut StdRng, iterations: usize) -> usize {
    let failures = AtomicUsize::new(0);
    for iter in 0..iterations {
        let size = rand_size(rng);
        let range = rand_value_range(rng);
        let data = rand_f32_vec(rng, size, range);
        let scale: f32 = rng.random_range(-10.0..10.0);

        let mut simd_dst = data.clone();
        let mut scalar_dst = data;

        simd::scale_add_simd_inplace(&mut simd_dst, scale);
        scalar_scale_inplace(&mut scalar_dst, scale);

        check_f32(
            "scale_add_inplace",
            iter,
            size,
            range * scale.abs(),
            &simd_dst,
            &scalar_dst,
            &failures,
        );
    }
    failures.load(Ordering::Relaxed)
}

pub(super) fn fuzz_interleave_stereo(rng: &mut StdRng, iterations: usize) -> usize {
    let failures = AtomicUsize::new(0);
    for iter in 0..iterations {
        let num_frames = rand_size(rng);
        let range = rand_value_range(rng);
        let left = rand_f32_vec(rng, num_frames, range);
        let right = rand_f32_vec(rng, num_frames, range);

        let mut simd_out = vec![0.0_f32; num_frames * 2];
        let mut scalar_out = vec![0.0_f32; num_frames * 2];

        simd::interleave_stereo(&left, &right, &mut simd_out);
        scalar_interleave_stereo(&left, &right, &mut scalar_out);

        let diff = max_abs_diff_f32(&simd_out, &scalar_out);
        if diff > 0.0 {
            failures.fetch_add(1, Ordering::Relaxed);
            eprintln!("FAIL interleave_stereo iter={iter} frames={num_frames}: diff={diff:.2e}");
        }
    }
    failures.load(Ordering::Relaxed)
}

pub(super) fn fuzz_chebyshev_basis(rng: &mut StdRng, iterations: usize) -> usize {
    let failures = AtomicUsize::new(0);
    for iter in 0..iterations {
        let size = rand_size(rng);
        let order = rng.random_range(0..=10);
        let input = rand_f32_vec(rng, size, 1.0);

        let mut simd_out = vec![0.0_f32; size];
        let mut scalar_out = vec![0.0_f32; size];

        simd::chebyshev_basis_simd(&input, &mut simd_out, order);
        simd::chebyshev_basis_scalar(&input, &mut scalar_out, order);

        check_f32(
            "chebyshev_basis",
            iter,
            size,
            1.0,
            &simd_out,
            &scalar_out,
            &failures,
        );
    }
    failures.load(Ordering::Relaxed)
}

pub(super) fn fuzz_softclip_static(rng: &mut StdRng, iterations: usize) -> usize {
    let failures = AtomicUsize::new(0);
    for iter in 0..iterations {
        let size = rand_size(rng);
        let range = rand_value_range(rng);
        let input = rand_f32_vec(rng, size, range);

        let mut simd_out = vec![0.0_f32; size];
        let mut scalar_out = vec![0.0_f32; size];

        simd::softclip_static_simd(&input, &mut simd_out);
        scalar_softclip(&input, &mut scalar_out);

        check_f32(
            "softclip_static",
            iter,
            size,
            1.0,
            &simd_out,
            &scalar_out,
            &failures,
        );
    }
    failures.load(Ordering::Relaxed)
}

pub(super) fn fuzz_hardclip_static(rng: &mut StdRng, iterations: usize) -> usize {
    let failures = AtomicUsize::new(0);
    for iter in 0..iterations {
        let size = rand_size(rng);
        let range = rand_value_range(rng);
        let input = rand_f32_vec(rng, size, range);

        let mut simd_out = vec![0.0_f32; size];
        let mut scalar_out = vec![0.0_f32; size];

        simd::hardclip_static_simd(&input, &mut simd_out);
        scalar_hardclip(&input, &mut scalar_out);

        let diff = max_abs_diff_f32(&simd_out, &scalar_out);
        if diff > 0.0 {
            failures.fetch_add(1, Ordering::Relaxed);
            eprintln!("FAIL hardclip_static iter={iter} size={size}: diff={diff:.2e}");
        }
    }
    failures.load(Ordering::Relaxed)
}
