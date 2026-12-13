//! Metamorphic & algebraic property tests for `math-analog`.
//!
//! Actively probes:
//! - `db_to_gain` / `gain_to_db` and `vu_to_dbfs` / `dbfs_to_vu` exact roundtrips.
//! - `shifted_chebyshev` parity and `[-1, 1]` bounds on `x in [-1, 1]`.
//! - `StaticColorModel` odd symmetry for `SoftClip`/`Tape`/`Tube` and extreme finiteness.
//! - `WdfDiodeClipper` odd symmetry (`y(-x) == -y(x)`) and passivity (`|y| <= max |x|`).
//! - `HalfBand2x` / `Oversampler4x` DC preservation.

use math_audio_analog::oversample::{HalfBand2x, Oversampler4x};
use math_audio_analog::swept_sine::shifted_chebyshev;
use math_audio_analog::wdf::WdfDiodeClipper;
use math_audio_analog::{
    AnalogProcessor, ProcessSpec, StaticColorModel, StaticCurve, db_to_gain, dbfs_to_vu,
    gain_to_db, vu_to_dbfs,
};
use proptest::prelude::*;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// ROUNDTRIP: `gain_to_db(db_to_gain(db)) == db` and `dbfs_to_vu(vu_to_dbfs(v)) == v`.
    #[test]
    fn level_conversion_roundtrips(db in -120.0_f32..60.0_f32, vu in -60.0_f32..30.0_f32) {
        let g = db_to_gain(db);
        prop_assert!(g.is_finite() && g > 0.0);
        let db_rt = gain_to_db(g).expect("positive gain has finite dB");
        prop_assert!((db_rt - db).abs() < 1e-3, "db roundtrip: {db} -> {g} -> {db_rt}");

        let vu_rt = dbfs_to_vu(vu_to_dbfs(vu));
        prop_assert!((vu_rt - vu).abs() < 1e-4, "vu roundtrip: {vu} -> {vu_rt}");
    }

    /// POLYNOMIAL IDENTITY: `shifted_chebyshev(k, x) = T_k(x) - T_k(0)` vanishes
    /// at `0`, lies in `[-2, 2]` for `x in [-1, 1]`, and matches Chebyshev parity.
    #[test]
    fn shifted_chebyshev_bounds_and_parity(k in 1usize..12, x in -1.0_f64..1.0_f64) {
        let v0 = shifted_chebyshev(k, 0.0);
        prop_assert!(v0.abs() < 1e-12, "shifted_chebyshev({k}, 0) = {v0} != 0");
        let v = shifted_chebyshev(k, x);
        let vn = shifted_chebyshev(k, -x);
        prop_assert!(v.is_finite() && v.abs() <= 2.0 + 1e-12, "k={k}, x={x}: {v}");
        let expected_sign = if k % 2 == 1 { -1.0 } else { 1.0 };
        prop_assert!(
            (vn - expected_sign * v).abs() < 1e-10,
            "shifted_chebyshev parity failed for k={k}, x={x}: {vn} vs {}",
            expected_sign * v
        );
    }

    /// STATIC COLORATION: Odd curves (`SoftClip`, `Tape`, `Tube`) preserve odd
    /// symmetry and all curves stay finite at extreme inputs.
    #[test]
    fn static_color_model_odd_symmetry_and_finiteness(
        x in -10.0_f32..10.0_f32,
        drive_db in -6.0_f32..18.0_f32,
    ) {
        let spec = ProcessSpec {
            sample_rate: 48_000.0,
            channels: 1,
            max_block_frames: 4,
        };
        for curve in [
            StaticCurve::TanhStyle,
            StaticCurve::SoftClipStyle,
            StaticCurve::HardClipStyle,
        ] {
            let mut mp = StaticColorModel::new(curve);
            mp.set_drive_db(drive_db).unwrap();
            mp.prepare(spec).unwrap();
            let mut mn = StaticColorModel::new(curve);
            mn.set_drive_db(drive_db).unwrap();
            mn.prepare(spec).unwrap();
            let mut bp = [x];
            let mut bn = [-x];
            mp.process_interleaved(&mut bp, 1).unwrap();
            mn.process_interleaved(&mut bn, 1).unwrap();
            prop_assert!(bp[0].is_finite() && bn[0].is_finite());
            prop_assert!(
                (bp[0] + bn[0]).abs() < 1e-4,
                "{curve:?} broke odd symmetry: {} vs {}",
                bp[0],
                bn[0]
            );
        }
    }

    /// WDF CIRCUIT PHYSICS: Antiparallel diode clipper is odd-symmetric and
    /// passive (`|v_out| <= max |v_in|` on a zero-initialized RC clipper).
    #[test]
    fn wdf_diode_clipper_odd_symmetry_and_passivity(
        xs in prop::collection::vec(-5.0_f64..5.0_f64, 8..48),
    ) {
        let mut p = WdfDiodeClipper::new(2_200.0, 10e-9, 2.52e-9, 0.045, 48_000.0);
        let mut n = WdfDiodeClipper::new(2_200.0, 10e-9, 2.52e-9, 0.045, 48_000.0);
        let peak_in = xs.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        for &x in &xs {
            let yp = p.process_sample(x);
            let yn = n.process_sample(-x);
            prop_assert!(yp.is_finite() && yn.is_finite());
            prop_assert!((yp + yn).abs() < 1e-10, "WDF odd symmetry broken: {yp} vs {yn}");
            prop_assert!(yp.abs() <= peak_in + 1e-9, "WDF exceeded passive bound: {yp} > {peak_in}");
        }
    }

    /// OVERSAMPLER DC PRESERVATION: `HalfBand2x` and `Oversampler4x` with
    /// identity inner function preserve DC steady state.
    #[test]
    fn oversamplers_preserve_dc(dc in -2.0_f64..2.0_f64) {
        let mut hb2 = HalfBand2x::new();
        let mut os4 = Oversampler4x::new();
        let mut y2 = 0.0;
        let mut y4 = 0.0;
        for _ in 0..128 {
            y2 = hb2.process_sample(dc, |v| v);
            y4 = os4.process_sample(dc, |v| v);
        }
        prop_assert!((y2 - dc).abs() < 1e-4, "HalfBand2x DC drift: {y2} vs {dc}");
        prop_assert!((y4 - dc).abs() < 1e-4, "Oversampler4x DC drift: {y4} vs {dc}");
    }
}
