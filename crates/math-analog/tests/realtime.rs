//! Realtime-contract tests with thread-scoped allocation counting.

use math_audio_analog::{AnalogModel, AnalogProcessor, ProcessSpec};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Mutex;
mod audit_support;

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}

struct ThreadScopedAlloc;

unsafe impl GlobalAlloc for ThreadScopedAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK_THIS_THREAD.try_with(Cell::get).unwrap_or(false) {
            unsafe { INSTRUMENTED_SYSTEM.alloc(layout) }
        } else {
            unsafe { System.alloc(layout) }
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if TRACK_THIS_THREAD.try_with(Cell::get).unwrap_or(false) {
            unsafe { INSTRUMENTED_SYSTEM.dealloc(ptr, layout) }
        } else {
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACK_THIS_THREAD.try_with(Cell::get).unwrap_or(false) {
            unsafe { INSTRUMENTED_SYSTEM.alloc_zeroed(layout) }
        } else {
            unsafe { System.alloc_zeroed(layout) }
        }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACK_THIS_THREAD.try_with(Cell::get).unwrap_or(false) {
            unsafe { INSTRUMENTED_SYSTEM.realloc(ptr, layout, new_size) }
        } else {
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }
}

#[global_allocator]
static GLOBAL: ThreadScopedAlloc = ThreadScopedAlloc;

/// Serializes measured regions so only one test thread enables
/// `TRACK_THIS_THREAD` against `INSTRUMENTED_SYSTEM` at a time, while sibling
/// test-harness threads never contaminate the counter.
static ALLOC_LOCK: Mutex<()> = Mutex::new(());

struct TrackScope;

impl TrackScope {
    fn enter() -> Self {
        TRACK_THIS_THREAD.with(|flag| flag.set(true));
        Self
    }
}

impl Drop for TrackScope {
    fn drop(&mut self) {
        TRACK_THIS_THREAD.with(|flag| flag.set(false));
    }
}

#[test]
fn representative_processing_does_not_allocate_after_prepare() {
    let _guard = ALLOC_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut cases = Vec::new();
    for channels in [1, 2, 6, 12] {
        for model_id in 0..=AnalogModel::TONE_STACK_ID {
            let spec = ProcessSpec::new(48_000.0, channels, 256);
            let mut model = AnalogModel::from_id(model_id).expect("stable model id");
            audit_support::drive_model(&mut model, 6.0);
            model.prepare(spec).expect("valid process spec");
            let block = vec![0.0_f32; channels * 256];
            // The very first callback after prepare is inside the measured region.
            cases.push((model, block, channels));
        }
    }

    for (index, (model, block, channels)) in cases.iter_mut().enumerate() {
        let region = Region::new(&INSTRUMENTED_SYSTEM);
        let _track = TrackScope::enter();
        for iteration in 0..8 {
            if iteration == 3 {
                audit_support::drive_model(model, 24.0);
            }
            if iteration == 4 {
                model.reset();
            }
            for frames in [32, 64, 128, 256] {
                let active = &mut block[..frames * *channels];
                audit_support::fill_input(active, *channels, iteration);
                model.process_interleaved(active, frames).unwrap();
            }
        }
        let stats = region.change();
        drop(_track);
        assert_eq!(
            stats.allocations, 0,
            "audio processing allocated in case {index}: {stats:?}"
        );
        assert_eq!(
            stats.reallocations, 0,
            "audio processing reallocated in case {index}: {stats:?}"
        );
    }
}

#[test]
fn live_structural_updates_do_not_allocate_on_prepared_models() {
    let _guard = ALLOC_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    use math_audio_analog::{
        ConsolePreampModel, DefectConfig, DiodeClipperModel, HammersteinModel,
        HammersteinPreFilter, TapeEqCurve, TapeEqPoint, TapeModel, ToneStackModel,
        TransformerModel, TriodeStageModel,
    };
    use math_audio_iir_fir::BiquadFilterType;

    let spec = ProcessSpec::new(48_000.0, 2, 128);
    let mut block = vec![0.25_f32; 2 * 128];

    // Pre-build owned configs outside the measured zero-allocation region.
    let pre_hp = HammersteinPreFilter::new(BiquadFilterType::Highpass, 120.0, 0.707, 0.0).unwrap();
    let pre_shelf =
        HammersteinPreFilter::new(BiquadFilterType::Highshelf, 4_000.0, 0.707, 2.5).unwrap();
    let defect_on = DefectConfig {
        wow_depth_samples: 1.5,
        flutter_depth_samples: 0.5,
        noise_floor: 1e-4,
        hum_amplitude: 1e-4,
        crosstalk: 0.05,
        ..DefectConfig::default()
    };
    let defect_off = DefectConfig::default();
    let eq_curve_a = TapeEqCurve::new(&[
        TapeEqPoint {
            frequency_hz: 40.0,
            gain_db: 2.0,
        },
        TapeEqPoint {
            frequency_hz: 12_000.0,
            gain_db: -2.0,
        },
    ])
    .unwrap();
    let eq_curve_b = TapeEqCurve::new(&[
        TapeEqPoint {
            frequency_hz: 60.0,
            gain_db: -1.5,
        },
        TapeEqPoint {
            frequency_hz: 10_000.0,
            gain_db: 1.5,
        },
    ])
    .unwrap();

    // Prepare all models before measuring allocations.
    let mut hammerstein = HammersteinModel::generic_coloration().unwrap();
    hammerstein.prepare(spec).unwrap();
    let mut tape = TapeModel::new();
    tape.prepare(spec).unwrap();
    let mut transformer = TransformerModel::new();
    transformer.prepare(spec).unwrap();
    let mut preamp = ConsolePreampModel::new();
    preamp.prepare(spec).unwrap();
    let mut diode = DiodeClipperModel::new();
    diode.prepare(spec).unwrap();
    let mut triode = TriodeStageModel::new();
    triode.prepare(spec).unwrap();
    let mut tonestack = ToneStackModel::new();
    tonestack.prepare(spec).unwrap();

    let region = Region::new(&INSTRUMENTED_SYSTEM);
    let _track = TrackScope::enter();

    // HammersteinModel::set_pre_filter on already-prepared processor (GAP-ANA-03)
    hammerstein.set_pre_filter(Some(pre_hp));
    hammerstein.process_interleaved(&mut block, 128).unwrap();
    hammerstein.set_pre_filter(Some(pre_shelf));
    hammerstein.process_interleaved(&mut block, 128).unwrap();
    hammerstein.set_pre_filter(None);
    hammerstein.process_interleaved(&mut block, 128).unwrap();

    // TapeModel::set_tape_eq_curve and set_defects on prepared processor (GAP-ANA-08)
    tape.set_tape_eq_curve(Some(eq_curve_a)).unwrap();
    tape.set_defects(defect_on).unwrap();
    tape.process_interleaved(&mut block, 128).unwrap();
    tape.set_tape_eq_curve(Some(eq_curve_b)).unwrap();
    tape.set_defects(defect_off).unwrap();
    tape.process_interleaved(&mut block, 128).unwrap();
    tape.set_tape_eq_curve(None).unwrap();
    tape.process_interleaved(&mut block, 128).unwrap();

    // set_defects on the other five models with DefectConfig (GAP-ANA-08)
    transformer.set_defects(defect_on).unwrap();
    transformer.process_interleaved(&mut block, 128).unwrap();
    transformer.set_defects(defect_off).unwrap();

    preamp.set_defects(defect_on).unwrap();
    preamp.process_interleaved(&mut block, 128).unwrap();
    preamp.set_defects(defect_off).unwrap();

    diode.set_defects(defect_on).unwrap();
    diode.process_interleaved(&mut block, 128).unwrap();
    diode.set_defects(defect_off).unwrap();

    triode.set_defects(defect_on).unwrap();
    triode.process_interleaved(&mut block, 128).unwrap();
    triode.set_defects(defect_off).unwrap();

    tonestack.set_defects(defect_on).unwrap();
    tonestack.process_interleaved(&mut block, 128).unwrap();
    tonestack.set_defects(defect_off).unwrap();

    let stats = region.change();
    drop(_track);
    assert_eq!(
        stats.allocations, 0,
        "live structural parameter update allocated on prepared model: {stats:?}"
    );
    assert_eq!(
        stats.reallocations, 0,
        "live structural parameter update reallocated on prepared model: {stats:?}"
    );
}
