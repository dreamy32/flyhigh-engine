//! What any host of a capture, a player or a game stream asks of the engine around its frames: the release version,
//! the adapters it would run on, a lost device, what a stream costs before and while it runs, and the stream calls a
//! display loop makes without waiting for the GPU. Threads and errors: the crate documentation.
use crate::core::{fh_engine_options_default, session_options_read, FhEngineOptions, FhSessionOptions};
use crate::stream::{fh_stream_options_default, FhClassification, FhStreamOptions};
use crate::{guard, options_read, set_err, set_err_code, write_json, FH_ERROR_DEVICE_LOST};
use flyhigh_engine::stream::{Classification, IntervalKind, Stream};
use flyhigh_engine::{Costs, Engine, Model};
use std::ffi::c_char;

/// The engine's release version ("0.25.1"), NUL-terminated, static.
#[no_mangle]
pub extern "C" fn fh_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

/// The adapters `fh_engine_create` would try with `options` (NULL = the defaults), in the order it tries them, as a
/// JSON array of `AdapterEntry` (selector, name, backend, device_type, vendor, device, luid, uuid); bytes written or
/// -1.
/// # Safety
/// `o` is null or points to a valid `FhEngineOptions`; `buf` points to `cap` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn fh_adapters_json(o: *const FhEngineOptions, buf: *mut c_char, cap: usize) -> i32 {
    guard(-1, || {
        if buf.is_null() {
            set_err("null argument");
            return -1;
        }
        let opts = if o.is_null() {
            Ok(flyhigh_engine::EngineOptions::default())
        } else {
            unsafe { options_read(o, fh_engine_options_default()).and_then(|o| o.to_rust()) }
        };
        let list = opts.and_then(|o| flyhigh_engine::adapter_order(&o).map_err(|e| format!("{e:#}")));
        match list.and_then(|l| serde_json::to_string(&l).map_err(|e| e.to_string())) {
            Ok(s) => unsafe { write_json(&s, buf, cap) },
            Err(err) => {
                set_err(err);
                -1
            }
        }
    })
}

/// 1 when the engine's device is lost (`fh_last_error` holds why, `fh_last_error_code` is `FH_ERROR_DEVICE_LOST`):
/// destroy everything made on it and the engine, and create a new one. 0 while it works, -1 for a null engine.
/// # Safety
/// `e` is a live handle.
#[no_mangle]
pub unsafe extern "C" fn fh_engine_lost(e: *const Engine) -> i32 {
    guard(-1, || {
        if e.is_null() {
            set_err("null argument");
            return -1;
        }
        match unsafe { &*e }.lost() {
            Some(why) => {
                set_err_code(FH_ERROR_DEVICE_LOST, format!("the GPU device is lost ({why}): create a new engine"));
                1
            }
            None => 0,
        }
    })
}

/// What a stream costs: GPU milliseconds of its pair stage with the work once a pair before its first in-between and
/// of one in-between (NaN when not measured), the bytes of GPU memory it reserves.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FhCosts {
    pub pair_ms: f64,
    pub mid_ms: f64,
    pub bytes: u64,
}

fn costs(c: Costs) -> FhCosts {
    FhCosts { pair_ms: c.pair_ms.unwrap_or(f64::NAN), mid_ms: c.mid_ms.unwrap_or(f64::NAN), bytes: c.bytes }
}

/// What a stream of `m` with these options would cost on `e`'s device (`Engine::estimate`): the GPU times a stream with
/// the same options measured here (`fh_stream_measure_costs`, `fh_stream_gpu_times`), NaN when none has, and the memory
/// it reserves. `so` as `fh_stream_create` takes it; `o` NULL = the default stream options. 0 or -1.
/// # Safety
/// `e` and `m` are live handles; `so` and `o` (unless null) point to valid option structs; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn fh_engine_estimate(
    e: *const Engine,
    m: *const Model,
    so: *const FhSessionOptions,
    o: *const FhStreamOptions,
    out: *mut FhCosts,
) -> i32 {
    guard(-1, || {
        live!(e);
        live!(m);
        unsafe { estimate(e, std::slice::from_ref(m), so, o, out) }
    })
}

/// `fh_engine_estimate` for a stream of a ladder of `count` models (`Engine::estimate_ladder`): the costs of the model
/// it starts on, the one whose stage a warm-up with these options kept on this device, else `models[0]`. 0 or -1.
/// # Safety
/// `e` is a live handle, `models` points to `count` live model handles; the rest as for `fh_engine_estimate`.
#[no_mangle]
pub unsafe extern "C" fn fh_engine_estimate_ladder(
    e: *const Engine,
    models: *const *const Model,
    count: usize,
    so: *const FhSessionOptions,
    o: *const FhStreamOptions,
    out: *mut FhCosts,
) -> i32 {
    guard(-1, || {
        live!(e);
        let handles =
            if models.is_null() || count == 0 { &[] } else { unsafe { std::slice::from_raw_parts(models, count) } };
        if handles.is_empty() || handles.iter().any(|m| m.is_null()) {
            set_err("no model, or a null one");
            return -1;
        }
        let list: Vec<Model> = handles.iter().map(|&m| unsafe { (*m).clone() }).collect();
        unsafe { estimate(e, &list, so, o, out) }
    })
}

unsafe fn estimate(
    e: &Engine,
    models: &[Model],
    so: *const FhSessionOptions,
    o: *const FhStreamOptions,
    out: *mut FhCosts,
) -> i32 {
    if so.is_null() || out.is_null() {
        set_err("null argument");
        return -1;
    }
    let stream = if o.is_null() {
        fh_stream_options_default().to_rust()
    } else {
        unsafe { options_read(o, fh_stream_options_default()) }.and_then(|o| o.to_rust())
    };
    let opts = unsafe { session_options_read(so) }.and_then(|s| s.to_rust()).and_then(|s| stream.map(|st| (s, st)));
    match opts.and_then(|(s, st)| e.estimate_ladder(models, &s, &st).map_err(|err| format!("{err:#}"))) {
        Ok(c) => {
            unsafe { *out = costs(c) };
            0
        }
        Err(err) => {
            set_err(err);
            -1
        }
    }
}

/// Measures the stream's pair stage and one in-between on its current stage and remembers them for
/// `fh_engine_estimate` (`Stream::measure_costs`): about half a second of GPU work, waited for; ends with a reset, so
/// call it after `fh_stream_warm_up`, before the first real frame. 0 or -1.
/// # Safety
/// `s` is a live handle created on `e`; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn fh_stream_measure_costs(s: *mut Stream, e: *const Engine, out: *mut FhCosts) -> i32 {
    guard(-1, || {
        live!(mut s);
        live!(e);
        if out.is_null() {
            set_err("null argument");
            return -1;
        }
        match s.measure_costs(e.gpu()) {
            Ok(c) => {
                unsafe { *out = costs(c) };
                0
            }
            Err(err) => {
                set_err(err);
                -1
            }
        }
    })
}

/// `fh_stream_measure_costs` in steps (`Stream::measure_costs_begin`): then `fh_stream_measure_costs_step` until it
/// returns 2. 0 or -1.
/// # Safety
/// `s` is a live handle created on `e`.
#[no_mangle]
pub unsafe extern "C" fn fh_stream_measure_costs_begin(s: *mut Stream, e: *const Engine) -> i32 {
    guard(-1, || {
        live!(mut s);
        live!(e);
        match s.measure_costs_begin(e.gpu()) {
            Ok(()) => 0,
            Err(err) => {
                set_err(err);
                -1
            }
        }
    })
}

/// One step of the measurement (`Stream::measure_costs_step`): 0 waiting on the GPU, 1 worked, 2 done with `out`
/// filled as `fh_stream_measure_costs` fills it, -1 error.
/// # Safety
/// `s` is a live handle created on `e`; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn fh_stream_measure_costs_step(s: *mut Stream, e: *const Engine, out: *mut FhCosts) -> i32 {
    guard(-1, || {
        live!(mut s);
        live!(e);
        if out.is_null() {
            set_err("null argument");
            return -1;
        }
        let step = crate::stream::progress(s.measure_costs_step(e.gpu()));
        if step == 2 {
            unsafe { *out = costs(s.report().costs) };
        }
        step
    })
}

/// The GPU times `fh_stream_gpu_times` has back: the latest pair stage's and in-between's milliseconds (NaN before
/// the first) and how many of each came back so far.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FhGpuTimes {
    pub pair_ms: f64,
    pub mid_ms: f64,
    pub pairs: u64,
    pub mids: u64,
}

/// From now on the stream's pushes and in-betweens go out under timestamp queries (1) or not (0, the default), for
/// `fh_stream_gpu_times`. 0 or -1.
/// # Safety
/// `s` is a live handle.
#[no_mangle]
pub unsafe extern "C" fn fh_stream_set_gpu_timing(s: *mut Stream, on: u32) -> i32 {
    guard(-1, || {
        live!(mut s);
        s.set_gpu_timing(on != 0);
        0
    })
}

/// The GPU times of the pushes and in-betweens timed so far that have come back, without waiting
/// (`Stream::gpu_times`): pass each new one to `fh_pacer_cost_sample`. 0 or -1.
/// # Safety
/// `s` is a live handle created on `e`; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn fh_stream_gpu_times(s: *mut Stream, e: *const Engine, out: *mut FhGpuTimes) -> i32 {
    guard(-1, || {
        live!(mut s);
        live!(e);
        if out.is_null() {
            set_err("null argument");
            return -1;
        }
        let t = s.gpu_times(e.gpu());
        unsafe {
            *out = FhGpuTimes {
                pair_ms: t.pair_ms.unwrap_or(f64::NAN),
                mid_ms: t.mid_ms.unwrap_or(f64::NAN),
                pairs: t.pairs,
                mids: t.mids,
            }
        };
        0
    })
}

/// `fh_stream_classify` without the wait: starts the classification of the pair (`previous`, `slot`) for
/// `fh_stream_classified`. 1 started, 0 the stream has no classifier or every readback is in flight (take the pair as
/// motion), -1 error (the one begun before is not back yet).
/// # Safety
/// `s` is a live handle created on `e`.
#[no_mangle]
pub unsafe extern "C" fn fh_stream_classify_begin(s: *mut Stream, e: *const Engine, previous: u32, slot: u32) -> i32 {
    guard(-1, || {
        live!(mut s);
        live!(e);
        if !s.has_input(previous as usize) || !s.has_input(slot as usize) {
            set_err("bad input slot");
            return -1;
        }
        match s.classify_begin(e.gpu(), previous as usize, slot as usize) {
            Ok(started) => started as i32,
            Err(err) => {
                set_err(err);
                -1
            }
        }
    })
}

/// The classification `fh_stream_classify_begin` started, without waiting: 1 back (`out` filled), 0 still on its way
/// (ask again, on the next display tick), -1 error or none started.
/// # Safety
/// `s` is a live handle created on `e`; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn fh_stream_classified(s: *mut Stream, e: *const Engine, out: *mut FhClassification) -> i32 {
    guard(-1, || {
        live!(mut s);
        live!(e);
        if out.is_null() {
            set_err("null argument");
            return -1;
        }
        let Some(done) = s.classified(e.gpu()) else {
            return 0;
        };
        match done {
            Ok(c) => {
                unsafe { *out = classification(&c) };
                1
            }
            Err(err) => {
                set_err(err);
                -1
            }
        }
    })
}

fn classification(c: &Classification) -> FhClassification {
    FhClassification {
        kind: match c.kind {
            IntervalKind::Motion => 0,
            IntervalKind::Cut => 1,
            IntervalKind::Hold => 2,
        },
        mean: c.mean,
        max: c.max,
        black: c.black as u32,
        motion: c.motion,
    }
}

/// The kernels compiled on the engine's device so far (`Engine::compiled_kernels`), a JSON array of names in sorted
/// order: what a host records after a warm-up to `fh_engine_precompile` at its next start. Bytes written or -1.
/// # Safety
/// `e` is a live handle; `buf` points to `cap` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn fh_engine_compiled_kernels_json(e: *const Engine, buf: *mut c_char, cap: usize) -> i32 {
    guard(-1, || {
        live!(e);
        if buf.is_null() {
            set_err("null argument");
            return -1;
        }
        let mut names = e.compiled_kernels();
        names.sort_unstable();
        match serde_json::to_string(&names) {
            Ok(s) => unsafe { write_json(&s, buf, cap) },
            Err(err) => {
                set_err(err);
                -1
            }
        }
    })
}

/// Compiles the `count` named kernels not compiled yet (`Engine::precompile`): a name compiled already, or one this
/// version does not know, is skipped. How many it compiled, or -1.
/// # Safety
/// `e` is a live handle; `names` points to `count` NUL-terminated strings (or is null with `count` 0).
#[no_mangle]
pub unsafe extern "C" fn fh_engine_precompile(e: *const Engine, names: *const *const c_char, count: usize) -> i32 {
    guard(-1, || {
        live!(e);
        if names.is_null() && count > 0 {
            set_err("null argument");
            return -1;
        }
        let ptrs = if count == 0 { &[] } else { unsafe { std::slice::from_raw_parts(names, count) } };
        let mut list = Vec::with_capacity(count);
        for &p in ptrs {
            if p.is_null() {
                set_err("null name");
                return -1;
            }
            match unsafe { std::ffi::CStr::from_ptr(p) }.to_str() {
                Ok(name) => list.push(name),
                Err(_) => {
                    set_err("a name that is not UTF-8");
                    return -1;
                }
            }
        }
        e.precompile(&list) as i32
    })
}
