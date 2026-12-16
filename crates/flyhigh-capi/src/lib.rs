//! C ABI of the engine for hosts that are not Rust (C / C++ / C# / Python): the layers (ARCHITECTURE.md) behind opaque
//! handles. Built as `flyhigh.dll` / `libflyhigh.so` / `libflyhigh.dylib` (and a static library); the header is
//! `include/flyhigh.h`, the guide `docs/api-c.md`. An engine, its models and every session, stream and generator made
//! from them share state (`Rc`, `RefCell`): one thread at a time for the group; a pacer shares nothing. Errors: a call
//! returns null or -1 and `fh_last_error` holds the message.
//!
//! - core.rs: `fh_engine_*` (the device), `fh_model_*`, `fh_session_*` (two frames in, one frame out)
//! - stream.rs: `fh_stream_*` (frames with timestamps in, intervals out)
//! - pacer.rs: `fh_pacer_*` (what to present on this tick, what to generate)
//! - vulkan.rs: `fh_vk_*`, `fh_*_copy_in` / `fh_*_copy_out` (frames from the host's own Vulkan device)
//! - here: `fh_generator_*`, the CPU convenience over `api::Generator`, and `fh_last_error`
macro_rules! live {
    (mut $p:ident) => {
        if $p.is_null() {
            crate::set_err("null argument");
            return -1;
        }
        // SAFETY: a non-null handle is live and used from one thread at a time, the `# Safety` of every export.
        // Unused where an export is a stub (interop off this platform), checked all the same.
        #[allow(unused_variables)]
        let $p = unsafe { &mut *$p };
    };
    ($p:ident) => {
        if $p.is_null() {
            crate::set_err("null argument");
            return -1;
        }
        // SAFETY: as above.
        #[allow(unused_variables)]
        let $p = unsafe { &*$p };
    };
}

mod core;
mod pacer;
mod stream;
mod vulkan;

pub use core::*;
pub use pacer::*;
pub use stream::*;
pub use vulkan::*;

use flyhigh_engine::api::{Generator, Mode, Options, OutFrame};
use flyhigh_engine::{Blend, Contrail, Engine, Model};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::ffi::{c_char, CString};

thread_local! { static LAST_ERR: RefCell<CString> = RefCell::new(CString::new("").unwrap()); }
pub(crate) fn set_err(e: impl std::fmt::Display) {
    LAST_ERR.with(|l| *l.borrow_mut() = CString::new(e.to_string().replace('\0', " ")).unwrap());
}

/// Runs an exported function's body with a panic turned into `fh_last_error` and `fallback`: a panic that reached the
/// ABI would abort the host's process.
pub fn guard<T>(fallback: T, f: impl FnOnce() -> T) -> T {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(p) => {
            let msg = p
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| p.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "panic".to_string());
            set_err(format!("internal error: {msg}"));
            fallback
        }
    }
}

/// A string into a caller buffer, NUL-terminated; bytes written (without the NUL) or -1 when `cap` is too small.
/// # Safety
/// `buf` points to `cap` writable bytes.
pub(crate) unsafe fn write_json(s: &str, buf: *mut c_char, cap: usize) -> i32 {
    let b = s.as_bytes();
    if b.len() + 1 > cap {
        set_err(format!("buffer too small ({} needed)", b.len() + 1));
        return -1;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), buf as *mut u8, b.len());
        *buf.add(b.len()) = 0;
    }
    b.len() as i32
}

/// The C ABI (`FH_ABI_MAJOR` / `FH_ABI_MINOR` in flyhigh.h). The major changes when a struct's layout or a function's
/// meaning changes, the minor when something is added: a host built for (M, m) runs on (M, m') with m' >= m.
pub const ABI_MAJOR: u32 = 1;
pub const ABI_MINOR: u32 = 11;

/// # Safety
/// `major` and `minor` are null or point to writable `uint32_t`.
#[no_mangle]
pub unsafe extern "C" fn fh_abi_version(major: *mut u32, minor: *mut u32) {
    guard((), || unsafe {
        if !major.is_null() {
            *major = ABI_MAJOR;
        }
        if !minor.is_null() {
            *minor = ABI_MINOR;
        }
    })
}

/// The GPU scheduling priority of the whole process (`set_gpu_priority`): 0 normal, 1 realtime. Returns 1 when set,
/// 0 where the platform has no such control (only Windows has), -1 on error.
#[no_mangle]
pub extern "C" fn fh_set_gpu_priority(priority: u32) -> i32 {
    guard(-1, || {
        let p = match priority {
            0 => flyhigh_engine::GpuPriority::Normal,
            1 => flyhigh_engine::GpuPriority::Realtime,
            other => {
                set_err(format!("unknown GPU priority {other} (0 normal, 1 realtime)"));
                return -1;
            }
        };
        match flyhigh_engine::set_gpu_priority(p) {
            Ok(set) => set as i32,
            Err(e) => {
                set_err(e);
                -1
            }
        }
    })
}

// Every `Fh*Options` struct starts with `size: u32`, the bytes of the host's build of it. A new field is appended at
// or after the old struct's end (explicit padding where alignment would put it in the old tail padding) or takes a
// `reserved` slot, where an older host passes 0, so there 0 must mean the default. An older host's struct is thus a
// prefix of this one and the fields it does not know keep their defaults.

/// Writes the first `size` bytes of `defaults` to `out`, `size` in its first field.
/// # Safety
/// `out` is null or points to `size` writable bytes; `T` is an options struct.
pub(crate) unsafe fn options_init<T: Copy>(out: *mut T, size: usize, defaults: T) -> i32 {
    if out.is_null() {
        set_err("null argument");
        return -1;
    }
    let full = std::mem::size_of::<T>();
    if size < 4 || size > full {
        set_err(format!("options of {size} bytes, this library's struct has {full}: see fh_abi_version"));
        return -1;
    }
    let mut d = defaults;
    unsafe {
        *(&mut d as *mut T as *mut u32) = size as u32;
        std::ptr::copy_nonoverlapping(&d as *const T as *const u8, out as *mut u8, size);
    }
    0
}

/// The host's options up to its `size`; the fields past it keep `defaults`.
/// # Safety
/// `host` points to an options struct of at least the size in its first field.
pub(crate) unsafe fn options_read<T: Copy>(host: *const T, defaults: T) -> Result<T, String> {
    let full = std::mem::size_of::<T>();
    let size = unsafe { (host as *const u32).read() } as usize;
    if size < 4 || size > full {
        return Err(format!("options of {size} bytes, this library's struct has {full}: start from fh_*_options_init"));
    }
    let mut out = defaults;
    unsafe { std::ptr::copy_nonoverlapping(host as *const u8, &mut out as *mut T as *mut u8, size) };
    Ok(out)
}

/// `width` and `height` of a host's options struct whose first fields are `size`, `width`, `height`.
/// # Safety
/// As `options_read`.
pub(crate) unsafe fn options_size_wh(host: *const u32) -> Result<(u32, u32), String> {
    let size = unsafe { host.read() } as usize;
    if size < 12 {
        return Err(format!("options of {size} bytes: start from fh_*_options_init"));
    }
    Ok(unsafe { (host.add(1).read(), host.add(2).read()) })
}

/// Options for `fh_generator_create`; start from `fh_options_init(&o, sizeof o, w, h)`. `k` 1..3 (0 = auto: two, one on
/// the coarse level of precise motion, at most the model's `default_K`); `internal_w/h` 0 = automatic (the 480-line
/// rung for frames above 960 px, else the frame size); `mode` 0 = realtime, 1 = video (one frame of lookahead);
/// `repair` 0/1/2 (default 0); `cadence` 0/1 (video only); `render_sampling` 0 = the model's, 1 = bilinear, 2 =
/// bicubic; `keep_static` 0/1 static protection (HUD, logos); `static_frames` unchanged frames before protecting (0 =
/// default 8); `static_tolerance` levels still counted as unchanged (default 4); `fast_render` 1 = texture-sampled
/// render (same quality, cheaper per generated frame); `linear_t` 1 = the t-dependent network once per pair (with
/// fast_render); `blend`, `skip_pin` and `contrail` (ABI 1.11) as in `FhSessionOptions`, realtime only (a generator
/// has no camera warp, so `contrail` 0 bends as 1 does).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FhOptions {
    pub size: u32,
    pub width: u32,
    pub height: u32,
    pub k: u32,
    pub internal_w: u32,
    pub internal_h: u32,
    pub mode: u32,
    pub repair: u32,
    pub cadence: u32,
    pub render_sampling: u32,
    pub keep_static: u32,
    pub static_frames: u32,
    pub static_tolerance: u32,
    pub fast_render: u32,
    pub linear_t: u32,
    pub blend: u32,
    pub skip_pin: u32,
    pub contrail: u32,
}

pub(crate) fn blend_code(b: Blend) -> u32 {
    match b {
        Blend::FhV1 => 0,
        Blend::Decisive => 1,
        Blend::Soft => 2,
    }
}

pub(crate) fn blend_from(code: u32) -> Result<Blend, String> {
    match code {
        0 => Ok(Blend::FhV1),
        1 => Ok(Blend::Decisive),
        2 => Ok(Blend::Soft),
        b => Err(format!("unknown blend {b} (0 fh_v1, 1 decisive, 2 soft)")),
    }
}

pub(crate) fn contrail_code(c: Contrail) -> u32 {
    match c {
        Contrail::Mouse => 0,
        Contrail::On => 1,
        Contrail::Off => 2,
    }
}

pub(crate) fn contrail_from(code: u32) -> Result<Contrail, String> {
    match code {
        0 => Ok(Contrail::Mouse),
        1 => Ok(Contrail::On),
        2 => Ok(Contrail::Off),
        c => Err(format!("unknown contrail {c} (0 mouse, 1 on, 2 off)")),
    }
}

pub struct FhGenerator {
    engine: flyhigh_engine::api::Engine,
    gen: Generator,
    pending: VecDeque<OutFrame>,
}

#[no_mangle]
pub extern "C" fn fh_last_error() -> *const c_char {
    LAST_ERR.with(|l| l.borrow().as_ptr())
}

/// The defaults for frames of `width` x `height` into the first `size` bytes of `out`; 0, or -1 when `size` is not one
/// this library knows.
/// # Safety
/// `out` is null or points to `size` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn fh_options_init(out: *mut FhOptions, size: usize, width: u32, height: u32) -> i32 {
    guard(-1, || unsafe { options_init(out, size, fh_options_default(width, height)) })
}

#[no_mangle]
pub extern "C" fn fh_options_default(width: u32, height: u32) -> FhOptions {
    let o = Options::new(width, height);
    let (iw, ih) = o.internal.unwrap_or((0, 0));
    FhOptions {
        size: std::mem::size_of::<FhOptions>() as u32,
        width,
        height,
        k: o.k,
        internal_w: iw,
        internal_h: ih,
        mode: 0,
        repair: o.repair,
        cadence: 0,
        render_sampling: 0,
        keep_static: 1,
        static_frames: o.static_frames,
        static_tolerance: o.static_tolerance,
        fast_render: 0,
        linear_t: 0,
        blend: blend_code(o.blend),
        skip_pin: u32::from(!o.pin),
        contrail: contrail_code(o.contrail),
    }
}

/// The CPU generator of `m` on `e`: frames in and out as RGBA8 bytes. NULL on error.
/// # Safety
/// `e` and `m` are live handles; `o` points to a valid `FhOptions`.
#[no_mangle]
pub unsafe extern "C" fn fh_generator_create(
    e: *const Engine,
    m: *const Model,
    o: *const FhOptions,
) -> *mut FhGenerator {
    guard(std::ptr::null_mut(), || {
        if e.is_null() || m.is_null() || o.is_null() {
            set_err("null argument");
            return std::ptr::null_mut();
        }
        let (e, m) = unsafe { (&*e, &*m) };
        let refuse = |message: String| {
            set_err(message);
            std::ptr::null_mut()
        };
        let read =
            unsafe { options_size_wh(o as *const u32).and_then(|(w, h)| options_read(o, fh_options_default(w, h))) };
        let o = match read {
            Ok(o) => o,
            Err(err) => return refuse(err),
        };
        let mut opts = Options::new(o.width, o.height);
        if o.k > 0 {
            opts.k = o.k;
        }
        if o.internal_w > 0 && o.internal_h > 0 {
            opts.internal = Some((o.internal_w, o.internal_h));
        }
        opts.mode = match o.mode {
            0 => Mode::Realtime,
            1 => Mode::Video,
            m => return refuse(format!("unknown mode {m} (0 realtime, 1 video)")),
        };
        if o.repair > 2 {
            return refuse(format!("unknown repair {} (0 off, 1 safe, 2 aggressive)", o.repair));
        }
        opts.repair = o.repair;
        opts.cadence = o.cadence != 0;
        opts.cubic = match o.render_sampling {
            0 => None,
            1 => Some(false),
            2 => Some(true),
            s => return refuse(format!("unknown render_sampling {s} (0 the model's, 1 bilinear, 2 bicubic)")),
        };
        opts.keep_static = o.keep_static != 0;
        if o.static_frames > 0 {
            opts.static_frames = o.static_frames;
        }
        opts.static_tolerance = o.static_tolerance;
        opts.fast_render = o.fast_render != 0;
        opts.linear_t = o.linear_t != 0;
        opts.blend = match blend_from(o.blend) {
            Ok(b) => b,
            Err(err) => return refuse(err),
        };
        opts.pin = o.skip_pin == 0;
        opts.contrail = match contrail_from(o.contrail) {
            Ok(c) => c,
            Err(err) => return refuse(err),
        };
        let engine = flyhigh_engine::api::Engine::from_core(e, m);
        match Generator::new(&engine, opts) {
            Ok(gen) => Box::into_raw(Box::new(FhGenerator { engine, gen, pending: VecDeque::new() })),
            Err(err) => {
                set_err(err);
                std::ptr::null_mut()
            }
        }
    })
}
/// # Safety
/// `g` is null or a handle from `fh_generator_create` that is not used afterwards.
#[no_mangle]
pub unsafe extern "C" fn fh_generator_destroy(g: *mut FhGenerator) {
    guard((), || {
        if !g.is_null() {
            unsafe {
                drop(Box::from_raw(g));
            }
        }
    })
}

/// Push one source frame (RGBA8, width*height*4 bytes). Returns the number of output frames now queued (pop them
/// in order before the next push), or -1.
/// # Safety
/// `g` is a live handle; `rgba` points to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn fh_generator_push(g: *mut FhGenerator, rgba: *const u8, len: usize, factor: u32) -> i32 {
    guard(-1, || {
        if g.is_null() || rgba.is_null() {
            set_err("null argument");
            return -1;
        }
        let g = unsafe { &mut *g };
        let frame = unsafe { std::slice::from_raw_parts(rgba, len) };
        match g.gen.push(&g.engine, frame, factor) {
            Ok(outs) => {
                g.pending.extend(outs);
                g.pending.len() as i32
            }
            Err(err) => {
                set_err(err);
                -1
            }
        }
    })
}

/// Realtime: push one source frame and generate the in-betweens at the `n` phases in `phases`, each in (0, 1). Returns
/// the number of output frames now queued, or -1.
/// # Safety
/// `g` is a live handle; `rgba` points to `len` readable bytes; `phases` points to `n` floats (may be null when n = 0).
#[no_mangle]
pub unsafe extern "C" fn fh_generator_push_at(
    g: *mut FhGenerator,
    rgba: *const u8,
    len: usize,
    phases: *const f32,
    n: usize,
) -> i32 {
    guard(-1, || {
        if g.is_null() || rgba.is_null() || (phases.is_null() && n > 0) {
            set_err("null argument");
            return -1;
        }
        let g = unsafe { &mut *g };
        let frame = unsafe { std::slice::from_raw_parts(rgba, len) };
        let phases = if n == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(phases, n) } };
        match g.gen.push_at(&g.engine, frame, phases) {
            Ok(outs) => {
                g.pending.extend(outs);
                g.pending.len() as i32
            }
            Err(err) => {
                set_err(err);
                -1
            }
        }
    })
}

/// Pop the next output frame into `rgba` (cap >= width*height*4). Returns 1 with `phase` / `real` filled, 0 when the
/// queue is empty, -1 on error.
/// # Safety
/// `g` is a live handle; `rgba` points to `cap` writable bytes; `phase` and `real` are null or writable.
#[no_mangle]
pub unsafe extern "C" fn fh_generator_pop(
    g: *mut FhGenerator,
    rgba: *mut u8,
    cap: usize,
    phase: *mut f32,
    real: *mut i32,
) -> i32 {
    guard(-1, || {
        if g.is_null() || rgba.is_null() {
            set_err("null argument");
            return -1;
        }
        let g = unsafe { &mut *g };
        let Some(f) = g.pending.pop_front() else {
            return 0;
        };
        if f.rgba.len() > cap {
            set_err(format!("output buffer too small ({} needed)", f.rgba.len()));
            g.pending.push_front(f);
            return -1;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(f.rgba.as_ptr(), rgba, f.rgba.len());
            if !phase.is_null() {
                *phase = f.phase;
            }
            if !real.is_null() {
                *real = f.real as i32;
            }
        }
        1
    })
}

/// Pushes until the first push that queues frames: 1 (realtime) or 3 (video).
/// # Safety
/// `g` is null or a live handle.
#[no_mangle]
pub unsafe extern "C" fn fh_generator_warmup(g: *const FhGenerator) -> i32 {
    guard(-1, || {
        if g.is_null() {
            return -1;
        }
        unsafe { &*g }.gen.warmup() as i32
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_older_hosts_struct_keeps_the_defaults_past_its_size() {
        let defaults = fh_pacer_options_default();
        let mut host = defaults;
        host.factor = 3;
        host.low_latency = 1;
        host.size = std::mem::offset_of!(FhPacerOptions, low_latency) as u32;
        let read = unsafe { options_read(&host, defaults) }.unwrap();
        assert_eq!((read.factor, read.low_latency), (3, defaults.low_latency));

        host.spread = 0.5;
        host.size = std::mem::offset_of!(FhPacerOptions, spread) as u32;
        let read = unsafe { options_read(&host, defaults) }.unwrap();
        assert_eq!((read.low_latency, read.spread), (1, defaults.spread));
    }
}
