//! The Core over C: `fh_engine_*` (the device), `fh_model_*`, `fh_session_*` (two frames in, one frame out, CPU RGBA8
//! frames; GPU textures through the import calls). Threads and errors: the crate documentation.
use crate::{guard, options_init, options_read, options_size_wh, set_err, write_json};
use flyhigh_engine::{
    Anchor, Encoding, Engine, EngineOptions, FrameFormat, Frames, Internal, Model, PreciseMotion, RenderSampling,
    Session, SessionOptions, StaticProtection,
};
use std::ffi::{c_char, CStr};

/// Options for `fh_engine_create`; start from `fh_engine_options_init(&o, sizeof o)`. `backend` 0 = automatic, 1 Vulkan,
/// 2 DX12, 3 Metal, 4 OpenGL; `tensor_cores` 1 = cooperative-matrix kernels on NVIDIA over Vulkan; `autotune` 1 = time
/// the conv kernels per shape when a session is built; `adapter` NULL = the high-performance GPU, else a selector as
/// `EngineOptions::adapter` ("#1", "10de:2803", "4060", "low-power"); `precision` 0 automatic, 1 f16, 2 f32;
/// `tune_cache` NULL or a directory where the autotune results persist; `compact_memory` 1 = small allocator blocks;
/// `dxc_path` NULL or where `dxcompiler.dll` lives (Windows DX12; NULL = beside the library, then the DLL search path).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FhEngineOptions {
    pub size: u32,
    pub backend: u32,
    pub tensor_cores: u32,
    pub autotune: u32,
    pub adapter: *const c_char,
    pub precision: u32,
    pub tune_cache: *const c_char,
    pub compact_memory: u32,
    pub dxc_path: *const c_char,
}

impl FhEngineOptions {
    /// # Safety
    /// `adapter`, `tune_cache` and `dxc_path` are null or NUL-terminated strings.
    pub unsafe fn to_rust(&self) -> Result<EngineOptions, String> {
        let backend = match self.backend {
            0 => None,
            1 => Some(wgpu::Backends::VULKAN),
            2 => Some(wgpu::Backends::DX12),
            3 => Some(wgpu::Backends::METAL),
            4 => Some(wgpu::Backends::GL),
            b => return Err(format!("unknown backend {b} (0 auto, 1 vulkan, 2 dx12, 3 metal, 4 gl)")),
        };
        let precision = match self.precision {
            0 => flyhigh_engine::Precision::Auto,
            1 => flyhigh_engine::Precision::F16,
            2 => flyhigh_engine::Precision::F32,
            p => return Err(format!("unknown precision {p} (0 auto, 1 f16, 2 f32)")),
        };
        let text =
            |p: *const c_char| (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().to_string());
        Ok(EngineOptions {
            backend,
            tensor_cores: self.tensor_cores != 0,
            autotune: self.autotune != 0,
            adapter: text(self.adapter),
            precision,
            tune_cache: text(self.tune_cache).map(Into::into),
            compact_memory: self.compact_memory != 0,
            dxc_path: text(self.dxc_path).map(Into::into),
        })
    }
}

/// Options for `fh_session_create`; start from `fh_session_options_init(&o, sizeof o, w, h)`. `internal_w/h` 0, 0 =
/// automatic (the 480-line rung above 960 px, else the frame), the frame size = the frame; `k` 1..3, 0 = auto;
/// `repair` 0..2; `render` 0 = the model's sampler, 1 bilinear, 2 bicubic; `keep_static` 1 = static protection with
/// `static_frames` (default 8) and `static_tolerance` (default 4); `fast_render` 1 = render from the source textures;
/// `linear_t` 1 = with fast_render, the t-dependent network once per pair; `keep_maps` 1 = keep the repair maps (the
/// Stream's cadence); `tune` NULL or the autotune table text; `nearest_source` 1 = the nearer source frame where the
/// warps disagree over a region (exact render only), `precise_motion` 1 = two-level motion above 960 px, 2 = auto: a
/// stream keeps it when its pair fits `precise_budget_ms` (measured at `fh_stream_warm_up`; 0 = the default);
/// `precise_iterations` 1..3 refinements of precise motion, where auto starts (0 = three); `skip_refine` 1 leaves the
/// residual head of the t-dependent network out (0 runs it); `static_cell` 2 = static protection on 2 x 2 cells (fast
/// render only, 0 or 1 = each pixel); `blend` 0 = FH_V1 (with fast_render, else soft), 1 decisive, 2 soft; `skip_pin`
/// 1 = no FH_Pin (fast_render only); `contrail` (FH_Contrail) 0 = mouse (a learned bend fades out on large moves while
/// the camera warp is on), 1 on, 2 off. A stream in video mode leaves the last three out. `source_fps` and `factor`:
/// the source's frame rate and the frames shown per source frame the budget of `precise_motion` 2 and `k` 0 is for (0,
/// 0 = 60 fps and x2). `static_anchor` (FH_Anchor, with static protection and fast_render) 0 = auto: all of it where
/// `precise_motion` 2 or `k` 0 time it (the stage search gives it up before a smaller network), else the dense contours
/// of overlays the world shows through; 1 = all of it, never given up; 2 = the dense contours; 3 = off.
/// `frame_format` 0 = rgba8, 1 = rgba16float, 2 = rgb10a2unorm, the texels of the frames in and
/// out; `encoding` 0 = sRGB, 1 = linear (scRGB), 2 = PQ BT.2020; `sdr_white` where SDR white sits (a linear value, PQ
/// nits; 0 = 1.0 and 203); `headroom` how far the content goes above SDR white (0 = 16; 1 = SDR content, treated
/// exactly as SDR frames).
/// `crosswind` (FH_Crosswind) 1 = with fast_render and linear_t, rows alike scrolled more than a row a frame take
/// the shift of the whole picture the regions around them agree on; `vernier` (FH_Vernier) 1 = with fast_render and
/// linear_t, the motion moved by a step of a fraction of a pixel where the warped frames still differ (0 = off, the
/// default).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FhSessionOptions {
    pub size: u32,
    pub width: u32,
    pub height: u32,
    pub internal_w: u32,
    pub internal_h: u32,
    pub k: u32,
    pub repair: u32,
    pub render: u32,
    pub keep_static: u32,
    pub static_frames: u32,
    pub static_tolerance: u32,
    pub fast_render: u32,
    pub linear_t: u32,
    pub keep_maps: u32,
    pub protection_mask: u32,
    pub tune: *const c_char,
    pub nearest_source: u32,
    pub precise_motion: u32,
    pub precise_budget_ms: f64,
    pub precise_iterations: u32,
    pub skip_refine: u32,
    pub static_cell: u32,
    // ABI 1.10's `reserved`: its hosts pass 0 here, so 0 stays FH_V1, the default
    pub blend: u32,
    pub skip_pin: u32,
    pub contrail: u32,
    pub factor: u32,
    // ABI 1.14's `reserved`: its hosts pass 0 here, so 0 is auto, the default
    pub static_anchor: u32,
    pub source_fps: f64,
    pub frame_format: u32,
    pub encoding: u32,
    pub sdr_white: f32,
    pub headroom: f32,
    pub crosswind: u32,
    pub vernier: u32,
}

impl FhSessionOptions {
    pub fn from_rust(o: &SessionOptions) -> FhSessionOptions {
        let (iw, ih) = match o.internal {
            Internal::Auto => (0, 0),
            Internal::Frame => (o.width, o.height),
            Internal::Size(w, h) => (w, h),
        };
        let sp = o.static_protection.unwrap_or_default();
        FhSessionOptions {
            size: std::mem::size_of::<FhSessionOptions>() as u32,
            width: o.width,
            height: o.height,
            internal_w: iw,
            internal_h: ih,
            k: o.k,
            repair: o.repair,
            render: match o.render {
                RenderSampling::Model => 0,
                RenderSampling::Bilinear => 1,
                RenderSampling::Bicubic => 2,
            },
            keep_static: o.static_protection.is_some() as u32,
            static_frames: sp.frames,
            static_tolerance: sp.tolerance,
            fast_render: o.fast_render as u32,
            linear_t: o.linear_t as u32,
            keep_maps: o.keep_maps as u32,
            protection_mask: o.protection_mask as u32,
            tune: std::ptr::null(),
            nearest_source: o.nearest_source as u32,
            precise_motion: match o.precise_motion {
                PreciseMotion::Off => 0,
                PreciseMotion::On => 1,
                PreciseMotion::Auto => 2,
            },
            precise_budget_ms: o.precise_budget_ms,
            precise_iterations: o.precise_iterations,
            skip_refine: u32::from(!o.refine),
            static_cell: sp.cell,
            blend: crate::blend_code(o.blend),
            skip_pin: u32::from(!o.pin),
            contrail: crate::contrail_code(o.contrail),
            factor: o.factor,
            static_anchor: match sp.anchor {
                Anchor::Auto => 0,
                Anchor::Hold => 1,
                Anchor::Contours => 2,
                Anchor::Off => 3,
            },
            source_fps: o.source_fps,
            frame_format: match o.frames.format {
                FrameFormat::Rgba8 => 0,
                FrameFormat::Rgba16Float => 1,
                FrameFormat::Rgb10a2 => 2,
            },
            encoding: match o.frames.encoding {
                Encoding::Srgb => 0,
                Encoding::Linear => 1,
                Encoding::Pq => 2,
            },
            sdr_white: o.frames.sdr_white,
            headroom: o.frames.headroom,
            crosswind: o.crosswind as u32,
            vernier: o.vernier as u32,
        }
    }

    /// # Safety
    /// `tune` is null or a NUL-terminated string.
    pub unsafe fn to_rust(&self) -> Result<SessionOptions, String> {
        let mut o = SessionOptions::new(self.width, self.height);
        o.internal = match (self.internal_w, self.internal_h) {
            (0, 0) => Internal::Auto,
            (w, h) if w == self.width && h == self.height => Internal::Frame,
            (w, h) => Internal::Size(w, h),
        };
        o.k = self.k;
        o.repair = self.repair;
        o.render = match self.render {
            0 => RenderSampling::Model,
            1 => RenderSampling::Bilinear,
            2 => RenderSampling::Bicubic,
            r => return Err(format!("unknown render {r} (0 model, 1 bilinear, 2 bicubic)")),
        };
        let anchor = match self.static_anchor {
            0 => Anchor::Auto,
            1 => Anchor::Hold,
            2 => Anchor::Contours,
            3 => Anchor::Off,
            a => return Err(format!("unknown static_anchor {a} (0 auto, 1 hold, 2 contours, 3 off)")),
        };
        o.static_protection = (self.keep_static != 0).then(|| {
            let d = StaticProtection::default();
            StaticProtection {
                frames: if self.static_frames > 0 { self.static_frames } else { d.frames },
                tolerance: self.static_tolerance,
                cell: self.static_cell.max(1),
                anchor,
            }
        });
        o.fast_render = self.fast_render != 0;
        o.linear_t = self.linear_t != 0;
        o.keep_maps = self.keep_maps != 0;
        o.protection_mask = self.protection_mask != 0;
        o.nearest_source = self.nearest_source != 0;
        o.precise_motion = match self.precise_motion {
            0 => PreciseMotion::Off,
            1 => PreciseMotion::On,
            2 => PreciseMotion::Auto,
            p => return Err(format!("unknown precise_motion {p} (0 off, 1 on, 2 auto)")),
        };
        if self.precise_budget_ms != 0.0 {
            o.precise_budget_ms = self.precise_budget_ms;
        }
        o.precise_iterations = self.precise_iterations;
        o.refine = self.skip_refine == 0;
        o.blend = crate::blend_from(self.blend)?;
        o.pin = self.skip_pin == 0;
        o.contrail = crate::contrail_from(self.contrail)?;
        o.source_fps = self.source_fps;
        o.factor = self.factor;
        o.frames = Frames {
            format: match self.frame_format {
                0 => FrameFormat::Rgba8,
                1 => FrameFormat::Rgba16Float,
                2 => FrameFormat::Rgb10a2,
                f => return Err(format!("unknown frame_format {f} (0 rgba8, 1 rgba16float, 2 rgb10a2)")),
            },
            encoding: match self.encoding {
                0 => Encoding::Srgb,
                1 => Encoding::Linear,
                2 => Encoding::Pq,
                e => return Err(format!("unknown encoding {e} (0 srgb, 1 linear, 2 pq)")),
            },
            sdr_white: self.sdr_white,
            headroom: self.headroom,
        };
        o.crosswind = self.crosswind != 0;
        o.vernier = self.vernier != 0;
        if !self.tune.is_null() {
            let text = unsafe { CStr::from_ptr(self.tune) }.to_string_lossy();
            o.tune = flyhigh_engine::tune_table_from(&text);
        }
        o.validate().map_err(|e| e.to_string())?;
        Ok(o)
    }
}

/// The defaults into the first `size` bytes of `out`; 0, or -1 when `size` is not one this library knows.
/// # Safety
/// `out` is null or points to `size` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn fh_engine_options_init(out: *mut FhEngineOptions, size: usize) -> i32 {
    guard(-1, || unsafe { options_init(out, size, fh_engine_options_default()) })
}

/// As `fh_engine_options_init`, for frames of `width` x `height`.
/// # Safety
/// `out` is null or points to `size` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn fh_session_options_init(
    out: *mut FhSessionOptions,
    size: usize,
    width: u32,
    height: u32,
) -> i32 {
    guard(-1, || unsafe { options_init(out, size, fh_session_options_default(width, height)) })
}

/// The host's session options up to its `size`, the rest the defaults for its frame size.
/// # Safety
/// `o` points to an options struct of at least the size in its first field.
pub(crate) unsafe fn session_options_read(o: *const FhSessionOptions) -> Result<FhSessionOptions, String> {
    unsafe { options_size_wh(o as *const u32).and_then(|(w, h)| options_read(o, fh_session_options_default(w, h))) }
}

#[no_mangle]
pub extern "C" fn fh_engine_options_default() -> FhEngineOptions {
    FhEngineOptions {
        size: std::mem::size_of::<FhEngineOptions>() as u32,
        backend: 0,
        tensor_cores: 1,
        autotune: 1,
        adapter: std::ptr::null(),
        precision: 0,
        tune_cache: std::ptr::null(),
        compact_memory: 1,
        dxc_path: std::ptr::null(),
    }
}

#[no_mangle]
pub extern "C" fn fh_session_options_default(width: u32, height: u32) -> FhSessionOptions {
    FhSessionOptions::from_rust(&SessionOptions::new(width, height))
}

/// The device. NULL options = the defaults.
/// # Safety
/// `o` is null or points to a valid `FhEngineOptions` whose strings are null or NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn fh_engine_create(o: *const FhEngineOptions) -> *mut Engine {
    guard(std::ptr::null_mut(), || {
        let opts = if o.is_null() {
            Ok(EngineOptions::default())
        } else {
            unsafe { options_read(o, fh_engine_options_default()).and_then(|o| o.to_rust()) }
        };
        let opts = match opts {
            Ok(o) => o,
            Err(e) => {
                set_err(e);
                return std::ptr::null_mut();
            }
        };
        match Engine::new(&opts) {
            Ok(e) => Box::into_raw(Box::new(e)),
            Err(e) => {
                set_err(e);
                std::ptr::null_mut()
            }
        }
    })
}

/// # Safety
/// `e` is null or a handle from `fh_engine_create` that is not used afterwards (sessions on it must be gone).
#[no_mangle]
pub unsafe extern "C" fn fh_engine_destroy(e: *mut Engine) {
    guard((), || {
        if !e.is_null() {
            unsafe {
                drop(Box::from_raw(e));
            }
        }
    })
}

/// The device as JSON (`DeviceInfo`: name, class, tensor_cores, timestamps, bgra_storage, shader_compiler); bytes
/// written or -1.
/// # Safety
/// `e` is a live handle; `buf` points to `cap` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn fh_engine_info(e: *const Engine, buf: *mut c_char, cap: usize) -> i32 {
    guard(-1, || {
        if e.is_null() || buf.is_null() {
            set_err("null argument");
            return -1;
        }
        match serde_json::to_string(&unsafe { &*e }.info()) {
            Ok(s) => unsafe { write_json(&s, buf, cap) },
            Err(err) => {
                set_err(err);
                -1
            }
        }
    })
}

/// The engine's report as JSON (`EngineReport`); bytes written or -1.
/// # Safety
/// `e` is a live handle; `buf` points to `cap` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn fh_engine_report_json(e: *const Engine, buf: *mut c_char, cap: usize) -> i32 {
    guard(-1, || {
        if e.is_null() || buf.is_null() {
            set_err("null argument");
            return -1;
        }
        match serde_json::to_string(&unsafe { &*e }.report()) {
            Ok(s) => unsafe { write_json(&s, buf, cap) },
            Err(err) => {
                set_err(err);
                -1
            }
        }
    })
}

/// A model from a directory with `graph.json`, `flyhighfg.json`, `flyhighfg.bin`. NULL on error.
/// # Safety
/// `dir` is a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn fh_model_load(dir: *const c_char) -> *mut Model {
    guard(std::ptr::null_mut(), || {
        if dir.is_null() {
            set_err("dir is null");
            return std::ptr::null_mut();
        }
        let dir = unsafe { CStr::from_ptr(dir) }.to_string_lossy().to_string();
        match Model::from_dir(std::path::Path::new(&dir)) {
            Ok(m) => Box::into_raw(Box::new(m)),
            Err(e) => {
                set_err(e);
                std::ptr::null_mut()
            }
        }
    })
}

/// A model from the three files in memory. NULL on error.
/// # Safety
/// Each pointer points to that many readable bytes.
#[no_mangle]
pub unsafe extern "C" fn fh_model_from_bytes(
    graph: *const u8,
    graph_len: usize,
    manifest: *const u8,
    manifest_len: usize,
    weights: *const u8,
    weights_len: usize,
) -> *mut Model {
    guard(std::ptr::null_mut(), || {
        if graph.is_null() || manifest.is_null() || weights.is_null() {
            set_err("null argument");
            return std::ptr::null_mut();
        }
        let (g, m, w) = unsafe {
            (
                std::slice::from_raw_parts(graph, graph_len),
                std::slice::from_raw_parts(manifest, manifest_len),
                std::slice::from_raw_parts(weights, weights_len),
            )
        };
        match Model::from_bytes(g, m, w.to_vec()) {
            Ok(model) => Box::into_raw(Box::new(model)),
            Err(e) => {
                set_err(e);
                std::ptr::null_mut()
            }
        }
    })
}

/// # Safety
/// `m` is null or a handle from `fh_model_*` that is not used afterwards.
#[no_mangle]
pub unsafe extern "C" fn fh_model_destroy(m: *mut Model) {
    guard((), || {
        if !m.is_null() {
            unsafe {
                drop(Box::from_raw(m));
            }
        }
    })
}

/// The model as JSON (`ModelInfo`); bytes written or -1.
/// # Safety
/// `m` is a live handle; `buf` points to `cap` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn fh_model_info(m: *const Model, buf: *mut c_char, cap: usize) -> i32 {
    guard(-1, || {
        if m.is_null() || buf.is_null() {
            set_err("null argument");
            return -1;
        }
        match serde_json::to_string(unsafe { &*m }.info()) {
            Ok(s) => unsafe { write_json(&s, buf, cap) },
            Err(err) => {
                set_err(err);
                -1
            }
        }
    })
}

/// The plans of `m` on `e` for one frame size. NULL on error (an option out of range names the field).
/// # Safety
/// `e` and `m` are live handles; `o` points to a valid `FhSessionOptions` whose `tune` is null or NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn fh_session_create(
    e: *const Engine,
    m: *const Model,
    o: *const FhSessionOptions,
) -> *mut Session {
    guard(std::ptr::null_mut(), || {
        if e.is_null() || m.is_null() || o.is_null() {
            set_err("null argument");
            return std::ptr::null_mut();
        }
        let opts = match unsafe { session_options_read(o).and_then(|o| o.to_rust()) } {
            Ok(o) => o,
            Err(err) => {
                set_err(err);
                return std::ptr::null_mut();
            }
        };
        match Session::new(unsafe { &*e }, unsafe { &*m }, &opts) {
            Ok(s) => Box::into_raw(Box::new(s)),
            Err(err) => {
                set_err(err);
                std::ptr::null_mut()
            }
        }
    })
}

/// # Safety
/// `s` is null or a handle from `fh_session_create` that is not used afterwards.
#[no_mangle]
pub unsafe extern "C" fn fh_session_destroy(s: *mut Session) {
    guard((), || {
        if !s.is_null() {
            unsafe {
                drop(Box::from_raw(s));
            }
        }
    })
}

/// Adds an input slot; returns its index or -1.
/// # Safety
/// `s` is a live handle.
#[no_mangle]
pub unsafe extern "C" fn fh_session_add_input(s: *mut Session) -> i32 {
    guard(-1, || {
        live!(mut s);
        s.add_input() as i32
    })
}

/// Adds an output slot; returns its index or -1.
/// # Safety
/// `s` is a live handle.
#[no_mangle]
pub unsafe extern "C" fn fh_session_add_output(s: *mut Session) -> i32 {
    guard(-1, || {
        live!(mut s);
        s.add_output() as i32
    })
}

/// A frame (RGBA8, width * height * 4 bytes; HDR frames their texels, 8 bytes a pixel for rgba16float, 4 for
/// rgb10a2unorm) into an input slot; 0 or -1.
/// # Safety
/// `s` is a live handle; `rgba` points to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn fh_session_write_rgba(s: *const Session, slot: u32, rgba: *const u8, len: usize) -> i32 {
    guard(-1, || {
        live!(s);
        if rgba.is_null() {
            set_err("null argument");
            return -1;
        }
        let frame = unsafe { std::slice::from_raw_parts(rgba, len) };
        match s.write_rgba(slot as usize, frame) {
            Ok(()) => 0,
            Err(e) => {
                set_err(e);
                -1
            }
        }
    })
}

/// The protection mask (`protection_mask`): width * height bytes, 0 interpolates, anything else is taken from the
/// source frames; applies from the next pair. 0 or -1.
/// # Safety
/// `s` is a live handle; `mask` points to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn fh_session_write_mask(s: *const Session, mask: *const u8, len: usize) -> i32 {
    guard(-1, || {
        live!(s);
        if mask.is_null() {
            set_err("null argument");
            return -1;
        }
        match s.write_mask(unsafe { std::slice::from_raw_parts(mask, len) }) {
            Ok(()) => 0,
            Err(e) => {
                set_err(e);
                -1
            }
        }
    })
}

/// An output slot as RGBA8 bytes into `buf` (cap >= width * height * 4; HDR frames their texels), waiting for the GPU;
/// bytes written or -1.
/// # Safety
/// `s` is a live handle; `buf` points to `cap` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn fh_session_read_rgba(s: *const Session, slot: u32, buf: *mut u8, cap: usize) -> i32 {
    guard(-1, || {
        live!(s);
        if buf.is_null() {
            set_err("null argument");
            return -1;
        }
        if slot as usize >= s.outputs() {
            set_err(format!("bad output slot {slot} (the session has {})", s.outputs()));
            return -1;
        }
        let px = s.options().frames.bytes_per_pixel();
        unsafe { read_texture(s.gpu(), s.output_texture(slot as usize), px, buf, cap) }
    })
}

/// A texture of `px` bytes a texel into `buf`, waiting for the GPU; bytes written or -1. `cap` is checked first.
/// # Safety
/// `buf` points to `cap` writable bytes.
pub(crate) unsafe fn read_texture(
    gpu: &flyhigh_engine::Gpu,
    tex: &wgpu::Texture,
    px: u32,
    buf: *mut u8,
    cap: usize,
) -> i32 {
    let (w, h) = (tex.width(), tex.height());
    let bpr = (w * px).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let row = (w * px) as usize;
    let n = row * h as usize;
    if n > cap {
        set_err(format!("output buffer too small ({n} needed)"));
        return -1;
    }
    let stage = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fh_read_rgba"),
        size: (bpr * h) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &stage,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    gpu.queue.submit(Some(enc.finish()));
    let rb = flyhigh_engine::gpu::readback::Readback::new(
        stage,
        Box::new(move |d: &[u8]| {
            // `block` decodes before it returns, while `buf` is the caller's
            let dst = unsafe { std::slice::from_raw_parts_mut(buf, n) };
            for (y, r) in dst.chunks_exact_mut(row).enumerate() {
                r.copy_from_slice(&d[y * bpr as usize..][..row]);
            }
        }),
        None,
    );
    match rb.block(gpu) {
        Ok(()) => n as i32,
        Err(e) => {
            set_err(e);
            -1
        }
    }
}

/// The motion of the interval (`a`, `b`); 0 or -1.
/// # Safety
/// `s` is a live handle.
#[no_mangle]
pub unsafe extern "C" fn fh_session_pair(s: *const Session, a: u32, b: u32) -> i32 {
    guard(-1, || {
        live!(s);
        match s.pair(a as usize, b as usize) {
            Ok(()) => 0,
            Err(e) => {
                set_err(e);
                -1
            }
        }
    })
}

/// Phase `t` of the last pair into output slot `out`; 0 or -1.
/// # Safety
/// `s` is a live handle.
#[no_mangle]
pub unsafe extern "C" fn fh_session_mid(s: *const Session, t: f32, out: u32) -> i32 {
    guard(-1, || {
        live!(s);
        match s.mid(t, out as usize) {
            Ok(()) => 0,
            Err(e) => {
                set_err(e);
                -1
            }
        }
    })
}

/// `pair` and `mid` in one call; 0 or -1.
/// # Safety
/// `s` is a live handle.
#[no_mangle]
pub unsafe extern "C" fn fh_session_generate(s: *const Session, a: u32, b: u32, t: f32, out: u32) -> i32 {
    guard(-1, || {
        live!(s);
        match s.generate(a as usize, b as usize, t, out as usize) {
            Ok(()) => 0,
            Err(e) => {
                set_err(e);
                -1
            }
        }
    })
}

/// GPU time of the pair stage in ms into `ms`: 1 measured, 0 no timestamp queries on this device, -1 error.
/// # Safety
/// `s` is a live handle; `ms` is writable.
#[no_mangle]
pub unsafe extern "C" fn fh_session_pair_timed(s: *const Session, a: u32, b: u32, ms: *mut f64) -> i32 {
    guard(-1, || {
        live!(s);
        if ms.is_null() {
            set_err("null argument");
            return -1;
        }
        match s.pair_timed(a as usize, b as usize) {
            Ok(Some(v)) => {
                unsafe { *ms = v };
                1
            }
            Ok(None) => 0,
            Err(e) => {
                set_err(e);
                -1
            }
        }
    })
}

/// GPU time of one generated frame of the last pair in ms into `ms`: 1 measured, 0 no timestamp queries, -1 error.
/// # Safety
/// `s` is a live handle; `ms` is writable.
#[no_mangle]
pub unsafe extern "C" fn fh_session_mid_timed(s: *const Session, t: f32, out: u32, ms: *mut f64) -> i32 {
    guard(-1, || {
        live!(s);
        if ms.is_null() {
            set_err("null argument");
            return -1;
        }
        match s.mid_timed(t, out as usize) {
            Ok(Some(v)) => {
                unsafe { *ms = v };
                1
            }
            Ok(None) => 0,
            Err(e) => {
                set_err(e);
                -1
            }
        }
    })
}

/// Compiles every kernel the session runs (one pair and one mid on slots added for the purpose); 0 or -1.
/// # Safety
/// `s` is a live handle.
#[no_mangle]
pub unsafe extern "C" fn fh_session_warm_up(s: *mut Session) -> i32 {
    guard(-1, || {
        live!(mut s);
        match s.warm_up() {
            Ok(()) => 0,
            Err(e) => {
                set_err(e);
                -1
            }
        }
    })
}

/// The session's report as JSON (`SessionReport`); bytes written or -1.
/// # Safety
/// `s` is a live handle; `buf` points to `cap` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn fh_session_report_json(s: *const Session, buf: *mut c_char, cap: usize) -> i32 {
    guard(-1, || {
        live!(s);
        if buf.is_null() {
            set_err("null argument");
            return -1;
        }
        match serde_json::to_string(&s.report()) {
            Ok(j) => unsafe { write_json(&j, buf, cap) },
            Err(err) => {
                set_err(err);
                -1
            }
        }
    })
}

/// A D3D11 texture shared through an NT handle (`D3D11_RESOURCE_MISC_SHARED_NTHANDLE`), imported into the engine's
/// Vulkan device without a copy and added as an input slot of the session (Windows; `interop` in the Rust API). Returns
/// the slot, or -1 (on other platforms always: not supported).
/// # Safety
/// `s` is a live handle created on `e`; `handle` is an NT shared handle of an rgba8 texture of the session's size (HDR
/// frames: of the session's frame format).
#[no_mangle]
pub unsafe extern "C" fn fh_session_import_d3d11(
    s: *mut Session,
    e: *const Engine,
    handle: isize,
    width: u32,
    height: u32,
) -> i32 {
    guard(-1, || {
        live!(mut s);
        live!(e);
        #[cfg(windows)]
        {
            use flyhigh_engine::interop::{d3d11_shared_texture, SharedTexture};
            // SAFETY: the caller vouches for the handle (this function's contract)
            let format = s.options().frames.texture_format();
            let tex = unsafe { d3d11_shared_texture(e, handle, &SharedTexture { width, height, format }) };
            match tex.and_then(|t| s.add_input_texture(t)) {
                Ok(slot) => slot as i32,
                Err(err) => {
                    set_err(err);
                    -1
                }
            }
        }
        #[cfg(not(windows))]
        {
            let _ = (handle, width, height);
            set_err("D3D11 import is Windows only");
            -1
        }
    })
}

/// A D3D11 texture shared through an NT handle as an output slot of the session (Windows): `fh_session_mid` writes
/// into it, no copy. rgba8unorm (HDR frames: the session's frame format), the session's size, created with
/// `D3D11_BIND_UNORDERED_ACCESS` and `D3D11_BIND_SHADER_RESOURCE`. Returns the slot, or -1 (on other platforms always:
/// not supported).
/// # Safety
/// `s` is a live handle created on `e`; `handle` is an NT shared handle of such a texture.
#[no_mangle]
pub unsafe extern "C" fn fh_session_import_output_d3d11(
    s: *mut Session,
    e: *const Engine,
    handle: isize,
    width: u32,
    height: u32,
) -> i32 {
    guard(-1, || {
        live!(mut s);
        live!(e);
        #[cfg(windows)]
        {
            use flyhigh_engine::interop::{d3d11_shared_output, SharedTexture};
            // SAFETY: the caller vouches for the handle (this function's contract)
            let format = s.options().frames.texture_format();
            let tex = unsafe { d3d11_shared_output(e, handle, &SharedTexture { width, height, format }) };
            match tex.and_then(|t| s.add_output_texture(t)) {
                Ok(slot) => slot as i32,
                Err(err) => {
                    set_err(err);
                    -1
                }
            }
        }
        #[cfg(not(windows))]
        {
            let _ = (handle, width, height);
            set_err("D3D11 import is Windows only");
            -1
        }
    })
}
