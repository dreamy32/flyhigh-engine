"""FlyHigh Engine for Python: ctypes over the C ABI (crates/flyhigh-capi, include/flyhigh.h).

The engine's layers as classes: Engine (the device), Model, Session (two frames in, one frame at phase t out), Stream
(frames with timestamps in, intervals out), Generator (source frames in, the frames to display out, all on the CPU)
and Pacer (what to present on this tick, what to generate). Frames are RGBA8 bytes (width * height * 4), HDR frames
(the `frames` option) their texels (rgba16float: 8 bytes a pixel, numpy float16); any object with the buffer protocol
works (bytes, bytearray, numpy arrays).

    import flyhigh
    engine = flyhigh.Engine()                         # the device; Engine(precision="f32") forces the f32 path
    model = flyhigh.Model("models")                   # graph.json, flyhighfg.json, flyhighfg.bin
    s = flyhigh.Session(engine, model, 1920, 1080)    # the plans for one size; options as keyword arguments
    a, b, out = s.add_input(), s.add_input(), s.add_output()
    s.write(a, frame0); s.write(b, frame1)
    s.pair(a, b); s.mid(0.5, out)
    rgba = s.read(out)                                # bytes, width * height * 4

The library is found through FLYHIGH_LIB (a path), next to this file, or by name on the loader's path
(flyhigh.dll / libflyhigh.so / libflyhigh.dylib). Every failed call raises FlyHighError with the engine's message.
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
from ctypes import (POINTER, Structure, byref, c_char, c_char_p, c_double, c_float, c_int, c_int32, c_size_t, c_uint8,
                    c_uint32, c_uint64, c_void_p, create_string_buffer)
from typing import Optional, Sequence, Tuple

__all__ = ["FlyHighError", "Engine", "Model", "Session", "Stream", "Generator", "Pacer", "Classification", "Push",
           "Request", "Tick", "Present", "library_path", "version", "adapters"]


class FlyHighError(RuntimeError):
    """A failed engine call, with the message of fh_last_error()."""


# The C ABI this module is written for (FH_ABI_MAJOR / FH_ABI_MINOR in flyhigh.h).
ABI_MAJOR, ABI_MINOR = 1, 15

# The C structs, field for field as in flyhigh.h.

class EngineOptions(Structure):
    _fields_ = [("size", c_uint32), ("backend", c_uint32), ("tensor_cores", c_uint32), ("autotune", c_uint32),
                ("adapter", c_char_p), ("precision", c_uint32), ("tune_cache", c_char_p), ("compact_memory", c_uint32),
                ("dxc_path", c_char_p)]


class SessionOptions(Structure):
    _fields_ = [("size", c_uint32), ("width", c_uint32), ("height", c_uint32), ("internal_w", c_uint32),
                ("internal_h", c_uint32), ("k", c_uint32), ("repair", c_uint32), ("render", c_uint32),
                ("keep_static", c_uint32), ("static_frames", c_uint32), ("static_tolerance", c_uint32),
                ("fast_render", c_uint32), ("linear_t", c_uint32), ("keep_maps", c_uint32), ("protection_mask", c_uint32),
                ("tune", c_char_p), ("nearest_source", c_uint32), ("precise_motion", c_uint32),
                ("precise_budget_ms", c_double), ("precise_iterations", c_uint32), ("skip_refine", c_uint32),
                ("static_cell", c_uint32), ("blend", c_uint32), ("skip_pin", c_uint32), ("contrail", c_uint32),
                ("factor", c_uint32), ("static_anchor", c_uint32), ("source_fps", c_double), ("frame_format", c_uint32),
                ("encoding", c_uint32), ("sdr_white", c_float), ("headroom", c_float), ("crosswind", c_uint32),
                ("vernier", c_uint32)]


class GeneratorOptions(Structure):
    """FhOptions, the options of fh_generator_create."""
    _fields_ = [("size", c_uint32), ("width", c_uint32), ("height", c_uint32), ("k", c_uint32),
                ("internal_w", c_uint32), ("internal_h", c_uint32), ("mode", c_uint32), ("repair", c_uint32),
                ("cadence", c_uint32), ("render_sampling", c_uint32), ("keep_static", c_uint32),
                ("static_frames", c_uint32), ("static_tolerance", c_uint32), ("fast_render", c_uint32),
                ("linear_t", c_uint32), ("blend", c_uint32), ("skip_pin", c_uint32), ("contrail", c_uint32)]


class StreamOptions(Structure):
    _fields_ = [("size", c_uint32), ("mode", c_uint32), ("cadence", c_uint32), ("scene_cut", c_double),
                ("held_frames", c_uint32), ("held_mean", c_double), ("held_max", c_double), ("inputs", c_uint32),
                ("outputs", c_uint32)]


class WarpOptions(Structure):
    _fields_ = [("size", c_uint32), ("lock_confirm", c_uint32), ("hfov_deg", c_double), ("lock_margin", c_float),
                ("lock_rel", c_float), ("lock_still", c_float), ("lock_still_rel", c_float), ("middles", c_uint32),
                ("reserved", c_uint32)]


class _Classification(Structure):
    _fields_ = [("kind", c_uint32), ("mean", c_float), ("max", c_float), ("black", c_uint32), ("motion", c_double)]


class _Push(Structure):
    _fields_ = [("ready", c_uint32), ("base_slot", c_int32), ("stats_pending", c_uint32), ("start_pts", c_double),
                ("end_pts", c_double)]


class PacerOptions(Structure):
    _fields_ = [("size", c_uint32), ("mode", c_uint32), ("factor", c_uint32), ("target_fps", c_double),
                ("max_factor", c_uint32),
                ("fps_limit", c_double), ("lookahead", c_uint32), ("limit_to_display", c_uint32),
                ("fill_display", c_uint32), ("display_headroom", c_double), ("compute_budget", c_double),
                ("delay_floor_ms", c_double), ("delay_max_ms", c_double), ("lateness_intervals", c_double),
                ("queue_capacity", c_uint32), ("pressure_tau_ms", c_double), ("penalty_up", c_double),
                ("penalty_burst", c_double), ("penalty_min_gap_ms", c_double), ("penalty_max", c_uint32),
                ("recovery_after_ms", c_double), ("stall_window_ms", c_double), ("stall_rate_limit", c_double),
                ("settle_ms", c_double), ("motion_adaptive", c_uint32), ("min_present_interval_ms", c_double),
                ("playback_rate", c_double), ("mid_cost_seed_ms", c_double), ("pair_cost_seed_ms", c_double),
                ("gpu_timestamps", c_uint32), ("low_latency", c_uint32), ("spread", c_double),
                ("slice_pair", c_uint32), ("uneven_source", c_uint32), ("half_rate", c_uint32),
                ("timestamps", c_uint32)]


class _SourceFrame(Structure):
    _fields_ = [("id", c_uint32), ("pts_ms", c_double), ("kind", c_uint32), ("has_motion", c_uint32),
                ("motion", c_double), ("skipped", c_uint32)]


class _Request(Structure):
    _fields_ = [("id", c_uint64), ("previous", c_uint32), ("current", c_uint32), ("t", c_float), ("due_ms", c_double),
                ("retime", c_uint32), ("probe", c_uint32)]


class _Costs(Structure):
    _fields_ = [("pair_ms", c_double), ("mid_ms", c_double), ("bytes", c_uint64)]


class _GpuTimes(Structure):
    _fields_ = [("pair_ms", c_double), ("mid_ms", c_double), ("pairs", c_uint64), ("mids", c_uint64)]


class _Tick(Structure):
    _fields_ = [("has_present", c_uint32), ("frame_kind", c_uint32), ("frame_id", c_uint32), ("due_ms", c_double),
                ("late_ms", c_double), ("mid", c_uint32), ("fallback", c_uint32), ("factor", c_uint32),
                ("dropped", c_uint32), ("requests", c_uint32)]


def library_path() -> str:
    """Where the C library is taken from: FLYHIGH_LIB, a file next to this module, else the platform's default name."""
    env = os.environ.get("FLYHIGH_LIB")
    if env:
        return env
    name = "flyhigh.dll" if sys.platform == "win32" else "libflyhigh.dylib" if sys.platform == "darwin" else "libflyhigh.so"
    local = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
    return local if os.path.exists(local) else name


_lib = None


def set_gpu_priority(priority: str = "realtime") -> bool:
    """The GPU scheduling priority of the whole process, "normal" or "realtime" (ahead of a game's frames). False where
    the platform has no such control (only Windows has)."""
    code = {"normal": 0, "realtime": 1}[priority]
    return _check(_load().fh_set_gpu_priority(code)) == 1


def _load():
    global _lib
    if _lib is not None:
        return _lib
    lib = ctypes.CDLL(library_path())
    if not hasattr(lib, "fh_abi_version"):
        raise FlyHighError(f"{library_path()} is older than C ABI {ABI_MAJOR}.{ABI_MINOR} (no fh_abi_version)")
    major, minor = c_uint32(), c_uint32()
    lib.fh_abi_version(byref(major), byref(minor))
    if major.value != ABI_MAJOR or minor.value < ABI_MINOR:
        raise FlyHighError(f"{library_path()} has C ABI {major.value}.{minor.value}, this module needs "
                           f"{ABI_MAJOR}.{ABI_MINOR} or a later minor")
    sig = lib.__getattr__

    def f(name, restype, *argtypes):
        fn = sig(name)
        fn.restype = restype
        fn.argtypes = list(argtypes)
        return fn

    f("fh_last_error", c_char_p)
    f("fh_set_gpu_priority", c_int, c_uint32)
    f("fh_engine_options_init", c_int, POINTER(EngineOptions), c_size_t)
    f("fh_engine_create", c_void_p, POINTER(EngineOptions))
    f("fh_engine_destroy", None, c_void_p)
    f("fh_engine_info", c_int, c_void_p, c_char_p, c_size_t)
    f("fh_engine_report_json", c_int, c_void_p, c_char_p, c_size_t)
    f("fh_model_load", c_void_p, c_char_p)
    f("fh_model_from_bytes", c_void_p, POINTER(c_uint8), c_size_t, POINTER(c_uint8), c_size_t, POINTER(c_uint8), c_size_t)
    f("fh_model_destroy", None, c_void_p)
    f("fh_model_info", c_int, c_void_p, c_char_p, c_size_t)
    f("fh_session_options_init", c_int, POINTER(SessionOptions), c_size_t, c_uint32, c_uint32)
    f("fh_session_create", c_void_p, c_void_p, c_void_p, POINTER(SessionOptions))
    f("fh_session_destroy", None, c_void_p)
    f("fh_session_add_input", c_int, c_void_p)
    f("fh_session_add_output", c_int, c_void_p)
    f("fh_session_write_rgba", c_int, c_void_p, c_uint32, POINTER(c_uint8), c_size_t)
    f("fh_session_write_mask", c_int, c_void_p, POINTER(c_uint8), c_size_t)
    f("fh_session_read_rgba", c_int, c_void_p, c_uint32, POINTER(c_uint8), c_size_t)
    f("fh_session_pair", c_int, c_void_p, c_uint32, c_uint32)
    f("fh_session_mid", c_int, c_void_p, c_float, c_uint32)
    f("fh_session_generate", c_int, c_void_p, c_uint32, c_uint32, c_float, c_uint32)
    f("fh_session_pair_timed", c_int, c_void_p, c_uint32, c_uint32, POINTER(c_double))
    f("fh_session_mid_timed", c_int, c_void_p, c_float, c_uint32, POINTER(c_double))
    f("fh_session_warm_up", c_int, c_void_p)
    f("fh_session_report_json", c_int, c_void_p, c_char_p, c_size_t)
    f("fh_options_init", c_int, POINTER(GeneratorOptions), c_size_t, c_uint32, c_uint32)
    f("fh_generator_create", c_void_p, c_void_p, c_void_p, POINTER(GeneratorOptions))
    f("fh_generator_destroy", None, c_void_p)
    f("fh_generator_warmup", c_int, c_void_p)
    f("fh_generator_push", c_int, c_void_p, POINTER(c_uint8), c_size_t, c_uint32)
    f("fh_generator_push_at", c_int, c_void_p, POINTER(c_uint8), c_size_t, POINTER(c_float), c_size_t)
    f("fh_generator_pop", c_int, c_void_p, POINTER(c_uint8), c_size_t, POINTER(c_float), POINTER(c_int))
    f("fh_stream_options_init", c_int, POINTER(StreamOptions), c_size_t)
    f("fh_warp_options_init", c_int, POINTER(WarpOptions), c_size_t)
    f("fh_stream_set_warp_options", c_int, c_void_p, c_void_p, POINTER(WarpOptions))
    f("fh_stream_create", c_void_p, c_void_p, c_void_p, POINTER(SessionOptions), POINTER(StreamOptions))
    f("fh_stream_create_ladder", c_void_p, c_void_p, POINTER(c_void_p), c_size_t, POINTER(SessionOptions),
      POINTER(StreamOptions))
    f("fh_stream_destroy", None, c_void_p)
    f("fh_stream_add_input", c_int, c_void_p, c_void_p)
    f("fh_stream_add_output", c_int, c_void_p, c_void_p)
    f("fh_stream_remove_input", c_int, c_void_p, c_void_p, c_uint32)
    f("fh_stream_remove_output", c_int, c_void_p, c_void_p, c_uint32)
    f("fh_stream_next_input", c_int, c_void_p, POINTER(c_uint32), c_size_t)
    f("fh_stream_write_rgba", c_int, c_void_p, c_void_p, c_uint32, POINTER(c_uint8), c_size_t)
    f("fh_stream_write_mask", c_int, c_void_p, c_void_p, POINTER(c_uint8), c_size_t)
    f("fh_stream_classify", c_int, c_void_p, c_void_p, c_uint32, c_uint32, POINTER(_Classification))
    f("fh_stream_push", c_int, c_void_p, c_void_p, c_uint32, c_double, POINTER(_Push))
    f("fh_stream_push_idle", c_int, c_void_p, c_void_p, c_uint32, c_double, POINTER(_Push))
    f("fh_stream_set_pair_slices", c_int, c_void_p, c_uint32)
    f("fh_stream_slice", c_int, c_void_p)
    f("fh_stream_slices_left", c_int, c_void_p)
    f("fh_stream_resolve_stats", c_int, c_void_p, c_void_p)
    f("fh_stream_real_replaced", c_int, c_void_p)
    f("fh_stream_generate", c_int, c_void_p, c_void_p, c_float, c_uint32)
    f("fh_stream_read_rgba", c_int, c_void_p, c_void_p, c_uint32, POINTER(c_uint8), c_size_t)
    f("fh_stream_warm_up", c_int, c_void_p, c_void_p)
    f("fh_stream_reset", c_int, c_void_p)
    f("fh_stream_mouse", c_int, c_void_p, c_void_p, c_double, c_double, c_double)
    f("fh_stream_set_mouse_captured", c_int, c_void_p, c_uint32)
    f("fh_stream_warp", c_int, c_void_p, c_void_p, c_uint32, c_uint32, c_uint32, c_double)
    f("fh_stream_report_json", c_int, c_void_p, c_char_p, c_size_t)
    f("fh_pacer_options_init", c_int, POINTER(PacerOptions), c_size_t)
    f("fh_pacer_create", c_void_p, POINTER(PacerOptions))
    f("fh_pacer_destroy", None, c_void_p)
    f("fh_pacer_set_options", c_int, c_void_p, c_double, POINTER(PacerOptions))
    f("fh_pacer_tick", c_int, c_void_p, c_double, POINTER(_Tick))
    f("fh_pacer_poll", c_int, c_void_p, c_double, POINTER(_Tick))
    f("fh_pacer_next_due", c_double, c_void_p)
    f("fh_pacer_source_frame", c_int, c_void_p, c_double, POINTER(_SourceFrame))
    f("fh_pacer_requests", c_int, c_void_p, POINTER(_Request), c_size_t)
    f("fh_pacer_generated", c_int, c_void_p, c_double, c_uint64, c_uint32)
    f("fh_pacer_skipped", c_int, c_void_p, c_uint64)
    f("fh_pacer_wants_pair", c_int, c_void_p)
    f("fh_pacer_pair_slices", c_int, c_void_p)
    f("fh_pacer_request_deadline", c_double, c_void_p, c_uint64)
    f("fh_pacer_pair_ready", c_int, c_void_p, c_double)
    f("fh_pacer_cost_sample", c_int, c_void_p, c_double, c_uint32, c_double)
    f("fh_pacer_host_stall", c_int, c_void_p, c_double, c_double)
    f("fh_pacer_mode_change", c_int, c_void_p, c_double)
    f("fh_pacer_reset", c_int, c_void_p, c_double)
    f("fh_pacer_report_json", c_int, c_void_p, c_char_p, c_size_t)
    f("fh_pacer_record", c_int, c_void_p, c_char_p)
    f("fh_pacer_trace_json", c_int, c_void_p, c_char_p, c_size_t)
    f("fh_version", c_char_p)
    f("fh_last_error_code", c_int)
    f("fh_adapters_json", c_int, POINTER(EngineOptions), c_char_p, c_size_t)
    f("fh_engine_lost", c_int, c_void_p)
    f("fh_engine_estimate", c_int, c_void_p, c_void_p, POINTER(SessionOptions), POINTER(StreamOptions),
      POINTER(_Costs))
    f("fh_engine_estimate_ladder", c_int, c_void_p, POINTER(c_void_p), c_size_t, POINTER(SessionOptions),
      POINTER(StreamOptions), POINTER(_Costs))
    f("fh_stream_measure_costs", c_int, c_void_p, c_void_p, POINTER(_Costs))
    f("fh_stream_set_gpu_timing", c_int, c_void_p, c_uint32)
    f("fh_stream_gpu_times", c_int, c_void_p, c_void_p, POINTER(_GpuTimes))
    f("fh_stream_classify_begin", c_int, c_void_p, c_void_p, c_uint32, c_uint32)
    f("fh_stream_classified", c_int, c_void_p, c_void_p, POINTER(_Classification))
    f("fh_stream_set_held_test", c_int, c_void_p, c_uint32, c_uint32, c_uint32, c_uint32, c_int)
    f("fh_stream_warm_up_begin", c_int, c_void_p, c_void_p)
    f("fh_stream_warm_up_step", c_int, c_void_p, c_void_p)
    f("fh_stream_measure_costs_begin", c_int, c_void_p, c_void_p)
    f("fh_stream_measure_costs_step", c_int, c_void_p, c_void_p, POINTER(_Costs))
    f("fh_engine_compiled_kernels_json", c_int, c_void_p, c_char_p, c_size_t)
    f("fh_engine_precompile", c_int, c_void_p, POINTER(c_char_p), c_size_t)
    _lib = lib
    return lib


def _error() -> FlyHighError:
    msg = _load().fh_last_error()
    return FlyHighError(msg.decode("utf-8", "replace") if msg else "unknown error")


def _check(rc: int) -> int:
    if rc < 0:
        raise _error()
    return rc


def _options(init, cls, *args):
    o = cls()
    _check(init(byref(o), ctypes.sizeof(cls), *args))
    return o


_BUFFER_TOO_SMALL = 2


def _json(fn, handle, *args) -> dict:
    cap = 1 << 16
    while True:
        buf = create_string_buffer(cap)
        n = fn(handle, *args, buf, cap)
        if n >= 0:
            return json.loads(buf.raw[:n].decode("utf-8"))
        if _load().fh_last_error_code() == _BUFFER_TOO_SMALL:
            cap *= 4
            continue
        raise _error()


def _costs(c: _Costs) -> dict:
    """FhCosts as a dict; a time not measured yet is None."""
    def ms(v):
        return None if v != v else v
    return {"pair_ms": ms(c.pair_ms), "mid_ms": ms(c.mid_ms), "bytes": c.bytes}


def version() -> str:
    """The engine's release version."""
    return _load().fh_version().decode()


def _engine_options(backend: str = "auto", precision: str = "auto", tensor_cores: bool = True, autotune: bool = True,
                    adapter: Optional[str] = None, tune_cache: Optional[str] = None, compact_memory: bool = True,
                    dxc_path: Optional[str] = None) -> EngineOptions:
    o = _options(_load().fh_engine_options_init, EngineOptions)
    o.backend = _BACKENDS[backend]
    o.precision = _PRECISION[precision]
    o.tensor_cores = int(tensor_cores)
    o.autotune = int(autotune)
    o.compact_memory = int(compact_memory)
    o._strings = [x.encode() if x else None for x in (adapter, tune_cache, dxc_path)]
    o.adapter, o.tune_cache, o.dxc_path = o._strings
    return o


def adapters(**engine_options) -> list:
    """The adapters Engine(**engine_options) would try, in the order it tries them: dicts with the selector that picks
    each one as Engine(adapter=...), its name, backend, device type, vendor and device ids, LUID (Windows) and Vulkan
    device UUID."""
    o = _engine_options(**engine_options)
    return _json(lambda _, buf, cap: _load().fh_adapters_json(byref(o), buf, cap), None)


def _bytes(data) -> tuple:
    """A buffer as (pointer, length) without a copy where the object supports the buffer protocol."""
    view = memoryview(data).cast("B") if not isinstance(data, (bytes, bytearray)) else memoryview(data)
    if not view.c_contiguous:
        view = memoryview(bytes(view))
    n = view.nbytes
    arr = (c_uint8 * n).from_buffer(view) if not view.readonly else (c_uint8 * n).from_buffer_copy(view)
    return arr, n


def _writable(buf) -> tuple:
    view = memoryview(buf).cast("B")
    return (c_uint8 * view.nbytes).from_buffer(view), view.nbytes


_BACKENDS = {"auto": 0, "vulkan": 1, "dx12": 2, "metal": 3, "gl": 4}
_PRECISION = {"auto": 0, "f16": 1, "f32": 2}
_RENDER = {"model": 0, "bilinear": 1, "bicubic": 2}
_BLEND = {"fh_v1": 0, "decisive": 1, "soft": 2}
_CONTRAIL = {"mouse": 0, "on": 1, "off": 2}
_ANCHOR = {"auto": 0, "hold": 1, "contours": 2, "off": 3}
_FRAME_FORMAT = {"rgba8": 0, "rgba16float": 1, "rgb10a2": 2}
_ENCODING = {"srgb": 0, "linear": 1, "pq": 2}
_MODE = {"realtime": 0, "video": 1}
_KIND = {0: "motion", 1: "cut", 2: "hold"}
_KIND_CODE = {v: k for k, v in _KIND.items()}
_STAGE = {"pair": 0, "mid": 1, "present": 2}


class Engine:
    """The device. Engine(backend="auto"|"vulkan"|"dx12"|"metal", precision="auto"|"f16"|"f32", tensor_cores=True,
    autotune=True, adapter=None, tune_cache=None, compact_memory=True, dxc_path=None). dxc_path (Windows, DX12) is where
    dxcompiler.dll and dxil.dll live when they are not beside flyhigh.dll. Destroy sessions and streams before it (or
    use the objects as context managers)."""

    def __init__(self, backend: str = "auto", precision: str = "auto", tensor_cores: bool = True, autotune: bool = True,
                 adapter: Optional[str] = None, tune_cache: Optional[str] = None, compact_memory: bool = True,
                 dxc_path: Optional[str] = None):
        o = _engine_options(backend, precision, tensor_cores, autotune, adapter, tune_cache, compact_memory, dxc_path)
        self._h = _load().fh_engine_create(byref(o))
        if not self._h:
            raise _error()

    def info(self) -> dict:
        """The device: name, kernel class, timestamps, the adapter it is on (selector, LUID, ...) and the adapters
        tried before it that made no device, with why."""
        return _json(_load().fh_engine_info, self._h)

    def compiled_kernels(self) -> list:
        """The kernels compiled on this device so far: what to record after a warm-up and pass to precompile at the
        next start."""
        return _json(_load().fh_engine_compiled_kernels_json, self._h)

    def precompile(self, names: Sequence[str]) -> int:
        """Compiles the named kernels not compiled yet, unknown names skipped; how many it compiled. Pass a few names
        a call before the first Stream, other work between the calls, so no call is long on a driver that has not
        seen them."""
        arr = (c_char_p * len(names))(*[n.encode() for n in names])
        return _check(_load().fh_engine_precompile(self._h, arr, len(names)))

    def lost(self) -> Optional[str]:
        """Why the device is lost (then close everything made on it and this engine, and make a new Engine), or
        None while it works."""
        if _check(_load().fh_engine_lost(self._h)) == 1:
            return _load().fh_last_error().decode("utf-8", "replace")
        return None

    def estimate(self, model, width: int, height: int, stream: Optional[dict] = None, **session_options) -> dict:
        """What a Stream(self, model, width, height, **stream, **session_options) would cost on this device:
        {"pair_ms", "mid_ms", "bytes"}, the times None until a stream of the same options measured them here
        (Stream.measure_costs, Stream.gpu_times). For a list of models (a ladder), those of the model a stream of
        it starts on: the one whose stage a warm-up kept on this device, else the first."""
        so = _session_options(width, height, **session_options)
        sto = _stream_options(**(stream or {}))
        c = _Costs()
        if isinstance(model, (list, tuple)):
            handles = (c_void_p * len(model))(*[m._h for m in model])
            _check(_load().fh_engine_estimate_ladder(self._h, handles, len(model), byref(so), byref(sto), byref(c)))
        else:
            _check(_load().fh_engine_estimate(self._h, model._h, byref(so), byref(sto), byref(c)))
        return _costs(c)

    def report(self) -> dict:
        return _json(_load().fh_engine_report_json, self._h)

    def close(self):
        if getattr(self, "_h", None):
            _load().fh_engine_destroy(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def __del__(self):
        self.close()


class Model:
    """Weights and graph: Model("models") from a directory, or Model.from_bytes(graph, manifest, weights)."""

    def __init__(self, directory: Optional[str] = None, _handle=None):
        lib = _load()
        if _handle is not None:
            self._h = _handle
        else:
            if directory is None:
                raise ValueError("a directory, or Model.from_bytes")
            self._h = lib.fh_model_load(directory.encode())
        if not self._h:
            raise _error()

    @classmethod
    def from_bytes(cls, graph_json: bytes, manifest_json: bytes, weights: bytes) -> "Model":
        g, gn = _bytes(graph_json)
        m, mn = _bytes(manifest_json)
        w, wn = _bytes(weights)
        h = _load().fh_model_from_bytes(g, gn, m, mn, w, wn)
        return cls(_handle=h)

    def info(self) -> dict:
        return _json(_load().fh_model_info, self._h)

    def close(self):
        if getattr(self, "_h", None):
            _load().fh_model_destroy(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def __del__(self):
        self.close()


def _session_options(width: int, height: int, internal=None, k: Optional[int] = None, repair: Optional[int] = None,
                     render: str = "model",
                     static_protection=None, fast_render: bool = False, linear_t: bool = False, keep_maps: bool = False,
                     protection_mask: bool = False, nearest_source: Optional[bool] = None,
                     precise_motion=None, precise_budget_ms: Optional[float] = None,
                     source_fps: Optional[float] = None, factor: Optional[int] = None,
                     precise_iterations: Optional[int] = None, refine: Optional[bool] = None,
                     blend: Optional[str] = None, pin: Optional[bool] = None, contrail: Optional[str] = None,
                     crosswind: Optional[bool] = None, vernier: Optional[bool] = None,
                     tune: Optional[str] = None, frames: Optional[dict] = None) -> SessionOptions:
    o = _options(_load().fh_session_options_init, SessionOptions, width, height)
    if internal == "frame":
        o.internal_w, o.internal_h = width, height
    elif internal not in (None, "auto"):
        o.internal_w, o.internal_h = int(internal[0]), int(internal[1])
    if k is not None:
        o.k = k
    if repair is not None:
        o.repair = repair
    o.render = _RENDER[render]
    if static_protection is False:
        o.keep_static = 0
    elif static_protection:
        o.keep_static = 1
        if isinstance(static_protection, dict):
            o.static_frames = int(static_protection.get("frames", o.static_frames))
            o.static_tolerance = int(static_protection.get("tolerance", o.static_tolerance))
            o.static_cell = int(static_protection.get("cell", o.static_cell))
            o.static_anchor = _ANCHOR[static_protection.get("anchor", "auto")]
    o.fast_render = int(fast_render)
    o.linear_t = int(linear_t)
    o.keep_maps = int(keep_maps)
    o.protection_mask = int(protection_mask)
    if nearest_source is not None:
        o.nearest_source = int(nearest_source)
    if precise_motion is not None:
        o.precise_motion = 2 if precise_motion == "auto" else int(precise_motion)
    if precise_budget_ms is not None:
        o.precise_budget_ms = float(precise_budget_ms)
    if source_fps is not None:
        o.source_fps = float(source_fps)
    if factor is not None:
        o.factor = int(factor)
    if precise_iterations is not None:
        o.precise_iterations = int(precise_iterations)
    if refine is not None:
        o.skip_refine = int(not refine)
    if blend is not None:
        o.blend = _BLEND[blend]
    if pin is not None:
        o.skip_pin = int(not pin)
    if contrail is not None:
        o.contrail = _CONTRAIL[contrail]
    if frames:
        o.frame_format = _FRAME_FORMAT[frames.get("format", "rgba8")]
        o.encoding = _ENCODING[frames.get("encoding", "srgb")]
        o.sdr_white = float(frames.get("sdr_white", 0.0))
        o.headroom = float(frames.get("headroom", 0.0))
    if crosswind is not None:
        o.crosswind = int(crosswind)
    if vernier is not None:
        o.vernier = int(vernier)
    o._tune = tune.encode() if tune else None
    o.tune = o._tune
    return o


def _frame_bytes(o: SessionOptions) -> int:
    return o.width * o.height * (8 if o.frame_format == 1 else 4)


class Session:
    """The plans of a model for one frame size: Session(engine, model, width, height, internal="auto"|"frame"|(w, h),
    k=None (0 = auto), repair=None, render="model"|"bilinear"|"bicubic",
    static_protection=None|True|False|{"frames", "tolerance", "cell", "anchor": "auto"|"hold"|"contours"|"off"},
    fast_render=False, linear_t=False, keep_maps=False, protection_mask=False, nearest_source=None,
    precise_motion=None|True|False|"auto", precise_budget_ms=None, precise_iterations=None, refine=None,
    blend=None|"fh_v1"|"decisive"|"soft", pin=None, contrail=None|"mouse"|"on"|"off", crosswind=None, vernier=None,
    tune=None, frames=None|{"format": "rgba8"|"rgba16float"|"rgb10a2", "encoding": "srgb"|"linear"|"pq", "sdr_white",
    "headroom"}); None keeps the library's default (FH_NEAR / FH_PRECISE / FH_BLEND / FH_PIN / FH_CONTRAIL /
    FH_CROSSWIND / FH_VERNIER in the environment). HDR frames are written and read as their texels: 8 bytes a pixel for
    rgba16float (half floats, numpy float16), 4 for rgb10a2."""

    def __init__(self, engine: Engine, model: Model, width: int, height: int, **options):
        self._o = _session_options(width, height, **options)
        self.width, self.height = width, height
        self._e = engine
        self._h = _load().fh_session_create(engine._h, model._h, byref(self._o))
        if not self._h:
            raise _error()

    def add_input(self) -> int:
        return _check(_load().fh_session_add_input(self._h))

    def add_output(self) -> int:
        return _check(_load().fh_session_add_output(self._h))

    def write(self, slot: int, rgba) -> None:
        arr, n = _bytes(rgba)
        _check(_load().fh_session_write_rgba(self._h, slot, arr, n))

    def write_mask(self, mask) -> None:
        """The protection mask (protection_mask=True): width * height bytes, 0 interpolates; applies from the next
        pair."""
        arr, n = _bytes(mask)
        _check(_load().fh_session_write_mask(self._h, arr, n))

    def read(self, slot: int) -> bytes:
        n = _frame_bytes(self._o)
        buf = (c_uint8 * n)()
        _check(_load().fh_session_read_rgba(self._h, slot, buf, n))
        return bytes(buf)

    def read_into(self, slot: int, buf) -> None:
        """The frame into a writable buffer of at least a frame's bytes (a bytearray, a numpy array)."""
        arr, n = _writable(buf)
        _check(_load().fh_session_read_rgba(self._h, slot, arr, n))

    def pair(self, a: int, b: int) -> None:
        _check(_load().fh_session_pair(self._h, a, b))

    def mid(self, t: float, out: int) -> None:
        _check(_load().fh_session_mid(self._h, t, out))

    def generate(self, a: int, b: int, t: float, out: int) -> None:
        _check(_load().fh_session_generate(self._h, a, b, t, out))

    def pair_timed(self, a: int, b: int) -> Optional[float]:
        """GPU milliseconds of the pair stage, or None without timestamp queries."""
        ms = c_double()
        return ms.value if _check(_load().fh_session_pair_timed(self._h, a, b, byref(ms))) == 1 else None

    def mid_timed(self, t: float, out: int) -> Optional[float]:
        ms = c_double()
        return ms.value if _check(_load().fh_session_mid_timed(self._h, t, out, byref(ms))) == 1 else None

    def warm_up(self) -> None:
        _check(_load().fh_session_warm_up(self._h))

    def report(self) -> dict:
        return _json(_load().fh_session_report_json, self._h)

    def close(self):
        if getattr(self, "_h", None):
            _load().fh_session_destroy(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def __del__(self):
        self.close()


class Generator:
    """The CPU convenience: source frames in, the frames to display out, in order, each as RGBA8 bytes; GPU hosts use
    the Stream. Generator(engine, model, width, height, mode="realtime"|"video", cadence=False,
    internal="auto"|"frame"|(w, h), k=None (0 = auto), repair=None, render="model"|"bilinear"|"bicubic",
    static_protection=None|True|False|{"frames", "tolerance"}, fast_render=False, linear_t=False,
    blend=None|"fh_v1"|"decisive"|"soft", pin=None, contrail=None|"mouse"|"on"|"off"); None keeps the library's
    default. push and push_at return the frames they queued as (rgba, phase, real) tuples."""

    def __init__(self, engine: Engine, model: Model, width: int, height: int, mode: str = "realtime",
                 cadence: bool = False, internal=None, k: Optional[int] = None, repair: Optional[int] = None,
                 render: str = "model", static_protection=None, fast_render: bool = False, linear_t: bool = False,
                 blend: Optional[str] = None, pin: Optional[bool] = None, contrail: Optional[str] = None):
        lib = _load()
        o = _options(lib.fh_options_init, GeneratorOptions, width, height)
        o.mode = _MODE[mode]
        o.cadence = int(cadence)
        if internal == "frame":
            o.internal_w, o.internal_h = width, height
        elif internal not in (None, "auto"):
            o.internal_w, o.internal_h = int(internal[0]), int(internal[1])
        if k is not None:
            o.k = k
        if repair is not None:
            o.repair = repair
        o.render_sampling = _RENDER[render]
        if static_protection is False:
            o.keep_static = 0
        elif static_protection:
            o.keep_static = 1
            if isinstance(static_protection, dict):
                o.static_frames = int(static_protection.get("frames", o.static_frames))
                o.static_tolerance = int(static_protection.get("tolerance", o.static_tolerance))
        o.fast_render = int(fast_render)
        o.linear_t = int(linear_t)
        if blend is not None:
            o.blend = _BLEND[blend]
        if pin is not None:
            o.skip_pin = int(not pin)
        if contrail is not None:
            o.contrail = _CONTRAIL[contrail]
        self.width, self.height = width, height
        self._e = engine
        self._h = lib.fh_generator_create(engine._h, model._h, byref(o))
        if not self._h:
            raise _error()
        self._out = (c_uint8 * (width * height * 4))()

    def warmup(self) -> int:
        """Pushes until the first that queues frames: 1 in realtime (the source frame itself), 3 in video."""
        return _check(_load().fh_generator_warmup(self._h))

    def _pop_all(self) -> list:
        lib, frames = _load(), []
        phase, real = c_float(), c_int()
        while _check(lib.fh_generator_pop(self._h, self._out, len(self._out), byref(phase), byref(real))) == 1:
            frames.append((bytes(self._out), phase.value, bool(real.value)))
        return frames

    def push(self, rgba, factor: int = 2) -> list:
        """One source frame; factor 2 = one in-between per source frame."""
        arr, n = _bytes(rgba)
        _check(_load().fh_generator_push(self._h, arr, n, factor))
        return self._pop_all()

    def push_at(self, rgba, phases: Sequence[float]) -> list:
        """Realtime: one source frame and the in-betweens at the given phases in (0, 1), in that order."""
        arr, n = _bytes(rgba)
        ph = (c_float * len(phases))(*phases)
        _check(_load().fh_generator_push_at(self._h, arr, n, ph, len(phases)))
        return self._pop_all()

    def close(self):
        if getattr(self, "_h", None):
            _load().fh_generator_destroy(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def __del__(self):
        self.close()


class Classification:
    """What Stream.classify found: kind ('motion' | 'cut' | 'hold'), mean, max (0..1), black, motion (the Pacer's
    units)."""

    def __init__(self, c: _Classification):
        self.kind = _KIND.get(c.kind, "motion")
        self.mean, self.max, self.black, self.motion = c.mean, c.max, bool(c.black), c.motion

    def __repr__(self):
        return f"Classification({self.kind}, mean={self.mean:.4f}, max={self.max:.4f}, motion={self.motion:.1f})"


class Push:
    """What Stream.push opened: ready, base_slot, stats_pending, start_pts, end_pts."""

    def __init__(self, p: _Push):
        self.ready, self.base_slot, self.stats_pending = bool(p.ready), p.base_slot, bool(p.stats_pending)
        self.start_pts, self.end_pts = p.start_pts, p.end_pts

    def __repr__(self):
        return f"Push(ready={self.ready}, base_slot={self.base_slot}, {self.start_pts}..{self.end_pts})"


def _stream_options(mode: str = "realtime", cadence: bool = False, scene_cut: Optional[float] = None,
                    held_frames=False, inputs: int = 4, outputs: int = 4) -> StreamOptions:
    o = _options(_load().fh_stream_options_init, StreamOptions)
    o.mode = _MODE[mode]
    o.cadence = int(cadence)
    if scene_cut is not None:
        o.scene_cut = float(scene_cut)
    o.held_frames = int(bool(held_frames))
    if isinstance(held_frames, dict):
        o.held_mean = float(held_frames.get("mean", 0.0))
        o.held_max = float(held_frames.get("max", 0.0))
    o.inputs, o.outputs = inputs, outputs
    return o


class Stream:
    """Frames with timestamps in, intervals out: Stream(engine, model, width, height, mode="realtime"|"video",
    cadence=False, scene_cut=None (the engine's default; 0 = never), held_frames=False|True|{"mean", "max"},
    inputs=4, outputs=4, plus the Session options). `model` may be a list, a ladder in order of preference: the auto
    settings go on to a later model where it keeps a larger network (report()["model"] says which runs)."""

    def __init__(self, engine: Engine, model, width: int, height: int, mode: str = "realtime",
                 cadence: bool = False, scene_cut: Optional[float] = None, held_frames=False, inputs: int = 4,
                 outputs: int = 4, **session_options):
        lib = _load()
        self._so = _session_options(width, height, **session_options)
        o = _stream_options(mode, cadence, scene_cut, held_frames, inputs, outputs)
        self.width, self.height = width, height
        self._e = engine
        if isinstance(model, (list, tuple)):
            handles = (c_void_p * len(model))(*[m._h for m in model])
            self._h = lib.fh_stream_create_ladder(engine._h, handles, len(model), byref(self._so), byref(o))
        else:
            self._h = lib.fh_stream_create(engine._h, model._h, byref(self._so), byref(o))
        if not self._h:
            raise _error()

    def add_input(self) -> int:
        return _check(_load().fh_stream_add_input(self._h, self._e._h))

    def add_output(self) -> int:
        return _check(_load().fh_stream_add_output(self._h, self._e._h))

    def remove_input(self, slot: int) -> None:
        """Releases an input slot (not one of the last frames pushed); the next slot added takes its index."""
        _check(_load().fh_stream_remove_input(self._h, self._e._h, slot))

    def remove_output(self, out: int) -> None:
        _check(_load().fh_stream_remove_output(self._h, self._e._h, out))

    def next_input(self, in_use: Sequence[int] = ()) -> Optional[int]:
        """The slot to write the next frame into, or None when the ring is exhausted."""
        arr = (c_uint32 * max(1, len(in_use)))(*in_use)
        slot = _load().fh_stream_next_input(self._h, arr, len(in_use))
        return None if slot < 0 else slot

    def write(self, slot: int, rgba) -> None:
        arr, n = _bytes(rgba)
        _check(_load().fh_stream_write_rgba(self._h, self._e._h, slot, arr, n))

    def write_mask(self, mask) -> None:
        arr, n = _bytes(mask)
        _check(_load().fh_stream_write_mask(self._h, self._e._h, arr, n))

    def classify(self, previous: int, slot: int) -> Optional[Classification]:
        """The pair's kind before pushing it; None when every readback is in flight (take it as motion)."""
        c = _Classification()
        return Classification(c) if _check(_load().fh_stream_classify(self._h, self._e._h, previous, slot, byref(c))) == 1 else None

    def classify_begin(self, previous: int, slot: int) -> bool:
        """`classify` without the wait: True when started (ask `classified` on later ticks until it is back, before
        the next one), False when there is no classifier or every readback is in flight (take the pair as motion)."""
        return _check(_load().fh_stream_classify_begin(self._h, self._e._h, previous, slot)) == 1

    def classified(self) -> Optional[Classification]:
        """The classification `classify_begin` started once it is back, None while it is on its way. Never waits."""
        c = _Classification()
        return Classification(c) if _check(_load().fh_stream_classified(self._h, self._e._h, byref(c))) == 1 else None

    def set_gpu_timing(self, on: bool = True) -> None:
        """The pushes and in-betweens from now on go out under timestamp queries, for `gpu_times`."""
        _check(_load().fh_stream_set_gpu_timing(self._h, int(on)))

    def gpu_times(self) -> dict:
        """The GPU times that came back so far, never waiting: {"pair_ms", "pairs", "mid_ms", "mids"} (the latest
        times, None before the first; how many came back: a new sample for Pacer.cost_sample when one grew)."""
        t = _GpuTimes()
        _check(_load().fh_stream_gpu_times(self._h, self._e._h, byref(t)))
        ms = _costs(_Costs(t.pair_ms, t.mid_ms, 0))
        return {"pair_ms": ms["pair_ms"], "pairs": t.pairs, "mid_ms": ms["mid_ms"], "mids": t.mids}

    def measure_costs(self) -> dict:
        """After `warm_up`, before the first real frame: times the pair stage and one in-between (about half a second
        of GPU work), remembers them for Engine.estimate, resets the stream. {"pair_ms", "mid_ms", "bytes"}."""
        c = _Costs()
        _check(_load().fh_stream_measure_costs(self._h, self._e._h, byref(c)))
        return _costs(c)

    def measure_costs_begin(self) -> None:
        """measure_costs in steps: then measure_costs_step until it returns the costs."""
        _check(_load().fh_stream_measure_costs_begin(self._h, self._e._h))

    def measure_costs_step(self) -> Optional[dict]:
        """One step of the measurement, never waiting on the GPU: None until the last, which returns what
        measure_costs returns."""
        c = _Costs()
        done = _check(_load().fh_stream_measure_costs_step(self._h, self._e._h, byref(c))) == 2
        return _costs(c) if done else None

    def push(self, slot: int, pts_ms: float) -> Push:
        p = _Push()
        _check(_load().fh_stream_push(self._h, self._e._h, slot, pts_ms, byref(p)))
        return Push(p)

    def push_idle(self, slot: int, pts_ms: float) -> Push:
        """`push` for a frame nothing will be generated before (`Pacer.wants_pair()` is False): no pair stage."""
        p = _Push()
        _check(_load().fh_stream_push_idle(self._h, self._e._h, slot, pts_ms, byref(p)))
        return Push(p)

    def set_held_test(self, region: Optional[Tuple[int, int, int, int]] = None, exact: Optional[int] = None) -> None:
        """What makes a frame new rather than a repeat of the last one the host accepted (pass that one's slot as
        `previous` to `classify`; drop a repeat): `region` (x, y, w, h) in frame pixels or None for the whole frame,
        `exact` a noise level 0..255 to compare every pixel of it (0 for a capture) or None for the sampled,
        noise-tolerant test of held_frames."""
        x, y, w, h = region if region is not None else (0, 0, 0, 0)
        _check(_load().fh_stream_set_held_test(self._h, x, y, w, h, -1 if exact is None else exact))

    def set_pair_slices(self, n: int) -> None:
        """The pair stage of the pushes from now on in `n` slices (`Pacer.pair_slices()`; 1 = whole): `push` submits
        the first, `slice` one more per display tick after the present."""
        _check(_load().fh_stream_set_pair_slices(self._h, n))

    def slice(self) -> int:
        """Submits the next slice of the last pushed pair; the slices left, 0 once it is all submitted
        (`Pacer.pair_ready` then)."""
        return _check(_load().fh_stream_slice(self._h))

    def slices_left(self) -> int:
        return _check(_load().fh_stream_slices_left(self._h))

    def resolve_stats(self) -> None:
        _check(_load().fh_stream_resolve_stats(self._h, self._e._h))

    def real_replaced(self) -> bool:
        return bool(_check(_load().fh_stream_real_replaced(self._h)))

    def generate(self, t: float, out: int) -> bool:
        """True when the output slot holds the frame, False when the source frame is enough (t 0 with no re-timing, or
        a held frame in video mode)."""
        return _check(_load().fh_stream_generate(self._h, self._e._h, t, out)) == 1

    def read(self, out: int) -> bytes:
        n = _frame_bytes(self._so)
        buf = (c_uint8 * n)()
        _check(_load().fh_stream_read_rgba(self._h, self._e._h, out, buf, n))
        return bytes(buf)

    def read_into(self, out: int, buf) -> None:
        """The frame into a writable buffer of at least a frame's bytes (a bytearray, a numpy array)."""
        arr, n = _writable(buf)
        _check(_load().fh_stream_read_rgba(self._h, self._e._h, out, arr, n))

    def warm_up(self) -> None:
        _check(_load().fh_stream_warm_up(self._h, self._e._h))

    def warm_up_begin(self) -> None:
        """warm_up in steps, for a host that keeps other streams of the engine going meanwhile: the warm-up runs now,
        then warm_up_step until it returns True. Until then the stream takes no frames."""
        _check(_load().fh_stream_warm_up_begin(self._h, self._e._h))

    def warm_up_step(self) -> bool:
        """One step of the warm-up, never waiting on the GPU (but for a device without timestamp queries); True when
        the stream is warmed up."""
        return _check(_load().fh_stream_warm_up_step(self._h, self._e._h)) == 2

    def reset(self) -> None:
        _check(_load().fh_stream_reset(self._h))

    def mouse(self, t: float, dx: float, dy: float) -> None:
        """Mouse counts at time t for the camera warp; t on the clock of push's pts (then arrival times in host ms)."""
        _check(_load().fh_stream_mouse(self._h, self._e._h, t, dx, dy))

    def set_mouse_captured(self, captured: bool) -> None:
        _check(_load().fh_stream_set_mouse_captured(self._h, int(bool(captured))))

    def set_warp_options(self, **options) -> None:
        """The camera warp's options with the names of FhWarpOptions (hfov_deg, lock_margin, lock_rel, lock_still,
        lock_still_rel, lock_confirm, middles), at any time; the ones not given are the defaults."""
        lib = _load()
        o = _options(lib.fh_warp_options_init, WarpOptions)
        for k, v in options.items():
            if k == "size" or not hasattr(o, k):
                raise TypeError(f"unknown warp option '{k}'")
            setattr(o, k, int(v) if isinstance(getattr(o, k), int) else float(v))
        _check(lib.fh_stream_set_warp_options(self._h, self._e._h, byref(o)))

    def warp(self, slot: int, out: int, now: float, output: bool = False) -> bool:
        """The frame about to be presented at now (input slot, or output slot with output=True) turned by the mouse
        motion since, into output slot out. True: present out; False: the warp is off, present the frame as it is."""
        return _check(_load().fh_stream_warp(self._h, self._e._h, int(output), slot, out, now)) == 1

    def report(self) -> dict:
        return _json(_load().fh_stream_report_json, self._h)

    def close(self):
        if getattr(self, "_h", None):
            _load().fh_stream_destroy(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def __del__(self):
        self.close()


class Request:
    """A frame to generate: phase t of the pair (previous, current), due at due_ms; retime and probe flags."""

    def __init__(self, r: _Request):
        self.id, self.previous, self.current, self.t = r.id, r.previous, r.current, r.t
        self.due_ms, self.retime, self.probe = r.due_ms, bool(r.retime), bool(r.probe)

    def __repr__(self):
        return f"Request({self.id}, t={self.t:.3f}, due={self.due_ms:.1f}, pair=({self.previous}, {self.current}))"


class Present:
    """What to show now: frame ('source' | 'output'), slot, due_ms, late_ms, mid, fallback."""

    def __init__(self, t: _Tick):
        self.frame = "source" if t.frame_kind == 0 else "output"
        self.slot, self.due_ms, self.late_ms = t.frame_id, t.due_ms, t.late_ms
        self.mid, self.fallback = bool(t.mid), bool(t.fallback)


class Tick:
    """present (a Present or None), generate (a list of Request), factor, dropped."""

    def __init__(self, t: _Tick, requests):
        self.present = Present(t) if t.has_present else None
        self.generate = requests
        self.factor, self.dropped = t.factor, t.dropped


class Pacer:
    """The scheduler between source frames and display ticks (ARCHITECTURE.md). Pacer(mode="auto" | int |
    "display_hz" | ("target", fps), **options) with the option names of PacerOptions; times are the host's
    monotonic milliseconds."""

    def __init__(self, mode="auto", **options):
        lib = _load()
        o = _options(lib.fh_pacer_options_init, PacerOptions)
        self._apply_mode(o, mode)
        for k, v in options.items():
            if not hasattr(o, k):
                raise TypeError(f"unknown Pacer option '{k}'")
            setattr(o, k, int(v) if isinstance(getattr(o, k), int) else float(v))
        self._h = lib.fh_pacer_create(byref(o))
        if not self._h:
            raise _error()
        self._reqs = (_Request * 256)()

    @staticmethod
    def _apply_mode(o: PacerOptions, mode):
        if mode == "auto":
            o.mode = 0
        elif mode == "display_hz":
            o.mode = 2
        elif isinstance(mode, int):
            o.mode, o.factor = 1, mode
        elif isinstance(mode, tuple) and mode[0] == "target":
            o.mode, o.target_fps = 3, float(mode[1])
        else:
            raise ValueError("mode is 'auto', an integer factor, 'display_hz' or ('target', fps)")

    def _requests(self, n: int):
        got = _check(_load().fh_pacer_requests(self._h, self._reqs, len(self._reqs)))
        if got > len(self._reqs):
            self._reqs = (_Request * got)()
            got = _check(_load().fh_pacer_requests(self._h, self._reqs, len(self._reqs)))
        return [Request(self._reqs[i]) for i in range(min(got, len(self._reqs)))]

    def tick(self, now_ms: float) -> Tick:
        t = _Tick()
        _check(_load().fh_pacer_tick(self._h, now_ms, byref(t)))
        return Tick(t, self._requests(t.requests) if t.requests else [])

    def poll(self, now_ms: float) -> Tick:
        """Between ticks, for a host that presents at any moment: what is due now. Poll after generated and at
        next_due, and keep calling tick every tick."""
        t = _Tick()
        _check(_load().fh_pacer_poll(self._h, now_ms, byref(t)))
        return Tick(t, self._requests(t.requests) if t.requests else [])

    def next_due(self) -> Optional[float]:
        """When to poll next unless a frame is generated before (host ms, may be past); None with nothing queued."""
        d = _load().fh_pacer_next_due(self._h)
        return None if d == float("inf") else d

    def source_frame(self, now_ms: float, slot: int, pts_ms: float, kind: str = "motion", motion: Optional[float] = None,
                     skipped: int = 0) -> list:
        """A source frame with its kind; returns the requests to generate before the pair changes."""
        f = _SourceFrame(slot, pts_ms, _KIND_CODE[kind], int(motion is not None), float(motion or 0.0), skipped)
        n = _check(_load().fh_pacer_source_frame(self._h, now_ms, byref(f)))
        return self._requests(n) if n else []

    def pair_ready(self, now_ms: float) -> list:
        """After source_frame and the push of that frame: the requests from the new pair that are due soon."""
        n = _check(_load().fh_pacer_pair_ready(self._h, now_ms))
        return self._requests(n) if n else []

    def generated(self, now_ms: float, request: int, output: int) -> None:
        _check(_load().fh_pacer_generated(self._h, now_ms, request, output))

    def skipped(self, request: int) -> None:
        _check(_load().fh_pacer_skipped(self._h, request))

    def deadline(self, request: int) -> Optional[float]:
        """Until when generating the request is still worth it (host ms): for an in-between later than its due_ms
        until the entry after it is due, for a re-time the slot of the source frame it replaces. None once the
        pacer no longer waits for it."""
        d = _load().fh_pacer_request_deadline(self._h, request)
        return None if d < 0 else d

    def wants_pair(self) -> bool:
        """After `source_frame`: whether the pair that frame closed will be generated from; False:
        `Stream.push_idle`."""
        return _check(_load().fh_pacer_wants_pair(self._h)) == 1

    def pair_slices(self) -> int:
        """After `source_frame`: the slices to cut the new pair into (`Stream.set_pair_slices`), 1 = whole."""
        return _check(_load().fh_pacer_pair_slices(self._h))

    def cost_sample(self, now_ms: float, stage: str, ms: float) -> bool:
        """Feeds a measured GPU time ('pair' | 'mid' | 'present'); False when ignored inside the settle window."""
        return _check(_load().fh_pacer_cost_sample(self._h, now_ms, _STAGE[stage], ms)) == 1

    def host_stall(self, now_ms: float, ms: float) -> None:
        _check(_load().fh_pacer_host_stall(self._h, now_ms, ms))

    def mode_change(self, now_ms: float) -> None:
        _check(_load().fh_pacer_mode_change(self._h, now_ms))

    def reset(self, now_ms: float) -> None:
        _check(_load().fh_pacer_reset(self._h, now_ms))

    def set_options(self, now_ms: float, mode="auto", **options) -> None:
        o = _options(_load().fh_pacer_options_init, PacerOptions)
        self._apply_mode(o, mode)
        for k, v in options.items():
            setattr(o, k, int(v) if isinstance(getattr(o, k), int) else float(v))
        _check(_load().fh_pacer_set_options(self._h, now_ms, byref(o)))

    def report(self) -> dict:
        return _json(_load().fh_pacer_report_json, self._h)

    def record(self, host: str = "") -> None:
        """Records every call from now on as a trace v1 (what flyhigh-dev replay reproduces); trace() reads it."""
        _check(_load().fh_pacer_record(self._h, host.encode()))

    def trace(self) -> dict:
        return _json(_load().fh_pacer_trace_json, self._h)

    def close(self):
        if getattr(self, "_h", None):
            _load().fh_pacer_destroy(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def __del__(self):
        self.close()
