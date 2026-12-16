# C API

`crates/flyhigh-capi/` builds `flyhigh.dll` / `libflyhigh.so` / `libflyhigh.dylib` and a static library; the header
is `include/flyhigh.h`. C++, C#, Python and other FFI hosts call the same functions (P/Invoke, ctypes). The engine's
layers are opaque handles: `FhEngine` (the device), `FhModel`, `FhSession` (two frames in, one frame at phase `t`
out), `FhStream` (frames with timestamps in, intervals out), `FhPacer` (what to present on this tick, what to
generate) and `FhGenerator` (the CPU convenience: source frames in, the frames to display out, in order). Frames cross
the ABI as RGBA8 bytes (`width * height * 4`); GPU frames come in through the interop calls
(`fh_session_import_d3d11`, `fh_stream_import_d3d11`: [D3D11 interop](#d3d11-interop); [Vulkan
interop](#vulkan-interop) from the host's own Vulkan device). An engine, the models given to it and every session,
stream and generator made from them share state: use that group from one thread at a time (a pacer shares nothing).
A failed call returns `NULL` or `-1` and `fh_last_error()` has the message. All options and defaults:
[options.md](options.md).

## Versions and option structs

`FH_ABI_MAJOR` / `FH_ABI_MINOR` in the header are the C ABI it describes; `fh_abi_version(&major, &minor)` is the one
of the library that was loaded. A host built for (M, m) runs on a library (M, m') with m' >= m: the minor grows when
functions or option fields are added, the major when a struct's layout or a function's meaning changes. Check it once
at start, before the first options struct crosses the ABI.

Every `Fh*Options` struct begins with `uint32_t size`. Fill a struct with `fh_*_options_init(&o, sizeof o, ...)`,
change the fields you need and pass it: the library reads `size` bytes and keeps its own defaults for the fields a
host built against an older header does not have. A `size` bigger than the library's struct (a host newer than the
library) is refused with the sizes in `fh_last_error()`. The `fh_*_options_default()` functions that return a struct
by value are deprecated: the struct they return has the library's size, so they are safe only with the header the
library was built from. Use `fh_*_options_init`.

```c
uint32_t major, minor;
fh_abi_version(&major, &minor);
if (major != FH_ABI_MAJOR || minor < FH_ABI_MINOR) /* the library is too old or of another ABI */;

FhSessionOptions so;
fh_session_options_init(&so, sizeof so, 1920, 1080);   // 0, or -1 for a size the library does not know
so.fast_render = 1;
```

## Core

```c
#include "flyhigh.h"

FhEngineOptions eo;
fh_engine_options_init(&eo, sizeof eo);
FhEngine* engine = fh_engine_create(&eo);                       // the device, once; NULL = defaults
FhModel* model = fh_model_load("models");                       // graph.json, flyhighfg.json, flyhighfg.bin
FhSessionOptions so;
fh_session_options_init(&so, sizeof so, 1920, 1080);            // internal auto, k auto, repair 0, the model's sampler
FhSession* s = fh_session_create(engine, model, &so);           // the plans for one size

int a = fh_session_add_input(s), b = fh_session_add_input(s), out = fh_session_add_output(s);
fh_session_write_rgba(s, a, frame0, 1920 * 1080 * 4);
fh_session_write_rgba(s, b, frame1, 1920 * 1080 * 4);
fh_session_pair(s, a, b);                                       // the motion of the interval: the expensive half
fh_session_mid(s, 0.5f, out);                                   // phase 0.5 into the output slot: the cheap half
fh_session_read_rgba(s, out, rgba, 1920 * 1080 * 4);           // waits for the GPU
```

- `fh_engine_create(&FhEngineOptions)`: backend, tensor cores, autotune, adapter selector, precision, tune cache,
  compact memory, DXC path, as `EngineOptions`. `fh_engine_info` writes the device as JSON (name, kernel class
  `tc-f16` / `portable-f16` / `portable-f32`, timestamp queries, and on DX12 `shader_compiler`: `dxc`, or `fxc`
  when `dxcompiler.dll` was not found); `fh_engine_report_json` adds kernels compiled, autotune entries and tensor
  bytes, with live and peak allocation bytes in [`memory`](../ARCHITECTURE.md#options-and-reports).
  Destroy sessions and streams before the engine.
- `fh_model_load(dir)` / `fh_model_from_bytes(graph, len, manifest, len, weights, len)` load and check a checkpoint
  (format version, tensor table); `fh_model_info` is the model as JSON. Several models may live beside one engine.
- `FhSessionOptions`: `width`, `height`, `internal_w` / `internal_h` (0, 0 = automatic: the 480-line rung above
  960 px), `k`, `repair`, `render` (0 model, 1 bilinear, 2 bicubic), `keep_static` with `static_frames` /
  `static_tolerance` / `static_cell`, `fast_render`, `linear_t`, `keep_maps`, `protection_mask` (the mask comes
  through `fh_session_write_mask` / `fh_stream_write_mask`, one byte per pixel), `nearest_source`, `precise_motion`
  with `precise_budget_ms` / `precise_iterations` (below), `skip_refine`, `tune` (the autotune table text). ABI 1.11
  adds three realtime fields, 0 being the default of each: `blend` (0 FH_V1, 1 decisive, 2 soft), `skip_pin` (1 turns
  FH_Pin off) and `contrail` (0 mouse, 1 on, 2 off; a stream runs it, a Core session and FlyHighFG ignore it). FH_V1 and
  FH_Pin need `fast_render`. An option out of range fails `fh_session_create` with the field named in `fh_last_error`.
- `fh_session_pair_timed` / `fh_session_mid_timed` give GPU milliseconds from timestamp queries (1 measured, 0 none
  on this device). `fh_session_warm_up` compiles every kernel before the first real frame. `fh_session_generate` is
  `pair` and `mid` in one call. `fh_session_report_json`: sizes, plan steps, slots.

## Pacer recording

`fh_pacer_record(pacer, "my host")` makes the pacer record every call from then on; `fh_pacer_trace_json` writes the
`trace v1` so far, the file `flyhigh-dev replay` takes and the one to attach to a bug report.

## Stream

```c
FhStreamOptions sto;
fh_stream_options_init(&sto, sizeof sto);                       // realtime, scene cuts at 0.06, 4 + 4 slots
FhStream* st = fh_stream_create(engine, model, &so, &sto);
// per source frame, with its timestamp (media or capture time, milliseconds):
int slot = fh_stream_next_input(st, still_shown, n_still_shown);
fh_stream_write_rgba(st, engine, slot, frame, len);
FhClassification c; int kind = fh_stream_classify(st, engine, previous, slot, &c) == 1 ? c.kind : 0;   // motion / cut / hold
FhPush p; fh_stream_push(st, engine, slot, pts_ms, &p);          // runs the pair; p.ready = an interval can be generated
if (p.stats_pending) fh_stream_resolve_stats(st, engine);      // video + cadence
if (fh_stream_generate(st, engine, 0.5f, out) == 1) present_output(out); else present_source(p.base_slot);
```

`FhStreamOptions`: `mode` (0 realtime, 1 video with one frame of lookahead), `cadence`, `scene_cut` (the threshold;
0 = never), `held_frames` with `held_mean` / `held_max`, `inputs` / `outputs` created up front. `fh_stream_generate`
returns 1 written, 0 the source frame is enough (t = 0 without re-timing, or a held frame in video mode).
`fh_stream_read_rgba`, `fh_stream_warm_up`, `fh_stream_reset` (seek, decoder gap), `fh_stream_report_json`. Details:
[ARCHITECTURE.md](../ARCHITECTURE.md).

Precise motion by budget (ABI 1.6): `precise_motion = 2` in `FhSessionOptions` with `precise_budget_ms` (0 = 6 ms).
`fh_stream_warm_up` times what a source frame costs at x2 (the pair stage, the t-dependent network and one frame) and
keeps precise motion when it fits the budget. On a frame above 800 lines with `internal_w/h` 0 and
`precise_iterations` 0 it first tries the motion on the frame's own size, which must fit half the budget. Over the
budget, the motion is refined twice instead of three times and timed again, and past that the stream is rebuilt with
the plain pair stage; slots, imported textures and the mask stay. `k = 0` (auto, the default from ABI 1.7) does the
same for the plain stage: two passes when they fit the budget, else one, then one without the residual head
(`skip_refine`, ABI 1.9) and FH_Pin, then that with static protection on 2 x 2 cells (`static_cell` 2, ABI 1.10; with
`keep_static`, `fast_render` and no `protection_mask`) and, with `internal_w/h` 0, a network on 352 and on 264 lines
of a 1080p frame. A game host sharing the GPU passes a lower budget. The report's `precise_motion`,
`precise_iterations`, `k`, `refine`, `static_cell`, the internal size and `precise_pair_ms` say what it chose and why.
The timing submits runs back to back until one fits the budget or, for the first stage, for about 400 ms of GPU time:
a GPU that idled before the stream opened runs several times slower at its lower clocks until the load raises them.
`precise_pair_ms` is the time the choice was made on, at most the pair's time on raised clocks when it fits.
`precise_iterations` (ABI 1.8; 0 = three) sets where precise motion starts: a host that stores the report's
`precise_iterations` per device and passes it back skips timing the stages a GPU had no room for. A device without
GPU timestamps runs the cheapest stage.

Camera warp (games): `fh_stream_mouse(st, engine, t_ms, dx, dy)` per mouse event, on the clock of `pts` (arrival
times in host ms), `fh_stream_set_mouse_captured(st, 0 / 1)`, and at present time
`fh_stream_warp(st, engine, output, slot, out, now_ms)`: the frame you would present (input slot, or output slot
with `output` 1) turned by the mouse motion since, into output slot `out`; 1 = present `out`, 0 = present the frame
as it is ([integration guide](integration.md#input-latency-the-camera-warp)). The game's field of view and the
screen-lock thresholds go in `FhWarpOptions` (`fh_warp_options_init(&wo, sizeof wo)`, then
`fh_stream_set_warp_options(st, engine, &wo)`, at any time; [options.md](options.md#warp-options)), and so does
`middles` (ABI 1.11): 1 renders each generated frame from the camera the mouse had at its own moment (realtime,
`fast_render`). With `protection_mask` in the session options, the pixels `fh_stream_write_mask` protects are also
kept in place by the warp and left out of its shift search.

## D3D11 interop

For a host on D3D11 (a screen capture, a game) on Windows: shared textures go both ways with no copy and no Vulkan
device on the host's side. The engine must be on the same GPU, on the DX12 backend (ABI 1.5) or on the Vulkan one
with `VK_KHR_external_memory_win32`.

```c
/* inputs: rgba8 or bgra8, D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE, the NT handle from
   IDXGIResource1::CreateSharedHandle */
int slot = fh_stream_import_d3d11(stream, engine, in_handle, width, height);
/* outputs: rgba8unorm, also D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE */
int out = fh_stream_import_output_d3d11(stream, engine, out_handle, width, height);
/* ID3D11Device5::CreateFence(0, D3D11_FENCE_FLAG_SHARED), ID3D11Fence::CreateSharedHandle */
FhVkSemaphore* done = fh_d3d11_fence_import(engine, fence_handle);

/* host: the capture is written and complete (flush, then wait on the D3D11 side) */
fh_stream_push(stream, engine, slot, pts, &push);
fh_stream_generate(stream, engine, 0.5f, out);   /* written into the host's texture */
fh_vk_signal(engine, done, v);                    /* the fence reaches v once the engine is done */
/* host: ID3D11DeviceContext4::Wait(fence, v), then present or copy the texture */
```

- Import a texture before D3D11 first writes it, and before `fh_stream_warm_up`: NVIDIA's driver counts a texture
  written before the import twice in the process's video memory, and the warm-up adds slots of its own when it finds
  none. A host that imports everything opens the stream with `inputs = outputs = 0`.
- `fh_stream_remove_input` / `fh_stream_remove_output` release a slot (an import holds the memory until then); the
  next slot added, imported or not, takes the index. An input the stream still reads (one of the last frames pushed)
  is refused, and the slots the host still presents are the host's to keep.
- On DX12 the fence is a D3D12 fence opened from the same handle; `fh_vk_signal` sets it from the engine's queue
  all the same, and it cannot stand in for a semaphore of `fh_stream_copy_in` / `fh_stream_copy_out`.
- Rust: `interop::{d3d11_import_supported, d3d11_shared_texture, d3d11_shared_output}`,
  `vulkan_interop::{import_d3d11_fence, signal}` (Vulkan) or `interop::{import_d3d11_fence_dx12, signal_dx12}` (DX12),
  `add_input_texture` / `add_output_texture`.

## Vulkan interop

For a host with its own Vulkan device (an emulator, a game, a capture on Vulkan) on Windows and Linux: frames cross
on the GPU through memory and semaphores the host exports, with no copy through the CPU. The engine stays on its own
device (its own queue, its tensor-core kernels); the two devices must be on the same GPU and driver.

```c
uint8_t uuid[16];
if (fh_engine_vulkan_interop(engine, uuid) != 1) { /* the engine's device cannot import: another path */ }
/* compare uuid with the host's VkPhysicalDeviceIDProperties::deviceUUID; pick the engine's GPU with the
   adapter option ("10de:2803") when there are several */

uint32_t pitch = fh_vk_row_pitch(width);                  /* bytes per row, a multiple of 256 */
FhVkMemory m = { handle, allocation_size, memory_type_index };   /* the host's exported allocation */
FhVkBuffer* in = fh_vk_buffer_import(engine, &m, (uint64_t)pitch * height);
FhVkSemaphore* ready = fh_vk_semaphore_import(engine, ready_handle, 1);   /* 1 = timeline */

/* host: copy the frame into the buffer (RGBA8 rows of pitch bytes), signal `ready` to v on its queue */
fh_stream_copy_in(stream, engine, slot, in, pitch, ready, v);   /* the engine's copy waits for v */
fh_stream_push(stream, engine, slot, pts, &push);
fh_stream_generate(stream, engine, 0.5f, out);
fh_stream_copy_out(stream, engine, out, out_buffer, pitch, done, w);   /* signals `done` to w after it */
/* host: its copy out of out_buffer waits for `done` to reach w */
```

- The host allocates each buffer as a dedicated allocation (`VkMemoryDedicatedAllocateInfo`) for a buffer with
  `TRANSFER_SRC | TRANSFER_DST` usage, exported as `OPAQUE_WIN32` (an NT handle) on Windows or `OPAQUE_FD` on Linux,
  and passes its allocation size and memory type index: Vulkan requires the import to repeat them. Its device needs
  `VK_KHR_external_memory_win32` / `_fd` and `VK_KHR_external_semaphore_win32` / `_fd`.
- Buffers rather than images: an image's layout and compression belong to the device that made it; a buffer is the
  same bytes on both. The copies cost about 0.05 ms per 1080p frame each.
- A Windows handle stays the host's (close it after the import); a file descriptor belongs to the engine once the
  import succeeds.
- Semaphores: a timeline semaphore takes the value to wait for or signal (above 0), and the engine may wait before
  the host has submitted the signal. A binary one takes 0, and its signal must be submitted before the engine's wait.
  One semaphore per direction keeps each signalled by one queue only, so the values never have to be ordered across
  the two queues.
- `fh_vk_signal` signals with nothing copied. `fh_vk_semaphore_destroy` waits for the engine's queue first, so a
  pending wait or signal never outlives the semaphore. `fh_session_copy_in` / `fh_session_copy_out` do the same for
  a session's slots.
- Rust: `vulkan_interop::{supported, device_uuid, import_buffer, import_semaphore, copy_in, copy_out, signal}`.

## Pacer (`fh_pacer_*`)

The engine's scheduler for a host with its own display loop ([ARCHITECTURE.md](../ARCHITECTURE.md)): pure logic, no
clock, every call takes `now` in the host's monotonic milliseconds.

```c
FhPacerOptions o;
fh_pacer_options_init(&o, sizeof o);                     // mode 0 auto; 1 factor, 2 display rate, 3 target_fps
o.min_present_interval_ms = 0;                           // the host's present spacing limit, if it has one
FhPacer* pacer = fh_pacer_create(&o);

// per display tick (vsync):
FhTick tick; fh_pacer_tick(pacer, now_ms, &tick);
if (tick.has_present) present(tick.frame_kind == 0 ? source_slot(tick.frame_id) : output_slot(tick.frame_id));
FhRequest req[64]; int n = fh_pacer_requests(pacer, req, 64);
for (int i = 0; i < n; i++) {
    int out = next_output();                               // not a slot whose frame still waits in the queue
    if (fh_stream_generate(st, engine, req[i].t, out) == 1) fh_pacer_generated(pacer, now_ms, req[i].id, out);
    else fh_pacer_skipped(pacer, req[i].id);
}

// per source frame, once its kind (motion / cut / hold) is known:
FhSourceFrame f = { slot, pts_ms, kind, 1, motion, 0 };
n = fh_pacer_source_frame(pacer, now_ms, &f);           // requests of the previous pair: generate them first
fh_pacer_requests(pacer, req, 64); /* generate, report */
if (fh_pacer_wants_pair(pacer)) fh_stream_push(st, engine, slot, pts_ms, &p);
else fh_stream_push_idle(st, engine, slot, pts_ms, &p);  // a cut, a held frame, a factor of 1: no pair stage
```

The Pacer decides with the pair cost whether the GPU has time for a pair. A host that feeds
`fh_pacer_cost_sample` from its own measurements of `fh_stream_push` keeps measuring a real push now and then while
`fh_pacer_wants_pair` returns 0; a host that feeds none runs on `pair_cost_seed_ms` and `mid_cost_seed_ms`.

`fh_pacer_cost_sample` feeds measured GPU times (stage 0 pair, 1 mid, 2 present; 1 taken, 0 ignored inside the settle
window), `fh_pacer_mode_change` opens the settle window after a fullscreen change, `fh_pacer_reset` forgets the
history on a seek, `fh_pacer_report_json` writes the report (what was decided, measured and dropped, and why).
`fh_pacer_request_deadline(pacer, id)` says until when a request is still worth generating (-1 once the pacer no
longer waits for it): drop late requests past that, not past `due_ms`. For an in-between it is later than `due_ms`;
for a re-time (`retime` 1, video) it is the slot of the source frame it replaces, which can be earlier. A tick on
another thread between `fh_pacer_source_frame` and the push of that frame may ask for the new pair already: hold
such a request until the push. After the push, `fh_pacer_pair_ready(pacer, now)` (C ABI 1.2) returns how many
requests of the new pair are due soon (fetch them with `fh_pacer_requests` and generate them like a tick's), at once
instead of with the next tick. A host that presents at any moment (tearing, variable refresh) calls
`fh_pacer_poll(pacer, now, &tick)` (C ABI 1.4) after each `fh_pacer_generated` and at `fh_pacer_next_due(pacer)`
(infinity with nothing queued) and handles the result like a tick's; it keeps calling `fh_pacer_tick` every tick.
`fh_set_gpu_priority(1)` (C ABI 1.4) puts the whole process's GPU work ahead of other processes' on Windows (1 set,
0 elsewhere): see [integration.md](integration.md).
`fh_pacer_set_options` changes options live. The C surface decides exactly what the Rust one does:
`crates/flyhigh-capi/tests/pacer_parity.rs` replays a recorded host trace through both and compares the reports.

## Generator: the CPU convenience

```c
FhOptions go;
fh_options_init(&go, sizeof go, 1920, 1080);
FhGenerator* g = fh_generator_create(engine, model, &go);
for (each source frame) {
    int n = fh_generator_push(g, rgba, 1920 * 1080 * 4, 2);    // factor 2 = one in-between per source frame
    float phase; int real; uint8_t out[1920 * 1080 * 4];
    while (fh_generator_pop(g, out, sizeof out, &phase, &real) == 1) present(out, phase, real);
}
fh_generator_destroy(g);
```

`FhOptions` holds part of the session options (size, internal size, `k`, `repair`, sampler, static protection,
`fast_render`, `linear_t`, and from ABI 1.11 `blend`, `skip_pin` and `contrail`; the others keep their defaults) plus
`mode` (0 realtime, 1 video) and `cadence`; `push`
queues the frames to display in order (realtime: the in-betweens of (previous, this), then this frame; video: the
interval two frames back after the third push, `fh_generator_warmup` says how many). In realtime
`fh_generator_push_at(g, rgba, len, phases, n)` (ABI 1.11) generates the in-betweens at the given phases in (0, 1)
instead of evenly spaced ones, for a host that places frames on its own clock; video mode refuses it. It uploads and
reads back every frame; GPU hosts use the Core and the Stream instead.

## Zero-filled structs

A zero-filled struct has `size` 0 and is refused. Start from `fh_*_options_init`. With `size` (and a session's frame
size) set by hand, a zeroed `FhSessionOptions` or `FhOptions` keeps the defaults except static protection, which is
off (`keep_static`). In the other structs zero is not the default: a zeroed `FhStreamOptions` turns the scene-cut
test off and creates no slots up front, a zeroed `FhEngineOptions` turns tensor cores, autotune and compact memory
off, and a zeroed `FhWarpOptions` or `FhPacerOptions` is refused.

## Bindings

`bindings/python/flyhigh.py` (ctypes, standard library only) and `bindings/cpp/flyhigh.hpp` (header only, RAII) wrap
the engine, model, session, stream, generator and pacer calls of this ABI; `examples/c/` is a C host with a
`CMakeLists.txt`. See [bindings/README.md](../bindings/README.md).

## Tests

`crates/flyhigh-capi/tests/`: `defaults.rs` and `core.rs` check that the C defaults match the Rust ones and that every
option struct maps both ways without loss (no GPU); `core.rs` also generates an in-between through the Core and the
Stream from C on a GPU (`cargo test -p flyhigh-capi -- --ignored`); `pacer_parity.rs` replays a recorded host trace
through the C Pacer and the Rust one.
