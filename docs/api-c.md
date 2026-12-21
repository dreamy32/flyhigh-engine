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

HDR frames (ABI 1.15): `frame_format` 1 (rgba16float) or 2 (rgb10a2unorm), `encoding` 0 sRGB, 1 linear (scRGB), 2 PQ
BT.2020, `sdr_white` (a linear value, PQ nits; 0 = 1.0 and 203) and `headroom` (0 = 16) in the session options take
them in and give them out with `fast_render` ([integration](integration.md#hdr-frames)). `fh_*_write_rgba` and
`fh_*_read_rgba` then carry the format's texels (8 bytes a pixel for rgba16float, 4 for rgb10a2unorm), the D3D11 and
Vulkan imports take the session's format, and the session's and the stream's report JSON hold `frames`.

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
  960 px, lines on the short side), `k`, `repair`, `render` (0 model, 1 bilinear, 2 bicubic), `keep_static` with
  `static_frames` / `static_tolerance` / `static_cell`, `fast_render`, `linear_t`, `keep_maps`, `protection_mask` (the
  mask comes through `fh_session_write_mask` / `fh_stream_write_mask`, one byte per pixel), `nearest_source`,
  `precise_motion` with `precise_budget_ms` / `precise_iterations` / `source_fps` / `factor` (below), `skip_refine`,
  `tune` (the autotune table text). ABI 1.11 adds three realtime fields, 0 being the default of each: `blend` (0 FH_V1,
  1 decisive, 2 soft), `skip_pin` (1 turns FH_Pin off) and `contrail` (0 mouse, 1 on, 2 off; a stream runs it, a Core
  session and FlyHighFG ignore it). FH_V1 and FH_Pin need `fast_render`. ABI 1.15 adds `static_anchor` in the place of
  1.14's reserved field (0 auto, the default: all of FH_Anchor where `precise_motion` 2 or `k` 0 time it, else only the
  dense contours of overlays the world shows through, as before its hold; 1 all of it, never given up; 2 the dense
  contours; 3 off). It appends `crosswind` (FH_Crosswind) and `vernier` (FH_Vernier) (1 on, 0 off, the default;
  with `fast_render` and `linear_t`, [integration.md](integration.md#scrolling-text-and-fine-detail)). An option out
  of range fails `fh_session_create` with the field named in `fh_last_error`.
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
`fh_stream_read_rgba`, `fh_stream_warm_up`, `fh_stream_reset` (seek, decoder gap), `fh_stream_report_json`.
`fh_stream_set_held_test(st, x, y, w, h, exact)` (ABI 1.15) says what makes a frame new rather than a repeat: a region
in frame pixels (`w` or `h` 0 = the whole frame) and, with `exact` 0..255, every pixel of it compared at that noise
level (-1 = the sampled test of `held_frames`), for a capture host that drops its repeats
([integration.md](integration.md#realtime-or-video-mode)). Details: [ARCHITECTURE.md](../ARCHITECTURE.md).

Precise motion by budget (ABI 1.6): `precise_motion = 2` in `FhSessionOptions` with `precise_budget_ms` (0 = 6 ms).
`fh_stream_warm_up` times what a source frame costs (the pair stage, the t-dependent network and the in-betweens, one
at x2) and keeps precise motion when it fits the budget. The budget is for a 60 fps source at x2: `source_fps` (ABI
1.14; 0 = 60) scales it with the source's frame interval, and `factor` (ABI 1.14; 0 = 2) makes the timed cost count
`factor - 1` in-betweens, each with the t-dependent network where the render runs it for every frame. On a frame
above 800 lines with `internal_w/h` 0 and `precise_iterations` 0, once the 800-line stage fits, it tries the motion
on the frame's own size when that stage's time says it can fit half the budget, and keeps it when it does. Over the
budget, the motion is refined twice instead of three times and timed again, and past that the stream is rebuilt with
the plain pair stage; slots, imported textures and the mask stay. `k = 0` (auto, the default from ABI 1.7) does the
same for the plain stage: two passes when they fit the budget, else one, then one without the residual head
(`skip_refine`, ABI 1.9) and FH_Pin, then that with static protection on 2 x 2 cells (`static_cell` 2, ABI 1.10; with
`keep_static`, `fast_render` and no `protection_mask`), then, with `static_anchor` 0, that without FH_Anchor's hold and
then without FH_Anchor (ABI 1.15) and, with `internal_w/h` 0, a network on 352 and on 264 lines of a 1080p frame. A game
host sharing the GPU passes a lower budget. The report's `precise_motion`, `precise_iterations`, `k`, `refine`,
`static_cell`, `anchor` ("hold", "contours" or "off"), the internal size and `precise_pair_ms` say what it chose and
why. The timing submits runs back to back until one fits the budget or, for the first stage, for about 400 ms of GPU
time: a GPU that idled before the stream opened runs several times slower at its lower clocks until the load raises
them. While the frame's own size may follow, the 800-line stage is timed down to the time that needs.

In steps (ABI 1.15), for a host with several streams on the engine or a thread that must keep presenting:
`fh_stream_warm_up_begin` (the warm-up runs), then `fh_stream_warm_up_step` until it returns 2 (0: the GPU still has
the run it times, nothing done; 1: a piece done; -1: error). No step waits on the GPU, and the stream keeps at most one
timed run on it, so the other streams' work submitted between steps waits behind one pair at most; the longest step
builds a stage. A host that locks the engine's group (the threading rule) locks it for one step, not for the
warm-up. The stage kept is the one `fh_stream_warm_up` keeps; until the last step the stream refuses
`fh_stream_push` and `fh_stream_generate`. `fh_stream_measure_costs_begin` / `fh_stream_measure_costs_step` do the
same for `fh_stream_measure_costs` and fill the costs at 2.

Kernels ahead of a first open (ABI 1.15): `fh_engine_compiled_kernels_json` lists the kernels compiled on the device
so far, a JSON array of names to record after a warm-up; `fh_engine_precompile(engine, names, count)` compiles those of
the names not compiled yet and returns how many (a name compiled already, or unknown to this version, is skipped).
Passed one name a call before `fh_stream_create`, a call costs the compile of one kernel, up to 0.3 s on a 4090 on a
driver that has not seen it, and the open after them finds every kernel compiled. With autotune on and nothing tuned
yet for this GPU and driver, the open and the warm-up steps that build a stage still time their convolution shapes
([integration.md](integration.md#the-gpu-and-what-it-costs)).
`precise_pair_ms` is the time the choice was made on, at most the pair's time on raised clocks when it fits.
`precise_iterations` (ABI 1.8; 0 = three) sets where precise motion starts: a host that stores the report's
`precise_iterations` per device and passes it back skips timing the stages a GPU had no room for. A device without
GPU timestamps is timed from a submit to the queue's report that the work is done. A stream opened again on the same
engine with the same options starts at the stage the last warm-up kept, still timed, and steps down from there when it
no longer fits; with `tune_cache` set in `FhEngineOptions`, the next process does too.

A ladder of models (ABI 1.15): `fh_stream_create_ladder(engine, models, count, &so, &sto)` with `models[0]` the
preferred one, for example FlyHighFG2 then FlyHighFG2s. The auto settings walk the stages of all of them, the larger
network first and at one size the models in their order, so the cheaper model runs where the first would step below
the network it holds within the budget; a model's network is built only when the walk reaches one of its stages. The
report JSON's `model` and `model_index` say which runs. `fh_stream_create` is a ladder of one. A ladder stream
remembers what it measures under the model that runs; `fh_engine_estimate_ladder(engine, models, count, &so, &sto,
&costs)` gives the costs of the model it starts on, the one whose stage a warm-up with these options kept on the
device, else `models[0]`.

Camera warp (experimental; games): `fh_stream_mouse(st, engine, t_ms, dx, dy)` per mouse event, on the clock of `pts` (arrival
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
/* inputs: rgba8 or bgra8 (HDR frames: R16G16B16A16_FLOAT or R10G10B10A2_UNORM, the session's frame_format),
   D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE, the NT handle from
   IDXGIResource1::CreateSharedHandle */
int slot = fh_stream_import_d3d11(stream, engine, in_handle, width, height);
/* outputs: rgba8unorm (HDR frames: the session's format), also D3D11_BIND_UNORDERED_ACCESS |
   D3D11_BIND_SHADER_RESOURCE */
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
With `slice_pair` set in the options (C ABI 1.12) a pair that costs over 1.5 display ticks goes out in slices
between the host's presents: after `fh_pacer_source_frame`, `fh_stream_set_pair_slices(st, fh_pacer_pair_slices(pacer))`
before the push (which submits the first), and on each tick after the present `fh_stream_slice(st)`, which returns the
slices left; at 0 call `fh_pacer_pair_ready` and generate what it returns. The pair's in-betweens wait for it (at the
latest a tick past the last slice) and the delay covers the ticks the pair spans. Anything else run on the stream
first submits the slices left, so frames are those of a whole pair; `fh_stream_slices_left` says how many are left.
With `low_latency`, `uneven_source` (C ABI 1.13, in the place of 1.12's reserved field: a host built for 1.12 leaves
it 0) chooses for a source whose frames come unevenly, a game without a frame limiter: 0 keeps the least delay, the
picture as uneven as the frames; 1 shows it on an even grid for about half a source interval to a whole one more
delay ([integration.md](integration.md)). `half_rate` (C ABI 1.15) chooses what Auto does with `low_latency` for a
source near half the display's rate: 0 keeps x2 with the in-betweens the ticks have room for, 1 keeps x1, the least
delay. `timestamps` (C ABI 1.15, in the place of `half_rate`'s reserved field) says what `pts_ms` is: 0 the moment
the picture shows, 1 the moment the frame came, for a capture host that cannot tell whether a game holds a frame
limiter ([integration.md](integration.md)). `spread` 0 (C ABI 1.15) is auto.
`fh_set_gpu_priority(1)` (C ABI 1.4) puts the whole process's GPU work ahead of other processes' on Windows (1 set,
0 elsewhere): see [integration.md](integration.md).
`fh_pacer_set_options` changes options live. The C surface decides exactly what the Rust one does:
`crates/flyhigh-capi/tests/pacer_parity.rs` replays a recorded host trace through both and compares the reports.

## The GPU, what it costs, a lost device

ABI 1.15. What a host of a capture, a player or a game stream asks around its frames
([integration.md](integration.md#the-gpu-and-what-it-costs)).

```c
printf("engine %s\n", fh_version());                     /* the release, "0.25.1": key caches with it */

/* a settings screen's GPU list: the adapters fh_engine_create would try, in that order */
char list[8192]; fh_adapters_json(NULL, list, sizeof list);   /* [{"selector":"luid:...","name":...,"backend":...}] */
eo.adapter = "luid:0000000000012a4c";                    /* the GPU of the host's D3D11 device (DXGI_ADAPTER_DESC1) */
FhEngine* engine = fh_engine_create(&eo);                /* fh_engine_info: "adapter" and "skipped" */

FhCosts c; fh_engine_estimate(engine, model, &so, &sto, &c);   /* before opening: memory, and the times once measured */
FhStream* st = fh_stream_create(engine, model, &so, &sto);
fh_stream_warm_up(st, engine);
fh_stream_measure_costs(st, engine, &c);                 /* optional: about half a second, remembered per device */

fh_stream_set_gpu_timing(st, 1);                         /* then, in the display loop, nothing waits for the GPU: */
fh_stream_classify_begin(st, engine, previous, slot);    /* the kind comes back on a later tick */
if (fh_stream_classified(st, engine, &cls) == 1) { /* fh_pacer_source_frame, the push */ }
FhGpuTimes t; fh_stream_gpu_times(st, engine, &t);       /* feed the Pacer each new sample */
if (t.pairs > seen_pairs) fh_pacer_cost_sample(pacer, now, 0, t.pair_ms);
if (t.mids > seen_mids) fh_pacer_cost_sample(pacer, now, 1, t.mid_ms);

if (call_failed && fh_engine_lost(engine) == 1) { /* destroy streams, sessions, generators, the engine; create anew */ }
```

- `fh_version()` is the engine's release version, a static string.
- `fh_last_error_code()` says what kind of failure the last one on this thread was: `FH_ERROR_BUFFER_TOO_SMALL`
  (a JSON call's buffer; the message names the bytes needed: call again with a larger one), `FH_ERROR_DEVICE_LOST`
  (`fh_engine_lost`), `FH_ERROR_FAILED` for any other, 0 before the first failure. `fh_pacer_requests` returns how
  many requests there are in all: more than the buffer held means some were not copied, call again with a larger one.
- Adapters. `FhEngineOptions.adapter` also takes `"luid:"` and 16 hex digits (the LUID's `HighPart`, then
  `LowPart`: a GPU on Windows, through any backend that reaches it) and `"uuid:"` and 32 (Vulkan's `deviceUUID`, which
  a host's Vulkan device and CUDA report for the same GPU). A selector that names several adapters (one GPU through
  Vulkan, DX12 and GL) tries them in that order and goes on to the next when one makes no device; with no adapter set
  the platform's pick is tried first and then every other adapter of the allowed backends (`backend` 0: all of them),
  the discrete GPU before the integrated one, a native API before GL, the CPU's last. `fh_adapters_json(&eo, ...)`
  lists them for those options in that order; each entry's `selector` picks it. `fh_engine_info` has the one in use
  as `adapter` and the ones tried before it that made no device, with the reason, as `skipped`.
- A D3D11 texture of another GPU than the engine's is refused by the import calls with both GPUs and their LUIDs
  named, instead of failing later or as an out-of-memory error: create the engine with the texture's LUID. The
  software rasterizer's adapters (a machine without a GPU may list several) share their textures and are let through.
- Costs. `fh_engine_estimate` answers without opening a stream: the GPU times of the pair stage (with the work once a
  pair before its first in-between: under `linear_t` the t-dependent network at the middle) and of one in-between as a
  stream with the same session and stream options measured them on this device (`fh_stream_measure_costs`, or
  `fh_stream_gpu_times` while one runs; with `tune_cache` set, remembered across runs beside the autotune results), NaN
  when none has; and the bytes of GPU memory the stream reserves, its plans and the slots it made, by building the plans
  and freeing them (nothing runs on the GPU but the autotune of a new size). With the auto settings that is the first
  stage the warm-up times, the most such a stream holds; the report after the warm-up has what it kept.
  `fh_stream_report_json` has `costs` too: the times last measured and the bytes now.
- GPU times without waiting. `fh_stream_set_gpu_timing(st, 1)` puts the pushes and in-betweens under timestamp queries;
  `fh_stream_gpu_times` returns the latest that came back and how many of each so far. The pair's time carries the work
  once a pair before its first in-between (under `linear_t` the t-dependent network at the middle), which runs with that
  in-between: a pair and its in-betweens add up to what a source frame costs. A sliced pair is timed over all its
  slices. A device without timestamp queries (`"timestamps": false` in `fh_engine_info`) times nothing
  this way: `fh_stream_measure_costs` times it by the clock instead, once. `fh_stream_classify_begin` /
  `fh_stream_classified` are `fh_stream_classify` without its wait, one at a time (each classification feeds the
  ones after it). With these and pair slices a host's loop has no call that waits for the GPU: `examples/c/sliced.c`.
- A lost device (a driver reset or update, a GPU removed, sleep and resume on some drivers) fails the calls on it with
  -1 or NULL; `fh_engine_lost(engine)` returns 1 then (it asks the device without waiting), and once the loss is known
  every call given that engine fails at once with `FH_ERROR_DEVICE_LOST`. The destroy calls still free everything
  without waiting on the dead device.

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
through the C Pacer and the Rust one; `host.rs` checks the version, the error codes, the adapter list, the estimate
and the measured costs, the GPU times and classifications that never wait, and a lost device (a destroyed one).
