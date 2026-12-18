# Changelog

Notable changes to the engine, in the format of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions
follow semantic versioning as described in [CONTRIBUTING.md](CONTRIBUTING.md).

## [Unreleased]

### Changed

- FlyHighFG2's global match takes about a sixth less GPU time, with the same output: each key's cell position is
  computed once per tile instead of in every comparison, and each lane overlaps the dot products of its two keys. The
  pair stage is 4 to 13% faster on an RTX 5070 Ti.
- With the fast render and periodic repair off, the frame carry no longer copies frame B's network-size input into
  frame A's slot in every pair: nothing reads it, as the render draws from the source textures. That is a 12 MB copy
  per pair at 1920 x 1056, 0.03 ms of GPU time on an RTX 5070 Ti (0.9 ms per second of 30 fps video), with the same
  output. `flyhigh-dev texbench --carried` times the pair as the carried pair the player runs.
- With the fast render and the precise stage, one kernel (`tex_pyr`) makes the network-size picture of each frame and
  the half and quarter levels the pair stage reads of it, with the picture only in workgroup memory. Before, the picture
  was written as a 12 MB tensor at 1920 x 1056 by `tex_down_sep` and read back by four antialiased `interp` steps. The
  levels are the same bits, so the output is unchanged. On an RTX 5070 Ti, whose 48 MB L2 holds that tensor, the time
  is the same as the three kernels it replaces; GPUs with a small cache should save the memory traffic.
  `FH_NO_PYRAMID=1` keeps the separate kernels for comparisons.

## [0.24.0] - 2026-12-17

### Added

- FH_Anchor: static protection holds overlays the world shows through, such as a minimap or a hotbar of half
  transparent slots, with the fast render. Their pixels change with the world behind them, so icons and numbers came
  out in pieces in generated frames while the camera turned. They are now found by the contours that stay while the
  world moves across them and kept in place as whole shapes. On by default with static protection; the environment
  variable `FH_ANCHOR=0` leaves it out for comparisons.

### Changed

- What static protection holds is mixed from both source frames by the in-between's phase, not half and half.

## [0.23.1] - 2026-12-17

### Fixed

- Every generated frame came out black on the fast render with precise motion where the frame's height, padded to 32,
  was 864, 1056 or 1568: a maximized window of 1920 x 1032, a 1680 x 1050 display, a 1536 x 864 or 2560 x 1552 picture
  (since 0.20.0; the heights may differ on other GPUs). The downscale to the network's size found the input rows of a
  tile and of a pixel apart, the two could round to different rows, and the row past the tile divided by zero.
- The Linux library of the release asked for glibc 2.43 and did not load on Ubuntu 24.04; it is built on 22.04 now.

## [0.23.0] - 2026-12-16

### Added

- FlyHighFG2 (`models/flyhighfg2`, 768 k parameters), the model for games and video, and FlyHighFG2s
  (`models/flyhighfg2s`, 245 k), its light version without the global match, for GPUs too slow for FlyHighFG2.
  FlyHighFG in `models/` stays the default of the examples and tools (models/README.md).
- Model format 2, which the FlyHighFG2 models need (docs/model-format.md): the graph ops `gmatch` (global matching),
  `fill_t`, `contrail_feats` and `contrail_plane`, convex upsampling with weights the op names, and a render without
  the residual head and with a fourth visibility class (the pixel unmoved in both sources, mixed by the phase).
- Session option `blend` (C `blend` in place of `reserved`, ABI 1.11; browser and Python `blend`): how an in-between
  mixes its two warped sources where they disagree. `soft` weights them by visibility; `decisive` lets each pixel take
  one source, which leaves seams; `fh_v1` (FH_V1, the realtime default) decides by the visibility vote over a box of
  about 64 px, feathered into a mix where the vote is close, and with `linear_t` moves the pick to the nearer source
  off the middle (none between t = 0.4 and 0.6, all of it from a quarter of the interval out). FH_V1 needs
  `fast_render` (the exact render takes `soft`); video mode keeps `soft`. On the fast render both picks follow a fade:
  the warped sources are first brought to the light of the phase, and a frame of one colour picks nothing.
- Session option `pin` (C `skip_pin`, ABI 1.11; browser and Python `pin`), FH_Pin, on by default in realtime with the
  fast render: a pixel where the source frames agree over a textured 5 x 5 patch but the warped frames do not stands on
  the screen while the world behind it moves (a HUD panel too young for static protection) and keeps the sources' mean.
  The patches are measured once a pair, not per generated frame. Under `k` auto the stages below one pass drop it
  with the residual head.
- Session option `contrail` (C `contrail`, ABI 1.11; browser and Python `contrail`), FH_Contrail, realtime: with a
  FlyHighFG2 model an in-between follows the acceleration seen across the previous pair instead of the straight path
  from A to B. FlyHighFG2 learned the bend, FlyHighFG2s computes it from the two pairs' motion. `mouse` (the default)
  fades the learned bend out where a pair moves 12 to 24 px of an 800-line picture while the host's mouse drives the
  camera (the camera warp is on), since a flick does not keep the acceleration of the pair before it; `on` keeps the
  bend, `off` drops it. FlyHighFG ignores the option, and so does a Core session, which is handed each pair on its own
  and cannot tell which pair came before: FH_Contrail needs a Stream or a Generator.
- `FH_BLEND`, `FH_PIN` and `FH_CONTRAIL` in the environment set the defaults of the three options.
- `WarpOptions::middles` (C `FhWarpOptions.middles`, ABI 1.11; browser and Python `middles`; `FH_MOUSE_MIDDLE=1` sets
  the default), off by default: in realtime with the fast render, while the camera warp is on, a generated frame is
  rendered from the camera the mouse had at its own moment instead of the blend of its sources' cameras, so a turn
  that speeds up or slows down between two source frames shows where the camera was. Only what moves with the camera
  is moved (a weapon or the HUD stays). `FhWarpOptions.reserved` must be 0.
- The model meta bounds the auto stages (`flyhighfg.json`): precise motion runs at most `lifted_iterations` fine
  iterations on its lifted level, and `precise_motion` auto drops the stages that become the same; `k` auto runs at
  most `default_K` refinement passes (two for FlyHighFG, one for the FlyHighFG2 models). Past them a model drifts
  instead of refining.
- The Session and Stream reports give `blend`, `pin` and `contrail` as they are in effect, the camera warp's report
  `middles`.
- `Generator::push_at` (C `fh_generator_push_at`, ABI 1.11): in realtime, the in-betweens of a source frame at the
  phases the host gives, in that order, instead of evenly spaced ones, for a host that places frames on its own clock.
- C `FhOptions` `blend`, `skip_pin` and `contrail` (ABI 1.11): the generator takes the realtime options a session
  has.
- Python `Generator` and C++ `fh::Generator` (`push`, `push_at`), and the camera warp in C++ (`Stream::mouse`,
  `setMouseCaptured`, `setWarpOptions`, `warp`).

### Changed

- Precise motion `auto` on frames above 800 lines, with `internal` auto and no `precise_iterations` given, first tries
  the motion on the frame's own size and keeps it within half of `precise_budget_ms`, then the 800-line stage and the
  cheaper ones as before. A host that remembers the stage a device kept remembers this one by its internal size.
- `models/models.json` lists only the three shipped models, without the `shipped` and `parity_fixture` fields; the
  self-test's default parity golden is `fixtures/flyhighfg`.

### Fixed

- A model is checked at load for the channels its ops read and the shapes of their weights (`docs/model-format.md`,
  "What the loader checks"): a graph that read a tensor no op had made, fed an op the wrong number of channels (a
  three-plane visibility map to a four-class render, a two-plane motion to the FH_Contrail features) or carried convex
  upsampling or FiLM weights of the wrong shape loaded and then failed when a session was built or rendered other
  planes' data. A format 1 model with a format 2 op, and a `meta` key of the wrong type (`"1"` or `1.0` for
  `default_K`), are refused too, and so are attribute values the plan cannot be built with (a `stride` or an `avgpool`
  `k` of 0, which divided by zero) and a graph that does not end in the render the builder looks for.
- A `k` outside the model's `K_range` is refused: FlyHighFG2 ran three passes with `k` 3 though it accepts two.
- Two convex upsampling ops that read one hidden state with different weights both got the weights of the last one.
- A Stream that ran its pair stage again to time it (the stage pick at start, `pair_cost_ms`) ran it as a first pair,
  so that pair's frames lost FH_Contrail's bend.
- `linear_t`: a frame off the middle (x3 and up, or any phase of a display grid) read the motion of the middle at its
  own pixel, though the content there stood part of its motion away at the middle, so edges of moving things lagged
  or led. It now reads the motion where that content stood (two more reads of the motion per pixel).
- The camera warp's calibration took the lag whose robust fit scored best, and a robust fit drops what a wrong lag
  fails to explain, so it could settle on a wrong lag. The lag is now the one with the smallest sum of absolute errors
  over all pairs, the gain a robust fit at that lag.
- The camera warp's calibration took mouse input that was not a number into every count after it; such input is now
  dropped.
- `api::Engine::load` and `from_parts` loaded a model without the checks of `Model::from_dir` (the format version, the
  tensor table, the graph); they run them now.

## [0.22.0] - 2026-12-13

### Changed

- Precise motion applies to frames above 960 px on the long side (was 1280): 1280 x 720, 1024 x 768, 1280 x 960 and
  the like took the plain pair stage on a 480-line picture, well below the frame, and lost the small and fast motion
  that the frame size keeps. A frame of 800 lines or fewer runs it on half of itself and the frame. `auto` keeps it
  only within `precise_budget_ms`, so a GPU without room for it stays on the plain stage.

## [0.21.1] - 2026-12-13

### Fixed

- Precise motion on frames whose coarse motion level has an odd number of positions, among them 1440 x 1080 (4:3
  video at 1080p) and 2560 x 1080 (21:9): the channel concat addressed that level by pairs of values, so every other
  channel started one value off and the motion was wrong over the whole frame. Such planes now take a concat of one
  value a thread (`chcopy_odd`, in the kernel and precompile lists). A plane whose size is not a multiple of 4 also
  no longer takes the split-K convolution, whose finish reads four outputs of one channel at a time.
- A Session without the residual head (`refine` off) and the exact render at the frame size (frames up to 960 px, or
  `Internal::Frame`) stopped while building its plan: the render now reads zeros there, as the plan already gave
  every other render.
- Static protection with `frames` 1 mixed the sources' mean into half of every moving pixel; a pixel that changed in
  the pair now takes no share at any setting. Frames at 2 or more are unchanged.
- Removing an input or an output slot left the periodic-structure repair's pan correction (`repair` 2) and the
  cadence composite with steps bound to the removed textures, which a slot added at the same index could then hit.

## [0.21.0] - 2026-12-13

### Changed

- The fast path downscales the source frames straight to the quarter size the network's encoder starts from, instead
  of to the network's size and then again to its quarter: the two antialiased downscales composed into one filter
  (weights made once on the CPU), run as a vertical pass from the frame and a horizontal one (`tex_down_v`,
  `tex_down_h`). The encoder sees the same input up to the f16 rounding of the network-size image this path no longer
  makes, so frames are not bit-identical to 0.20. With repair off (the default); `FH_TEX_DOWN_TWO=1` keeps the two
  downscales. Downscales past about 4.5x to the network's size take the same two passes instead of the 2D window.
- Static protection on the fast path: the age pass handles four 8 x 8 tiles a workgroup, so a row of it reads whole
  memory segments, and writes a bit per position of whether its age reaches the protecting age; the mask the fast
  render reads (`static_mask_bits`, which replaces `static_mask`) is made from those bits, three words a word instead
  of three ages a pixel. Frames unchanged.
- `kernel_wgsl` and `precompile` know the new kernels `tex_down_v`, `tex_down_h` and `static_mask_bits`, and no longer
  `static_mask`: a host's recorded list with the old name skips it, as with any name that is not a kernel.

## [0.20.1] - 2026-12-12

### Fixed

- Precise motion could stop at its first pair with a validation error (one buffer bound for reading and for writing
  in one dispatch) on some GPUs, seen on GeForce GTX 16, RTX 20 and RTX 30 series: the fine block's fused input was
  built when the run's output had been given the buffer of a source the run reads. Such a run keeps its separate
  steps. Since 0.17.0. On Turing GPUs the fused input rounds a few values one f16 step apart from the separate steps,
  not bit for bit as 0.17.0 said.

## [0.20.0] - 2026-12-12

### Added

- `SessionOptions::refine` (C `FhSessionOptions.skip_refine` in place of `reserved`, ABI 1.9; browser `refine`, Python
  `refine`): the residual head of the t-dependent network, on by default. Off is cheaper on slow GPUs and a little
  softer on drawn content.
- `flyhigh-dev texbench --auto` (the stage a Stream's warm-up keeps, `--budget`) and `--no-refine`; texbench also
  reports the t-dependent network a pair runs once with `linear_t` and what a source frame costs at x2.
- `FH_WIDTHS=1 flyhigh-dev microbench`: one 3x3 convolution per width and size, on the best kernel.
- `StaticProtection::cell` (C `FhSessionOptions.static_cell`, ABI 1.10; browser and Python `cell` in the static
  protection object): 2 tests and keeps cells of 2 x 2 pixels instead of each pixel, with the fast render and no
  protection mask, for a quarter of the protection's GPU time. The stream report's `static_cell` says which ran.
- Winograd F(4x4,3x3) convolution candidates for the autotune (`wino`, `wino64`, stride 1, every kernel class): a
  quarter of the multiplies of the direct conv. They win most layers on GPUs without tensor cores and many on GPUs with
  them; a conv they win is not bit-identical to before. `FH_NO_WINO=1` leaves them out.

### Changed

- The auto settings time what a source frame costs at x2 (the pair stage, the t-dependent network and one frame), not
  the pair stage alone, so a stage that fits the budget fits the GPU. `precise_budget_ms` has that meaning and
  defaults to 6 ms (it was 4 ms for the pair stage alone). Under `k` auto a Stream steps on below one pass: one pass
  without the residual head, then that with static protection on 2 x 2 cells (with the fast render and no protection
  mask), then, with `internal` auto, networks on 352 and on 264 lines of a 1080p frame, for GPUs that cannot afford
  the 480-line rung. A game host that shares the GPU sets a lower budget.
- The fast render's bicubic sampling takes 5 bilinear samples per source instead of 16 texels: the same Keys cubic
  from 3 x 3 bilinear samples, the four corner ones left out (each weighs at most about 1 %, the rest renormalized),
  with the sampler's interpolation weights (8 fractional bits on NVIDIA), so frames are not bit-identical to 0.19.
  Faster where texture units limit the render.
- The fast render reads its quarter-cell maps from a texture array (`pack_maps`, once per t-dependent network) with
  the hardware's bilinear filter: three samples a pixel instead of forty loads and their interpolation. The filter's
  weights are coarser than f32, so frames are not bit-identical to 0.19; on the f32 path the maps are stored in f16.
- The autotune times `tiled8p` on GPUs without tensor cores, where it beats `tiled8`.
- Static protection: the lock pass handles four tiles a workgroup and four pixels a thread, and the age pass stops
  looking at a pixel's neighbours at the first one that shows texture. Frames unchanged.
- The fast path's downscale of the source frames to the network's size filters each tile's input rows across once and
  then down (`tex_down_sep`), the same separable weights in another order: half the cost at the 352- and 264-line
  sizes. Downscales past about 4.5x keep the 2D window. Not bit-identical (summation order).
- Convex upsampling's weights (a conv of the hidden state, which does not depend on t) are made once a pair instead of
  in every in-between of the exact render. Frames unchanged.
- The fast render's static protection reads one bit per source position from a mask built once a pair
  (`static_mask`) instead of up to nine ages around it, which cost the most once ages build up under a HUD. Frames
  unchanged.

### Fixed

- `compute_budget` capped only the exact modes (a target rate, the display rate). Auto and a fixed factor now keep to
  it as well (Auto to 0.85 / 0.9 of it, as at the default), so a host that lowers it to leave a game the GPU gets
  fewer in-betweens there too. At the default nothing changes.
- A 175 Hz display was taken for 180 Hz (the nearest listed rate within 3 %), so Auto saw 60 fps as an even 3x and
  played 2x, 120 frames on 175 ticks, instead of a frame on every tick; 170 Hz could read as 165. The 160, 170, 175,
  185, 200, 280, 300 and 390 Hz panels are now listed.
- The fine block's fused input (`fine_a`, `fine_b`) was left out of a plan whose concat output had been given the
  buffer of an intermediate of the same run; the plan then ran the separate steps it replaces. Frames unchanged.

## [0.19.0] - 2026-12-11

### Added

- `precise_iterations` (C `FhSessionOptions.precise_iterations`, ABI 1.8; browser `preciseIterations`): the
  refinements of precise motion, 1 to 3, 0 = three. Under `precise_motion` auto a stream starts there and steps down,
  so a host that remembers the stage a device kept last time skips timing the stages above it. A GPU without room for
  three refinements no longer spends the first stage's load on every warm-up (about 0.4 s in a browser).

### Fixed

- The browser docs named `k` 1 and `repair` 1 as the session defaults; they are 0 (auto) and 0 since 0.18.0.

## [0.18.1] - 2026-12-11

### Added

- `flyhigh-dev texbench --k`: the refinement passes of the timed pair stage.
- `Gpu::gpu_time_for_budget_ms_async`, `Stream::probe_budget_ms` and `PRECISE_PROBE_RAMP_MS`: the timing the auto
  settings use, for a host that drives `precise_probe` and `precise_settle` itself.

### Fixed

- `k` auto and `precise_motion` auto timed the pair stage with five single runs, a readback between each. A GPU that
  had idled ran them at its lower clocks, several times slower, so a stream opened after a pause (a game starting, a
  setting changed) often kept one pass, or gave precise motion up, on a GPU with room for them. The warm-up now
  submits runs back to back until one fits the budget or, for the first stage, until about 400 ms of GPU time has
  raised the clocks; a first stage over the budget adds up to that much to the warm-up.
- The browser module's `autotune` passed `k` as given, so with `k` auto, the default since 0.18.0, it tuned a network
  without refinement passes. It tunes the passes the session runs.
- The docs of `api::Options::repair`, `fh_options_init` and `FH_GMHS` still named repair 1 as the default; it is 0
  since 0.18.0.

## [0.18.0] - 2026-12-11

### Changed

- `k` 0 is auto and the default: a stream times the plain pair stage with two refinement passes at its warm-up and
  keeps them when the pair fits `precise_budget_ms`, else runs one; a session runs two. Two passes follow motion
  closer, at about a quarter more GPU time for the plain pair. Under `precise_motion` auto the steps continue below
  precise motion: three refinements, two, then the plain stage with two passes and one. A host that sets `k` keeps
  it. `api::Options` (and `fh_generator_create`) default to auto as well, running two. C: `k = 0` and the new default
  from ABI 1.7.
- Periodic-structure repair is off by default (`repair` 0): it changed next to nothing on recorded games, video and
  drawn fences for about a tenth of the pair's GPU time. Drawn content can still ask for 1 or 2.
- Precise motion refines the motion three times on its 800-line picture instead of twice: small moving objects and
  their edges follow the motion closer, at a sixth more GPU time for the pair. `precise_motion` auto steps down to two
  refinements before it gives precise motion up, so a GPU that fitted precise motion before keeps it; the stream report
  gives `precise_iterations`.

## [0.17.1] - 2026-12-11

### Fixed

- The Pacer judges a change of the source rate on the trimmed mean of the last quarter second of frame intervals,
  not on runs of single intervals. A capture whose frames arrive on a 240 Hz display's ticks, 4 to 21 ms apart around
  13 ms, read as a rate change every second or so, and every change moved the output grid and dropped the planned
  in-betweens. A recorded capture of a 60 fps video now changes rate twice in ten seconds instead of fourteen times,
  a dragged window twice instead of seven times; video sources keep their cadence as before.

## [0.17.0] - 2026-12-11

### Added

- `precise_motion` auto, with `precise_budget_ms` (default 4 ms): a stream builds with precise motion, times its pair
  at the warm-up and keeps it when the pair fits the budget, else rebuilds with the plain pair stage, keeping its
  slots, imported textures and mask. GPUs with room get the more precise motion without the host measuring, weaker
  ones lose nothing. The stream report gives `precise_motion` and `precise_pair_ms`. A device without GPU timestamps
  runs the plain pair stage. C: `precise_motion = 2` and the new `precise_budget_ms` field of `FhSessionOptions`
  (C ABI 1.6), settled by `fh_stream_warm_up`; browser: `preciseMotion: 'auto'`, `preciseBudgetMs`, and
  `await stream.settlePrecise()` after `warmUp` (the `warmUp` helper of `adapters.js` does it); Python:
  `precise_motion="auto"`, `precise_budget_ms`.

### Changed

- The input of the fine motion block is built by two kernels instead of eight or nine: the warps of both frames'
  features and images, their luma, the SAD volume, the concatenation and, before a direct convolution, its shifted
  copies. The frames are the same bit for bit. A pair with precise motion costs 3 to 6 % less, a plain pair about 2 %,
  and the intermediate tensors are gone. `FH_NO_FUSE=1` keeps the separate steps.
- `SessionOptions::precise_motion` is a `PreciseMotion` (`Off`, `On`, `Auto`) instead of a `bool`; the environment
  variable `FH_PRECISE` also takes `auto`.

## [0.16.0] - 2026-12-11

### Added

- D3D11 textures and fences on the DX12 backend too, not only on Vulkan: `interop::d3d11_shared_texture` /
  `d3d11_shared_output` open the shared handle in D3D12, and `interop::{import_d3d11_fence_dx12, signal_dx12}` set a
  shared `ID3D11Fence` from the engine's queue. In C the same calls work on a DX12 engine (`fh_session_import_d3d11`,
  `fh_stream_import_d3d11`, their `_output_` variants, `fh_d3d11_fence_import` with `fh_vk_signal`; C ABI 1.5), so a
  D3D11 host on a GPU without a usable Vulkan driver hands its frames over without copies through the CPU.

### Changed

- Static protection costs what it protects rather than the whole frame, with the same frames bit for bit: the sources
  are compared once per pair and the search for motion around a pixel runs only near a change. On a still picture a
  pair costs about a quarter less with the fast render and about 40 % less with the exact one; a moving picture
  costs the same as before.

### Fixed

- Destroying a stream, a session or a generator gives its GPU memory back at once. Writes staged on the queue kept
  what they touched until the next submission, and wgpu frees a resource only once it sees its last submission
  finish: a stream destroyed before its first frame kept its memory until other work was submitted, and the last
  stream before a pause kept it until the engine was destroyed. `fh_stream_destroy`, `fh_session_destroy` and
  `fh_generator_destroy` (and dropping `Stream`, `Session`, `api::Generator`) now submit what is staged and wait for
  the GPU to finish the work submitted so far.

## [0.15.3] - 2026-12-10

### Fixed

- With `nearest_source` on the exact render, the nearer source frame was written over pixels static protection holds,
  so a HUD over a moving picture (text, counters, a crosshair) moved with it about twice as much as without
  `nearest_source`. Those pixels, and the ones whose nearer-source sample is held, now stay as rendered.
- A fixed factor at the edge of the GPU budget switched between two factors every second or so (x3 and x4) as the
  measured costs wobbled across the budget, and every switch moved the output grid. It now steps down when the work
  no longer fits 90 % of the source interval and back up only once the higher factor fits 80 %, judged on the smoothed
  source interval instead of each interval's own length.

## [0.15.2] - 2026-12-10

### Fixed

- With `low_latency`, a `spread` below 1 on a display without room for it (x4 from 60 fps on 240 Hz) dropped more
  frames and showed them later than `spread` 1. There it now schedules exactly as 1, and a long source interval after
  a skipped frame no longer crowds the in-betweens of the short intervals after it.

## [0.15.1] - 2026-12-10

### Fixed

- Precise motion runs two iterations on its lifted level again. The single iteration of 0.15.0 lost quality on game
  footage with a HUD; with two, the v6s weights are ahead of v6p on every bench set. The pair costs what it did in
  0.14.0.

## [0.15.0] - 2026-12-10

### Added

- `set_gpu_priority(GpuPriority::Realtime)` (C `fh_set_gpu_priority`, C ABI 1.4; Python `set_gpu_priority`, C++
  `fh::setGpuPriority`): on Windows the process's GPU work goes ahead of other processes', a game's frames included.
  It needs no administrator rights. Elsewhere it does nothing and says so.
- `Pacer::poll(now)` and `Pacer::next_due_ms()` (C `fh_pacer_poll` / `fh_pacer_next_due`, C ABI 1.4; JavaScript
  `poll` / `nextDue`, Python `poll` / `next_due`, C++ `poll` / `nextDue`): a host that can present at any moment
  (tearing, or a variable refresh rate) shows frames when they are due instead of on the next display tick. Ticks
  still measure the display.
- `PacerOptions::spread` (C `FhPacerOptions.spread`, ABI 1.4), with `low_latency`: the share of a source interval its
  in-betweens and the next source frame take. Below 1 the source frame is shown sooner and a late source frame holds
  back only itself. Never below a tick per frame (half a tick when the host polls). Default 1, which schedules as
  before.

### Changed

- New model weights, v6s, and precise motion runs one iteration on its lifted level (two before), which makes the
  1080p pair about a fifth faster.
- Static protection also holds HUD elements that change in place: counters, timers, health bars.
- A faster pair stage, with the same frames: a long plan reaches the GPU while the CPU still records it, and the GMHS
  stage costs less than half of what it did. A new autotune candidate for the tensor-core direct convolution
  (`direct2`) is about 10 % faster on small layers; its frames differ from the other kernel's within rounding.
- `pacer::trace::replay_host` takes a `Host` (GPU time, `pair_ready`, and a host that polls); `flyhigh-dev replay
  --poll` replays a trace as such a host.
- Factors up to 32 (`max_factor`, `RateMode::Factor`; C `max_factor` / `factor`); the default stays 8. Auto keeps a
  factor within what the queue holds in every mode, so a host that raises `max_factor` raises `queue_capacity` too.

### Fixed

- With `low_latency` the presentation delay climbed while the source was at rest (a blinking cursor, a clock) and
  took seconds to come down once it moved again.
- Precise motion at an internal size of 856 x 480 failed to build.
- `Session::pair_timed` (C `fh_session_pair_timed`, Python `pair_timed`) did not make its pair the session's pair.
- A display faster than 500 Hz was taken for a 60 Hz one, so Auto generated nothing on 540 or 1000 Hz.
- The edges of a pan doubled and smeared: the render blended in a source that has nothing there.

## [0.14.0] - 2026-12-09

### Added

- Outputs the host owns: a D3D11 texture shared through an NT handle becomes an output slot
  (`interop::d3d11_shared_output` + `add_output_texture` on a session or a stream; C `fh_session_import_output_d3d11`
  / `fh_stream_import_output_d3d11`, C ABI 1.3) and the generator writes the in-betweens straight into it, with no
  copy and no Vulkan device on the host's side. A shared `ID3D11Fence` orders the two
  (`vulkan_interop::import_d3d11_fence`, C `fh_d3d11_fence_import`, then `fh_vk_signal`; D3D11 waits for the
  value). On an RTX 4060 Ti the frame D3D11 reads equals the engine's own output byte for byte.
- `Stream::remove_input` / `remove_output` (C `fh_stream_remove_input` / `fh_stream_remove_output`, Python
  `remove_input`, C++ `removeInput`): a slot's texture, or the engine's hold on an imported one, is released, the
  other slots keep their indices and the next slot added takes the free one. Refused for an input the stream still
  reads. A host's pool that grew under load shrinks again.
- The memory report's `frame_state`: what the plans keep from pair to pair at the frame's size (static protection's
  counters and age, its tiles, the protection mask), until now inside `initialized_buffers`. At 1080p on the fast
  render 12.6 of the 17.3 MB were that; weights and constants are 4.7 MB, most of it one slab.

### Changed

- Video mode without cadence keeps two pair contexts instead of three (the pair before the current one is read by
  cadence alone), on one shared workspace as with cadence, and takes `fast_render` when the host asks for it (it was
  ignored in video mode). On moving pictures the exact render's frames are bit for bit those of before (a 12-frame
  pan, 30 in-betweens); the fast render gives the exact render's frames within 62 dB. 1080p video, no cadence,
  internal 624 x 352, autotune on (a host's settings): 242.7 -> 103.3 MB of engine buffers with the fast render
  (tensors 186.6 -> 81.3, weights and constants 5.2, frame state 16.8), 138.8 MB without it. With cadence the
  three sessions share static protection's counters and the mask too (see Fixed): 56.1 -> 31.0 MB of weights,
  constants and frame state, tensors unchanged at 138.7 MB, the same frames on a pan.
- The autotuner times its candidates outside the plan's arena and workspace. A trial's buffer was handed on to a
  plan tensor and stayed live at its larger size, and a cold build allocated otherwise than a tuned one, so video
  sessions failed to share their workspace on the first attempt and were built again. 1080p, internal 624 x 352:
  peak tensors at the build 101.9 -> 49.4 MB in realtime, 267.3 -> 81.3 MB in video (265.6 -> 138.7 with cadence);
  frames are unchanged.
- At small internal sizes the autotuner splits convolutions over up to 8 workgroup layers (split-K) for occupancy,
  2 to 4 times faster than one layer there; their f32 partial sums are most of the difference between tensors with
  autotune and without (realtime fast, internal 624 x 352: 32.9 against 13.0 MB). ARCHITECTURE.md says so.
- `flyhigh.h` says what the default 4 + 4 stream slots cost and that a host importing its own textures can open the
  stream with 0 / 0; the interop docs say to import before the first D3D11 write (NVIDIA counts a texture written
  before the import twice in the process's video memory) and before the warm-up (which then uses the imported slots).

### Fixed

- Static protection in video mode counted, in each pair session, only the pairs that session ran: with three
  sessions a still overlay took three times as many frames to be protected as in realtime. The sessions now share one
  set of counters (and one protection mask), and the ages equal realtime's pair for pair (a GPU test compares them
  on both renders).

## [0.13.0] - 2026-12-09

### Added

- `Pacer::pair_ready(now)` (C `fh_pacer_pair_ready`, C ABI 1.2; JavaScript `pairReady`, Python and C++ `pair_ready` /
  `pairReady`): called after the push of a source frame, it returns the requests of the new pair that are due soon,
  at once instead of with the next display tick, so their generation starts with the pair. Hosts that do not call it
  keep getting them with the tick. Replayed with `low_latency` and the work charged (pair 0.3, frame 2.6 ms): a host's
  recording of a 64 fps game at x2 shows its in-betweens 5.4 ms after their later source frame instead of 6.4 on an
  evened-out stream, 5.6 instead of 5.8 on the raw capture; a desktop drag at x2 6.8 instead of 8.0, every one shown.
  `flyhigh-dev replay --pair-ready` plays a recorded trace as such a host.

### Changed

- A late in-between is waited for until the entry after it is due, no longer only until a tick before: ready on that
  tick, it still goes first and the entry after it a tick later. The request deadline moves with it. A recorded
  desktop drag at x2 with the work charged (pair 0.3, frame 2.6 ms) keeps all its in-betweens where 11 fell back to
  their anchors.
- `precise_motion` works with `fast_render`, which turned it off for no reason of its own. The fast render gives the
  same frames as the exact render with precise motion (within 0.01 dB), and with `linear_t` only the pair stage costs
  more: 1080p on an RTX 4090, pair 0.71 -> 1.49 ms, generated frame 0.056 ms either way. At x2, against the default
  fast render: UVG 33.42 -> 33.84 dB, LPIPS 0.165 -> 0.159; CS2 at 60 fps 31.59 -> 32.06 dB, LPIPS 0.127 -> 0.116;
  the same UVG clips through AV1 at 6 Mbit/s 32.52 -> 32.79 dB. Hosts on the fast render that turn `precise_motion` on
  get it without another change.

### Fixed

- The tick lock let an even stream fall behind. It holds a frame due n whole ticks after the last one until n ticks
  have passed, for jitter at a tick boundary; entries due a little faster than that (64 fps at x2 on 240 Hz: 7.81 ms
  against 8.33) were each held up to half a millisecond more, until the lag passed one tick plus 4 to 8 ms and one
  went out early. Now the lock leaves alone entries due more than a tenth of a tick faster than n ticks, and lets
  out any frame over half a tick late. A host's recording of an evened-out 64 fps game at x2: source frames reach the
  screen 12.4 ms after they arrive instead of 20.6, in-betweens 6.4 ms after their later frame instead of 12.8;
  62 fps at x2 on 240 Hz in a synthetic run 13.0 ms instead of 19.3.
- The documentation of the request deadline (`deadline_ms`, `fh_pacer_request_deadline`) said it is always later
  than the request's `due_ms`. That holds for in-betweens; a re-time (video with lookahead) is worth it only until the
  source frame it replaces is shown, which can be earlier, and the deadline says so. The engine is unchanged.

## [0.12.0] - 2026-12-09

### Added

- Trace replays report how long each generated frame takes to reach the screen after the later of its two source
  frames arrived (`Replay::mid_latency`, printed by `flyhigh-dev replay`).
- The Pacer's report counts `late_waits`: ticks a generated frame still on its way was waited for.
- `Pacer::deadline_ms(request)` (C `fh_pacer_request_deadline`, C ABI 1.1; JavaScript `deadline`, Python
  `deadline`): until when a request is still worth generating. With the waiting below a late request is still shown
  after its `due_ms`; a host that dropped requests past `due_ms` to save GPU time lost 15 to 35 % of its in-betweens
  with `low_latency`. The integration guide and flyhigh.h also say that a request for the new pair may come between
  `source_frame` and the push of that frame on a host that ticks on another thread, and waits for the push.

### Changed

- With `low_latency`, the presentation delay no longer keeps a reserve for the whole arrival jitter, only for what a
  late in-between cannot wait out (below). A host's recording of a 64 fps game captured on a 240 Hz display at x2,
  whose capture timestamps sit on the display's grid and so come 0 to 4 ms late against an even clock, replayed with
  its measured GPU time: a source frame reaches the screen 13.4 ms after it arrives instead of 16.0, an in-between
  6.0 ms after its later source frame instead of 8.3, every in-between still shown. Two recorded desktop captures
  (windows dragged after rests, x2) keep their in-betweens within 1 % and show source frames 0.2 to 0.3 ms sooner.
- A generated frame not ready at its slot is waited for while the entry after it is more than a tick away, instead
  of showing its anchor at once (at x2 that anchor is the next source frame, early, and the in-between is lost): shown
  a tick late, it keeps the motion. The tick lock does not count from a frame shown that way. With every in-between
  ready only just after its tick, 60 fps at x2 on 240 Hz shows all of them where it showed none.
- On screen, through a host's capture pipeline (a 64 fps game at x2 on a 240 Hz display, alternating runs against
  0.11.0): source frames reach the screen 3 to 5 ms sooner (p50), in-betweens 2 to 4 ms sooner, with as many
  in-betweens shown once the host generates late requests until their deadline (`deadline_ms`, above).
- `Counters` and `Replay` have the fields above (a Rust API change).

## [0.11.0] - 2026-12-09

### Added

- The C ABI has a version: `FH_ABI_MAJOR` / `FH_ABI_MINOR` in `flyhigh.h` and `fh_abi_version()` in the library, so a
  host can tell at start that the library it loaded is the one it was built for. This release is C ABI 1.0.
- `fh_*_options_init(&o, sizeof o, ...)` fill an options struct of the size the host was built with.
- `nearest_source` and `precise_motion` in `FhSessionOptions` and the Python `Session`: C hosts could only reach them
  through `FH_NEAR` / `FH_PRECISE` in the environment, which stay as the defaults. Both act on the exact render only;
  the session report has `nearest_source` and `precise_motion` set when they are in effect, so a host that also turns
  on `fast_render` can see they are not.
- Camera warp options for every host: the game's field of view (`hfov_deg`) and the screen-lock thresholds, at any
  time, through `Stream::set_warp_options`, `FhWarpOptions` with `fh_warp_options_init` and
  `fh_stream_set_warp_options`, `setWarpOptions` in JavaScript and `set_warp_options` in Python; they are in
  docs/options.md. The warp assumed 106 degrees: 220 px from the centre of a 640 px frame turned by 30 px, a game at
  90 degrees was off by 15 px and one at 120 by 28 px.
- The camera warp keeps the pixels a host protects (`protection_mask`, `write_mask`) in place and leaves them out of
  its shift search, from the next source frame, without waiting to find them itself.
- The stream report's `camera_warp` has `hfov_deg` and `host_mask`.

### Changed

- Every `Fh*Options` struct begins with `uint32_t size`. The library reads that many bytes and keeps its defaults for
  the rest, so option fields added in later releases no longer break a host built against an older header; a struct
  bigger than the library's is refused. Hosts rebuild once against the new header and fill structs with
  `fh_*_options_init`. The C++ and Python bindings do this and check the ABI version when they load.
- `WarpOptions` has three more fields for the camera warp fix below: `lock_still`, `lock_still_rel` and `lock_confirm`
  (a Rust API change). `CameraWarp::report` and `StreamReport::camera_warp` are a `WarpReport` (the calibration's
  fields and the two above) instead of a `Calibration`.

### Deprecated

- `fh_*_options_default()`, which return a struct by value: use `fh_*_options_init`. They go in the next release.

### Fixed

- Camera warp locked pieces of the world to the screen, so a turn looked as if seen through ribbed glass. A block was
  locked when standing still explained it better than the turn, which a near wall seen while strafing or an edge along
  the motion also satisfies on single pairs; on a host's 1920x1080 captures of a shooter 12-19 % of the blocks were
  locked, nearly all of them world, and the mask of the last flick stayed through slow aiming. A block is now locked
  only when it also barely changed in place (under 4/255 and a quarter of the turned difference), after two such pairs
  in a row, and a pair without a measured turn on which it changed unlocks it. On the same captures the first rule
  alone takes the locked share from 18.5 and 12.0 % to 7.0 and 3.5 %, with the HUD, the minimap and the hands still
  locked.

## [0.10.3] - 2026-12-09

### Fixed

- The fast render ran the still test without the three-pair gate the exact render has had since 0.5.0, so on a
  textured pan it pulled pixels toward the average of the two frames. At x2 on 1080p UVG clips it lost 1.67 dB against
  the exact render on Jockey and 0.19 dB over all 14 clips (33.23 against 33.42 dB); anime lost 0.62 dB. The fast render
  now has no still test and gives the exact render's frames on every set measured (RTX 4090, Vulkan, 2026-12-09). Hosts
  that turn `fast_render` on get the fix without a change.

### Changed

- A new look for the README and the docs: the FlyHigh mark, a before-and-after clip rendered by the engine itself,
  charts for the performance tables and diagrams for the layers and the latency of the two modes, in light and dark.

## [0.10.2] - 2026-12-07

### Changed

- The cadence fit's reduction shares one 256-value workgroup array instead of 2304 values. WebGPU zeroes workgroup
  memory before a kernel runs, and Firefox's D3D12 path does that one element at a time in code the driver compiles
  slowly: the kernel now compiles in 72 ms instead of 589 (RTX 4060 Ti), a Firefox start about 1 s shorter. The same
  frames; the fit costs about 0.04 ms more per frame pair at 1080p.

## [0.10.1] - 2026-12-07

### Fixed

- Auto with an `fps_limit` the display cannot hold for whole ticks alternated 1- and 2-tick holds (100 on 180 Hz: one
  picture in five up for half as long). The limit now comes down to the highest rate on the display's grid, unless
  that costs over a third of it: 100 on 180 Hz is 90, on 165 Hz 82.5, on 240 Hz 80.

### Security

- serde_json 1.0.157 (RUSTSEC-2026-0649, RUSTSEC-2026-0650).

## [0.10.0] - 2026-12-06

### Changed

- Less video memory, the same frames bit for bit. A session's tensors that only its plans use now share a few buffers,
  placed by the steps that need them: tensors never needed at the same time share bytes. Step parameters and small
  constants share one buffer instead of one each, and with `compact_memory` (the default) the allocator takes 4 MiB
  blocks instead of 8 to 64 MiB. Memory the allocator reserves for one realtime session (Vulkan, RTX 4060 Ti): 1080p
  256 -> 141 MiB, 1080p with fast render 256 -> 123 MiB, 1080p precise motion 384 -> 203 MiB, 720p 256 -> 103 MiB,
  4K 463 -> 367 MiB. Speed is unchanged.
- `gpu::memory::Buffer` can be a range of a larger buffer, so it no longer dereferences to `wgpu::Buffer`: use `raw`,
  `offset` and `size`, and `binding` to bind it. `Gpu::readback` takes a `Buffer`.

### Fixed

- `fh_stream_next_input` on a full ring returned -1 with no message in `fh_last_error`; it now says to add inputs.
- The C++ `Stream::nextInput` and the Python `Stream.next_input` threw on a full ring instead of returning -1 and
  `None` as documented.
- The Python `Stream` cut scenes at 0.08 instead of the engine's default 0.06; it now keeps the engine's default
  unless `scene_cut` is given.

## [0.9.0] - 2026-12-06

### Changed

- `interop::d3d11_shared_texture`, `vulkan_interop::import_buffer` and `vulkan_interop::import_semaphore` are `unsafe`:
  they take a raw handle the engine cannot check, and a wrong one reached the driver from safe code. Each documents
  what the caller vouches for under `# Safety`. The C functions are unchanged.
- An unknown value over C is refused with a message instead of replaced by a nearby one: `FhEngineOptions.precision`
  above 2 (was automatic), and in `FhOptions` a `mode` above 1 (was realtime), a `repair` above 2 (was 2) and a
  `render_sampling` above 2 (was the model's sampler).

### Removed

- From the low-level interface, which nothing called: `SessionTex`, `SessionExt::mid_view` / `mid_steps_view` and the
  `Gpu::pass_split` / `submit_split` experiment fields (always 0; a plan is one submit, a pass per run of dispatches).

### Fixed

- A source at the display's own rate (60 fps on 60 Hz, 30 fps x2 on 60 Hz) no longer stays behind after a stall or
  the start: with no spare tick the queued frames never drained, so every frame was shown up to 3 ticks late for good
  (with `low_latency`, 2.7 ticks after it came where it is meant to be the next tick). Once more than one frame has
  been due on every tick for 500 ms, the oldest is skipped where that shows nothing: a repeat of the frame before or
  the last frame before a cut; with `low_latency`, after 2 s without one, any source frame. 60 fps on 60 Hz after a
  50 ms stall, a repeat every 40 frames: 6.7 ticks from arrival to the screen become 4.7; `low_latency` 2.7 become
  0.7. A source always in motion with no cut keeps its delay outside `low_latency`. The exact grid is unchanged. The
  report counts the skips (`backlog_skips`); a queue `Entry` carries `quiet_skip`.
- With `low_latency`, the first frames of a motion after a rest are no longer held back. A frame that reaches the host
  late against its timestamp, then one on time, left the schedule clock 10 to 20 ms ahead of the arrivals (it follows
  them slowly, for smooth video), so each frame was due that much later than it came; and the delay rose 2 ms per
  frame towards a target swollen by the uneven start of the motion. The clock is now never later than a frame's
  arrival with `low_latency`, and the delay rises 0.25 ms per frame as it falls. On a recorded desktop capture
  (1920x1080 on a 240 Hz display, windows dragged after rests, Auto up to x2) a frame in the first half
  second of a drag waits 14.5 ms on average for its tick (p95 20.2) where it waited 25.1 (p95 38.8), the others 11.5
  where they waited 15.8, with 1363 in-betweens where there were 1413 and no drops. The 0.7.0 drag recording goes
  from 9.8 to 5.8 ms; the game case (60 fps on 240 Hz with the work charged) from 18.2 to 18.1 ms, with no drops.
- A model whose graph the builder cannot run is refused when it loads, with the op and what it lacks: an op this
  engine does not have, too few inputs, outputs or weights, a missing or non-numeric attribute, a flat conv weight.
  The builder skipped an unknown op with a line on stderr and panicked on the others.
- The blocking read paths (`Generator`, `Session::read_rgba`, the pair statistics, `Readback::block`) return a failed
  device poll, a lost device, as an error instead of going on to wait for the mapping.
- The C API's thread contract said "single-threaded use per handle", but an engine, its models and the sessions,
  streams and generators made from them share reference counts and cells. It now says to use that group from one
  thread at a time; a pacer shares nothing.

## [0.8.2] - 2026-12-04

### Fixed

- A mode change (`mode_change`: a fullscreen change, a resize) restarts the present cost as well as the pair and
  in-between costs. A host that upscales at fullscreen size and not in a small window kept the upscale's cost after
  leaving fullscreen: with 26 ms a present (Firefox, a 2x upscale) nothing was generated any more until a restart, and
  a 30 fps video came out at 25.

## [0.8.1] - 2026-12-04

### Fixed

- With `low_latency`, a source at the display's rate is shown about a tick after it arrives instead of 25 to 47 ms.
  Nothing is generated there (factor 1), yet the delay target kept the cost seeds of a pair and an in-between (14 ms
  that are never measured, so never replaced), and the burst pad fed back on the queue's own backlog: a delay that
  falls squeezes the due times, at the display's rate no tick is spare, the squeeze stands as two or three frames of
  lateness and the pad raised the delay by twice that. The first frame after a rest went out at once and the next ones
  35 ms later, so a window dragged after a pause stood still for 35 ms. On a recorded desktop capture (1920x1080 on a
  240 Hz display, a window dragged for 1.5 s after 3 s of rest, low latency, Auto) a frame now waits 5.3 ms on average
  for its tick (p95 9.0) where it waited 34.4 (p95 42.8); on the 0.7.0 drag recording 9.8 ms where it waited 22.6.
  The low-latency target no longer has a burst pad, and at the steady factor 1 no generation term. The game case
  (60 fps on 240 Hz with the work charged) is unchanged at 18.2 ms with no drops.
- Video mode (`lookahead`) on the exact grid generates the interval the Stream has. Auto runs the grid where the display
  is no whole multiple of the source (23.976 fps on 60, 100, 144 Hz for 60 fps, 160 or 165 Hz), and the grid planned the
  newest pair while the Stream in video mode generates the one before it: every in-between showed the picture of the
  interval before, a frame late, and the next real frame stepped forward again; no real slot was re-timed and held
  drawings next to a change were never asked for, so cadence smoothing did nothing there. The grid now covers the
  interval one frame back with the same requests the factors make. Replayed through the Pacer with the Stream's
  interval, browser recordings of two anime clips (on twos) and a 720p film on a 160 Hz display: pictures that stepped
  back 208, 152 and 161 -> 0, pictures off pace by more than half a tick 25 %, 34 % and 12.6 % -> 3.0 %, 6.1 % and
  0.16 %, re-timed real slots 7, 6 and 7 -> 75, 50 and 175. 165, 100 and 60 Hz alike; displays at a whole multiple of
  the source (240, 144 Hz for 24 fps, 120 Hz) replay identically.
- On the exact grid an interval without in-betweens (a cut, a hold) shows the frame that is due on each tick, not the
  nearest one: that put the next frame up to half an interval early, a jump of a whole frame right after the
  in-betweens before it. 60 fps game recordings with fast turns on 160 Hz: 4.5 % and 5.6 % of the pictures off pace ->
  2.3 % and 2.7 %; the anime clips above 4.9 % -> 3.0 % with 109 pictures off by more than two ticks -> 8.

## [0.8.0] - 2026-12-03

### Changed

- Cuts and flashes are told from fast motion by movement. The classifier compared two frames cell by cell, and a thrown
  character, a blade, a zoom or a pan differs there as much as a cut or a flash does. A pair that can be one is now
  searched for movement on the GPU: what moves is found again in the other frame, together with its neighbourhood. A
  pair is a cut when its textured tiles are lost or scattered and the change stands out of the pairs before it: flat
  tiles are left out (a black background is found anywhere in another one), and effects or debris drawn anew in every
  frame lose tiles all through a shot where a cut does it once. On a 24 fps anime episode labelled by eye (34,405
  pairs, 524 cuts, 884 pairs of fast motion inside one shot) the pairs of motion shown without in-betweens go from 514
  to 27 and the cuts taken for motion from 21 to 26; all pairs shown as cuts go from 1339 to 741. On 60 fps game
  capture, 40 s of a shooter go from 360 cuts to none and 27 s of another game from 115 to 8. Fades
  keep their in-betweens. A searched 1080p pair takes 0.39 to 0.49 ms with its readback where the classification took
  0.19 to 0.29 (RTX 4060 Ti); the search runs for 6% of the episode's pairs and for half of the shooter's.
- `scene_cut.threshold` defaults to 0.06 (was 0.08): it is now where a pair is tested, not where it is a cut, and cuts
  between dark shots differ less than 0.08. A host with its own higher threshold can lower it.
- Effects redrawn in every frame (lightning, fire, fist barrages, speed lines) no longer judder in video mode with
  `nearest_source`. They pass the cut test in one pair out of two or three, and each such pair was shown as drawn in
  the middle of an interpolated shot: at 120 fps five pictures, then one. Once two separate runs of such pairs fall
  within eight pairs, the shot is a burst and only a pair that keeps almost nothing of the frame before (lost 0.85) is
  still a cut; a flash and the frame after it are one run. On the labelled episode a burst smooths 75 pairs, 21 of them
  real cuts of a fast montage: with `nearest_source` those step to the nearer frame, as a blend they would be ghosts,
  so without it every cut stays a cut. The rule counts pairs and was tuned at 24 fps, so realtime capture keeps every
  cut too.
- `nearest_source` works in video mode too. On anime it turns what the network cannot follow (redrawn effects, and cuts
  the classifier took as motion) into a clean step to the nearer real frame instead of a crossfade of two misplaced
  copies. Still off by default; video players that use it get the cuts a burst smooths back as cuts.

### Added

- `flyhigh-dev classify`: every pair of a video through the Stream's classifier at the source's size, one JSON line per
  pair with its time in the file, to measure the cut and burst rules on whole episodes.

### Fixed

- The Pacer comes back to full rate within a few cost samples once other GPU work stops. A stage's cost relaxed 10% a
  sample toward a median of 16, so after a game or a heavy tab the samples taken under load held admission down for
  20 to 30 seconds with a host timing one frame in 30. Three samples in a row under a third of the cost now end the
  spike; fast samples between slow ones (a GPU still shared) do not.

## [0.7.1] - 2026-12-03

### Fixed

- The Pacer no longer loses the frames in its queue when the source's rate changes. A change of the decoded cadence
  (four frames in a row more than 12% off it) cleared the queue and restarted the clock and the delay, and the frames
  cleared were counted nowhere. A source whose rate wanders did that all the time: on a recorded desktop capture (a
  window dragged on a 240 Hz display, a frame every 4 to 17 ms, low latency, nothing generated) the cadence changed 7
  times in 8.4 s, 18 of 979 frames were never shown with `drops` at 0, and the screen stood for 33 to 37 ms each time.
  Source frames now stay in the queue and are shown in their turn, and the clock and the delay carry on; on that
  recording every frame is shown and none stays up longer than the source's own gaps (17 ms). In-betweens placed at
  k / n of a pair are still taken out at a change (they were planned for the old rate, and n times the new one may be
  more than the display shows); on the exact grid they stay. A change from 60 to 120 fps or back at x1 showed the last
  frame for 62 ms and now shows every frame.
- A fixed factor no longer asks for more frames than the Pacer's queue holds. Past that each new frame pushed out the
  oldest, the one about to be shown, and little reached its tick: x4 of a 120 fps source (480 frames a second against
  a queue of 24 at a 68 ms delay) showed 44 to 54 pictures a second on a 240 Hz display, and after a change from 120
  to 60 fps a 60 Hz display stood still for 2.9 s. The factor now steps down to what the queue holds at the current
  delay, as Auto's does (x2 in that session: 232 pictures a second); `queue_capacity` raises the limit.
- Frames the Pacer gives up unshown are counted: the new `discarded` counter of `report()` takes the queue cleared by
  a reset or a new mode and the in-betweens taken out at a rate change.
- The reference hosts (`examples/web`, `examples/player`) no longer show frames out of order. They wrote generated
  frames round-robin into 8 output slots, and the Pacer's queue holds more than that once the display runs well above
  the source rate: at 60 fps to 240 Hz a frame still waiting for its tick was overwritten by a later one, shown early,
  and the picture stepped back on the next tick (480 of 4415 presented frames in a 24 s run; none of 5761 now). A slot
  is now reused only after its frame was shown, and the hosts add slots when all are waiting.

## [0.7.0] - 2026-12-02

### Added

- A pair nothing is generated from is pushed without its pair stage. After `source_frame` the Pacer's `wants_pair`
  says whether the pair that frame closed will be generated from. On a cut, a held frame, a factor of 1 and a pair
  the GPU has no time for it is false, and the host hands the frame to the Stream with `push_idle` instead of
  `push`: only the static protection's counters run, `generate` writes nothing until the next push, and later frames
  come out to the byte as they would have. In video mode every pair is read, and `push_idle` is `push`. In C
  `fh_pacer_wants_pair` and `fh_stream_push_idle`, in C++ and JavaScript `wantsPair` and `pushIdle`, in Python
  `wants_pair` and `push_idle`; the browser adapters' `CostSampler.push` does it on its own. On an RTX 4060 Ti at
  1080p such a push takes 0.08 ms of GPU time where a pair takes 1.28, and none without static protection. The
  Stream counts these pushes in `pairs_idle`.

### Changed

- Less GPU time for the same frames. Every generated frame is byte for byte the one 0.6.0 writes: 118
  configurations natively against frames recorded from 0.6.0, 29 in Chromium and in Firefox against the 0.6.0
  module. Milliseconds per source frame with all its generated frames, RTX 4060 Ti, static protection on:

  | | 0.6.0 | 0.7.0 |
  |---|---|---|
  | realtime, `fast_render`, 720p x4 | 2.54 | 1.93 |
  | realtime, `fast_render`, 720p x8 | 3.16 | 2.43 |
  | realtime, `fast_render`, 1080p x4 | 3.28 | 2.32 |
  | realtime, `fast_render`, 1080p x8 | 4.72 | 3.33 |
  | realtime, `fast_render`, repair 2, 1080p x8 | 5.07 | 4.00 |
  | video with `cadence`, repair 2, 1080p x4, a pan | 7.35 | 6.33 |
  | video with `cadence`, repair 2, 1080p x8, drawn on twos | 20.79 | 18.31 |

  `flyhigh-dev texbench --fast --linear --static` on the same card: the pair stage takes 1.27 ms instead of 1.87 at
  1080p and 2.17 instead of 4.11 at 4K, a generated frame 0.22 instead of 0.29 and 1.02 instead of 1.28, and the
  session's tensors 78 MB instead of 98. Where it comes from: static protection reads a pixel's surroundings only
  where the pixel stood still, the renders skip those reads through a map of 8 x 8 tiles (a new kernel,
  `age_tiles`), and on the fast path its two counters share one plane; on the realtime fast path what the encoder
  made of frame B is taken over as frame A of the next pair; the tiled convolutions leave out the parts that read
  input channels known to be zero or write padding channels; the still test stops at the first row that rules it
  out.
- A host that precompiles kernels from its own list adds `age_tiles` to it, or the kernel is compiled when the first
  stream with static protection opens.
- The Stream's `pairs` counts the pairs whose pair stage ran; those pushed with `push_idle` are in `pairs_idle`.
- `CostSampler.push` is called after `pacer.sourceFrame` for the same frame. A host that passes `CostSampler` its
  own object in place of the Pacer adds `wantsPair` to it, or every pair runs as before.
- The browser module is built without its function names, a third of the file: 0.88 MB, 1.30 with them.
  `FH_WASM_NAMES=1` with `tools/build_web.sh` keeps them, for a panic stack that reads as Rust.

### Fixed

- A report of a lost device on a Radeon RX 9070 XT over Vulkan (#16): `flyhigh-dev texbench` ended with "Parent
  device is lost". The card's driver exposes the 16 x 16 cooperative-matrix tiles the tensor-core kernels are
  written for, so the engine chose those kernels, which have only ever run on NVIDIA. `tensor_cores` now chooses
  them on NVIDIA alone; a GPU of another vendor gets the portable kernels, with which the same report has 18 runs
  of 18 complete on that card. Not reproduced here, there is no such GPU to try. `FH_COOP_ANY=1` in the environment
  brings the old choice back, for trying the kernels on such a GPU.

## [0.6.0] - 2026-11-29

### Changed

- Factors go up to 8 (`max_factor` and `Factor(n)` took 1 to 6), and `max_factor` is 8 by default. A 30 fps video
  on a 240 Hz display stopped at x4, the largest factor up to 6 that lands evenly on the display: 120 pictures a
  second. Auto now takes x8 there. Measured with the browser extension on a 720p30 film clip: the median second
  shows 240 pictures instead of 120; the Pacer dropped 12 frames in 20 s, 9 of them at a stall, where it dropped
  none at x4. 24 fps on 240 Hz stays at x5 and 60 fps at x4. A host that wants the old ceiling sets `max_factor`
  to 6.

### Fixed

- Cadence re-timing with held frames detected (`cadence` with `held_frames`, the Pacer with `lookahead`): the Pacer
  asked for in-betweens only in the interval where a drawing changes, never in the frames it is held for, so the
  re-timed path was shown in pieces. A drawing on threes went a third of the way at once, moved through the middle
  third for one frame time and jumped the rest, then stood for two frame times. The Pacer now asks for a held
  interval next to a moving one as well, and the Stream answers that the source frame is enough (`generate` returns
  "not written" for a phase above 0 too) where nothing is re-timed across such an interval. Measured with the
  browser extension on two 24 fps anime clips on a 240 Hz display: the median second shows 109 pictures instead of
  56, and 72 instead of 44; no drops in either. In video mode without `cadence` such a request is answered the same
  way, so what is shown does not change.

## [0.5.2] - 2026-11-26

### Changed

- Auto's motion ceiling works from the motion of the last three seconds instead of the last few frames. Over game
  footage the ceiling was crossed at every camera move and Auto went between x2 and x4 of a 60 fps video all the time:
  on a 240 Hz display consecutive seconds showed 92 to 228 pictures (median 161), an unsteady rate with a hitch at
  every change. Now a run of camera moves keeps one factor (132 to 237, median 228, on the same clip). Footage that
  stays fast is still capped, about three seconds after it turns fast instead of 0.3. The recorded 24 fps anime
  sessions no longer fall to x2 for a second or two at a fast moment: the Chrome session presents 3274 pictures in
  30 s (3226 before), the Firefox one 3222 (3030); the native player's session replays unchanged.

## [0.5.1] - 2026-11-20

### Added

- Engine reports include live and peak GPU allocation bytes, with separate totals for frame slots, network buffers,
  cadence scratch, and auxiliary resources.
- Browser timing reports expose the cost of first-phase setup, frame rendering, and the total on successful samples.

### Changed

- Anime cadence smoothing shares model weights and transient GPU buffers across its three plans, reducing memory use.
- Low-level Rust buffer allocation APIs now return a tracked `Buffer` that dereferences to `wgpu::Buffer`.

### Fixed

- Preserve the timing of abrupt flashes, including localized flashes during a pan and flashes immediately after a cut.
- Preserve thin repeated lines and newly visible frame edges on coherent pans at repair level 2 by aligning the
  original frames. Local contrast matching keeps lines intact when the two source frames have different brightness.
- Bound concurrent GPU timestamp readbacks and resolve Metal timestamps after the GPU records them.
- Attach asynchronous cadence statistics to their original interval so a late result cannot affect playback after a seek.

## [0.5.0] - 2026-11-18

### Added

- Precise motion for large frames: `SessionOptions::precise_motion`, `preciseMotion` in the browser module,
  `FH_PRECISE=1` in the environment for the C API. Off by default. On frames above 1280 px on the long side the pair
  stage finds the motion on a 400-line picture and refines it on an 800-line one (`internal` auto picks 1408 x 800 for
  1080p) instead of one pass at 480 lines, with the same weights. Captured 1080p 120 fps video (UVG, 14 clips): 33.83
  against 33.42 dB, LPIPS 0.159 against 0.165; synthetic 1080p pans and moving objects: 35.41 against 33.35 dB. It
  costs GPU time: 1.94 against 1.06 ms per generated frame at 1080p on an RTX 5090. No effect on smaller frames or
  with `fast_render`.

### Changed

- With static protection on (the default), the still test of the render trusts a pixel only after three unchanged
  source pairs, like the protection itself: one pair in which a moving detail happened to cover the same place twice
  no longer holds it still. On the realtime defaults: UVG 1080p 33.42 dB and LPIPS 0.165 (0.4.1: 33.23 and 0.173),
  synthetic 1080p 33.35 dB (32.58); ground-truth triplets ATD 31.78, CS2 29.39, natural 38.16 dB (31.66, 29.32,
  38.18). Local contrast of the in-between on UVG is 0.75 of the ground truth's (0.77): the held pixels were sharp
  and often wrong. The age pass of static protection costs 0.08 to 0.10 ms more per pair on an RTX 4060 Ti; a
  session without static protection is unchanged.

## [0.4.1] - 2026-11-17

### Changed

- Static protection is on by default (frames 8, tolerance 4) in every API: `SessionOptions`, `Options`, the C
  defaults and the browser module, where `staticProtection: false` turns it off. A still overlay over a moving world
  (HUD text, a crosshair, a bar) was painted over by the world the flow brought from both sides: the opaque overlay of
  a synthetic 1080p HUD clip scored 14 to 16 dB and scores 24.5 to 29.5 dB once the protection has its history.
  Captured 120 fps video without overlays (UVG, 14 clips) is unchanged (-0.00 dB).
- Nearest-source regions are off by default and became an option: `SessionOptions::nearest_source`, `nearestSource`
  in the browser module, `FH_NEAR=1` in the environment for the C API. On the same 14 clips they cost 0.53 dB and
  gained no sharpness (0.772 against 0.775 of the ground truth's local contrast); on ground-truth triplets the
  realtime defaults now score ATD 31.66, CS2 29.32, natural 38.18 dB (0.3.7: 30.62, 28.83, 37.32).

### Fixed

- `VideoSource` (browser adapters) works in a browser without `importExternalTexture` (Firefox 141 and 142): the
  frame goes through a 2D canvas there instead of failing with "importExternalTexture is not a function". That path
  costs a CPU copy per frame; `VideoSource.path` tells a host which one is in use (`copy`, `external`, `canvas`).

## [0.4.0] - 2026-11-16

### Added

- Frames from a host's own Vulkan device (Windows, Linux): `vulkan_interop` imports buffers and semaphores the host
  exports on the same GPU, `copy_in` copies a frame into an input slot after a semaphore wait and `copy_out` copies an
  output slot back before a signal, with no copy through the CPU. C: `fh_engine_vulkan_interop`, `fh_vk_row_pitch`,
  `fh_vk_buffer_import` / `_destroy`, `fh_vk_semaphore_import` / `_destroy`, `fh_vk_signal`, `fh_stream_copy_in` /
  `fh_stream_copy_out`, `fh_session_copy_in` / `fh_session_copy_out`; C++ `fh::VkBuffer`, `fh::VkSemaphore`,
  `Stream::copyIn` / `copyOut`. The engine's Vulkan device enables the external memory and semaphore extensions
  whenever the adapter has them.

### Fixed

- `tools/build_web.sh` remaps source paths, so the browser module no longer carries the builder's home directory in
  its panic locations.

## [0.3.7] - 2026-11-10

### Changed

- With held frames detected (`held_frames`) and no cadence re-timing, the first change after a held frame is not
  interpolated. It is animation drawn on twos or threes (a mouth, a blink, a character against a still background),
  not motion: its in-betweens morphed one drawing into the next within one frame time and then stood still for two,
  four generated frames in 41 ms and none for 83, a smeared mouth and a rate jumping between 24 and 120. Such a pair
  is shown as drawn (the classifier reports a cut: no in-betweens, a new frame); motion that goes on from frame to
  frame is interpolated from its second pair. Cadence re-timing (video mode) still takes these changes as motion.

## [0.3.6] - 2026-11-10

### Changed

- Auto on a display that is not a whole multiple of the source rate runs on the exact grid: every tick of the display
  (or every nth) shows a picture at its own media time. Factors put in-betweens at k / n between two frames, which is
  even on screen only at whole multiples; 24 fps on a 60 Hz display as x2 was 48 pictures on 60 ticks. Pictures off
  pace in Chrome (a 240 Hz panel presenting on every 4th or 2nd tick for 60 and 120 Hz): 24 fps on 60 Hz 25.5 % to
  2.5 %, 25 fps on 60 Hz 20 % to 1.9 %, 50 fps on 120 Hz 20 % to 2.5 %, 25 and 50 fps on 240 Hz 17 to 40 % to 2 to
  4 % (what remains is scene cuts). The same holds for 60 fps on 144 or 165 Hz. A display at a whole multiple keeps
  the factors and the source frames with them; a host with a present limit below the refresh rate keeps the factors
  too. The grid needs no doubling, so Auto also serves displays under twice the source rate (down to 1.15 times):
  60 fps on 75 Hz, where every fourth frame was shown twice, is 75 pictures at their own time (measured as 60 fps on
  80 Hz: 33 % off pace to 1.6 %; 50 fps on 60 Hz: 20 % to 0.9 %).
- Display Hz mode and a target at the display's rate use the whole rate, on the measured tick period: the 97 %
  headroom left a tick without a new frame every 33 ticks, a held picture twice a second on a 60 Hz display (a 24 fps
  pan on 240 Hz: 1.5 to 5 % of the pictures off pace to 0.5 %). `display_headroom` remains for Auto's factors, a
  capped Auto and a host present limit.

### Fixed

- A source that skips frames is paced by its timestamps. A browser playing 60 fps at 1.5x delivers two of every three
  frames; Auto read the rate as more than the display has and generated nothing, and the exact modes gave every pair
  the average length (50 to 75 % of the pictures off pace). Auto takes the exact grid for such a source and each
  pair is as long as its timestamps say: 0.5 % off pace at 120 pictures a second.
- The display's rate was measured half a percent low on a clock with 0.1 ms steps (240 Hz as 238.6), and the
  presentation target of a factor went by the arrival average (x4 of 60 fps as 241 to 247 fps): at the display's own
  rate the queue dropped frames it could have shown a tick later, the drops drew a penalty, and fast motion lost its
  in-betweens for six seconds in about one run in three. The rate goes by the mean tick period and the target by the
  decoded cadence.
- An exact mode started generating a second after every start and seek (the first plan waited 16 frames like a
  change of plan): at once now, 0.5 s to 0.1 s at 24 fps.
- A seek or a change of speed threw the decoded cadence away, eight frames without in-betweens while it was
  relearned (1.2 s after a change of speed). It is kept.
- Video mode (the lookahead, cadence re-timing): the in-betweens of a pair were spread over the clock's step of the
  frame after it, 7.2 to 9.5 ms apart at x5 and off their frames; they take their own pair's span (a 24 fps pan,
  x5 on 240 Hz: 18.7 % of the pictures off pace to 2.2 %).
- The browser `CostSampler` timed every 30th generate, and in video mode, where an interval's requests start with the
  re-timing of a real frame, a stride over 2 or 5 requests only ever met those, which have no cost: the frame cost
  was never measured and Auto stayed on the seed. A sample that did not land (nothing written, or refused in a settle
  window) is taken again on the next call.
- Stalls that a lower factor does not cure no longer cost frames. Firefox stalls its display loop 50 to 100 ms a few
  times a second while a page element lies over the canvas, whatever is generated; the drops after the stalls drew
  penalties down to x1 (21 pictures a second, under the video's own rate, where x5 showed 44 to 90 between the same
  stalls). Two seconds after a step down with the stall load no lower, the penalty is lifted and the drops that
  follow a stall count as the host's for half a minute (Firefox with the pointer over the video: 26 to 61-77
  pictures a second). Drops without a stall are charged as before.
- `settle_active` in the report was false before the first tick, so a host measuring its GPU costs once measured
  inside the settle window, had the samples refused and stayed on the 10 ms seed (the reference player: x4 instead
  of x5 in about one run in four). The report is right from the first event, and the player measures until taken.

## [0.3.5] - 2026-11-09

### Fixed

- Target and Display Hz modes put the tick nearest each source frame onto that frame wherever it stood, up to half a
  step off its time: 23.976 fps at 60 showed phases 0, .41, .81, 1.0, 1.61 instead of 0, .4, .8, 1.2, 1.6, a shake
  on slow pans. A tick shows the source frame only where it lands on it; Target 60 on a 24 fps pan: 60 % of the
  pictures off pace to under 6 %.
- Static protection broke thin lines on camera pans. In a panned flat fill (anime line art) the fill between where a
  line is in the two frames reads unchanged in both, so the age pass held it as an overlay and the in-between's line
  was erased there: a dotted, broken outline over the whole pan (on a user's 720p anime pan, about 2500 pixels per
  in-between). A pixel flat in both frames now counts as changed; crosshairs, text and panel borders are held as
  before (crosshair error 1.8 against 7.0 unprotected, unchanged).
- The tick lock. A frame was presented on the first tick past its due time, and due times carry a few milliseconds
  of jitter (a browser delivers a 24 fps video up to 20 ms early or late frame by frame): every crossing of a tick
  boundary left one picture up three ticks and the next one. A frame due a whole number of ticks after the one before
  it is now held to that many ticks, and slips one only when it runs a tick and the jitter's reach late. x5 of
  23.976 fps on 240 Hz, a camera pan in Chrome: 4 to 7 % of the pictures off pace to 0 to 0.6 % (5 runs each); 60 fps
  game footage 0 to 0.7 %. The due-time shift of 0.3.3 is gone with it.
- A cold start ran Auto on the bare 10 ms cost default until the first timestamp query, a second at x4 of 24 fps
  (uneven on 240 Hz). Auto sizes by the host's cost seeds until then.
- The drop penalty stepped x4 down to x3 at 60 fps on 240 Hz, the uneven rate the even cadence avoids, and a run
  that had drawn a penalty showed it for six seconds (9 to 16 % of the pictures off pace). It now steps along the even
  factors: x4, x2, x1.

## [0.3.4] - 2026-11-09

### Fixed

- Auto stopped generating where the even-cadence rule (0.3.3) found no even factor but x1: 24 fps on a 120 Hz display
  (5x, a prime) before the GPU could afford x5, or on a GPU that never can. x1 is never the even choice now; such a
  GPU keeps x4. Caught by the C, C++ and Python binding checks.

### Documentation

- ARCHITECTURE.md describes the 0.3.3 pacing (even cadence, the schedule clock, the delay drift, the due-time shift,
  the missed-vsync exemption) and the scene-cut rule; the README lists OpenNOW among the projects built on the engine.

## [0.3.3] - 2026-11-09

### Fixed

- Even pacing. On game footage (60 fps on a 240 Hz display, Chrome, Auto) a quarter of the pictures (37 a second)
  reached the screen a display tick early or late; now 0 to 2 % do, the rest being frames the browser's decoder
  skipped (pace error p95 2.85 to 0.13 ms). 24 fps anime on the same display: 38.6 % to 1.4 %. A fixed x2 went from
  13 % to none, Display Hz mode from 9.1 % to 2.3 % (repeats of one picture counted as one showing).
  The causes, each measured:
  - Auto ran rates that land on the display's ticks unevenly, x3 of 60 fps on 240 Hz showing pictures 4.2, 4.2 and
    8.3 ms apart. When the display runs at a whole multiple of the source rate, the motion ceiling now rounds up to
    the next factor that divides it (anime's x3 and x4 on 240 Hz become x5, a flick's x3 at 60 fps becomes x4) and
    Auto takes the largest dividing factor the GPU allows; the display's own rate (x4 there, x5 for 24 fps on
    120 Hz) needs no headroom, since every tick then shows one frame. Display Hz mode does the same. Low latency
    keeps its headroom: its frames follow the arrival jitter.
  - The motion ceiling changed the factor three to five times a second, each change a hitch. A change the factor in
    use does not force now waits until Auto has asked for it 250 ms and the last change is a second old.
  - The presentation delay followed a floor that depended on the factor of the moment and the lateness, moving by
    18 ms several times a second at 2 ms per frame (12 % faster or slower for a few frames). The floor now depends on
    the cost and the factor Auto could run at, and the delay drifts at 0.25 ms per frame unless frames run late.
  - The schedule clock stepped by the arrival average and ran about 1 % slow when the frame callbacks land on the
    display's ticks, and restarted on every frame the decoder skipped. It now steps by the frames' timestamps, scaled
    by how fast they really come, follows the arrivals only slowly, and carries on over a skipped frame; a delivery
    that wanders further than a tick is followed as before. The in-betweens are spread over the clock's own step.
  - Due times sitting on a tick were shown on it or the next one by a fraction of a millisecond, so a steady x2
    alternated 4 and 12 ms gaps. A constant shift keeps them halfway between ticks when the output rate divides the
    display's.
- Fast camera moves are no longer taken for scene cuts. The classifier compares two frames, and a flick in a game
  differs from one frame to the next as much as a cut does, so a flick got no in-betweens: a 16.7 ms step among 4 ms
  ones, at the moment the motion is fastest. A cut now also needs a calm pair before it (a moving pair under half the
  threshold): on 22 s of 60 fps game footage 23 "cuts" became 3 and the output rate went from 143 to about 175 fps,
  while the anime fixture keeps its real cuts (its fast action, a run of large differences, is interpolated now).
- Auto matched the display against the fastest recent source interval, which millisecond timestamps (41 and 42 ms at
  23.976 fps) read as 24.39 fps: no whole multiple of 240 Hz, so anime fell back to x3 for moments. The cadence rule
  uses the decoded rate.
- At the display's own rate a missed vsync, or a source running a little fast, drops one frame with nowhere to go.
  Such a drop is now the compositor's (within the stall budget), not a step down for Auto: it had held Auto at x1
  for six seconds.

## [0.3.2] - 2026-11-09

### Added

- `engine.kernelSource(name)` (browser module; `Engine::kernel_wgsl` natively): the WGSL and entry point of a kernel
  exactly as the device compiles it. A host hands them all to `createComputePipelineAsync` before opening a stream:
  the browser compiles them in parallel, off the thread that composites the page, and the engine's own creation of
  the same pipelines then hits the browser's cache. On a site whose shader cache is cold (Chrome, RTX 4060 Ti) the
  start of a stream drops from 1.1-1.3 s to 0.4 s, with no frozen frame.

### Fixed

- Nearest-source regions (0.3.1) no longer drag still things: a pixel the two source frames agree on keeps the
  render. A still character over a panned background (anime) had its outlines pulled along with the pan where the
  network lost the motion; still outlines on such a scene: 30.6 to 44.7 dB against the source, the same as without
  the regions, while fast turns keep the regions' sharpness (local contrast 0.911 against 0.909 before, 0.867 without
  them). Exact render, realtime only (the fast render never had the regions).

## [0.3.1] - 2026-11-04

### Changed

- Realtime sessions and streams (games) finish the in-between with two per-pixel decisions on the exact render:
  - Still test: where the two source frames agree in place better than the frames warped by the network's flow
    agree with each other, the pixel stayed (HUD text, a crosshair, icons over a moving world) and keeps the still
    pixels. The flow lives on an 8 x 8 px grid and dragged thin overlays along with the world. HUD region on
    CS2 with a synthetic HUD: 27.5 to 30.1 dB.
  - Nearest-source regions: where the warped frames disagree over a region (a flick the network cannot follow), the
    in-between there is the nearer source frame alone, warped by the network's flow, decided once per frame. The
    blend of two misplaced copies read as a milky fog with double outlines; now a flick shows sharp frames and a short
    hold. CS2 flicks (over 60 px per 60 fps frame) keep 0.885 of the real frames' local contrast instead of
    0.60; PSNR and LPIPS, which reward the blend, drop.
  Together 0.47 ms more per generated 1080p frame on an RTX 4060 Ti at worst (the nearest-source passes act only where
  the warped frames disagree). Video mode keeps the plain render. `FH_STILL=0` / `FH_NEAR=0` in the environment turn
  them off for comparisons; `FH_BLEND=decisive` tries a per-pixel choice between the warped frames (not the default:
  its patches read no better than the fog).

### Fixed

- Browser: pushing a cross-origin `<video>` or canvas the page cannot read (a "tainted" source, for example a video
  from another domain without CORS) no longer kills the module. WebGPU's copy throws a SecurityError there, which
  wgpu turned into a panic (`RuntimeError: unreachable`) after which every call failed; `pushVideo` / `pushCanvas`
  now throw that SecurityError as an ordinary exception and the engine keeps working, so a host can reload the video
  in CORS mode and go on.

## [0.3.0] - 2026-11-03

### Added

- Camera warp (`Stream::mouse`, `set_mouse_captured`, `warp`; C `fh_stream_mouse`, `fh_stream_set_mouse_captured`,
  `fh_stream_warp`; JavaScript `mouse`, `setMouseCaptured`, `warp`; Python `mouse`, `set_mouse_captured`, `warp`):
  for games, the frame about to be presented is turned by the camera motion the mouse made since the moment it shows,
  so the camera answers the mouse at once however late the picture is. The host passes the mouse counts and whether
  the mouse is captured; the Stream measures each source frame's turn and learns how many pixels a count turns the
  picture and how late the picture shows it (on synthetic play: the lag to the millisecond, the gain within 0.1 %).
  It holds the warp off until the fit is strong, in menus and for games whose mouse drives a cursor. A weapon in
  hand and the HUD are detected and keep their pixels. 0.07 ms per source frame and 0.06 ms per presented frame at
  1080p; a host that never passes the mouse runs none of it. `warp::CameraWarp` and `warp::InputCalibrator` are
  public for hosts with their own textures.
- `Readback::try_finish`: a readback checked once per frame instead of awaited.

### Changed

- Output textures are also `COPY_DST` (the warp writes a turned frame back into its slot).
- `StreamReport` has `camera_warp` (the calibration, once started) and `counters.warped`.

## [0.2.0] - 2026-11-02

### Added

- `low_latency` (Pacer option, C `FhPacerOptions.low_latency`, JavaScript `lowLatency`): for games, the presentation
  delay is what the next in-between needs, (1 - 1/N) of a source interval plus the measured pair, frame and present
  cost and the arrival jitter, instead of the video default with its 60 ms floor. A 60 fps stream to a 240 Hz display:
  a source frame reaches the screen 18 ms after its arrival instead of 61, without drops in Auto (heavy network jitter
  22 ms, a slow GPU 23 ms, 30 fps sources 31 ms). Off by default; video keeps its behaviour.
- Trace replays report how long source frames take from arrival to the screen, and can charge GPU time per pair and
  per generated frame (`flyhigh-dev replay --pair-ms --mid-ms`), so a shorter delay that the work does not fit shows
  as late frames.

### Changed

- `FhPacerOptions` grew a field at its end (`low_latency`): C hosts rebuild against the new header.

## [0.1.4] - 2026-11-02

### Fixed

- Static protection no longer holds parts of a moving scene as overlays. After the camera stood still every pixel
  had a high age, and in the first pairs of a fast turn the pixels that matched by coincidence (more of them with a
  looser tolerance) were rendered as the unwarped average of the two frames: walls, palms and the edges of the weapon
  appeared twice. A pixel is now protected only after it stayed unchanged while the picture around it moved, in two
  pairs: the HUD and the crosshair qualify from the second in-between of a turn on. On a still-then-turn sequence
  the first in-between of the turn rises from 32.6 to 34.9 dB (30.1 to 34.9 with frames 4 and tolerance 8), the same
  as without protection, and the later ones keep the protected HUD (36.6 to 36.8 dB, against 35.8 without). The age
  pass costs 0.34 ms more per source frame at 1080p.

## [0.1.3] - 2026-11-02

### Added

- `compiled_kernels` and `precompile` (Rust `Engine`, the browser `FhEngine` as `compiledKernels` / `precompile`): a
  host records the kernels its configurations compile and compiles them a few per frame before the next stream opens.
  Chrome compiles in the process that composites the page and caches per site, so opening a stream on a new site froze
  a playing video for about a second (Framegen: three to four stalls of up to 1.1 s; one of 0.1 to 0.3 s with the
  kernels precompiled while the pointer rests on the video).

## [0.1.2] - 2026-11-02

### Changed

- Cadence re-timing keeps the real drawing where the transition pair's model could not match the frames (an arm
  appearing from behind the body): the re-timed render there was a guess and showed as a translucent or doubled limb.
  Still shots go through the same mask. On a clip with such a disocclusion the re-timed real slots are about half as far
  from the source frames, with the same 2 % of stopped steps; ripples and ghost limbs on crowd and walk shots are gone.
  No measurable cost: the same frame times natively, and in Chrome the same presents, delay and zero drops.
- The cadence option describes its price: presented frames are generated in-betweens, so big drawing steps show the
  generator's softness more often than plain interpolation does. A choice for the viewer, not a default.

## [0.1.1] - 2026-11-02

### Fixed

- The model loader checks a model completely before anything reads it: integer dimensions of at least 1, offsets and
  sizes computed without overflow, every tensor inside the blob, every weight the graph names present (the FiLM
  weights included), operands that are strings, repeat bodies that are lists. A malformed model directory is an
  error with the tensor's name; it used to pass the loader and panic in the builder.
- The browser classes refuse an option number that does not fit (`internal`, `staticProtection.frames` and
  `tolerance`) instead of turning it into a nearby one.
- Every C ABI function turns a panic into `fh_last_error` and its error return (null or -1); a panic that reached the
  boundary aborted the host's process.

## [0.1.0] - 2026-11-02

The first release: the engine as a library with a Rust API, a C ABI and a browser module, the reference hosts, and the
Framegen 2.0 extension built on it.

### Added

- The engine as the whole product in layers: the Core (`Engine`, `Model`, `Session`: two frames in, the frame at any
  phase out), the Stream (timestamped frames in, intervals out, with scene cut and held frame classification and the
  anime cadence), the Pacer (what to present on a display tick and what to generate, replayable from `trace v1`
  recordings). Reference hosts: a web page (`examples/web`) and a native player (`examples/player`).
- Surfaces: the Rust API, the C ABI (`flyhigh.h`, `libflyhigh`) and the JavaScript classes (`FhEngine`, `FhModel`,
  `FhSession`, `FhStream`, `FhPacer`); Python (ctypes) and C++ (header only) bindings over the C ABI; a C example.
- Options declared once with the `Options` derive; `docs/options.md` generated by `flyhigh-dev options-doc` and checked
  in CI.
- Static protection for HUDs and subtitles, and the host's protection mask (`protection_mask`, `write_mask`).
- D3D11 shared textures into the Vulkan device without a copy (`interop::d3d11_shared_texture`).
- DX12 through the DXC compiler: the DLLs beside the library or `EngineOptions::dxc_path`, `DeviceInfo::shader_compiler`
  in the report; the Windows release archive carries them.
- The bench suite: per-GPU baselines and `tools/baseline.py --check` with a 3% rule on times.
- GPU costs from the frames themselves: `Stream::push_timed` / `generate_timed` (`pushTimed` / `generateTimed` in
  the browser) run the real work under timestamp queries; the reference web host feeds them to the Pacer.
- The Pacer records its own `trace v1` (`record`, `trace`, `stop_recording`; `fh_pacer_record` / `fh_pacer_trace_json`
  in C, `record` / `trace` / `stopRecording` in the browser), with live option changes as events a replay applies.
- `adapters.js` next to the browser module: `VideoSource`, `CanvasPresenter`, `TickSource`, `CostSampler`,
  `ReadbackNudge`, `warmUp`, `pacerDefaults`; the reference web host is built from them.
- Stream and Pacer options and inputs in the browser accept camelCase keys beside snake_case.
- A release workflow on `v*` tags: the C library, header, bindings and model per platform, the browser module.

### Changed

- The browser module is built with a size-first profile: 1.02 MB, with a 1.3 MB budget in CI.
- `generate_timed` measures the mid in video mode too (a cadence composite stays unmeasured), so a host in video mode
  gets its mid cost samples instead of the seed.
- `VideoSource` (adapters.js) draws a frame whose size differs from the slot's through `importExternalTexture`, so a
  host can run the stream at the presentation size without a copy of its own; the 1:1 copy stays for matching sizes.
- Pipelines compile on first use; `warm_up` compiles a session's kernels before the first frame.
- Firefox hosts present at least 7 ms apart (the Pacer's `min_present_interval_ms`), the adapter's default.

### Removed

- The `fh_*` function families of the browser module (`fh_create`, `fh_vid_*`, `fh_ext_*`, `fh_prepare*`,
  `fh_autotune`, `fh_tune_*`, `fh_set_*`): the classes replace them; `engine.autotune` and the session's
  `pairTimed` / `midTimed` carry over what only they had.
