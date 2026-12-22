# Development

## Build

```
cargo build --release          # engine (crates/flyhigh-engine), C library (flyhigh-capi), CLI (flyhigh-cli), player
sh tools/build_web.sh          # browser module (crates/flyhigh-web) into examples/web/pkg, wasm-bindgen 0.2.129 (Cargo.lock)
```

`examples/web/pkg/` is not in git: build it after any change to the engine or `shaders/` (CI publishes it as the
`web-pkg` artifact). Serve the repository root (`python -m http.server 8765 --bind 127.0.0.1`) and open
`examples/web/parity.html` (the byte path in the browser, parity against a native `ref.png`) or
`examples/web/index.html` (the reference host: a video element through the Stream and the Pacer).

## CLI (`target/release/flyhigh-dev`)

One subcommand per task (`crates/flyhigh-cli/src/cli/<command>.rs`); `flyhigh-dev --help` lists them, `<command> --help`
the options.

| Command | |
|---|---|
| `selftest` (the default) | tensor-core probes, kernel self-tests and full-graph parity against a PyTorch golden dump |
| `microbench` | conv kernel microbenchmarks for this device's kernel class (tensor-core or portable) |
| `frames A.png B.png out.png [--t 0.5] [--k 2] [--internal WxH]` | one generated frame between two images of any size |
| `play <input> <output> [--factor 2] [--mode realtime\|video] [--cadence] [--repair 1] [--k 1] [--internal WxH] [--fps N] [--max N] [--stats] [--skip-cuts]` | the `api::Generator` end to end through ffmpeg pipes (any ffmpeg input / output) |
| `bench W H [--k K] [--internal WxH]` | GPU time per generated frame on procedural frames (`--k 0`, the default, sweeps 1, 2, 3) |
| `quality <sets_dir> [--baseline file.json] [--save out.json] [--k 1] [--static] [--fast]` | quality regression on ground-truth triplets through `api::Generator`; exits 1 on a regression |
| `texbench W H [--internal WxH] [--fast] [--linear] [--static] [--hold] [--json]` | GPU time of the pair stage and of one generated frame on the texture path (`--hold`: with FH_Anchor's hold, which fixed settings leave out) |
| `phases <video> [--factor 4] [--max 240] [--fast] [--linear]` | PSNR per generated phase against the dropped frames of a high-frame-rate video |
| `replay <trace.json>` | a recorded host trace through the Pacer: what it would present and generate, per second |
| `classify <video> [--from S] [--seconds S] [--cadence] [--scene-cut T] [--realtime] [--no-held] [--region x,y,w,h] [--exact N] [--out file]` | every pair of a video through the Stream's classifier, one JSON line per pair; `--realtime` as a realtime host (no bursts); `--region` / `--exact` the held test (`HeldTest`) |
| `options-doc [path] [--check]` | writes `docs/options.md` from the option declarations (`#[derive(Options)]`); `--check` exits 1 when the file is stale, which CI runs |

`flyhigh-player <input> [mode=auto|2..8|hz|target:N] [hz=N] [realtime|video] [cadence] [repair=1] [k=1] [IWxIH]
[fps=N] [seconds=N] [trace=file]` plays any ffmpeg input in a window through the Stream and the Pacer.

The model directory is `FH_MODEL_DIR`, else `models/` of this repo.

## Developer environment variables

The CLI tools read all of them; library hosts set options through the APIs instead ([options.md](options.md)). A
library host reads the `EngineOptions` ones only when it calls `EngineOptions::from_env`, but the library itself reads
the others in any host: `FH_COOP_ANY`, the rows from `FH_STILL` down, and the variables that change an option's default
(`FH_ANCHOR`, `FH_BLEND`, `FH_CONTRAIL`, `FH_CROSSWIND`, `FH_PIN`, `FH_MOUSE_MIDDLE`, `FH_NEAR`, `FH_PRECISE`,
`FH_VERNIER`; options.md names them in the option's row).

| Variable | Effect |
|---|---|
| `FH_MODEL_DIR=<dir>` | model to load (`graph.json`, `flyhighfg.json`, `flyhighfg.bin`) |
| `FH_FIXTURES=<dir>` | parity golden for the loaded model (default: `fixtures/flyhighfg`, FlyHighFG's, whatever `FH_MODEL_DIR` says) |
| `FH_BACKEND=vulkan\|dx12\|metal\|gl` | `EngineOptions::backend` |
| `FH_PRECISION=f16\|f32` | `EngineOptions::precision` |
| `FH_ADAPTER=<selector>` | `EngineOptions::adapter` |
| `FH_TUNE_CACHE=<dir>` | `EngineOptions::tune_cache` |
| `FH_DXC_PATH=<dir>` | `EngineOptions::dxc_path`: where `dxcompiler.dll` and `dxil.dll` are (DX12; default beside the binary, `sh tools/fetch_dxc.sh` puts them in `target/release`) |
| `WGPU_DX12_COMPILER=Fxc\|Dxc` | wgpu's own override of the DX12 shader compiler; wins over the option |
| `FH_NO_COOP=1` | `EngineOptions::tensor_cores = false` (the browser's kernels on native) |
| `FH_COOP_ANY=1` | the cooperative-matrix kernels on a GPU of any vendor whose driver exposes 16 x 16 tiles, not only NVIDIA, where they are known to run. To try them on such a GPU: a driver may lose the device in them |
| `FH_NO_AUTOTUNE=1` | `EngineOptions::autotune = false` |
| `FH_MEM_PERF=1` | `EngineOptions::compact_memory = false` |
| `FH_GMHS=0\|1\|2` | repair level of `frames` / `bench` sessions (default 0) |
| `FH_CUBIC=0\|1` | render sampler of CLI sessions (default: the manifest's) |
| `FH_PROFILE=1` | GPU time of every step: `texbench` prints the costliest ones, `bench` with `FH_SPLIT` both plans' |
| `FH_SPLIT=1` | `bench` also builds the pair and mid plans apart and prints the motion / synthesis split |
| `FH_MEM=1` | `texbench` prints the allocator's report and the live tensor buffers |
| `FH_PLAN_DUMP=<file>` | `texbench` writes its pair and mid plans to the file |
| `FH_WIDTHS=1` | `microbench` runs its sweep of widths instead of the kernels |
| `FH_Q_INTERNAL=WxH`, `FH_Q_SCALE=<f>`, `FH_Q_BILINEAR=1`, `FH_Q_NOREFINE=1` | `quality` at that internal size, at the frame scaled by `f`, with bilinear sampling, without the residual head (`--internal` and `--bilinear` set the first and the third) |
| `FH_STILL=0` | the exact render (Session, Stream realtime) with static protection, without its still test, for comparisons |
| `FH_ANCHOR_HOLD=0\|1` | FH_Anchor without (0) or with (1) its hold cell by cell (`anchor_hold.wgsl`) whatever the options say, for comparisons; unset, only a Stream's stage search runs it unasked |
| `FH_CASCADE=<levels>`, `FH_CASCADE_K=<n,n,n>` | pyramid levels of the pair stage and fine iterations at each level above the coarsest, coarse to fine, whatever precise motion says, for comparisons; with `FH_CASCADE` set to anything but a number the pair stage runs on one level |
| `FH_TUNE_VERBOSE=1` | print every autotune decision |
| `FH_TRY_ALL=1` (or `FH_TRY_DIRECT64=1`) | also time the kernels that never won on the RTX 5090 (direct64, tiledm32, and tiled8p on GPUs with tensor cores) |
| `FH_NO_WINO=1` | leave the Winograd candidates out of the autotune |
| `FH_NO_STAGED=1` | leave the staged tensor-core candidate (`staged`) out of the autotune |
| `FH_STAGED=1` | `microbench`, on a GPU with tensor cores: the staged kernels (`conv_staged_mx.wgsl`, `conv_staged_mw.wgsl`) against the other tensor-core kernels and Winograd on convs of FlyHighFG2, with their ablations |
| `FH_PATCH=1` | `microbench`: the patch kernels (`conv_patch.wgsl`) against `tiled` on the portable convs of FlyHighFG2 / FG2s, with and without split-K, and how many of their output values differ |
| `FH_NO_DIRECT=1`, `FH_DIRECT16=1`, `FH_NAIVE=1`, `FH_KSPLIT=<n>` | force kernel choices (A/B experiments) |
| `FH_NO_ZSKIP=1`, `FH_NO_CARRY=1` | tiled convs run every K tile, also over constant-zero input channels; frame B's encoder features are never taken over as frame A (A/B of the two) |
| `FH_NO_ARENA=1` | no buffer reuse inside a plan (memory comparison) |
| `FH_NO_POOL=1` | a session's plan-only tensors keep their own buffers instead of sharing a few (memory comparison) |
| `FH_NO_FUSE=1` | the fine block's input built step by step instead of by the two fused kernels (speed comparison; the same frames) |
| `FH_TEX_DOWN_TWO=1`, `FH_TEX_DOWN_2D=1` | the fast render's sources downscaled in two antialiased steps instead of the one quarter filter; by the 2D kernel instead of the separable one (comparisons) |
| `FH_ARENA_TRACE=1` | every arena decision while a plan is built (allocation, reuse, release and why not) on stderr |
| `FH_PIPE_TIMES=1` | every kernel's compile time on stderr (native) |
| `FH_ALL_OUTPUTS=1` | also compute the oracle-only graph outputs |

## Parity fixtures

The kernel fixtures (`fixtures/kernels/`) and the full-graph golden dumps (one directory per model under `fixtures/`)
are dumped from PyTorch by tooling that is not in this repository, and are not in git; without them the self-tests
print SKIPPED. Each golden belongs to one checkpoint: run it with the matching model,
`FH_MODEL_DIR=<model> FH_FIXTURES=fixtures/<golden> flyhigh-dev` (expect render PSNR >= 50 dB against PyTorch;
[platforms.md](platforms.md) has the measured values). Without `FH_FIXTURES` the golden is `fixtures/flyhighfg`, the
one of FlyHighFG (`models/`). A golden records its render sampler in `parity.json` (`render_sampling`, absent =
bilinear) and the parity test renders with that sampler.

## Quality regression

`quality` scores the generated middle frame of every triplet in a set directory (`manifest.json` with `{set, name}`
entries, files `<set>/<name>_1.png`, `_2.png`, `_3.png`) against the real middle frame. The compare sets of
`web/compare/sets/` are not in git; `bench/quality_baseline.json` is FlyHighFG (`models/`) on them, k = 1, default
internal size.

```
target/release/flyhigh-dev quality web/compare/sets --baseline bench/quality_baseline.json
```

It fails when a set mean drops by more than 0.05 dB or one triplet by more than 0.5 dB. Results are identical on the
tensor-core and portable kernel paths. After a deliberate change (a new model), write a new baseline with `--save`.

## Performance baseline

`python tools/baseline.py` records this GPU's numbers into `bench/baselines/<gpu>.json` (texbench on every kernel class
and backend the GPU offers, the quality means, the parity); `--check` compares a fresh run with the
committed file and exits 1 when a pair or mid time is more than 3% slower, a set mean more than 0.05 dB lower or the
parity more than 0.1 dB lower. Run it before an engine commit that touches kernels or plans; CI runs `--check --quick`
on lavapipe for the structure. Details in [bench/README.md](../bench/README.md).

## Golden plans

`crates/flyhigh-engine/tests/golden_plans.rs` builds the plans of a fixed set of sessions of FlyHighFG (`models/`:
realtime at 720p and 1080p, fast render, static protection, repair 0 / 1 / 2, k = 2, video mode with cadence, the CPU
path), FlyHighFG2 (the realtime defaults at 720p, and at 1080p with precise motion) and FlyHighFG2s (the realtime
defaults at 1080p, the exact render at 720p) with autotune off and compares `plan_dump` (pipeline, workgroups, what
every binding is, the parameter words of each step) with `tests/golden/<config>.<class>.txt`; the class is the kernel
set: `tc-f16`, `portable-f16`, `portable-f32`. Any accidental change to a plan's structure (a dropped step, another kernel, a new buffer size) fails the test on any
GPU, lavapipe included; the test clears the developer variables above first. After a deliberate change regenerate
with `FH_UPDATE_GOLDENS=1 cargo test --release --test golden_plans -- --ignored` on a GPU with tensor cores: an update
that cannot build every class fails rather than leave those goldens as they were. A missing golden for a class is
skipped, except `portable-f32`, which every device can build.

## Conventions worth knowing

- Tensors are f16 `[C][H][W]`; images enter the network in BGR order, see `shaders/rgba_in.wgsl`.
- Plans are static: buffers, uniforms and bind groups are built once; a frame records the plan into one command
  buffer. Anything built per frame (a uniform buffer, a bind group) is a garbage-collected object in the browser:
  cache it per slot instead (`SessionExt::tex_in_cached`, `CadenceScratch::cached`).
- Buffers come from a per-plan arena and hold a dead tensor's data: a kernel must write every element it later reads
  (no zero-initialisation assumptions).
