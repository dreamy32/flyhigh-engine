# Model format

A model is three files in one directory (`models/` holds FlyHighFG, `models/flyhighfg2/` and `models/flyhighfg2s/`
the FlyHighFG2 models, [models/README.md](../models/README.md)). Load one with `Model::from_dir(dir)` (Rust),
`fh_model_load(dir)` (C), `engine.loadModel(graph, manifest, weights)` (browser) or `FH_MODEL_DIR` (CLI).

| File | Content |
|---|---|
| `flyhighfg.bin` | all weights, little-endian f16, 2 bytes per element, tensors back to back |
| `flyhighfg.json` | the manifest: model metadata and, per tensor, its shape and offset |
| `graph.json` | the op graph the runtime executes |

The files are written by an export script that is not in this repository. Weights are
licensed CC BY-NC 4.0 (`models/WEIGHTS_LICENSE.md`).

## Manifest (`flyhighfg.json`)

```json
{
  "meta": { "model": "FlyHighFG", "format_version": 1, "train_step": 130000, "render_sampling": "bicubic", ... },
  "tensors": { "enc.e1.0.weight": { "shape": [36, 3, 3, 3], "offset": 0, "dtype": "f16" }, ... }
}
```

- `tensors`: name (the PyTorch `state_dict` key) -> `shape` and `offset` **in f16 elements** from the start of the
  blob. Conv weights are `[cout, cin, 3, 3]`.
- `meta.render_sampling`: `"bicubic"` or absent (bilinear). The sampler the checkpoint was trained with; it is the
  default of the render sampler option.
- `meta.format_version`: 1 (also when absent) or 2; the FlyHighFG2 models, which use the ops marked (2) below and
  `vis_classes`, have 2. The loader refuses any other value and a format 1 model with an op marked (2).
- `meta.vis_classes`: 4 = the visibility maps have a fourth class: both sources taken in place, unwarped, and mixed by
  the phase. Absent = three classes.
- `meta.lifted_iterations`: the most refinements precise motion runs on its 800-line picture with this model (at
  least 1); a higher `precise_iterations` is lowered to it.
- `meta.default_K`: the refinement passes the model is made for (1 to 3); `k` auto runs no more.
- `meta.K_range`: `[lo, hi]`, the refinement passes the model accepts (1 <= lo <= hi <= 3); a session, stream or
  generator with a `k` outside is refused.
- `meta.model`, `meta.train_step`: reported by `Model::info()` / `fh_model_info` / `model.info()`. The other `meta`
  keys document the architecture and are not read by the runtime.

## Graph (`graph.json`)

`{ "meta": {...}, "ops": [ ... ] }`. Each op names its inputs (`in`) and outputs (`out`) as tensor names in one
environment. The graph inputs are `A` and `B` (`[3][H][W]`, values in [0, 1], BGR, H and W multiples of 32) and the
phase `t`; the result is `render`. Ops run in order.

| Op | Fields | Meaning |
|---|---|---|
| `interpolate` | `scale` or `size: "HW"`, `antialias` | bilinear resize (align_corners false); antialias = torch's antialiased downsample |
| `conv` | `w: [weight, bias, prelu]`, `stride` | 3x3 conv, pad 1, then PReLU |
| `conv2d` | `w: [weight, bias]` | 3x3 conv, pad 1, no activation |
| `avgpool` | `k` | average pool, kernel = stride = k |
| `warp` | | backward warp of `in[0]` by the 2-channel flow `in[1]` (pixels), bilinear, border clamp |
| `concat` | `axis: 1` | channel concat |
| `slice` | `a`, `b` | channels [a, b) |
| `scale` | `factor` | multiply |
| `neg` | | negate |
| `add`, `mul` | | elementwise (a 1-channel `in[1]` is broadcast over the channels) |
| `zeros` | `ch` | zeros with `ch` channels, the spatial size of `in[0]` |
| `zeros_like` | | zeros shaped like `in[0]` |
| `copy` | | alias |
| `luma` | | BGR -> luma (0.114 B + 0.587 G + 0.299 R) |
| `luma_grad` | | absolute luma gradient (forward differences) |
| `sad_volume` | `radius` | luma SAD cost volume, `(2r+1)^2` channels, 3x3 box averaged |
| `mul_t` | `mode: "fwd" \| "bwd"` | multiply by 2t (fwd) or 2(1-t) (bwd) |
| `film_mlp` | `w` (fixed names `film.film.0/2.*`) | the FiLM vector from t |
| `film_modulate` | | `h * (1 + g[:c]) + g[c:]` |
| `convex_upsample` | `w: [weight, bias]` (without them, the fixed names `up.w.*`) | 2x convex upsampling of `in[1]` with weights predicted from `in[0]` |
| `blend_weights` | | softmax of 3 visibility logits -> weights of A and B |
| `affine_out` | | `2 * sigmoid(x) - 1` |
| `clamp` | `lo`, `hi` | clamp |
| `render_pix` | `classes` | the full-resolution render: `A, B, flow_tq, vis_tq, R_t` -> `render`; without `R_t` (no residual head) it must say `classes: 4` (2) |
| `gmatch` | `w: [log_scale]` | global matching of the feature maps `in[0]` (A) and `in[1]` (B), at most 64 channels and a multiple of 4: per cell a softmax over the cosine similarity to every cell of the other map times `exp(log_scale)`. Six channels: the expected displacement in cells A to B (two) and B to A (two), then the peak probability of each (2) |
| `fill_t` | `value`: a number or `"t"` | one channel the size of `in[0]` filled with the value; `"t"` = the phase, or under the `contrail` option FH_Contrail's plane of path positions from the previous pair's acceleration (2) |
| `contrail_feats` | | the 12 input channels of the model's curvature network on the grid of the pair's motion `in[0]`: this pair's and the previous pair's motion in pixels of an 800-line picture (without a previous pair the motion counts as steady); zeros without the `contrail` option (2) |
| `contrail_plane` | | FH_Contrail's plane of path positions at the phase from the curvature `in[0]`, under `contrail` mouse faded to the phase on large moves while the mouse drives the camera; the phase without the `contrail` option (2) |
| `repeat` | `times: "K"`, `carry`, `body` | run `body` k times; names in `carry` are rebound each iteration |

Ops with `output: true` are graph outputs (kept readable). `cond` / `else_alias` describe the PyTorch model's optional
branches; the runtime always runs them (both are on in FlyHighFG; the FlyHighFG2 graphs have none).

## What the runtime relies on

- The first op that reads `t` (or is `mul_t`, `film_mlp`, `contrail_plane` or a `fill_t` of `"t"`) starts the
  per-frame (mid) stage; everything before it is the pair stage.
- The repair stage looks for the 4-channel pair flow named `flow` (at 1/8 of the network input) and the inputs `A`,
  `B`; cadence needs repair. FH_Contrail reads `flow` too.
- The last op is `render_pix` with inputs `A, B, flow_tq, vis_tq` and, in a model with a residual head, `R_t`; with
  an internal size it is replaced by a full-resolution render.
- Convs are 3x3 with pad 1, stride 1 or 2.

## Shipping another checkpoint

1. Write the three files from the checkpoint (our export script does; it is not in this
   repository).
2. Put them in a directory and point the host at it; the CLI:
   `FH_MODEL_DIR=<dir> flyhigh-dev frames A.png B.png out.png`.
3. Check it: dump a parity golden (`parity.json` + `parity_*.f32`) from the PyTorch model and run
   `FH_MODEL_DIR=<dir> FH_FIXTURES=<golden> flyhigh-dev` (expect render PSNR >= 50 dB against PyTorch;
   [platforms.md](platforms.md) has the measured values).
4. A different architecture works as long as it is expressed with the ops above and keeps the conventions of
   "What the runtime relies on".

## What the loader checks

The loader checks the manifest and the structure of the graph, so most faults in a directory handed to the engine from
anywhere fail at load with the tensor's or the op's name: every `shape` entry is an unsigned integer of at least 1 (a
scalar has an empty shape), the offset and the size are computed without overflow and the whole tensor lies inside
`flyhighfg.bin`; every op of `graph.json` is one of the ops above and has a name, its `in`, `out` and `w` lists hold
strings and at least the entries the op reads, its numeric fields hold numbers of the right kind, a `repeat` has a body,
and every weight an op reads (the four FiLM weights for `film_mlp`) exists in the manifest. The engine's tests load such
files with every one of these faults (`crates/flyhigh-engine/tests/models.rs`). The loader also refuses a format version
other than 1 or 2, a `fill_t` whose `value` is neither `"t"` nor a number, a `render_pix` without `R_t` that does not
say `classes: 4`, and a manifest whose `vis_classes` disagrees with the graph's `render_pix`. A `meta` key of the
wrong type (`format_version`, `default_K`, `lifted_iterations`, `vis_classes`, `render_sampling`, `K_range`) is an
error, not read as absent.

Attribute values have bounds: `stride` 1 or 2, `avgpool`'s `k` and a numeric `times` 1 to 64, `ch` 1 to 4096, `radius` 0 to 16,
an `interpolate` `scale` 1/64 to 64.

It then follows the tensors from `A` and `B` (3 channels each): every tensor an op reads was made by an op before it
(the phase `t` is read only by `film_mlp`), and every op gets the channels its kernel reads: a conv the `cin` of its
weight, `render_pix` 3, 3, 4, the visibility classes and 3, `contrail_feats` 4, `gmatch` two equal counts that are a
multiple of 4 up to 64, `luma` 3, `sad_volume` 1 and 1, a `warp` flow 2, `blend_weights` 3, the second operand of `add`
or `mul` as many as the first or 1, `film_modulate` a FiLM vector twice the channels of its input, and a `slice` no
more than there are. Conv weights must be `[cout, cin, 3, 3]` with `cout` biases (and slopes), convex upsampling
weights `[36, cin, 3, 3]` with 36 biases, and the FiLM layers the 64 units the op reads. The last op must be the
render with the tensor names given above. The loader does not check spatial sizes: a graph that mixes tensors of
different sizes in one op, or shrinks one to nothing, can load and then fail or panic when a session is built, or
render wrong frames.
