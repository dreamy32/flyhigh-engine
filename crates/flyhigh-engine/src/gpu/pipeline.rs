//! Shader sources to pipelines: the f32 rewrite of the f16 sources and the static-protection render variant.

use crate::Gpu;
use std::rc::Rc;

// render.wgsl plus static protection at its "static hook": a source within 1 px of a protected pixel is an overlay,
// so the other frame's is taken alone, or the unwarped average when both are; mode bit 3 binds the age tile maxima.
// Its hooks and near_apply's are comments, which the embedded text does not have: a rule goes before the line after.
pub(crate) fn render_static_src() -> String {
    let src = shader!("render.wgsl");
    let helper = "@group(0) @binding(7) var<storage, read> age: array<f16>;\n\
@group(0) @binding(8) var<storage, read> tiles: array<f16>;   // age_tiles.wgsl\n\
fn on_static(gx: f32, gy: f32) -> bool {\n\
    let cx = i32(round(gx)); let cy = i32(round(gy));\n\
    if ((pp.decisive & 8u) != 0u && f32(tiles[(clampy(cy) / 8u) * (pp.W / 8u) + clampx(cx) / 8u]) < f32(pp.min_age)) { return false; }\n\
    for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) {\n\
        if (f32(age[clampy(cy + dy) * pp.W + clampx(cx + dx)]) >= f32(pp.min_age)) { return true; }\n\
    } }\n\
    return false;\n\
}\n";
    let hook = "var mv = ca * bwa + cb * bwb + cr * rk;\n";
    let rule = "    let sa = on_static(gxa, gya); let sb = on_static(gxb, gyb);\n\
    var raw = 0.0;\n\
    stillw = stillw * select(0.0, 1.0, abs(f32(age[y * pp.W + x])) >= STILL_RUN);\n\
    if (sa && sb) { rk = 0.0; raw = 1.0; } else if (sa) { rk = 0.0; bwa = 0.0; bwb = 1.0; } else if (sb) { rk = 0.0; bwa = 1.0; bwb = 0.0; }\n";
    // the static variant trusts the still test only where the pixel stayed for STILL_RUN pairs
    let still_hook = "for (var dy = -1; dy <= 1 && open; dy++) {\n";
    let still_rule = "        open = abs(f32(age[y * pp.W + x])) >= STILL_RUN;\n";
    let out_old = "outp[(c * pp.H + y) * pp.W + x] = f16(o[c]);";
    let out_new = "        let i = (c * pp.H + y) * pp.W + x;\n\
        outp[i] = f16(clamp(mix(o[c], 0.5 * (f32(A[i]) + f32(B[i])), raw), 0.0, 1.0));";
    let anchor = "@group(0) @binding(6) var<uniform> pp: Par;\n";
    assert!(
        src.contains(anchor) && src.contains(hook) && src.contains(still_hook) && src.contains(out_old),
        "render.wgsl changed: update render_static_src"
    );
    src.replace(anchor, &format!("{anchor}{helper}"))
        .replace(hook, &format!("{rule}{hook}"))
        .replace(still_hook, &format!("{still_rule}{still_hook}"))
        .replace(out_old, out_new)
}

// pack_maps.wgsl with the coherent pick in the residual layer's free fourth channel
fn pack_maps_pick_src() -> String {
    let src = shader!("pack_maps.wgsl");
    let anchor = "@group(0) @binding(4) var<uniform> p: P;\n";
    let old = "f32(R_t[o + 2u * plane]), 0.0));";
    assert!(src.contains(anchor) && src.contains(old), "pack_maps.wgsl changed: update pack_maps_pick_src");
    src.replace(anchor, &format!("{anchor}@group(0) @binding(5) var<storage, read> pick: array<f16>;\n"))
        .replace(old, "f32(R_t[o + 2u * plane]), f32(pick[o])));")
}

// near_apply.wgsl under static protection: a pixel it holds, or the nearer source's sample of one, stays as rendered
pub(crate) fn near_apply_static_src() -> String {
    let src = shader!("near_apply.wgsl");
    let helper = "@group(0) @binding(7) var<storage, read> age: array<f16>;
@group(0) @binding(8) var<storage, read> tiles: array<f16>;   // age_tiles.wgsl
fn held(gx: f32, gy: f32) -> bool {
    let cx = i32(round(gx)); let cy = i32(round(gy));
    let mx = i32(pp.W) - 1; let my = i32(pp.H) - 1;
    let min_age = f32(pp.prot & 0xffffu);
    if ((pp.prot >> 16u) != 0u && f32(tiles[u32(clamp(cy, 0, my)) / 8u * (pp.W / 8u) + u32(clamp(cx, 0, mx)) / 8u]) < min_age) { return false; }
    for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) {
        if (f32(age[u32(clamp(cy + dy, 0, my)) * pp.W + u32(clamp(cx + dx, 0, mx))]) >= min_age) { return true; }
    } }
    return false;
}
";
    let hook = "let ax = i32(floor(gx));";
    let rule = "    if (held(f32(x), f32(y)) || held(gx, gy)) { return; }
";
    let anchor = "@group(0) @binding(6) var<uniform> pp: Par;
";
    assert!(src.contains(anchor) && src.contains(hook), "near_apply.wgsl changed: update near_apply_static_src");
    src.replace(anchor, &format!("{anchor}{helper}")).replace(hook, &format!("{rule}{hook}"))
}

/// The f32 variant of a shader: tensors are f16 everywhere in the sources, so the type is swapped as a whole word and
/// `enable f16` dropped; chcopy moves f16 pairs as packed u32 and becomes a `vec2<f32>` copy.
pub fn shader_f32(src: &str) -> String {
    let src = src.replace("enable f16;", "");
    let (b, mut out, mut i) = (src.as_bytes(), String::with_capacity(src.len()), 0);
    let word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    while i < b.len() {
        if b[i..].starts_with(b"f16") && (i == 0 || !word(b[i - 1])) && (i + 3 >= b.len() || !word(b[i + 3])) {
            out.push_str("f32");
            i += 3;
        } else {
            let c = src[i..].chars().next().unwrap();
            out.push(c);
            i += c.len_utf8();
        }
    }
    if out.contains("pack2x16float(unpack2x16float(v) * s)") {
        out = out
            .replace("array<u32>", "array<vec2<f32>>")
            .replace("var v: u32;", "var v: vec2<f32>;")
            .replace("fn scl(v: u32, s: f32) -> u32 {", "fn scl(v: vec2<f32>, s: f32) -> vec2<f32> {")
            .replace("return pack2x16float(unpack2x16float(v) * s);", "return v * s;");
    }
    out
}

/// Kernels that keep the guard naga puts in every loop because one of their loops is not a counted `for`. The guard is
/// a counter that ends a loop that would never end, since a driver may miscompile one. It costs GPU time in the hot
/// kernels, so `Gpu::pipeline` compiles the kernels with counted loops only without it. A counted loop steps its
/// counter by a constant towards a bound its body leaves alone, so it ends for any bound a step or more below the
/// integer range, as the engine's sizes and counts all are. A test holds this list to exactly the kernels with any
/// other loop.
const LOOPS_NEED_THE_GUARD: &[&str] = &[
    "render",
    "render_static",
    "render_tex",
    "render_tex_f16",
    "render_tex_10",
    "anchor_raise",
    "anchor_hold",
    "pick_rows",
    "pick_cols",
    "near_k",
    "crosswind_votes",
    "crosswind_box",
    "gm_fit_reduce",
    "gm_box_h",
    "gm_box_v",
    "gm_stats",
    "keep_static_age",
    "keep_static_age_tex",
];

/// Kernels with counted loops that keep the guard all the same: without it a compiler rounds their sums differently
/// and the output changes in its low bits (`gmatch` on DX12 on an RTX 5070 Ti; `tex_down_sep`, `fine_a` and
/// `contrail_feats` on Vulkan and `contrail_feats`, `anchor_edges`, `convex`, `keep_static_change_pin` and
/// `photo_stats` on DX12 on a Radeon 890M; `near_d`, `warp_cells` and `anchor_spread` on Vulkan on an RTX 4090).
/// Every other kernel gives the same bits either way on all three.
const BITS_NEED_THE_GUARD: &[&str] = &[
    "gmatch",
    "tex_down_sep",
    "fine_a",
    "contrail_feats",
    "anchor_edges",
    "convex",
    "keep_static_change_pin",
    "photo_stats",
    "near_d",
    "warp_cells",
    "anchor_spread",
];

/// Kernels that write every element of their workgroup memory before any invocation reads it, so the zero fill wgpu
/// gives that memory before each workgroup runs is dead work. On DX12 wgpu writes those zeros from one invocation
/// while the rest of the workgroup waits: about three quarters of `tex_down_sep`'s time at 1080p on a Radeon 890M.
/// Vulkan drivers zero it natively at no measured cost, and a browser's WebGPU always zeroes. A kernel goes here only
/// once its source shows the property: one that counts on the zeros (`classify_exact`, `classify_move`) would read
/// stale memory. The tiled, patch and Winograd convs restage all of `As` / `Xs` / `Bs` for every K tile, whatever
/// their tile size.
const FILLS_ITS_WORKGROUP_MEMORY: &[&str] = &[
    "tex_down_sep",
    "keep_static_change_pin",
    "gmatch",
    "photo_stats",
    "tconv",
    "tconv8",
    "tconv88",
    "tconv8p",
    "tconv32",
    "tconv16",
    "tconvn8",
    "tconvm32",
    "tconvp",
    "tconvps2",
    "tconvp8",
    "tconvp8s2",
    "tconvp32",
    "tconvp32s2",
    "wino_gemm",
    "wino_gemm64",
    "wino_gemm_m16",
    "wino_gemm64_m16",
];

/// Compile one compute pipeline from WGSL; `f32` = the device runs the f32 path, so the f16 source is rewritten first.
pub fn make_pipe(device: &wgpu::Device, f32: bool, label: &str, src: &str, ep: &str) -> wgpu::ComputePipeline {
    pipe(device, f32, label, src, ep, true)
}

/// `make_pipe`, with or without naga's loop guard. Without it is for a source whose loops all end by themselves.
fn pipe(device: &wgpu::Device, f32: bool, label: &str, src: &str, ep: &str, loop_guard: bool) -> wgpu::ComputePipeline {
    let f32_src;
    let src = if f32 {
        f32_src = shader_f32(src);
        f32_src.as_str()
    } else {
        src
    };
    let desc = wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(src.into()) };
    let mut checks = wgpu::ShaderRuntimeChecks::checked();
    checks.force_loop_bounding = loop_guard;
    // SAFETY: every check stays on but the loop guard, and the one caller that drops it does so only for the engine's
    // own kernels whose loops are counted `for` loops (`a_kernel_keeps_its_loop_guard_unless_its_loops_are_counted`).
    let m = unsafe { device.create_shader_module_trusted(desc, checks) };
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &m,
        entry_point: Some(ep),
        compilation_options: wgpu::PipelineCompilationOptions {
            zero_initialize_workgroup_memory: !FILLS_ITS_WORKGROUP_MEMORY.contains(&label),
            ..Default::default()
        },
        cache: None,
    })
}

/// Every kernel name `kernel_source` answers, besides the cadence kernels in `gmhs::PIPES`.
const KERNELS: &[&str] = &[
    "conv",
    "interp",
    "avgpool",
    "warp",
    "binary",
    "unary",
    "luma",
    "grad",
    "sad",
    "convex",
    "film",
    "blend",
    "render",
    "rgba_in",
    "rgba_out",
    "chcopy",
    "chcopy_odd",
    "fine_a",
    "fine_b",
    "fine_b_shifted",
    "blendmix",
    "keep_static",
    "render_tex",
    "pin_stats",
    "anchor_motion",
    "anchor_edges",
    "anchor_spread",
    "anchor_raise",
    "anchor_hold",
    "photo_stats",
    "pack_maps",
    "tex_down",
    "tex_down_sep",
    "tex_down_v",
    "tex_down_h",
    "gmatch",
    "keep_static_age_tex",
    "age_tiles",
    "keep_static_age",
    "keep_static_lock",
    "keep_static_change",
    "keep_static_change_tex",
    "keep_static_change_pin",
    "keep_static_near",
    "tex_in",
    "tex_out",
    "classify",
    "classify_cells",
    "classify_move",
    "classify_sum",
    "classify_exact",
    "implicit2",
    "epilogue",
    "fused",
    "fused2",
    "fused4",
    "xshift",
    "fdirect",
    "fdirect32",
    "fdirect32k2",
    "tconv",
    "tconv8",
    "tconv88",
    "tconv8p",
    "wino4_in",
    "static_mask_bits",
    "wino4_out",
    "wino4_out_m16",
    "wino_gemm",
    "wino_gemm64",
    "wino_gemm_m16",
    "wino_gemm64_m16",
    "fdirect64",
    "skreduce",
    "tconv32",
    "tconv16",
    "tconvn8",
    "tconvm32",
    "tconvp",
    "tconvps2",
    "tconvp8",
    "tconvp8s2",
    "tconvp32",
    "tconvp32s2",
    "render_static",
    "pick_rows",
    "pick_cols",
    "pack_maps_pick",
    "contrail_save",
    "contrail_cadence",
    "contrail_k",
    "contrail_tau",
    "contrail_feats",
    "contrail_gate",
    "tex_out_bgra",
    "warp_cells",
    "warp_shift",
    "warp_refine",
    "warp_dilate",
    "warp_best",
    "warp_lock",
    "warp_render",
    "near_d",
    "near_k",
    "near_t",
    "near_apply",
    "near_apply_static",
    "pan_search",
    "pan_select",
    "pan_apply",
    "plane_luma",
    "plane_high",
    "plane_high_next",
    "crosswind_score",
    "crosswind_select",
    "crosswind_cost",
    "crosswind_votes",
    "crosswind_box",
    "crosswind_pick",
    "crosswind_grow",
    "vernier_products",
    "vernier_solve",
    "vernier_smooth",
    "maps_apply",
];

fn kernel_name(name: &str) -> Option<&'static str> {
    KERNELS
        .iter()
        .copied()
        .chain(crate::gmhs::PIPES.iter().map(|(k, _, _)| *k))
        .chain(crate::hdr::KERNELS.iter().copied())
        .find(|k| *k == name)
}

pub(crate) fn kernel_source(name: &str) -> Option<(String, &'static str)> {
    fn plain(src: &str, ep: &'static str) -> Option<(String, &'static str)> {
        Some((src.to_string(), ep))
    }
    const TILED: &str = shader!("conv_tiled.wgsl");
    // a host-derived variant: every anchor must be in the source, so a shader edit cannot silently drop one
    fn variant(src: &str, edits: &[(&str, &str)]) -> Option<(String, &'static str)> {
        let mut s = src.to_string();
        for (from, to) in edits {
            assert!(s.contains(from), "kernel variant: {from:?} not found");
            s = s.replace(from, to);
        }
        Some((s, "main"))
    }
    const WINO_GEMM: &str = shader!("wino_gemm.wgsl");
    const WINO_GEMM_64: (&str, &str) =
        ("const TX: u32 = 16u; const TY: u32 = 16u;", "const TX: u32 = 8u; const TY: u32 = 16u;");
    const WINO_GEMM_M16: [(&str, &str); 2] = [
        ("M: array<vec4<f32>>;", "M: array<vec4<f16>>;"),
        ("M[i] = v;", "M[i] = vec4<f16>(clamp(v, vec4<f32>(-65504.0), vec4<f32>(65504.0)));"),
    ];
    match name {
        "conv" => plain(shader!("conv.wgsl"), "main"),
        "interp" => plain(shader!("interp.wgsl"), "main"),
        "avgpool" => plain(shader!("avgpool.wgsl"), "main"),
        "warp" => plain(shader!("warp.wgsl"), "main"),
        "binary" => plain(shader!("binary.wgsl"), "main"),
        "unary" => plain(shader!("unary.wgsl"), "main"),
        "luma" => plain(shader!("luma.wgsl"), "luma"),
        "grad" => plain(shader!("luma.wgsl"), "grad"),
        "sad" => plain(shader!("sad.wgsl"), "main"),
        "convex" => plain(shader!("convex.wgsl"), "main"),
        "film" => plain(shader!("film.wgsl"), "main"),
        "blend" => plain(shader!("blend.wgsl"), "main"),
        "render" => plain(shader!("render.wgsl"), "main"),
        "rgba_in" => plain(shader!("rgba_in.wgsl"), "main"),
        "rgba_out" => plain(shader!("rgba_out.wgsl"), "main"),
        "chcopy" => plain(shader!("chcopy.wgsl"), "main"),
        "chcopy_odd" => plain(shader!("chcopy_odd.wgsl"), "main"),
        "fine_a" => plain(shader!("fine_a.wgsl"), "main"),
        "fine_b" => plain(shader!("fine_b.wgsl"), "plain"),
        "fine_b_shifted" => plain(shader!("fine_b.wgsl"), "shifted"),
        "blendmix" => plain(shader!("blendmix.wgsl"), "main"),
        "keep_static" => plain(shader!("keep_static.wgsl"), "apply"),
        "render_tex" => plain(shader!("render_tex.wgsl"), "main"),
        "pin_stats" => plain(shader!("pin_stats.wgsl"), "main"),
        "anchor_motion" => plain(shader!("anchor_motion.wgsl"), "main"),
        "anchor_edges" => plain(shader!("anchor_edges.wgsl"), "main"),
        "anchor_spread" => plain(shader!("anchor_spread.wgsl"), "main"),
        "anchor_raise" => plain(shader!("anchor_raise.wgsl"), "main"),
        "anchor_hold" => plain(shader!("anchor_hold.wgsl"), "main"),
        "photo_stats" => plain(shader!("photo_stats.wgsl"), "main"),
        "pack_maps" => plain(shader!("pack_maps.wgsl"), "main"),
        "tex_down" => plain(shader!("tex_down.wgsl"), "main"),
        "tex_down_sep" => plain(shader!("tex_down_sep.wgsl"), "main"),
        "tex_down_h" => plain(shader!("tex_down_h.wgsl"), "main"),
        "tex_down_v" => plain(shader!("tex_down_v.wgsl"), "main"),
        "keep_static_age_tex" => plain(shader!("keep_static_age_tex.wgsl"), "main"),
        "age_tiles" => plain(shader!("age_tiles.wgsl"), "main"),
        "keep_static_age" => plain(shader!("keep_static_age.wgsl"), "age"),
        "keep_static_lock" => plain(shader!("keep_static_lock.wgsl"), "main"),
        "keep_static_change" => plain(shader!("keep_static_change.wgsl"), "main"),
        "keep_static_change_tex" => plain(shader!("keep_static_change_tex.wgsl"), "main"),
        "keep_static_change_pin" => plain(shader!("keep_static_change_tex.wgsl"), "pinned"),
        "keep_static_near" => plain(shader!("keep_static_near.wgsl"), "main"),
        "tex_in" => plain(shader!("tex_in.wgsl"), "main"),
        "tex_out" => plain(shader!("tex_out.wgsl"), "main"),
        "classify" => plain(shader!("classify.wgsl"), "main"),
        "classify_cells" => plain(shader!("classify_cells.wgsl"), "main"),
        "classify_move" => plain(shader!("classify_move.wgsl"), "main"),
        "classify_sum" => plain(shader!("classify_sum.wgsl"), "main"),
        "classify_exact" => plain(shader!("classify_exact.wgsl"), "main"),
        "pan_search" => plain(shader!("pan_search.wgsl"), "main"),
        "pan_select" => plain(shader!("pan_select.wgsl"), "main"),
        "pan_apply" => plain(shader!("pan_apply.wgsl"), "main"),
        "plane_luma" => plain(shader!("plane_luma.wgsl"), "main"),
        "plane_high" => plain(shader!("plane_high.wgsl"), "main"),
        "plane_high_next" => plain(shader!("plane_high.wgsl"), "with_next"),
        "crosswind_score" => plain(shader!("crosswind_score.wgsl"), "main"),
        "crosswind_select" => plain(shader!("crosswind_select.wgsl"), "main"),
        "crosswind_cost" => plain(shader!("crosswind_cost.wgsl"), "main"),
        "crosswind_votes" => plain(shader!("crosswind_votes.wgsl"), "main"),
        "crosswind_box" => plain(shader!("crosswind_box.wgsl"), "main"),
        "crosswind_pick" => plain(shader!("crosswind_pick.wgsl"), "main"),
        "crosswind_grow" => plain(shader!("crosswind_grow.wgsl"), "main"),
        "vernier_products" => plain(shader!("vernier_products.wgsl"), "main"),
        "vernier_solve" => plain(shader!("vernier_solve.wgsl"), "main"),
        "vernier_smooth" => plain(shader!("vernier_smooth.wgsl"), "main"),
        "maps_apply" => plain(shader!("maps_apply.wgsl"), "main"),
        "implicit2" => plain(shader!("conv_implicit2.wgsl"), "main"),
        "epilogue" => plain(shader!("conv_epilogue.wgsl"), "main"),
        "fused" => plain(shader!("conv_fused.wgsl"), "main"),
        "fused2" => plain(shader!("conv_fused2.wgsl"), "main"),
        "fused4" => plain(shader!("conv_fused4.wgsl"), "main"),
        "xshift" => plain(shader!("xshift3.wgsl"), "main"),
        "fdirect" => plain(shader!("conv_fused_direct.wgsl"), "main"),
        "fdirect32" => plain(shader!("conv_fused_direct32.wgsl"), "main"),
        "fdirect32k2" => plain(shader!("conv_fused_direct32k2.wgsl"), "main"),
        "tconv" => plain(shader!("conv_tiled.wgsl"), "main"),
        "tconv8" => plain(shader!("conv_tiled8.wgsl"), "main"),
        "tconv88" => plain(shader!("conv_tiled88.wgsl"), "main"),
        "tconv8p" => plain(shader!("conv_tiled8p.wgsl"), "main"),
        "fdirect64" => plain(shader!("conv_fused_direct64.wgsl"), "main"),
        "skreduce" => plain(shader!("splitk_reduce.wgsl"), "main"),
        "wino4_in" => plain(shader!("wino4_in.wgsl"), "main"),
        "static_mask_bits" => plain(shader!("static_mask_bits.wgsl"), "main"),
        "gmatch" => plain(shader!("gmatch.wgsl"), "main"),
        "wino4_out" => plain(shader!("wino4_out.wgsl"), "main"),
        // M stored in f16 (the f16 path): the output transform widens each value as it reads it
        "wino4_out_m16" => variant(shader!("wino4_out.wgsl"), &[("M: array<f32>;", "M: array<f16>;")]),
        "wino_gemm" => plain(WINO_GEMM, "main"),
        "wino_gemm64" => variant(WINO_GEMM, &[WINO_GEMM_64]),
        // M stored in f16: the GEMM rounds its f32 sums once, clamped to f16's range (a sum past it would store an
        // infinity)
        "wino_gemm_m16" => variant(WINO_GEMM, &WINO_GEMM_M16),
        "wino_gemm64_m16" => variant(WINO_GEMM, &[WINO_GEMM_64, WINO_GEMM_M16[0], WINO_GEMM_M16[1]]),
        "warp_cells" => plain(shader!("warp_cells.wgsl"), "main"),
        "warp_shift" => plain(shader!("warp_shift.wgsl"), "main"),
        "warp_refine" => plain(shader!("warp_refine.wgsl"), "main"),
        "warp_dilate" => plain(shader!("warp_dilate.wgsl"), "main"),
        "warp_best" => plain(shader!("warp_best.wgsl"), "main"),
        "warp_lock" => plain(shader!("warp_lock.wgsl"), "main"),
        "near_d" => plain(shader!("near_d.wgsl"), "main"),
        "near_k" => plain(shader!("near_k.wgsl"), "main"),
        "near_t" => plain(shader!("near_t.wgsl"), "main"),
        "near_apply" => plain(shader!("near_apply.wgsl"), "main"),
        "warp_render" => plain(shader!("warp_render.wgsl"), "main"),
        // narrow tiled-conv variants for small cout, and a 32 px x 64 ch one for mid-size convs that would need split-K
        "tconv32" | "tconv16" | "tconvn8" | "tconvm32" => {
            let (tx, ty) = match name {
                "tconv32" => (32u32, 8u32),
                "tconv16" => (32, 4),
                "tconvn8" => (32, 2),
                _ => (8, 16),
            };
            let anchor = "const TX: u32 = 16u; const TY: u32 = 16u;";
            assert!(TILED.contains(anchor), "conv_tiled TX/TY line not found");
            Some((TILED.replace(anchor, &format!("const TX: u32 = {tx}u; const TY: u32 = {ty}u;")), "main"))
        }
        // the patch kernels: 16x4 outputs x 64 ch, 8x8 x 64 ch, 16x8 x 32 ch (cout <= 32), at stride 1 or 2
        "tconvp" | "tconvps2" | "tconvp8" | "tconvp8s2" | "tconvp32" | "tconvp32s2" => {
            const PATCH: &str = shader!("conv_patch.wgsl");
            let (tx, ty, pw, ph) = match name {
                "tconvp32" | "tconvp32s2" => (32u32, 8u32, 16u32, 8u32),
                "tconvp8" | "tconvp8s2" => (16, 16, 8, 8),
                _ => (16, 16, 16, 4),
            };
            let s = if name.ends_with("s2") { 2 } else { 1 };
            let (a1, a2) = (
                "const TX: u32 = 16u; const TY: u32 = 16u; const PW: u32 = 16u; const PH: u32 = 4u;",
                "const S: u32 = 1u;",
            );
            assert!(PATCH.contains(a1) && PATCH.contains(a2), "conv_patch TX/TY/PW/PH or S line not found");
            let tile =
                format!("const TX: u32 = {tx}u; const TY: u32 = {ty}u; const PW: u32 = {pw}u; const PH: u32 = {ph}u;");
            Some((PATCH.replace(a1, &tile).replace(a2, &format!("const S: u32 = {s}u;")), "main"))
        }
        "render_static" => Some((render_static_src(), "main")),
        "pack_maps_pick" => Some((pack_maps_pick_src(), "main")),
        "contrail_save" => plain(shader!("contrail.wgsl"), "save"),
        "contrail_cadence" => plain(shader!("contrail.wgsl"), "cadence"),
        "contrail_tau" => plain(shader!("contrail.wgsl"), "tau"),
        "contrail_k" => plain(shader!("contrail_k.wgsl"), "main"),
        "contrail_feats" => plain(shader!("contrail_feats.wgsl"), "main"),
        "contrail_gate" => plain(shader!("contrail_gate.wgsl"), "main"),
        "pick_rows" => plain(shader!("pick.wgsl"), "rows"),
        "pick_cols" => plain(shader!("pick.wgsl"), "cols"),
        "near_apply_static" => Some((near_apply_static_src(), "main")),
        "tex_out_bgra" => Some((
            shader!("tex_out.wgsl")
                .replace("texture_storage_2d<rgba8unorm, write>", "texture_storage_2d<bgra8unorm, write>"),
            "main",
        )),
        _ => crate::gmhs::PIPES
            .iter()
            .find(|(k, _, _)| *k == name)
            .map(|(_, src, ep)| (src.to_string(), *ep))
            .or_else(|| crate::hdr::kernel_source(name)),
    }
}

impl Gpu {
    /// The compute pipeline of a kernel, compiled on first use: a session only pays for the kernels it runs, and a
    /// browser that compiles pipelines one at a time does not hold the first frame for all of them. FH_PIPE_TIMES=1
    /// prints the compile time of each (native).
    pub fn pipeline(&self, name: &'static str) -> Rc<wgpu::ComputePipeline> {
        if let Some(p) = self.p.borrow().get(name) {
            return p.clone();
        }
        let (src, ep) = kernel_source(name).unwrap_or_else(|| panic!("unknown kernel {name}"));
        #[cfg(not(target_arch = "wasm32"))]
        let t0 = std::time::Instant::now();
        // a name outside the lists the loop test walks keeps the guard
        let loop_guard =
            LOOPS_NEED_THE_GUARD.contains(&name) || BITS_NEED_THE_GUARD.contains(&name) || kernel_name(name).is_none();
        let p = Rc::new(pipe(&self.device, self.f32_mode, name, &src, ep, loop_guard));
        #[cfg(not(target_arch = "wasm32"))]
        if std::env::var_os("FH_PIPE_TIMES").is_some() {
            eprintln!("pipeline {name}: {:.1} ms", t0.elapsed().as_secs_f64() * 1000.0);
        }
        self.p.borrow_mut().insert(name, p.clone());
        p
    }

    /// The WGSL and entry point `pipeline` compiles for a kernel on this device (the f32 rewrite applied on the f32
    /// path), or None for a name that is not a kernel. A browser host can hand these to
    /// `createComputePipelineAsync` all at once: the browser compiles them in parallel off the thread that composites
    /// the page, and the engine's own creation of the same pipelines then finds them in its cache.
    pub fn kernel_wgsl(&self, name: &str) -> Option<(String, &'static str)> {
        let (src, ep) = kernel_source(kernel_name(name)?)?;
        Some((if self.f32_mode { shader_f32(&src) } else { src }, ep))
    }

    /// The kernels compiled so far on this device (`pipeline`), in no particular order.
    pub fn compiled_kernels(&self) -> Vec<&'static str> {
        self.p.borrow().keys().copied().collect()
    }

    /// Compiles the named kernels that are not compiled yet and returns how many it compiled; a name that is not a
    /// kernel is skipped, so a list recorded with another version of the engine stays usable. A browser compiles
    /// pipelines in the process that also composites the page, and a whole stream's worth at once freezes the video
    /// playing under it: a host passes a few names per frame instead, ahead of `Stream::open`, which then finds them
    /// compiled.
    pub fn precompile(&self, names: &[&str]) -> usize {
        let mut compiled = 0;
        for k in names.iter().filter_map(|n| kernel_name(n)) {
            if !self.p.borrow().contains_key(k) {
                self.pipeline(k);
                compiled += 1;
            }
        }
        compiled
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_listed_kernel_has_a_source() {
        for k in super::KERNELS.iter().chain(crate::gmhs::PIPES.iter().map(|(k, _, _)| k)) {
            assert!(super::kernel_source(k).is_some(), "{k} has no source");
        }
        assert_eq!(super::kernel_name("not a kernel"), None);
        assert_eq!(super::kernel_name("classify"), Some("classify"));
    }

    /// `Ok` when every loop of a WGSL source is a counted `for`: its counter steps up by a constant below a bound that
    /// is plain arithmetic, or up to a constant, or shifts right down to zero, and its body assigns neither the counter
    /// nor a name its bound uses. A constant is a literal or a product of `UPPER_CASE` names and literals. The check is
    /// textual and strict: it does not follow calls, and a loop in a form it does not know is not counted.
    fn counted_loops_only(src: &str) -> Result<(), String> {
        let code: String = src.lines().map(|l| l.split("//").next().unwrap()).collect::<Vec<_>>().join("\n");
        let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
        let constant = |k: &str| {
            !k.is_empty() && k.chars().all(|c| c.is_ascii_digit() || c.is_ascii_uppercase() || "u_* ".contains(c))
        };
        let arithmetic = |b: &str| !b.is_empty() && b.chars().all(|c| word(c) || " .*+-/(),".contains(c));
        // whether `body` assigns `name`, or a field or an element of it, or takes its address
        let writes = |body: &str, name: &str| {
            body.match_indices(name).any(|(at, _)| {
                let (head, mut rest) = (&body[..at], &body[at + name.len()..]);
                if head.ends_with(word) || rest.starts_with(word) || head.trim_end().ends_with('.') {
                    return false; // part of a longer name, or a field of something else
                }
                if head.trim_end().ends_with('&') && !head.trim_end().ends_with("&&") {
                    return true;
                }
                loop {
                    rest = rest.trim_start();
                    if let Some(field) = rest.strip_prefix('.') {
                        rest = field.trim_start_matches(word);
                    } else if rest.starts_with('[') {
                        let mut depth = 0;
                        let close = rest.char_indices().find(|&(_, c)| {
                            depth += (c == '[') as i32 - (c == ']') as i32;
                            depth == 0
                        });
                        match close {
                            Some((i, _)) => rest = &rest[i + 1..],
                            None => return true,
                        }
                    } else {
                        break;
                    }
                }
                let ops = ["++", "--", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", ">>=", "<<="];
                ops.iter().any(|op| rest.starts_with(op)) || (rest.starts_with('=') && !rest.starts_with("=="))
            })
        };
        let mut at = 0;
        for w in code.split(|c: char| !word(c)) {
            let end = at + w.len();
            if w == "loop" || w == "while" {
                return Err(format!("a `{w}` statement"));
            }
            if w == "for" {
                let rest = code[end..].trim_start();
                let mut depth = 0;
                let close = rest.char_indices().find(|&(_, c)| {
                    depth += (c == '(') as i32 - (c == ')') as i32;
                    depth == 0
                });
                let close = match close {
                    Some((i, _)) if rest.starts_with('(') => i,
                    _ => return Err("a `for` without a header".into()),
                };
                let head = &rest[1..close];
                let block = rest[close + 1..].trim_start();
                let mut depth = 0;
                let close = block.char_indices().find(|&(_, c)| {
                    depth += (c == '{') as i32 - (c == '}') as i32;
                    depth == 0
                });
                let body = match close {
                    Some((i, _)) if block.starts_with('{') => &block[..i],
                    _ => return Err(format!("`for ({head})` without a block")),
                };
                let part: Vec<&str> = head.split(';').map(str::trim).collect();
                let &[init, cond, step] = part.as_slice() else { return Err(format!("`for ({head})`")) };
                let v = init.strip_prefix("var ").unwrap_or("").split(|c: char| !word(c)).next().unwrap();
                let tail = |s: &str, lead: String| s.strip_prefix(lead.as_str()).map(|r| r.trim().to_string());
                let k = tail(step, format!("{v} +=")).or_else(|| tail(step, format!("{v} = {v} +")));
                let up = step == format!("{v}++") || k.as_deref().is_some_and(constant);
                let shift = tail(step, format!("{v} >>=")).or_else(|| tail(step, format!("{v} = {v} >>")));
                let down = shift.as_deref().is_some_and(constant);
                let le = tail(cond, format!("{v} <="));
                let lt = if le.is_some() { None } else { tail(cond, format!("{v} <")) };
                let ends = (up && (lt.as_deref().is_some_and(arithmetic) || le.as_deref().is_some_and(constant)))
                    || (down && (cond == format!("{v} > 0u") || cond == format!("{v} > 0")));
                let bound = lt.or(le).unwrap_or_default();
                let names = bound.split(|c: char| !word(c)).filter(|n| n.starts_with(|c: char| !c.is_ascii_digit()));
                if v.is_empty() || !ends || std::iter::once(v).chain(names).any(|n| !n.is_empty() && writes(body, n)) {
                    return Err(format!("`for ({head})`"));
                }
            }
            at = end + code[end..].chars().next().map_or(0, char::len_utf8);
        }
        Ok(())
    }

    #[test]
    fn the_loop_form_check_tells_counted_loops_from_the_rest() {
        for ok in [
            "for (var i = 0u; i < n; i++) { x[i] = n; }",
            "for (var kt: u32 = sg * half; kt < min(count, (sg + 1u) * half); kt = kt + 1u) { acc += w[kt]; }",
            "for (var e: u32 = lid.x; e < KS * AW; e = e + TX * TY) {}",
            "for (var i = li; i < n; i += 256u) {}",
            "for (var dy = -1; dy <= 1; dy++) { if (dy == 0) { continue; } }",
            "for (var dx = -REACH; dx <= REACH; dx++) {}",
            "for (var off = 128u; off > 0u; off >>= 1u) {}",
            "for (var s = 4u; s > 0u; s = s >> 1u) {}",
            "// loop { }\nlet looped = 1;",
        ] {
            assert_eq!(counted_loops_only(ok), Ok(()), "{ok}");
        }
        for bad in [
            "loop { if (done) { break; } }",
            "while (x < 3) { x++; }",
            "for (var s = 1u; s <= p.reach; s++) {}",
            "for (var i = 0u; i < n; i += step) {}",
            "for (var i = n; i >= 0u; i--) {}",
            "for (var dy = -1; dy <= 1 && open; dy++) {}",
            "for (var i = 0u; i < n || more; i++) {}",
            "for (var i = 0u; i < n; i++) { i = 0u; }",
            "for (var i = 0u; i < n; i++) { if (grow) { n += 1u; } }",
            "for (var i = 0u; i < p.n; i++) { p.n = i + 2u; }",
            "for (var i = 0u; i < n; i++) { bump(&n); }",
        ] {
            assert!(counted_loops_only(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_kernel_keeps_its_loop_guard_unless_its_loops_are_counted() {
        let kernels = super::KERNELS.iter().chain(crate::gmhs::PIPES.iter().map(|(k, _, _)| k));
        let mut wrong = Vec::new();
        for name in kernels.chain(crate::hdr::KERNELS) {
            let (src, _) = super::kernel_source(name).unwrap();
            match (counted_loops_only(&src), super::LOOPS_NEED_THE_GUARD.contains(name)) {
                (Err(e), false) => wrong.push(format!("{name} needs the loop guard: {e}")),
                (Ok(()), true) => wrong.push(format!("{name} has counted loops only and is on the list")),
                _ => {}
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        for k in super::LOOPS_NEED_THE_GUARD.iter().chain(super::BITS_NEED_THE_GUARD) {
            assert_eq!(super::kernel_name(k), Some(*k));
        }
        assert!(super::BITS_NEED_THE_GUARD.iter().all(|k| !super::LOOPS_NEED_THE_GUARD.contains(k)));
    }

    #[test]
    fn a_kernel_spared_the_zero_fill_is_a_kernel_with_workgroup_memory() {
        for k in super::FILLS_ITS_WORKGROUP_MEMORY {
            assert_eq!(super::kernel_name(k), Some(*k));
            let (src, _) = super::kernel_source(k).unwrap();
            assert!(src.contains("var<workgroup>"), "{k} has no workgroup memory");
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn every_kernel_validates_in_the_precisions_it_runs_in() {
        use wgpu::naga::front::wgsl::{Frontend, Options};
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};
        let kernels = super::KERNELS.iter().chain(crate::gmhs::PIPES.iter().map(|(k, _, _)| k));
        let mut failed = Vec::new();
        for name in kernels.chain(crate::hdr::KERNELS) {
            let (src, ep) = super::kernel_source(name).unwrap();
            // tensor cores need the f16 path (`caps_of`)
            let coop = src.contains("enable wgpu_cooperative_matrix;");
            for f32 in [false, true].into_iter().filter(|&f32| !(f32 && coop)) {
                let src = if f32 { super::shader_f32(&src) } else { src.clone() };
                let mut caps = Capabilities::SHADER_FLOAT16_IN_FLOAT32;
                caps.set(Capabilities::SHADER_FLOAT16, !f32);
                caps.set(Capabilities::COOPERATIVE_MATRIX, coop);
                let mut options = Options::new();
                options.capabilities = caps;
                let module = Frontend::new_with_options(options).parse(&src).map_err(|e| e.emit_to_string(&src));
                let checked = module.and_then(|m| {
                    Validator::new(ValidationFlags::all(), caps).validate(&m).map_err(|e| e.emit_to_string(&src))?;
                    Ok(m.entry_points.iter().any(|e| e.name == ep))
                });
                match checked {
                    Ok(true) => {}
                    Ok(false) => failed.push(format!("{name} (f32 {f32}): no entry point {ep}")),
                    Err(e) => failed.push(format!("{name} (f32 {f32}): {e}")),
                }
            }
        }
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }

    // the patch kernels stay within WebGPU's default 16 KiB of workgroup memory, in both precisions
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn patch_kernels_fit_in_workgroup_memory() {
        use wgpu::naga;
        for k in ["tconvp", "tconvps2", "tconvp8", "tconvp8s2", "tconvp32", "tconvp32s2"] {
            let (src, _) = super::kernel_source(k).unwrap();
            for src in [src.clone(), super::shader_f32(&src)] {
                let m =
                    naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{k}: {}", e.emit_to_string(&src)));
                let shared: u32 = m
                    .global_variables
                    .iter()
                    .filter(|(_, g)| g.space == naga::AddressSpace::WorkGroup)
                    .map(|(_, g)| m.types[g.ty].inner.size(m.to_ctx()))
                    .sum();
                assert!(shared <= 16384, "{k}: {shared} bytes of workgroup memory");
            }
        }
    }
}
