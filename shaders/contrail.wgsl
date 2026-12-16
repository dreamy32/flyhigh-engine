enable f16;
// FH_Contrail: where on its path a point is at phase t when it moves with the acceleration seen across the previous
// pair, not on the straight A->B segment. The pair's motion is anchored at the middle of A and B, so at t = 0.5 its
// 1/8 grid is the output grid. save, run before the pair writes its motion: the last pair's motion becomes this
// pair's previous one (element 4n: 1 when this pair's A is the last pair's B, else 0). tau: the plane of path
// positions from the curvature k (at plane c0, times scale), boxed 3 x 3, times gain.
struct Par { h: u32, w: u32, c0: u32, valid: u32, scale: f32, thr: f32, t: f32, gain: f32 };
@group(0) @binding(0) var<storage, read> src: array<f16>;
@group(0) @binding(1) var<storage, read_write> dst: array<f16>;
@group(0) @binding(2) var<uniform> pp: Par;

@compute @workgroup_size(8, 8, 1)
fn save(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = pp.h * pp.w;
    if (gid.x == 0u && gid.y == 0u) { dst[4u * n] = f16(f32(pp.valid)); }
    if (pp.valid == 0u || gid.x >= pp.w || gid.y >= pp.h) { return; }
    let i = gid.y * pp.w + gid.x;
    for (var c = 0u; c < 4u; c++) {
        dst[c * n + i] = f16(f32(src[(pp.c0 + c) * n + i]) * pp.scale);
    }
}

@compute @workgroup_size(8, 8, 1)
fn tau(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pp.w || gid.y >= pp.h) { return; }
    var s = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let x = u32(clamp(i32(gid.x) + dx, 0, i32(pp.w) - 1));
            let y = u32(clamp(i32(gid.y) + dy, 0, i32(pp.h) - 1));
            s += f32(src[pp.c0 * pp.h * pp.w + y * pp.w + x]) * pp.scale;
        }
    }
    let t = pp.t;
    let p = clamp(t + (t * t - t) * 0.5 * pp.gain * s / 9.0, t - 0.3, t + 0.3);
    dst[gid.y * pp.w + gid.x] = f16(clamp(p, 0.02, 0.98));
}
