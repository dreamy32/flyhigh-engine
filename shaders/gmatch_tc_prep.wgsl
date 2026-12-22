enable f16;
// The inputs of the tensor-core global match (gmatch_tc.wgsl), one thread a cell of one frame (workgroup y).
// `feats`: both feature maps as 64 rows of `cp` cells each (a multiple of 16; channels after the last and cells after
// the last are zeros), so that every 16x16 tile it loads is whole and 32-byte aligned. `norms`: each cell's norm as f32,
// summed and clamped as gmatch.wgsl does it.
struct Par { c: u32, h: u32, w: u32, x0: u32, s: f32, cp: u32, _c: u32, _d: u32 };
@group(0) @binding(0) var<storage, read> fa: array<f16>;
@group(0) @binding(1) var<storage, read> fb: array<f16>;
@group(0) @binding(2) var<storage, read_write> outp: array<f16>;
@group(0) @binding(3) var<uniform> pp: Par;

fn feat(f: u32, i: u32) -> f16 {
    if (f == 0u) { return fa[i]; }
    return fb[i];
}

@compute @workgroup_size(64)
fn feats(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cells = pp.h * pp.w; let f = gid.y; let n = gid.x;
    if (n >= pp.cp) { return; }
    for (var c = 0u; c < 64u; c++) {
        var v = f16(0.0);
        if (c < pp.c && n < cells) { v = feat(f, c * cells + n); }
        outp[(f * 64u + c) * pp.cp + n] = v;
    }
}

@group(0) @binding(2) var<storage, read_write> nrm: array<f32>;

@compute @workgroup_size(64)
fn norms(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cells = pp.h * pp.w; let f = gid.y; let n = gid.x;
    if (n >= pp.cp) { return; }
    var s2 = 0.0;
    if (n < cells) {
        for (var c = 0u; c < pp.c; c += 4u) {
            let v = vec4<f32>(f32(feat(f, c * cells + n)), f32(feat(f, (c + 1u) * cells + n)), f32(feat(f, (c + 2u) * cells + n)),
                              f32(feat(f, (c + 3u) * cells + n)));
            s2 += dot(v, v);
        }
    }
    nrm[f * pp.cp + n] = max(sqrt(s2), 1e-12);
}
