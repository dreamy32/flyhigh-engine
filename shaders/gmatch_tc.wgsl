enable f16;
enable wgpu_cooperative_matrix;
// FlyHighFG2's global matching (gmatch.wgsl) on tensor cores. The cosine numerators of 16 queries against 16 keys are
// one 16x16 tile of f16 x f16 -> f32 products summed over the 64 channels, on gmatch_tc_prep.wgsl's padded rows (an
// f16 product is exact in f32, so only the order of the sums differs from gmatch.wgsl). The softmax is gmatch.wgsl's:
// a lane takes one query over 8 keys of each tile in key order, and its two lanes are merged at the end.
// Workgroup y = 0: A against B (channels 0, 1 and 4); 1: B against A (2, 3 and 5). One subgroup a workgroup.
struct Par { c: u32, h: u32, w: u32, x0: u32, s: f32, cp: u32, _c: u32, _d: u32 };
@group(0) @binding(0) var<storage, read> feats: array<f16>;
@group(0) @binding(1) var<storage, read> norms: array<f32>;
@group(0) @binding(2) var<storage, read_write> outp: array<f16>;
@group(0) @binding(3) var<uniform> pp: Par;

// the score tile, column-major: key k of the tile, query r at k * 16 + r (a lane's 8 reads hit 16 banks in a row)
var<workgroup> st: array<f32, 256>;
var<workgroup> zs: array<f32, 256>;
var<workgroup> kinv: array<f32, 16>;
var<workgroup> kxy: array<vec2<f32>, 16>;
var<workgroup> other: array<vec4<f32>, 16>;

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let cells = pp.h * pp.w; let cp = pp.cp; let dir = wg.y;
    let n0 = (wg.x + pp.x0) * 16u;
    let r = li % 16u; let hk = li / 16u; let n = n0 + r;
    let qb = dir * 64u * cp; let kb = (1u - dir) * 64u * cp;
    let qnb = dir * cp; let knb = (1u - dir) * cp;
    for (var i = li; i < 256u; i += 32u) { zs[i] = 0.0; }
    workgroupBarrier();
    let zero = coopLoad<coop_mat16x16<f32, C>>(&zs[0]);
    // A: query r, channel c at feats[qb + c * cp + n0 + r], column-major
    let q0 = coopLoad<coop_mat16x16<f16, A>>(&feats[qb + n0], cp);
    let q1 = coopLoad<coop_mat16x16<f16, A>>(&feats[qb + 16u * cp + n0], cp);
    let q2 = coopLoad<coop_mat16x16<f16, A>>(&feats[qb + 32u * cp + n0], cp);
    let q3 = coopLoad<coop_mat16x16<f16, A>>(&feats[qb + 48u * cp + n0], cp);
    let qs = pp.s / norms[qnb + min(n, cp - 1u)];
    var mx = -1e30; var sum = 0.0; var ex = 0.0; var ey = 0.0;
    for (var m0 = 0u; m0 < cells; m0 += 16u) {
        // B: channel c, key k at feats[kb + c * cp + m0 + k], row-major
        var acc = coopMultiplyAdd(q0, coopLoadT<coop_mat16x16<f16, B>>(&feats[kb + m0], cp), zero);
        acc = coopMultiplyAdd(q1, coopLoadT<coop_mat16x16<f16, B>>(&feats[kb + 16u * cp + m0], cp), acc);
        acc = coopMultiplyAdd(q2, coopLoadT<coop_mat16x16<f16, B>>(&feats[kb + 32u * cp + m0], cp), acc);
        acc = coopMultiplyAdd(q3, coopLoadT<coop_mat16x16<f16, B>>(&feats[kb + 48u * cp + m0], cp), acc);
        let tile = acc;
        coopStore(tile, &st[0], 16u);
        if (li < 16u) {
            let m = m0 + li;
            kinv[li] = 1.0 / norms[knb + m];
            kxy[li] = vec2<f32>(f32(m % pp.w), f32(m / pp.w));
        }
        workgroupBarrier();
        if (n < cells) {
            for (var j = 0u; j < 8u; j++) {
                let k = hk * 8u + j;
                if (m0 + k < cells) {
                    let l = st[k * 16u + r] * qs * kinv[k];
                    let xy = kxy[k];
                    let x = xy.x; let y = xy.y;
                    if (l > mx) {
                        let e = exp(mx - l); sum = sum * e + 1.0; ex = ex * e + x; ey = ey * e + y; mx = l;
                    } else {
                        let e = exp(l - mx); sum += e; ex += e * x; ey += e * y;
                    }
                }
            }
        }
        workgroupBarrier();
    }
    if (hk == 1u) { other[r] = vec4<f32>(mx, sum, ex, ey); }
    workgroupBarrier();
    if (hk == 1u || n >= cells) { return; }
    let p = other[r];
    let top = max(mx, p.x);
    let e0 = exp(mx - top); let e1 = exp(p.x - top);
    let s = sum * e0 + p.y * e1; let sx = ex * e0 + p.z * e1; let sy = ey * e0 + p.w * e1;
    let px = f32(n % pp.w); let py = f32(n / pp.w);
    let o = 2u * dir;
    outp[o * cells + n] = f16(sx / s - px);
    outp[(o + 1u) * cells + n] = f16(sy / s - py);
    outp[(4u + dir) * cells + n] = f16(1.0 / s);
}
