enable f16;
// The frame's network-size picture and the two levels the pair stage reads of it, in one pass: tex_down_sep.wgsl's
// picture, then interp.wgsl's antialiased half and quarter of it, with the picture only in workgroup memory. The two
// steps of the kernels before cost a 12 MB tensor at 1920 x 1056, written once and read twice. Each stage does what the
// kernel it replaces does, in the same order, on the same f16-rounded values, so the two levels are the same bits.
struct P {
    w: u32, h: u32,       // the texture
    iw: u32, ih: u32,     // the frame padded to 32: the scale of the picture is this over (ow, oh)
    ow: u32, oh: u32,     // the picture
    hw: u32, hh: u32,     // the half level
    qw: u32, qh: u32,     // the quarter level
    _a: u32, _b: u32,
};
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> half_out: array<f16>;
@group(0) @binding(2) var<storage, read_write> quarter_out: array<f16>;
@group(0) @binding(3) var<uniform> p: P;

const TQ: u32 = 4u;            // quarter outputs a workgroup makes per side; the half level takes twice that
const FW: u32 = 20u;           // 4 * TQ + 4: the picture's pixels per side that a quarter window of the tile reaches
const FP: u32 = 400u;          // FW * FW
const MAX_ROWS: u32 = 34u;     // the host takes the unfused kernels where the tile needs more source rows
const TH: u32 = 8u;            // tex_down_sep.wgsl's tile height: its row bounds clip a pixel's rows, so they do here
// the picture's pixels of the tile, by plane (b, g, r like tex_down_sep.wgsl's output), and the rows filtered across
var<workgroup> fp: array<f16, 1200>;
var<workgroup> across: array<vec4<f32>, MAX_ROWS * FW>;

fn span(o: u32, scale: f32, fs: f32, n: u32) -> vec3<f32> {
    let c = (f32(o) + 0.5) * scale;
    return vec3<f32>(f32(max(0, i32(floor(c - fs + 0.5)))), f32(min(i32(n), i32(floor(c + fs + 0.5)))), c);
}

// interp.wgsl with aa = 1 on the picture: output (ox, oy) of an (ow x oh) level, the picture's pixel (fx0, fy0) at fp[0]
fn level(ox: u32, oy: u32, ow: u32, oh: u32, fx0: i32, fy0: i32) -> vec3<f32> {
    let sh = f32(p.oh) / f32(oh);
    let sw = f32(p.ow) / f32(ow);
    let fsh = max(sh, 1.0); let fsw = max(sw, 1.0);
    let cy = (f32(oy) + 0.5) * sh; let cx = (f32(ox) + 0.5) * sw;
    let ymin = max(0, i32(floor(cy - fsh + 0.5))); let ymax = min(i32(p.oh), i32(floor(cy + fsh + 0.5)));
    let xmin = max(0, i32(floor(cx - fsw + 0.5))); let xmax = min(i32(p.ow), i32(floor(cx + fsw + 0.5)));
    var acc0: f32 = 0.0; var acc1: f32 = 0.0; var acc2: f32 = 0.0; var norm: f32 = 0.0;
    for (var y: i32 = ymin; y < ymax; y = y + 1) {
        let wy = max(0.0, 1.0 - abs((f32(y) + 0.5 - cy) / fsh));
        for (var x: i32 = xmin; x < xmax; x = x + 1) {
            let wx = max(0.0, 1.0 - abs((f32(x) + 0.5 - cx) / fsw));
            let w = wx * wy;
            let o = u32(y - fy0) * FW + u32(x - fx0);
            acc0 = acc0 + f32(fp[o]) * w; acc1 = acc1 + f32(fp[FP + o]) * w; acc2 = acc2 + f32(fp[2u * FP + o]) * w;
            norm = norm + w;
        }
    }
    return vec3<f32>(acc0, acc1, acc2) / norm;
}

// level() with the weights of a row of the window made once, not at every tap, and the taps in fixed loops: the same
// sums in the same order. A window wider than the loops (not the half and quarter of a picture) goes to level().
fn level_h(ox: u32, oy: u32, fx0: i32, fy0: i32) -> vec3<f32> {
    let sh = f32(p.oh) / f32(p.hh);
    let sw = f32(p.ow) / f32(p.hw);
    let fsh = max(sh, 1.0); let fsw = max(sw, 1.0);
    let cy = (f32(oy) + 0.5) * sh; let cx = (f32(ox) + 0.5) * sw;
    let ymin = max(0, i32(floor(cy - fsh + 0.5))); let ymax = min(i32(p.oh), i32(floor(cy + fsh + 0.5)));
    let xmin = max(0, i32(floor(cx - fsw + 0.5))); let xmax = min(i32(p.ow), i32(floor(cx + fsw + 0.5)));
    if (ymax - ymin > 4 || xmax - xmin > 4) { return level(ox, oy, p.hw, p.hh, fx0, fy0); }
    var wxs = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    for (var k = 0; k < 4; k++) {
        if (xmin + k < xmax) { wxs[k] = max(0.0, 1.0 - abs((f32(xmin + k) + 0.5 - cx) / fsw)); }
    }
    var acc0: f32 = 0.0; var acc1: f32 = 0.0; var acc2: f32 = 0.0; var norm: f32 = 0.0;
    let o0 = u32(max(ymin - fy0, 0)) * FW + u32(max(xmin - fx0, 0));
    for (var j = 0; j < 4; j++) {
        if (ymin + j < ymax) {
            let wy = max(0.0, 1.0 - abs((f32(ymin + j) + 0.5 - cy) / fsh));
            for (var k = 0; k < 4; k++) {
                if (xmin + k < xmax) {
                    let w = wxs[k] * wy;
                    let o = o0 + u32(j) * FW + u32(k);
                    acc0 = acc0 + f32(fp[o]) * w; acc1 = acc1 + f32(fp[FP + o]) * w; acc2 = acc2 + f32(fp[2u * FP + o]) * w;
                    norm = norm + w;
                }
            }
        }
    }
    return vec3<f32>(acc0, acc1, acc2) / norm;
}

// one plane of the quarter level: level_h() with 8 taps and a plane of the picture
fn level_q(c: u32, ox: u32, oy: u32, fx0: i32, fy0: i32) -> f32 {
    let sh = f32(p.oh) / f32(p.qh);
    let sw = f32(p.ow) / f32(p.qw);
    let fsh = max(sh, 1.0); let fsw = max(sw, 1.0);
    let cy = (f32(oy) + 0.5) * sh; let cx = (f32(ox) + 0.5) * sw;
    let ymin = max(0, i32(floor(cy - fsh + 0.5))); let ymax = min(i32(p.oh), i32(floor(cy + fsh + 0.5)));
    let xmin = max(0, i32(floor(cx - fsw + 0.5))); let xmax = min(i32(p.ow), i32(floor(cx + fsw + 0.5)));
    if (ymax - ymin > 8 || xmax - xmin > 8) {
        let v = level(ox, oy, p.qw, p.qh, fx0, fy0);
        return select(select(v.z, v.y, c == 1u), v.x, c == 0u);
    }
    var wxs = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (var k = 0; k < 8; k++) {
        if (xmin + k < xmax) { wxs[k] = max(0.0, 1.0 - abs((f32(xmin + k) + 0.5 - cx) / fsw)); }
    }
    var acc: f32 = 0.0; var norm: f32 = 0.0;
    let o0 = c * FP + u32(max(ymin - fy0, 0)) * FW + u32(max(xmin - fx0, 0));
    for (var j = 0; j < 8; j++) {
        if (ymin + j < ymax) {
            let wy = max(0.0, 1.0 - abs((f32(ymin + j) + 0.5 - cy) / fsh));
            for (var k = 0; k < 8; k++) {
                if (xmin + k < xmax) {
                    let w = wxs[k] * wy;
                    acc = acc + f32(fp[o0 + u32(j) * FW + u32(k)]) * w;
                    norm = norm + w;
                }
            }
        }
    }
    return acc / norm;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    let sh = f32(p.ih) / f32(p.oh); let sw = f32(p.iw) / f32(p.ow);
    let fsh = max(sh, 1.0); let fsw = max(sw, 1.0);
    // the picture's pixels the tile's quarter windows reach (8 per output, 2 before and 2 after the tile's four)
    let fx0 = i32(wid.x * TQ) * 4 - 2; let fy0 = i32(wid.y * TQ) * 4 - 2;
    let first = max(fy0, 0); let last = min(fy0 + i32(FW) - 1, i32(p.oh) - 1);
    // the source rows those pixels filter, one more at each end than any of them reaches
    let y_lo = max(0, i32(span(u32(first), sh, fsh, p.ih).x) - 1);
    let y_hi = min(i32(p.ih), i32(span(u32(last), sh, fsh, p.ih).y) + 1);
    let rows = u32(y_hi - y_lo);
    for (var e = li; e < rows * FW; e += 64u) {
        let r = e / FW; let fx = fx0 + i32(e % FW);
        if (fx < 0 || fx >= i32(p.ow)) { continue; }
        let sx = span(u32(fx), sw, fsw, p.iw);
        let ty = min(y_lo + i32(r), i32(p.h) - 1);
        let x0 = i32(sx.x); let x1 = i32(sx.y);
        // the first three taps' loads do not wait on one another; the sums go in the order of the kernel before
        var v0 = vec3<f32>(0.0); var v1 = vec3<f32>(0.0); var v2 = vec3<f32>(0.0);
        if (x0 < x1) { v0 = textureLoad(src, vec2<i32>(min(x0, i32(p.w) - 1), ty), 0).rgb; }
        if (x0 + 1 < x1) { v1 = textureLoad(src, vec2<i32>(min(x0 + 1, i32(p.w) - 1), ty), 0).rgb; }
        if (x0 + 2 < x1) { v2 = textureLoad(src, vec2<i32>(min(x0 + 2, i32(p.w) - 1), ty), 0).rgb; }
        var acc = vec3<f32>(0.0); var norm = 0.0;
        if (x0 < x1) { let wx = max(0.0, 1.0 - abs((f32(x0) + 0.5 - sx.z) / fsw)); acc += v0 * wx; norm += wx; }
        if (x0 + 1 < x1) { let wx = max(0.0, 1.0 - abs((f32(x0 + 1) + 0.5 - sx.z) / fsw)); acc += v1 * wx; norm += wx; }
        if (x0 + 2 < x1) { let wx = max(0.0, 1.0 - abs((f32(x0 + 2) + 0.5 - sx.z) / fsw)); acc += v2 * wx; norm += wx; }
        for (var x = x0 + 3; x < x1; x++) {
            let wx = max(0.0, 1.0 - abs((f32(x) + 0.5 - sx.z) / fsw));
            acc += textureLoad(src, vec2<i32>(min(x, i32(p.w) - 1), ty), 0).rgb * wx; norm += wx;
        }
        across[e] = vec4<f32>(acc, norm);
    }
    workgroupBarrier();
    for (var e = li; e < FP; e += 64u) {
        let fy = fy0 + i32(e / FW); let fx = fx0 + i32(e % FW);
        if (fy < 0 || fy >= i32(p.oh) || fx < 0 || fx >= i32(p.ow)) { continue; }
        let sy = span(u32(fy), sh, fsh, p.ih);
        // the bounds of the 8-row tile tex_down_sep.wgsl makes this pixel in
        let t0 = u32(fy) / TH * TH;
        let t_lo = i32(span(t0, sh, fsh, p.ih).x);
        let t_hi = i32(span(min(t0 + TH - 1u, p.oh - 1u), sh, fsh, p.ih).y);
        var acc = vec3<f32>(0.0); var norm = 0.0;
        for (var y = max(max(i32(sy.x), t_lo), y_lo); y < min(min(i32(sy.y), t_hi), y_hi); y++) {
            let wy = max(0.0, 1.0 - abs((f32(y) + 0.5 - sy.z) / fsh));
            let a = across[u32(y - y_lo) * FW + u32(fx - fx0)];
            acc += a.rgb * wy; norm += a.w * wy;
        }
        let v = acc / norm;
        let o = u32(fy - fy0) * FW + u32(fx - fx0);
        fp[o] = f16(v.b); fp[FP + o] = f16(v.g); fp[2u * FP + o] = f16(v.r);
    }
    workgroupBarrier();
    let hx = wid.x * 8u + lid.x; let hy = wid.y * 8u + lid.y;
    if (hx < p.hw && hy < p.hh) {
        let v = level_h(hx, hy, fx0, fy0);
        let plane = p.hh * p.hw; let o = hy * p.hw + hx;
        half_out[o] = f16(v.x); half_out[plane + o] = f16(v.y); half_out[2u * plane + o] = f16(v.z);
    }
    if (li < 3u * TQ * TQ) {
        let c = li / (TQ * TQ); let q = li % (TQ * TQ);
        let qx = wid.x * TQ + q % TQ; let qy = wid.y * TQ + q / TQ;
        if (qx < p.qw && qy < p.qh) {
            quarter_out[c * p.qh * p.qw + qy * p.qw + qx] = f16(level_q(c, qx, qy, fx0, fy0));
        }
    }
}
