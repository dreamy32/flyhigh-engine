enable f16;
enable wgpu_cooperative_matrix;
// `staged_mx` with the patch copied by matrix loads and stores at any width whose channel plane is a multiple of 8
// pixels (16 B, the alignment of a coop pointer and stride, VUID-RuntimeSpirv-OpCooperativeMatrixLoadKHR-08986).
// Patch row py is 32 px wide and holds patch pixel 0 (x = ox0 - 1) at d(py) = (y * w + ox0 - 1) mod 8, so that per
// 16-channel chunk the row is two aligned 16-px windows of the planar input, each one column-major coopLoad (stride =
// plane) and one row-major coopStoreT (stride 16); the border columns come with them, and every A tile still starts
// on a 32-B boundary with a 32-B row stride. A window may run into the previous or next row, or the neighbouring
// channel: what lands outside the frame is zeroed after the stores. Element by element: rows outside the frame (zeros),
// a row whose windows would leave the tensor (the first and last element), a partial last chunk (cin % 16) and planes
// not a multiple of 8. naga's uniformity analysis takes any load of a function variable (a loop counter, the result
// of `&&`) for non-uniform, so lane 0 writes the chunk's choices to workgroup memory and every lane reads them back
// with workgroupUniformLoad, and the six rows are unrolled. 32 invocations; every coop op is issued by the whole
// workgroup with workgroup-uniform operands, so the output does not depend on how the driver forms subgroups.
// Any width and height: the patch is zero outside the input and the epilogue masks outputs outside the frame.
// p.mode (the ksplit slot): microbench ablation mask, 1 = skip the patch copy, 2 = A and B from one fixed place,
// 4 = skip the multiplies; 0 = the real kernel
struct P { cin: u32, h: u32, w: u32, hout: u32, wout: u32, stride: u32, pad: u32, k: u32, kp: u32, n: u32, np: u32, m: u32, cinp: u32, mode: u32, residual: u32, _pad0: u32 };
@group(0) @binding(0) var<storage, read> inp: array<f16>;     // [cin][h][w]
@group(0) @binding(1) var<storage, read> Bw: array<f16>;      // [9 * cinp][np], kcol = tap * cinp + ci (buildb_tap)
@group(0) @binding(2) var<storage, read> zero: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f16>;
@group(0) @binding(4) var<storage, read> slope: array<f16>;
@group(0) @binding(5) var<storage, read_write> outp: array<f16>;
@group(0) @binding(6) var<uniform> p: P;

const WG: u32 = 32u;      // invocations
const RW: u32 = 32u;      // pixels per patch row: two aligned 16-px windows
var<workgroup> tA: array<f16, 3072>;   // [py 6][32 px][16 channels], patch pixel px of row py at d(py) + px
var<workgroup> tC: array<f32, 1024>;   // one output row: 4 accumulators, column-major 16 x 16
var<workgroup> wflag: u32;              // the chunk's copy choices (see the copy)

fn dof(dp: u32, row: u32) -> u32 {
    return (dp >> (3u * row)) & 7u;
}

fn a_at(row: u32, ky: u32, kx: u32, dp: u32, fixed: bool) -> u32 {
    let r = row + ky;
    return select((r * RW + dof(dp, r) + kx) * 16u, 0u, fixed);
}

// patch row py element by element (zeros outside the frame): lane -> (pixel, 8-channel half)
fn row_el(py: u32, inframe: bool, li: u32, ox0: u32, oy0: u32, ci0: u32, plane: u32, d: u32) {
    let y = i32(oy0 + py) - 1;
    // 36 elements on 32 lanes: two trips in every lane, the second one empty in lanes 4 to 31, so that the lanes do
    // not leave the loop at different times ahead of the matrix ops that follow with no barrier
    for (var j: u32 = 0u; j < 2u; j = j + 1u) {
        let it = li + j * WG;
        if (it >= 36u) { continue; }
        let hf = it / 18u; let px = it - hf * 18u;
        let x = i32(ox0 + px) - 1;
        let inb = inframe && x >= 0 && x < i32(p.w);
        let src = select(0u, u32(y) * p.w + u32(x), inb);
        let cb = ci0 + hf * 8u;
        let dst = (py * RW + d + px) * 16u + hf * 8u;
        for (var c: u32 = 0u; c < 8u; c = c + 1u) {
            var v: f16 = f16(0.0);
            if (inb && cb + c < p.cin) { v = inp[(cb + c) * plane + src]; }
            tA[dst + c] = v;
        }
    }
}

// the whole patch element by element: lane -> (pixel, 8-channel half), consecutive lanes on consecutive x
fn tile_el(fl: u32, li: u32, ox0: u32, oy0: u32, ci0: u32, plane: u32, dp: u32) {
    for (var it: u32 = li; it < 216u; it = it + WG) {
        let hf = it / 108u; let pix = it - hf * 108u;
        let py = pix / 18u; let px = pix - py * 18u;
        let y = i32(oy0 + py) - 1; let x = i32(ox0 + px) - 1;
        let inb = (fl & (1u << py)) != 0u && x >= 0 && x < i32(p.w);
        let src = select(0u, u32(y) * p.w + u32(x), inb);
        let cb = ci0 + hf * 8u;
        let dst = (py * RW + dof(dp, py) + px) * 16u + hf * 8u;
        for (var c: u32 = 0u; c < 8u; c = c + 1u) {
            var v: f16 = f16(0.0);
            if (inb && cb + c < p.cin) { v = inp[(cb + c) * plane + src]; }
            tA[dst + c] = v;
        }
    }
}

// after the matrix stores: zero the patch pixels outside the frame (px 0 when ox0 == 0, px >= w + 1 - ox0) in the
// rows the matrix copy wrote
fn zero_cols(fl: u32, li: u32, ox0: u32, dp: u32) {
    let nl = select(0u, 1u, ox0 == 0u);
    let pr = min(p.w + 1u - ox0, 18u);
    let nz = nl + 18u - pr;
    for (var e: u32 = li; e < 96u * nz; e = e + WG) {
        let c = e % 16u; let k = e / 16u; let py = k / nz; let j = k - py * nz;
        let px = select(pr + j - nl, 0u, j < nl);
        if ((fl & (256u << py)) != 0u) { tA[(py * RW + dof(dp, py) + px) * 16u + c] = f16(0.0); }
    }
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let ox0 = wid.x * 16u;
    let oy0 = wid.y * 4u;
    let n0 = wid.z * 64u;
    let skip_g = (p.mode & 1u) != 0u;
    let fixed = (p.mode & 2u) != 0u;
    let skip_m = (p.mode & 4u) != 0u;
    let plane = p.h * p.w;
    let pz = &zero[0];
    var c00 = coopLoad<coop_mat16x16<f32, C>>(pz); var c01 = coopLoad<coop_mat16x16<f32, C>>(pz);
    var c02 = coopLoad<coop_mat16x16<f32, C>>(pz); var c03 = coopLoad<coop_mat16x16<f32, C>>(pz);
    var c10 = coopLoad<coop_mat16x16<f32, C>>(pz); var c11 = coopLoad<coop_mat16x16<f32, C>>(pz);
    var c12 = coopLoad<coop_mat16x16<f32, C>>(pz); var c13 = coopLoad<coop_mat16x16<f32, C>>(pz);
    var c20 = coopLoad<coop_mat16x16<f32, C>>(pz); var c21 = coopLoad<coop_mat16x16<f32, C>>(pz);
    var c22 = coopLoad<coop_mat16x16<f32, C>>(pz); var c23 = coopLoad<coop_mat16x16<f32, C>>(pz);
    var c30 = coopLoad<coop_mat16x16<f32, C>>(pz); var c31 = coopLoad<coop_mat16x16<f32, C>>(pz);
    var c32 = coopLoad<coop_mat16x16<f32, C>>(pz); var c33 = coopLoad<coop_mat16x16<f32, C>>(pz);
    // d(py) for the six rows, 3 bits each (rows outside the frame take row 0's)
    var dp: u32 = 0u;
    for (var py: u32 = 0u; py < 6u; py = py + 1u) {
        let y = max(oy0 + py, 1u) - 1u;
        dp = dp | (((y * p.w + ox0 + 7u) % 8u) << (3u * py));
    }
    let nchunk = p.cinp / 16u;
    for (var ck: u32 = 0u; ck < nchunk; ck = ck + 1u) {
        let ci0 = ck * 16u;
        // the chunk's choices: bit 6 = matrix copy, bit 7 = columns outside the frame to zero after it, bit py = patch
        // row py inside the frame, bit 8 + py = row py by matrix ops (its two windows inside the tensor: a window
        // starting before its channel plane reads the previous channel, one ending after it the next)
        if (li == 0u) {
            var f: u32 = 0u;
            let mxc = !skip_g && (plane % 8u) == 0u && ci0 + 16u <= p.cin;
            if (mxc) { f = 64u; }
            if (mxc && (ox0 == 0u || ox0 + 17u > p.w)) { f = f | 128u; }
            for (var py: u32 = 0u; py < 6u; py = py + 1u) {
                let y = i32(oy0 + py) - 1;
                if (y >= 0 && y < i32(p.h)) {
                    f = f | (1u << py);
                    let s = y * i32(p.w) + i32(ox0) - 1 - i32(dof(dp, py));
                    if (mxc && (s >= 0 || ci0 > 0u) && (s + 32 <= i32(plane) || ci0 + 16u < p.cin)) {
                        f = f | (256u << py);
                    }
                }
            }
            wflag = f;
        }
        let fl = workgroupUniformLoad(&wflag);
        if ((fl & 64u) != 0u) {
            if ((fl & 256u) != 0u) {
                let s0 = ci0 * plane + (oy0 + 0u - 1u) * p.w + ox0 - 1u - dof(dp, 0u);
                let m0a = coopLoad<coop_mat16x16<f16, A>>(&inp[s0], plane);
                let m0b = coopLoad<coop_mat16x16<f16, A>>(&inp[s0 + 16u], plane);
                coopStoreT(m0a, &tA[0u], 16u);
                coopStoreT(m0b, &tA[256u], 16u);
            } else {
                row_el(0u, (fl & 1u) != 0u, li, ox0, oy0, ci0, plane, dof(dp, 0u));
            }
            if ((fl & 512u) != 0u) {
                let s1 = ci0 * plane + (oy0 + 1u - 1u) * p.w + ox0 - 1u - dof(dp, 1u);
                let m1a = coopLoad<coop_mat16x16<f16, A>>(&inp[s1], plane);
                let m1b = coopLoad<coop_mat16x16<f16, A>>(&inp[s1 + 16u], plane);
                coopStoreT(m1a, &tA[512u], 16u);
                coopStoreT(m1b, &tA[768u], 16u);
            } else {
                row_el(1u, (fl & 2u) != 0u, li, ox0, oy0, ci0, plane, dof(dp, 1u));
            }
            if ((fl & 1024u) != 0u) {
                let s2 = ci0 * plane + (oy0 + 2u - 1u) * p.w + ox0 - 1u - dof(dp, 2u);
                let m2a = coopLoad<coop_mat16x16<f16, A>>(&inp[s2], plane);
                let m2b = coopLoad<coop_mat16x16<f16, A>>(&inp[s2 + 16u], plane);
                coopStoreT(m2a, &tA[1024u], 16u);
                coopStoreT(m2b, &tA[1280u], 16u);
            } else {
                row_el(2u, (fl & 4u) != 0u, li, ox0, oy0, ci0, plane, dof(dp, 2u));
            }
            if ((fl & 2048u) != 0u) {
                let s3 = ci0 * plane + (oy0 + 3u - 1u) * p.w + ox0 - 1u - dof(dp, 3u);
                let m3a = coopLoad<coop_mat16x16<f16, A>>(&inp[s3], plane);
                let m3b = coopLoad<coop_mat16x16<f16, A>>(&inp[s3 + 16u], plane);
                coopStoreT(m3a, &tA[1536u], 16u);
                coopStoreT(m3b, &tA[1792u], 16u);
            } else {
                row_el(3u, (fl & 8u) != 0u, li, ox0, oy0, ci0, plane, dof(dp, 3u));
            }
            if ((fl & 4096u) != 0u) {
                let s4 = ci0 * plane + (oy0 + 4u - 1u) * p.w + ox0 - 1u - dof(dp, 4u);
                let m4a = coopLoad<coop_mat16x16<f16, A>>(&inp[s4], plane);
                let m4b = coopLoad<coop_mat16x16<f16, A>>(&inp[s4 + 16u], plane);
                coopStoreT(m4a, &tA[2048u], 16u);
                coopStoreT(m4b, &tA[2304u], 16u);
            } else {
                row_el(4u, (fl & 16u) != 0u, li, ox0, oy0, ci0, plane, dof(dp, 4u));
            }
            if ((fl & 8192u) != 0u) {
                let s5 = ci0 * plane + (oy0 + 5u - 1u) * p.w + ox0 - 1u - dof(dp, 5u);
                let m5a = coopLoad<coop_mat16x16<f16, A>>(&inp[s5], plane);
                let m5b = coopLoad<coop_mat16x16<f16, A>>(&inp[s5 + 16u], plane);
                coopStoreT(m5a, &tA[2560u], 16u);
                coopStoreT(m5b, &tA[2816u], 16u);
            } else {
                row_el(5u, (fl & 32u) != 0u, li, ox0, oy0, ci0, plane, dof(dp, 5u));
            }
            if ((fl & 128u) != 0u) {
                workgroupBarrier();
                zero_cols(fl, li, ox0, dp);
            }
        } else if (!skip_g) {
            tile_el(fl, li, ox0, oy0, ci0, plane, dp);
        }
        workgroupBarrier();
        if (!skip_m) {
            for (var t: u32 = 0u; t < 9u; t = t + 1u) {
                let ky = t / 3u; let kx = t - ky * 3u;
                let kb = select((t * p.cinp + ci0) * p.np + n0, n0, fixed);
                let b0 = coopLoadT<coop_mat16x16<f16, B>>(&Bw[kb], p.np);
                let b1 = coopLoadT<coop_mat16x16<f16, B>>(&Bw[kb + 16u], p.np);
                let b2 = coopLoadT<coop_mat16x16<f16, B>>(&Bw[kb + 32u], p.np);
                let b3 = coopLoadT<coop_mat16x16<f16, B>>(&Bw[kb + 48u], p.np);
                let a0 = coopLoadT<coop_mat16x16<f16, A>>(&tA[a_at(0u, ky, kx, dp, fixed)], 16u);
                c00 = coopMultiplyAdd(a0, b0, c00); c01 = coopMultiplyAdd(a0, b1, c01);
                c02 = coopMultiplyAdd(a0, b2, c02); c03 = coopMultiplyAdd(a0, b3, c03);
                let a1 = coopLoadT<coop_mat16x16<f16, A>>(&tA[a_at(1u, ky, kx, dp, fixed)], 16u);
                c10 = coopMultiplyAdd(a1, b0, c10); c11 = coopMultiplyAdd(a1, b1, c11);
                c12 = coopMultiplyAdd(a1, b2, c12); c13 = coopMultiplyAdd(a1, b3, c13);
                let a2 = coopLoadT<coop_mat16x16<f16, A>>(&tA[a_at(2u, ky, kx, dp, fixed)], 16u);
                c20 = coopMultiplyAdd(a2, b0, c20); c21 = coopMultiplyAdd(a2, b1, c21);
                c22 = coopMultiplyAdd(a2, b2, c22); c23 = coopMultiplyAdd(a2, b3, c23);
                let a3 = coopLoadT<coop_mat16x16<f16, A>>(&tA[a_at(3u, ky, kx, dp, fixed)], 16u);
                c30 = coopMultiplyAdd(a3, b0, c30); c31 = coopMultiplyAdd(a3, b1, c31);
                c32 = coopMultiplyAdd(a3, b2, c32); c33 = coopMultiplyAdd(a3, b3, c33);
            }
        }
        workgroupBarrier();
    }
    // epilogue, one output row at a time: C[px][ch] column-major in tC (channel columns of 16 px, conflict-free
    // reads), then lane -> pixel stores along x
    coopStore(c00, &tC[0], 16u); coopStore(c01, &tC[256], 16u);
    coopStore(c02, &tC[512], 16u); coopStore(c03, &tC[768], 16u);
    workgroupBarrier();
    store_row(0u, li, ox0, oy0, n0);
    workgroupBarrier();
    coopStore(c10, &tC[0], 16u); coopStore(c11, &tC[256], 16u);
    coopStore(c12, &tC[512], 16u); coopStore(c13, &tC[768], 16u);
    workgroupBarrier();
    store_row(1u, li, ox0, oy0, n0);
    workgroupBarrier();
    coopStore(c20, &tC[0], 16u); coopStore(c21, &tC[256], 16u);
    coopStore(c22, &tC[512], 16u); coopStore(c23, &tC[768], 16u);
    workgroupBarrier();
    store_row(2u, li, ox0, oy0, n0);
    workgroupBarrier();
    coopStore(c30, &tC[0], 16u); coopStore(c31, &tC[256], 16u);
    coopStore(c32, &tC[512], 16u); coopStore(c33, &tC[768], 16u);
    workgroupBarrier();
    store_row(3u, li, ox0, oy0, n0);
}

fn store_row(r: u32, li: u32, ox0: u32, oy0: u32, n0: u32) {
    let oy = oy0 + r;
    for (var e: u32 = li; e < 1024u; e = e + WG) {
        let ch = e / 16u; let i = e - ch * 16u;
        let co = n0 + ch;
        let ox = ox0 + i;
        if (co < p.n && oy < p.hout && ox < p.wout) {
            var val = tC[e] + f32(bias[co]);
            val = select(f32(slope[co]) * val, val, val > 0.0);
            outp[(co * p.hout + oy) * p.wout + ox] = f16(val);
        }
    }
}
