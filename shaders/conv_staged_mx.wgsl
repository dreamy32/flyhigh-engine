enable f16;
enable wgpu_cooperative_matrix;
// Stride-1 tensor-core conv with no xshift pass: each workgroup copies its zero-bordered input patch channel-last into
// workgroup memory, 16 channels at a time, and multiplies the 9 taps from there (16 x 4 px x 64 ch).
// The copy is by matrix loads and stores: per 16-channel chunk and in-frame patch row, the 16 interior pixels x 16
// channels are one coopLoad from the planar input (column-major, stride = plane: rows = pixels, columns = channels, as
// fdirect loads A) and one row-major coopStoreT into the channel-last patch (stride 16). The two border columns, rows
// outside the frame, a partial last chunk (cin % 16) and widths not a multiple of 8 (the source would not be 16-byte
// aligned) copy element by element. Every branch around a coop op is workgroup-uniform.
// 32 invocations; every coop op is issued by the whole workgroup with workgroup-uniform operands, so the output does
// not depend on how the driver groups invocations into subgroups.
// Coop alignment (at least 16 B for pointer and stride): the patch keeps 16 f16 (32 B) per pixel, so every A tile,
// whatever its tap, starts on a 32-B boundary with a 32-B row stride; B as the other direct kernels (np % 64 == 0).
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
const PW: u32 = 18u;      // patch width: 16 outputs + 2
const NPIX: u32 = 108u;   // patch pixels: 18 x 6 (4 output rows + 2)
var<workgroup> tA: array<f16, 1728>;   // [py][px][16 channels]
var<workgroup> tC: array<f32, 1024>;   // one output row: 4 accumulators, column-major 16 x 16
var<workgroup> wflag: u32;              // the chunk's copy choices (see the copy)

fn a_at(row: u32, ky: u32, kx: u32, fixed: bool) -> u32 {
    return select(((row + ky) * PW + kx) * 16u, 0u, fixed);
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
    let nchunk = p.cinp / 16u;
    for (var ck: u32 = 0u; ck < nchunk; ck = ck + 1u) {
        let ci0 = ck * 16u;
        // the patch of 16 channels. naga's uniformity analysis takes any load of a function variable (a loop counter,
        // the result of `&&`) for non-uniform, so lane 0 writes the chunk's choices to workgroup memory and every
        // lane reads them back with workgroupUniformLoad: bit 6 = matrix copy, bit py = patch row py inside the frame
        if (li == 0u) {
            var f: u32 = 0u;
            if (!skip_g && (p.w % 8u) == 0u && ox0 + 16u <= p.w && ci0 + 16u <= p.cin) { f = 64u; }
            for (var py: u32 = 0u; py < 6u; py = py + 1u) {
                let y = i32(oy0 + py) - 1;
                if (y >= 0 && y < i32(p.h)) { f = f | (1u << py); }
            }
            wflag = f;
        }
        let fl = workgroupUniformLoad(&wflag);
        let mx = (fl & 64u) != 0u;
        if (mx) {
            if ((fl & 1u) != 0u) {
                let m0 = coopLoad<coop_mat16x16<f16, A>>(&inp[ci0 * plane + (oy0 + 0u - 1u) * p.w + ox0], plane);
                coopStoreT(m0, &tA[16u], 16u);
            } else {
                for (var e: u32 = li; e < 256u; e = e + WG) { tA[16u + e] = f16(0.0); }
            }
            if ((fl & 2u) != 0u) {
                let m1 = coopLoad<coop_mat16x16<f16, A>>(&inp[ci0 * plane + (oy0 + 1u - 1u) * p.w + ox0], plane);
                coopStoreT(m1, &tA[304u], 16u);
            } else {
                for (var e: u32 = li; e < 256u; e = e + WG) { tA[304u + e] = f16(0.0); }
            }
            if ((fl & 4u) != 0u) {
                let m2 = coopLoad<coop_mat16x16<f16, A>>(&inp[ci0 * plane + (oy0 + 2u - 1u) * p.w + ox0], plane);
                coopStoreT(m2, &tA[592u], 16u);
            } else {
                for (var e: u32 = li; e < 256u; e = e + WG) { tA[592u + e] = f16(0.0); }
            }
            if ((fl & 8u) != 0u) {
                let m3 = coopLoad<coop_mat16x16<f16, A>>(&inp[ci0 * plane + (oy0 + 3u - 1u) * p.w + ox0], plane);
                coopStoreT(m3, &tA[880u], 16u);
            } else {
                for (var e: u32 = li; e < 256u; e = e + WG) { tA[880u + e] = f16(0.0); }
            }
            if ((fl & 16u) != 0u) {
                let m4 = coopLoad<coop_mat16x16<f16, A>>(&inp[ci0 * plane + (oy0 + 4u - 1u) * p.w + ox0], plane);
                coopStoreT(m4, &tA[1168u], 16u);
            } else {
                for (var e: u32 = li; e < 256u; e = e + WG) { tA[1168u + e] = f16(0.0); }
            }
            if ((fl & 32u) != 0u) {
                let m5 = coopLoad<coop_mat16x16<f16, A>>(&inp[ci0 * plane + (oy0 + 5u - 1u) * p.w + ox0], plane);
                coopStoreT(m5, &tA[1456u], 16u);
            } else {
                for (var e: u32 = li; e < 256u; e = e + WG) { tA[1456u + e] = f16(0.0); }
            }
            // the border columns px 0 and 17: 6 rows x 2 x 16 channels, lane -> channel fastest
            for (var e: u32 = li; e < 192u; e = e + WG) {
                let c = e % 16u; let k = e / 16u; let py = k / 2u;
                let px = select(0u, 17u, (k % 2u) == 1u);
                let y = i32(oy0 + py) - 1; let x = i32(ox0 + px) - 1;
                let inb = y >= 0 && y < i32(p.h) && x >= 0 && x < i32(p.w);
                var v: f16 = f16(0.0);
                if (inb) { v = inp[(ci0 + c) * plane + u32(y) * p.w + u32(x)]; }
                tA[(py * PW + px) * 16u + c] = v;
            }
        }
        if (!skip_g && !mx) {
            for (var it: u32 = li; it < 2u * NPIX; it = it + WG) {
                let hf = it / NPIX; let pix = it - hf * NPIX;
                let py = pix / PW; let px = pix - py * PW;
                let y = i32(oy0 + py) - 1; let x = i32(ox0 + px) - 1;
                let inb = y >= 0 && y < i32(p.h) && x >= 0 && x < i32(p.w);
                let src = select(0u, u32(y) * p.w + u32(x), inb);
                let cb = ci0 + hf * 8u;
                let dst = pix * 16u + hf * 8u;
                for (var c: u32 = 0u; c < 8u; c = c + 1u) {
                    var v: f16 = f16(0.0);
                    if (inb && cb + c < p.cin) { v = inp[(cb + c) * plane + src]; }
                    tA[dst + c] = v;
                }
            }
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
                let a0 = coopLoadT<coop_mat16x16<f16, A>>(&tA[a_at(0u, ky, kx, fixed)], 16u);
                c00 = coopMultiplyAdd(a0, b0, c00); c01 = coopMultiplyAdd(a0, b1, c01);
                c02 = coopMultiplyAdd(a0, b2, c02); c03 = coopMultiplyAdd(a0, b3, c03);
                let a1 = coopLoadT<coop_mat16x16<f16, A>>(&tA[a_at(1u, ky, kx, fixed)], 16u);
                c10 = coopMultiplyAdd(a1, b0, c10); c11 = coopMultiplyAdd(a1, b1, c11);
                c12 = coopMultiplyAdd(a1, b2, c12); c13 = coopMultiplyAdd(a1, b3, c13);
                let a2 = coopLoadT<coop_mat16x16<f16, A>>(&tA[a_at(2u, ky, kx, fixed)], 16u);
                c20 = coopMultiplyAdd(a2, b0, c20); c21 = coopMultiplyAdd(a2, b1, c21);
                c22 = coopMultiplyAdd(a2, b2, c22); c23 = coopMultiplyAdd(a2, b3, c23);
                let a3 = coopLoadT<coop_mat16x16<f16, A>>(&tA[a_at(3u, ky, kx, fixed)], 16u);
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
