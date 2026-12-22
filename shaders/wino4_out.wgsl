enable f16;
// Winograd F(4x4,3x3) output transform: Y = A^T M A per tile and channel, then bias, PReLU and the optional residual
struct P { n: u32, h: u32, w: u32, tw: u32, tiles: u32, tiles_p: u32, residual: u32, _a: u32 };
@group(0) @binding(0) var<storage, read> M: array<f32>;
@group(0) @binding(1) var<storage, read> bias: array<f16>;
@group(0) @binding(2) var<storage, read> slope: array<f16>;
@group(0) @binding(3) var<storage, read_write> outp: array<f16>;
@group(0) @binding(4) var<uniform> p: P;
@group(0) @binding(5) var<storage, read> res: array<f16>;
// M is f32, or f16 in the host's _m16 variant (wino_gemm_m16 writes it): the transform runs in f32 either way
fn mv(i: u32) -> f32 { return f32(M[i]); }
fn put(co: u32, y: u32, x: u32, v: f32, b: f32, s: f32) {
    if (y >= p.h || x >= p.w) { return; }
    let i = (co * p.h + y) * p.w + x;
    let a = v + b;
    let h = f16(select(s * a, a, a > 0.0));
    if (p.residual == 1u) { outp[i] = h + res[i]; } else { outp[i] = h; }
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tile = gid.x; let co = gid.y;
    if (tile >= p.tiles) { return; }
    let st = p.n * p.tiles_p; let o = co * p.tiles_p + tile;
    let m00 = mv(0u * st + o); let m01 = mv(1u * st + o); let m02 = mv(2u * st + o); let m03 = mv(3u * st + o); let m04 = mv(4u * st + o); let m05 = mv(5u * st + o);
    let m10 = mv(6u * st + o); let m11 = mv(7u * st + o); let m12 = mv(8u * st + o); let m13 = mv(9u * st + o); let m14 = mv(10u * st + o); let m15 = mv(11u * st + o);
    let m20 = mv(12u * st + o); let m21 = mv(13u * st + o); let m22 = mv(14u * st + o); let m23 = mv(15u * st + o); let m24 = mv(16u * st + o); let m25 = mv(17u * st + o);
    let m30 = mv(18u * st + o); let m31 = mv(19u * st + o); let m32 = mv(20u * st + o); let m33 = mv(21u * st + o); let m34 = mv(22u * st + o); let m35 = mv(23u * st + o);
    let m40 = mv(24u * st + o); let m41 = mv(25u * st + o); let m42 = mv(26u * st + o); let m43 = mv(27u * st + o); let m44 = mv(28u * st + o); let m45 = mv(29u * st + o);
    let m50 = mv(30u * st + o); let m51 = mv(31u * st + o); let m52 = mv(32u * st + o); let m53 = mv(33u * st + o); let m54 = mv(34u * st + o); let m55 = mv(35u * st + o);
    let t00 = m00 + m10 + m20 + m30 + m40;
    let t01 = m01 + m11 + m21 + m31 + m41;
    let t02 = m02 + m12 + m22 + m32 + m42;
    let t03 = m03 + m13 + m23 + m33 + m43;
    let t04 = m04 + m14 + m24 + m34 + m44;
    let t05 = m05 + m15 + m25 + m35 + m45;
    let t10 = m10 - m20 + 2.0 * m30 - 2.0 * m40;
    let t11 = m11 - m21 + 2.0 * m31 - 2.0 * m41;
    let t12 = m12 - m22 + 2.0 * m32 - 2.0 * m42;
    let t13 = m13 - m23 + 2.0 * m33 - 2.0 * m43;
    let t14 = m14 - m24 + 2.0 * m34 - 2.0 * m44;
    let t15 = m15 - m25 + 2.0 * m35 - 2.0 * m45;
    let t20 = m10 + m20 + 4.0 * m30 + 4.0 * m40;
    let t21 = m11 + m21 + 4.0 * m31 + 4.0 * m41;
    let t22 = m12 + m22 + 4.0 * m32 + 4.0 * m42;
    let t23 = m13 + m23 + 4.0 * m33 + 4.0 * m43;
    let t24 = m14 + m24 + 4.0 * m34 + 4.0 * m44;
    let t25 = m15 + m25 + 4.0 * m35 + 4.0 * m45;
    let t30 = m10 - m20 + 8.0 * m30 - 8.0 * m40 + m50;
    let t31 = m11 - m21 + 8.0 * m31 - 8.0 * m41 + m51;
    let t32 = m12 - m22 + 8.0 * m32 - 8.0 * m42 + m52;
    let t33 = m13 - m23 + 8.0 * m33 - 8.0 * m43 + m53;
    let t34 = m14 - m24 + 8.0 * m34 - 8.0 * m44 + m54;
    let t35 = m15 - m25 + 8.0 * m35 - 8.0 * m45 + m55;
    let ty = tile / p.tw; let tx = tile - ty * p.tw;
    let b = f32(bias[co]); let s = f32(slope[co]);
    put(co, ty * 4u + 0u, tx * 4u + 0u, t00 + t01 + t02 + t03 + t04, b, s);
    put(co, ty * 4u + 0u, tx * 4u + 1u, t01 - t02 + 2.0 * t03 - 2.0 * t04, b, s);
    put(co, ty * 4u + 0u, tx * 4u + 2u, t01 + t02 + 4.0 * t03 + 4.0 * t04, b, s);
    put(co, ty * 4u + 0u, tx * 4u + 3u, t01 - t02 + 8.0 * t03 - 8.0 * t04 + t05, b, s);
    put(co, ty * 4u + 1u, tx * 4u + 0u, t10 + t11 + t12 + t13 + t14, b, s);
    put(co, ty * 4u + 1u, tx * 4u + 1u, t11 - t12 + 2.0 * t13 - 2.0 * t14, b, s);
    put(co, ty * 4u + 1u, tx * 4u + 2u, t11 + t12 + 4.0 * t13 + 4.0 * t14, b, s);
    put(co, ty * 4u + 1u, tx * 4u + 3u, t11 - t12 + 8.0 * t13 - 8.0 * t14 + t15, b, s);
    put(co, ty * 4u + 2u, tx * 4u + 0u, t20 + t21 + t22 + t23 + t24, b, s);
    put(co, ty * 4u + 2u, tx * 4u + 1u, t21 - t22 + 2.0 * t23 - 2.0 * t24, b, s);
    put(co, ty * 4u + 2u, tx * 4u + 2u, t21 + t22 + 4.0 * t23 + 4.0 * t24, b, s);
    put(co, ty * 4u + 2u, tx * 4u + 3u, t21 - t22 + 8.0 * t23 - 8.0 * t24 + t25, b, s);
    put(co, ty * 4u + 3u, tx * 4u + 0u, t30 + t31 + t32 + t33 + t34, b, s);
    put(co, ty * 4u + 3u, tx * 4u + 1u, t31 - t32 + 2.0 * t33 - 2.0 * t34, b, s);
    put(co, ty * 4u + 3u, tx * 4u + 2u, t31 + t32 + 4.0 * t33 + 4.0 * t34, b, s);
    put(co, ty * 4u + 3u, tx * 4u + 3u, t31 - t32 + 8.0 * t33 - 8.0 * t34 + t35, b, s);
}
