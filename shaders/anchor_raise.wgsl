enable f16;
// FH_Anchor into static protection (fast render): where held contours are dense (anchor_spread.wgsl) the pixels' ages
// are raised to the protecting age, and towards it on the way there (the render's two-pair ramp), so the render keeps
// the shape in place as a whole and takes no other pixel's warped sample from it
struct P { w: u32, h: u32, wp: u32, hp: u32, tw: u32, th: u32, scale: u32, min_age: f32 };
@group(0) @binding(0) var<storage, read> dense: array<f16>;   // [th][tw], 8 x 8 frame pixels each
@group(0) @binding(1) var<storage, read_write> ages: array<f16>;
@group(0) @binding(2) var<uniform> p: P;
// per 8 x 8 tile of the plane, its largest age or more
@group(0) @binding(3) var<storage, read_write> own: array<f16>;
@group(0) @binding(4) var<storage, read_write> old: array<atomic<u32>>;   // keep_static_age_tex.wgsl's bits

// the density from which a pixel starts to be held, and from which it is
const LO: f32 = 0.08;
const HI: f32 = 0.25;

// per tile of the workgroup's four
var<workgroup> raised: array<atomic<u32>, 4>;

fn at(x: i32, y: i32) -> f32 {
    return f32(dense[u32(clamp(y, 0, i32(p.th) - 1)) * p.tw + u32(clamp(x, 0, i32(p.tw) - 1))]);
}

// a workgroup is four 8 x 8 tiles side by side: its rows are whole words of `old`
@compute @workgroup_size(32, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if (li < 4u) { atomicStore(&raised[li], 0u); }
    workgroupBarrier();
    if (gid.x < p.w && gid.y < p.h) {
        let q = (vec2<f32>(gid.xy) + 0.5) * f32(p.scale) / 8.0 - 0.5;
        let i = vec2<i32>(floor(q)); let f = q - floor(q);
        let d = mix(mix(at(i.x, i.y), at(i.x + 1, i.y), f.x), mix(at(i.x, i.y + 1), at(i.x + 1, i.y + 1), f.x), f.y);
        if (d > LO) {
            let k = smoothstep(LO, HI, d);
            let o = gid.y * p.wp + gid.x;
            ages[o] = max(ages[o], f16(p.min_age - 2.0 + 2.0 * k));
            if (k >= 1.0) { atomicOr(&old[gid.y * ((p.wp + 31u) / 32u) + gid.x / 32u], 1u << (gid.x % 32u)); }
            atomicStore(&raised[lid.x / 8u], 1u);
        }
    }
    workgroupBarrier();
    let tw = (p.wp + 7u) / 8u;
    if (li < 4u && wid.x * 4u + li < tw && atomicLoad(&raised[li]) != 0u) {
        let tile = wid.y * tw + wid.x * 4u + li;
        own[tile] = max(own[tile], f16(p.min_age));
    }
}
