//! Kernels specific to the FlyHighFG network: backward warp, luma and SAD, convex upsampling, FiLM, blend.

use crate::{workgroups_2d, Gpu, LumaParams, OpOutput, SadParams, Shape3Params, Tensor, WarpParams};

impl Gpu {
    pub fn warp(&self, img: &Tensor, flow: &Tensor) -> OpOutput {
        let out = self.alloc(img.n());
        let p =
            WarpParams { c: img.c, h: img.h, w: img.w, f0: flow.c0, i0: img.c0, fs: flow.scale, is: img.scale, _a: 0 };
        let s = self.compute_step(
            "warp",
            &[&img.buf, &flow.buf],
            bytemuck::bytes_of(&p),
            &out,
            workgroups_2d(img.w, img.h, img.c),
        );
        (Tensor { buf: out, c: img.c, h: img.h, w: img.w, c0: 0, scale: 1.0 }, vec![s])
    }
}

impl Gpu {
    pub fn luma(&self, x: &Tensor, grad: bool) -> OpOutput {
        let out = self.alloc((x.h * x.w) as usize);
        let p = LumaParams { h: x.h, w: x.w, c0: x.c0, scale: x.scale };
        let s = self.compute_step(
            if grad { "grad" } else { "luma" },
            &[&x.buf],
            bytemuck::bytes_of(&p),
            &out,
            workgroups_2d(x.w, x.h, 1),
        );
        (Tensor { buf: out, c: 1, h: x.h, w: x.w, c0: 0, scale: 1.0 }, vec![s])
    }
    pub fn sad(&self, la: &Tensor, lb: &Tensor, r: u32) -> OpOutput {
        let span = 2 * r + 1;
        let cout = span * span;
        let out = self.alloc((cout * la.h * la.w) as usize);
        let p = SadParams { h: la.h, w: la.w, radius: r, span };
        let s = self.compute_step(
            "sad",
            &[&la.buf, &lb.buf],
            bytemuck::bytes_of(&p),
            &out,
            workgroups_2d(la.w, la.h, cout),
        );
        (Tensor { buf: out, c: cout, h: la.h, w: la.w, c0: 0, scale: 1.0 }, vec![s])
    }
    /// FlyHighFG2's global matching of two feature maps of the same size (plain, at most 64 channels, a multiple of 4),
    /// `s` the scale of the cosine similarity: six channels, the expected displacement in cells A to B and B to A and
    /// both peak probabilities. By `gmatch_tc` on tensor cores and by `gmatch_portable` elsewhere, or everywhere with
    /// FH_GMATCH_PORTABLE=1.
    pub fn gmatch(&self, fa: &Tensor, fb: &Tensor, s: f32) -> OpOutput {
        if self.coop && std::env::var_os("FH_GMATCH_PORTABLE").is_none() {
            self.gmatch_tc(fa, fb, s)
        } else {
            self.gmatch_portable(fa, fb, s)
        }
    }
    /// `gmatch` by the portable kernel, in one dispatch.
    pub fn gmatch_portable(&self, fa: &Tensor, fb: &Tensor, s: f32) -> OpOutput {
        // the kernel stages 16 vec4 of A per cell and walks B with A's strides
        assert!(fa.is_plain() && fb.is_plain() && fa.c <= 64 && fa.c.is_multiple_of(4) && fa.c == fb.c);
        assert!(fa.h == fb.h && fa.w == fb.w, "gmatch of {}x{} against {}x{}", fa.h, fa.w, fb.h, fb.w);
        let cells = fa.h * fa.w;
        let out = self.alloc((6 * cells) as usize);
        let p = crate::ops::params::GmatchParams { c: fa.c, h: fa.h, w: fa.w, x0: 0, s, _b: 0, _c: 0, _d: 0 };
        let st =
            self.compute_step("gmatch", &[&fa.buf, &fb.buf], bytemuck::bytes_of(&p), &out, (cells.div_ceil(16), 2, 1));
        (Tensor { buf: out, c: 6, h: fa.h, w: fa.w, c0: 0, scale: 1.0 }, vec![st])
    }
    /// `gmatch` on tensor cores (a device of the `tc` class), in three dispatches: both maps padded to 64 rows of `cp`
    /// cells (`gmatch_tc_feats`), each cell's norm (`gmatch_tc_norms`), then the cosine numerators as matrix products
    /// and the softmax (`gmatch_tc`).
    pub fn gmatch_tc(&self, fa: &Tensor, fb: &Tensor, s: f32) -> OpOutput {
        assert!(fa.is_plain() && fb.is_plain() && fa.c <= 64 && fa.c.is_multiple_of(4) && fa.c == fb.c);
        assert!(fa.h == fb.h && fa.w == fb.w, "gmatch of {}x{} against {}x{}", fa.h, fa.w, fb.h, fb.w);
        let cells = fa.h * fa.w;
        let out = self.alloc((6 * cells) as usize);
        let cp = cells.div_ceil(16) * 16;
        let feats = self.alloc((2 * 64 * cp) as usize);
        let norms = self.alloc_f32((2 * cp) as usize);
        self.note_scratch(&feats);
        self.note_scratch(&norms);
        let p = crate::ops::params::GmatchParams { c: fa.c, h: fa.h, w: fa.w, x0: 0, s, _b: cp, _c: 0, _d: 0 };
        let pb = bytemuck::bytes_of(&p);
        let groups = (cp.div_ceil(64), 2, 1);
        let s1 = self.compute_step("gmatch_tc_feats", &[&fa.buf, &fb.buf], pb, &feats, groups);
        let s2 = self.compute_step("gmatch_tc_norms", &[&fa.buf, &fb.buf], pb, &norms, groups);
        let s3 = self.compute_step("gmatch_tc", &[&feats, &norms], pb, &out, (cells.div_ceil(16), 2, 1));
        (Tensor { buf: out, c: 6, h: fa.h, w: fa.w, c0: 0, scale: 1.0 }, vec![s1, s2, s3])
    }
    pub fn convex(&self, wt36: &Tensor, x: &Tensor) -> OpOutput {
        let (oh, ow) = (2 * x.h, 2 * x.w);
        let out = self.alloc((x.c * oh * ow) as usize);
        let p = Shape3Params { c: x.c, h: x.h, w: x.w, _a: 0 };
        let s =
            self.compute_step("convex", &[&wt36.buf, &x.buf], bytemuck::bytes_of(&p), &out, workgroups_2d(ow, oh, x.c));
        (Tensor { buf: out, c: x.c, h: oh, w: ow, c0: 0, scale: 1.0 }, vec![s])
    }
    pub fn film(&self, h: &Tensor, g: &Tensor) -> OpOutput {
        let out = self.alloc(h.n());
        let p = Shape3Params { c: h.c, h: h.h, w: h.w, _a: 0 };
        let s =
            self.compute_step("film", &[&h.buf, &g.buf], bytemuck::bytes_of(&p), &out, workgroups_2d(h.w, h.h, h.c));
        (Tensor { buf: out, c: h.c, h: h.h, w: h.w, c0: 0, scale: 1.0 }, vec![s])
    }
    pub fn blend(&self, vis: &Tensor) -> OpOutput {
        let out = self.alloc((2 * vis.h * vis.w) as usize);
        let p = LumaParams { h: vis.h, w: vis.w, c0: vis.c0, scale: vis.scale };
        let s = self.compute_step("blend", &[&vis.buf], bytemuck::bytes_of(&p), &out, workgroups_2d(vis.w, vis.h, 1));
        (Tensor { buf: out, c: 2, h: vis.h, w: vis.w, c0: 0, scale: 1.0 }, vec![s])
    }
}
