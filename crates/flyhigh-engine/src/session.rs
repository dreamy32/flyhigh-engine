//! `Session`: the plans of one model on one engine for one frame size (ARCHITECTURE.md). Two frames in, one frame at
//! phase `t` out, on textures the session owns or on views the host passes. No timestamps, no clocks, no decision
//! about which interval or phase to generate: that is the Stream's and the Pacer's.
use crate::gen_tex::{TexMode, TexOptions};
use crate::gpu::readback::Readback;
use crate::gpu::Release;
use crate::options::Options;
use crate::{Blob, Engine, Gpu, Model, NetOpts, OptionsError, SessionExt, Step, TimedRun, TuneTable};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::cell::Cell;
use std::rc::Rc;

/// The network's working resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Internal {
    /// The frame itself up to 960 px on the long side, above that the 480-line rung (`default_internal`).
    Auto,
    /// The frame size.
    Frame,
    /// An explicit size (32 x 32 up to the frame size); the model is scale-specific, keep it near the 480-line rung.
    Size(u32, u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RenderSampling {
    /// The sampler the checkpoint was trained with.
    Model,
    Bilinear,
    Bicubic,
}

/// How an in-between mixes its two warped source frames where they disagree (`SessionOptions::blend`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Blend {
    /// Weighted by the network's visibility.
    Soft,
    /// Each pixel takes the source its own visibility favours.
    Decisive,
    /// FH_V1: a region takes one source by the visibility vote around it.
    FhV1,
}

/// FH_Contrail: an in-between's path bent by the acceleration across the previous pair (`SessionOptions::contrail`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Contrail {
    Off,
    On,
    /// A learned bend fades out on large moves while a Stream's camera warp is on.
    Mouse,
}

/// Whether the pair stage refines the motion on a larger picture (`SessionOptions::precise_motion`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PreciseMotion {
    Off,
    On,
    /// A Stream measures the precise pair at its warm-up and keeps it when the pair fits `precise_budget_ms`, with two
    /// iterations on the lifted level instead of three when only those fit, else runs the plain pair stage; a Session
    /// runs it as `On`.
    Auto,
}

/// Pixels unchanged for `frames` source pairs (a HUD, burnt-in subtitles, a logo) are taken from the sources instead of
/// the network.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct StaticProtection {
    pub frames: u32,
    /// Largest per-channel change (0..255 levels) still counted as unchanged.
    pub tolerance: u32,
    /// Pixels a side of what is tested and kept: 1, each pixel, or 2, cells of 2 x 2 pixels (the fast render only, a
    /// quarter of the protection's GPU time; an edge of a protected cell that moved may keep its pixel from the
    /// sources).
    pub cell: u32,
}

impl Default for StaticProtection {
    fn default() -> Self {
        StaticProtection { frames: crate::DEFAULT_STATIC_FRAMES, tolerance: crate::DEFAULT_STATIC_TOLERANCE, cell: 1 }
    }
}

/// Fixed when a session is built; changing one means building a new session (plus the autotune at the first build of
/// a new size). The Stream takes the same options in `Stream::open`, the CPU convenience `api::Options` mirrors them.
/// `validate()` names the field and the reason when one is out of range.
#[derive(Clone, Debug, PartialEq, Options)]
pub struct SessionOptions {
    /// Width of the source frames and of the generated frames, at least 64.
    #[option(default = "(required)", values = ">= 64")]
    pub width: u32,
    /// Height of the source frames and of the generated frames, at least 64.
    #[option(default = "(required)", values = ">= 64")]
    pub height: u32,
    /// Resolution the network runs at; only the final render runs at the frame size. Automatic: the frame itself up to
    /// 960 px on the long side, above that the 480-line rung (1920 x 1080 runs at 856 x 480). The model is trained at
    /// that scale: raising it above about 540 lines makes the motion estimates worse, not better, and costs more. Lower
    /// it only to save GPU time.
    #[option(
        default = "automatic",
        values = "automatic, frame, w x h (32 x 32 up to the frame)",
        c = "internal_w, internal_h (0, 0 = automatic)"
    )]
    pub internal: Internal,
    /// Refinement passes of the fine flow. More passes cost GPU time and follow motion closer. 0, auto: a Stream times
    /// two passes at its warm-up and keeps them when a source frame fits `precise_budget_ms`, else one; still over it,
    /// one without the residual head (`refine`), then that with static protection on 2 x 2 cells of the frame, then,
    /// with `internal` auto, a network on 352 and on 264 lines of a 1080p frame (coarser motion, softer on fine
    /// detail). A Session runs two (on precise motion, one on its coarse level). Auto runs no more passes than the
    /// model's `default_K`: two for FlyHighFG, one for FlyHighFG2 and FlyHighFG2s.
    #[option(default = "0 (auto)", values = "0 = auto, 1 to 3")]
    pub k: u32,
    /// Periodic-structure repair of the flow (fences, railings, window grids under a camera pan), once per source pair.
    /// 1 = safe: only switches where the motion clearly jumped by a period. 2 = aggressive: better on drawn content,
    /// worse on natural video. 0 = off.
    #[option(values = "0, 1, 2")]
    pub repair: u32,
    /// How the source frames are sampled when the in-between is rendered. The model manifest says what it was trained
    /// with (the shipped models: bicubic). Override only to compare.
    #[option(default = "the model's", values = "model, bilinear, bicubic", c = "render (0, 1, 2)")]
    pub render: RenderSampling,
    /// Keeps what did not move still: pixels unchanged for the last `frames` source frames that also stayed put while
    /// the picture around them moved, twice (a game's HUD, the crosshair, chat, burnt-in subtitles, a logo), are taken
    /// from the source frames instead of being warped with the motion behind them; `tolerance` is the largest
    /// per-channel change still counted as unchanged. The defaults also suit streamed (compressed) video: a looser
    /// tolerance or fewer frames hold parts of the moving picture as overlays. With `fast_render`, FH_Anchor also holds
    /// overlays the world shows through (a minimap, a hotbar), by the contours that stay while the world moves across
    /// them in five pairs; the environment variable `FH_ANCHOR=0` leaves that out. Nothing is protected for the first
    /// `frames` frames after a session starts or an overlay appears, nor in the first in-between after the camera
    /// starts moving. `cell` 2 tests and keeps cells of 2 x 2 pixels instead of each pixel (the fast render only): a
    /// quarter of the GPU time; under `k` auto a Stream steps there below one pass without the residual head.
    #[option(
        values = "off, or frames 1 to 255 with tolerance 0 to 255 and cell 1 or 2",
        c = "keep_static (0, 1), static_frames, static_tolerance, static_cell (0 or 1 per pixel, 2)"
    )]
    pub static_protection: Option<StaticProtection>,
    /// Renders the in-between straight from the source textures into the output (one RGBA texel per tap, no
    /// full-resolution intermediate): the quality of the exact render, cheaper per generated frame. The texture path
    /// only.
    #[option(values = "on, off", c = "fast_render (0, 1)")]
    pub fast_render: bool,
    /// With fast render: the t-dependent part of the network runs once per source pair (at t = 0.5) and the other
    /// phases scale its motion linearly, so each further generated frame is only a render. A frame off the middle
    /// reads the motion where its pixel stood at the middle. Motion that bends within one source interval is followed
    /// less closely: under `contrail` the bend places the middle, and the other phases lie on straight lines from it.
    #[option(values = "on, off", c = "linear_t (0, 1)")]
    pub linear_t: bool,
    /// Keep the repair stage's maps after the pair: the Stream's cadence re-timing reads them. Raises `repair` to 1.
    #[option(values = "on, off", c = "keep_maps (0, 1)")]
    pub keep_maps: bool,
    /// The host paints a mask of pixels never to interpolate (`write_mask`: one byte per pixel, 0 interpolates,
    /// anything else protects): a HUD, a crosshair, subtitles whose place the host knows. Protected pixels take the
    /// source frames' value like statically protected ones, and the render keeps the motion around them off them.
    /// Works with or without `static_protection`; a rewritten mask applies from the next pair.
    #[option(values = "on, off", c = "protection_mask (0, 1)")]
    pub protection_mask: bool,
    /// Where the two warped frames disagree over a whole region (a flick the network could not follow), the
    /// in-between takes the nearer source frame alone there: a short hold instead of the fog of two misplaced
    /// copies. Off by default: on ordinary motion it costs quality. Realtime and video mode alike; redrawn effects and
    /// cuts taken as motion step instead of crossfading. The fast render (`fast_render`) has no such regions: the
    /// option does nothing there. The environment variable `FH_NEAR=1` sets the default to on.
    #[option(default = "off", values = "on, off", c = "nearest_source (0, 1)")]
    pub nearest_source: bool,
    /// Frames above 960 px on the long side: the motion is found on a 400-line picture and refined on an 800-line
    /// one (`internal` `Auto` picks that size; a frame of 800 lines or fewer, on half of it and the frame itself),
    /// instead of one pass at 480 lines. More precise motion for more GPU time: with `fast_render` (and `linear_t`)
    /// only the pair stage costs more, each generated frame costs the same. No effect on smaller frames. The motion is
    /// refined three times on the 800-line picture (at most the model's `lifted_iterations`). `auto`: a
    /// Stream keeps it when its pair fits `precise_budget_ms` (measured at the warm-up), refined twice when only that
    /// fits, else runs the plain pair stage; on frames above 800 lines with `internal` auto it first tries the motion
    /// on the frame's own size, within half the budget. The environment variable `FH_PRECISE` (1 or auto) sets the
    /// default.
    #[option(default = "off", values = "on, off, auto", c = "precise_motion (0 off, 1 on, 2 auto)")]
    pub precise_motion: PreciseMotion,
    /// With `precise_motion` auto or `k` auto: the most GPU time a source frame may cost at x2 (the pair stage, the
    /// t-dependent network and one frame), in milliseconds, for a Stream to keep the more precise stage. Measured with
    /// GPU timestamps; a device without them runs the cheapest one. A game host sharing the GPU sets it lower.
    #[option(default = "6", values = "> 0")]
    pub precise_budget_ms: f64,
    /// Refinements of precise motion on the 800-line picture, 1 to 3 (at most the model's `lifted_iterations`); 0 =
    /// three. Under `precise_motion` auto a Stream starts there and steps down: a host that remembers the stage a
    /// device kept last time starts it there and skips timing the stages above, which a GPU without room for them pays
    /// for at every warm-up (a stage on the frame's own size is remembered by its internal size).
    #[option(default = "0 (three)", values = "0..3", c = "precise_iterations")]
    pub precise_iterations: u32,
    /// The residual head of the t-dependent network: a correction of the warped colours, about a fifth of that
    /// network's GPU time. Off is cheaper on slow GPUs and a little softer on drawn content. Under `k`
    /// auto a Stream's stages below one pass leave it out when even that pass is over `precise_budget_ms`.
    #[option(default = "on", values = "on, off", c = "skip_refine (0 runs it, 1 leaves it out)")]
    pub refine: bool,
    /// How an in-between mixes its two warped source frames where they disagree: `soft` weights them by the network's
    /// visibility (two faint copies where the motion missed), `decisive` lets each pixel take the source its visibility
    /// favours (seams there), `fh_v1` (FH_V1) lets a region take one source by the visibility vote over a box of about
    /// 64 px, feathered where the vote is close, and with `linear_t` moves to the nearer source off the middle. `fh_v1`
    /// needs `fast_render`, else it is `soft`; a Stream in video mode keeps `soft`. The environment variable `FH_BLEND`
    /// (soft, decisive, fh_v1) sets the default.
    #[option(default = "fh_v1", values = "soft, decisive, fh_v1", c = "blend (0 fh_v1, 1 decisive, 2 soft)")]
    pub blend: Blend,
    /// FH_Pin, with `fast_render`: where the source frames agree over a textured 5 x 5 patch but the two warped frames
    /// do not, the pixel stands on the screen while the world behind it moves (a HUD panel, an icon too young for
    /// static protection) and keeps the source frames' mean. A Stream in video mode leaves it out, and under `k` auto
    /// its stages below one pass leave it out with the residual head. The environment variable `FH_PIN=0` sets the
    /// default to off.
    #[option(default = "on", values = "on, off", c = "skip_pin (0 runs it, 1 leaves it out)")]
    pub pin: bool,
    /// FH_Contrail, with a model that bends the motion path (others ignore it): an in-between follows the acceleration
    /// seen across the previous pair instead of the straight path from one frame to the next. `mouse`: while a
    /// Stream's camera warp is on, a learned bend fades out where a pair moves 12 to 24 px of an 800-line picture, as
    /// a mouse flick does not keep the acceleration of the pair before it. A Stream in video mode and a Core session
    /// leave it out. The environment variable `FH_CONTRAIL` (off, on, mouse) sets the default.
    #[option(default = "mouse", values = "off, on, mouse", c = "contrail (0 mouse, 1 on, 2 off)")]
    pub contrail: Contrail,
    /// Kernel choices from an earlier autotune on this device at this size (the text of a `TuneTable`); without one
    /// the engine tunes at the first build, or uses the fixed routing when the autotune is off.
    #[option(default = "none", values = "an autotune table", c = "tune (text, NULL = none)")]
    pub tune: Option<TuneTable>,
}

/// Network heights of the stages `k` auto steps down to after one pass without the residual head, with `internal`
/// auto: a third of a 1080p frame's lines and a quarter, for GPUs well below the budget at the 480-line rung.
const SMALL_STAGE_LINES: [u32; 2] = [352, 264];

/// The network size at `lines` lines for a frame, the aspect kept, multiples of 8 (as `default_internal`).
fn lines_internal(w: u32, h: u32, lines: u32) -> (u32, u32) {
    let s = (lines as f64 / h as f64).min(1.0);
    let rw = ((w as f64 * s / 8.0).round() as u32 * 8).max(64);
    let rh = ((h as f64 * s / 8.0).round() as u32 * 8).max(64);
    (rw.min(w), rh.min(h))
}

impl SessionOptions {
    pub fn new(width: u32, height: u32) -> SessionOptions {
        SessionOptions {
            width,
            height,
            internal: Internal::Auto,
            k: 0,
            repair: crate::DEFAULT_REPAIR,
            render: RenderSampling::Model,
            static_protection: Some(StaticProtection::default()),
            fast_render: false,
            linear_t: false,
            keep_maps: false,
            protection_mask: false,
            nearest_source: crate::options::near_default(),
            precise_motion: crate::options::precise_default(),
            precise_budget_ms: crate::DEFAULT_PRECISE_BUDGET_MS,
            precise_iterations: 0,
            refine: true,
            blend: crate::options::blend_default(),
            pin: crate::options::pin_default(),
            contrail: crate::options::contrail_default(),
            tune: None,
        }
    }

    /// The refinement passes `k` stands for: auto runs two, or one on the coarse level of precise motion.
    pub fn resolved_k(&self) -> u32 {
        match self.k {
            0 if self.precise() => 1,
            0 => 2,
            k => k,
        }
    }

    /// The refinements `precise_iterations` stands for.
    pub fn resolved_precise_iterations(&self) -> u32 {
        match self.precise_iterations {
            0 => crate::options::PRECISE_ITERATIONS,
            n => n,
        }
    }

    /// The pair stages a Stream may run, the most precise first: under `precise_motion` auto precise motion on the
    /// frame's own size (`internal` auto, frames above 800 lines, no remembered `precise_iterations`), then with
    /// `precise_iterations` refinements and fewer down to two, then the plain stage with two passes and one under `k`
    /// auto, then without the residual head and FH_Pin, then static protection on 2 x 2 cells, then the smaller
    /// networks of `SMALL_STAGE_LINES`.
    pub(crate) fn tiers(&self) -> Vec<TexOptions> {
        let mut tiers = Vec::new();
        if self.precise() {
            let t = self.tex_options();
            if self.precise_motion != PreciseMotion::Auto {
                return vec![t];
            }
            let n = self.resolved_precise_iterations();
            if self.internal == Internal::Auto && self.precise_iterations == 0 {
                if let Some((iw, ih)) = crate::options::precise_full_internal(self.width, self.height) {
                    tiers.push(TexOptions { iw, ih, ..t.clone() });
                }
            }
            for iterations in (n.min(2)..=n).rev() {
                tiers.push(TexOptions { precise_iterations: iterations, ..t.clone() });
            }
        }
        let plain = SessionOptions { precise_motion: PreciseMotion::Off, ..self.clone() }.tex_options();
        if self.k == 0 {
            tiers.push(TexOptions { k: 2, ..plain.clone() });
            tiers.push(TexOptions { k: 1, ..plain.clone() });
            let mut lean = TexOptions { k: 1, refine: false, pin: false, ..plain };
            if self.refine || (self.pin && self.fast_render) {
                tiers.push(lean.clone());
            }
            // then static protection on 2 x 2 cells: at the same cost it keeps more than the smaller networks below
            if lean.keep_static && lean.fast_render && !lean.protection_mask && !lean.static_half {
                lean.static_half = true;
                tiers.push(lean.clone());
            }
            if self.internal == Internal::Auto {
                for lines in SMALL_STAGE_LINES {
                    let (iw, ih) = lines_internal(self.width, self.height, lines);
                    if ih < lean.ih {
                        tiers.push(TexOptions { iw, ih, ..lean.clone() });
                    }
                }
            }
        } else {
            tiers.push(plain);
        }
        tiers
    }

    /// `tiers` for `blob`: `k` auto keeps the stages within the model's `default_K`, and its `lifted_iterations` caps
    /// the precise stages, so the ones above its count become one stage.
    pub(crate) fn model_tiers(&self, blob: &Blob) -> Vec<TexOptions> {
        let mut tiers: Vec<TexOptions> = Vec::new();
        for mut t in self.tiers() {
            if self.k == 0 && blob.default_k.is_some_and(|d| t.k > d) {
                continue;
            }
            if let Some(n) = blob.lifted_iterations {
                t.precise_iterations = t.precise_iterations.min(n);
            }
            let same = tiers.last().is_some_and(|b| {
                b.precise
                    && t.precise
                    && (b.iw, b.ih) == (t.iw, t.ih)
                    && b.precise_iterations == t.precise_iterations
                    && b.k == t.k
                    && b.static_half == t.static_half
            });
            if !same {
                tiers.push(t);
            }
        }
        tiers
    }

    /// `resolved_k` for `blob`: auto runs no more than the model's `default_K`.
    pub(crate) fn model_k(&self, blob: &Blob) -> u32 {
        match (self.k, blob.default_k) {
            (0, Some(d)) => self.resolved_k().min(d),
            _ => self.resolved_k(),
        }
    }

    /// precise motion is in effect for these options (`precise_motion` on a frame above 960 px)
    pub fn precise(&self) -> bool {
        self.precise_motion != PreciseMotion::Off && crate::options::precise_applies(self.width, self.height)
    }

    pub fn internal_size(&self) -> (u32, u32) {
        match self.internal {
            Internal::Auto if self.precise() => crate::options::precise_internal(self.width, self.height),
            Internal::Auto => crate::default_internal(self.width, self.height),
            Internal::Frame => (self.width, self.height),
            Internal::Size(w, h) => (w.min(self.width), h.min(self.height)),
        }
    }

    pub fn validate(&self) -> Result<(), OptionsError> {
        let err = |field, reason: String| Err(OptionsError { field, reason });
        if self.width < 64 || self.height < 64 {
            return err("width", format!("frame size {}x{} is below 64x64", self.width, self.height));
        }
        if self.k > 3 {
            return err("k", format!("{} is not 0 (auto) or 1..=3", self.k));
        }
        if self.repair > 2 {
            return err("repair", format!("{} is not 0..=2", self.repair));
        }
        let (iw, ih) = self.internal_size();
        if iw < 32 || ih < 32 {
            return err("internal", format!("internal size {iw}x{ih} is below 32x32"));
        }
        if let Some(s) = self.static_protection {
            if !(1..=255).contains(&s.frames) {
                return err("static_protection", format!("frames {} is not 1..=255", s.frames));
            }
            if s.tolerance > 255 {
                return err("static_protection", format!("tolerance {} is above 255", s.tolerance));
            }
            if !(1..=2).contains(&s.cell) {
                return err("static_protection", format!("cell {} is not 1 or 2", s.cell));
            }
            // the full-resolution render and the host's mask are per pixel
            if s.cell == 2 && (!self.fast_render || self.protection_mask) {
                return err("static_protection", "cell 2 needs fast_render and no protection_mask".into());
            }
        }
        if self.linear_t && !self.fast_render {
            return err("linear_t", "needs fast_render".into());
        }
        if !(self.precise_budget_ms > 0.0 && self.precise_budget_ms.is_finite()) {
            return err("precise_budget_ms", format!("{} is not a positive number", self.precise_budget_ms));
        }
        if self.precise_iterations > 3 {
            return err("precise_iterations", format!("{} is not 0 (three) or 1..=3", self.precise_iterations));
        }
        Ok(())
    }

    pub(crate) fn net_opts(&self, model: &Model) -> NetOpts {
        let s = self.static_protection.unwrap_or_default();
        let iterations = self.resolved_precise_iterations();
        let cascade = crate::options::cascade_for(
            self.precise(),
            model.blob().lifted_iterations.map_or(iterations, |n| iterations.min(n)),
        );
        NetOpts {
            repair: if self.keep_maps { self.repair.max(1) } else { self.repair },
            keep_maps: self.keep_maps,
            cubic: match self.render {
                RenderSampling::Model => model.blob().render_cubic,
                RenderSampling::Bilinear => false,
                RenderSampling::Bicubic => true,
            },
            keep_static: self.static_protection.is_some(),
            static_frames: s.frames,
            static_tolerance: s.tolerance,
            fast_render: self.fast_render,
            protection_mask: self.protection_mask,
            // FH_V1 on the exact render keeps soft: with static protection its pick would bind a ninth storage buffer
            decisive: self.blend == Blend::Decisive || (self.blend == Blend::FhV1 && self.fast_render),
            coherent: self.blend == Blend::FhV1,
            // a Core session is handed each pair on its own and cannot tell which pair came before
            contrail: false,
            contrail_gate: false,
            still: crate::options::still_default() && !self.fast_render,
            pin: self.pin && self.fast_render,
            near: self.nearest_source,
            cascade: cascade.0,
            cascade_iters: cascade.1,
            refine: self.refine,
            static_half: s.cell == 2,
            anchor: crate::options::anchor_default(),
            vis4: model.blob().vis4,
        }
    }

    /// The same options in the generator's shape (mode and cadence are the Stream's).
    pub fn tex_options(&self) -> TexOptions {
        let (iw, ih) = self.internal_size();
        let s = self.static_protection.unwrap_or_default();
        TexOptions {
            w: self.width,
            h: self.height,
            k: self.resolved_k(),
            iw,
            ih,
            mode: TexMode::Realtime,
            repair: self.repair,
            cadence: false,
            cubic: match self.render {
                RenderSampling::Model => None,
                RenderSampling::Bilinear => Some(false),
                RenderSampling::Bicubic => Some(true),
            },
            keep_static: self.static_protection.is_some(),
            static_frames: s.frames,
            static_tolerance: s.tolerance,
            fast_render: self.fast_render,
            linear_t: self.linear_t,
            protection_mask: self.protection_mask,
            near: self.nearest_source,
            precise: self.precise(),
            precise_iterations: self.resolved_precise_iterations(),
            refine: self.refine,
            static_half: s.cell == 2,
            anchor: crate::options::anchor_default(),
            blend: self.blend,
            pin: self.pin,
            contrail: self.contrail,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct SessionReport {
    pub width: u32,
    pub height: u32,
    pub internal_width: u32,
    pub internal_height: u32,
    pub k: u32,
    pub repair: u32,
    pub render: &'static str,
    pub fast_render: bool,
    pub linear_t: bool,
    pub static_protection: Option<StaticProtection>,
    pub protection_mask: bool,
    /// `nearest_source` in effect: asked for, and the exact render
    pub nearest_source: bool,
    /// `precise_motion` in effect: asked for and a frame above 960 px
    pub precise_motion: bool,
    pub inputs: usize,
    pub outputs: usize,
    pub pair_steps: usize,
    pub mid_steps: usize,
    /// `blend` in effect: FH_V1 needs the fast render
    pub blend: Blend,
    /// FH_Pin runs: `pin` with the fast render
    pub pin: bool,
    /// FH_Contrail bends the path of the in-betweens: `contrail` with a model that has a plane of phases
    pub contrail: bool,
}

pub struct Session {
    gpu: Rc<Gpu>,
    ext: SessionExt,
    opts: SessionOptions,
    internal: (u32, u32),
    k: u32,
    /// Own slots only: `pair_views` pairs are the caller's to remember.
    pair: Cell<Option<(usize, usize)>>,
    /// linear_t: the t = 0.5 maps of the current pair are computed.
    half_done: Cell<bool>,
    _release: Release,
}

impl Session {
    pub fn new(engine: &Engine, model: &Model, opts: &SessionOptions) -> Result<Session> {
        opts.validate()?;
        let gpu = engine.shared();
        let (iw, ih) = opts.internal_size();
        let net = opts.net_opts(model);
        let k = opts.model_k(model.blob());
        if let Some((lo, hi)) = model.blob().k_range {
            anyhow::ensure!((lo..=hi).contains(&k), "k {k} is outside the model's K_range {lo}..={hi}");
        }
        let ext = SessionExt::new(
            &gpu,
            model.blob(),
            model.ops(),
            opts.width,
            opts.height,
            k,
            iw,
            ih,
            opts.tune.as_ref(),
            &net,
        );
        Ok(Session {
            _release: Release::new(&gpu),
            gpu,
            ext,
            opts: opts.clone(),
            internal: (iw, ih),
            k,
            pair: Cell::new(None),
            half_done: Cell::new(false),
        })
    }

    pub fn options(&self) -> &SessionOptions {
        &self.opts
    }

    pub fn internal_size(&self) -> (u32, u32) {
        self.internal
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// The plans underneath (the cadence and the generator use them).
    pub fn ext(&self) -> &SessionExt {
        &self.ext
    }

    /// Adds an input slot (an rgba8 texture the host writes into); returns its index.
    pub fn add_input(&mut self) -> usize {
        self.ext.add_input(&self.gpu)
    }

    /// A texture the host owns (its own, or one imported with `interop`) as an input slot: the frame size, rgba8 or
    /// bgra8, sampleable. Returns its index.
    pub fn add_input_texture(&mut self, tex: wgpu::Texture) -> Result<usize> {
        let (w, h) = (self.opts.width, self.opts.height);
        anyhow::ensure!(
            tex.width() == w && tex.height() == h,
            "input texture is {}x{}, the session takes {w}x{h}",
            tex.width(),
            tex.height()
        );
        anyhow::ensure!(
            matches!(tex.format(), wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm),
            "input texture format {:?}: rgba8unorm or bgra8unorm",
            tex.format()
        );
        anyhow::ensure!(tex.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING), "input texture is not sampleable");
        let v = tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.ext.ins.push((tex, v));
        Ok(self.ext.ins.len() - 1)
    }

    /// Adds an output slot (an rgba8 storage texture the host presents from); returns its index.
    pub fn add_output(&mut self) -> usize {
        self.ext.add_output(&self.gpu)
    }

    /// A texture the host owns (its own, or one imported with `interop::d3d11_shared_output`) as an output slot: the
    /// frame size, rgba8unorm, `gen_tex::OUTPUT_USAGE`. `mid` writes into it, no copy. Returns its index.
    pub fn add_output_texture(&mut self, tex: wgpu::Texture) -> Result<usize> {
        let (w, h) = (self.opts.width, self.opts.height);
        anyhow::ensure!(
            tex.width() == w && tex.height() == h,
            "output texture is {}x{}, the session writes {w}x{h}",
            tex.width(),
            tex.height()
        );
        anyhow::ensure!(
            tex.format() == wgpu::TextureFormat::Rgba8Unorm,
            "output texture format {:?}: rgba8unorm",
            tex.format()
        );
        let need = crate::gen_tex::OUTPUT_USAGE;
        anyhow::ensure!(tex.usage().contains(need), "output texture usage {:?}: {need:?} needed", tex.usage());
        let v = tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.ext.outs.push((tex, v));
        Ok(self.ext.outs.len() - 1)
    }

    pub fn inputs(&self) -> usize {
        self.ext.ins.len()
    }

    pub fn outputs(&self) -> usize {
        self.ext.outs.len()
    }

    pub fn input_texture(&self, slot: usize) -> &wgpu::Texture {
        &self.ext.ins[slot].0
    }

    pub fn input_view(&self, slot: usize) -> &wgpu::TextureView {
        &self.ext.ins[slot].1
    }

    pub fn output_texture(&self, slot: usize) -> &wgpu::Texture {
        &self.ext.outs[slot].0
    }

    pub fn output_view(&self, slot: usize) -> &wgpu::TextureView {
        &self.ext.outs[slot].1
    }

    fn check_in(&self, slot: usize) -> Result<()> {
        anyhow::ensure!(slot < self.ext.ins.len(), "bad input slot {slot} (the session has {})", self.ext.ins.len());
        Ok(())
    }

    fn check_out(&self, slot: usize) -> Result<()> {
        anyhow::ensure!(slot < self.ext.outs.len(), "bad output slot {slot} (the session has {})", self.ext.outs.len());
        Ok(())
    }

    /// The protection mask (`protection_mask`): one byte per pixel, width x height, 0 interpolates, anything else is
    /// taken from the source frames. Rewrite it when the overlay changes; it applies from the next pair.
    pub fn write_mask(&self, mask: &[u8]) -> Result<()> {
        anyhow::ensure!(self.opts.protection_mask, "the session was built without protection_mask");
        self.ext.write_mask(&self.gpu, mask)
    }

    /// CPU hosts: a frame (RGBA8, width x height x 4 bytes) into an input slot.
    pub fn write_rgba(&self, slot: usize, rgba: &[u8]) -> Result<()> {
        self.check_in(slot)?;
        let (w, h) = (self.opts.width, self.opts.height);
        anyhow::ensure!(
            rgba.len() == (w * h * 4) as usize,
            "frame is {} bytes, {}x{}x4 = {} expected",
            rgba.len(),
            w,
            h,
            w * h * 4
        );
        self.gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.ext.ins[slot].0,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        Ok(())
    }

    /// CPU hosts: an output slot back as RGBA8 bytes (native: `block`; browser: `finish().await`).
    pub fn read_rgba(&self, slot: usize) -> Result<Readback<Vec<u8>>> {
        self.check_out(slot)?;
        let (w, h) = (self.opts.width, self.opts.height);
        let bpr = (w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let stage = self.gpu.buffer(&wgpu::BufferDescriptor {
            label: Some("fh_read_rgba"),
            size: (bpr * h) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.ext.outs[slot].0,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: stage.raw(),
                layout: wgpu::TexelCopyBufferLayout {
                    offset: stage.offset(),
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.gpu.queue.submit(Some(enc.finish()));
        Ok(Readback::tracked(
            &stage,
            Box::new(move |d: &[u8]| {
                let row = (w * 4) as usize;
                let mut v = Vec::with_capacity(row * h as usize);
                for y in 0..h as usize {
                    let o = y * bpr as usize;
                    v.extend_from_slice(&d[o..o + row]);
                }
                v
            }),
            None,
        ))
    }

    /// The motion of the interval (`a`, `b`): the expensive, t-independent half of the network.
    pub fn pair(&self, a: usize, b: usize) -> Result<()> {
        self.check_in(a)?;
        self.check_in(b)?;
        self.pair_views((a, &self.ext.ins[a].1), (b, &self.ext.ins[b].1));
        self.pair.set(Some((a, b)));
        Ok(())
    }

    /// The pair on two views of the host's own textures, keyed by the host's slot ids (a view behind an id must never
    /// change: the steps are cached per id).
    pub fn pair_views(&self, a: (usize, &wgpu::TextureView), b: (usize, &wgpu::TextureView)) {
        self.gpu.replay(&self.ext.pair_steps_views(&self.gpu, a, b));
        self.half_done.set(false);
    }

    /// Phase `t` of the last `pair` into output slot `out`: the cheap, t-dependent half plus the render.
    pub fn mid(&self, t: f32, out: usize) -> Result<()> {
        self.check_out(out)?;
        let (a, b) = self.pair.get().context("pair two input slots first")?;
        self.mid_views(t, (a, &self.ext.ins[a].1), (b, &self.ext.ins[b].1), (out, &self.ext.outs[out].1));
        Ok(())
    }

    /// Phase `t` of the pair (`a`, `b`) last run with `pair_views`, into the output view `out`.
    pub fn mid_views(
        &self,
        t: f32,
        a: (usize, &wgpu::TextureView),
        b: (usize, &wgpu::TextureView),
        out: (usize, &wgpu::TextureView),
    ) {
        if !self.ext.is_fast() {
            self.ext.mid(&self.gpu, t, out.0, out.1);
        } else if self.opts.linear_t {
            if !self.half_done.get() {
                self.ext.mid_maps_half(&self.gpu);
                self.half_done.set(true);
            }
            self.gpu.replay(&[self.ext.render_tex_step(&self.gpu, a, b, out, Some(t))]);
        } else {
            self.ext.mid_fast(&self.gpu, t, a, b, out);
        }
    }

    /// `pair` and `mid` in one call.
    pub fn generate(&self, a: usize, b: usize, t: f32, out: usize) -> Result<()> {
        self.pair(a, b)?;
        self.mid(t, out)
    }

    fn pair_steps(&self, a: usize, b: usize) -> Vec<Step> {
        self.ext.pair_steps_views(&self.gpu, (a, &self.ext.ins[a].1), (b, &self.ext.ins[b].1))
    }

    fn mid_steps(&self, t: f32, out: usize) -> Result<Vec<Step>> {
        let (a, b) = self.pair.get().context("pair two input slots first")?;
        let (av, bv, ov) = ((a, &self.ext.ins[a].1), (b, &self.ext.ins[b].1), (out, &self.ext.outs[out].1));
        Ok(if self.ext.is_fast() && self.opts.linear_t {
            vec![self.ext.render_tex_step(&self.gpu, av, bv, ov, Some(t))]
        } else {
            self.ext.set_t(&self.gpu, t);
            if self.ext.is_fast() {
                self.ext.mid_steps_fast(&self.gpu, av, bv, ov)
            } else {
                self.ext.mid_steps(&self.gpu, out, ov.1)
            }
        })
    }

    /// GPU time of the pair stage of (`a`, `b`) in ms (timestamp queries; None without them).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn pair_timed(&self, a: usize, b: usize) -> Result<Option<f64>> {
        self.check_in(a)?;
        self.check_in(b)?;
        let ms = self.gpu.timestamps.then(|| self.gpu.gpu_time_ms_n(&self.pair_steps(a, b), 3));
        self.pair.set(Some((a, b)));
        self.half_done.set(false);
        Ok(ms)
    }

    /// GPU time of one more generated frame of the last pair in ms (timestamp queries; None without them).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn mid_timed(&self, t: f32, out: usize) -> Result<Option<f64>> {
        self.check_out(out)?;
        let steps = self.mid_steps(t, out)?;
        Ok(self.gpu.timestamps.then(|| self.gpu.gpu_time_ms_n(&steps, 5)))
    }

    /// The pair stage of (`a`, `b`) submitted with timestamps; `TimedRun::finish` awaits its GPU milliseconds, which a
    /// browser cannot block for. None without timestamp queries.
    pub fn pair_timed_begin(&self, a: usize, b: usize) -> Result<Option<TimedRun>> {
        self.check_in(a)?;
        self.check_in(b)?;
        let run = self.gpu.submit_optional_timing(&[], &self.pair_steps(a, b), true);
        self.pair.set(Some((a, b)));
        self.half_done.set(false);
        Ok(run)
    }

    /// One more generated frame of the last pair, submitted with timestamps (see `pair_timed_begin`).
    pub fn mid_timed_begin(&self, t: f32, out: usize) -> Result<Option<TimedRun>> {
        self.check_out(out)?;
        let steps = self.mid_steps(t, out)?;
        let setup = if self.ext.is_fast() && self.opts.linear_t && !self.half_done.replace(true) {
            self.ext.mid_map_steps_half(&self.gpu)
        } else {
            Vec::new()
        };
        Ok(self.gpu.submit_optional_timing(&setup, &steps, true))
    }

    /// Compiles every kernel the session runs, before the first real frame: one pair and one mid on slots added for
    /// the purpose (they stay as slots 0 and 1 / output 0 if the session had none). Browsers compile pipelines on
    /// first use, which stalls playback, so a host calls this and awaits the queue before playback.
    pub fn warm_up(&mut self) -> Result<()> {
        while self.ext.ins.len() < 2 {
            self.add_input();
        }
        if self.ext.outs.is_empty() {
            self.add_output();
        }
        self.pair(0, 1)?;
        self.mid(0.5, 0)
    }

    pub fn report(&self) -> SessionReport {
        SessionReport {
            width: self.opts.width,
            height: self.opts.height,
            internal_width: self.internal.0,
            internal_height: self.internal.1,
            k: self.k,
            repair: self.ext.net.repair,
            render: if self.ext.net.cubic { "bicubic" } else { "bilinear" },
            fast_render: self.ext.is_fast(),
            linear_t: self.ext.is_fast() && self.opts.linear_t,
            static_protection: self.opts.static_protection,
            protection_mask: self.opts.protection_mask,
            nearest_source: self.opts.nearest_source && !self.ext.is_fast(),
            precise_motion: self.opts.precise(),
            inputs: self.ext.ins.len(),
            outputs: self.ext.outs.len(),
            pair_steps: self.ext.plan_pair.len(),
            mid_steps: self.ext.plan_mid.len(),
            blend: self.ext.blend(),
            pin: self.ext.net.pin,
            contrail: self.ext.contrail_bends(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_steps_down_through_lighter_stages() {
        let stages = |o: &SessionOptions| o.tiers().iter().map(|t| (t.k, t.refine, t.iw, t.ih)).collect::<Vec<_>>();
        let precise = SessionOptions { precise_motion: PreciseMotion::Auto, ..SessionOptions::new(1920, 1080) };
        let it = |o: &SessionOptions| {
            o.tiers().iter().map(|t| (t.precise, t.precise_iterations, t.iw, t.ih)).collect::<Vec<_>>()
        };
        assert_eq!(
            it(&precise)[..3],
            [(true, 3, 1920, 1056), (true, 3, 1408, 800), (true, 2, 1408, 800)],
            "the frame's own size first, then the 800-line rung"
        );
        let remembered = SessionOptions { precise_iterations: 3, ..precise.clone() };
        assert_eq!(it(&remembered)[0], (true, 3, 1408, 800), "a remembered stage skips the full one");
        let small = SessionOptions { precise_motion: PreciseMotion::Auto, ..SessionOptions::new(1408, 800) };
        assert_eq!(it(&small)[0], (true, 3, 1408, 800), "no full stage where 800 lines are the frame");
        let o = SessionOptions { precise_motion: PreciseMotion::Off, pin: true, ..SessionOptions::new(1920, 1080) };
        assert_eq!(
            stages(&o),
            [
                (2, true, 856, 480),
                (1, true, 856, 480),
                (1, false, 856, 480),
                (1, false, 624, 352),
                (1, false, 472, 264)
            ],
            "two passes, one, one without the residual head, then smaller networks"
        );
        let fixed = SessionOptions { internal: Internal::Size(856, 480), ..o.clone() };
        assert_eq!(stages(&fixed).len(), 3, "a fixed size keeps its network");
        let no_refine = SessionOptions { refine: false, internal: Internal::Size(856, 480), ..o.clone() };
        assert_eq!(stages(&no_refine), [(2, false, 856, 480), (1, false, 856, 480)], "refine off from the start");
        let k1 = SessionOptions { k: 1, ..o.clone() };
        assert_eq!(stages(&k1).len(), 1, "a fixed k keeps its stage");
        let small = SessionOptions { precise_motion: PreciseMotion::Off, ..SessionOptions::new(640, 360) };
        assert!(stages(&small).iter().all(|s| s.3 <= 360), "no stage above the frame");
        let protected =
            SessionOptions { static_protection: Some(Default::default()), fast_render: true, pin: true, ..o.clone() };
        let half: Vec<_> = protected.tiers().iter().map(|t| (t.static_half, t.refine, t.ih)).collect();
        assert_eq!(
            half,
            [
                (false, true, 480),
                (false, true, 480),
                (false, false, 480),
                (true, false, 480),
                (true, false, 352),
                (true, false, 264)
            ],
            "static protection on 2 x 2 cells before the smaller networks, and kept on them"
        );
        let pins: Vec<_> = protected.tiers().iter().map(|t| t.pin).collect();
        assert_eq!(pins, [true, true, false, false, false, false], "FH_Pin leaves with the residual head");
        let pinned =
            SessionOptions { refine: false, fast_render: true, internal: Internal::Size(856, 480), ..o.clone() };
        assert_eq!(pinned.tiers().iter().map(|t| t.pin).collect::<Vec<_>>(), [true, true, false, false]);
        let slow = SessionOptions { fast_render: false, ..protected };
        assert!(
            slow.tiers().iter().all(|t| !t.static_half),
            "the full-resolution render keeps its per-pixel protection"
        );
    }

    #[test]
    fn the_model_meta_bounds_the_auto_stages() {
        let blob = |meta: &str| {
            Blob::from_parts(Vec::new(), format!(r#"{{"tensors": {{}}, "meta": {meta}}}"#).as_bytes()).unwrap()
        };
        let (k1, k2, plain) = (blob(r#"{"default_K": 1}"#), blob(r#"{"default_K": 2}"#), blob("{}"));
        let o = SessionOptions { precise_motion: PreciseMotion::Off, ..SessionOptions::new(1920, 1080) };
        assert_eq!(o.model_tiers(&k2).len(), o.tiers().len(), "FlyHighFG keeps every stage");
        assert_eq!(o.model_tiers(&plain).len(), o.tiers().len(), "a model without the meta keeps every stage");
        let one = o.model_tiers(&k1);
        assert!(!one.is_empty() && one.iter().all(|t| t.k == 1), "no stage above the model's passes");
        assert_eq!(one.len(), o.tiers().len() - 1, "only the two-pass stage leaves");
        let fixed = SessionOptions { k: 2, ..o.clone() };
        assert_eq!(fixed.model_tiers(&k1)[0].k, 2, "a k the host sets is kept");
        assert_eq!((o.model_k(&k1), o.model_k(&k2), o.model_k(&plain), fixed.model_k(&k1)), (1, 2, 2, 2));
        let lifted = blob(r#"{"lifted_iterations": 2}"#);
        let precise = SessionOptions { precise_motion: PreciseMotion::Auto, ..SessionOptions::new(1920, 1080) };
        let it: Vec<_> =
            precise.model_tiers(&lifted).iter().filter(|t| t.precise).map(|t| (t.precise_iterations, t.ih)).collect();
        assert_eq!(it, [(2, 1056), (2, 800)], "three iterations become two, the same stage once");
    }
}
