//! The Stream (ARCHITECTURE.md): source frames with timestamps in, generatable intervals out. It owns the input ring
//! and the output slots, runs the pair stage when a frame arrives (at once in realtime mode, one frame behind in video
//! mode), classifies each pair (scene cut, held frame, motion) and synthesises any phase of the current interval on
//! request. It wraps `GenTex`, the texture-path generator.
pub mod classify;

pub use classify::{Classification, Classifier, Thresholds};

use crate::gen_tex::{FinishedPairStats, GenTex, PendingPairStats, Retime, TexMode, TexOptions};
use crate::gpu::readback::Readback;
use crate::gpu::Release;
use crate::options::Options;
use crate::warp::{CameraWarp, WarpOptions, WarpReport};
use crate::{Blob, Engine, Gpu, Model, SessionOptions, Step, TimedRun, TuneTable};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{HashMap, VecDeque};

/// What the interval between the previous source frame and this one holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntervalKind {
    /// Ordinary motion: interpolated.
    #[default]
    Motion,
    /// A scene cut: the source frames are shown, nothing in between.
    Cut,
    /// A repeated frame (anime held frames, a paused game): shown as is, counted for the unique-frame rate.
    Hold,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// No lookahead: `push` runs the pair (previous, new) and the interval can be generated at once.
    Realtime,
    /// One frame of lookahead: the interval that can be generated starts two frames back; cadence re-timing
    /// (`cadence`) needs this mode.
    Video,
}

/// A pair whose mean per-channel difference (0..1) is above `threshold` is tested for a scene cut.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneCut {
    pub threshold: f32,
}

impl Default for SceneCut {
    fn default() -> Self {
        SceneCut { threshold: 0.06 }
    }
}

/// A pair whose mean difference is below `mean` and whose most different cell is below `max` is a held frame.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeldFrames {
    pub mean: f32,
    pub max: f32,
}

impl Default for HeldFrames {
    fn default() -> Self {
        // above codec noise on a re-encoded hold (2.5 / 765 and 45 / 765 in cell units)
        HeldFrames { mean: 0.0033, max: 0.06 }
    }
}

/// How source frames with timestamps become generatable intervals (ARCHITECTURE.md); fixed when the stream opens. The
/// session options travel beside them in `Stream::open`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Options)]
#[serde(default, deny_unknown_fields)]
pub struct StreamOptions {
    /// Realtime: no lookahead, the in-betweens of the previous and the newest frame; for games and capture. Video: one
    /// source frame of lookahead (one frame more latency), the interval that can be generated starts two frames back;
    /// cadence re-timing needs it.
    #[option(default = "realtime", values = "realtime, video", c = "mode (0, 1)")]
    pub mode: Mode,
    /// Video mode only. Anime is often drawn on twos (each drawing held for two frames) over a camera pan on every
    /// frame; with cadence on, held elements are re-timed onto a smooth path. Presented frames are then generated, the
    /// real drawings included, except where the model could not match the frames (there the real drawing stays), so
    /// big drawing steps show the generator's softness more often. Needs repair at least 1 (0 is raised to 1).
    #[option(values = "on, off", c = "cadence (0, 1)")]
    pub cadence: bool,
    /// A pair whose mean per-channel difference is above the threshold is a cut when a movement search does not find
    /// its textured tiles in the other frame and the change stands out of the pairs before it; a step of the whole
    /// frame's brightness is a flash. Source frames are shown across both. In video mode with `nearest_source`, a burst
    /// of them (effects redrawn in every frame) is interpolated instead, except a pair that keeps almost nothing of the
    /// frame before. Off disables both checks.
    #[option(values = "off, or a threshold 0 to 1", c = "scene_cut (threshold, 0 = off)")]
    pub scene_cut: Option<SceneCut>,
    /// A pair whose mean difference is below `mean` and whose most different cell is below `max` is a held frame:
    /// shown as is and counted for the unique-frame rate, instead of a still in-between. The first change after a held
    /// frame is then shown as drawn too (animation on twos and threes is not motion), unless cadence re-timing spreads
    /// it. For anime; the defaults 0.0033 and 0.06 stay above codec noise on a re-encoded hold.
    #[option(values = "off, or mean and max thresholds 0 to 1", c = "held_frames (0, 1), held_mean, held_max")]
    pub held_frames: Option<HeldFrames>,
    /// Input slots created up front (more with `add_input`); the Pacer's history says how many a host needs.
    pub inputs: u32,
    /// Output slots created up front (more with `add_output`).
    pub outputs: u32,
}

impl Default for StreamOptions {
    fn default() -> Self {
        StreamOptions {
            mode: Mode::Realtime,
            cadence: false,
            scene_cut: Some(SceneCut::default()),
            held_frames: None,
            inputs: 4,
            outputs: 4,
        }
    }
}

/// An interval the Stream can generate now.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval {
    /// Timestamps of the source frames that bound it (the host's units, as given to `push`).
    pub start_pts: f64,
    pub end_pts: f64,
    /// The input slot of the real frame that starts it; present it unless `real_replaced()` says the cadence
    /// re-timed it.
    pub base: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Push {
    /// None while warming up (realtime: the first frame; video: the first two) and after `push_idle`.
    pub interval: Option<Interval>,
    /// Video + cadence: the pair's statistics are still in flight; take them with `take_stats` (browser) or
    /// `resolve_stats` (native) before the first `generate` of the interval.
    pub stats_pending: bool,
}

/// A frame the host is about to present, for `Stream::warp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shown {
    /// A source frame in its input slot (`Generated::SourceIsEnough`, or a held frame or a cut).
    Input(usize),
    /// A generated frame in its output slot.
    Output(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Generated {
    /// The output slot holds the frame.
    Written,
    /// Nothing was written: `t` is 0 and the cadence did not re-time the real slot, or (video mode) the interval is a
    /// held frame with nothing to re-time across it, so the host presents its own source frame.
    SourceIsEnough,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamCounters {
    pub pushes: u64,
    pub pairs: u64,
    /// Pairs whose pair stage was left out (`push_idle`).
    #[serde(default)]
    pub pairs_idle: u64,
    pub mids: u64,
    pub retimed: u64,
    pub source_enough: u64,
    pub classified: u64,
    /// Classifications skipped because every readback was still in flight.
    pub classify_busy: u64,
    pub resets: u64,
    /// Frames the camera warp turned.
    #[serde(default)]
    pub warped: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StreamReport {
    pub mode: Mode,
    pub cadence: bool,
    pub width: u32,
    pub height: u32,
    pub internal_width: u32,
    pub internal_height: u32,
    pub k: u32,
    pub repair: u32,
    pub inputs: usize,
    pub outputs: usize,
    pub pushed: usize,
    pub counters: StreamCounters,
    /// The camera warp's calibration and options; None until the host passes mouse input.
    #[serde(default)]
    pub camera_warp: Option<WarpReport>,
    /// Precise motion in effect: on, or auto that kept it.
    #[serde(default)]
    pub precise_motion: bool,
    /// The pair stage's GPU time the auto settings decided on at the warm-up: its best run, taken as soon as one fit
    /// the budget (on clocks that may still have been coming up) or after the load raised them; NaN without timestamps.
    #[serde(default)]
    pub precise_pair_ms: Option<f64>,
    /// Fine iterations on the lifted level while precise motion is in effect, else 0.
    #[serde(default)]
    pub precise_iterations: u32,
    /// The residual head of the t-dependent network runs (`SessionOptions::refine`, or a stage auto kept without it).
    #[serde(default = "yes")]
    pub refine: bool,
    /// Pixels a side of what static protection tests and keeps (`StaticProtection::cell`: 1, or 2 where the options or
    /// a stage auto kept below one pass without the residual head ask for it), 0 without static protection.
    #[serde(default)]
    pub static_cell: u32,
    /// `SessionOptions::blend` in effect: FH_V1 needs the fast render, video mode keeps soft.
    #[serde(default = "soft")]
    pub blend: crate::Blend,
    /// FH_Pin runs: `SessionOptions::pin` in realtime with the fast render, on a stage with the residual head.
    #[serde(default)]
    pub pin: bool,
    /// FH_Contrail bends the path of the in-betweens: `SessionOptions::contrail` in realtime, with a model that has a
    /// plane of phases.
    #[serde(default)]
    pub contrail: bool,
}

fn yes() -> bool {
    true
}

fn soft() -> crate::Blend {
    crate::Blend::Soft
}

/// What the auto settings (`precise_motion`, `k`) need until the warm-up has timed the pair: the cheaper stages to
/// step down to, cheapest last, and the host's mask to write into a rebuilt generator.
struct AutoTiers {
    model: Model,
    rest: VecDeque<TexOptions>,
    tune: Option<TuneTable>,
    budget_ms: f64,
    mask: std::cell::RefCell<Option<Vec<u8>>>,
}

pub struct Stream {
    gen: GenTex,
    opts: StreamOptions,
    classifier: Option<Classifier>,
    pushed: VecDeque<(usize, f64)>,
    next_in: usize,
    counters: StreamCounters,
    warp: Option<CameraWarp>,
    warp_opts: WarpOptions,
    /// The host's protection mask on the warp's blocks, for a warp that starts later.
    host_blocks: std::cell::RefCell<Option<Vec<f32>>>,
    /// The moment each slot shows, in push timestamps: inputs by their own, outputs by their interval and phase.
    in_pts: HashMap<usize, f64>,
    out_pts: HashMap<usize, f64>,
    interval: Option<Interval>,
    auto_tiers: Option<AutoTiers>,
    precise_pair_ms: Option<f64>,
    _release: Release,
}

/// Runs of the pair `precise_probe` asks for in one batch of `Gpu::gpu_time_for_budget_ms_async`.
pub const PRECISE_PROBE_RUNS: usize = 5;
/// GPU time of load before the first stage over the budget is given up: a desktop GPU that idled 2 s reaches its
/// clocks after about 300 ms of it. The stages after it find them up.
pub const PRECISE_PROBE_RAMP_MS: f64 = 400.0;

/// `tex` with the stream's mode fields.
fn stream_tex(tex: TexOptions, opts: &StreamOptions) -> TexOptions {
    TexOptions {
        mode: match opts.mode {
            Mode::Realtime => TexMode::Realtime,
            Mode::Video => TexMode::Video,
        },
        cadence: opts.cadence,
        ..tex
    }
}

impl Stream {
    /// `tex` carries the frame size and the network options; `opts.mode` and `opts.cadence` override its mode fields.
    pub fn new(
        gpu: &Gpu,
        blob: &Blob,
        ops: &[Value],
        tex: TexOptions,
        opts: &StreamOptions,
        tune: Option<&TuneTable>,
    ) -> Result<Stream> {
        let tex = stream_tex(tex, opts);
        // the fast render has no nearest-source regions
        let near = tex.near && !tex.fast_render;
        let mut gen = GenTex::new(gpu, blob, ops, tex, tune)?;
        for _ in 0..opts.inputs {
            gen.add_input(gpu);
        }
        for _ in 0..opts.outputs {
            gen.add_output(gpu);
        }
        let classifier = (opts.scene_cut.is_some() || opts.held_frames.is_some()).then(|| {
            Classifier::new(
                gpu,
                Thresholds {
                    cut_mean: opts.scene_cut.map(|c| c.threshold),
                    hold_mean: opts.held_frames.map(|h| h.mean),
                    hold_max: opts.held_frames.map_or(0.0, |h| h.max),
                    // cadence re-timing spreads such a change over the frames it was held for, and needs it as motion
                    step_after_hold: opts.held_frames.is_some() && !opts.cadence,
                    // the real cuts a burst lets through are ghosts as a blend and clean steps with nearest source
                    burst: opts.mode == Mode::Video && near,
                },
            )
        });
        Ok(Stream {
            gen,
            opts: opts.clone(),
            classifier,
            pushed: VecDeque::new(),
            next_in: 0,
            counters: StreamCounters::default(),
            warp: None,
            warp_opts: WarpOptions::default(),
            host_blocks: std::cell::RefCell::new(None),
            in_pts: HashMap::new(),
            out_pts: HashMap::new(),
            interval: None,
            auto_tiers: None,
            precise_pair_ms: None,
            _release: Release::new(gpu),
        })
    }

    /// The Stream of `model` on `engine` with the session options (ARCHITECTURE.md) (the mode fields come from `opts`).
    pub fn open(engine: &Engine, model: &Model, session: &SessionOptions, opts: &StreamOptions) -> Result<Stream> {
        session.validate()?;
        let mut tiers: VecDeque<TexOptions> = session.model_tiers(model.blob()).into();
        // cadence smoothing renders at full resolution, where the protection stays per pixel: the stage that only
        // halves it would cost the same as the one before
        if opts.cadence {
            let all: Vec<TexOptions> = tiers.drain(..).collect();
            for (i, t) in all.iter().enumerate() {
                if !(t.static_half && i > 0 && !all[i - 1].static_half) {
                    tiers.push_back(TexOptions { static_half: false, ..t.clone() });
                }
            }
        }
        let first = tiers.pop_front().expect("a session has a pair stage");
        let mut stream = Stream::new(engine.gpu(), model.blob(), model.ops(), first, opts, session.tune.as_ref())?;
        if !tiers.is_empty() {
            stream.auto_tiers = Some(AutoTiers {
                model: model.clone(),
                rest: tiers.into_iter().map(|t| stream_tex(t, opts)).collect(),
                tune: session.tune.clone(),
                budget_ms: session.precise_budget_ms,
                mask: std::cell::RefCell::new(None),
            });
        }
        Ok(stream)
    }

    pub fn options(&self) -> &StreamOptions {
        &self.opts
    }

    pub fn tex_options(&self) -> &TexOptions {
        &self.gen.opts
    }

    /// The generator underneath, for what this API does not expose yet.
    pub fn gen(&self) -> &GenTex {
        &self.gen
    }

    pub fn gen_mut(&mut self) -> &mut GenTex {
        &mut self.gen
    }

    pub fn add_input(&mut self, gpu: &Gpu) -> usize {
        self.gen.add_input(gpu)
    }

    pub fn add_output(&mut self, gpu: &Gpu) -> usize {
        self.gen.add_output(gpu)
    }

    /// A texture the host owns (its own, or one imported with `interop`) as an input slot of the ring.
    pub fn add_input_texture(&mut self, tex: wgpu::Texture) -> Result<usize> {
        if let Some(c) = &mut self.classifier {
            c.forget_textures();
        }
        if let Some(w) = &mut self.warp {
            w.forget_textures();
        }
        self.gen.add_input_texture(tex)
    }

    /// A texture the host owns (imported with `interop::d3d11_shared_output`, or its own) as an output slot:
    /// the frame size, rgba8unorm, `gen_tex::OUTPUT_USAGE`. The generator writes into it, no copy.
    pub fn add_output_texture(&mut self, tex: wgpu::Texture) -> Result<usize> {
        self.gen.add_output_texture(tex)
    }

    /// Releases input slot `slot`: the engine's own texture, or its hold on an imported one (an import keeps the
    /// memory counted in the process until it is released). The next input added takes the index. Refused while
    /// the stream still reads the slot (one of the last frames pushed); the host keeps the slots it still presents.
    pub fn remove_input(&mut self, gpu: &Gpu, slot: usize) -> Result<()> {
        anyhow::ensure!(
            !self.pushed.iter().any(|(s, _)| *s == slot),
            "input slot {slot} holds a frame the stream still reads"
        );
        self.gen.remove_input(gpu, slot)?;
        self.in_pts.remove(&slot);
        if let Some(c) = &mut self.classifier {
            c.forget_slot(slot);
        }
        if let Some(w) = &mut self.warp {
            w.forget_key(in_key(slot));
        }
        Ok(())
    }

    /// `remove_input` for an output slot; the host keeps the outputs it still presents.
    pub fn remove_output(&mut self, gpu: &Gpu, out: usize) -> Result<()> {
        self.gen.remove_output(gpu, out)?;
        if let Some(w) = &mut self.warp {
            w.forget_key(out_key(out));
        }
        Ok(())
    }

    /// Whether `slot` is an input slot (added and not removed).
    pub fn has_input(&self, slot: usize) -> bool {
        self.gen.has_input(slot)
    }

    /// Whether `out` is an output slot (added and not removed).
    pub fn has_output(&self, out: usize) -> bool {
        self.gen.has_output(out)
    }

    /// Input slots, the removed ones included: slot indices run below it.
    pub fn inputs(&self) -> usize {
        self.gen.ins.len()
    }

    /// Output slots, the removed ones included.
    pub fn outputs(&self) -> usize {
        self.gen.outs.len()
    }

    pub fn input_texture(&self, slot: usize) -> &wgpu::Texture {
        &self.gen.ins[slot].0
    }

    pub fn input_view(&self, slot: usize) -> &wgpu::TextureView {
        &self.gen.ins[slot].1
    }

    pub fn output_texture(&self, slot: usize) -> &wgpu::Texture {
        &self.gen.outs[slot].0
    }

    pub fn output_view(&self, slot: usize) -> &wgpu::TextureView {
        &self.gen.outs[slot].1
    }

    /// The protection mask (`SessionOptions::protection_mask`): one byte per pixel, 0 interpolates, anything else is
    /// taken from the source frames; applies from the next pair. The camera warp keeps the protected pixels in place
    /// and leaves them out of its shift search, from the next source frame.
    pub fn write_mask(&self, gpu: &Gpu, mask: &[u8]) -> Result<()> {
        self.gen.write_mask(gpu, mask)?;
        if let Some(auto) = &self.auto_tiers {
            *auto.mask.borrow_mut() = Some(mask.to_vec());
        }
        let blocks = crate::warp::host_blocks(self.gen.opts.w, self.gen.opts.h, mask);
        if let Some(w) = &self.warp {
            w.set_host_mask(gpu, Some(&blocks));
        }
        *self.host_blocks.borrow_mut() = Some(blocks);
        Ok(())
    }

    /// Frames to push before the first interval can be generated (realtime 2, video 3).
    pub fn warmup(&self) -> usize {
        self.gen.warmup()
    }

    /// The newest pushed frame's slot.
    pub fn last_pushed(&self) -> Option<usize> {
        self.pushed.back().map(|(s, _)| *s)
    }

    /// The slot to write the next source frame into: round robin over the ring, never one the generator still
    /// reads. `in_use` says which slots the host still needs (queued for presentation); with a ring sized by the
    /// Pacer's `history_frames` there is always a free one.
    pub fn next_input(&mut self, in_use: impl Fn(usize) -> bool) -> Option<usize> {
        let n = self.gen.ins.len();
        for i in 0..n {
            let s = (self.next_in + i) % n;
            if self.gen.has_input(s) && !self.pushed.iter().any(|(p, _)| *p == s) && !in_use(s) {
                self.next_in = (s + 1) % n;
                return Some(s);
            }
        }
        None
    }

    /// Classifies the pair (`previous`, `slot`) before it is pushed: the kind the Pacer wants with the frame. None
    /// when the Stream has no classifier or every readback is in flight; the host then takes the pair as motion.
    pub fn classify(&mut self, gpu: &Gpu, previous: usize, slot: usize) -> Option<Readback<Classification>> {
        let c = self.classifier.as_mut()?;
        let (a, b) = (&self.gen.ins[previous].1, &self.gen.ins[slot].1);
        match c.begin(gpu, (previous, a), (slot, b)) {
            Some(r) => {
                self.counters.classified += 1;
                Some(r)
            }
            None => {
                self.counters.classify_busy += 1;
                None
            }
        }
    }

    /// The host wrote the newest source frame into `slot` with timestamp `pts` (its own units, usually media
    /// milliseconds): runs the pair stage.
    pub fn push(&mut self, gpu: &Gpu, slot: usize, pts: f64) -> Result<Push> {
        self.push_ex(gpu, slot, pts, false).map(|(p, _)| p)
    }

    /// `push` with the pair submitted under timestamp queries: the run to await for its GPU milliseconds (the
    /// Pacer's `cost_sample`); None without timestamps, or when no pair ran.
    pub fn push_timed(&mut self, gpu: &Gpu, slot: usize, pts: f64) -> Result<(Push, Option<TimedRun>)> {
        self.push_ex(gpu, slot, pts, true)
    }

    fn push_ex(&mut self, gpu: &Gpu, slot: usize, pts: f64, timed: bool) -> Result<(Push, Option<TimedRun>)> {
        let (info, run) =
            if timed { self.gen.push_slot_timed(gpu, slot)? } else { (self.gen.push_slot(gpu, slot)?, None) };
        if self.pushed.back().is_some() {
            self.counters.pairs += 1;
        }
        self.note_pushed(gpu, slot, pts);
        let interval = info.ready.then(|| {
            let i = self.pushed.iter().position(|(s, _)| *s == info.base_slot).unwrap_or(0);
            let (base, start_pts) = self.pushed[i];
            let end_pts = self.pushed.get(i + 1).map_or(pts, |(_, p)| *p);
            Interval { start_pts, end_pts, base }
        });
        self.interval = interval;
        Ok((Push { interval, stats_pending: self.gen.has_pending_stats() }, run))
    }

    fn note_pushed(&mut self, gpu: &Gpu, slot: usize, pts: f64) {
        self.counters.pushes += 1;
        if let Some(c) = self.classifier.as_mut() {
            c.pushed(slot);
        }
        self.pushed.push_back((slot, pts));
        while self.pushed.len() > 3 {
            self.pushed.pop_front();
        }
        self.in_pts.insert(slot, pts);
        if let Some(w) = &mut self.warp {
            w.frame(gpu, (in_key(slot), &self.gen.ins[slot].1), pts);
        }
    }

    /// `push` for a frame nothing will be generated before: the Pacer's `wants_pair` said so after `source_frame` (a
    /// cut, a held frame, a factor of 1, a pair the GPU has no time for). The pair stage is left out, which is most
    /// of what a source frame costs; only the static protection's counters run, so later frames come out as they
    /// would have. Until the next push `generate` answers `SourceIsEnough`. In video mode every pair feeds the
    /// cadence statistics: there this is `push`.
    pub fn push_idle(&mut self, gpu: &Gpu, slot: usize, pts: f64) -> Result<Push> {
        if self.opts.mode == Mode::Video {
            return self.push(gpu, slot, pts);
        }
        self.gen.push_slot_idle(gpu, slot)?;
        if self.pushed.back().is_some() {
            self.counters.pairs_idle += 1;
        }
        self.note_pushed(gpu, slot, pts);
        self.interval = None;
        Ok(Push { interval: None, stats_pending: false })
    }

    /// Video + cadence: the pending statistics readback; await `finish` and pass the result to `set_stats`.
    pub fn take_stats(&mut self) -> Option<PendingPairStats> {
        self.gen.take_stats()
    }

    pub fn set_stats(&mut self, st: FinishedPairStats) {
        self.gen.set_stats(st);
    }

    /// Native: block for the pending statistics.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn resolve_stats(&mut self, gpu: &Gpu) -> Result<()> {
        self.gen.resolve_stats(gpu)
    }

    /// Whether the real slot of the current interval is replaced by a synthesised frame (video + cadence).
    pub fn real_replaced(&self) -> bool {
        self.gen.real_replaced()
    }

    /// The cadence decision for phase `t` (diagnostics).
    pub fn retime(&self, t: f32) -> Option<Retime> {
        self.gen.retime(t)
    }

    /// Phase `t` of the current interval into output slot `out`.
    pub fn generate(&mut self, gpu: &Gpu, t: f32, out: usize) -> Result<Generated> {
        self.generate_ex(gpu, t, out, false).map(|(g, _)| g)
    }

    /// `generate` with the work submitted under timestamp queries: the run to await for its GPU milliseconds; None
    /// without timestamps, when nothing was written, or for a cadence composite (two mids and a mask).
    pub fn generate_timed(&mut self, gpu: &Gpu, t: f32, out: usize) -> Result<(Generated, Option<TimedRun>)> {
        self.generate_ex(gpu, t, out, true)
    }

    fn interval_is_held(&self) -> bool {
        let end = self.interval.and_then(|i| {
            let at = self.pushed.iter().position(|(s, _)| *s == i.base)?;
            self.pushed.get(at + 1).map(|(s, _)| *s)
        });
        let classified = match (&self.classifier, end) {
            (Some(c), Some(end)) => c.held(end),
            _ => false,
        };
        classified || self.gen.held()
    }

    fn generate_ex(&mut self, gpu: &Gpu, t: f32, out: usize, timed: bool) -> Result<(Generated, Option<TimedRun>)> {
        // a held interval the cadence does not re-time would only generate copies of the frame the host already has
        let copy = t > 0.0 && self.opts.mode == Mode::Video && self.interval_is_held() && self.gen.retime(t).is_none();
        let cam = self.middle_camera(gpu, t);
        self.gen.set_camera(cam);
        if let Some(w) = &self.warp {
            self.gen.set_contrail_gate(gpu, w.report().on);
        }
        let (written, run) = if copy {
            (false, None)
        } else if timed {
            self.gen.generate_timed(gpu, t, out)?
        } else {
            (self.gen.generate(gpu, t, out)?, None)
        };
        if written {
            if let Some(i) = self.interval {
                self.out_pts.insert(out, i.start_pts + t as f64 * (i.end_pts - i.start_pts));
            }
            if t <= 0.0 {
                self.counters.retimed += 1;
            } else {
                self.counters.mids += 1;
            }
            Ok((Generated::Written, run))
        } else {
            self.counters.source_enough += 1;
            Ok((Generated::SourceIsEnough, run))
        }
    }

    /// `WarpOptions::middles`: the fast render's camera correction for phase `t` of the current interval, zeros when
    /// there is none.
    fn middle_camera(&mut self, gpu: &Gpu, t: f32) -> [f32; 4] {
        if t <= 0.0 || self.opts.mode != Mode::Realtime {
            return [0.0; 4];
        }
        let (Some(i), Some(w)) = (self.interval, self.warp.as_mut().filter(|w| w.options().middles)) else {
            return [0.0; 4];
        };
        match w.decide_middle(gpu, i.start_pts, i.end_pts, t as f64) {
            Some(((cx, cy), (gx, gy))) => [cx as f32, cy as f32, gx as f32, gy as f32],
            None => [0.0; 4],
        }
    }

    /// GPU time of one more generated frame of the current pair (realtime, timestamp queries).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn frame_cost_ms(&self, gpu: &Gpu, out: usize) -> Option<f64> {
        self.gen.frame_cost_ms(gpu, out)
    }

    /// GPU time of the pair stage (realtime, timestamp queries).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn pair_cost_ms(&self, gpu: &Gpu) -> Option<f64> {
        self.gen.pair_cost_ms(gpu)
    }

    /// Compiles every kernel the stream runs before the first real frame: the warm-up pushes and one mid on its own
    /// slots (added when missing), then `reset`. Browsers compile pipelines on first use, which stalls playback; a
    /// host calls this and awaits the queue before playback. With `precise_motion` auto it also settles precise
    /// motion on native (`settle_precise`); in a browser the host awaits `settle_precise` after it.
    pub fn warm_up(&mut self, gpu: &Gpu) -> Result<()> {
        self.warm_up_runs(gpu)?;
        #[cfg(not(target_arch = "wasm32"))]
        if self.auto_tiers.is_some() {
            return pollster::block_on(self.settle_precise(gpu));
        }
        self.reset();
        Ok(())
    }

    /// `precise_motion` auto: measures the precise pair on the warm-up frames and keeps precise motion when it fits
    /// `precise_budget_ms`, else rebuilds the generator with the plain pair stage, the slots and the mask kept, and
    /// warms that up. Ends with `reset`. Nothing to do for the other settings or once settled. `precise_probe` and
    /// `precise_settle` are its two halves, for a host that must not hold the stream while the GPU time comes back.
    pub async fn settle_precise(&mut self, gpu: &Gpu) -> Result<()> {
        let mut ramp = PRECISE_PROBE_RAMP_MS;
        while let Some(steps) = self.precise_probe(gpu)? {
            let budget = self.probe_budget_ms();
            let ms = gpu.gpu_time_for_budget_ms_async(&steps, PRECISE_PROBE_RUNS, budget, ramp).await;
            ramp = 0.0;
            self.precise_settle(gpu, ms)?;
        }
        Ok(())
    }

    /// What a source frame costs at x2 on the current stage (the pair stage, the t-dependent network and one frame),
    /// to time for `precise_settle` (as `Gpu::gpu_time_for_budget_ms_async` times it against `probe_budget_ms`, with
    /// `PRECISE_PROBE_RAMP_MS` for the first stage), after warm-up pushes when the stream holds none; None when there
    /// is nothing to settle.
    pub fn precise_probe(&mut self, gpu: &Gpu) -> Result<Option<Vec<Step>>> {
        if self.auto_tiers.is_none() {
            return Ok(None);
        }
        if self.gen.frames_held() < 2 {
            self.warm_up_runs(gpu)?;
        }
        let out = match (0..self.gen.outs.len()).find(|&o| self.gen.has_output(o)) {
            Some(o) => o,
            None => self.gen.add_output(gpu),
        };
        Ok(self.gen.last_source_frame_steps(gpu, out))
    }

    /// The budget `precise_settle` holds the time of `precise_probe`'s pair to, 0 when nothing is left to settle; on
    /// the full precise stage only `PRECISE_FULL_BUDGET_SHARE` of `precise_budget_ms`.
    pub fn probe_budget_ms(&self) -> f64 {
        let o = &self.gen.opts;
        let full = o.precise && crate::options::precise_full_internal(o.w, o.h) == Some((o.iw, o.ih));
        let share = if full { crate::options::PRECISE_FULL_BUDGET_SHARE } else { 1.0 };
        self.auto_tiers.as_ref().map_or(0.0, |a| a.budget_ms * share)
    }

    /// Settles the auto settings with the GPU time of the pair, `ms` (NaN when the device cannot measure). Within the
    /// budget (`probe_budget_ms`) the stage stays. Over it, the next cheaper stage of `SessionOptions::tiers` is built
    /// and timed again (`precise_probe` has its pair): precise motion on the 800-line rung after the frame's own size,
    /// with two refinements after three, then the plain stage with two passes and with one, and the leaner ones after.
    /// The cheapest stage stays untimed, and a device that cannot measure goes there at once.
    pub fn precise_settle(&mut self, gpu: &Gpu, ms: f64) -> Result<()> {
        let budget = self.probe_budget_ms();
        let Some(mut auto) = self.auto_tiers.take() else { return Ok(()) };
        self.precise_pair_ms = Some(ms);
        // NaN does not fit either
        if ms <= budget {
            self.reset();
            return Ok(());
        }
        let next = if ms.is_finite() { auto.rest.pop_front() } else { auto.rest.pop_back() };
        let Some(tex) = next else {
            self.reset();
            return Ok(());
        };
        let mut gen = GenTex::new(gpu, auto.model.blob(), auto.model.ops(), tex, auto.tune.as_ref())?;
        gen.take_slots(&mut self.gen);
        if let Some(mask) = auto.mask.borrow().as_deref() {
            gen.write_mask(gpu, mask)?;
        }
        self.gen = gen;
        self.warm_up_runs(gpu)?;
        if ms.is_finite() && !auto.rest.is_empty() {
            self.auto_tiers = Some(auto);
        } else {
            self.reset();
        }
        Ok(())
    }

    /// `warm_up` without its `reset`.
    fn warm_up_runs(&mut self, gpu: &Gpu) -> Result<()> {
        let need = self.warmup();
        let live = |g: &GenTex| (0..g.ins.len()).filter(|&s| g.has_input(s)).collect::<Vec<_>>();
        while live(&self.gen).len() < need {
            self.gen.add_input(gpu);
        }
        let out = match (0..self.gen.outs.len()).find(|&o| self.gen.has_output(o)) {
            Some(o) => o,
            None => self.gen.add_output(gpu),
        };
        for &i in &live(&self.gen)[..need] {
            self.gen.push_slot(gpu, i)?;
        }
        self.gen.take_stats();
        self.gen.generate(gpu, 0.5, out)?;
        Ok(())
    }

    /// A seek, a decoder gap, a new source: forget the frames, keep the plans (and the camera warp's calibration).
    pub fn reset(&mut self) {
        self.counters.resets += 1;
        self.gen.reset_history();
        self.pushed.clear();
        self.interval = None;
        if let Some(c) = &self.classifier {
            c.forget_history();
        }
        if let Some(w) = &mut self.warp {
            w.break_pair();
        }
    }

    /// Mouse counts at time `t`, as the game receives them (relative input). `t` is on the clock of `push`'s
    /// timestamps, so those must be the frames' arrival times on the host's clock in milliseconds: the camera warp
    /// learns from the two together how many pixels a count turns the picture and how late the picture shows it. The
    /// first call starts the warp; a host that never calls it runs none of it.
    pub fn mouse(&mut self, gpu: &Gpu, t: f64, dx: f64, dy: f64) {
        let (w, h) = (self.gen.opts.w, self.gen.opts.h);
        let (opts, host) = (self.warp_opts, &self.host_blocks);
        let warp = self.warp.get_or_insert_with(|| {
            let warp = CameraWarp::new(gpu, w, h, opts);
            warp.set_host_mask(gpu, host.borrow().as_deref());
            warp
        });
        warp.mouse(t, dx, dy);
    }

    /// The camera warp's options, at any time: before the first mouse input they wait for the warp to start.
    pub fn set_warp_options(&mut self, gpu: &Gpu, opts: WarpOptions) -> Result<()> {
        opts.validate()?;
        if let Some(w) = &mut self.warp {
            w.set_options(gpu, opts);
        }
        self.warp_opts = opts;
        Ok(())
    }

    pub fn warp_options(&self) -> &WarpOptions {
        &self.warp_opts
    }

    /// Whether the host has the mouse captured (relative input turning a game camera) or released (a cursor on
    /// screen, a menu): released holds the camera warp off at once.
    pub fn set_mouse_captured(&mut self, captured: bool) {
        if let Some(w) = &mut self.warp {
            w.set_captured(captured);
        }
    }

    /// The camera warp, once started by `mouse` (its options, measurements and calibration).
    pub fn camera_warp(&mut self) -> Option<&mut CameraWarp> {
        self.warp.as_mut()
    }

    /// The frame about to be presented at `now` (the clock of `mouse`), turned by the camera motion the mouse made
    /// since the moment it shows, into output slot `out`; present `out` then. False when nothing was written (the warp
    /// is off: no mouse input, a released mouse, a picture that does not follow the mouse, a turn under a quarter
    /// pixel): present the frame as it is. `out` may be the frame's own output slot; once written it is not turned
    /// again (a frame presented twice is turned again from where it came from).
    pub fn warp(&mut self, gpu: &Gpu, frame: Shown, out: usize, now: f64) -> Result<bool> {
        anyhow::ensure!(out < self.gen.outs.len(), "output slot {out} does not exist");
        let Some(w) = self.warp.as_mut() else { return Ok(false) };
        let t_frame = match frame {
            Shown::Input(slot) => self.in_pts.get(&slot),
            Shown::Output(slot) => self.out_pts.get(&slot),
        };
        let Some(&t_frame) = t_frame else { return Ok(false) };
        let Some(shift) = w.decide(gpu, t_frame, now) else { return Ok(false) };
        let dst = (out_key(out), &self.gen.outs[out].1);
        match frame {
            Shown::Input(slot) => {
                anyhow::ensure!(slot < self.gen.ins.len(), "input slot {slot} does not exist");
                w.render_into(gpu, (in_key(slot), &self.gen.ins[slot].1), dst, shift);
            }
            Shown::Output(slot) if slot != out => {
                anyhow::ensure!(slot < self.gen.outs.len(), "output slot {slot} does not exist");
                w.render_into(gpu, (out_key(slot), &self.gen.outs[slot].1), dst, shift);
            }
            Shown::Output(slot) => {
                let turned = w.render_shift(gpu, (out_key(slot), &self.gen.outs[slot].1), shift);
                let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                enc.copy_texture_to_texture(
                    turned.as_image_copy(),
                    self.gen.outs[out].0.as_image_copy(),
                    turned.size(),
                );
                gpu.queue.submit(Some(enc.finish()));
            }
        }
        // `out` now holds a turned frame: turning it again would turn it twice
        self.out_pts.remove(&out);
        self.counters.warped += 1;
        Ok(true)
    }

    pub fn counters(&self) -> &StreamCounters {
        &self.counters
    }

    pub fn report(&self) -> StreamReport {
        let o = &self.gen.opts;
        StreamReport {
            mode: self.opts.mode,
            cadence: self.gen.cadence(),
            width: o.w,
            height: o.h,
            internal_width: o.iw,
            internal_height: o.ih,
            k: o.k,
            repair: o.repair,
            inputs: self.gen.ins.len(),
            outputs: self.gen.outs.len(),
            pushed: self.pushed.len(),
            counters: self.counters.clone(),
            camera_warp: self.warp.as_ref().map(|w| w.report()),
            precise_motion: o.precise,
            precise_pair_ms: self.precise_pair_ms,
            precise_iterations: if o.precise { o.precise_iterations } else { 0 },
            refine: o.refine,
            static_cell: if !o.keep_static {
                0
            } else if o.static_half {
                2
            } else {
                1
            },
            blend: self.gen.sess[0].blend(),
            pin: self.gen.sess[0].net.pin,
            contrail: self.gen.sess[0].contrail_bends(),
        }
    }
}

// Bind-group ids of the camera warp: inputs and outputs in one space.
fn in_key(slot: usize) -> usize {
    2 * slot
}

fn out_key(slot: usize) -> usize {
    2 * slot + 1
}
