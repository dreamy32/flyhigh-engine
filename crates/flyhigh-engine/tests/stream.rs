use flyhigh_engine::api::Engine;
use flyhigh_engine::gen_tex::TexOptions;
use flyhigh_engine::gpu::readback::Readback;
use flyhigh_engine::stream::classify::{Before, Classification, Movement, Thresholds, GRID};
use flyhigh_engine::stream::{Generated, HeldFrames, IntervalKind, Mode, Stream, StreamOptions};
use std::path::PathBuf;

const W: u32 = 256;
const H: u32 = 192;

#[test]
fn classification_thresholds_are_pure() {
    let th = Thresholds {
        cut_mean: Some(0.08),
        hold_mean: Some(0.0033),
        hold_max: 0.06,
        step_after_hold: true,
        burst: true,
    };
    let cells = GRID.0 * GRID.1;
    let identical = Classification::from_stats(0, 0, cells, &th);
    assert_eq!((identical.kind, identical.black), (IntervalKind::Hold, true));
    let cut = Classification::from_stats(cells * 765 / 5, 765, cells, &th);
    assert_eq!(cut.kind, IntervalKind::Cut, "a mean difference of 0.2 is a cut");
    let motion = Classification::from_stats(cells * 20, 400, cells, &th);
    assert_eq!(motion.kind, IntervalKind::Motion);
    assert!((motion.motion - 20.0).abs() < 0.01, "the Pacer's motion units are the mean cell difference");
    let noise = Classification::from_stats(cells, 30, cells, &th);
    assert_eq!(noise.kind, IntervalKind::Hold, "codec noise on a held frame stays a hold");
    let off = Thresholds { cut_mean: None, hold_mean: None, hold_max: 0.0, step_after_hold: false, burst: false };
    assert_eq!(Classification::from_stats(cells * 765, 765, cells, &off).kind, IntervalKind::Motion);
    // a cut: textured tiles found nowhere in the other frame, scattered all over, and out of line with earlier pairs
    let moved = |lost, astray| Movement {
        lost,
        astray,
        textured: 1.0,
        lost_textured: lost,
        astray_textured: astray,
        tile_luma: 80,
        gained: 12.0,
        darkened: 10.0,
    };
    let none = Before::default();
    let action = none.then(&cut, &moved(0.2, 0.3));
    assert_eq!(
        cut.with_movement(&moved(0.2, 0.3), &none, &th).kind,
        IntervalKind::Motion,
        "action out of a still shot"
    );
    assert_eq!(cut.with_movement(&moved(0.7, 0.3), &action, &th).kind, IntervalKind::Motion, "a fast zoom");
    assert_eq!(cut.with_movement(&moved(0.2, 0.6), &action, &th).kind, IntervalKind::Motion, "a turning background");
    assert_eq!(cut.with_movement(&moved(0.6, 0.65), &action, &th).kind, IntervalKind::Cut, "a cut in the action");
    assert_eq!(cut.with_movement(&moved(0.5, 0.35), &none, &th).kind, IntervalKind::Cut, "a cut out of a still shot");
    assert_eq!(cut.with_movement(&moved(0.5, 0.35), &action, &th).kind, IntervalKind::Motion, "the same, mid action");
    let later = (0..3).fold(action, |b, _| b.then(&motion, &moved(0.0, 0.0)));
    assert_eq!(cut.with_movement(&moved(0.5, 0.35), &later, &th).kind, IntervalKind::Cut, "the action is over");
    // two figures on black: the black tiles are found anywhere and do not count
    let on_black = Movement {
        lost: 0.1,
        astray: 0.05,
        textured: 0.1,
        lost_textured: 1.0,
        astray_textured: 0.5,
        ..moved(0.0, 0.0)
    };
    assert_eq!(cut.with_movement(&on_black, &action, &th).kind, IntervalKind::Cut);
    assert_eq!(cut.with_movement(&on_black, &action, &th).lost, 1.0, "the shares reported are those of textured tiles");
    assert_eq!(motion.with_movement(&moved(0.6, 0.65), &none, &th).kind, IntervalKind::Motion);
    assert_eq!(noise.with_movement(&moved(0.0, 0.0), &none, &th).kind, IntervalKind::Hold);
    // a flash goes one way and is found nowhere; a bright shape that moves darkens what it left
    let step = Classification::from_stats(cells * 765 / 20, 400, cells, &th);
    let flash = Movement { lost: 0.2, tile_luma: 64, gained: 12.0, ..Movement::default() };
    let clear = Movement { gained: 0.0, darkened: 12.0, ..flash };
    assert_eq!(step.kind, IntervalKind::Motion, "a mean difference of 0.05 is under the cut threshold");
    let onset = step.with_movement(&flash, &none, &th);
    assert_eq!(onset.kind, IntervalKind::Cut);
    let lit = none.then(&onset, &flash);
    assert_eq!(step.with_movement(&clear, &lit, &th).kind, IntervalKind::Cut, "the frame after the flash");
    assert_eq!(
        step.with_movement(&flash, &none.then(&step, &moved(0.2, 0.2)), &th).kind,
        IntervalKind::Cut,
        "in a pan"
    );
    assert_eq!(step.with_movement(&flash, &lit, &th).kind, IntervalKind::Motion, "the next step of a fade");
    assert_eq!(cut.with_movement(&Movement { lost: 1.0, ..flash }, &lit, &th).kind, IntervalKind::Cut, "far brighter");
    assert_eq!(step.with_movement(&Movement { darkened: 4.0, ..flash }, &none, &th).kind, IntervalKind::Motion);
    assert_eq!(step.with_movement(&Movement { lost: 0.1, ..flash }, &none, &th).kind, IntervalKind::Motion);
    assert_eq!(step.with_movement(&Movement { tile_luma: 16, ..flash }, &none, &th).kind, IntervalKind::Motion);
    assert_eq!(step.with_movement(&flash, &none, &off).kind, IntervalKind::Motion);
    // lightning redrawn in every frame looks like a cut every other pair: after two such pairs the shot is a burst
    let bolt = moved(0.7, 0.6);
    let first = cut.with_movement(&bolt, &none, &th);
    assert_eq!(first.kind, IntervalKind::Cut, "the first is a cut");
    let one = none.then(&first, &bolt).then(&motion, &moved(0.1, 0.1));
    let second = cut.with_movement(&bolt, &one, &th);
    assert_eq!(second.kind, IntervalKind::Cut, "a second is too");
    let burst = one.then(&second, &bolt);
    let third = cut.with_movement(&bolt, &burst, &th);
    assert_eq!(third.kind, IntervalKind::Motion, "then the shot is smoothed throughout");
    assert!(third.sudden, "and still counts towards the burst");
    let realtime = Thresholds { burst: false, ..th };
    assert_eq!(cut.with_movement(&bolt, &burst, &realtime).kind, IntervalKind::Cut, "realtime capture has no bursts");
    assert_eq!(cut.with_movement(&moved(0.9, 0.7), &burst, &th).kind, IntervalKind::Cut, "a new picture still cuts");
    let calm = (0..8).fold(burst.then(&third, &bolt), |b, _| b.then(&motion, &moved(0.1, 0.1)));
    assert_eq!(cut.with_movement(&bolt, &calm, &th).kind, IntervalKind::Cut, "the burst is over");
    let after = step.with_movement(&clear, &lit, &th);
    let flashed = lit.then(&after, &clear);
    assert_eq!(
        cut.with_movement(&moved(0.6, 0.65), &flashed, &th).kind,
        IntervalKind::Cut,
        "a flash is one run, not a burst"
    );
    assert_eq!(motion.after_hold(true, &th).kind, IntervalKind::Cut);
    assert_eq!(motion.after_hold(false, &th).kind, IntervalKind::Motion);
    assert_eq!(noise.after_hold(true, &th).kind, IntervalKind::Hold);
    assert_eq!(motion.after_hold(true, &off).kind, IntervalKind::Motion);
}

fn engine() -> Option<Engine> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models");
    match Engine::load(&dir) {
        Ok(e) => Some(e),
        Err(e) if format!("{e:#}").contains("shader-f16") || format!("{e:#}").contains("adapter") => {
            eprintln!("skipped: {e:#}");
            None
        }
        Err(e) => panic!("engine: {e:#}"),
    }
}

#[test]
#[ignore = "requires a GPU"]
fn precise_auto_keeps_precise_motion_within_its_budget_only() {
    use flyhigh_engine::{Internal, Model, PreciseMotion, SessionOptions};
    let e = engine().expect("a GPU is required for this test");
    let core = flyhigh_engine::Engine::from_shared(e.gpu.clone());
    let model =
        Model::from_dir(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models")).unwrap();
    // above 960 px for precise motion to apply, a small internal size for a software adapter
    let (w, h) = (1408, 320);
    let open = |budget_ms| {
        let session = SessionOptions {
            internal: Internal::Size(704, 160),
            fast_render: true,
            linear_t: true,
            protection_mask: true,
            precise_motion: PreciseMotion::Auto,
            precise_budget_ms: budget_ms,
            ..SessionOptions::new(w, h)
        };
        Stream::open(&core, &model, &session, &StreamOptions { inputs: 0, outputs: 0, ..Default::default() }).unwrap()
    };

    let mut s = open(1e-6);
    let host = e.gpu.input_texture(w, h);
    let slot = s.add_input_texture(host.clone()).unwrap();
    let mask = vec![0u8; (w * h) as usize];
    s.write_mask(&e.gpu, &mask).unwrap();
    s.warm_up(&e.gpu).unwrap();
    let r = s.report();
    assert!(!r.precise_motion, "a pair past the budget gives precise motion up");
    assert!(r.precise_pair_ms.is_some(), "after measuring it");
    assert!(s.has_input(slot) && s.gen().ins[slot].0 == host, "the host's texture keeps its slot");
    let (other, out) = (s.add_input(&e.gpu), s.add_output(&e.gpu));
    s.push(&e.gpu, slot, 0.0).unwrap();
    s.push(&e.gpu, other, 16.7).unwrap();
    assert!(s.generate(&e.gpu, 0.5, out).is_ok(), "and the rebuilt stream generates");

    let mut s = open(1e6);
    s.warm_up(&e.gpu).unwrap();
    let r = s.report();
    assert_eq!(
        r.precise_motion, e.gpu.timestamps,
        "within the budget precise motion stays, where the device can time it"
    );
    assert_eq!(r.precise_iterations, if e.gpu.timestamps { 3 } else { 0 }, "with three iterations");

    // the steps, with the pair times given instead of measured
    let stage =
        |s: &Stream| (s.report().precise_motion, s.report().precise_iterations, s.report().k, s.report().refine);
    let mut s = open(4.0);
    assert_eq!(stage(&s), (true, 3, 1, true), "three refinements first");
    assert!(s.precise_probe(&e.gpu).unwrap().is_some());
    s.precise_settle(&e.gpu, 9.0).unwrap();
    assert_eq!(stage(&s), (true, 2, 1, true), "over the budget: two refinements");
    assert!(s.precise_probe(&e.gpu).unwrap().is_some(), "timed again");
    s.precise_settle(&e.gpu, 5.0).unwrap();
    assert_eq!(stage(&s), (false, 0, 2, true), "still over: the plain stage with two passes");
    assert!(s.precise_probe(&e.gpu).unwrap().is_some(), "timed again");
    s.precise_settle(&e.gpu, 4.5).unwrap();
    assert_eq!(stage(&s), (false, 0, 1, true), "with one");
    assert!(s.precise_probe(&e.gpu).unwrap().is_some(), "timed again");
    s.precise_settle(&e.gpu, 4.2).unwrap();
    assert_eq!(
        stage(&s),
        (false, 0, 1, false),
        "and one without the residual head, the cheapest at a fixed size, untimed"
    );
    assert!(s.precise_probe(&e.gpu).unwrap().is_none(), "settled");
    let mut s = open(4.0);
    assert!(s.precise_probe(&e.gpu).unwrap().is_some());
    s.precise_settle(&e.gpu, 3.0).unwrap();
    assert_eq!(stage(&s), (true, 3, 1, true), "a pair within the budget keeps three");
    let mut s = open(4.0);
    assert!(s.precise_probe(&e.gpu).unwrap().is_some());
    s.precise_settle(&e.gpu, f64::NAN).unwrap();
    assert_eq!(stage(&s), (false, 0, 1, false), "nothing measured: the cheapest stage at once");

    // a host that remembers two refinements starts there
    let session = SessionOptions {
        internal: Internal::Size(704, 160),
        fast_render: true,
        linear_t: true,
        precise_motion: PreciseMotion::Auto,
        precise_iterations: 2,
        ..SessionOptions::new(w, h)
    };
    let mut s =
        Stream::open(&core, &model, &session, &StreamOptions { inputs: 0, outputs: 0, ..Default::default() }).unwrap();
    assert_eq!(stage(&s), (true, 2, 1, true), "two refinements first");
    assert!(s.precise_probe(&e.gpu).unwrap().is_some());
    s.precise_settle(&e.gpu, 9.0).unwrap();
    assert_eq!(stage(&s), (false, 0, 2, true), "over the budget: the plain stage");
    assert!(SessionOptions { precise_iterations: 4, ..session }.validate().is_err(), "at most three");

    // k auto alone, on a frame precise motion does not apply to
    let plain = |k| {
        let session = SessionOptions { k, fast_render: true, linear_t: true, ..SessionOptions::new(W, H) };
        Stream::open(&core, &model, &session, &StreamOptions::default()).unwrap()
    };
    let mut s = plain(0);
    assert_eq!(stage(&s), (false, 0, 2, true), "two passes first");
    assert!(s.precise_probe(&e.gpu).unwrap().is_some());
    s.precise_settle(&e.gpu, 9.0).unwrap();
    assert_eq!(stage(&s), (false, 0, 1, true), "one over the budget");
    assert!(s.precise_probe(&e.gpu).unwrap().is_some());
    s.precise_settle(&e.gpu, 9.0).unwrap();
    assert_eq!(stage(&s), (false, 0, 1, false), "then without the residual head");
    let out = s.add_output(&e.gpu);
    let (a, b) = (s.add_input(&e.gpu), s.add_input(&e.gpu));
    s.push(&e.gpu, a, 0.0).unwrap();
    s.push(&e.gpu, b, 16.7).unwrap();
    assert!(s.generate(&e.gpu, 0.5, out).is_ok(), "which generates");
    assert_eq!(stage(&plain(3)), (false, 0, 3, true), "a k the host gives stays");
}

#[test]
#[ignore = "requires a GPU"]
fn precise_auto_tries_the_frames_own_size_within_half_the_budget() {
    use flyhigh_engine::{Model, PreciseMotion, SessionOptions};
    let e = engine().expect("a GPU is required for this test");
    let core = flyhigh_engine::Engine::from_shared(e.gpu.clone());
    let model =
        Model::from_dir(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models")).unwrap();
    // above 800 lines: precise motion's own rung is below the frame
    let (w, h) = (1280, 864);
    let open = || {
        let session = SessionOptions {
            fast_render: true,
            linear_t: true,
            precise_motion: PreciseMotion::Auto,
            precise_budget_ms: 4.0,
            ..SessionOptions::new(w, h)
        };
        Stream::open(&core, &model, &session, &StreamOptions { inputs: 0, outputs: 0, ..Default::default() }).unwrap()
    };
    let stage = |s: &Stream| {
        let r = s.report();
        (r.precise_motion, r.precise_iterations, r.internal_width, r.internal_height)
    };
    let mut s = open();
    assert_eq!(stage(&s), (true, 3, 1280, 864), "the frame's own size first");
    assert_eq!(s.probe_budget_ms(), 2.0, "held to half the budget");
    assert!(s.precise_probe(&e.gpu).unwrap().is_some());
    s.precise_settle(&e.gpu, 3.0).unwrap();
    assert_eq!(stage(&s), (true, 3, 1184, 800), "within the budget but not half of it: the 800-line rung");
    assert_eq!(s.probe_budget_ms(), 4.0, "with the whole budget");
    assert!(s.precise_probe(&e.gpu).unwrap().is_some());
    s.precise_settle(&e.gpu, 3.0).unwrap();
    assert_eq!(stage(&s), (true, 3, 1184, 800), "which stays");
    let mut s = open();
    assert!(s.precise_probe(&e.gpu).unwrap().is_some());
    s.precise_settle(&e.gpu, 1.5).unwrap();
    assert_eq!(stage(&s), (true, 3, 1280, 864), "a GPU with room keeps the frame's own size");
    let (a, b, out) = (s.add_input(&e.gpu), s.add_input(&e.gpu), s.add_output(&e.gpu));
    s.push(&e.gpu, a, 0.0).unwrap();
    s.push(&e.gpu, b, 16.7).unwrap();
    assert!(s.generate(&e.gpu, 0.5, out).is_ok(), "and generates");
}

#[test]
#[ignore = "requires a GPU"]
fn k_auto_halves_static_protection_below_one_pass() {
    use flyhigh_engine::{Internal, Model, PreciseMotion, SessionOptions};
    let e = engine().expect("a GPU is required for this test");
    let core = flyhigh_engine::Engine::from_shared(e.gpu.clone());
    let model =
        Model::from_dir(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models")).unwrap();
    let (w, h) = (704, 160);
    let session = SessionOptions {
        internal: Internal::Size(352, 80),
        fast_render: true,
        linear_t: true,
        precise_motion: PreciseMotion::Off,
        precise_budget_ms: 4.0,
        ..SessionOptions::new(w, h)
    };
    let mut s =
        Stream::open(&core, &model, &session, &StreamOptions { inputs: 0, outputs: 0, ..Default::default() }).unwrap();
    let stage = |s: &Stream| (s.report().k, s.report().refine, s.report().static_cell);
    assert_eq!(stage(&s), (2, true, 1));
    for want in [(1, true, 1), (1, false, 1), (1, false, 2)] {
        assert!(s.precise_probe(&e.gpu).unwrap().is_some());
        s.precise_settle(&e.gpu, 9.0).unwrap();
        assert_eq!(stage(&s), want, "over the budget: the next stage");
    }
    assert!(s.precise_probe(&e.gpu).unwrap().is_none(), "static protection on 2 x 2 cells is the cheapest here");
    let (a, b, out) = (s.add_input(&e.gpu), s.add_input(&e.gpu), s.add_output(&e.gpu));
    s.push(&e.gpu, a, 0.0).unwrap();
    s.push(&e.gpu, b, 16.7).unwrap();
    assert!(s.generate(&e.gpu, 0.5, out).is_ok(), "and it generates");
}

#[test]
#[ignore = "requires a GPU"]
fn a_dropped_stream_frees_its_gpu_resources_at_once() {
    let e = engine().expect("a GPU is required for this test");
    let open = || Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &StreamOptions::default(), None).unwrap();
    let live = || {
        let c = e.gpu.device.get_internal_counters();
        (c.hal.buffers.read(), c.hal.buffer_memory.read(), c.hal.texture_memory.read())
    };
    let warmed = || {
        let mut s = open();
        s.warm_up(&e.gpu).unwrap();
        s
    };
    drop(warmed());
    let before = live();
    // wgpu counts bytes on Vulkan and DX12 only; on Metal the number of buffers is compared
    assert!(before.1 > 0 || cfg!(target_vendor = "apple"), "wgpu counts its memory (the `counters` feature)");
    for _ in 0..3 {
        drop(open());
        assert_eq!(live(), before, "a stream dropped before its first submission leaves nothing behind");
        drop(warmed());
        assert_eq!(live(), before, "nor does one dropped right after its work");
    }
}

#[test]
#[ignore = "requires a GPU"]
fn memory_returns_to_baseline_after_stream_drop() {
    let e = engine().expect("a GPU is required for this test");
    let core = flyhigh_engine::Engine::from_shared(e.gpu.clone());
    let baseline = core.report().memory;
    let open = |mode, cadence| {
        let opts = StreamOptions { mode, cadence, ..Default::default() };
        Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &opts, None).unwrap()
    };

    let realtime = open(Mode::Realtime, false);
    let real = core.report().memory;
    let slot_bytes = u64::from(W) * u64::from(H) * 4;
    assert_eq!(
        real.frame_textures.live_bytes,
        slot_bytes * (realtime.report().inputs + realtime.report().outputs) as u64
    );
    assert!(real.tensors.live_bytes > 0);
    assert_eq!(real.cadence_scratch.live_bytes, 0);
    drop(realtime);
    assert_eq!(core.report().memory.live_bytes, baseline.live_bytes);

    let video = open(Mode::Video, false);
    let video_mem = core.report().memory;
    assert_eq!(video_mem.cadence_scratch.live_bytes, 0);
    assert!(video_mem.tensors.live_bytes > real.tensors.live_bytes);
    drop(video);

    let mut anime = open(Mode::Video, true);
    anime.warm_up(&e.gpu).unwrap();
    let active = core.report().memory;
    assert!(active.cadence_scratch.live_bytes > 0);
    assert_eq!(active.frame_textures.live_bytes, video_mem.frame_textures.live_bytes);
    anime.reset();
    assert_eq!(core.report().memory.live_bytes, active.live_bytes);
    anime.add_input_texture(e.gpu.input_texture(W, H)).unwrap();
    assert_eq!(core.report().memory.live_bytes, active.live_bytes);
    drop(anime);
    let stopped = core.report().memory;
    assert_eq!(stopped.live_bytes, baseline.live_bytes);
    assert_eq!(stopped.frame_textures.live_bytes, 0);
    assert_eq!(stopped.cadence_scratch.live_bytes, 0);
    assert_eq!(stopped.peak_bytes, active.peak_bytes);
    assert!(stopped.peak_bytes >= active.live_bytes);
}

fn frame(dx: f32) -> Vec<u8> {
    let mut v = vec![0u8; (W * H * 4) as usize];
    for y in 0..H {
        for x in 0..W {
            let u = (x as f32 - dx) * 0.07;
            let w = y as f32 * 0.05;
            let o = ((y * W + x) * 4) as usize;
            v[o] = (128.0 + 100.0 * u.sin()) as u8;
            v[o + 1] = (128.0 + 100.0 * (u * 0.7 + w).cos()) as u8;
            v[o + 2] = (128.0 + 90.0 * (u + w).sin()) as u8;
            v[o + 3] = 255;
        }
    }
    v
}

fn write(e: &Engine, s: &Stream, slot: usize, rgba: &[u8]) {
    e.gpu.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: s.input_texture(slot),
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(W * 4), rows_per_image: Some(H) },
        wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
    );
}

fn read_output(e: &Engine, s: &Stream, slot: usize) -> Vec<u8> {
    let stage = e.gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (W * H * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = e.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: s.output_texture(slot),
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &stage,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(W * 4), rows_per_image: Some(H) },
        },
        wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
    );
    e.gpu.queue.submit(Some(enc.finish()));
    Readback::new(stage, Box::new(|d: &[u8]| d.to_vec()), None).block(&e.gpu).unwrap()
}

fn mae(a: &[u8], b: &[u8]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).abs()).sum::<f64>() / a.len() as f64
}

#[test]
#[ignore]
fn the_classifier_tells_cuts_holds_and_motion_apart() {
    let Some(e) = engine() else { return };
    let opts = StreamOptions { held_frames: Some(HeldFrames::default()), ..Default::default() };
    let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &opts, None).unwrap();
    let flat = vec![30u8; (W * H * 4) as usize];
    write(&e, &s, 0, &frame(0.0));
    write(&e, &s, 1, &frame(2.0));
    write(&e, &s, 2, &frame(0.0));
    write(&e, &s, 3, &flat);
    let motion = s.classify(&e.gpu, 0, 1).unwrap().block(&e.gpu).unwrap();
    let hold = s.classify(&e.gpu, 0, 2).unwrap().block(&e.gpu).unwrap();
    let cut = s.classify(&e.gpu, 0, 3).unwrap().block(&e.gpu).unwrap();
    eprintln!("motion {motion:?}\nhold {hold:?}\ncut {cut:?}");
    assert_eq!(motion.kind, IntervalKind::Motion);
    assert!(motion.mean > 0.0033 && motion.mean < 0.08 && !motion.black);
    assert_eq!((hold.kind, hold.black), (IntervalKind::Hold, true), "identical frames");
    assert_eq!(cut.kind, IntervalKind::Cut);
    assert_eq!(s.counters().classified, 3);
}

#[test]
#[ignore]
fn a_local_flash_and_its_clear_frame_are_discontinuities() {
    let Some(e) = engine() else { return };
    let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &StreamOptions::default(), None).unwrap();
    let original = [48u8, 48, 48, 255].repeat((W * H) as usize);
    let mut flash = original.clone();
    for row in flash.as_chunks_mut::<{ (W * 4) as usize }>().0 {
        for pixel in row[(3 * W) as usize..].as_chunks_mut::<4>().0 {
            pixel[..3].fill(112);
        }
    }
    write(&e, &s, 0, &original);
    write(&e, &s, 1, &flash);
    let onset = s.classify(&e.gpu, 0, 1).unwrap().block(&e.gpu).unwrap();
    let clear = s.classify(&e.gpu, 1, 0).unwrap().block(&e.gpu).unwrap();
    assert!(onset.mean < 0.08, "the localized flash is below the ordinary cut threshold");
    assert_eq!((onset.kind, clear.kind), (IntervalKind::Cut, IntervalKind::Cut));
}

fn thrown(x: i32) -> Vec<u8> {
    let mut v = vec![255u8; (W * H * 4) as usize];
    for py in 0..H as i32 {
        for px in 0..W as i32 {
            let ground = 20 + ((px / 12 * 37 + py / 12 * 53) % 23);
            let (sx, sy) = (px - x, py - 48);
            let inside = (0..80).contains(&sx) && (0..96).contains(&sy);
            let value = if inside { 150 + ((sx / 10 * 29 + sy / 10 * 41) % 90) } else { ground };
            v[((py * W as i32 + px) * 4) as usize..][..3].fill(value as u8);
        }
    }
    v
}

#[test]
#[ignore]
fn fast_motion_is_not_a_cut_or_a_flash() {
    let Some(e) = engine() else { return };
    let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &StreamOptions::default(), None).unwrap();
    for (slot, x) in [20, 56, 92].into_iter().enumerate() {
        write(&e, &s, slot, &thrown(x));
    }
    write(&e, &s, 3, &frame(40.0));
    let calm = s.classify(&e.gpu, 0, 0).unwrap().block(&e.gpu).unwrap();
    let first = s.classify(&e.gpu, 0, 1).unwrap().block(&e.gpu).unwrap();
    let next = s.classify(&e.gpu, 1, 2).unwrap().block(&e.gpu).unwrap();
    let cut = s.classify(&e.gpu, 2, 3).unwrap().block(&e.gpu).unwrap();
    eprintln!(
        "{calm:?}
{first:?}
{next:?}
{cut:?}"
    );
    assert!(first.mean > 0.08 && next.mean > 0.08, "over the cut threshold");
    assert_eq!((first.kind, next.kind), (IntervalKind::Motion, IntervalKind::Motion), "thrown after a still frame");
    assert_eq!(cut.kind, IntervalKind::Cut, "a cut in the middle of fast motion");
}

#[test]
#[ignore]
fn a_rigid_pan_keeps_thin_repeated_lines_aligned() {
    let Some(e) = engine() else { return };
    let panning = |shift: i32| {
        let mut rgb = Vec::new();
        for y in 0..H as i32 {
            let y = y - shift;
            for x in 0..W as i32 {
                let value = if (45..210).contains(&x) && (35..165).contains(&y) && y % 9 < 2 {
                    216
                } else if !(45..=210).contains(&x) && !(24..166).contains(&y) {
                    34 + ((x * 19 + y * 31).rem_euclid(79)) as u8
                } else {
                    let edge = x > 26 + y / 4 && y > 21 && y < 148 - x / 7;
                    if edge {
                        75
                    } else {
                        33
                    }
                };
                rgb.extend_from_slice(&[value, value, value, 255]);
            }
        }
        rgb
    };
    let mut opts = TexOptions::new(W, H);
    opts.repair = 2;
    opts.iw = 128;
    opts.ih = 96;
    for (mode, fast) in [(Mode::Realtime, false), (Mode::Realtime, true), (Mode::Video, false)] {
        opts.fast_render = fast;
        opts.linear_t = fast;
        let stream = StreamOptions { mode, cadence: mode == Mode::Video, ..StreamOptions::default() };
        let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, opts.clone(), &stream, None).unwrap();
        write(&e, &s, 0, &panning(0));
        write(&e, &s, 1, &panning(-8));
        s.push(&e.gpu, 0, 0.0).unwrap();
        s.push(&e.gpu, 1, 41.7).unwrap();
        if mode == Mode::Video {
            s.resolve_stats(&e.gpu).unwrap();
            write(&e, &s, 2, &panning(-16));
            s.push(&e.gpu, 2, 83.4).unwrap();
            s.resolve_stats(&e.gpu).unwrap();
        }
        assert_eq!(s.generate(&e.gpu, 0.5, 0).unwrap(), Generated::Written);
        let reference = panning(-4);
        let output = read_output(&e, &s, 0);
        let interior = (24 * W * 4) as usize..((H - 24) * W * 4) as usize;
        let error = mae(&output[interior.clone()], &reference[interior]);
        assert!(error < 1.0, "moving lines should match the known midpoint ({mode:?}, fast={fast}, MAE={error:.3})");
        let strip_bytes = (4 * W * 4) as usize;
        let top = mae(&output[..strip_bytes], &reference[..strip_bytes]);
        let bottom = mae(&output[output.len() - strip_bytes..], &reference[reference.len() - strip_bytes..]);
        assert!(
            top < 1.0 && bottom < 1.0,
            "pan edges should use available source ({mode:?}, fast={fast}, MAE={top:.3}/{bottom:.3})"
        );
    }
}

#[test]
#[ignore]
fn a_panned_line_with_different_contrast_stays_continuous() {
    let Some(e) = engine() else { return };
    let draw = |shift: u32, value: u8| {
        let mut rgba = frame(shift as f32);
        for pixel in rgba.as_chunks_mut::<4>().0 {
            let background = 16 + pixel[0] / 4 + pixel[1] / 8 + pixel[2] / 8;
            pixel[..3].fill(background);
        }
        for y in 48..140 {
            for x in (80 + shift)..(84 + shift) {
                let offset = ((y * W + x) * 4) as usize;
                rgba[offset..offset + 3].fill(value);
            }
        }
        rgba
    };
    let mut opts = TexOptions::new(W, H);
    opts.repair = 2;
    opts.iw = 128;
    opts.ih = 96;
    opts.fast_render = true;
    opts.linear_t = true;
    let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, opts, &StreamOptions::default(), None).unwrap();
    write(&e, &s, 0, &draw(0, 210));
    write(&e, &s, 1, &draw(8, 186));
    s.push(&e.gpu, 0, 0.0).unwrap();
    s.push(&e.gpu, 1, 41.7).unwrap();
    assert_eq!(s.generate(&e.gpu, 0.5, 0).unwrap(), Generated::Written);
    let output = read_output(&e, &s, 0);
    for y in 54..134 {
        let offset = ((y * W + 85) * 4) as usize;
        assert!(
            output[offset].abs_diff(198) < 8,
            "line at row {y} differs from the aligned midpoint: {}",
            output[offset]
        );
    }
}

#[test]
#[ignore = "requires a GPU"]
fn removed_slots_free_their_memory_and_come_back() {
    let Some(e) = engine() else { return };
    let core = flyhigh_engine::Engine::from_shared(e.gpu.clone());
    let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &StreamOptions::default(), None).unwrap();
    let slot_bytes = u64::from(W) * u64::from(H) * 4;
    let (n_in, n_out) = (s.inputs(), s.outputs());
    assert!(n_in >= 4 && n_out >= 2);
    for i in 0..4 {
        write(&e, &s, i, &frame(8.0 * i as f32));
        s.push(&e.gpu, i, 41.7 * i as f64).unwrap();
    }
    assert_eq!(s.generate(&e.gpu, 0.5, 1).unwrap(), Generated::Written);
    let before = core.report().memory.frame_textures.live_bytes;
    assert!(s.remove_input(&e.gpu, 2).is_err(), "a slot of the frames the stream still reads stays");
    s.remove_input(&e.gpu, 0).unwrap();
    s.remove_output(&e.gpu, 1).unwrap();
    assert_eq!(core.report().memory.frame_textures.live_bytes, before - 2 * slot_bytes);
    assert!(s.remove_input(&e.gpu, 0).is_err(), "removed once");
    assert!(!s.has_input(0) && !s.has_output(1) && s.has_input(1));
    assert_eq!((s.inputs(), s.outputs()), (n_in, n_out), "the other slots keep their indices");
    let free: Vec<usize> = (0..n_in).filter(|&i| s.has_input(i) && !(1..4).contains(&i)).collect();
    assert_eq!(s.next_input(|_| false), free.first().copied(), "the ring skips a removed slot");
    assert!(s.generate(&e.gpu, 0.5, 1).is_err(), "nothing generates into a removed output");
    assert_eq!(s.add_input(&e.gpu), 0, "a new slot takes the removed index");
    assert_eq!(s.add_output(&e.gpu), 1);
    assert_eq!(core.report().memory.frame_textures.live_bytes, before);
    // slot 0 and output 1 were read and written before: their cached steps must not reach the old textures
    write(&e, &s, 0, &frame(32.0));
    s.push(&e.gpu, 0, 166.8).unwrap();
    assert_eq!(s.generate(&e.gpu, 0.5, 1).unwrap(), Generated::Written);
    let out = read_output(&e, &s, 1);
    let (to_mid, to_old) = (mae(&out, &frame(28.0)), mae(&out, &frame(12.0)));
    assert!(to_mid < 6.0 && to_mid < to_old, "the in-between of the new frame: {to_mid:.2} (old pair {to_old:.2})");
}

#[test]
#[ignore]
fn realtime_pushes_give_timestamped_intervals_and_mids() {
    let Some(e) = engine() else { return };
    let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &StreamOptions::default(), None).unwrap();
    assert_eq!(s.warmup(), 2);
    let s0 = s.next_input(|_| false).unwrap();
    write(&e, &s, s0, &frame(0.0));
    assert!(s.push(&e.gpu, s0, 0.0).unwrap().interval.is_none(), "one frame is no interval");
    let s1 = s.next_input(|_| false).unwrap();
    assert_ne!(s0, s1);
    write(&e, &s, s1, &frame(8.0));
    let p = s.push(&e.gpu, s1, 41.7).unwrap();
    let iv = p.interval.expect("an interval after two frames");
    assert_eq!((iv.base, iv.start_pts, iv.end_pts, p.stats_pending), (s0, 0.0, 41.7, false));
    assert_eq!(s.generate(&e.gpu, 0.0, 0).unwrap(), Generated::SourceIsEnough);
    assert_eq!(s.generate(&e.gpu, 0.5, 0).unwrap(), Generated::Written);
    let (f0, f1, mid) = (frame(0.0), frame(8.0), frame(4.0));
    let out = read_output(&e, &s, 0);
    let (to_mid, to_f0, to_f1) = (mae(&out, &mid), mae(&out, &f0), mae(&out, &f1));
    eprintln!("MAE to the true middle {to_mid:.2}, to f0 {to_f0:.2}, to f1 {to_f1:.2}");
    assert!(to_mid < to_f0 && to_mid < to_f1 && to_mid < 6.0, "the mid lies between its neighbours");
    let c = &s.report().counters;
    assert_eq!((c.pushes, c.pairs, c.mids, c.source_enough), (2, 1, 1, 1));
    let s2 = s.next_input(|_| false).unwrap();
    assert!(s2 != s0 && s2 != s1, "the ring never hands out a slot the generator still reads");
    assert_eq!(s.next_input(|slot| slot == s2), Some((s2 + 1) % 4), "nor one the host still shows");
    s.reset();
    assert_eq!(s.report().pushed, 0);
}

#[test]
#[ignore]
fn timed_push_and_generate_report_gpu_time() {
    let Some(e) = engine() else { return };
    let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &StreamOptions::default(), None).unwrap();
    s.warm_up(&e.gpu).unwrap();
    e.gpu.wait();
    let s0 = s.next_input(|_| false).unwrap();
    write(&e, &s, s0, &frame(0.0));
    let (_, run) = s.push_timed(&e.gpu, s0, 0.0).unwrap();
    assert!(run.is_none(), "one frame runs no pair");
    let s1 = s.next_input(|_| false).unwrap();
    write(&e, &s, s1, &frame(8.0));
    let (p, run) = s.push_timed(&e.gpu, s1, 41.7).unwrap();
    assert!(p.interval.is_some());
    let pair_ms = run.map(|r| r.block(&e.gpu));
    let (g, run) = s.generate_timed(&e.gpu, 0.5, 0).unwrap();
    assert_eq!(g, Generated::Written);
    let mid_ms = run.map(|r| r.block(&e.gpu));
    eprintln!("pair {pair_ms:?} ms, mid {mid_ms:?} ms");
    if e.gpu.timestamps {
        let (pair_ms, mid_ms) = (pair_ms.unwrap(), mid_ms.unwrap());
        assert!(pair_ms.is_finite() && pair_ms > 0.0 && mid_ms.is_finite() && mid_ms > 0.0);
    } else {
        assert!(pair_ms.is_none() && mid_ms.is_none(), "no timestamp queries, no times");
    }
    assert_eq!(s.report().counters.mids, 1, "a timed generate counts like any other");
}

#[test]
#[ignore]
fn timing_pressure_never_changes_a_generated_frame() {
    let Some(e) = engine() else { return };
    let tex = TexOptions { iw: 128, ih: 96, fast_render: true, linear_t: true, ..TexOptions::new(W, H) };
    let opts = StreamOptions { outputs: 2, ..Default::default() };
    let mut timed = Stream::new(&e.gpu, &e.blob, &e.ops, tex.clone(), &opts, None).unwrap();
    let mut plain = Stream::new(&e.gpu, &e.blob, &e.ops, tex, &opts, None).unwrap();
    for s in [&mut timed, &mut plain] {
        for (i, shift) in [0.0, 8.0].into_iter().enumerate() {
            let slot = s.next_input(|_| false).unwrap();
            write(&e, s, slot, &frame(shift));
            s.push(&e.gpu, slot, i as f64 * 40.0).unwrap();
        }
    }
    let mut runs = Vec::new();
    for _ in 0..4 {
        let (written, run) = timed.generate_timed(&e.gpu, 0.25, 0).unwrap();
        assert_eq!(written, Generated::Written);
        if let Some(run) = run {
            runs.push(run);
        }
    }
    let (written, exhausted) = timed.generate_timed(&e.gpu, 0.75, 1).unwrap();
    assert_eq!(written, Generated::Written);
    assert!(exhausted.is_none(), "no new timing buffer is allocated under pressure");
    plain.generate(&e.gpu, 0.25, 0).unwrap();
    plain.generate(&e.gpu, 0.75, 1).unwrap();
    assert_eq!(read_output(&e, &timed, 0), read_output(&e, &plain, 0));
    assert_eq!(read_output(&e, &timed, 1), read_output(&e, &plain, 1));
    if e.gpu.timestamps {
        assert_eq!(runs.len(), 4);
        drop(runs.pop());
        assert!(timed.generate_timed(&e.gpu, 0.5, 1).unwrap().1.is_some(), "abandoned samples release their slot");
    }
}

#[test]
#[ignore]
fn linear_timing_reports_setup_once_for_each_pair() {
    let Some(e) = engine() else { return };
    if !e.gpu.timestamps {
        return;
    }
    let tex = TexOptions { iw: 128, ih: 96, fast_render: true, linear_t: true, ..TexOptions::new(W, H) };
    let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, tex, &StreamOptions::default(), None).unwrap();
    s.warm_up(&e.gpu).unwrap();
    e.gpu.wait();
    for i in 0..5 {
        let slot = s.next_input(|_| false).unwrap();
        write(&e, &s, slot, &frame(i as f32 * 4.0));
        s.push(&e.gpu, slot, f64::from(i) * 40.0).unwrap();
        if i == 0 {
            continue;
        }
        let p = |s: &mut Stream, t| s.generate_timed(&e.gpu, t, 0).unwrap().1.unwrap().block_parts(&e.gpu).unwrap();
        let first = p(&mut s, 0.25);
        let later = p(&mut s, 0.75);
        assert!(first.setup_ms.unwrap() > 0.0);
        assert!(first.total_ms > first.frame_ms);
        assert_eq!(later.setup_ms, None);
        assert_eq!(later.total_ms, later.frame_ms);
    }
    assert!(s.frame_cost_ms(&e.gpu, 0).unwrap() > 0.0);
}

#[test]
#[ignore]
fn two_streams_share_one_engine() {
    let Some(e) = engine() else { return };
    let opts = StreamOptions::default();
    let mut a = Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &opts, None).unwrap();
    let mut b = Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &opts, None).unwrap();
    let run = |s: &mut Stream, dx0: f32, dx1: f32| {
        let s0 = s.next_input(|_| false).unwrap();
        write(&e, s, s0, &frame(dx0));
        s.push(&e.gpu, s0, 0.0).unwrap();
        let s1 = s.next_input(|_| false).unwrap();
        write(&e, s, s1, &frame(dx1));
        s.push(&e.gpu, s1, 41.7).unwrap();
        assert_eq!(s.generate(&e.gpu, 0.5, 0).unwrap(), Generated::Written);
    };
    run(&mut a, 0.0, 8.0);
    let kernels = e.gpu.p.borrow().len();
    run(&mut b, 4.0, 8.0);
    assert_eq!(e.gpu.p.borrow().len(), kernels, "the second stream runs the kernels the first one compiled");
    let (out_a, out_b) = (read_output(&e, &a, 0), read_output(&e, &b, 0));
    let (to_a, to_b) = (mae(&out_a, &frame(4.0)), mae(&out_b, &frame(6.0)));
    eprintln!("MAE to the true middles {to_a:.2} and {to_b:.2}");
    assert!(to_a < 6.0 && to_b < 6.0, "each stream keeps its own frames and intervals");
    assert_eq!((a.report().counters.mids, b.report().counters.mids), (1, 1));
}

#[test]
#[ignore]
fn video_mode_has_one_frame_of_lookahead_and_cadence_statistics() {
    let Some(e) = engine() else { return };
    let opts = StreamOptions { mode: Mode::Video, cadence: true, inputs: 5, ..Default::default() };
    let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &opts, None).unwrap();
    assert_eq!(s.warmup(), 3);
    let mut slots = Vec::new();
    for (i, (dx, pts)) in [(0.0, 0.0), (8.0, 41.7), (16.0, 83.4)].into_iter().enumerate() {
        let slot = s.next_input(|_| false).unwrap();
        write(&e, &s, slot, &frame(dx));
        let p = s.push(&e.gpu, slot, pts).unwrap();
        slots.push(slot);
        if i < 2 {
            assert!(p.interval.is_none(), "video mode waits for the lookahead frame");
        } else {
            let iv = p.interval.expect("the interval [f0, f1)");
            assert_eq!((iv.base, iv.start_pts, iv.end_pts), (slots[0], 0.0, 41.7));
            assert!(p.stats_pending, "cadence statistics are read back asynchronously");
            s.resolve_stats(&e.gpu).unwrap();
        }
    }
    assert_eq!(s.generate(&e.gpu, 0.5, 0).unwrap(), Generated::Written);
    assert!(s.report().cadence);
}

// an idle pair must still keep the static protection counting
#[test]
#[ignore]
fn frames_do_not_depend_on_the_pairs_left_out() {
    let Some(e) = engine() else { return };
    let picture = |i: u32| -> Vec<u8> {
        let mut v = vec![0u8; (W * H * 4) as usize];
        for y in 0..H {
            for x in 0..W {
                let o = ((y * W + x) * 4) as usize;
                let u = (x as f32 - i as f32 * 3.0) * 0.11;
                let overlay = (40..120).contains(&x) && (20..60).contains(&y);
                let (r, g, b) = if overlay {
                    let on = (x / 3 + y / 2) % 2 == 0;
                    (if on { 235 } else { 20 }, if on { 235 } else { 20 }, 60)
                } else {
                    (
                        (128.0 + 100.0 * u.sin()) as u8,
                        (128.0 + 90.0 * (u * 0.7 + y as f32 * 0.09).cos()) as u8,
                        (128.0 + 80.0 * (y as f32 * 0.13).sin()) as u8,
                    )
                };
                v[o..o + 4].copy_from_slice(&[r, g, b, 255]);
            }
        }
        v
    };
    let left_out = |i: u32| matches!(i, 2 | 3 | 6 | 7 | 8 | 12);
    for (fast, small) in [(true, true), (false, true), (false, false)] {
        let mut opts = TexOptions::new(W, H);
        opts.keep_static = true;
        opts.static_frames = 3;
        opts.fast_render = fast;
        opts.linear_t = fast;
        if small {
            opts.iw = 128;
            opts.ih = 96;
        }
        let frames = |idle: bool| -> (Vec<Vec<u8>>, u64) {
            let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, opts.clone(), &StreamOptions::default(), None).unwrap();
            let mut out = Vec::new();
            for i in 0..16u32 {
                let slot = (i % 3) as usize;
                write(&e, &s, slot, &picture(i));
                let pts = i as f64 * 16.7;
                if idle && left_out(i) {
                    assert!(s.push_idle(&e.gpu, slot, pts).unwrap().interval.is_none());
                    assert_eq!(s.generate(&e.gpu, 0.5, 0).unwrap(), Generated::SourceIsEnough);
                    continue;
                }
                let pushed = s.push(&e.gpu, slot, pts).unwrap();
                if i > 0 {
                    // also right after an idle push: the frame it took is where this interval starts
                    let interval = pushed.interval.expect("the second frame on closes an interval");
                    assert_eq!((interval.base, interval.start_pts), (((i - 1) % 3) as usize, (i - 1) as f64 * 16.7));
                }
                if i > 0 && !left_out(i) {
                    assert_eq!(s.generate(&e.gpu, 0.5, 0).unwrap(), Generated::Written);
                    out.push(read_output(&e, &s, 0));
                }
            }
            assert_eq!(s.counters().pushes, 16);
            (out, s.counters().pairs_idle)
        };
        let (every, none_idle) = frames(false);
        let (around, idle) = frames(true);
        assert_eq!((none_idle, idle), (0, 6));
        assert_eq!(every.len(), around.len());
        for (i, (a, b)) in every.iter().zip(&around).enumerate() {
            assert!(a == b, "generated frame {i} differs (fast={fast}, small={small})");
        }
    }
}

#[test]
#[ignore = "requires a GPU"]
fn the_report_says_which_render_decisions_are_in_effect() {
    use flyhigh_engine::{Blend, Internal, Model, PreciseMotion, SessionOptions};
    let e = engine().expect("a GPU is required for this test");
    let core = flyhigh_engine::Engine::from_shared(e.gpu.clone());
    let models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models");
    let fast = SessionOptions {
        internal: Internal::Size(352, 80),
        fast_render: true,
        linear_t: true,
        precise_motion: PreciseMotion::Off,
        ..SessionOptions::new(704, 160)
    };
    let open = |dir: &str, session: &SessionOptions, mode: Mode| {
        let model = Model::from_dir(&models.join(dir)).unwrap();
        let opts = StreamOptions { mode, inputs: 0, outputs: 0, ..Default::default() };
        let r = Stream::open(&core, &model, session, &opts).unwrap().report();
        (r.blend, r.pin, r.contrail, r.k)
    };
    assert_eq!(open("flyhighfg2", &fast, Mode::Realtime), (Blend::FhV1, true, true, 1));
    assert_eq!(open("", &fast, Mode::Realtime), (Blend::FhV1, true, false, 2), "FlyHighFG has no plane of phases");
    assert_eq!(open("flyhighfg2", &fast, Mode::Video), (Blend::Soft, false, false, 1), "video mode keeps soft");
    let exact = SessionOptions { fast_render: false, linear_t: false, internal: Internal::Frame, ..fast.clone() };
    let (blend, pin, ..) = open("flyhighfg2", &exact, Mode::Realtime);
    assert_eq!((blend, pin), (Blend::Soft, false), "FH_V1 and FH_Pin need the fast render");
    let model = Model::from_dir(&models.join("flyhighfg2")).unwrap();
    let session = flyhigh_engine::Session::new(&core, &model, &fast).unwrap().report();
    assert!(!session.contrail, "a Core session cannot tell which pair came before");
}
