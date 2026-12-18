use super::*;
use crate::api::Engine;
use crate::gpu::readback::Readback;
use std::path::Path;

const W: u32 = 256;
const H: u32 = 192;

fn engine() -> Engine {
    Engine::load_with(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"), &crate::EngineOptions::from_env())
        .expect("FlyHigh model and native GPU")
}

fn anime(e: &Engine, w: u32, h: u32) -> GenTex {
    anime_near(e, w, h, false)
}

fn anime_near(e: &Engine, w: u32, h: u32, near: bool) -> GenTex {
    let mut opts = TexOptions::new(w, h);
    opts.mode = TexMode::Video;
    opts.cadence = true;
    opts.protection_mask = true;
    opts.near = near;
    GenTex::new(&e.gpu, &e.blob, &e.ops, opts, None).unwrap()
}

fn cel(draw: u32, pan: u32, cut: bool) -> Vec<u8> {
    let mut rgba = Vec::with_capacity((W * H * 4) as usize);
    for y in 0..H {
        for x in 0..W {
            let bx = x + pan;
            let wall = (bx / 17 + y / 23) % 3;
            let ink = if bx.is_multiple_of(17) || y.is_multiple_of(23) { 12 } else { 52 + wall as u8 * 23 };
            let cx = 75 + ((draw % 4) * 31) as i32;
            let dx = (x as i32 - cx).abs();
            let px = if cut {
                [242, 229, 215, 255]
            } else if dx < 27 && (58..136).contains(&y) {
                if dx > 23 || (58..62).contains(&y) || (132..136).contains(&y) {
                    [17, 12, 23, 255]
                } else if (80..99).contains(&y) && (10..17).contains(&dx) {
                    [250, 220, 160, 255]
                } else {
                    [196, 57, 78, 255]
                }
            } else {
                [ink, ink + 23, ink + 44, 255]
            };
            rgba.extend_from_slice(&px);
        }
    }
    rgba
}

fn write(gpu: &Gpu, gen: &GenTex, slot: usize, rgba: &[u8]) {
    let t = &gen.ins[slot].0;
    let (w, h) = (t.width(), t.height());
    gpu.queue.write_texture(
        t.as_image_copy(),
        rgba,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
}

fn fingerprint(gpu: &Gpu, t: &wgpu::Texture) -> u64 {
    pixels(gpu, t).iter().fold(0xcbf29ce484222325_u64, |h, x| (h ^ u64::from(*x)).wrapping_mul(0x100000001b3))
}

fn pixels(gpu: &Gpu, t: &wgpu::Texture) -> Vec<u8> {
    let (w, h) = (t.width(), t.height());
    let stage = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(w * h * 4),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc.copy_texture_to_buffer(
        t.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &stage,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    gpu.queue.submit(Some(enc.finish()));
    Readback::new(stage, Box::new(|d: &[u8]| d.to_vec()), None).block(gpu).unwrap()
}

/// A textured picture panned `pan` px to the left: fine detail over a slow gradient.
fn pan_picture(w: u32, h: u32, pan: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let u = (x + pan) as f32;
            let fine = ((u * 0.9).sin() * (y as f32 * 0.7).cos() * 40.0) as i32;
            let base = 128.0 + 60.0 * (u * 0.05).sin() + 30.0 * (y as f32 * 0.04).cos();
            let g = (base as i32 + fine).clamp(0, 255) as u8;
            v.extend_from_slice(&[g, g.saturating_add(20), 255 - g, 255]);
        }
    }
    v
}

/// The worst PSNR between the in-betweens of two generators fed the same pan, and the last pair of frames.
fn worst_agreement(gpu: &Gpu, a: &mut GenTex, b: &mut GenTex, w: u32, h: u32) -> (f64, Vec<u8>, Vec<u8>) {
    let mut worst = f64::INFINITY;
    let mut last = (Vec::new(), Vec::new());
    for i in 0..8u32 {
        let (slot, rgba) = ((i % 3) as usize, pan_picture(w, h, i * 7));
        write(gpu, a, slot, &rgba);
        write(gpu, b, slot, &rgba);
        a.push_slot(gpu, slot).unwrap();
        b.push_slot(gpu, slot).unwrap();
        if i < 2 {
            continue;
        }
        assert!(a.generate(gpu, 0.5, 0).unwrap() && b.generate(gpu, 0.5, 0).unwrap());
        let (pa, pb) = (pixels(gpu, &a.outs[0].0), pixels(gpu, &b.outs[0].0));
        let mse = pa.iter().zip(&pb).map(|(p, q)| f64::from(p.abs_diff(*q)).powi(2)).sum::<f64>() / pa.len() as f64;
        worst = worst.min(10.0 * (255.0f64.powi(2) / mse.max(1e-9)).log10());
        last = (pa, pb);
    }
    (worst, last.0, last.1)
}

#[test]
#[ignore = "requires a GPU"]
fn cadence_pixels_and_decisions() {
    let e = engine();
    let gpu = &e.gpu;
    let mut gen = anime(&e, W, H);
    gen.write_mask(gpu, &(0..W * H).map(|i| u8::from(i % W < 21)).collect::<Vec<_>>()).unwrap();
    for _ in 0..4 {
        gen.add_input(gpu);
    }
    for _ in 0..2 {
        gen.add_output(gpu);
    }
    let mut report = String::new();
    for (hold, pan) in [(2, false), (3, false), (2, true), (3, true)] {
        gen.reset_history();
        let mut retimed = 0;
        for i in 0..22 {
            let slot = i % 4;
            let cut = (13..15).contains(&i);
            if i == 15 {
                gen.reset_history();
            }
            let image = cel((i / hold) as u32, if pan { 3 * i as u32 } else { 0 }, cut);
            write(gpu, &gen, slot, &image);
            let pushed = gen.push_slot(gpu, slot).unwrap();
            gen.resolve_stats(gpu).unwrap();
            assert_eq!(pushed.ready, i >= 2 && !(15..17).contains(&i));
            if i == 13 {
                assert!(gen.stats()[2].cut);
            }
            if !pushed.ready {
                continue;
            }
            for t in [0.0, 0.25, 0.5, 0.75] {
                let decision = gen.retime(t);
                if cut {
                    assert!(decision.is_none(), "never retime through a detected cut");
                }
                retimed += usize::from(decision.is_some());
                let written = gen.generate(gpu, t, 0).unwrap();
                assert_eq!(written, t > 0.0 || decision.is_some());
                let pixels = written.then(|| fingerprint(gpu, &gen.outs[0].0));
                report.push_str(&format!("{hold} {pan} {i} {t} {decision:?} {pixels:016x?}\n"));
            }
            if i == 7 {
                let sc = gen.scratch.as_ref().unwrap();
                let bg = &gen.sess[gen.order[1]];
                for (full, which, out) in [(true, 1, 0), (false, 0, 1), (false, 2, 0)] {
                    let elem = &gen.sess[gen.order[which]];
                    gmhs::composite_frame(gpu, sc, (bg, 0.25), (elem, 0.75), (elem, full), out, &gen.outs[out].1)
                        .unwrap();
                    report.push_str(&format!(
                        "composite {hold} {pan} {full} {which} {:016x}\n",
                        fingerprint(gpu, &gen.outs[out].0)
                    ));
                }
            }
        }
        if !pan {
            assert!(retimed > 0, "held drawings must exercise retiming");
        }
    }
    if let Some(path) = std::env::var_os("FH_CADENCE_CAPTURE") {
        std::fs::write(path, &report).unwrap();
    }
}

#[test]
#[ignore = "requires a GPU"]
fn cadence_1080p_memory() {
    let e = engine();
    let core = crate::Engine::from_shared(e.gpu.clone());
    let before = core.report().memory;
    let mut tensors = Vec::new();
    for near in [false, true] {
        let mut gen = anime_near(&e, 1920, 1080, near);
        assert_render_shared(&gen);
        for _ in 0..4 {
            gen.add_input(&e.gpu);
        }
        for _ in 0..2 {
            gen.add_output(&e.gpu);
        }
        let active = core.report().memory;
        let scratch = gen.scratch.as_ref().unwrap();
        assert_eq!(
            active.cadence_scratch.live_bytes,
            [&scratch.bg_copy, &scratch.mask_a, &scratch.mask_b, &scratch.trust_a, &scratch.trust_b, &scratch.part]
                .iter()
                .map(|b| b.size())
                .sum::<u64>(),
            "no full-size composite intermediate"
        );
        eprintln!("1080p cadence memory (nearest source {near}): {}", serde_json::to_string(&active).unwrap());
        tensors.push(active.tensors.live_bytes);
        drop(gen);
        assert_eq!(core.report().memory.live_bytes, before.live_bytes);
    }
    assert!(tensors[1] <= tensors[0] + tensors[0] / 20, "nearest source keeps the shared workspace: {tensors:?}");
}

#[test]
#[ignore = "requires a GPU"]
fn nearest_source_in_video_mode_never_crossfades_where_motion_is_lost() {
    let e = engine();
    let gpu = &e.gpu;
    let (a, b) = (cel(0, 0, false), cel(0, 0, true));
    let mae = |x: &[u8], y: &[u8]| {
        x.iter().zip(y).map(|(p, q)| u64::from(p.abs_diff(*q))).sum::<u64>() as f64 / x.len() as f64
    };
    let off_both = |near: bool, t: f32| {
        let mut opts = TexOptions::new(W, H);
        opts.mode = TexMode::Video;
        opts.cadence = true;
        opts.near = near;
        let mut gen = GenTex::new(gpu, &e.blob, &e.ops, opts, None).unwrap();
        for _ in 0..3 {
            gen.add_input(gpu);
        }
        gen.add_output(gpu);
        for (slot, image) in [&a, &b, &b].into_iter().enumerate() {
            write(gpu, &gen, slot, image);
            gen.push_slot(gpu, slot).unwrap();
        }
        assert!(gen.generate(gpu, t, 0).unwrap());
        let out = pixels(gpu, &gen.outs[0].0);
        mae(&out, &a).min(mae(&out, &b))
    };
    // cadence re-timing moves the phase across the held frames, so which real picture is nearer is the engine's call
    for t in [0.25, 0.75] {
        let (blend, near) = (off_both(false, t), off_both(true, t));
        assert!(
            near < blend / 3.0,
            "t {t}: difference from whichever real picture is closest: blend {blend:.2}, nearest source {near:.2}"
        );
    }
}

fn assert_render_shared(gen: &GenTex) {
    assert!(gen.sess.iter().all(|s| std::rc::Rc::ptr_eq(&s.render.buf, &gen.sess[0].render.buf)));
}

#[test]
#[ignore = "requires a GPU"]
fn cadence_shares_render_at_native_resolution() {
    assert_render_shared(&anime(&engine(), W, H));
}

#[test]
#[ignore = "requires a GPU"]
fn video_plans_share_immutable_convolution_weights() {
    let e = engine();
    let generator = anime(&e, W, H);
    let first_conv_weights: Vec<_> = generator
        .sess
        .iter()
        .map(|s| {
            let conv = s
                .plan_pair
                .iter()
                .find(|s| {
                    matches!(s, Step::Compute { pipe, .. }
            if ["conv", "implicit", "fused", "tconv", "fdirect"].iter().any(|prefix| pipe.starts_with(prefix)))
                })
                .unwrap();
            conv.allocations().nth(1).unwrap().clone()
        })
        .collect();
    assert!(first_conv_weights.iter().all(|w| std::rc::Rc::ptr_eq(w, &first_conv_weights[0])));
}

#[test]
#[ignore = "requires a GPU"]
fn cadence_shares_transient_inference_buffers_but_keeps_pair_data() {
    let e = engine();
    let gen = anime(&e, W, H);
    let other = anime(&e, W, H);
    let (a, b) = (&gen.sess[0], &gen.sess[1]);
    let temps = |s: &SessionExt| {
        s.plan_mid
            .iter()
            .flat_map(Step::allocations)
            .filter(|c| c.is_tensor() && !std::rc::Rc::ptr_eq(c, &s.render.buf.charge))
            .map(std::rc::Rc::as_ptr)
            .collect::<std::collections::HashSet<_>>()
    };
    if std::env::var_os("FH_NO_ARENA").is_none() {
        // how many depends on the kernels the autotune picks (Winograd scratch counts): some, not a number
        assert!(temps(a).intersection(&temps(b)).count() > 0, "mid kernels reuse one workspace");
    }
    assert!(temps(a).is_disjoint(&temps(&other.sess[0])), "independent streams never alias workspace");
    for field in ["gm_maps", "static:age"] {
        if let (Some(x), Some(y)) = (a.env.get(field), b.env.get(field)) {
            assert!(!std::rc::Rc::ptr_eq(&x.buf.charge, &y.buf.charge), "{field} is the pair's own");
        }
    }
    for field in ["static:state", "mask"] {
        assert!(std::rc::Rc::ptr_eq(&a.env[field].buf, &b.env[field].buf), "one {field} sees every pair in order");
    }
    assert!(!std::rc::Rc::ptr_eq(&a.a.buf.charge, &b.a.buf.charge));
    assert!(!std::rc::Rc::ptr_eq(&a.b.buf.charge, &b.b.buf.charge));
}

#[test]
#[ignore = "requires a GPU"]
fn cadence_readbacks_follow_their_pair_and_reset_generation() {
    let e = engine();
    let gpu = &e.gpu;
    let mut generator = anime(&e, W, H);
    for _ in 0..4 {
        generator.add_input(gpu);
    }
    let cel_a = cel(0, 0, false);
    let cut = cel(0, 0, true);
    let push = |g: &mut GenTex, slot, data| {
        write(gpu, g, slot, data);
        g.push_slot(gpu, slot).unwrap();
    };
    let poll = || gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();

    push(&mut generator, 0, &cel_a);
    push(&mut generator, 1, &cut);
    let older_cut = generator.take_stats().unwrap();
    push(&mut generator, 2, &cut);
    generator.resolve_stats(gpu).unwrap();
    poll();
    generator.set_stats(pollster::block_on(older_cut.finish()).unwrap());
    assert!(generator.stats()[1].cut && !generator.stats()[2].cut, "a late cut belongs to its older interval");

    for reset in [true, false] {
        generator.reset_history();
        push(&mut generator, 0, &cel_a);
        push(&mut generator, 1, &cut);
        let discarded_cut = generator.take_stats().unwrap();
        if reset {
            generator.reset_history();
            push(&mut generator, 0, &cut);
            push(&mut generator, 1, &cut);
        } else {
            for i in 0..=HIST {
                push(&mut generator, (i + 2) % 4, &cut);
                generator.resolve_stats(gpu).unwrap();
            }
        }
        generator.resolve_stats(gpu).unwrap();
        poll();
        generator.set_stats(pollster::block_on(discarded_cut.finish()).unwrap());
        assert!(generator.stats().iter().all(|s| !s.cut), "seek and evicted intervals must discard stale cuts");
    }
}

// fast path: counters packed in one plane from the textures; exact path: a plane per counter from the tensors
/// A pan with uneven steps and holds under a still overlay, a flat patch and a flickering corner.
fn overlay_pan(i: u32) -> Vec<u8> {
    let pan =
        [0, 3, 6, 9, 9, 9, 9, 12, 15, 15, 18, 21, 24, 24, 24, 27, 30, 33, 36, 39, 42, 42, 45, 48][i as usize % 24];
    let mut v = Vec::with_capacity((W * H * 4) as usize);
    for y in 0..H {
        for x in 0..W {
            let u = (x + pan) as f32 * 0.19;
            let px = if (30..110).contains(&x) && (20..70).contains(&y) {
                let on = (x / 3 + y / 2) % 2 == 0;
                [if on { 235 } else { 20 }, if on { 235 } else { 20 }, 60]
            } else if (140..230).contains(&x) && (100..170).contains(&y) {
                [30, 30, 34]
            } else if (200..216).contains(&x) && (10..26).contains(&y) {
                let n = (x * 31 + y * 17 + i * 7919) % 5;
                [(n * 50) as u8, 90, 200]
            } else {
                [
                    (128.0 + 100.0 * u.sin()) as u8,
                    (128.0 + 90.0 * (u * 0.7 + y as f32 * 0.21).cos()) as u8,
                    (y % 251) as u8,
                ]
            };
            v.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
    }
    v
}

#[test]
#[ignore = "requires a GPU"]
fn fast_and_exact_paths_count_the_same_ages() {
    let e = engine();
    let gpu = &e.gpu;
    for frames in [2, 3, 8] {
        let build = |fast: bool| {
            let mut o = TexOptions::new(W, H);
            o.keep_static = true;
            o.static_frames = frames;
            o.fast_render = fast;
            o.linear_t = fast;
            o.repair = 2;
            o.iw = 128;
            o.ih = 96;
            let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
            for _ in 0..3 {
                g.add_input(gpu);
            }
            g.add_output(gpu);
            g
        };
        let (mut fast, mut exact) = (build(true), build(false));
        let mut protected = 0;
        for i in 0..24u32 {
            let (slot, rgba) = ((i % 3) as usize, overlay_pan(i));
            write(gpu, &fast, slot, &rgba);
            write(gpu, &exact, slot, &rgba);
            if i % 4 == 3 {
                fast.push_slot_idle(gpu, slot).unwrap();
                exact.push_slot_idle(gpu, slot).unwrap();
            } else {
                fast.push_slot(gpu, slot).unwrap();
                exact.push_slot(gpu, slot).unwrap();
            }
            let a = gpu.readback_t(&fast.sess[0].env["fast:age"]);
            let b = gpu.readback_t(&exact.sess[0].env["static:age"]);
            let differ = a.iter().zip(&b).filter(|(x, y)| x != y).count();
            assert_eq!(differ, 0, "pair {i}, protecting age {frames}: {differ} ages differ");
            protected = a.iter().filter(|v| **v >= (frames * frames) as f32).count();
        }
        assert!(protected > 500, "the overlay ends up protected ({protected} pixels, protecting age {frames})");
        if frames != 3 {
            continue;
        }
        // long enough for a counter to reach its ceiling of 255 and stay there
        for i in 24..300u32 {
            let (slot, rgba) = ((i % 3) as usize, overlay_pan(i));
            write(gpu, &fast, slot, &rgba);
            write(gpu, &exact, slot, &rgba);
            fast.push_slot_idle(gpu, slot).unwrap();
            exact.push_slot_idle(gpu, slot).unwrap();
            if i % 23 == 0 || i > 290 {
                let a = gpu.readback_t(&fast.sess[0].env["fast:age"]);
                let b = gpu.readback_t(&exact.sess[0].env["static:age"]);
                assert!(a == b, "pair {i}: the long run differs");
                assert!(i < 290 || a.contains(&(255.0 * frames as f32)), "a counter at its ceiling");
            }
        }
    }
}

#[test]
#[ignore = "requires a GPU"]
fn fast_render_matches_the_exact_render_on_a_pan() {
    let e = engine();
    let gpu = &e.gpu;
    let build = |fast: bool| {
        // the same blend in both: FH_V1 and FH_Pin are the fast render's
        let mut o = TexOptions { blend: crate::Blend::Soft, pin: false, anchor: false, ..TexOptions::new(W, H) };
        o.fast_render = fast;
        o.linear_t = fast;
        o.iw = 128;
        o.ih = 96;
        let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
        for _ in 0..3 {
            g.add_input(gpu);
        }
        g.add_output(gpu);
        g
    };
    let (mut fast, mut exact) = (build(true), build(false));
    let (worst, _, _) = worst_agreement(gpu, &mut fast, &mut exact, W, H);
    assert!(worst > 45.0, "the fast render departs from the exact render on a pan: {worst:.1} dB");
}

#[test]
#[ignore = "requires a GPU"]
fn video_without_cadence_keeps_two_pairs_and_takes_the_fast_render() {
    let e = engine();
    let gpu = &e.gpu;
    let build = |fast: bool| {
        let mut o = TexOptions { anchor: false, ..TexOptions::new(W, H) };
        o.mode = TexMode::Video;
        o.cadence = false;
        o.fast_render = fast;
        o.linear_t = fast;
        (o.iw, o.ih) = (128, 96);
        let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
        for _ in 0..3 {
            g.add_input(gpu);
        }
        g.add_output(gpu);
        g
    };
    let (mut fast, mut exact) = (build(true), build(false));
    assert_eq!((fast.sess.len(), exact.sess.len()), (2, 2), "the pair before the current one is cadence's alone");
    assert!(fast.sess[0].is_fast() && !exact.sess[0].is_fast());
    let state = |g: &GenTex, i: usize| g.sess[i].env["static:state"].buf.clone();
    assert!(Rc::ptr_eq(&state(&fast, 0), &state(&fast, 1)), "one set of static counters for both pairs");
    let (worst, _, _) = worst_agreement(gpu, &mut fast, &mut exact, W, H);
    assert!(worst > 45.0, "the fast render departs from the exact render in video mode: {worst:.1} dB");
}

#[test]
#[ignore = "requires a GPU"]
fn fast_render_with_precise_motion_matches_the_exact_render() {
    // above 960 px for the cascade, the internal size below the frame for the fast render
    let (w, h) = (1408, 320);
    let e = engine();
    let gpu = &e.gpu;
    let build = |fast: bool, precise: bool| {
        let mut o = TexOptions { blend: crate::Blend::Soft, pin: false, anchor: false, ..TexOptions::new(w, h) };
        o.fast_render = fast;
        o.linear_t = fast;
        o.precise = precise;
        (o.iw, o.ih) = (704, 160);
        let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
        for _ in 0..3 {
            g.add_input(gpu);
        }
        g.add_output(gpu);
        g
    };
    let (mut fast, mut exact) = (build(true, true), build(false, true));
    let (worst, precise_frame, _) = worst_agreement(gpu, &mut fast, &mut exact, w, h);
    assert!(worst > 45.0, "the fast render departs from the exact render with precise motion: {worst:.1} dB");
    let (mut plain, mut plain_exact) = (build(true, false), build(false, false));
    let (_, plain_frame, _) = worst_agreement(gpu, &mut plain, &mut plain_exact, w, h);
    assert_ne!(precise_frame, plain_frame, "precise motion is in effect on the fast render");
}

#[test]
#[ignore = "requires a GPU"]
fn video_counts_static_ages_like_realtime() {
    let e = engine();
    let gpu = &e.gpu;
    for fast in [false, true] {
        let build = |mode: TexMode| {
            let mut o = TexOptions::new(W, H);
            o.mode = mode;
            o.cadence = false;
            o.keep_static = true;
            o.static_frames = 3;
            o.fast_render = fast;
            o.linear_t = fast;
            o.repair = 2;
            (o.iw, o.ih) = (128, 96);
            let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
            for _ in 0..4 {
                g.add_input(gpu);
            }
            g.add_output(gpu);
            g
        };
        let (mut rt, mut video) = (build(TexMode::Realtime), build(TexMode::Video));
        let key = if fast { "fast:age" } else { "static:age" };
        for i in 0..24u32 {
            let (slot, rgba) = ((i % 4) as usize, overlay_pan(i));
            write(gpu, &rt, slot, &rgba);
            write(gpu, &video, slot, &rgba);
            rt.push_slot(gpu, slot).unwrap();
            video.push_slot(gpu, slot).unwrap();
            if i == 0 {
                continue;
            }
            let a = gpu.readback_t(&rt.sess[0].env[key]);
            let b = gpu.readback_t(&video.sess[video.order[2]].env[key]);
            let differ = a.iter().zip(&b).filter(|(x, y)| x != y).count();
            assert_eq!(differ, 0, "pair {i} (fast render {fast}): {differ} ages differ from realtime's");
        }
    }
}

#[test]
#[ignore = "requires a GPU"]
fn the_fused_fine_input_gives_the_frames_of_the_steps_it_replaces() {
    let e = engine();
    let gpu = &e.gpu;
    if !crate::net::fuse::enabled(gpu) {
        return;
    }
    // precise motion (the shifted input of the direct convolution) and the plain pair stage
    for (w, h, precise) in [(1408u32, 320u32, true), (1408, 320, false), (W, H, false)] {
        let build = |fuse: bool| {
            crate::net::fuse::OFF.with(|off| off.set(!fuse));
            let mut o = TexOptions::new(w, h);
            o.fast_render = true;
            o.linear_t = true;
            o.precise = precise;
            if precise {
                (o.iw, o.ih) = (704, 160);
            }
            let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
            for _ in 0..3 {
                g.add_input(gpu);
            }
            g.add_output(gpu);
            g
        };
        let (mut fused, mut steps) = (build(true), build(false));
        crate::net::fuse::OFF.with(|off| off.set(false));
        let fine = |g: &GenTex| {
            g.sess[0]
                .plan_pair
                .iter()
                .filter(|s| matches!(s, Step::Compute { pipe, .. } if pipe.starts_with("fine_")))
                .count()
        };
        assert!(fine(&fused) > 0 && fine(&steps) == 0, "{w}x{h}: the fusion applies, and is off when asked");
        let (worst, a, b) = worst_agreement(gpu, &mut fused, &mut steps, w, h);
        // bit-exact where f16 rounds alike in both kernels; Turing rounds some values one step apart (64 dB)
        assert!(
            a == b || worst > 60.0,
            "{w}x{h} precise {precise}: the fused input changes the frames ({worst:.1} dB)"
        );
    }
}

// FlyHighFG2 with precise motion at a size where the pair stage's two levels of each source are one pass of the
// texture (tex_pyr.wgsl), and the same session with the network-size picture made and filtered by two kernels
#[test]
#[ignore = "requires a GPU"]
fn the_pyramid_pass_gives_the_frames_of_the_passes_it_replaces() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/flyhighfg2");
    let e = Engine::load_with(&dir, &crate::EngineOptions::from_env()).expect("FlyHighFG2 and native GPU");
    let gpu = &e.gpu;
    // the frame's size padded to 32 is 576 lines over a network of 544: a ratio of 1.06, like 1080p at 1056
    let (w, h) = (1024u32, 576u32);
    let build = |pyramid: bool| {
        crate::net::build::PYRAMID_OFF.with(|off| off.set(!pyramid));
        let mut o = TexOptions::new(w, h);
        o.fast_render = true;
        o.linear_t = true;
        o.precise = true;
        (o.iw, o.ih) = (1024, 544);
        let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
        for _ in 0..3 {
            g.add_input(gpu);
        }
        g.add_output(gpu);
        g
    };
    let (mut fused, mut passes) = (build(true), build(false));
    crate::net::build::PYRAMID_OFF.with(|off| off.set(false));
    let pyramid = |g: &GenTex| g.sess[0].env.contains_key("fast:pyr:A:0.5");
    assert!(pyramid(&fused) && !pyramid(&passes), "the pyramid pass applies, and is off when asked");
    let (worst, a, b) = worst_agreement(gpu, &mut fused, &mut passes, w, h);
    assert!(a == b, "the pyramid pass changes the frames ({worst:.1} dB)");
}

#[test]
#[ignore = "requires a GPU"]
fn timing_a_pair_again_keeps_its_bend() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/flyhighfg2s");
    let e = Engine::load_with(&dir, &crate::EngineOptions::from_env()).expect("FlyHighFG2s and native GPU");
    let gpu = &e.gpu;
    let mut o = TexOptions { contrail: crate::Contrail::On, ..TexOptions::new(W, H) };
    o.fast_render = true;
    o.linear_t = true;
    o.iw = 128;
    o.ih = 96;
    let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
    for _ in 0..3 {
        g.add_input(gpu);
    }
    g.add_output(gpu);
    // a start from still, which FH_Contrail bends
    for (slot, pan) in [(0, 0), (1, 0), (2, 16)] {
        write(gpu, &g, slot, &pan_picture(W, H, pan));
        g.push_slot(gpu, slot).unwrap();
    }
    assert!(g.generate(gpu, 0.5, 0).unwrap());
    let before = pixels(gpu, &g.outs[0].0);
    gpu.replay(&g.last_source_frame_steps(gpu, 0).expect("two frames pushed"));
    assert!(g.generate(gpu, 0.5, 0).unwrap());
    let after = pixels(gpu, &g.outs[0].0);
    let mae = before.iter().zip(&after).map(|(p, q)| f64::from(p.abs_diff(*q))).sum::<f64>() / before.len() as f64;
    assert!(mae < 0.05, "the frame after the timing run differs by {mae:.3}");
}

/// `GenTex` on FlyHighFG2 after a start from still to a 16 px move, which the learned bend holds back.
fn after_a_start(e: &Engine, contrail: crate::Contrail) -> GenTex {
    let gpu = &e.gpu;
    let mut o = TexOptions { contrail, ..TexOptions::new(W, H) };
    o.fast_render = true;
    o.linear_t = true;
    o.iw = 128;
    o.ih = 96;
    let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
    for _ in 0..3 {
        g.add_input(gpu);
    }
    g.add_output(gpu);
    for (slot, pan) in [(0, 0), (1, 0), (2, 16)] {
        write(gpu, &g, slot, &pan_picture(W, H, pan));
        g.push_slot(gpu, slot).unwrap();
    }
    g
}

#[test]
#[ignore = "requires a GPU"]
fn the_mouse_gate_drops_the_bend_on_a_large_move() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/flyhighfg2");
    let e = Engine::load_with(&dir, &crate::EngineOptions::from_env()).expect("FlyHighFG2 and native GPU");
    let gpu = &e.gpu;
    let middle = |contrail, gate: bool| {
        let mut g = after_a_start(&e, contrail);
        g.set_contrail_gate(gpu, gate);
        assert!(g.generate(gpu, 0.5, 0).unwrap());
        pixels(gpu, &g.outs[0].0)
    };
    let mae =
        |a: &[u8], b: &[u8]| a.iter().zip(b).map(|(p, q)| f64::from(p.abs_diff(*q))).sum::<f64>() / a.len() as f64;
    let off = middle(crate::Contrail::Off, false);
    let bent = mae(&middle(crate::Contrail::Mouse, false), &off);
    let gated = mae(&middle(crate::Contrail::Mouse, true), &off);
    eprintln!("to the straight middle: gate off {bent:.3}, gate on {gated:.3}");
    assert!(bent > 1.0, "the bend shows while the gate is off: {bent:.3}");
    assert!(gated < 0.25 * bent, "16 px of a 192-line frame is past the gate: {gated:.3} of {bent:.3}");
}

// tex_down_sep.wgsl finds a tile's rows and a pixel's rows apart, and at some ratios (padded heights of 864, 1056 and
// 1568 to 800 lines) a bound is exactly whole: one row too many there, never filled, made the whole frame black
#[test]
#[ignore = "requires a GPU"]
fn no_frame_height_turns_the_fast_render_black() {
    let e = engine();
    let gpu = &e.gpu;
    for h in (26..=51).map(|n| n * 32) {
        let mut o = TexOptions { blend: crate::Blend::Soft, pin: false, anchor: false, ..TexOptions::new(128, h) };
        o.fast_render = true;
        o.linear_t = true;
        o.keep_static = false;
        // repair keeps the network's input at its own size, as precise motion does
        o.repair = 1;
        (o.iw, o.ih) = (64, 800);
        let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
        let still = pan_picture(128, h, 0);
        for slot in 0..2 {
            g.add_input(gpu);
            write(gpu, &g, slot, &still);
        }
        g.add_output(gpu);
        g.push_slot(gpu, 0).unwrap();
        g.push_slot(gpu, 1).unwrap();
        assert!(g.generate(gpu, 0.5, 0).unwrap());
        let out = pixels(gpu, &g.outs[0].0);
        let off = out.iter().zip(&still).map(|(p, q)| f64::from(p.abs_diff(*q))).sum::<f64>() / out.len() as f64;
        assert!(off < 8.0, "{h} lines: a still picture comes out {off:.1} levels off");
    }
}

/// `pan_picture` with a HUD over it that the world shows through: a half-dark panel with bars and a ring on it.
fn hud_picture(w: u32, h: u32, pan: u32) -> (Vec<u8>, Vec<bool>) {
    let mut v = pan_picture(w, h, pan);
    let mut hud = vec![false; (w * h) as usize];
    for y in h / 2..h / 2 + 64 {
        for x in w / 2..w / 2 + 96 {
            let (i, dx, dy) = ((y * w + x) as usize, x - w / 2, y - h / 2);
            hud[i] = true;
            let r = (dx as f32 - 70.0).hypot(dy as f32 - 32.0);
            let lit = (dx % 12 < 4 && (10..54).contains(&dy) && dx < 44) || (14.0..18.0).contains(&r);
            for c in 0..3 {
                let under = v[4 * i + c] as f32;
                v[4 * i + c] = if lit { 0.4 * under + 0.6 * 250.0 } else { 0.5 * under } as u8;
            }
        }
    }
    (v, hud)
}

/// `pan_picture` at twice its size: its fine pattern repeats every 14 px.
fn wide_picture(w: u32, h: u32, pan: u32) -> Vec<u8> {
    let small = pan_picture(w / 2, h / 2, pan / 2);
    let at = |x: u32, y: u32| 4 * (y / 2 * (w / 2) + x / 2) as usize;
    (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).flat_map(|(x, y)| small[at(x, y)..at(x, y) + 4].to_vec()).collect()
}

/// The middle of the last of 16 pairs of a pan, with and without FH_Anchor, and what a middle should show.
fn anchored_middles(
    e: &Engine,
    set: TexOptions,
    step: u32,
    picture: impl Fn(u32) -> (Vec<u8>, Vec<bool>),
) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<bool>) {
    let gpu = &e.gpu;
    let middle = |anchor: bool| {
        let o = TexOptions { anchor, fast_render: true, ..set.clone() };
        let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
        for _ in 0..3 {
            g.add_input(gpu);
        }
        g.add_output(gpu);
        for i in 0..17u32 {
            write(gpu, &g, (i % 3) as usize, &picture(i * step).0);
            g.push_slot(gpu, (i % 3) as usize).unwrap();
        }
        assert!(g.generate(gpu, 0.5, 0).unwrap());
        pixels(gpu, &g.outs[0].0)
    };
    let (truth, mask) = picture(15 * step + step / 2);
    (middle(false), middle(true), truth, mask)
}

#[test]
#[ignore = "requires a GPU"]
fn an_overlay_the_world_shows_through_is_held() {
    let e = engine();
    for half in [false, true] {
        let set = TexOptions { static_half: half, iw: 384, ih: 256, ..TexOptions::new(512, 320) };
        let (without, with, truth, hud) = anchored_middles(&e, set, 10, |pan| hud_picture(512, 320, pan));
        let off = |v: &[u8]| {
            let at = hud.iter().enumerate().filter(|(_, h)| **h).map(|(i, _)| i);
            let sum: f64 = at.flat_map(|i| 4 * i..4 * i + 3).map(|k| f64::from(v[k].abs_diff(truth[k]))).sum();
            sum / (3 * hud.iter().filter(|h| **h).count()) as f64
        };
        eprintln!(
            "cells {}: the HUD is off by {:.2}, with FH_Anchor {:.2}",
            half as u32 + 1,
            off(&without),
            off(&with)
        );
        assert!(off(&with) < 0.7 * off(&without), "held: {:.2} of {:.2}", off(&with), off(&without));
    }
}

#[test]
#[ignore = "requires a GPU"]
fn a_moving_world_has_nothing_to_anchor() {
    let e = engine();
    let set = TexOptions { iw: 384, ih: 256, ..TexOptions::new(512, 320) };
    let (without, with, ..) = anchored_middles(&e, set, 10, |pan| (pan_picture(512, 320, pan), Vec::new()));
    assert!(with == without, "no contour stays, so no pixel changes");
    // moved by the pattern's own period: it stays where it is, as a fence can, and is the world all the same
    let set = TexOptions { precise: true, iw: 704, ih: 320, ..TexOptions::new(1408, 640) };
    let (without, with, ..) = anchored_middles(&e, set, 14, |pan| (wide_picture(1408, 640, pan), Vec::new()));
    let off = with.iter().zip(&without).filter(|(a, b)| a != b).count() as f64 / with.len() as f64;
    eprintln!("a pan by the pattern's period: {:.2} % of the picture held", 100.0 * off);
    assert!(off < 0.05, "{:.2} % of the picture held", 100.0 * off);
}
