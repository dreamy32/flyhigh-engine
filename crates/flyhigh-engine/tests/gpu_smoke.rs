// on a device without shader-f16 the tests print why and pass, so a CI runner without a usable GPU stays green
use flyhigh_engine::api::{default_internal, Engine, Generator, Mode, Options};
use flyhigh_engine::{plan_dump, Blend, EngineOptions, NetOpts, SessionExt, TuneTable, CAND_DIRECT2, CAND_STAGED};
use std::path::PathBuf;

const W: u32 = 256;
const H: u32 = 192;

fn engine() -> Option<Engine> {
    engine_in("")
}

fn engine_in(model: &str) -> Option<Engine> {
    engine_with(model, &EngineOptions::default())
}

fn engine_with(model: &str, opts: &EngineOptions) -> Option<Engine> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models").join(model);
    match Engine::load_with(&dir, opts) {
        Ok(e) => Some(e),
        Err(e) if format!("{e:#}").contains("shader-f16") || format!("{e:#}").contains("adapter") => {
            eprintln!("skipped: {e:#}");
            None
        }
        Err(e) => panic!("engine: {e:#}"),
    }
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
fn mae(a: &[u8], b: &[u8]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).abs()).sum::<f64>() / a.len() as f64
}

#[test]
#[ignore]
fn realtime_inbetween_lies_between_its_neighbours() {
    let Some(e) = engine() else { return };
    let mut g = Generator::new(&e, Options::new(W, H)).unwrap();
    let (f0, f1, mid) = (frame(0.0), frame(8.0), frame(4.0));
    let out0 = g.push(&e, &f0, 2).unwrap();
    assert_eq!(out0.len(), 1, "first push returns the source frame only");
    assert!(out0[0].real);
    let out1 = g.push(&e, &f1, 2).unwrap();
    assert_eq!(out1.len(), 2, "then the in-between and the source frame");
    assert!(!out1[0].real && out1[1].real && (out1[0].phase - 0.5).abs() < 1e-6);
    let gen = &out1[0].rgba;
    assert!(gen.as_chunks::<4>().0.iter().all(|p| p[3] == 255), "alpha is opaque");
    let (to_mid, to_f0, to_f1) = (mae(gen, &mid), mae(gen, &f0), mae(gen, &f1));
    eprintln!("MAE to the true middle {to_mid:.2}, to f0 {to_f0:.2}, to f1 {to_f1:.2}");
    assert!(
        to_mid < to_f0 && to_mid < to_f1,
        "the in-between is closer to the true middle than to either source frame"
    );
    assert!(to_mid < 6.0, "and close in absolute terms");
}

#[test]
#[ignore]
fn video_mode_has_one_frame_of_lookahead() {
    let Some(e) = engine() else { return };
    let mut o = Options::new(W, H);
    o.mode = Mode::Video;
    o.cadence = true;
    let mut g = Generator::new(&e, o).unwrap();
    assert_eq!(g.warmup(), 3);
    assert!(g.push(&e, &frame(0.0), 2).unwrap().is_empty());
    assert!(g.push(&e, &frame(8.0), 2).unwrap().is_empty());
    let out = g.push(&e, &frame(16.0), 2).unwrap();
    assert_eq!(out.len(), 2, "the interval [f0, f1): its real slot and one in-between");
}

#[test]
#[ignore]
fn odd_frame_widths_work() {
    let Some(e) = engine() else { return };
    let mut g = Generator::new(&e, Options::new(266, 150)).unwrap(); // 266 * 4 bytes: not a 256-byte multiple
    let f = vec![200u8; 266 * 150 * 4];
    g.push(&e, &f, 2).unwrap();
    let out = g.push(&e, &f, 2).unwrap();
    assert_eq!(out[0].rgba.len(), 266 * 150 * 4);
}

fn with_hud(mut v: Vec<u8>) -> Vec<u8> {
    for y in 40..100u32 {
        for x in 30..140u32 {
            let o = ((y * W + x) * 4) as usize;
            let s = if (x / 3 + y / 5) % 4 == 0 { 230 } else { 40 };
            v[o] = s;
            v[o + 1] = s;
            v[o + 2] = s / 2;
            v[o + 3] = 255;
        }
    }
    for i in 0..21u32 {
        for (x, y) in [(118 + i, 140), (128, 130 + i)] {
            let o = ((y * W + x) * 4) as usize;
            v[o] = 255;
            v[o + 1] = 255;
            v[o + 2] = 255;
        }
    }
    v
}
fn rect_mae(a: &[u8], b: &[u8], r: (u32, u32, u32, u32)) -> f64 {
    let (mut s, mut n) = (0f64, 0u64);
    for y in r.2..r.3 {
        for x in r.0..r.1 {
            let o = ((y * W + x) * 4) as usize;
            for c in 0..3 {
                s += (a[o + c] as f64 - b[o + c] as f64).abs();
                n += 1;
            }
        }
    }
    s / n as f64
}
fn hud_mae(a: &[u8], b: &[u8]) -> f64 {
    let (mut s, mut n) = (0f64, 0u64);
    for y in 40..100u32 {
        for x in 30..140u32 {
            let o = ((y * W + x) * 4) as usize;
            for c in 0..3 {
                s += (a[o + c] as f64 - b[o + c] as f64).abs();
                n += 1;
            }
        }
    }
    s / n as f64
}

#[test]
#[ignore]
fn keep_static_holds_a_hud_still_over_motion() {
    let Some(e) = engine() else { return };
    // the HUD must stay static for a while before it is protected, hence a 12-frame pan
    let mid = with_hud(frame(11.0 * 12.0 + 6.0));
    let run = |keep: bool| {
        let mut o = Options::new(W, H);
        o.keep_static = keep;
        let mut g = Generator::new(&e, o).unwrap();
        let mut last = Vec::new();
        for i in 0..13 {
            let out = g.push(&e, &with_hud(frame(i as f32 * 12.0)), 2).unwrap();
            if out.len() == 2 {
                last = out[0].rgba.clone();
            }
        }
        last
    };
    let young = {
        let mut o = Options::new(W, H);
        o.keep_static = true;
        let mut g = Generator::new(&e, o).unwrap();
        g.push(&e, &with_hud(frame(0.0)), 2).unwrap();
        g.push(&e, &with_hud(frame(12.0)), 2).unwrap().remove(0).rgba
    };
    let young_off = {
        let mut g = Generator::new(&e, Options::new(W, H)).unwrap();
        g.push(&e, &with_hud(frame(0.0)), 2).unwrap();
        g.push(&e, &with_hud(frame(12.0)), 2).unwrap().remove(0).rgba
    };
    // kernel choices may differ between two builds: compare loosely
    eprintln!("one static pair: protection on vs off MAE {:.3}", mae(&young, &young_off));
    assert!(mae(&young, &young_off) < 0.05, "one static pair is not enough to protect anything");
    let (off, on) = (run(false), run(true));
    let (cross, ring) = ((112, 145, 124, 157), (140, 175, 40, 100));
    eprintln!(
        "crosshair MAE: off {:.2}, on {:.2} | right of the HUD: off {:.2}, on {:.2}",
        rect_mae(&off, &mid, cross),
        rect_mae(&on, &mid, cross),
        rect_mae(&off, &mid, ring),
        rect_mae(&on, &mid, ring)
    );
    assert!(
        rect_mae(&on, &mid, cross) < 0.5 * rect_mae(&off, &mid, cross),
        "the crosshair is not smeared along the motion"
    );
    eprintln!(
        "HUD MAE: protection off {:.2}, on {:.2} | whole frame vs true middle: off {:.2}, on {:.2}",
        hud_mae(&off, &mid),
        hud_mae(&on, &mid),
        mae(&off, &mid),
        mae(&on, &mid)
    );
    assert!(hud_mae(&on, &mid) < 0.5, "the HUD is reproduced exactly");
    assert!(hud_mae(&on, &mid) <= hud_mae(&off, &mid));
    assert!(mae(&on, &mid) <= mae(&off, &mid) + 0.05, "and the rest of the frame is not worse");
}

fn line_art(dy: f32) -> Vec<u8> {
    let mut v = vec![0u8; (W * H * 4) as usize];
    for y in 0..H {
        for x in 0..W {
            let (fx, fy) = (x as f32, y as f32 - dy);
            let fill = if fx + 0.3 * fy < 150.0 { [225u8, 205, 170] } else { [170, 140, 100] };
            let on_line = [(fy - 0.25 * fx - 40.0).abs(), (fy + 0.1 * fx - 120.0).abs(), (fx + 0.3 * fy - 150.0).abs()]
                .iter()
                .any(|d| *d < 1.0);
            let c = if on_line { [60u8, 45, 35] } else { fill };
            let o = ((y * W + x) * 4) as usize;
            v[o..o + 3].copy_from_slice(&c);
            v[o + 3] = 255;
        }
    }
    v
}

#[test]
#[ignore]
fn keep_static_leaves_line_art_on_a_pan_alone() {
    let Some(e) = engine() else { return };
    let run = |keep: bool| {
        let mut o = Options::new(W, H);
        o.keep_static = keep;
        let mut g = Generator::new(&e, o).unwrap();
        let mut last = Vec::new();
        for i in 0..14 {
            let out = g.push(&e, &line_art(i as f32 * 6.0), 2).unwrap();
            if out.len() == 2 {
                last = out[0].rgba.clone();
            }
        }
        last
    };
    let (off, on) = (run(false), run(true));
    // protection may differ where the unprotected render holds a fill pixel for a pair, but must not add wrong pixels
    let truth = line_art(12.5 * 6.0);
    let wrong = |img: &[u8]| {
        img.chunks(4).zip(truth.chunks(4)).filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 30)).count()
    };
    let (w_off, w_on) = (wrong(&off), wrong(&on));
    eprintln!("line art pan: pixels off the true in-between by more than 30: protection off {w_off}, on {w_on}");
    assert!(w_on <= w_off + 20, "protection left {w_on} wrong pixels of moving line art against {w_off} without it");
}

#[test]
#[ignore]
fn keep_static_after_a_still_camera_has_no_coincidence_ghost() {
    let Some(e) = engine() else { return };
    let run = |keep: bool| {
        let mut o = Options::new(W, H);
        o.keep_static = keep;
        let mut g = Generator::new(&e, o).unwrap();
        let mut mids = Vec::new();
        for i in 0..14 {
            let dx = if i < 10 { 0.0 } else { (i - 9) as f32 * 12.0 };
            let out = g.push(&e, &with_hud(frame(dx)), 2).unwrap();
            if out.len() == 2 {
                mids.push(out[0].rgba.clone());
            }
        }
        mids
    };
    let (off, on) = (run(false), run(true));
    // mids[k] is the middle of pair (k, k + 1): the first moving pair is k = 9, its truth the pattern at 6 px
    let truth = |k: usize| with_hud(frame(if k < 9 { 0.0 } else { (k as f32 - 9.0) * 12.0 + 6.0 }));
    let first = (mae(&on[9], &truth(9)), mae(&off[9], &truth(9)));
    eprintln!("first moving pair vs truth: protection on {:.2}, off {:.2}", first.0, first.1);
    assert!(first.0 <= first.1 + 0.05, "the first moving pair is no worse with protection than without");
    let k = on.len() - 1;
    eprintln!("HUD after the pan: on {:.2}, off {:.2}", hud_mae(&on[k], &truth(k)), hud_mae(&off[k], &truth(k)));
    assert!(hud_mae(&on[k], &truth(k)) < 0.5, "the HUD is held again once verified over the motion");
}

fn with_counter(mut v: Vec<u8>, digit: usize) -> Vec<u8> {
    const SEGMENTS: [&str; 10] =
        ["abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg", "abc", "abcdefg", "abcdfg"];
    for (seg, (x0, x1, y0, y1)) in "abcdefg".chars().zip([
        (0, 24, 0, 2),
        (22, 24, 0, 20),
        (22, 24, 20, 40),
        (0, 24, 38, 40),
        (0, 2, 20, 40),
        (0, 2, 0, 20),
        (0, 24, 19, 21),
    ]) {
        if !SEGMENTS[digit % 10].contains(seg) {
            continue;
        }
        for y in 140 + y0..140 + y1 {
            for x in 194 + x0..194 + x1 {
                let o = ((y * W + x) * 4) as usize;
                v[o..o + 3].copy_from_slice(&[240, 240, 240]);
            }
        }
    }
    v
}

#[test]
#[ignore]
fn keep_static_holds_a_counter_that_changes_in_place() {
    let Some(e) = engine() else { return };
    // a pan of 12 px per frame under a counter that counts every 6 frames
    let digit = |i: usize| i / 6;
    let run = |keep: bool| {
        let mut o = Options::new(W, H);
        o.keep_static = keep;
        o.static_frames = 8;
        let mut g = Generator::new(&e, o).unwrap();
        let mut mids = Vec::new();
        for i in 0..36usize {
            let out = g.push(&e, &with_counter(frame(i as f32 * 12.0), digit(i)), 2).unwrap();
            if out.len() == 2 {
                mids.push((i - 1, out[0].rgba.clone()));
            }
        }
        mids
    };
    let (off, on) = (run(false), run(true));
    let counter = (190, 222, 136, 184);
    let held = |mids: &[(usize, Vec<u8>)]| {
        let steady: Vec<f64> = mids
            .iter()
            .filter(|(k, _)| *k >= 12 && digit(*k) == digit(k + 1))
            .map(|(k, img)| rect_mae(img, &with_counter(frame(*k as f32 * 12.0 + 6.0), digit(*k)), counter))
            .collect();
        steady.iter().sum::<f64>() / steady.len() as f64
    };
    let whole = |mids: &[(usize, Vec<u8>)]| {
        let (k, img) = mids.last().unwrap();
        mae(img, &with_counter(frame(*k as f32 * 12.0 + 6.0), digit(*k)))
    };
    eprintln!(
        "counter between its changes, MAE: protection off {:.2}, on {:.2} | whole last frame: off {:.2}, on {:.2}",
        held(&off),
        held(&on),
        whole(&off),
        whole(&on)
    );
    assert!(held(&on) < 0.3 * held(&off), "the counter stands still between its changes");
    assert!(whole(&on) <= whole(&off) + 0.05, "and the rest of the frame is not worse");
}

#[test]
#[ignore]
fn a_pan_keeps_its_edges() {
    let Some(e) = engine() else { return };
    // 24 px between the frames: a 12 px band at each side shows in one source only
    let mut g = Generator::new(&e, Options::new(W, H)).unwrap();
    g.push(&e, &frame(0.0), 2).unwrap();
    let mid = g.push(&e, &frame(24.0), 2).unwrap().remove(0).rgba;
    let truth = frame(12.0);
    let band = |x0: u32, x1: u32| rect_mae(&mid, &truth, (x0, x1, 0, H));
    let (left, right, middle) = (band(0, 12), band(W - 12, W), band(W / 4, 3 * W / 4));
    eprintln!("pan MAE: left edge {left:.2}, right edge {right:.2}, middle {middle:.2}");
    assert!(left.max(right) < 2.0, "the edges of a pan take the source that shows them");
}

#[test]
#[ignore]
fn fast_render_matches_the_exact_render() {
    let Some(e) = engine() else { return };
    // above 960 px, so the network runs at the 480-line rung and the fast render applies
    let (w, h) = (1280u32, 720u32);
    let frame = |dx: f32| -> Vec<u8> {
        let mut v = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let o = ((y * w + x) * 4) as usize;
                let u = (x as f32 - dx) * 0.05;
                v[o] = (128.0 + 100.0 * u.sin()) as u8;
                v[o + 1] = (128.0 + 90.0 * (u * 0.7 + y as f32 * 0.03).cos()) as u8;
                v[o + 2] = (128.0 + 80.0 * (y as f32 * 0.04).sin()) as u8;
                v[o + 3] = 255;
            }
        }
        v
    };
    let run = |fast: bool, linear: bool| {
        let mut o = Options::new(w, h);
        o.fast_render = fast;
        o.linear_t = linear;
        let mut g = Generator::new(&e, o).unwrap();
        g.push(&e, &frame(0.0), 4).unwrap();
        g.push(&e, &frame(16.0), 4).unwrap().into_iter().filter(|f| !f.real).map(|f| f.rgba).collect::<Vec<_>>()
    };
    let (exact, fast, lin) = (run(false, false), run(true, false), run(true, true));
    for i in 0..3 {
        let truth = frame(4.0 * (i + 1) as f32);
        eprintln!(
            "phase {}: exact {:.2}, fast {:.2}, fast+linear {:.2} (MAE to the true frame); fast vs exact {:.3}",
            i + 1,
            mae(&exact[i], &truth),
            mae(&fast[i], &truth),
            mae(&lin[i], &truth),
            mae(&fast[i], &exact[i])
        );
        assert!(mae(&fast[i], &exact[i]) < 0.5, "the fast render reproduces the exact one");
        assert!(mae(&lin[i], &truth) < mae(&exact[i], &truth) + 1.0, "linear t stays close on linear motion");
    }
}

// static protection is off: its state is the one thing a fresh generator lacks
#[test]
#[ignore]
fn frames_do_not_depend_on_what_was_carried_over() {
    let Some(e) = engine() else { return };
    let (w, h) = (1280u32, 720u32);
    let frame = |i: u32| -> Vec<u8> {
        let mut v = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let u = (x as f32 - i as f32 * 9.0) * 0.05;
                let o = ((y * w + x) * 4) as usize;
                v[o] = (128.0 + 100.0 * u.sin()) as u8;
                v[o + 1] = (128.0 + 90.0 * (u * 0.7 + y as f32 * 0.03).cos()) as u8;
                v[o + 2] = if (x / 7 + y / 5 + i).is_multiple_of(9) { 230 } else { 40 };
                v[o + 3] = 255;
            }
        }
        v
    };
    let options = || {
        let mut o = Options::new(w, h);
        o.keep_static = false;
        o.fast_render = true;
        o.linear_t = true;
        o
    };
    let generated = |out: Vec<flyhigh_engine::api::OutFrame>| -> Vec<Vec<u8>> {
        out.into_iter().filter(|f| !f.real).map(|f| f.rgba).collect()
    };
    let mut running = Generator::new(&e, options()).unwrap();
    running.push(&e, &frame(0), 3).unwrap();
    for i in 1..6 {
        let carried = generated(running.push(&e, &frame(i), 3).unwrap());
        let mut fresh = Generator::new(&e, options()).unwrap();
        fresh.push(&e, &frame(i - 1), 3).unwrap();
        let recomputed = generated(fresh.push(&e, &frame(i), 3).unwrap());
        assert_eq!(carried.len(), 2);
        assert!(carried == recomputed, "pair {i}: the frames differ");
    }
}

#[test]
#[ignore]
fn zero_input_channels_leave_a_tiled_conv_unchanged() {
    use flyhigh_engine::{ConvArgs, Tensor, TiledOpts};
    let Some(e) = engine() else { return };
    let gpu = &e.gpu;
    let noise = |n: u32, k: u32| -> Vec<f32> {
        (0..n).map(|i| ((i.wrapping_mul(k) >> 7) % 1000) as f32 / 1000.0 - 0.5).collect()
    };
    let mut runs = 0;
    for (cin, cout, h, w, zero) in [
        (155u32, 48u32, 24u32, 40u32, (82u32, 130u32)),
        (279, 96, 12, 20, (150, 230)),
        (40, 24, 24, 40, (5, 31)),
        (64, 12, 20, 36, (0, 40)),
    ] {
        let mut xin = noise(cin * h * w, 7919);
        xin[(zero.0 * h * w) as usize..(zero.1 * h * w) as usize].fill(0.0);
        let x = Tensor { buf: gpu.buf(&xin), c: cin, h, w, c0: 0, scale: 1.0 };
        let (bb, kp, np) =
            gpu.buildb(&noise(cout * cin * 9, 104729).iter().map(|v| v * 0.1).collect::<Vec<_>>(), cin, cout);
        let (bias, slope) = (gpu.buf(&noise(cout, 31)), gpu.buf(&vec![0.2f32; cout as usize]));
        let res = Tensor { buf: gpu.buf(&noise(cout * h * w, 613)), c: cout, h, w, c0: 0, scale: 1.0 };
        let args = ConvArgs { x: &x, weights: &bb, bias: &bias, slope: &slope, cin, cout, kp, np, cinp: 0, stride: 1 };
        let shapes: &[(u8, u32)] =
            if cout > 32 { &[(0, 32), (1, 32), (2, 32), (3, 32)] } else { &[(0, 32), (0, 16), (0, 8)] };
        for &(variant, tn_small) in shapes {
            if tn_small == 8 && cout > 16 {
                continue;
            }
            for ks in [0, 1, 2, 4] {
                for with_res in [false, true] {
                    let run = |zero: (u32, u32)| {
                        let opts = TiledOpts { variant, ks, tn_small, zero };
                        let (out, steps) = gpu.conv_tiled_with(&args, opts, with_res.then_some(&res));
                        gpu.replay(&steps);
                        gpu.wait();
                        gpu.readback(&out.buf, out.n())
                    };
                    let (skipped, full) = (run(zero), run((0, 0)));
                    assert!(full.iter().any(|v| *v != 0.0));
                    assert!(
                        skipped.iter().zip(&full).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{cin}->{cout} variant {variant} tile {tn_small} split {ks} residual {with_res}"
                    );
                    runs += 1;
                }
            }
        }
    }
    assert_eq!(runs, 104);
}

// `direct2` splits its 64 threads into two subgroups by `lid / 32`, so a plan runs it only where every subgroup is 32
// lanes (an RTX 5070 Ti). Where a subgroup can be wider (a Radeon 890M with FH_COOP_ANY=1: 32 to 64 lanes) a tune
// table naming it is not used, and the plan is the one without the table
#[test]
#[ignore]
fn a_plan_runs_direct2_only_where_subgroups_are_32_lanes() {
    // the tensor-core kernels are Vulkan's; the fixed routing, so the plan does not depend on timings
    let opts = EngineOptions { backend: Some(wgpu::Backends::VULKAN), autotune: false, ..EngineOptions::default() };
    let Some(e) = engine_with("", &opts) else { return };
    if !e.gpu.coop {
        eprintln!("skipped: {} has no tensor-core kernels", e.gpu.name);
        return;
    }
    let (iw, ih) = default_internal(W, H);
    let plan = |tune: Option<&TuneTable>| {
        let mut s = SessionExt::new(&e.gpu, &e.blob, &e.ops, W, H, 1, iw, ih, tune, &NetOpts::new(&e.blob));
        s.add_input(&e.gpu);
        s.add_input(&e.gpu);
        plan_dump(&s.pair_steps(&e.gpu, 0, 1))
    };
    let runs = |dump: &str, kernel: &str| dump.lines().filter(|l| l.split_whitespace().nth(1) == Some(kernel)).count();
    let fixed = plan(None);
    // the shapes the fixed routing gives `direct` are the ones `direct2` can take: (cin, cout, h, w, stride) of P
    let mut table = TuneTable::new();
    for line in fixed.lines().filter(|l| l.split_whitespace().nth(1) == Some("fdirect32")) {
        let words = line.rsplit(']').next().unwrap().split_whitespace();
        let p: Vec<u32> = words.map(|w| u32::from_str_radix(w, 16).unwrap()).collect();
        table.insert((p[0], p[9], p[1], p[2], p[5]), CAND_DIRECT2);
    }
    assert!(!table.is_empty(), "the fixed tensor-core plan has direct convs:\n{fixed}");
    let tuned = plan(Some(&table));
    let direct2 = runs(&tuned, "fdirect32k2");
    eprintln!("{}: 32-lane subgroups {}, {} shapes, {direct2} direct2 steps", e.gpu.name, e.gpu.sub32, table.len());
    if e.gpu.sub32 {
        assert_eq!(direct2, runs(&fixed, "fdirect32"), "the table's direct2 takes direct's steps:\n{tuned}");
    } else {
        assert_eq!(direct2, 0, "direct2 is not offered:\n{tuned}");
        assert_eq!(tuned, fixed, "the plan of the fixed routing");
    }
}

// the staged tensor-core convs (`conv_staged_mx.wgsl`, `conv_staged_mw.wgsl`) against the reference conv: widths of a
// multiple of 16 (mx) and others (mw), planes that are not a multiple of 8 px or hold fewer than 32 (mx, copied
// element by element), heights the 4-row tile does not divide, partial 16-channel chunks, one and two 64-channel tiles,
// and small frames one or two tiles wide (16x12, 32x24, 4x3, 8x6), where every patch touches the border and, in
// mw, every matrix window runs into another row or channel
#[test]
#[ignore]
fn staged_convs_match_the_reference_conv() {
    use flyhigh_engine::{ConvArgs, OpOutput, Tensor};
    let opts = EngineOptions { backend: Some(wgpu::Backends::VULKAN), ..EngineOptions::default() };
    let Some(e) = engine_with("", &opts) else { return };
    let gpu = &e.gpu;
    if !gpu.coop {
        eprintln!("skipped: {} has no tensor-core kernels", gpu.name);
        return;
    }
    let noise = |n: u32, k: u32| -> Vec<f32> {
        (0..n).map(|i| ((i.wrapping_mul(k) >> 7) % 1000) as f32 / 1000.0 - 0.5).collect()
    };
    let read = |(out, steps): OpOutput| {
        gpu.replay(&steps);
        gpu.wait();
        gpu.readback(&out.buf, out.n())
    };
    for (cin, cout, h, w, kernel) in [
        (64u32, 64u32, 33u32, 48u32, "staged_mx"),
        (163, 70, 26, 64, "staged_mx"),
        (12, 7, 24, 16, "staged_mx"),
        (64, 64, 21, 37, "staged_mx"),
        (17, 32, 4, 4, "staged_mx"),
        (72, 72, 12, 16, "staged_mx"),
        (279, 96, 12, 16, "staged_mx"),
        (155, 48, 24, 32, "staged_mx"),
        (32, 32, 3, 4, "staged_mx"),
        (64, 64, 25, 40, "staged_mw"),
        (163, 70, 26, 44, "staged_mw"),
        (163, 64, 62, 108, "staged_mw"),
        (12, 7, 24, 37, "staged_mw"),
        (17, 32, 8, 4, "staged_mw"),
        (64, 64, 6, 8, "staged_mw"),
        (189, 96, 6, 8, "staged_mw"),
    ] {
        let x = Tensor { buf: gpu.buf(&noise(cin * h * w, 7919)), c: cin, h, w, c0: 0, scale: 1.0 };
        let wf: Vec<f32> = noise(cout * cin * 9, 104729).iter().map(|v| v * 0.1).collect();
        let (raw, bias, slope) = (gpu.buf(&wf), gpu.buf(&noise(cout, 31)), gpu.buf(&vec![0.2f32; cout as usize]));
        let (bb, kp, np, cinp) = gpu.buildb_tap(&wf, cin, cout);
        let args = ConvArgs { x: &x, weights: &bb, bias: &bias, slope: &slope, cin, cout, kp, np, cinp, stride: 1 };
        let what = format!("{cin}->{cout} {w}x{h}");
        let want = read(gpu.conv(&ConvArgs { weights: &raw, kp: 0, np: 0, cinp: 0, ..args }, 1));
        let staged = gpu.conv_staged(&args, 0);
        let dump = plan_dump(&staged.1);
        assert!(dump.split_whitespace().any(|t| t == kernel), "{what} runs {kernel}:\n{dump}");
        let got = read(staged);
        assert_eq!(got.len(), want.len());
        assert!(want.iter().any(|v| *v != 0.0));
        // two f16 steps of the largest output: both kernels accumulate in f32, in another order
        let tol = want.iter().fold(0f32, |m, v| m.max(v.abs())) / 512.0;
        let bad = got.iter().zip(&want).filter(|(a, b)| a.is_nan() || (*a - *b).abs() > tol).count();
        let max = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("{what} {kernel}: max |d| {max:.2e}, tolerance {tol:.2e}");
        assert_eq!(bad, 0, "{what} {kernel}: values off the reference conv");
    }
}

// a tune table naming `staged` for every stride-1 conv puts it in the plan where there are tensor cores, and is not
// used where there are none
#[test]
#[ignore]
fn a_plan_runs_staged_only_on_tensor_cores() {
    let vulkan = EngineOptions { backend: Some(wgpu::Backends::VULKAN), autotune: false, ..EngineOptions::default() };
    let portable = EngineOptions { tensor_cores: false, ..vulkan.clone() };
    for opts in [vulkan, portable] {
        let Some(e) = engine_with("", &opts) else { return };
        let (iw, ih) = default_internal(W, H);
        let plan = |tune: Option<&TuneTable>| {
            let mut s = SessionExt::new(&e.gpu, &e.blob, &e.ops, W, H, 1, iw, ih, tune, &NetOpts::new(&e.blob));
            s.add_input(&e.gpu);
            s.add_input(&e.gpu);
            plan_dump(&s.pair_steps(&e.gpu, 0, 1))
        };
        let kernel = |l: &str| l.split_whitespace().nth(1).unwrap_or_default().to_string();
        let fixed = plan(None);
        let mut table = TuneTable::new();
        let mut convs = 0;
        for line in fixed.lines() {
            let k = kernel(line);
            if !(k.starts_with("fused") || k.starts_with("fdirect") || k.starts_with("tconv")) {
                continue;
            }
            // (cin, cout, h, w, stride) of P
            let words = line.rsplit(']').next().unwrap().split_whitespace();
            let p: Vec<u32> = words.map(|w| u32::from_str_radix(w, 16).unwrap()).collect();
            if p[5] == 1 {
                table.insert((p[0], p[9], p[1], p[2], p[5]), CAND_STAGED);
                convs += 1;
            }
        }
        assert!(convs > 0, "the fixed plan has stride-1 convs:\n{fixed}");
        let tuned = plan(Some(&table));
        let staged = tuned.lines().filter(|l| kernel(l).starts_with("staged_")).count();
        eprintln!("{}: tensor cores {}, {convs} convs, {staged} staged steps", e.gpu.name, e.gpu.coop);
        if e.gpu.coop {
            assert_eq!(staged, convs, "every stride-1 conv runs staged:\n{tuned}");
        } else {
            assert_eq!(tuned, fixed, "the plan of the fixed routing");
        }
    }
}

// a conv with a fused residual stores what the two steps store: the activation rounded to the tensor type, then the
// sum rounded to it. A kernel that widens the rounded activation for the sum loses the first rounding where the
// compiler folds the round trip
#[test]
#[ignore]
fn a_fused_residual_is_the_stored_activation_plus_the_residual() {
    use flyhigh_engine::{ConvArgs, OpOutput, Tensor, TiledOpts};
    let Some(e) = engine() else { return };
    let gpu = &e.gpu;
    let noise = |n: u32, k: u32| -> Vec<f32> {
        (0..n).map(|i| ((i.wrapping_mul(k) >> 7) % 1000) as f32 / 1000.0 - 0.5).collect()
    };
    let read = |(out, steps): OpOutput| {
        gpu.replay(&steps);
        gpu.wait();
        gpu.readback(&out.buf, out.n())
    };
    let sum = |a: f32, b: f32| if gpu.f32_mode { a + b } else { half::f16::from_f64(a as f64 + b as f64).to_f32() };
    let mut runs = 0;
    for (cin, cout, h, w, stride) in
        [(64u32, 64u32, 21u32, 37u32, 1u32), (155, 48, 24, 40, 1), (32, 64, 26, 50, 2), (40, 24, 23, 41, 1)]
    {
        let x = Tensor { buf: gpu.buf(&noise(cin * h * w, 7919)), c: cin, h, w, c0: 0, scale: 1.0 };
        let wf: Vec<f32> = noise(cout * cin * 9, 104729).iter().map(|v| v * 0.1).collect();
        let (bias, slope) = (gpu.buf(&noise(cout, 31)), gpu.buf(&vec![0.2f32; cout as usize]));
        let (bb, kp, np) = gpu.buildb(&wf, cin, cout);
        let tiled = ConvArgs { x: &x, weights: &bb, bias: &bias, slope: &slope, cin, cout, kp, np, cinp: 0, stride };
        let (shape, _) = gpu.conv_tiled_with(&tiled, TiledOpts::default(), None);
        let (ho, wo) = (shape.h, shape.w);
        let res = Tensor { buf: gpu.buf(&noise(cout * ho * wo, 613)), c: cout, h: ho, w: wo, c0: 0, scale: 1.0 };
        let r = gpu.readback(&res.buf, res.n());
        let mut check = |kernel: String, conv: &dyn Fn(Option<&Tensor>) -> OpOutput| {
            let (plain, fused) = (read(conv(None)), read(conv(Some(&res))));
            assert!(plain.iter().any(|v| *v != 0.0));
            let off = (0..fused.len()).filter(|&i| fused[i].to_bits() != sum(plain[i], r[i]).to_bits()).count();
            assert_eq!(off, 0, "{cin}->{cout} {w}x{h} stride {stride} {kernel}: values off the two steps");
            runs += 1;
        };
        let tiles: &[(u8, u32)] = match (cout > 32, stride) {
            (true, 1) => &[(0, 32), (1, 32), (2, 32), (3, 32), (4, 32), (5, 32), (6, 32)],
            (true, _) => &[(0, 32), (5, 32), (6, 32)],
            _ => &[(0, 32), (0, 16), (5, 32)],
        };
        for &(variant, tn_small) in tiles {
            for ks in [1, 4] {
                let opts = TiledOpts { variant, ks, tn_small, zero: (0, 0) };
                check(format!("tiled {variant} tile {tn_small} split {ks}"), &|with| {
                    gpu.conv_tiled_with(&tiled, opts, with)
                });
            }
        }
        if stride == 1 {
            let (u, cinp, unp) = gpu.buildu_wino(&wf, cin, cout);
            let wino =
                ConvArgs { x: &x, weights: &u, bias: &bias, slope: &slope, cin, cout, kp: 0, np: unp, cinp, stride };
            for tm64 in [false, true] {
                check(format!("winograd, 64-tile block {tm64}"), &|with| gpu.conv_wino(&wino, tm64, (0, 0), with));
            }
        }
    }
    assert_eq!(runs, 46);
}

// the patch kernels (`conv_patch.wgsl`, `TiledOpts` variants 5 and 6) sum the same terms in the same order as the row
// strip at the same split-K: compared with it at stride 1 and 2, with and without a residual or skipped zero
// channels, on frames the patches don't divide. Bit-equal on an RTX 5070 Ti and on a Radeon 890M under D3D12; on the
// 890M under Vulkan 6 of the 1,648,512 values differ, so a run may have a few values a rounding step off
#[test]
#[ignore]
fn patch_convs_match_the_row_strip() {
    use flyhigh_engine::{ConvArgs, Tensor, TiledOpts};
    let Some(e) = engine() else { return };
    let gpu = &e.gpu;
    let noise = |n: u32, k: u32| -> Vec<f32> {
        (0..n).map(|i| ((i.wrapping_mul(k) >> 7) % 1000) as f32 / 1000.0 - 0.5).collect()
    };
    let (mut runs, mut differ, mut values) = (0, 0, 0);
    for (cin, cout, h, w, stride, zero) in [
        (64u32, 64u32, 21u32, 37u32, 1u32, (0u32, 0u32)),
        (155, 48, 24, 40, 1, (82, 130)),
        (32, 64, 26, 50, 2, (0, 0)),
        (40, 24, 23, 41, 1, (5, 31)),
        (24, 8, 30, 34, 2, (0, 0)),
        (3, 32, 33, 61, 2, (0, 0)),
    ] {
        let mut xin = noise(cin * h * w, 7919);
        xin[(zero.0 * h * w) as usize..(zero.1 * h * w) as usize].fill(0.0);
        let x = Tensor { buf: gpu.buf(&xin), c: cin, h, w, c0: 0, scale: 1.0 };
        let (bb, kp, np) =
            gpu.buildb(&noise(cout * cin * 9, 104729).iter().map(|v| v * 0.1).collect::<Vec<_>>(), cin, cout);
        let (bias, slope) = (gpu.buf(&noise(cout, 31)), gpu.buf(&vec![0.2f32; cout as usize]));
        let args = ConvArgs { x: &x, weights: &bb, bias: &bias, slope: &slope, cin, cout, kp, np, cinp: 0, stride };
        let (shape, _) = gpu.conv_tiled_with(&args, TiledOpts::default(), None);
        let (ho, wo) = (shape.h, shape.w);
        let res = Tensor { buf: gpu.buf(&noise(cout * ho * wo, 613)), c: cout, h: ho, w: wo, c0: 0, scale: 1.0 };
        let patches: &[u8] = if cout > 32 { &[5, 6] } else { &[5] };
        for ks in [1, 2, 4] {
            for with_res in [false, true] {
                let run = |variant: u8| {
                    let opts = TiledOpts { variant, ks, tn_small: 32, zero };
                    let (out, steps) = gpu.conv_tiled_with(&args, opts, with_res.then_some(&res));
                    gpu.replay(&steps);
                    gpu.wait();
                    gpu.readback(&out.buf, out.n())
                };
                let strip = run(0);
                assert!(strip.iter().any(|v| *v != 0.0));
                // an f16 step of the largest output
                let step = strip.iter().fold(0f32, |m, v| m.max(v.abs())) / 1024.0;
                for &variant in patches {
                    let patch = run(variant);
                    let off: Vec<f32> = (patch.iter().zip(&strip))
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .map(|(a, b)| (a - b).abs())
                        .collect();
                    let what = format!(
                        "{cin}->{cout} {w}x{h} stride {stride} variant {variant} split {ks} residual {with_res}"
                    );
                    // a tie is one f32 in 8192
                    assert!(off.len() <= 1 + strip.len() / 4096, "{what}: {} values differ", off.len());
                    assert!(off.iter().all(|d| *d <= step), "{what}: more than a rounding step apart");
                    differ += off.len();
                    values += strip.len();
                    runs += 1;
                }
            }
        }
    }
    assert_eq!(runs, 54);
    eprintln!("{}: {differ} of {values} values a rounding step off the row strip", gpu.name);
}

// a coarse cascade level can have a plane of an odd size, or of one not a multiple of 4 (1440 x 1080 and 2560 x 1080
// on precise motion): the concat and the split-K reduce must address it by element
#[test]
#[ignore]
fn odd_planes_concat_and_reduce_like_even_ones() {
    use flyhigh_engine::{ConvArgs, Tensor, TiledOpts};
    let Some(e) = engine() else { return };
    let gpu = &e.gpu;
    let noise = |n: u32, k: u32| -> Vec<f32> {
        (0..n).map(|i| ((i.wrapping_mul(k) >> 7) % 1000) as f32 / 1000.0 - 0.5).collect()
    };
    for (h, w) in [(15u32, 27u32), (25, 59), (25, 46)] {
        let (a, b) = (noise(5 * h * w, 7919), noise(4 * h * w, 104729));
        let ta = Tensor { buf: gpu.buf(&a), c: 3, h, w, c0: 2, scale: 1.0 };
        let tb = Tensor { buf: gpu.buf(&b), c: 3, h, w, c0: 1, scale: 0.5 };
        let (out, steps) = gpu.concat(&[ta.clone(), tb.clone()]);
        gpu.replay(&steps);
        gpu.wait();
        let got = gpu.readback(&out.buf, out.n());
        let n = (h * w) as usize;
        let want: Vec<f32> = a[2 * n..5 * n].iter().copied().chain(b[n..4 * n].iter().map(|v| v * 0.5)).collect();
        assert_eq!(got.len(), want.len());
        let bad = got.iter().zip(&want).filter(|(g, w)| (*g - *w).abs() > 1e-3).count();
        assert_eq!(bad, 0, "concat at {h} x {w}: {bad} of {} elements", got.len());

        let (cin, cout) = (279u32, 96u32);
        let x = Tensor { buf: gpu.buf(&noise(cin * h * w, 613)), c: cin, h, w, c0: 0, scale: 1.0 };
        let (bb, kp, np) =
            gpu.buildb(&noise(cout * cin * 9, 31).iter().map(|v| v * 0.1).collect::<Vec<_>>(), cin, cout);
        let (bias, slope) = (gpu.buf(&noise(cout, 37)), gpu.buf(&noise(cout, 41)));
        let args = ConvArgs { x: &x, weights: &bb, bias: &bias, slope: &slope, cin, cout, kp, np, cinp: 0, stride: 1 };
        let run = |ks: u32| {
            let opts = TiledOpts { variant: 0, ks, tn_small: 32, zero: (0, 0) };
            let (out, steps) = gpu.conv_tiled_with(&args, opts, None);
            gpu.replay(&steps);
            gpu.wait();
            gpu.readback(&out.buf, out.n())
        };
        let one = run(1);
        for ks in [0, 2, 4, 8] {
            let split = run(ks);
            assert!(
                split.iter().zip(&one).all(|(a, b)| (a - b).abs() <= 1e-2 * b.abs().max(1.0)),
                "split {ks} at {h} x {w} differs from no split"
            );
        }
    }
}

// the shortest protection (one static pair) must still leave every moving pixel to the interpolation
#[test]
#[ignore]
fn keep_static_for_one_frame_leaves_motion_alone() {
    let Some(e) = engine() else { return };
    for fast in [false, true] {
        let run = |keep: bool| {
            let mut o = Options::new(W, H);
            o.keep_static = keep;
            o.static_frames = 1;
            o.fast_render = fast;
            let mut g = Generator::new(&e, o).unwrap();
            let mut last = Vec::new();
            for i in 0..4 {
                if let Some(f) = g.push(&e, &frame(i as f32 * 8.0), 2).unwrap().into_iter().find(|f| !f.real) {
                    last = f.rgba;
                }
            }
            last
        };
        let d = mae(&run(true), &run(false));
        assert!(d < 0.05, "fast render {fast}: protection on a pan moved the picture by MAE {d:.3}");
    }
}

#[test]
#[ignore]
fn the_coherent_pick_decides_regions_not_pixels() {
    use flyhigh_engine::Tensor;
    let Some(e) = engine() else { return };
    let gpu = &e.gpu;
    let (h, w) = (24u32, 96u32);
    let n = (h * w) as usize;
    let mut vis = vec![0f32; 3 * n];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) as usize;
            // logits of A, B, both; the left third leans to A, the right third to B, the middle is even
            let lean = if x < 32 {
                0.6
            } else if x >= 64 {
                -0.6
            } else {
                0.0
            };
            let flip = if (x + y) % 2 == 0 { 1.5 } else { -1.5 };
            vis[i] = lean + flip;
            vis[n + i] = -lean - flip;
            vis[2 * n + i] = -4.0;
        }
    }
    // one map cell per 4 frame pixels: a radius of 8 cells
    let t = Tensor { buf: gpu.buf(&vis), c: 3, h, w, c0: 0, scale: 1.0 };
    let (pick, steps) = gpu.coherent_pick(&t, 4 * w);
    gpu.replay(&steps);
    gpu.wait();
    let p = gpu.readback(&pick, n);
    let at = |x: u32| (0..h).map(|y| p[(y * w + x) as usize]).sum::<f32>() / h as f32;
    let (left, mid, right) = (at(12), at(48), at(84));
    eprintln!("weight of A: left {left:.3}, middle {mid:.3}, right {right:.3}");
    assert!(left > 0.99 && right < 0.01, "the leaning regions pick one source");
    assert!((mid - 0.5).abs() < 0.1, "an even vote mixes");
    // a middle row: at the top and bottom the clamped box repeats the edge row and breaks the checkerboard's balance
    let row: Vec<f32> = (0..w).map(|x| p[(h / 2 * w + x) as usize]).collect();
    let jumps = row.windows(2).filter(|v| (v[1] - v[0]).abs() > 0.2).count();
    assert_eq!(jumps, 0, "no pixel-to-pixel switching: {row:?}");
}

// FH_Contrail: a point that stood still across the previous pair and moves d across this one has accelerated from
// rest, so at the middle it has covered 3/8 of d (t + (t^2 - t) / 2); at a steady speed it sits at the middle, and
// without a previous pair (a cut) the plane stays the phase
#[test]
#[ignore]
fn contrail_puts_an_accelerating_point_behind_the_middle() {
    use flyhigh_engine::Tensor;
    let Some(e) = engine() else { return };
    let gpu = &e.gpu;
    let (h, w) = (12u32, 20u32);
    let n = (h * w) as usize;
    let motion = |fa: f32, fb: f32| -> Tensor {
        let mut v = vec![0f32; 4 * n];
        v[..n].fill(fa);
        v[2 * n..3 * n].fill(fb);
        Tensor { buf: gpu.buf(&v), c: 4, h, w, c0: 0, scale: 1.0 }
    };
    let cur = motion(-4.0, 4.0);
    let plane = |prev: &Tensor, valid: bool| -> f32 {
        let state = gpu.contrail_state(prev);
        let save = gpu.contrail_save(prev, &state, valid);
        let (tau, steps, _) = gpu.contrail_tau(&cur, &state, 1.0, 0.5);
        gpu.replay(&[save]);
        gpu.replay(&steps);
        gpu.wait();
        let v = gpu.readback(&tau.buf, n);
        v[(h / 2 * w + w / 2) as usize]
    };
    let from_rest = plane(&motion(0.0, 0.0), true);
    let steady = plane(&cur, true);
    let after_cut = plane(&motion(0.0, 0.0), false);
    eprintln!("tau: from rest {from_rest:.4}, steady {steady:.4}, after a cut {after_cut:.4}");
    assert!((from_rest - 0.375).abs() < 0.01);
    assert!((steady - 0.5).abs() < 0.01);
    assert!((after_cut - 0.5).abs() < 1e-3);
}

// a held frame or a doubled step that stands out of steps alike is a video's cadence, no change of speed: the pair
// after it leads into nothing and its plane stays the phase; a start from still, a steady speed-up and an alternating
// cadence keep the bend
#[test]
#[ignore]
fn contrail_drops_the_bend_after_a_step_that_stands_out() {
    use flyhigh_engine::Tensor;
    let Some(e) = engine() else { return };
    let gpu = &e.gpu;
    let (h, w) = (12u32, 20u32);
    let n = (h * w) as usize;
    let motion = |d: f32| -> Tensor {
        let mut v = vec![0f32; 4 * n];
        v[..n].fill(-d / 2.0);
        v[2 * n..3 * n].fill(d / 2.0);
        Tensor { buf: gpu.buf(&v), c: 4, h, w, c0: 0, scale: 1.0 }
    };
    // the plane at the middle of the last of four pairs that step these lengths
    let plane = |steps: [f32; 4]| -> f32 {
        let m = steps.map(motion);
        let state = gpu.contrail_state(&m[3]);
        let mut s = vec![gpu.contrail_save(&m[0], &state, false), gpu.contrail_cadence(&m[0], &state, 1.0)];
        for i in 1..4 {
            s.push(gpu.contrail_save(&m[i - 1], &state, true));
            s.push(gpu.contrail_cadence(&m[i], &state, 1.0));
        }
        let (tau, tau_steps, _) = gpu.contrail_tau(&m[3], &state, 1.0, 0.5);
        gpu.replay(&s);
        gpu.replay(&tau_steps);
        gpu.wait();
        gpu.readback(&tau.buf, n)[(h / 2 * w + w / 2) as usize]
    };
    let (held, doubled) = (plane([8.0, 8.0, 0.0, 8.0]), plane([8.0, 8.0, 16.0, 8.0]));
    let (from_still, speed_up) = (plane([0.0, 0.0, 0.0, 8.0]), plane([6.0, 6.0, 6.0, 8.0]));
    let alternating = plane([16.0, 8.0, 16.0, 8.0]);
    eprintln!("tau: held {held:.4}, doubled {doubled:.4}, from still {from_still:.4}, 6 then 8 {speed_up:.4}");
    eprintln!("tau: alternating {alternating:.4}");
    assert!((held - 0.5).abs() < 1e-3);
    assert!((doubled - 0.5).abs() < 1e-3);
    assert!((from_still - 0.375).abs() < 0.01);
    assert!((speed_up - (0.5 - 0.125 * 0.25)).abs() < 0.003);
    assert!((alternating - 0.625).abs() < 0.01);
}

#[test]
#[ignore]
fn contrail_feats_carry_the_network_layout_and_the_plane_reads_a_view() {
    use flyhigh_engine::Tensor;
    let Some(e) = engine() else { return };
    let gpu = &e.gpu;
    let (h, w) = (12u32, 20u32);
    let n = (h * w) as usize;
    let motion = |fa: f32, fb: f32| -> Tensor {
        let mut v = vec![0f32; 4 * n];
        v[..n].fill(fa);
        v[2 * n..3 * n].fill(fb);
        Tensor { buf: gpu.buf(&v), c: 4, h, w, c0: 0, scale: 1.0 }
    };
    let cur = motion(-4.0, 4.0);
    let centre = (h / 2 * w + w / 2) as usize;
    let feats = |valid: bool| -> (Vec<f32>, f32) {
        let prev = motion(0.0, 0.0);
        let state = gpu.contrail_state(&prev);
        let save = gpu.contrail_save(&prev, &state, valid);
        let (f, steps) = gpu.contrail_feats(&cur, &state, 1.0, 800);
        let k = Tensor { c: 1, c0: 8, scale: 4.0, ..f.clone() };
        let (tau, plane, _) = gpu.contrail_plane(&k, 0.5);
        gpu.replay(&[save]);
        gpu.replay(&steps);
        gpu.replay(&plane);
        gpu.wait();
        let v = gpu.readback(&f.buf, 12 * n);
        ((0..12).map(|c| v[c * n + centre]).collect(), gpu.readback(&tau.buf, n)[centre])
    };
    let l9 = 9f32.ln();
    let (from_rest, tau) = feats(true);
    let want = [-0.25, 0.0, 0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.25, 1.0, l9, 0.0];
    eprintln!("from rest {from_rest:?}, plane {tau:.4}");
    assert!(from_rest.iter().zip(want).all(|(a, b)| (a - b).abs() < 0.01));
    assert!((tau - 0.375).abs() < 0.01);
    let (after_cut, tau) = feats(false);
    let want = [-0.25, 0.0, 0.25, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, l9, l9];
    assert!(after_cut.iter().zip(want).all(|(a, b)| (a - b).abs() < 0.01));
    assert!((tau - 0.5).abs() < 1e-3);
}

#[test]
#[ignore]
fn the_learned_bend_fades_out_on_a_flick() {
    use flyhigh_engine::Tensor;
    let Some(e) = engine() else { return };
    let gpu = &e.gpu;
    let (h, w) = (12u32, 20u32);
    let n = (h * w) as usize;
    let k = Tensor { buf: gpu.buf(&vec![1f32; n]), c: 1, h, w, c0: 0, scale: 1.0 };
    let bend = |half: f32| -> f32 {
        let mut v = vec![0f32; 4 * n];
        v[..n].fill(-half);
        v[2 * n..3 * n].fill(half);
        let flow = Tensor { buf: gpu.buf(&v), c: 4, h, w, c0: 0, scale: 1.0 };
        let (tau, steps, _) = gpu.contrail_plane_gated(&k, &flow, 12.0, 24.0, 0.5);
        gpu.replay(&steps);
        gpu.wait();
        gpu.readback(&tau.buf, n)[(h / 2 * w + w / 2) as usize]
    };
    let (moderate, between, flick) = (bend(4.0), bend(9.0), bend(20.0));
    eprintln!("plane: 8 px {moderate:.4}, 18 px {between:.4}, 40 px {flick:.4}");
    assert!((moderate - 0.375).abs() < 0.01);
    assert!((between - 0.4375).abs() < 0.01);
    assert!((flick - 0.5).abs() < 1e-3);
}

#[test]
#[ignore]
fn push_at_the_middle_matches_an_even_push() {
    let Some(e) = engine() else { return };
    let (f0, f1) = (frame(0.0), frame(8.0));
    let mut g = Generator::new(&e, Options::new(W, H)).unwrap();
    assert_eq!(g.push_at(&e, &f0, &[0.5]).unwrap().len(), 1, "no in-between before a pair");
    let out = g.push_at(&e, &f1, &[0.3, 0.5, 0.8]).unwrap();
    let order: Vec<_> = out.iter().map(|f| (f.phase, f.real)).collect();
    assert_eq!(order, [(0.3, false), (0.5, false), (0.8, false), (0.0, true)]);
    let mut even = Generator::new(&e, Options::new(W, H)).unwrap();
    even.push(&e, &f0, 2).unwrap();
    assert!(even.push(&e, &f1, 2).unwrap()[0].rgba == out[1].rgba, "the middle push draws");
    assert!(g.push_at(&e, &f0, &[1.0]).is_err(), "a phase outside (0, 1)");
}

// a patch that changes in place: the warped sources disagree there
#[test]
#[ignore]
fn fh_v1_takes_the_nearer_source_off_the_middle() {
    let Some(e) = engine() else { return };
    let f0 = frame(0.0);
    let patch = |i: usize| {
        let (x, y) = ((i / 4) as u32 % W, (i / 4) as u32 / W);
        (W / 4..W / 2).contains(&x) && (H / 4..H / 2).contains(&y)
    };
    let f1: Vec<u8> = f0.iter().enumerate().map(|(i, &v)| if patch(i) && i % 4 != 3 { 255 - v } else { v }).collect();
    let inside = |f: &[u8]| f.iter().enumerate().filter(|(i, _)| patch(*i)).map(|(_, &v)| v).collect::<Vec<_>>();
    let run = |blend: Blend| fast_x4(&e, &f0, &f1, blend);
    let gap = mae(&inside(&f0), &inside(&f1));
    for (name, blend) in [("soft", Blend::Soft), ("fh_v1", Blend::FhV1)] {
        let f = run(blend);
        eprintln!(
            "{name}: t = 1/4 {:.3} of the sources' gap from A, t = 3/4 {:.3} from B",
            mae(&inside(&f[0]), &inside(&f0)) / gap,
            mae(&inside(&f[2]), &inside(&f1)) / gap
        );
    }
    let v1 = run(Blend::FhV1);
    assert!(mae(&inside(&v1[0]), &inside(&f0)) < 0.1 * gap, "a quarter after A, A");
    assert!(mae(&inside(&v1[2]), &inside(&f1)) < 0.1 * gap, "a quarter before B, B");
}

fn fast_x4(e: &Engine, f0: &[u8], f1: &[u8], blend: Blend) -> Vec<Vec<u8>> {
    let mut o = Options::new(W, H);
    o.internal = Some((W / 2, H / 2));
    o.keep_static = false;
    o.fast_render = true;
    o.linear_t = true;
    o.blend = blend;
    let mut g = Generator::new(e, o).unwrap();
    g.push(e, f0, 4).unwrap();
    g.push(e, f1, 4).unwrap().into_iter().filter(|f| !f.real).map(|f| f.rgba).collect()
}

// a fade is a change of light, not two pictures to choose between
#[test]
#[ignore]
fn fh_v1_follows_a_fade() {
    let Some(e) = engine() else { return };
    let light = |f: &[u8], k: f32, add: f32| -> Vec<u8> {
        f.iter().enumerate().map(|(i, &v)| if i % 4 == 3 { v } else { (v as f32 * k + add).round() as u8 }).collect()
    };
    // a 12 px pan that halves the light (the truth at t moves 12 t and dims linearly), and a still picture from black
    let pan = (frame(0.0), light(&frame(12.0), 0.5, 10.0));
    let black: Vec<u8> = pan.0.iter().enumerate().map(|(i, _)| if i % 4 == 3 { 255 } else { 0 }).collect();
    let cases = [
        (
            "a fade over a pan",
            (pan.0.clone(), pan.1),
            Box::new(|t: f32| light(&frame(12.0 * t), 1.0 - 0.5 * t, 10.0 * t)) as Box<dyn Fn(f32) -> Vec<u8>>,
        ),
        ("a fade from black", (black, frame(0.0)), Box::new(|t: f32| light(&frame(0.0), t, 0.0))),
    ];
    for (name, (a, b), truth) in cases {
        let (soft, v1) = (fast_x4(&e, &a, &b, Blend::Soft), fast_x4(&e, &a, &b, Blend::FhV1));
        for (i, t) in [0.25f32, 0.5, 0.75].into_iter().enumerate() {
            let (es, ev) = (mae(&soft[i], &truth(t)), mae(&v1[i], &truth(t)));
            eprintln!("{name}, t {t}: MAE to the truth soft {es:.2}, fh_v1 {ev:.2}");
            assert!(ev <= es * 1.1 + 0.3, "{name}, t {t}: FH_V1 {ev:.2} against soft {es:.2}");
        }
    }
}

#[test]
#[ignore]
fn push_at_generates_the_phases_in_the_order_given() {
    let Some(e) = engine_in("flyhighfg2") else { return };
    let mut o = Options::new(W, H);
    o.internal = Some((W / 2, H / 2));
    o.fast_render = true;
    o.linear_t = true;
    let mut g = Generator::new(&e, o).unwrap();
    g.push(&e, &frame(0.0), 2).unwrap();
    assert!(g.push_at(&e, &frame(8.0), &[0.0]).is_err(), "a phase on a source frame is refused");
    let out = g.push_at(&e, &frame(8.0), &[0.75, 0.25]).unwrap();
    let phases: Vec<_> = out.iter().map(|f| (f.phase, f.real)).collect();
    assert_eq!(phases, [(0.75, false), (0.25, false), (0.0, true)], "the source frame last");
    for f in out.iter().filter(|f| !f.real) {
        let to_truth = mae(&f.rgba, &frame(8.0 * f.phase));
        assert!(to_truth < mae(&f.rgba, &frame(0.0)) && to_truth < mae(&f.rgba, &frame(8.0)), "t {}", f.phase);
    }
}

fn middle_of_a_start(e: &Engine, o: &Options) -> Vec<u8> {
    let mut g = Generator::new(e, o.clone()).unwrap();
    g.push(e, &frame(0.0), 2).unwrap();
    g.push(e, &frame(0.0), 2).unwrap();
    let out = g.push(e, &frame(16.0), 2).unwrap();
    out.into_iter().find(|f| !f.real).unwrap().rgba
}

// a Generator has no camera warp, so the mouse gate never turns on and the learned bend acts at any motion
#[test]
#[ignore]
fn the_mouse_gate_stays_off_without_a_camera_warp() {
    use flyhigh_engine::Contrail;
    let Some(e) = engine_in("flyhighfg2") else { return };
    let mut o = Options::new(W, H);
    o.internal = Some((W / 2, H / 2));
    o.fast_render = true;
    o.linear_t = true;
    let mid = |contrail| middle_of_a_start(&e, &Options { contrail, ..o.clone() });
    let (on, mouse, off) = (mid(Contrail::On), mid(Contrail::Mouse), mid(Contrail::Off));
    let (to_mouse, to_off) = (mae(&on, &mouse), mae(&on, &off));
    eprintln!("on vs mouse {to_mouse:.3}, on vs off {to_off:.3}");
    assert!(to_off > 0.3, "the bend shows on a start from still");
    assert!(to_mouse < 0.05);
}

#[test]
#[ignore]
fn k_auto_runs_the_passes_the_model_asks_for() {
    let Some(e) = engine_in("flyhighfg2") else { return };
    let mut o = Options::new(W, H);
    o.internal = Some((W / 2, H / 2));
    o.fast_render = true;
    o.linear_t = true;
    let auto = middle_of_a_start(&e, &o);
    assert!(auto == middle_of_a_start(&e, &Options { k: 1, ..o.clone() }), "default_K 1");
    assert!(auto != middle_of_a_start(&e, &Options { k: 2, ..o.clone() }));
    assert!(Generator::new(&e, Options { k: 3, ..o.clone() }).is_err(), "k 3 is outside K_range 1..=2");
    let Some(small) = engine_in("flyhighfg2s") else { return };
    assert!(Generator::new(&small, Options { k: 2, ..o }).is_err(), "FlyHighFG2s takes one pass: K_range 1..=1");
}

// the fast render with linear_t and the realtime defaults, FH_V1, FH_Pin and FH_Contrail (learned in FlyHighFG2)
#[test]
#[ignore]
fn flyhighfg2_in_betweens_land_at_their_phases() {
    for model in ["flyhighfg2", "flyhighfg2s"] {
        let Some(e) = engine_in(model) else { return };
        let mut o = Options::new(W, H);
        o.internal = Some((W / 2, H / 2));
        o.fast_render = true;
        o.linear_t = true;
        let mut g = Generator::new(&e, o).unwrap();
        g.push(&e, &frame(0.0), 4).unwrap();
        let out = g.push(&e, &frame(8.0), 4).unwrap();
        assert_eq!(out.len(), 4);
        for (i, f) in out.iter().filter(|f| !f.real).enumerate() {
            let truth = frame(2.0 * (i + 1) as f32);
            let (to_truth, to_f0, to_f1) = (mae(&f.rgba, &truth), mae(&f.rgba, &frame(0.0)), mae(&f.rgba, &frame(8.0)));
            eprintln!("{model}, t {:.2}: MAE to the truth {to_truth:.2}, to f0 {to_f0:.2}, to f1 {to_f1:.2}", f.phase);
            assert!(to_truth < to_f0 && to_truth < to_f1 && to_truth < 6.0, "{model}");
        }
    }
}

// `frame(0.0)` standing still behind a 48 x 48 shaded square whose left edge is at `x0`
fn square_at(x0: u32) -> Vec<u8> {
    let mut v = frame(0.0);
    for y in 72..120u32 {
        for x in x0..x0 + 48 {
            let o = ((y * W + x) * 4) as usize;
            v[o] = 160 + 2 * (x - x0) as u8;
            v[o + 1] = 20 + 3 * (y - 72) as u8;
            v[o + 2] = 40;
        }
    }
    v
}

// FlyHighFG2's head works at the middle: off it, the exact render reads the middle's maps where the pixel's content
// stood then and weighs the sources by the phase, as the fast render with linear_t does
#[test]
#[ignore]
fn flyhighfg2_exact_render_off_the_middle_follows_the_fast_one() {
    use flyhigh_engine::Contrail;
    let Some(e) = engine_in("flyhighfg2") else { return };
    let run = |fast: bool| {
        let mut o = Options::new(W, H);
        o.internal = Some((W / 2, H / 2));
        o.keep_static = false;
        (o.blend, o.pin, o.contrail) = (Blend::Soft, false, Contrail::Off);
        (o.fast_render, o.linear_t) = (fast, fast);
        let mut g = Generator::new(&e, o).unwrap();
        g.push(&e, &square_at(64), 4).unwrap();
        g.push(&e, &square_at(96), 4).unwrap().into_iter().filter(|f| !f.real).map(|f| f.rgba).collect::<Vec<_>>()
    };
    let (exact, fast) = (run(false), run(true));
    let path = (56, 152, 64, 128);
    for i in [0, 2] {
        let truth = square_at(64 + 8 * (i as u32 + 1));
        let (apart, to_truth) = (rect_mae(&exact[i], &fast[i], path), rect_mae(&exact[i], &truth, path));
        eprintln!("t {}: exact vs fast {apart:.3}, exact vs the truth {to_truth:.3}", (i + 1) as f32 / 4.0);
        assert!(apart < 1.0, "t {}: exact vs fast {apart:.3}", (i + 1) as f32 / 4.0);
    }
}

// the t-dependent network runs once a pair, at the middle: a frame a quarter into the pair is the same whether it
// comes first or after the middle one
#[test]
#[ignore]
fn flyhighfg2_exact_render_runs_its_network_at_the_middle() {
    use flyhigh_engine::Contrail;
    let Some(e) = engine_in("flyhighfg2") else { return };
    for contrail in [Contrail::Mouse, Contrail::Off] {
        let quarter = |phases: &[f32]| {
            let mut g = Generator::new(&e, Options { contrail, ..Options::new(W, H) }).unwrap();
            g.push(&e, &square_at(64), 2).unwrap();
            g.push_at(&e, &square_at(96), phases).unwrap().into_iter().find(|f| f.phase == 0.25).unwrap().rgba
        };
        assert!(quarter(&[0.25]) == quarter(&[0.5, 0.25]), "contrail {contrail:?}");
    }
}
