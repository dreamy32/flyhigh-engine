// on a device without shader-f16 the tests print why and pass, so a CI runner without a usable GPU stays green
use flyhigh_engine::api::{Engine, Generator, Mode, Options};
use std::path::PathBuf;

const W: u32 = 256;
const H: u32 = 192;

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
