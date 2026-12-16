use flyhigh_engine::api::{Engine, Generator, Options};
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

// a striped panel and a thin crosshair, both fixed on the screen while the scene pans
fn with_hud(mut v: Vec<u8>) -> Vec<u8> {
    for y in 40..100u32 {
        for x in 30..140u32 {
            let o = ((y * W + x) * 4) as usize;
            let s = if (x / 3 + y / 5) % 4 == 0 { 230 } else { 40 };
            v[o] = s;
            v[o + 1] = s;
            v[o + 2] = s / 2;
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

#[test]
#[ignore]
fn the_pin_holds_a_young_hud_over_a_pan() {
    let Some(e) = engine() else { return };
    // one pair: a HUD far too young for static protection, the pin's case
    let run = |pin: bool| {
        let mut o = Options::new(W, H);
        o.fast_render = true;
        o.keep_static = false;
        o.pin = pin;
        let mut g = Generator::new(&e, o).unwrap();
        g.push(&e, &with_hud(frame(0.0)), 2).unwrap();
        g.push(&e, &with_hud(frame(12.0)), 2).unwrap().remove(0).rgba
    };
    let (off, on) = (run(false), run(true));
    let mid = with_hud(frame(6.0));
    let (cross, panel, all) = ((112, 145, 124, 157), (30, 140, 40, 100), (0, W, 0, H));
    let (outside_a, outside_b) = ((150, W, 0, H), (0, W, 110, 125));
    eprintln!(
        "crosshair MAE off {:.2} on {:.2} | panel off {:.2} on {:.2} | frame off {:.2} on {:.2}",
        rect_mae(&off, &mid, cross),
        rect_mae(&on, &mid, cross),
        rect_mae(&off, &mid, panel),
        rect_mae(&on, &mid, panel),
        rect_mae(&off, &mid, all),
        rect_mae(&on, &mid, all)
    );
    assert!(rect_mae(&on, &mid, panel) < 0.5 * rect_mae(&off, &mid, panel), "the panel is not dragged along");
    // a thin line over a moving background fails the sources' agreement over the patch: static protection's case
    assert!(rect_mae(&on, &mid, cross) <= rect_mae(&off, &mid, cross) + 0.05);
    assert!(rect_mae(&on, &mid, all) <= rect_mae(&off, &mid, all) + 0.05, "and the frame is not worse");
    // the moving background alone: the pin keeps off it
    for r in [outside_a, outside_b] {
        assert!((rect_mae(&on, &mid, r) - rect_mae(&off, &mid, r)).abs() < 0.05, "the pan is left alone");
    }
}
