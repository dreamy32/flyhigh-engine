use flyhigh_engine::warp::{host_blocks, CalibOptions, CameraWarp, InputCalibrator, WarpOptions};

const FPS: f64 = 60.0;
const LAG: f64 = 45.0;
const GAIN: f64 = 0.138; // image pixels per count

struct Lcg(u64);
impl Lcg {
    fn f(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn n(&mut self) -> f64 {
        (0..6).map(|_| self.f()).sum::<f64>() - 3.0
    }
}

fn play(secs: f64, menu: (f64, f64)) -> (Vec<f64>, Vec<bool>) {
    let mut r = Lcg(7);
    let n = (secs * 1000.0) as usize;
    let mut rate = vec![0.0; n];
    for _ in 0..(secs * 1.6) as usize {
        let t0 = 500.0 + r.f() * (secs * 1000.0 - 1000.0);
        let d = 40.0 + 80.0 * r.f();
        let amp = if r.f() < 0.5 { -1.0 } else { 1.0 } * (2.0 + 9.0 * r.f());
        for (i, v) in rate.iter_mut().enumerate() {
            let t = i as f64;
            if t >= t0 && t < t0 + d {
                *v += amp * (std::f64::consts::PI * (t - t0) / d).sin();
            }
        }
    }
    for v in rate.iter_mut() {
        *v += 0.2 * r.n();
    }
    // a flick right after the menu opens: the moment a wrong warp would show
    if menu.0 < secs * 1000.0 {
        for (i, v) in rate.iter_mut().enumerate() {
            let t = i as f64 - (menu.0 + 300.0);
            if (0.0..100.0).contains(&t) {
                *v += 8.0 * (std::f64::consts::PI * t / 100.0).sin();
            }
        }
    }
    let follows = (0..n).map(|i| !((i as f64) >= menu.0 && (i as f64) < menu.1)).collect();
    (rate, follows)
}

/// Returns per frame (t, on, the shift the warp would apply to the newest frame right then).
fn run(secs: f64, menu: (f64, f64), captured: impl Fn(f64) -> bool) -> (InputCalibrator, Vec<(f64, bool, f64)>) {
    let (counts, follows) = play(secs, menu);
    let mut cam = vec![0.0; counts.len() + 1];
    for i in 0..counts.len() {
        cam[i + 1] = cam[i] + if follows[i] { counts[i] * GAIN } else { 0.0 };
    }
    let cam_at = |t: f64| cam[(t.max(0.0) as usize).min(cam.len() - 1)];
    let mut r = Lcg(11);
    let mut c = InputCalibrator::new(CalibOptions::default());
    let mut log = Vec::new();
    let mut prev_shown: Option<f64> = None;
    let mut next_frame = 0.0;
    for (i, &k) in counts.iter().enumerate() {
        let t = i as f64;
        c.set_captured(captured(t));
        c.mouse(t, k, 0.0);
        if t >= next_frame {
            next_frame += 1000.0 / FPS;
            let shown = cam_at(t - LAG);
            let shift = prev_shown.map(|p| {
                let mut s = shown - p + 0.4 * r.n();
                if r.f() < 0.03 {
                    s += 15.0 * r.n();
                }
                (s, 0.0)
            });
            prev_shown = Some(shown);
            c.frame(t, shift);
            let applied = c.shift(t, t + 1000.0 / FPS).map_or(0.0, |s| s.0);
            log.push((t, c.report().on, applied));
        }
    }
    (c, log)
}

fn share_on(log: &[(f64, bool, f64)], a: f64, b: f64) -> f64 {
    let s: Vec<bool> = log.iter().filter(|(t, _, _)| *t >= a && *t < b).map(|(_, o, _)| *o).collect();
    s.iter().filter(|o| **o).count() as f64 / s.len().max(1) as f64
}

#[test]
fn a_mouse_sample_that_is_not_a_number_is_dropped() {
    let mut c = InputCalibrator::new(CalibOptions::default());
    c.mouse(0.0, 1.0, 0.0);
    c.mouse(1.0, f64::NAN, 0.0);
    c.mouse(f64::NAN, 1.0, 0.0);
    c.mouse(2.0, 1.0, 0.0);
    assert_eq!(c.counts_between(-5.0, 5.0), (2.0, 0.0));
    assert_eq!(c.counts_between(f64::NAN, 5.0), (2.0, 0.0));
}

#[test]
fn the_calibrator_finds_the_lag_and_the_gain_of_a_mouse_turned_camera() {
    let (c, log) = run(12.0, (1e9, 1e9), |_| true);
    let r = c.report();
    eprintln!("lag {:.1} ms, gain {:.4} px per count (true {GAIN}), r {:.3}", r.lag_ms, r.gain_x, r.r);
    assert!((r.lag_ms - LAG).abs() <= 4.0, "lag {}", r.lag_ms);
    assert!((r.gain_x / GAIN - 1.0).abs() < 0.05, "gain {}", r.gain_x);
    assert!(share_on(&log, 3000.0, 12000.0) > 0.95, "on while playing");
}

/// A GPU that falls behind leaves source frames without a measured shift (`CameraWarp` has a few readbacks in flight).
#[test]
fn the_lag_holds_when_measurements_are_missing() {
    let counts = play(16.0, (1e9, 1e9)).0;
    let mut cam = vec![0.0; counts.len() + 1];
    for i in 0..counts.len() {
        cam[i + 1] = cam[i] + counts[i] * GAIN;
    }
    for every in [1usize, 2, 3, 4] {
        let mut c = InputCalibrator::new(CalibOptions::default());
        let (mut next, mut n, mut prev) = (0.0, 0, None::<f64>);
        let (mut frames, mut off, mut worst) = (0, 0, 0.0f64);
        for (i, &k) in counts.iter().enumerate() {
            let t = i as f64;
            c.mouse(t, k, 0.0);
            if t < next {
                continue;
            }
            next += 1000.0 / FPS;
            n += 1;
            let shown = cam[(t - LAG).max(0.0) as usize];
            let shift = prev.filter(|_| n % every == 0).map(|p| (shown - p, 0.0));
            prev = Some(shown);
            c.frame(t, shift);
            if t > 4000.0 {
                frames += 1;
                match c.shift(t, t) {
                    Some(s) => worst = worst.max((s.0 - (cam[i + 1] - shown)).abs()),
                    None => off += 1,
                }
            }
        }
        eprintln!("1 of {every} measured: worst {worst:.2} px, off for {off} of {frames} frames, {:?}", c.report());
        assert!(worst < 4.0, "1 of {every} measured: a frame is moved {worst:.1} px too far or too little");
        assert!(off * 10 < frames, "1 of {every} measured: off for {off} of {frames} frames");
    }
}

#[test]
fn a_released_mouse_turns_the_warp_off_at_once_and_a_menu_without_it_soon() {
    let (_, log) = run(16.0, (8000.0, 10000.0), |t| !(8000.0..10000.0).contains(&t));
    assert_eq!(share_on(&log, 8000.0, 10000.0), 0.0, "never on with a released mouse");
    assert!(share_on(&log, 12500.0, 16000.0) > 0.9, "and back on after the menu");
    // a host that cannot tell: the picture not following the flick turns it off within the lag and a few frames
    let (_, log) = run(16.0, (8000.0, 10000.0), |_| true);
    let wrong: Vec<f64> =
        log.iter().filter(|(t, _, s)| (8000.0..10000.0).contains(t) && s.abs() > 3.0).map(|e| e.2).collect();
    eprintln!(
        "menu with the mouse still captured: {} frames shifted by more than 3 px, worst {:.0} px",
        wrong.len(),
        wrong.iter().fold(0.0f64, |a, b| a.max(b.abs()))
    );
    assert!(wrong.len() <= 7, "about the lag plus three frames of a wrong shift, then off");
    assert!(share_on(&log, 9000.0, 10000.0) == 0.0, "and off for the rest of the menu");
    assert!(share_on(&log, 12500.0, 16000.0) > 0.8);
}

#[test]
fn the_shift_is_the_counts_since_the_input_the_frame_shows() {
    let (c, _) = run(8.0, (1e9, 1e9), |_| true);
    let r = c.report();
    let (cx, _) = c.counts_between(7900.0 - r.lag_ms, 7990.0);
    let (sx, _) = c.shift(7900.0, 7990.0).expect("on");
    assert!((sx - r.gain_x * cx).abs() < 1e-6);
    assert!(sx.abs() <= CalibOptions::default().max_shift_px);
}

const W: u32 = 640;
const H: u32 = 360;
/// The weapon: a screen-locked block that stays put while the world pans.
const LOCK: (u32, u32, u32, u32) = (440, 230, 600, 360);
/// A near wall seen while strafing against the turn: its picture moves at a quarter of the turn.
const NEAR: (u32, u32, u32, u32) = (40, 40, 240, 200);

fn engine() -> Option<flyhigh_engine::api::Engine> {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models");
    match flyhigh_engine::api::Engine::load(&dir) {
        Ok(e) => Some(e),
        Err(e) if format!("{e:#}").contains("shader-f16") || format!("{e:#}").contains("adapter") => {
            eprintln!("skipped: {e:#}");
            None
        }
        Err(e) => panic!("engine: {e:#}"),
    }
}

fn world(x: f64, y: f64) -> [f64; 3] {
    let u = x * 0.043;
    let v = y * 0.061;
    [
        128.0 + 60.0 * (u + 0.7 * v).sin() + 40.0 * (2.3 * u - 1.1 * v).cos(),
        128.0 + 70.0 * (1.7 * u).cos() * (0.9 * v).sin() + 30.0 * (3.1 * v + u).sin(),
        128.0 + 50.0 * (0.6 * u - 1.9 * v).sin() + 45.0 * (2.9 * u + 0.3 * v).cos(),
    ]
}

fn focal(hfov: f64) -> f64 {
    0.5 * W as f64 / (0.5 * hfov).to_radians().tan()
}

fn frame(turn: (f64, f64)) -> Vec<u8> {
    frame_at(turn, 106.0)
}

/// `turn` is in pixels at the centre (yaw and pitch times the focal length of a `hfov` degree view; positive moves the
/// content right and down), the same turn as warp_render.wgsl's.
fn frame_at(turn: (f64, f64), hfov: f64) -> Vec<u8> {
    let f = focal(hfov);
    let (ty, tp) = (turn.0 / f, turn.1 / f);
    let mut v = vec![0u8; (W * H * 4) as usize];
    for y in 0..H {
        for x in 0..W {
            let o = ((y * W + x) * 4) as usize;
            let locked = x >= LOCK.0 && x < LOCK.2 && y >= LOCK.1 && y < LOCK.3;
            let c = if locked {
                // not periodic: a periodic weapon would match itself shifted by a period
                let (u, v) = (x as f64 * 0.05, y as f64 * 0.07);
                let k = (u * u * 0.3 + v).sin() * (1.3 * v - 0.2 * u * v).cos();
                [90.0 + 80.0 * k, 70.0 + 60.0 * k, 60.0 - 40.0 * k]
            } else {
                let (dx, dy, dz) = (x as f64 + 0.5 - 0.5 * W as f64, y as f64 + 0.5 - 0.5 * H as f64, f);
                let (dx, dz) = (dx * ty.cos() - dz * ty.sin(), dx * ty.sin() + dz * ty.cos());
                let (dy, dz) = (dy * tp.cos() - dz * tp.sin(), dy * tp.sin() + dz * tp.cos());
                let az = dx.atan2(dz);
                let el = dy.atan2((dx * dx + dz * dz).sqrt());
                world(az * f, el * f)
            };
            for ch in 0..3 {
                v[o + ch] = c[ch].clamp(0.0, 255.0) as u8;
            }
            v[o + 3] = 255;
        }
    }
    v
}

fn texture(e: &flyhigh_engine::api::Engine, rgba: &[u8]) -> (wgpu::Texture, wgpu::TextureView) {
    let t = e.gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    e.gpu.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &t,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(W * 4), rows_per_image: Some(H) },
        wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
    );
    let v = t.create_view(&Default::default());
    (t, v)
}

fn read(e: &flyhigh_engine::api::Engine, t: &wgpu::Texture) -> Vec<u8> {
    let stage = e.gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (W * H * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = e.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: t,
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
    flyhigh_engine::gpu::readback::Readback::new(stage, Box::new(|d: &[u8]| d.to_vec()), None).block(&e.gpu).unwrap()
}

fn frame_near(turn: (f64, f64)) -> Vec<u8> {
    let mut v = frame(turn);
    for y in NEAR.1..NEAR.3 {
        for x in NEAR.0..NEAR.2 {
            let c = world(x as f64 - 0.25 * turn.0 + 900.0, y as f64 - 0.25 * turn.1 + 700.0);
            let o = ((y * W + x) * 4) as usize;
            for ch in 0..3 {
                v[o + ch] = c[ch].clamp(0.0, 255.0) as u8;
            }
        }
    }
    v
}

/// The warp after the frames at these turns, one per source frame.
fn turned(e: &flyhigh_engine::api::Engine, turns: &[(f64, f64)], picture: fn((f64, f64)) -> Vec<u8>) -> CameraWarp {
    let mut w = CameraWarp::new(&e.gpu, W, H, WarpOptions::default());
    let mut keep = Vec::new();
    for (i, t) in turns.iter().enumerate() {
        let (tex, view) = texture(e, &picture(*t));
        w.frame(&e.gpu, (i, &view), 16.7 * i as f64);
        keep.push((tex, view));
    }
    e.gpu.wait();
    w.collect(&e.gpu);
    w
}

/// The mean channel difference of `a` and `b` inside `r`.
fn mean_diff(r: (u32, u32, u32, u32), a: &[u8], b: &[u8]) -> f64 {
    let mut s = 0.0;
    let mut n = 0.0;
    for y in r.1..r.3 {
        for x in r.0..r.2 {
            for c in 0..3 {
                let o = ((y * W + x) * 4) as usize + c;
                s += (a[o] as f64 - b[o] as f64).abs();
                n += 1.0;
            }
        }
    }
    s / n
}

/// The share of the 8 x 8 blocks inside `r` that the mask locks.
fn locked_in(mask: &[f32], r: (u32, u32, u32, u32)) -> f64 {
    let gw = W.div_ceil(8);
    let (mut locked, mut n) = (0.0, 0.0);
    for (i, v) in mask.iter().enumerate() {
        let (bx, by) = ((i as u32 % gw) * 8, (i as u32 / gw) * 8);
        if bx >= r.0 && bx + 8 <= r.2 && by >= r.1 && by + 8 <= r.3 {
            locked += f64::from(*v);
            n += 1.0;
        }
    }
    locked / n
}

#[test]
#[ignore]
fn the_shift_of_a_panned_frame_is_measured_past_the_screen_locked_weapon() {
    let Some(e) = engine() else { return };
    let mut w = CameraWarp::new(&e.gpu, W, H, WarpOptions::default());
    // the first turn teaches the mask; until then a weapon more detailed than the world pulls the shift towards zero
    // back to level yaw before the pitch steps, so that each of them is a pure turn about the camera's x axis
    let pans = [
        (40.0, 0.0),
        (23.4, 0.0),
        (-61.0, 0.0),
        (3.2, 0.0),
        (0.0, 0.0),
        (-1.4, 0.0),
        (140.0, 0.0),
        (-144.2, 0.0),
        (0.0, 6.0),
        (0.0, -25.0),
        (0.0, 1.5),
    ];
    let mut at = (0.0, 0.0);
    let (_t0, v0) = texture(&e, &frame(at));
    w.frame(&e.gpu, (0, &v0), 0.0);
    let mut keep = vec![_t0];
    for (i, pan) in pans.into_iter().enumerate() {
        at = (at.0 + pan.0, at.1 + pan.1);
        let (t, v) = texture(&e, &frame(at));
        w.frame(&e.gpu, (i + 1, &v), 16.7 * (i + 1) as f64);
        e.gpu.wait();
        w.collect(&e.gpu);
        keep.push(t);
        let s = w.last_shift().unwrap_or_else(|| panic!("pan {pan:?}: no shift measured"));
        eprintln!("pan {pan:?}: measured ({:.2}, {:.2})", s.0, s.1);
        // the angular grid is exact for yaw; pitch bends its rows a little away from the centre
        let tol = if pan.1 == 0.0 { 0.75 } else { 0.75 + 0.04 * pan.1.abs() };
        assert!((s.0 - pan.0).abs() < tol && (s.1 - pan.1).abs() < tol, "pan {pan:?} measured {s:?}");
    }
}

#[test]
#[ignore]
fn a_flat_picture_has_no_shift() {
    let Some(e) = engine() else { return };
    let mut w = CameraWarp::new(&e.gpu, W, H, WarpOptions::default());
    let grey = vec![128u8; (W * H * 4) as usize];
    let (_a, va) = texture(&e, &grey);
    let (_b, vb) = texture(&e, &grey);
    w.frame(&e.gpu, (0, &va), 0.0);
    w.frame(&e.gpu, (1, &vb), 16.7);
    e.gpu.wait();
    w.collect(&e.gpu);
    assert_eq!(w.last_shift(), None, "nothing to measure is not a still camera");
}

#[test]
#[ignore]
fn the_weapon_is_masked_and_the_world_is_not() {
    let Some(e) = engine() else { return };
    let once = turned(&e, &[(0.0, 0.0), (23.4, 0.0)], frame).read_mask(&e.gpu);
    assert_eq!(locked_in(&once, LOCK), 0.0, "one moving pair does not lock a block yet");
    let w = turned(&e, &[(0.0, 0.0), (23.4, 0.0), (46.8, 0.0)], frame);
    let m = w.read_mask(&e.gpu);
    let gw = W.div_ceil(8);
    let (mut lock_in, mut n_in, mut lock_out, mut n_out) = (0.0, 0.0, 0.0, 0.0);
    for (i, v) in m.iter().enumerate() {
        let (bx, by) = ((i as u32 % gw) * 8, (i as u32 / gw) * 8);
        if bx >= LOCK.0 && bx + 8 <= LOCK.2 && by >= LOCK.1 && by + 8 <= LOCK.3 {
            lock_in += v;
            n_in += 1.0;
        } else if bx + 16 <= LOCK.0 || by + 16 <= LOCK.1 {
            lock_out += v;
            n_out += 1.0;
        }
    }
    let (inside, outside) = (lock_in / n_in, lock_out / n_out);
    eprintln!("locked: {:.1} % of the weapon's blocks, {:.2} % of the world's", 100.0 * inside, 100.0 * outside);
    assert!(inside > 0.9, "the weapon is locked to the screen");
    assert!(outside < 0.02, "the world is not");
}

#[test]
#[ignore]
fn a_near_wall_moving_slower_than_the_turn_is_not_locked() {
    let Some(e) = engine() else { return };
    let turns = [(0.0, 0.0), (23.4, 0.0), (46.8, 0.0), (70.2, 0.0)];
    let m = turned(&e, &turns, frame_near).read_mask(&e.gpu);
    let (weapon, near) = (locked_in(&m, LOCK), locked_in(&m, NEAR));
    eprintln!("locked: {:.1} % of the weapon's blocks, {:.1} % of the near wall's", 100.0 * weapon, 100.0 * near);
    assert!(weapon > 0.9, "the weapon is locked to the screen");
    assert!(near < 0.05, "a near wall that moves less than the turn is still the world");
}

/// A panel that stays on the screen through the first turns and then starts to scroll.
const PANEL: (u32, u32, u32, u32) = (300, 20, 420, 100);

fn frame_panel(turn: (f64, f64)) -> Vec<u8> {
    let mut v = frame(turn);
    let scroll = 4.0 * (turn.0 - 46.8).max(0.0);
    for y in PANEL.1..PANEL.3 {
        for x in PANEL.0..PANEL.2 {
            let c = world(x as f64 + scroll + 300.0, y as f64 + 500.0);
            let o = ((y * W + x) * 4) as usize;
            for ch in 0..3 {
                v[o + ch] = c[ch].clamp(0.0, 255.0) as u8;
            }
        }
    }
    v
}

#[test]
#[ignore]
fn a_lock_fades_once_the_block_changes_without_a_measured_turn() {
    let Some(e) = engine() else { return };
    let flick = [(0.0, 0.0), (23.4, 0.0), (46.8, 0.0)];
    let locked = turned(&e, &flick, frame_panel).read_mask(&e.gpu);
    assert!(locked_in(&locked, PANEL) > 0.9, "the panel stood still through the flick");
    // then turns under the 4 px a lock needs, while the panel scrolls
    let slow = [(0.0, 0.0), (23.4, 0.0), (46.8, 0.0), (49.0, 0.0), (51.0, 0.0)];
    let m = turned(&e, &slow, frame_panel).read_mask(&e.gpu);
    assert!(locked_in(&m, PANEL) < 0.05, "a locked block that changes without a measured turn is unlocked");
    assert!(locked_in(&m, LOCK) > 0.9, "the weapon stays locked through the slow pairs");
}

#[test]
#[ignore]
fn the_render_turns_the_world_by_the_shift_and_keeps_the_weapon() {
    let Some(e) = engine() else { return };
    let pan = (23.4, 0.0);
    let mut w = turned(&e, &[(-23.4, 0.0), (0.0, 0.0), pan], frame);
    // the newest frame turned 30 px further right: near the centre it is the world panned by pan + 30
    let (_tb, vb) = texture(&e, &frame(pan));
    let out = read(&e, w.render_shift(&e.gpu, (10, &vb), (30.0, 0.0)));
    let want = frame((pan.0 + 30.0, pan.1));
    let src = frame(pan);
    let (cx, cy) = (W / 2, H / 2);
    let centre = (cx - 40, cy - 40, cx + 40, cy + 40);
    let centre_turned = mean_diff(centre, &out, &want);
    let centre_kept = mean_diff(centre, &out, &src);
    let weapon = mean_diff((LOCK.0 + 16, LOCK.1 + 16, LOCK.2 - 16, LOCK.3), &out, &src);
    eprintln!(
        "centre vs turned world {centre_turned:.2}, vs the source {centre_kept:.2}; weapon vs source {weapon:.2}"
    );
    assert!(centre_turned < 3.0 && centre_kept > 15.0, "the centre shows the world turned the right way");
    assert!(weapon < 1.0, "the weapon keeps its own pixels");
}

#[test]
fn warp_options_out_of_range_are_refused() {
    assert!(WarpOptions::default().validate().is_ok());
    let bad = [
        WarpOptions { hfov_deg: 5.0, ..WarpOptions::default() },
        WarpOptions { hfov_deg: 175.0, ..WarpOptions::default() },
        WarpOptions { lock_rel: 1.5, ..WarpOptions::default() },
        WarpOptions { lock_still: -0.1, ..WarpOptions::default() },
        WarpOptions { lock_confirm: 0, ..WarpOptions::default() },
    ];
    for o in bad {
        assert!(o.validate().is_err(), "{o:?}");
    }
}

/// The right of the frame above the weapon, where a turn moves the picture well past the centre's shift and, at
/// 120 degrees too, takes it from inside the frame.
const EDGE: (u32, u32, u32, u32) = (500, 40, 580, 200);

#[test]
#[ignore]
fn the_render_and_the_search_follow_the_field_of_view_they_are_given() {
    let Some(e) = engine() else { return };
    for hfov in [90.0, 120.0] {
        let given = WarpOptions { hfov_deg: hfov, ..WarpOptions::default() };
        // made with the default view and changed live, as a host that learns the game's view later does
        let mut w = CameraWarp::new(&e.gpu, W, H, WarpOptions::default());
        w.set_options(&e.gpu, given);
        assert_eq!(w.report().hfov_deg, hfov);
        let mut keep = Vec::new();
        let mut at = 0.0;
        for (i, pan) in [0.0, 23.4, -61.0, 40.0].into_iter().enumerate() {
            at += pan;
            let (t, v) = texture(&e, &frame_at((at, 0.0), hfov));
            w.frame(&e.gpu, (i, &v), 16.7 * i as f64);
            e.gpu.wait();
            w.collect(&e.gpu);
            keep.push(t);
            if i > 0 {
                let s = w.last_shift().unwrap_or_else(|| panic!("{hfov} degrees, pan {pan}: no shift measured"));
                eprintln!("{hfov} degrees, pan {pan}: measured {:.2}", s.0);
                assert!((s.0 - pan).abs() < 0.75 && s.1.abs() < 0.75, "{hfov} degrees, pan {pan}: measured {s:?}");
            }
        }
        let (_t, v) = texture(&e, &frame_at((0.0, 0.0), hfov));
        let want = frame_at((30.0, 0.0), hfov);
        let out = read(&e, w.render_shift(&e.gpu, (20, &v), (30.0, 0.0)));
        let mut assumed = CameraWarp::new(&e.gpu, W, H, WarpOptions::default());
        let out_assumed = read(&e, assumed.render_shift(&e.gpu, (21, &v), (30.0, 0.0)));
        let (right, wrong) = (mean_diff(EDGE, &out, &want), mean_diff(EDGE, &out_assumed, &want));
        eprintln!("{hfov} degrees: edge vs the turned world {right:.2} at this view, {wrong:.2} at 106");
        assert!(right < 3.0 && wrong > 3.0 * right, "{hfov} degrees: the edges turn by this view's geometry");
    }
}

/// An overlay the host draws and protects: it stays put and is more detailed than the world.
const OVERLAY: (u32, u32, u32, u32) = (40, 40, 280, 200);

fn frame_overlay(turn: (f64, f64)) -> Vec<u8> {
    let mut v = frame(turn);
    for y in OVERLAY.1..OVERLAY.3 {
        for x in OVERLAY.0..OVERLAY.2 {
            let (u, w) = (x as f64 * 0.21, y as f64 * 0.17);
            let k = (u * u * 0.05 + w).sin() * (1.7 * w - 0.03 * u * w).cos();
            let o = ((y * W + x) * 4) as usize;
            for (ch, base) in [40.0, 200.0, 120.0].into_iter().enumerate() {
                v[o + ch] = (base + 110.0 * k).clamp(0.0, 255.0) as u8;
            }
        }
    }
    v
}

fn overlay_mask() -> Vec<u8> {
    let mut m = vec![0u8; (W * H) as usize];
    for y in OVERLAY.1..OVERLAY.3 {
        m[(y * W + OVERLAY.0) as usize..(y * W + OVERLAY.2) as usize].fill(255);
    }
    m
}

#[test]
#[ignore]
fn pixels_the_host_protects_are_kept_and_left_out_of_the_search() {
    let Some(e) = engine() else { return };
    let turns = [(0.0, 0.0), (23.4, 0.0), (46.8, 0.0)];
    let run = |protect: bool, pairs: usize| {
        let mut w = CameraWarp::new(&e.gpu, W, H, WarpOptions::default());
        if protect {
            w.set_host_mask(&e.gpu, Some(&host_blocks(W, H, &overlay_mask())));
        }
        let mut keep = Vec::new();
        let mut shifts = Vec::new();
        for (i, t) in turns[..=pairs].iter().enumerate() {
            let (tex, view) = texture(&e, &frame_overlay(*t));
            w.frame(&e.gpu, (i, &view), 16.7 * i as f64);
            e.gpu.wait();
            w.collect(&e.gpu);
            keep.push(tex);
            shifts.extend(w.last_shift().filter(|_| i > 0).map(|s| s.0));
        }
        (w, shifts)
    };
    let (mut w, _) = run(true, 1);
    assert!(w.report().host_mask);
    let m = w.read_mask(&e.gpu);
    assert_eq!(locked_in(&m, OVERLAY), 1.0, "the protected blocks are kept after the first pair");
    assert_eq!(locked_in(&m, LOCK), 0.0, "the weapon still needs its second moving pair");
    let src = frame_overlay(turns[1]);
    let (_t, v) = texture(&e, &src);
    let out = read(&e, w.render_shift(&e.gpu, (10, &v), (30.0, 0.0)));
    let kept = mean_diff(OVERLAY, &out, &src);
    eprintln!("overlay vs its own pixels after a 30 px turn: {kept:.2}");
    assert!(kept < 0.5, "the render keeps the protected pixels");
    let (_, with) = run(true, 2);
    let (_, without) = run(false, 2);
    eprintln!("second pair (23.4 px): measured {:.2} with the host's mask, {:.2} without", with[1], without[1]);
    assert!((with[1] - 23.4).abs() < 0.75, "the search leaves the protected overlay out: {with:?}");
}

#[test]
#[ignore]
fn the_stream_learns_the_mouse_and_shows_a_late_frame_where_the_camera_is_now() {
    use flyhigh_engine::gen_tex::TexOptions;
    use flyhigh_engine::stream::{Shown, Stream, StreamOptions};
    let Some(e) = engine() else { return };
    let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &StreamOptions::default(), None).unwrap();
    let secs = 5.0;
    let (counts, _) = play(secs, (1e9, 1e9));
    // camera in pixels after each ms of input (cam[k] holds the counts before ms k), shown LAG ms late
    let mut cam = vec![0.0; counts.len() + 1];
    for i in 0..counts.len() {
        cam[i + 1] = cam[i] + counts[i] * GAIN;
    }
    let mut next_frame = 0.0;
    let mut last: Option<(usize, f64)> = None;
    let mut checked = 0;
    for (i, &k) in counts.iter().enumerate() {
        let t = i as f64;
        s.mouse(&e.gpu, t, k, 0.0);
        if t < next_frame {
            continue;
        }
        next_frame += 1000.0 / 60.0;
        let slot = s.next_input(|_| false).unwrap();
        let rgba = frame((cam[(t - LAG).max(0.0) as usize], 0.0));
        e.gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: s.input_texture(slot),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &rgba,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(W * 4), rows_per_image: Some(H) },
            wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        );
        s.push(&e.gpu, slot, t).unwrap();
        // the frame before this one, presented now: where the camera is now, not where it was LAG ms ago
        if let Some((prev, _)) = last {
            if t > 3500.0 && (cam[i] - cam[(t - 1000.0 / 60.0 - LAG) as usize]).abs() > 8.0 && checked < 6 {
                e.gpu.wait();
                assert!(s.warp(&e.gpu, Shown::Input(prev), 0, t).unwrap(), "the warp is on at {t} ms");
                let out = {
                    let tex = s.output_texture(0);
                    read(&e, tex)
                };
                // the mouse event at `t` itself is in: cam[i + 1]
                let now_cam = cam[i + 1];
                let shown = cam[(t - 1000.0 / 60.0 - LAG) as usize];
                let (cx, cy) = (W / 2, H / 2);
                let err = |want: &[u8]| {
                    let mut d = 0.0;
                    let mut n = 0.0;
                    // the centre of the view, clear of the weapon and its soft mask edge
                    for y in cy - 80..cy + 40 {
                        for x in cx - 120..cx + 80 {
                            for c in 0..3 {
                                let o = ((y * W + x) * 4) as usize + c;
                                d += (out[o] as f64 - want[o] as f64).abs();
                                n += 1.0;
                            }
                        }
                    }
                    d / n
                };
                let (to_now, to_late) = (err(&frame((now_cam, 0.0))), err(&frame((shown, 0.0))));
                eprintln!(
                    "t {t:.0}: camera now {now_cam:.1} px, frame shows {shown:.1}; the warped centre differs by {to_now:.2} \
                     from now, {to_late:.2} from the late frame"
                );
                assert!(to_now < 1.0 && to_now < 0.05 * to_late, "the warped frame shows the camera where it is now");
                checked += 1;
            }
        }
        last = Some((slot, t));
    }
    let r = s.report().camera_warp.expect("started by the mouse");
    eprintln!("calibration: {r:?}");
    assert!(r.on && (r.lag_ms - LAG).abs() <= 5.0 && (r.gain_x / GAIN - 1.0).abs() < 0.05, "{r:?}");
    assert!(checked >= 3, "enough turning frames were checked ({checked})");
    s.set_mouse_captured(false);
    let (slot, t) = last.unwrap();
    assert!(!s.warp(&e.gpu, Shown::Input(slot), 0, t + 10.0).unwrap());
}

#[test]
#[ignore]
fn a_generated_frame_takes_the_camera_the_mouse_had_at_its_moment() {
    use flyhigh_engine::gen_tex::TexOptions;
    use flyhigh_engine::stream::{Stream, StreamOptions};
    let Some(e) = engine() else { return };
    let (counts, _) = play(10.0, (1e9, 1e9));
    let mut cam = vec![0.0; counts.len() + 1];
    for i in 0..counts.len() {
        cam[i + 1] = cam[i] + counts[i] * GAIN;
    }
    let shown = |t: f64| cam[(t - LAG).max(0.0) as usize];
    let centre = |out: &[u8], want: &[u8]| {
        let (cx, cy) = (W / 2, H / 2);
        let mut d = 0.0;
        let mut n = 0.0;
        for y in cy - 80..cy + 40 {
            for x in cx - 120..cx + 80 {
                for c in 0..3 {
                    let o = ((y * W + x) * 4) as usize + c;
                    d += (out[o] as f64 - want[o] as f64).abs();
                    n += 1.0;
                }
            }
        }
        d / n
    };
    // sources at 30 fps: between two of them a turn has room to speed up or slow down
    let step = 1000.0 / 30.0;
    let mut results = Vec::new();
    for middles in [false, true] {
        // the middles are part of the fast render
        let tex = TexOptions { fast_render: true, linear_t: true, ..TexOptions::new(W, H) };
        let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, tex, &StreamOptions::default(), None).unwrap();
        s.set_warp_options(&e.gpu, WarpOptions { middles, ..WarpOptions::default() }).unwrap();
        let (mut next_frame, mut prev) = (0.0, None::<f64>);
        let mut errs = Vec::new();
        for (i, &k) in counts.iter().enumerate() {
            let t = i as f64;
            s.mouse(&e.gpu, t, k, 0.0);
            if t < next_frame {
                continue;
            }
            next_frame += step;
            let slot = s.next_input(|_| false).unwrap();
            e.gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: s.input_texture(slot),
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &frame((shown(t), 0.0)),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(W * 4), rows_per_image: Some(H) },
                wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
            );
            s.push(&e.gpu, slot, t).unwrap();
            let Some(ta) = prev.replace(t) else { continue };
            let blend = 0.5 * (shown(ta) + shown(t));
            let truth = shown(0.5 * (ta + t));
            if t < 3500.0 || (truth - blend).abs() < 2.0 {
                continue;
            }
            s.generate(&e.gpu, 0.5, 0).unwrap();
            e.gpu.wait();
            let out = read(&e, s.output_texture(0));
            errs.push((centre(&out, &frame((truth, 0.0))), centre(&out, &frame((blend, 0.0))), truth - blend));
        }
        let r = s.report().camera_warp.expect("started by the mouse");
        assert!(r.on, "{r:?}");
        results.push(errs);
    }
    let mean = |v: &[(f64, f64, f64)], j: usize| {
        v.iter().map(|e| if j == 0 { e.0 } else { e.1 }).sum::<f64>() / v.len() as f64
    };
    let (off, on) = (&results[0], &results[1]);
    eprintln!(
        "{} middles with the truth over 2 px from the blend: off {:.2} from the truth ({:.2} from the blend), on {:.2} \
         ({:.2})",
        on.len(),
        mean(off, 0),
        mean(off, 1),
        mean(on, 0),
        mean(on, 1)
    );
    assert!(on.len() >= 5, "enough uneven turns were checked");
    assert!(mean(on, 0) < 0.5 * mean(off, 0), "the turned middles stand where the camera was");
}
