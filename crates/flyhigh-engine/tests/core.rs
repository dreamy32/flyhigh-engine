use flyhigh_engine::{
    Engine, EngineOptions, Internal, KernelClass, Model, PreciseMotion, Session, SessionOptions, StaticProtection,
    TuneTable, CAND_TC,
};
use std::path::PathBuf;

const W: u32 = 256;
const H: u32 = 192;

fn model_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models")
}

#[test]
fn session_options_validate() {
    let o = SessionOptions::new(1920, 1080);
    assert!(o.validate().is_ok());
    assert_eq!(o.internal_size(), (856, 480), "the 480-line rung above 960 px");
    assert_eq!(SessionOptions::new(640, 480).internal_size(), (640, 480));
    let precise = SessionOptions { precise_motion: PreciseMotion::On, ..SessionOptions::new(1920, 1080) };
    assert!(precise.precise());
    assert_eq!(precise.internal_size(), (1408, 800), "precise motion refines on the 800-line rung");
    let precise_fast = SessionOptions { fast_render: true, ..precise.clone() };
    assert!(precise_fast.precise(), "the fast render takes precise motion as well");
    assert_eq!(precise_fast.internal_size(), (1408, 800));
    assert!(!SessionOptions { precise_motion: PreciseMotion::On, ..SessionOptions::new(960, 540) }.precise());
    let wide = SessionOptions::new(u32::MAX, 100);
    assert_eq!(wide.internal_size(), (u32::MAX, 100), "a size past every limit is the device's to refuse");
    assert_eq!(SessionOptions { precise_motion: PreciseMotion::Off, ..wide }.internal_size(), (u32::MAX, 100));
    let small = SessionOptions::new(32, 32);
    assert_eq!(small.validate().unwrap_err().field, "width");
    let k = SessionOptions { k: 4, ..SessionOptions::new(W, H) };
    assert_eq!(k.validate().unwrap_err().field, "k");
    let lin = SessionOptions { linear_t: true, ..SessionOptions::new(W, H) };
    assert_eq!(lin.validate().unwrap_err().field, "linear_t");
    let tiny = SessionOptions { internal: Internal::Size(16, 16), ..SessionOptions::new(W, H) };
    assert_eq!(tiny.validate().unwrap_err().field, "internal");
    let sp = SessionOptions {
        static_protection: Some(StaticProtection { frames: 0, tolerance: 4, cell: 1, ..Default::default() }),
        ..SessionOptions::new(W, H)
    };
    assert_eq!(sp.validate().unwrap_err().field, "static_protection");
    let cells = SessionOptions {
        static_protection: Some(StaticProtection { cell: 2, ..Default::default() }),
        ..SessionOptions::new(W, H)
    };
    assert_eq!(cells.validate().unwrap_err().field, "static_protection", "cell 2 needs the fast render");
    assert!(SessionOptions { fast_render: true, ..cells }.validate().is_ok());
    let tex = SessionOptions { fast_render: true, linear_t: true, ..SessionOptions::new(1280, 720) }.tex_options();
    assert!(tex.fast_render && tex.linear_t && (tex.iw, tex.ih) == (856, 480));
}

#[test]
fn model_loads_and_describes_itself() {
    let m = Model::from_dir(&model_dir()).expect("the shipped model");
    let i = m.info();
    assert!(i.graph_ops > 50 && i.tensors > 50, "{i:?}");
    assert_eq!(i.format_version, 1);
    assert!(i.render_sampling == "bicubic" || i.render_sampling == "bilinear");
    let bad = Model::from_bytes(b"{\"ops\": []}", b"{\"tensors\": {}}", Vec::new());
    assert!(bad.is_err(), "an empty graph is refused");
}

fn engine(o: &EngineOptions) -> Option<Engine> {
    match Engine::new(o) {
        Ok(e) => Some(e),
        Err(e) if format!("{e:#}").contains("adapter") || format!("{e:#}").contains("device") => {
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

fn check_inbetween(e: &Engine, s: &mut Session) {
    let (a, b) = (s.add_input(), s.add_input());
    let out = s.add_output();
    s.write_rgba(a, &frame(0.0)).unwrap();
    s.write_rgba(b, &frame(8.0)).unwrap();
    s.pair(a, b).unwrap();
    s.mid(0.5, out).unwrap();
    let got = s.read_rgba(out).unwrap().block(e.gpu()).unwrap();
    let (f0, f1, mid) = (frame(0.0), frame(8.0), frame(4.0));
    let (to_mid, to_f0, to_f1) = (mae(&got, &mid), mae(&got, &f0), mae(&got, &f1));
    eprintln!("MAE to the true middle {to_mid:.2}, to f0 {to_f0:.2}, to f1 {to_f1:.2}");
    assert!(to_mid < to_f0 && to_mid < to_f1 && to_mid < 6.0, "the in-between lies between its neighbours");
}

#[test]
#[ignore]
fn engine_model_session_generate_an_inbetween() {
    let Some(e) = engine(&EngineOptions::default()) else { return };
    let m = Model::from_dir(&model_dir()).unwrap();
    let info = e.info();
    eprintln!("{info:?}");
    assert!(matches!(info.class, KernelClass::TcF16 | KernelClass::PortableF16 | KernelClass::PortableF32));
    let mut s = Session::new(&e, &m, &SessionOptions::new(W, H)).unwrap();
    check_inbetween(&e, &mut s);
    let r = s.report();
    assert_eq!((r.width, r.height, r.inputs, r.outputs, r.k), (W, H, 2, 1, 2), "k auto runs two passes in a session");
    assert!(r.pair_steps > 10 && r.mid_steps > 3, "{r:?}");
    let er = e.report();
    assert!(er.kernels_compiled > 10 && er.tensor_bytes > 0, "{er:?}");
    assert!(s.generate(0, 1, 0.25, 0).is_ok());
    assert!(s.mid(0.5, 7).is_err(), "a slot the session does not have");
    let before = e.report().kernels_compiled;
    let mut s2 = Session::new(&e, &m, &SessionOptions::new(320, 240)).unwrap();
    s2.warm_up().unwrap();
    assert!(e.report().kernels_compiled <= before + 4, "the same kernel set, a few size-specific variants at most");
}

fn frame_with_bar(dx: f32, bar: u32) -> Vec<u8> {
    let mut v = frame(dx);
    for y in 40..H - 40 {
        for x in bar..bar + 3 {
            let o = ((y * W + x) * 4) as usize;
            v[o..o + 3].fill(255);
        }
    }
    v
}

#[test]
#[ignore]
fn the_protection_mask_takes_pixels_from_the_sources() {
    let Some(e) = engine(&EngineOptions::default()) else { return };
    let m = Model::from_dir(&model_dir()).unwrap();
    // the bar moves with the pattern: interpolation puts one bar at 104, the sources' mean two half bars at 100 and 108
    let (img_a, img_b) = (frame_with_bar(0.0, 100), frame_with_bar(8.0, 108));
    let mean: Vec<u8> = img_a.iter().zip(&img_b).map(|(x, y)| ((*x as u32 + *y as u32).div_ceil(2)) as u8).collect();
    let rect = |x: u32, y: u32| (90..130).contains(&x) && (30..H - 30).contains(&y);
    let far = |x: u32, y: u32| !((82..138).contains(&x) && (22..H - 22).contains(&y));
    let run = |protection_mask: bool| -> Vec<u8> {
        let opts = SessionOptions { protection_mask, ..SessionOptions::new(W, H) };
        let mut s = Session::new(&e, &m, &opts).unwrap();
        let (a, b, out) = (s.add_input(), s.add_input(), s.add_output());
        if protection_mask {
            let mask: Vec<u8> = (0..H).flat_map(|y| (0..W).map(move |x| if rect(x, y) { 255 } else { 0 })).collect();
            s.write_mask(&mask).unwrap();
        }
        s.write_rgba(a, &img_a).unwrap();
        s.write_rgba(b, &img_b).unwrap();
        s.pair(a, b).unwrap();
        s.mid(0.5, out).unwrap();
        s.read_rgba(out).unwrap().block(e.gpu()).unwrap()
    };
    let (plain, masked) = (run(false), run(true));
    let mae_where = |img: &[u8], reference: &[u8], where_: &dyn Fn(u32, u32) -> bool| -> f64 {
        let (mut sum, mut n) = (0.0, 0.0);
        for y in 0..H {
            for x in 0..W {
                if where_(x, y) {
                    let o = ((y * W + x) * 4) as usize;
                    sum += (0..3).map(|c| (img[o + c] as f64 - reference[o + c] as f64).abs()).sum::<f64>();
                    n += 3.0;
                }
            }
        }
        sum / n
    };
    let inside_masked = mae_where(&masked, &mean, &rect);
    let inside_plain = mae_where(&plain, &mean, &rect);
    let outside = mae_where(&masked, &plain, &far);
    eprintln!("MAE to the sources' mean inside the mask: masked {inside_masked:.2}, plain {inside_plain:.2}; masked to plain far from it {outside:.2}");
    assert!(inside_masked < 1.0, "masked pixels are the sources' mean");
    assert!(inside_plain > 4.0, "without the mask the bar is interpolated: another picture");
    assert!(outside < 1.0, "far from the mask the two sessions agree");
    let plain_session = Session::new(&e, &m, &SessionOptions::new(W, H)).unwrap();
    assert!(plain_session.write_mask(&vec![0; (W * H) as usize]).is_err(), "no mask without the option");
}

#[test]
#[ignore]
fn a_host_device_drives_the_engine() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("skipped: no adapter ({e:?})");
            return;
        }
    };
    let mut features = wgpu::Features::empty();
    if adapter.features().contains(wgpu::Features::SHADER_F16) {
        features |= wgpu::Features::SHADER_F16;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("host"),
        required_features: features,
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        trace: wgpu::Trace::Off,
    }))
    .expect("device");
    let e = Engine::with_device(instance, adapter, device, queue, &EngineOptions::default()).unwrap();
    let info = e.info();
    eprintln!("{info:?}");
    assert!(!info.tensor_cores, "the host did not enable cooperative matrices, so the engine does not use them");
    assert!(!info.timestamps, "nor timestamp queries");
    let m = Model::from_dir(&model_dir()).unwrap();
    let mut s = Session::new(&e, &m, &SessionOptions::new(W, H)).unwrap();
    check_inbetween(&e, &mut s);
    assert_eq!(s.pair_timed(0, 1).unwrap(), None, "no timestamp queries on this device");
}

// a table recorded with the tensor cores on, or a damaged cache file
#[test]
#[ignore]
fn a_tune_table_naming_a_kernel_this_device_lacks_is_not_used() {
    let Some(e) = engine(&EngineOptions { tensor_cores: false, autotune: false, ..EngineOptions::default() }) else {
        return;
    };
    let m = Model::from_dir(&model_dir()).unwrap();
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(model_dir().join("flyhighfg.json")).unwrap()).unwrap();
    let mut tc = TuneTable::new();
    for t in manifest["tensors"].as_object().unwrap().values() {
        let shape: Vec<u64> = t["shape"].as_array().unwrap().iter().filter_map(|d| d.as_u64()).collect();
        if let [cout, cin, 3, 3] = shape[..] {
            for (level, stride) in (0..6).flat_map(|l| [(l, 1), (l, 2)]) {
                tc.insert((cin as u32, cout as u32, H >> level, W >> level, stride), CAND_TC);
            }
        }
    }
    let render = |tune: Option<TuneTable>| {
        let mut s = Session::new(&e, &m, &SessionOptions { tune, ..SessionOptions::new(W, H) }).unwrap();
        let (a, b, out) = (s.add_input(), s.add_input(), s.add_output());
        s.write_rgba(a, &frame(0.0)).unwrap();
        s.write_rgba(b, &frame(6.0)).unwrap();
        s.pair(a, b).unwrap();
        s.mid(0.5, out).unwrap();
        s.read_rgba(out).unwrap().block(e.gpu()).unwrap()
    };
    assert!(render(Some(tc)) == render(None), "the frame of the fixed routing");
}

#[test]
#[ignore]
fn a_run_without_autotune_writes_no_kernel_choices_to_the_tune_cache() {
    let dir = std::env::temp_dir().join(format!("fh-tune-cache-{}", std::process::id()));
    let opts = EngineOptions { autotune: false, tune_cache: Some(dir.clone()), ..EngineOptions::default() };
    let Some(e) = engine(&opts) else { return };
    let m = Model::from_dir(&model_dir()).unwrap();
    Session::new(&e, &m, &SessionOptions::new(W, H)).unwrap();
    let files: Vec<String> =
        std::fs::read_dir(&dir).into_iter().flatten().filter_map(|f| f.ok()?.file_name().into_string().ok()).collect();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(!files.iter().any(|f| f.starts_with("tune-")), "{files:?}");
}

#[test]
#[ignore]
fn a_timed_pair_is_the_pair_the_next_frame_comes_from() {
    let Some(e) = engine(&EngineOptions::default()) else { return };
    let m = Model::from_dir(&model_dir()).unwrap();
    let mut s = Session::new(&e, &m, &SessionOptions::new(W, H)).unwrap();
    let (a, b, out) = (s.add_input(), s.add_input(), s.add_output());
    s.pair_timed(a, b).unwrap();
    s.mid_timed(0.5, out).expect("mid_timed generates from the pair pair_timed ran");
    s.mid(0.5, out).expect("and so does mid");
}

#[test]
#[ignore]
fn fast_render_with_linear_t_on_own_slots() {
    let Some(e) = engine(&EngineOptions::default()) else { return };
    let m = Model::from_dir(&model_dir()).unwrap();
    let opts = SessionOptions { fast_render: true, linear_t: true, ..SessionOptions::new(1280, 720) };
    let mut s = Session::new(&e, &m, &opts).unwrap();
    let r = s.report();
    assert!(r.fast_render && r.linear_t && (r.internal_width, r.internal_height) == (856, 480), "{r:?}");
    let (a, b) = (s.add_input(), s.add_input());
    let out = s.add_output();
    let f = |dx: f32| -> Vec<u8> {
        let mut v = vec![0u8; 1280 * 720 * 4];
        for y in 0..720u32 {
            for x in 0..1280u32 {
                let o = ((y * 1280 + x) * 4) as usize;
                let u = (x as f32 - dx) * 0.05;
                v[o] = (128.0 + 100.0 * u.sin()) as u8;
                v[o + 1] = (128.0 + 90.0 * (u * 0.7 + y as f32 * 0.03).cos()) as u8;
                v[o + 2] = (128.0 + 80.0 * (y as f32 * 0.04).sin()) as u8;
                v[o + 3] = 255;
            }
        }
        v
    };
    s.write_rgba(a, &f(0.0)).unwrap();
    s.write_rgba(b, &f(16.0)).unwrap();
    s.pair(a, b).unwrap();
    for (t, dx) in [(0.25, 4.0), (0.5, 8.0), (0.75, 12.0)] {
        s.mid(t, out).unwrap();
        let got = s.read_rgba(out).unwrap().block(e.gpu()).unwrap();
        let err = mae(&got, &f(dx));
        eprintln!("phase {t}: MAE {err:.2}");
        assert!(err < 4.0, "linear t stays close on linear motion at phase {t}: {err}");
    }
    let (pair, mid) = (s.pair_timed(a, b).unwrap(), s.mid_timed(0.5, out).unwrap());
    eprintln!("GPU time: pair {pair:?} ms, mid {mid:?} ms");
    if let (Some(p), Some(m)) = (pair, mid) {
        assert!(m < p, "a linear-t render is far cheaper than the pair");
    }
}

#[test]
#[ignore]
fn nearest_source_keeps_what_static_protection_holds() {
    let Some(e) = engine(&EngineOptions::default()) else { return };
    let m = Model::from_dir(&model_dir()).unwrap();
    let (w, h) = (640u32, 360u32);
    let hud = |x: u32, y: u32| (40..280).contains(&x) && (40..110).contains(&y);
    // a detailed picture panning 16 px a frame under still text
    let picture = |dx: f32| -> Vec<u8> {
        let mut v = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let o = ((y * w + x) * 4) as usize;
                let u = (x as f32 - dx) * 0.11;
                v[o] = (128.0 + 100.0 * u.sin() * (y as f32 * 0.07).cos()) as u8;
                v[o + 1] = (128.0 + 90.0 * (u * 0.6 + y as f32 * 0.05).cos()) as u8;
                v[o + 2] = (128.0 + 80.0 * (u * 1.7).sin()) as u8;
                // 2 px strokes of letter-sized glyphs, the picture between them
                let (gx, gy) = (x % 10, y % 14);
                if hud(x, y)
                    && ((gx < 2 && gy < 10) || (gy < 2 && gx < 7) || (gy == 8 && gx < 7) || (gx == 6 && gy < 9))
                {
                    v[o..o + 3].fill(240);
                }
                v[o + 3] = 255;
            }
        }
        v
    };
    let run = |nearest_source: bool| -> f64 {
        let opts = SessionOptions {
            nearest_source,
            static_protection: Some(StaticProtection { frames: 8, tolerance: 4, cell: 1, ..Default::default() }),
            ..SessionOptions::new(w, h)
        };
        let mut s = Session::new(&e, &m, &opts).unwrap();
        let slots = [s.add_input(), s.add_input()];
        let out = s.add_output();
        let (mut sum, mut n) = (0.0, 0.0);
        for i in 0..30u32 {
            let (prev, cur) = (slots[(i as usize + 1) % 2], slots[i as usize % 2]);
            s.write_rgba(cur, &picture(i as f32 * 16.0)).unwrap();
            if i == 0 {
                continue;
            }
            s.pair(prev, cur).unwrap();
            s.mid(0.5, out).unwrap();
            if i < 20 {
                continue;
            }
            let got = s.read_rgba(out).unwrap().block(e.gpu()).unwrap();
            let truth = picture(i as f32 * 16.0 - 8.0);
            for y in 0..h {
                for x in 0..w {
                    if hud(x, y) {
                        let o = ((y * w + x) * 4) as usize;
                        sum += (0..3).map(|c| (got[o + c] as f64 - truth[o + c] as f64).abs()).sum::<f64>();
                        n += 3.0;
                    }
                }
            }
        }
        sum / n
    };
    let (off, on) = (run(false), run(true));
    eprintln!("still text over a pan, MAE: nearest source off {off:.2}, on {on:.2}");
    assert!(on <= off + 0.1, "the nearer source does not move what static protection holds: {on:.2} against {off:.2}");
}

// the full-size render without the residual head: the render reads zeros where refine would have written
#[test]
#[ignore]
fn a_session_without_refine_renders_at_the_frame_size() {
    let Some(e) = engine(&EngineOptions::default()) else { return };
    let m = Model::from_dir(&model_dir()).unwrap();
    let mut s = Session::new(&e, &m, &SessionOptions { refine: false, ..SessionOptions::new(W, H) }).unwrap();
    check_inbetween(&e, &mut s);
}

// precise motion's coarse level has an odd plane at 1440 x 1080 (4:3 video at 1080p) and 2560 x 1080 (21:9)
#[test]
#[ignore]
fn precise_motion_on_4_3_21_9_and_720p_frames_lies_on_the_middle() {
    let Some(e) = engine(&EngineOptions::default()) else { return };
    let m = Model::from_dir(&model_dir()).unwrap();
    let frame = |w: u32, h: u32, dx: f32| -> Vec<u8> {
        let mut v = vec![255u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let (u, q) = ((x as f32 - dx) * 0.07, y as f32 * 0.05);
                let o = ((y * w + x) * 4) as usize;
                v[o] = (128.0 + 100.0 * u.sin() * (q * 0.3).cos()) as u8;
                v[o + 1] = (128.0 + 100.0 * (u * 0.7 + q).cos()) as u8;
                v[o + 2] = (128.0 + 90.0 * (u * 1.3 - q * 0.6).sin()) as u8;
            }
        }
        v
    };
    // 1280 x 720 runs at its own size, 720 lines on a coarse level of 360: neither a multiple of 32
    let sizes = [(1440u32, 1080u32), (2560, 1080), (1280, 720), (1024, 768), (1280, 960), (1280, 1024)];
    for ((w, h), fast) in sizes.into_iter().flat_map(|s| [(s, false), (s, true)]) {
        let o = SessionOptions {
            precise_motion: PreciseMotion::On,
            fast_render: fast,
            linear_t: fast,
            ..SessionOptions::new(w, h)
        };
        assert!(o.precise(), "{w} x {h}");
        let mut s = Session::new(&e, &m, &o).unwrap();
        let (a, b, out) = (s.add_input(), s.add_input(), s.add_output());
        s.write_rgba(a, &frame(w, h, 0.0)).unwrap();
        s.write_rgba(b, &frame(w, h, 12.0)).unwrap();
        s.pair(a, b).unwrap();
        s.mid(0.5, out).unwrap();
        let got = s.read_rgba(out).unwrap().block(e.gpu()).unwrap();
        let err = mae(&got, &frame(w, h, 6.0));
        assert!(err < 0.5, "{w} x {h}, fast render {fast}: MAE to the true middle {err:.2}");
    }
}
