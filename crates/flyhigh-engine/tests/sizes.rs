// Frame sizes, aspects and factors beyond the 16:9 and 4:3 ones the other tests use; on a device without shader-f16
// the tests print why and pass
use flyhigh_engine::api::{Engine as Cpu, Generator, Mode, Options};
use flyhigh_engine::gpu::readback::Readback;
use flyhigh_engine::stream::{Stream, StreamOptions};
use flyhigh_engine::{plan_dump, Engine, EngineOptions, Model, NetOpts, PreciseMotion, Session, SessionExt};
use flyhigh_engine::{Internal, SessionOptions, StaticProtection, Step};
use std::path::PathBuf;

fn model_dir(model: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models").join(model)
}

fn skipped(e: &anyhow::Error) -> bool {
    let text = format!("{e:#}");
    let skip = text.contains("shader-f16") || text.contains("adapter");
    if skip {
        eprintln!("skipped: {text}");
    }
    skip
}

/// The same picture at every size, `s` of the way through a pan by 1.2 % and 0.6 % of its height: content in pixels
/// would be finer at 4K, and a periodic one leaves a global match nothing to tell its periods apart by.
fn frame(w: u32, h: u32, s: f32) -> Vec<u8> {
    let tau = std::f32::consts::TAU;
    let wave = |x: f32, y: f32, k: [f32; 3]| (tau * (k[0] * x + k[1] * y) + k[2]).sin();
    let mut v = vec![255u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let (u, q) = ((x as f32 - s * 0.012 * h as f32) / h as f32, (y as f32 - s * 0.006 * h as f32) / h as f32);
            let o = ((y * w + x) * 4) as usize;
            v[o] = (128.0 + 45.0 * wave(u, q, [2.3, 0.9, 0.0]) + 35.0 * wave(u, q, [4.7, -3.1, 1.0])) as u8;
            v[o + 1] = (128.0 + 45.0 * wave(u, q, [1.7, -2.9, 1.6]) + 35.0 * wave(u, q, [6.3, 1.1, 0.5])) as u8;
            v[o + 2] = (128.0 + 45.0 * wave(u, q, [3.7, 3.3, 2.5]) + 35.0 * wave(u, q, [10.3, 2.1, 1.5])) as u8;
        }
    }
    v
}

fn mae(a: &[u8], b: &[u8]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).abs()).sum::<f64>() / a.len() as f64
}

fn bottom(v: &[u8], w: u32, h: u32, rows: u32) -> &[u8] {
    &v[((h - rows) * w * 4) as usize..]
}

/// The middle of the pan, also where a height that is no multiple of 32 meets the network's padding.
fn check_middle(what: &str, got: &[u8], w: u32, h: u32) {
    let (f0, f1, mid) = (frame(w, h, 0.0), frame(w, h, 1.0), frame(w, h, 0.5));
    let (to_mid, to_f0, to_f1) = (mae(got, &mid), mae(got, &f0), mae(got, &f1));
    assert!(to_mid < to_f0 && to_mid < to_f1, "{what}: {to_mid:.2} from the middle, {to_f0:.2} {to_f1:.2} from f0, f1");
    let rows = 4.min(h);
    let (b, b0, b1) = (bottom(got, w, h, rows), bottom(&f0, w, h, rows), bottom(&f1, w, h, rows));
    let (to_mid, to_src) = (mae(b, bottom(&mid, w, h, rows)), mae(b0, b1));
    assert!(to_mid < to_src.max(3.0), "{what}: the bottom rows {to_mid:.2} from the middle, {to_src:.2} from f0 to f1");
}

const SIZES: [(u32, u32); 11] = [
    (640, 360),
    (1280, 720),
    (360, 640),
    (860, 360),
    (1024, 768),
    (1001, 563),
    (160, 90),
    (2560, 1440),
    (3840, 2160),
    (1080, 1920),
    (3440, 1440),
];

/// Frames past 1280 px a side run on a discrete GPU only: a software renderer (CI's lavapipe) takes ten minutes for
/// the 4K stream alone.
fn large_frames(gpu: &flyhigh_engine::Gpu) -> bool {
    gpu.adapter.get_info().device_type == wgpu::DeviceType::DiscreteGpu
}

#[test]
#[ignore]
fn every_model_and_render_path_makes_in_betweens_at_other_sizes_and_aspects() {
    let paths: [(&str, Mode, bool, bool); 5] = [
        ("exact", Mode::Realtime, false, false),
        ("exact static", Mode::Realtime, false, true),
        ("fast", Mode::Realtime, true, false),
        ("fast static", Mode::Realtime, true, true),
        ("video", Mode::Video, false, false),
    ];
    for model in ["", "flyhighfg2", "flyhighfg2s"] {
        let e = match Cpu::load_with(&model_dir(model), &EngineOptions { autotune: false, ..Default::default() }) {
            Ok(e) => e,
            Err(e) if skipped(&e) => return,
            Err(e) => panic!("engine: {e:#}"),
        };
        for (w, h) in SIZES {
            if w.max(h) > 1280 && !large_frames(&e.gpu) {
                continue;
            }
            let (f0, f1, f2) = (frame(w, h, 0.0), frame(w, h, 1.0), frame(w, h, 2.0));
            for (name, mode, fast, keep_static) in paths {
                let what = format!("model '{model}' {w}x{h} {name}");
                let o = Options { mode, fast_render: fast, linear_t: fast, keep_static, ..Options::new(w, h) };
                let mut g = Generator::new(&e, o).unwrap_or_else(|err| panic!("{what}: {err:#}"));
                let mut outs = Vec::new();
                for f in [&f0, &f1, &f2] {
                    outs.extend(g.push(&e, f, 2).unwrap_or_else(|err| panic!("{what}: {err:#}")));
                }
                let mid = outs.iter().find(|o| !o.real && o.phase == 0.5).unwrap_or_else(|| panic!("{what}: no mid"));
                check_middle(&what, &mid.rgba, w, h);
            }
        }
    }
}

#[test]
#[ignore]
fn factors_up_to_eight_place_their_in_betweens_in_order() {
    let e = match Cpu::load_with(&model_dir("flyhighfg2"), &EngineOptions { autotune: false, ..Default::default() }) {
        Ok(e) => e,
        Err(e) if skipped(&e) => return,
        Err(e) => panic!("engine: {e:#}"),
    };
    let (w, h) = (1080, 1920);
    let (f0, f1) = (frame(w, h, 0.0), frame(w, h, 1.0));
    for (fast, factor) in [false, true].into_iter().flat_map(|f| [(f, 3), (f, 5), (f, 8)]) {
        let o = Options { fast_render: fast, linear_t: fast, ..Options::new(w, h) };
        let mut g = Generator::new(&e, o).unwrap();
        g.push(&e, &f0, factor).unwrap();
        let outs = g.push(&e, &f1, factor).unwrap();
        assert_eq!(outs.len() as u32, factor, "x{factor}: the in-betweens and the source frame");
        let mut last = 0.0;
        for (k, o) in outs.iter().filter(|o| !o.real).enumerate() {
            let t = (k + 1) as f32 / factor as f32;
            assert_eq!(o.phase, t);
            let truth = frame(w, h, t);
            let (to_truth, to_f0) = (mae(&o.rgba, &truth), mae(&o.rgba, &f0));
            assert!(to_truth < to_f0.min(mae(&o.rgba, &f1)), "fast {fast} x{factor} t {t}: {to_truth:.2} off");
            assert!(to_f0 > last, "fast {fast} x{factor}: phase {t} is no farther from f0 than the one before");
            last = to_f0;
        }
    }
}

fn upload(gpu: &flyhigh_engine::Gpu, tex: &wgpu::Texture, rgba: &[u8]) {
    let (w, h) = (tex.width(), tex.height());
    gpu.queue.write_texture(
        tex.as_image_copy(),
        rgba,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
        tex.size(),
    );
}

fn download(gpu: &flyhigh_engine::Gpu, tex: &wgpu::Texture) -> Vec<u8> {
    let (w, h) = (tex.width(), tex.height());
    let row = (w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let stage = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (row * h) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &stage,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) },
        },
        tex.size(),
    );
    gpu.queue.submit(Some(enc.finish()));
    let tight =
        move |d: &[u8]| -> Vec<u8> { d.chunks(row as usize).flat_map(|r| &r[..(w * 4) as usize]).copied().collect() };
    Readback::new(stage, Box::new(tight), None).block(gpu).unwrap()
}

/// A realtime stream of FlyHighFG2 at 3840 x 2160 under the auto settings with a budget of `budget_ms`: an in-between
/// of a pan, and the report.
fn stream_at_4k(e: &Engine, budget_ms: f64) -> flyhigh_engine::stream::StreamReport {
    let m = Model::from_dir(&model_dir("flyhighfg2")).unwrap();
    let (w, h) = (3840, 2160);
    let session = SessionOptions {
        precise_motion: PreciseMotion::Auto,
        fast_render: true,
        linear_t: true,
        precise_budget_ms: budget_ms,
        ..SessionOptions::new(w, h)
    };
    let mut s = Stream::open(e, &m, &session, &StreamOptions { scene_cut: None, ..Default::default() }).unwrap();
    s.warm_up(e.gpu()).unwrap();
    let a = s.next_input(|_| false).unwrap();
    upload(e.gpu(), s.input_texture(a), &frame(w, h, 0.0));
    s.push(e.gpu(), a, 0.0).unwrap();
    let b = s.next_input(|_| false).unwrap();
    upload(e.gpu(), s.input_texture(b), &frame(w, h, 1.0));
    s.push(e.gpu(), b, 16.7).unwrap();
    s.generate(e.gpu(), 0.5, 0).unwrap();
    check_middle("stream 3840x2160", &download(e.gpu(), s.output_texture(0)), w, h);
    s.report()
}

#[test]
#[ignore]
fn precise_auto_keeps_the_frames_own_size_at_4k_where_the_budget_has_room() {
    let e = match Engine::new(&EngineOptions::default()) {
        Ok(e) => e,
        Err(e) if skipped(&e) => return,
        Err(e) => panic!("engine: {e:#}"),
    };
    if !large_frames(e.gpu()) {
        eprintln!("skipped: no discrete GPU");
        return;
    }
    let r = stream_at_4k(&e, 1e6);
    assert!(r.precise_motion, "precise motion fits a budget without a bound");
    assert_eq!((r.internal_width, r.internal_height), (3840, 2144), "the frame's own size, padded below to 32");
}

#[test]
#[ignore]
fn a_device_with_webgpu_limits_refuses_what_it_cannot_hold() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        eprintln!("skipped: no adapter");
        return;
    };
    if !adapter.features().contains(wgpu::Features::SHADER_F16) {
        eprintln!("skipped: no shader-f16");
        return;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("host"),
        required_features: wgpu::Features::SHADER_F16,
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        trace: wgpu::Trace::Off,
    }))
    .expect("device");
    let e = Engine::with_device(instance, adapter, device, queue, &EngineOptions::default()).unwrap();
    let m = Model::from_dir(&model_dir("flyhighfg2")).unwrap();
    let refused = |o: &SessionOptions| match Session::new(&e, &m, o) {
        Ok(_) => panic!("{}x{} was built", o.width, o.height),
        Err(err) => format!("{err:#}"),
    };
    let side = refused(&SessionOptions::new(9000, 64));
    assert!(side.contains("px a side"), "{side}");
    let exact = SessionOptions { static_protection: None, ..SessionOptions::new(7680, 4320) };
    assert!(refused(&exact).contains("binds at most"), "the exact render's planes at 8K");
    let fast = SessionOptions {
        static_protection: Some(StaticProtection::default()),
        fast_render: true,
        linear_t: true,
        ..SessionOptions::new(8192, 4320)
    };
    assert!(refused(&fast).contains("binds at most"), "static protection's counters and FH_Pin's statistics");
    if !large_frames(e.gpu()) {
        eprintln!("skipped: the 4K stream, no discrete GPU");
        return;
    }
    // timed by the clock, as this device has no timestamp queries: with room in the budget it keeps precise motion,
    // not the cheapest stage
    let r = stream_at_4k(&e, 1e6);
    let (iw, ih) = (r.internal_width, r.internal_height);
    assert!(r.precise_motion && ih >= 800, "precise motion on 800 lines or more, not {iw}x{ih}");
}

#[test]
#[ignore]
fn contrail_reads_motion_in_lines_of_the_picture_not_of_its_padding() {
    let e = match Cpu::load_with(&model_dir("flyhighfg2"), &EngineOptions { autotune: false, ..Default::default() }) {
        Ok(e) => e,
        Err(e) if skipped(&e) => return,
        Err(e) => panic!("engine: {e:#}"),
    };
    // 360 lines run at their own size in a network padded to 384; 1080 lines on the 480-line rung, a portrait frame's
    // counted on its short side
    for ((w, h), lines) in [((640u32, 360u32), 360.0f32), ((1920, 1080), 480.0), ((1080, 1920), 480.0)] {
        let mut net = NetOpts::new(&e.blob);
        (net.fast_render, net.decisive, net.coherent, net.contrail) = (true, true, true, true);
        let (iw, ih) = flyhigh_engine::default_internal(w, h);
        let mut s = SessionExt::new(&e.gpu, &e.blob, &e.ops, w, h, 1, iw, ih, None, &net);
        s.add_input(&e.gpu);
        s.add_input(&e.gpu);
        s.add_output(&e.gpu);
        let (a, b, o) = ((0, &s.ins[0].1), (1, &s.ins[1].1), (0, &s.outs[0].1));
        let dump = plan_dump(&s.mid_steps_fast(&e.gpu, a, b, o));
        let feats = dump.lines().find(|l| l.contains(" contrail_feats ")).expect("FlyHighFG2 has its learned bend");
        let gain = f32::from_bits(u32::from_str_radix(feats.split_whitespace().last().unwrap(), 16).unwrap());
        assert!((gain - 800.0 / lines).abs() < 1e-4, "{w}x{h}: motion scaled by {gain}, {} expected", 800.0 / lines);
    }
}

#[test]
#[ignore]
fn a_cascade_past_the_network_size_builds_the_levels_there_are() {
    let e = match Cpu::load_with(&model_dir("flyhighfg2"), &EngineOptions { autotune: false, ..Default::default() }) {
        Ok(e) => e,
        Err(e) if skipped(&e) => return,
        Err(e) => panic!("engine: {e:#}"),
    };
    // 192 lines divide into three levels, the coarsest at 48
    let plan = |levels: u32, iters: u32| {
        let mut net = NetOpts::new(&e.blob);
        (net.cascade, net.cascade_iters) = (levels, [iters; 3]);
        plan_dump(&SessionExt::new(&e.gpu, &e.blob, &e.ops, 256, 192, 1, 256, 192, None, &net).plan_pair)
    };
    assert!(plan(u32::MAX, u32::MAX) == plan(3, 64));
}

#[test]
#[ignore]
fn a_concat_past_65535_workgroups_copies_every_element() {
    let e = match Cpu::load_with(&model_dir(""), &EngineOptions { autotune: false, ..Default::default() }) {
        Ok(e) => e,
        Err(e) if skipped(&e) => return,
        Err(e) => panic!("engine: {e:#}"),
    };
    let gpu = &e.gpu;
    // 65536 and 131128 workgroups of 256: a plane of even and of odd size, as at a network at a 5K frame's size
    for (h, w) in [(2048u32, 1024u32), (2047, 1025)] {
        let values = |k: u32| -> Vec<f32> { (0..8 * h * w).map(|i| ((i * k) % 511) as f32 / 256.0 - 1.0).collect() };
        let (a, b) = (values(7), values(13));
        let ta = flyhigh_engine::Tensor { buf: gpu.buf(&a), c: 8, h, w, c0: 0, scale: 1.0 };
        let tb = flyhigh_engine::Tensor { buf: gpu.buf(&b), c: 8, h, w, c0: 0, scale: 1.0 };
        let (out, steps) = gpu.concat(&[ta, tb]);
        gpu.replay(&steps);
        gpu.wait();
        let got = gpu.readback(&out.buf, out.n());
        let bad = got.iter().zip(a.iter().chain(&b)).filter(|(g, w)| g != w).count();
        assert_eq!(bad, 0, "{h} x {w}: {bad} of {} elements", got.len());
    }
}

#[test]
#[ignore]
fn a_network_beyond_its_kernels_grids_is_refused_before_it_runs() {
    let e = match Engine::new(&EngineOptions { autotune: false, ..Default::default() }) {
        Ok(e) => e,
        Err(e) if skipped(&e) => return,
        Err(e) => panic!("engine: {e:#}"),
    };
    let m = Model::from_dir(&model_dir("")).unwrap();
    let o = SessionOptions { internal: Internal::Frame, static_protection: None, ..SessionOptions::new(6144, 3456) };
    let most = e.gpu().device.limits().max_compute_workgroups_per_dimension;
    match Session::new(&e, &m, &o) {
        Err(err) => assert!(format!("{err:#}").contains("workgroups"), "{err:#}"),
        Ok(s) => {
            for step in s.ext().plan_pair.iter().chain(&s.ext().plan_mid) {
                if let Step::Compute { pipe, groups: (x, y, z), .. } = step {
                    assert!(*x.max(y).max(z) <= most, "{pipe}: {x} x {y} x {z} workgroups");
                }
            }
        }
    }
}
