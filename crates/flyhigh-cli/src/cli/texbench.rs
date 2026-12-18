use super::{model_dir, parse_size};
use anyhow::Result;
use flyhigh_engine::*;
use serde_json::Value;

#[derive(clap::Args)]
pub struct Args {
    /// frame width
    pub w: u32,
    /// frame height
    pub h: u32,
    /// internal network size as WxH (default: the 480-line rung above 960 px; with --precise, the size a session
    /// with precise motion picks)
    #[arg(long, value_parser = parse_size)]
    pub internal: Option<(u32, u32)>,
    /// fast render: sample the sources straight into the output
    #[arg(long)]
    pub fast: bool,
    /// with --fast: the t-dependent network once per pair
    #[arg(long)]
    pub linear: bool,
    /// leave the residual head of the t-dependent network out (`refine` off)
    #[arg(long)]
    pub no_refine: bool,
    /// precise motion (the cascade)
    #[arg(long)]
    pub precise: bool,
    /// time the pair stage as a running stream runs it, frame A taken over from the pair before (what Framegen's steady
    /// state costs); the default times a first pair
    #[arg(long)]
    pub carried: bool,
    /// repair level (0 none, 1, 2 with the GMHS stage); default the engine's
    #[arg(long)]
    pub repair: Option<u32>,
    /// refinement passes (1 to 3); default the generator's, one
    #[arg(long)]
    pub k: Option<u32>,
    /// static protection on
    #[arg(long = "static")]
    pub keep_static: bool,
    /// two identical textured frames: every pixel stood still, the dearest case of static protection
    #[arg(long)]
    pub still: bool,
    /// also print one machine-readable JSON line (tools/baseline.py)
    #[arg(long)]
    pub json: bool,
    /// open a Stream with the auto settings (k, precise motion, internal size) and print the stage its warm-up keeps
    #[arg(long)]
    pub auto: bool,
    /// with --auto: the budget in GPU ms for a source frame at x2 (default the library's)
    #[arg(long)]
    pub budget: Option<f64>,
}

fn auto_stage(cmd: &Args) -> Result<()> {
    use flyhigh_engine::stream::{Stream, StreamOptions};
    use flyhigh_engine::{Model, PreciseMotion, SessionOptions};
    let gpu = std::rc::Rc::new(Gpu::new()?);
    let core = flyhigh_engine::Engine::from_shared(gpu.clone());
    let model = Model::from_dir(&model_dir())?;
    let mut session = SessionOptions {
        fast_render: cmd.fast,
        linear_t: cmd.linear,
        precise_motion: PreciseMotion::Auto,
        ..SessionOptions::new(cmd.w, cmd.h)
    };
    if !cmd.keep_static {
        session.static_protection = None;
    }
    if let Some(b) = cmd.budget {
        session.precise_budget_ms = b;
    }
    let t0 = std::time::Instant::now();
    let mut s = Stream::open(&core, &model, &session, &StreamOptions { inputs: 0, outputs: 0, ..Default::default() })?;
    s.warm_up(&gpu)?;
    let r = s.report();
    println!(
        "auto {}x{} budget {} ms ({}): precise {} x{} k {} refine {} internal {}x{}, measured {:?} ms, warm-up {:.0} ms",
        cmd.w,
        cmd.h,
        session.precise_budget_ms,
        gpu.name,
        r.precise_motion,
        r.precise_iterations,
        r.k,
        r.refine,
        r.internal_width,
        r.internal_height,
        r.precise_pair_ms.map(|v| (v * 1000.0).round() / 1000.0),
        t0.elapsed().as_secs_f64() * 1e3
    );
    Ok(())
}

pub fn run(cmd: Args) -> Result<()> {
    use flyhigh_engine::gen_tex::{GenTex, TexOptions};
    if cmd.auto {
        return auto_stage(&cmd);
    }
    let (w, h) = (cmd.w, cmd.h);
    let mut o = TexOptions::new(w, h);
    if let Some((iw, ih)) = cmd.internal {
        o.iw = iw;
        o.ih = ih;
    }
    o.fast_render = cmd.fast;
    o.keep_static = cmd.keep_static;
    o.linear_t = cmd.linear;
    o.refine = !cmd.no_refine;
    o.precise = cmd.precise;
    if cmd.precise && cmd.internal.is_none() {
        (o.iw, o.ih) = flyhigh_engine::options::precise_internal(w, h);
    }
    if let Some(r) = cmd.repair {
        o.repair = r;
    }
    if let Some(k) = cmd.k {
        o.k = k;
    }
    let blob = Blob::load(&model_dir())?;
    let graph: Value = serde_json::from_slice(&std::fs::read(model_dir().join("graph.json"))?)?;
    let ops: Vec<Value> = graph["ops"].as_array().unwrap().clone();
    let gpu = Gpu::new()?;
    let alloc0 = gpu.alloc_bytes.get();
    let mut g = GenTex::new(&gpu, &blob, &ops, o.clone(), None)?;
    let _ = alloc0;
    let tensors_mb = gpu.live_bytes() as f64 / 1048576.0;
    if std::env::var_os("FH_MEM").is_some() {
        match gpu.device.generate_allocator_report() {
            Some(r) => {
                let mut a: Vec<(u64, String)> = r.allocations.iter().map(|x| (x.size, x.name.clone())).collect();
                a.sort_by_key(|x| std::cmp::Reverse(x.0));
                println!(
                    "  allocator: {} allocations, {:.1} MB allocated, {:.1} MB reserved; largest (MB): {}",
                    r.allocations.len(),
                    r.total_allocated_bytes as f64 / 1048576.0,
                    r.total_reserved_bytes as f64 / 1048576.0,
                    a.iter()
                        .take(30)
                        .map(|(s, _)| format!("{:.1}", *s as f64 / 1048576.0))
                        .collect::<Vec<_>>()
                        .join(" ")
                );
                let mut hist: std::collections::BTreeMap<u64, (u32, u64)> = Default::default();
                for (sz, _) in &a {
                    let e = hist.entry((*sz as f64).log2().floor() as u64).or_default();
                    e.0 += 1;
                    e.1 += sz;
                }
                for (k, (n, b)) in hist.iter().rev().take(8) {
                    println!("    2^{k:>2} B bucket: {n:>4} allocations, {:.1} MB", *b as f64 / 1048576.0);
                }
            }
            None => println!("  allocator report: not available on this backend"),
        }
        let sz = gpu.live_sizes();
        println!(
            "  live tensor buffers: {} totalling {:.1} MB; largest (MB): {}",
            sz.len(),
            tensors_mb,
            sz.iter().take(24).map(|b| format!("{:.1}", *b as f64 / 1048576.0)).collect::<Vec<_>>().join(" ")
        );
    }
    for _ in 0..2 {
        g.add_input(&gpu);
    }
    g.add_output(&gpu);
    let base = if cmd.still { 108.0 } else { 128.0 };
    let frame = |dx: f32| -> Vec<u8> {
        let mut v = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let o = ((y * w + x) * 4) as usize;
                let u = (x as f32 - dx) * 0.05;
                let n = if cmd.still {
                    (x.wrapping_mul(2654435761).wrapping_add(y.wrapping_mul(40503)) >> 13) % 40
                } else {
                    0
                } as f32;
                v[o] = (base + 100.0 * u.sin() + n) as u8;
                v[o + 1] = (base + 90.0 * (u * 0.7 + y as f32 * 0.03).cos() + n) as u8;
                v[o + 2] = (base + 80.0 * (y as f32 * 0.04).sin() + n) as u8;
                v[o + 3] = 255;
            }
        }
        v
    };
    for (i, dx) in [0.0f32, if cmd.still { 0.0 } else { 6.0 }].iter().enumerate() {
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &g.ins[i].0,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &frame(*dx),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        g.push_slot(&gpu, i)?;
    }
    g.generate(&gpu, 0.5, 0)?;
    gpu.wait();
    let s = &g.sess[0];
    let pair_plan = |s: &flyhigh_engine::SessionExt| {
        let (a, b) = ((0, &g.ins[0].1), (1, &g.ins[1].1));
        if cmd.carried && s.carries() {
            s.pair_steps_from(&gpu, a, b, true)
        } else {
            s.pair_steps_views(&gpu, a, b)
        }
    };
    let pair = gpu.gpu_time_ms_n(&pair_plan(s), 30);
    let mid = if s.is_fast() && o.linear_t {
        gpu.gpu_time_ms_n(
            &[s.render_tex_step(&gpu, (0, &g.ins[0].1), (1, &g.ins[1].1), (0, &g.outs[0].1), Some(0.25))],
            30,
        )
    } else if s.is_fast() {
        gpu.gpu_time_ms_n(&s.mid_steps_fast(&gpu, (0, &g.ins[0].1), (1, &g.ins[1].1), (0, &g.outs[0].1)), 30)
    } else {
        gpu.gpu_time_ms_n(&s.mid_steps(&gpu, 0, &g.outs[0].1), 30)
    };
    if let Some(path) = std::env::var_os("FH_PLAN_DUMP") {
        let ps = s.pair_steps_views(&gpu, (0, &g.ins[0].1), (1, &g.ins[1].1));
        let mid = &s.plan_mid;
        std::fs::write(
            path,
            format!(
                "# pair
{}# mid
{}",
                plan_dump(&ps),
                plan_dump(mid)
            ),
        )?;
    }
    if std::env::var_os("FH_PROFILE").is_some() {
        let steps = if s.is_fast() {
            s.mid_steps_fast(&gpu, (0, &g.ins[0].1), (1, &g.ins[1].1), (0, &g.outs[0].1))
        } else {
            s.mid_steps(&gpu, 0, &g.outs[0].1)
        };
        let prof = gpu.profile_plan(&steps);
        let tot: f64 = prof.iter().map(|x| x.1).sum();
        for (k, ms) in prof.iter().take(10) {
            println!("    {:<14} {:>6.3} ms  {:>5.1}%", k, ms, 100.0 * ms / tot);
        }
        println!("  pair:");
        let ps = pair_plan(s);
        let prof = gpu.profile_plan(&ps);
        let tot: f64 = prof.iter().map(|x| x.1).sum();
        for (k, ms) in prof.iter().take(24) {
            println!("    {:<14} {:>6.3} ms  {:>5.1}%", k, ms, 100.0 * ms / tot);
        }
    }
    // with linear_t the t-dependent network runs once a pair, beside the pair stage and outside each frame's render
    let half = if s.is_fast() && o.linear_t {
        let full =
            gpu.gpu_time_ms_n(&s.mid_steps_fast(&gpu, (0, &g.ins[0].1), (1, &g.ins[1].1), (0, &g.outs[0].1)), 30);
        (full - mid).max(0.0)
    } else {
        0.0
    };
    println!("texbench {}x{} internal {}x{} fast={} static={} ({}): pair {:.3} ms, generated frame {:.3} ms | 144 Hz from 30 fps: {:.0} ms of GPU per second | tensors {:.0} MB",
             w, h, o.iw, o.ih, s.is_fast(), o.keep_static, gpu.name, pair, mid, 30.0 * (pair + half) + 144.0 * mid, tensors_mb);
    println!(
        "  once a pair {:.3} ms (pair stage + t-network {:.3}); a source frame at x2 {:.3} ms",
        pair + half,
        half,
        pair + half + mid
    );
    if cmd.json {
        let class =
            format!("{}-{}", if gpu.coop { "tc" } else { "portable" }, if gpu.f32_mode { "f32" } else { "f16" });
        let backend = format!("{:?}", gpu.adapter.get_info().backend).to_lowercase();
        println!(
            "{}",
            serde_json::json!({ "gpu": gpu.name, "backend": backend, "compiler": gpu.shader_compiler, "class": class, "w": w, "h": h, "iw": o.iw, "ih": o.ih,
                                            "fast": s.is_fast(), "linear": o.linear_t, "static": o.keep_static, "pair_ms": (pair * 1e4).round() / 1e4,
                                            "mid_ms": (mid * 1e4).round() / 1e4, "t_net_ms": (half * 1e4).round() / 1e4, "tensors_mb": (tensors_mb * 10.0).round() / 10.0 })
        );
    }
    Ok(())
}
