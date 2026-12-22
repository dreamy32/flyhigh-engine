use anyhow::Result;
use flyhigh_engine::*;

// fused4 ablation mode bits: 1 skip A gather, 2 skip B staging, 4 skip MMA
fn fused_bench(gpu: &Gpu) {
    let (cin, cout, h, w) = (235u32, 80u32, 92u32, 160u32);
    let xin: Vec<f32> = (0..(cin * h * w)).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
    let x = Tensor { buf: gpu.buf(&xin), c: cin, h, w, c0: 0, scale: 1.0 };
    let wf: Vec<f32> = (0..(cout * cin * 9)).map(|i| (((i * 104729) % 1000) as f32 / 1000.0 - 0.5) * 0.05).collect();
    let bias = gpu.buf(&vec![0.01f32; cout as usize]);
    let slope = gpu.buf(&vec![0.2f32; cout as usize]);
    let (bb, kp, np) = gpu.buildb(&wf, cin, cout);
    let (bb4, kp4, np4, cinp) = gpu.buildb_tap(&wf, cin, cout);
    let rep = |st: &Step, n: usize| -> Vec<Step> {
        (0..n)
            .map(|_| match st {
                Step::Compute { .. } => flyhigh_engine::clone_step(st),
                Step::Copy { .. } => unreachable!(),
            })
            .collect()
    };
    const N: usize = 40;
    let tc = ConvArgs { x: &x, weights: &bb, bias: &bias, slope: &slope, cin, cout, kp, np, cinp: 0, stride: 1 };
    let (o_ref, s_ref) = gpu.conv_tc(&tc);
    let t_ref = gpu.gpu_time_ms(&rep(&s_ref[0], N)) / N as f64;
    println!(
        "\n-- fused kernel microbench: fine.r1 shape cin {} -> {} @ {}x{} (per conv, best of 60 x {}) --",
        cin, cout, w, h, N
    );
    println!("  {:<24} {:.3} ms", "fused (16-px tile)", t_ref);
    gpu.replay(&s_ref);
    gpu.wait();
    let r = gpu.readback(&o_ref.buf, o_ref.n());
    {
        let direct =
            ConvArgs { x: &x, weights: &bb4, bias: &bias, slope: &slope, cin, cout, kp: kp4, np: np4, cinp, stride: 1 };
        let (o_d, s_d) = gpu.conv_direct(&direct);
        let plan_d: Vec<Step> = (0..N)
            .flat_map(|_| {
                s_d.iter().map(|st| match st {
                    Step::Compute { .. } => flyhigh_engine::clone_step(st),
                    Step::Copy { .. } => unreachable!(),
                })
            })
            .collect();
        let t_d = gpu.gpu_time_ms(&plan_d) / N as f64;
        let t_prep = gpu.gpu_time_ms(&rep(&s_d[0], N)) / N as f64;
        gpu.replay(&s_d);
        gpu.wait();
        let gd = gpu.readback(&o_d.buf, o_d.n());
        let maxd_d = r.iter().zip(&gd).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!(
            "  {:<24} {:.3} ms   max|d| vs fused = {:.2e}   (of which xshift3 prep {:.3} ms)",
            "fdirect (no gather)", t_d, maxd_d, t_prep
        );
    }
    for (mode, label) in [
        (0u32, "fused4 full"),
        (1, "fused4 no-gather"),
        (2, "fused4 no-Bstage"),
        (4, "fused4 no-MMA"),
        (3, "fused4 MMA only"),
        (7, "fused4 empty loop"),
    ] {
        let tc4 =
            ConvArgs { x: &x, weights: &bb4, bias: &bias, slope: &slope, cin, cout, kp: kp4, np: np4, cinp, stride: 1 };
        let (o, s) = gpu.conv_tc4(&tc4, mode);
        let t = gpu.gpu_time_ms(&rep(&s[0], N)) / N as f64;
        let mut extra = String::new();
        if mode == 0 {
            gpu.replay(&s);
            gpu.wait();
            let g = gpu.readback(&o.buf, o.n());
            let maxd = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            extra = format!("   max|d| vs fused = {:.2e}", maxd);
        }
        println!("  {:<24} {:.3} ms{}", label, t, extra);
    }
}

fn tiled_bench(gpu: &Gpu) {
    let rep = |st: &Step, n: usize| -> Vec<Step> {
        (0..n)
            .map(|_| match st {
                Step::Compute { .. } => flyhigh_engine::clone_step(st),
                Step::Copy { .. } => unreachable!(),
            })
            .collect()
    };
    println!("\n-- portable conv microbench: naive vs tiled (GPU time per conv, best of 60 x N) --");
    for (cin, cout, h, w, stride, label) in [
        (3u32, 60u32, 736u32, 1280u32, 1u32, "enc0 3->60 @1280x736 s1"),
        (60, 120, 736, 1280, 2, "enc1 60->120 @1280x736 s2"),
        (235, 80, 92, 160, 1, "fine.r1 235->80 @160x92 s1"),
        (80, 24, 92, 160, 1, "head 80->24 @160x92 s1"),
    ] {
        let xin: Vec<f32> = (0..(cin * h * w)).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
        let x = Tensor { buf: gpu.buf(&xin), c: cin, h, w, c0: 0, scale: 1.0 };
        let wf: Vec<f32> =
            (0..(cout * cin * 9)).map(|i| (((i * 104729) % 1000) as f32 / 1000.0 - 0.5) * 0.05).collect();
        let wt = gpu.buf(&wf);
        let bias = gpu.buf(&vec![0.01f32; cout as usize]);
        let slope = gpu.buf(&vec![0.2f32; cout as usize]);
        let (bb, kp, np) = gpu.buildb(&wf, cin, cout);
        let n = if cin * cout * h * w > 100_000_000 { 4 } else { 20 };
        let naive =
            ConvArgs { x: &x, weights: &wt, bias: &bias, slope: &slope, cin, cout, kp: 0, np: 0, cinp: 0, stride };
        let (o_n, s_n) = gpu.conv(&naive, 1);
        let t_n = gpu.gpu_time_ms(&rep(&s_n[0], n)) / n as f64;
        let tiled = ConvArgs { x: &x, weights: &bb, bias: &bias, slope: &slope, cin, cout, kp, np, cinp: 0, stride };
        let (o_t, s_t) = gpu.conv_tiled(&tiled); // 1 step, or 2 with split-K
        let plan_t: Vec<Step> = (0..n).flat_map(|_| s_t.iter().flat_map(|st| rep(st, 1))).collect();
        let t_t = gpu.gpu_time_ms(&plan_t) / n as f64;
        gpu.replay(&s_n);
        gpu.replay(&s_t);
        gpu.wait();
        let (rn, rt) = (gpu.readback(&o_n.buf, o_n.n()), gpu.readback(&o_t.buf, o_t.n()));
        let maxd = rn.iter().zip(&rt).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let gflop = 2.0 * (cout as f64) * (cin as f64) * 9.0 * (o_t.h as f64) * (o_t.w as f64) / 1e9;
        println!(
            "  {:<30} naive {:>8.3} ms | tiled {:>7.3} ms ({:>5.1}x, {:>6.1} GFLOP/s, {} step(s)) | max|d| {:.2e}",
            label,
            t_n,
            t_t,
            t_n / t_t,
            gflop / (t_t / 1e3),
            s_t.len(),
            maxd
        );
    }
}

fn width_sweep(gpu: &Gpu) {
    let rep = |steps: &[Step], n: usize| -> Vec<Step> {
        (0..n).flat_map(|_| steps.iter().map(flyhigh_engine::clone_step)).collect()
    };
    println!(
        "
-- width sweep: one 3x3 conv cin = cout = width, best kernel, GPU ms per conv --"
    );
    println!("  {:<12} {:>8} {:>8} {:>8} {:>8} {:>8}", "size", 32, 48, 64, 96, 128);
    for (w, h) in [(88u32, 50u32), (176, 100), (352, 200)] {
        let mut line = format!("  {:<12}", format!("{w}x{h}"));
        for c in [32u32, 48, 64, 96, 128] {
            let (cin, cout) = (c, c);
            let xin: Vec<f32> = (0..(cin * h * w)).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
            let x = Tensor { buf: gpu.buf(&xin), c: cin, h, w, c0: 0, scale: 1.0 };
            let wf: Vec<f32> =
                (0..(cout * cin * 9)).map(|i| (((i * 104729) % 1000) as f32 / 1000.0 - 0.5) * 0.05).collect();
            let bias = gpu.buf(&vec![0.01f32; cout as usize]);
            let slope = gpu.buf(&vec![0.2f32; cout as usize]);
            const N: usize = 40;
            let mut best = f64::INFINITY;
            if gpu.coop {
                let (bb, kp, np) = gpu.buildb(&wf, cin, cout);
                let a =
                    ConvArgs { x: &x, weights: &bb, bias: &bias, slope: &slope, cin, cout, kp, np, cinp: 0, stride: 1 };
                let (_, s) = gpu.conv_tc(&a);
                best = best.min(gpu.gpu_time_ms(&rep(&s, N)) / N as f64);
                let (bb4, kp4, np4, cinp) = gpu.buildb_tap(&wf, cin, cout);
                let a4 = ConvArgs {
                    x: &x,
                    weights: &bb4,
                    bias: &bias,
                    slope: &slope,
                    cin,
                    cout,
                    kp: kp4,
                    np: np4,
                    cinp,
                    stride: 1,
                };
                let (_, s) = gpu.conv_direct(&a4);
                best = best.min(gpu.gpu_time_ms(&rep(&s, N)) / N as f64);
                let (_, s) = gpu.conv_tc4(&a4, 0);
                best = best.min(gpu.gpu_time_ms(&rep(&s, N)) / N as f64);
            } else {
                let (bb, kp, np) = gpu.buildb(&wf, cin, cout);
                let a =
                    ConvArgs { x: &x, weights: &bb, bias: &bias, slope: &slope, cin, cout, kp, np, cinp: 0, stride: 1 };
                let (_, s) = gpu.conv_tiled(&a);
                best = best.min(gpu.gpu_time_ms(&rep(&s, N)) / N as f64);
            }
            line += &format!(" {:>8.4}", best);
        }
        println!("{line}");
    }
}

// the patch kernels (TiledOpts variant 5: 16x4 outputs, 16x8 at cout <= 32; 6: 8x8) against the row-strip tiled kernel
// of the same tile, on the portable convs of FlyHighFG2 / FG2s: GPU ms per conv, and how many output values differ
fn patch_bench(gpu: &Gpu) {
    let rep = |steps: &[Step], n: usize| -> Vec<Step> {
        (0..n).flat_map(|_| steps.iter().map(flyhigh_engine::clone_step)).collect()
    };
    let bits = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    println!("\n-- patch microbench: row strip (tiled) vs output patch, GPU ms per conv, best of 60 x N --");
    println!(
        "  {:<26} {:>5} {:>8} {:>8} {:>8} {:>7}  same bits",
        "conv", "split", "tiled", "patch", "patch8", "best/t"
    );
    for (cin, cout, h, w, stride, zero) in [
        (163u32, 64u32, 132u32, 240u32, 1u32, (0u32, 0u32)),
        (64, 64, 132, 240, 1, (0, 0)),
        (163, 64, 66, 120, 1, (0, 0)),
        (163, 64, 66, 120, 1, (99, 163)),
        (64, 64, 66, 120, 1, (0, 0)),
        (96, 96, 33, 60, 1, (0, 0)),
        (32, 64, 66, 120, 2, (0, 0)),
        (72, 32, 132, 240, 1, (0, 0)),
        (32, 32, 132, 240, 1, (0, 0)),
        (64, 32, 132, 240, 1, (0, 0)),
        (32, 32, 66, 120, 1, (0, 0)),
        (3, 32, 264, 480, 2, (0, 0)),
        (64, 7, 132, 240, 1, (0, 0)),
    ] {
        let xin: Vec<f32> = (0..(cin * h * w)).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
        let x = Tensor { buf: gpu.buf(&xin), c: cin, h, w, c0: 0, scale: 1.0 };
        let wf: Vec<f32> =
            (0..(cout * cin * 9)).map(|i| (((i * 104729) % 1000) as f32 / 1000.0 - 0.5) * 0.05).collect();
        let bias = gpu.buf(&vec![0.01f32; cout as usize]);
        let slope = gpu.buf(&vec![0.2f32; cout as usize]);
        let (bb, kp, np) = gpu.buildb(&wf, cin, cout);
        let a = ConvArgs { x: &x, weights: &bb, bias: &bias, slope: &slope, cin, cout, kp, np, cinp: 0, stride };
        const N: usize = 20;
        for ks in [0u32, 1] {
            let run = |variant: u8| -> (f64, Vec<f32>) {
                let (o, s) = gpu.conv_tiled_with(&a, TiledOpts { variant, ks, zero, ..Default::default() }, None);
                let t = gpu.gpu_time_ms(&rep(&s, N)) / N as f64;
                gpu.replay(&s);
                gpu.wait();
                (t, gpu.readback(&o.buf, o.n()))
            };
            let (t0, r0) = run(0);
            let (t5, r5) = run(5);
            let (t6, d6) = if cout > 32 {
                let (t, r) = run(6);
                (t, bits(&r0, &r))
            } else {
                (f64::NAN, 0)
            };
            let d5 = bits(&r0, &r5);
            println!(
                "  {:<26} {:>5} {:>8.4} {:>8.4} {:>8.4} {:>+6.1}%  {}",
                format!("{cin}->{cout} @{w}x{h} s{stride}{}", if zero.1 > 0 { " z" } else { "" }),
                if ks == 0 { "heur".to_string() } else { format!("k{ks}") },
                t0,
                t5,
                t6,
                100.0 * (t5.min(if t6.is_nan() { f64::INFINITY } else { t6 }) / t0 - 1.0),
                if d5 == 0 && d6 == 0 { "yes".to_string() } else { format!("NO ({d5}, {d6} values differ)") }
            );
        }
    }
}

// the staged tensor-core conv (`conv_staged_mx` / `conv_staged_mw`) against the other kernels of the class on convs of
// FlyHighFG2: GPU ms per conv, how far its output is from the reference conv, and its ablations (mode bits: 1 skip the
// patch copy, 2 A and B from one fixed place, 4 skip the multiplies)
fn staged_bench(gpu: &Gpu) {
    println!("\n-- staged microbench: tensor-core convs at stride 1, GPU ms per conv, best of 60 x N --");
    println!(
        "  {:<20} {:>8} {:>8} {:>8} {:>8} {:>9} | {:>8} {:>8} {:>8}",
        "conv", "tc", "direct", "wino", "staged", "max|d|", "no copy", "fixed AB", "no mul"
    );
    for (cin, cout, h, w) in [
        (64u32, 64u32, 132u32, 240u32),
        (163, 64, 132, 240),
        (64, 64, 66, 120),
        (163, 64, 60, 108),
        (163, 64, 62, 108),
        (64, 64, 50, 88),
    ] {
        let xin: Vec<f32> = (0..(cin * h * w)).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
        let x = Tensor { buf: gpu.buf(&xin), c: cin, h, w, c0: 0, scale: 1.0 };
        let wf: Vec<f32> =
            (0..(cout * cin * 9)).map(|i| (((i * 104729) % 1000) as f32 / 1000.0 - 0.5) * 0.05).collect();
        let raw = gpu.buf(&wf);
        let bias = gpu.buf(&vec![0.01f32; cout as usize]);
        let slope = gpu.buf(&vec![0.2f32; cout as usize]);
        let (bb, kp, np) = gpu.buildb(&wf, cin, cout);
        let a = ConvArgs { x: &x, weights: &bb, bias: &bias, slope: &slope, cin, cout, kp, np, cinp: 0, stride: 1 };
        let (bt, kp, np, cinp) = gpu.buildb_tap(&wf, cin, cout);
        let tap = ConvArgs { weights: &bt, kp, np, cinp, ..a };
        let (u, cinp, np) = gpu.buildu_wino(&wf, cin, cout);
        let wino = ConvArgs { weights: &u, kp: 0, np, cinp, ..a };
        const N: usize = 20;
        let ms = |steps: &[Step]| {
            let plan: Vec<Step> = (0..N).flat_map(|_| steps.iter().map(flyhigh_engine::clone_step)).collect();
            gpu.gpu_time_ms(&plan) / N as f64
        };
        let read = |(o, s): &OpOutput| {
            gpu.replay(s);
            gpu.wait();
            gpu.readback(&o.buf, o.n())
        };
        let staged = gpu.conv_staged(&tap, 0);
        let want = read(&gpu.conv(&ConvArgs { weights: &raw, ..a }, 1));
        let maxd = read(&staged).iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!(
            "  {:<20} {:>8.4} {:>8.4} {:>8.4} {:>8.4} {:>9.1e} | {:>8.4} {:>8.4} {:>8.4}",
            format!("{cin}->{cout} @{w}x{h}"),
            ms(&gpu.conv_tc(&a).1),
            if w % 16 == 0 { ms(&gpu.conv_direct(&tap).1) } else { f64::NAN },
            ms(&gpu.conv_wino(&wino, false, (0, 0), None).1),
            ms(&staged.1),
            maxd,
            ms(&gpu.conv_staged(&tap, 1).1),
            ms(&gpu.conv_staged(&tap, 2).1),
            ms(&gpu.conv_staged(&tap, 4).1),
        );
    }
}

pub fn run() -> Result<()> {
    let gpu = Gpu::new()?;
    if gpu.coop && std::env::var_os("FH_STAGED").is_some() {
        staged_bench(&gpu);
        return Ok(());
    }
    if std::env::var_os("FH_PATCH").is_some() {
        patch_bench(&gpu);
        return Ok(());
    }
    if std::env::var_os("FH_WIDTHS").is_some() {
        width_sweep(&gpu);
        return Ok(());
    }
    if gpu.coop {
        fused_bench(&gpu);
    } else {
        tiled_bench(&gpu);
    }
    Ok(())
}
