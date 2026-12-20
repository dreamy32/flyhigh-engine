// after a deliberate plan change: `FH_UPDATE_GOLDENS=1 cargo test --release --test golden_plans -- --ignored`
use flyhigh_engine::api::{default_internal, Engine};
use flyhigh_engine::gen_tex::{GenTex, TexMode, TexOptions};
use flyhigh_engine::{plan_dump, EngineOptions, NetOpts, PlanSession, Precision, SessionExt};
use std::path::PathBuf;

struct Cfg {
    name: &'static str,
    w: u32,
    h: u32,
    k: u32,
    internal: Option<(u32, u32)>,
    repair: u32,
    keep_static: bool,
    fast: bool,
    linear: bool,
    /// static protection on 2 x 2 cells
    cell2: bool,
    /// the model's directory under `models/` ("" = FlyHighFG)
    model: &'static str,
    /// the realtime defaults for games: FH_V1, FH_Pin and FH_Contrail with its mouse gate
    game: bool,
    /// precise motion with this many refinements on the lifted level (0 = off)
    precise: u32,
}
const RT: Cfg = Cfg {
    name: "",
    w: 1280,
    h: 720,
    k: 1,
    internal: None,
    repair: 1,
    keep_static: false,
    fast: false,
    linear: false,
    cell2: false,
    model: "",
    game: false,
    precise: 0,
};
const GAME: Cfg = Cfg { repair: 0, keep_static: true, fast: true, linear: true, game: true, ..RT };
const CONFIGS: [Cfg; 14] = [
    Cfg { name: "rt-720p-default", ..RT },
    Cfg { name: "rt-720p-repair0", repair: 0, ..RT },
    Cfg { name: "rt-720p-repair2", repair: 2, ..RT },
    Cfg { name: "rt-720p-static", keep_static: true, ..RT },
    Cfg { name: "rt-720p-fast-static", keep_static: true, fast: true, ..RT },
    Cfg { name: "rt-720p-full-fast-linear", internal: Some((1280, 720)), fast: true, linear: true, ..RT },
    Cfg { name: "rt-1080p-fast-linear-static", w: 1920, h: 1080, keep_static: true, fast: true, linear: true, ..RT },
    Cfg { name: "rt-480p-k2", w: 856, h: 480, k: 2, ..RT },
    Cfg {
        name: "rt-1080p-fast-linear-static-cell2",
        w: 1920,
        h: 1080,
        keep_static: true,
        fast: true,
        linear: true,
        cell2: true,
        ..RT
    },
    // repair off (the default): the fast path downscales the sources straight to the encoder's quarter
    Cfg {
        name: "rt-1080p-fast-linear-static-repair0",
        w: 1920,
        h: 1080,
        repair: 0,
        keep_static: true,
        fast: true,
        linear: true,
        ..RT
    },
    // FlyHighFG2: global matching, the four-class render, FH_Contrail's learned bend, FH_V1's pick and FH_Pin
    Cfg {
        name: "fg2-1080p-precise-game",
        w: 1920,
        h: 1080,
        internal: Some((1408, 800)),
        model: "flyhighfg2",
        precise: 2,
        ..GAME
    },
    Cfg { name: "fg2-720p-game", model: "flyhighfg2", ..GAME },
    // FlyHighFG2s: the computed bend
    Cfg { name: "fg2s-1080p-game", w: 1920, h: 1080, model: "flyhighfg2s", ..GAME },
    Cfg { name: "fg2s-720p-exact", repair: 0, model: "flyhighfg2s", ..RT },
];

fn model_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models")
}
fn golden_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("golden")
}

fn dump_ext(e: &Engine, c: &Cfg) -> String {
    let (iw, ih) = c.internal.unwrap_or_else(|| default_internal(c.w, c.h));
    let mut net = NetOpts::new(&e.blob);
    net.repair = c.repair;
    net.keep_static = c.keep_static;
    net.fast_render = c.fast;
    net.static_half = c.cell2;
    // the plans with FH_Anchor's hold, which no default asks for
    net.anchor_hold = true;
    if c.game {
        (net.decisive, net.coherent, net.pin, net.contrail, net.contrail_gate) = (true, true, true, true, true);
    }
    if c.precise > 0 {
        (net.cascade, net.cascade_iters) = flyhigh_engine::options::cascade_for(true, c.precise);
    }
    let mut s = SessionExt::new(&e.gpu, &e.blob, &e.ops, c.w, c.h, c.k, iw, ih, None, &net);
    s.add_input(&e.gpu);
    s.add_input(&e.gpu);
    s.add_output(&e.gpu);
    let (a, b, o) = ((0, &s.ins[0].1), (1, &s.ins[1].1), (0, &s.outs[0].1));
    let pair = s.pair_steps(&e.gpu, 0, 1);
    let carried = if s.carries() {
        format!("# pair, frame A carried over\n{}", plan_dump(&s.pair_steps_from(&e.gpu, a, b, true)))
    } else {
        String::new()
    };
    let mid = if !s.is_fast() {
        s.mid_steps(&e.gpu, 0, o.1)
    } else if c.linear {
        vec![s.render_tex_step(&e.gpu, a, b, o, Some(0.25))]
    } else {
        s.mid_steps_fast(&e.gpu, a, b, o)
    };
    let mid = plan_dump(&mid);
    // with linear_t the t-dependent network runs once a pair; the game configs show it
    let network = if c.game && c.linear {
        format!("# t-dependent network and a frame at t = 0.5\n{}", plan_dump(&s.mid_steps_fast(&e.gpu, a, b, o)))
    } else {
        String::new()
    };
    let model = if c.model.is_empty() { String::new() } else { format!(" model={}", c.model) };
    let extra = format!("{model}{}{}", if c.game { " game" } else { "" }, if c.precise > 0 { " precise" } else { "" });
    format!(
        "# {} {}x{} k={} internal={}x{} repair={} static={} fast={} linear={}{}{extra}\n# pair\n{}{}# mid\n{}{network}",
        c.name,
        c.w,
        c.h,
        c.k,
        iw,
        ih,
        c.repair,
        c.keep_static,
        c.fast,
        c.linear,
        if c.cell2 { " cell=2" } else { "" },
        plan_dump(&pair),
        carried,
        mid
    )
}

fn dump_video(e: &Engine) -> String {
    let mut o = TexOptions::new(1280, 720);
    o.mode = TexMode::Video;
    o.cadence = true;
    o.keep_static = false;
    let g = GenTex::new(&e.gpu, &e.blob, &e.ops, o, None).expect("video session");
    let d = |s: &SessionExt| format!("# pair\n{}# mid\n{}", plan_dump(&s.plan_pair), plan_dump(&s.plan_mid));
    assert_eq!(g.sess.len(), 3);
    assert!(d(&g.sess[1]) == d(&g.sess[0]) && d(&g.sess[2]) == d(&g.sess[0]), "the three video sessions differ");
    format!("# video-720p-cadence 1280x720 k=1 repair>=1 cadence\n{}", d(&g.sess[0]))
}

fn dump_cpu(e: &Engine) -> String {
    let s = PlanSession::new(&e.gpu, &e.blob, &e.ops, 256, 192, 1, 0.5);
    format!("# cpu-256x192 k=1 t=0.5\n{}", plan_dump(&s.plan))
}

fn check(name: &str, class: &str, actual: &str) {
    let path = golden_dir().join(format!("{name}.{class}.txt"));
    if std::env::var_os("FH_UPDATE_GOLDENS").is_some() {
        std::fs::create_dir_all(golden_dir()).unwrap();
        std::fs::write(&path, actual).unwrap();
        eprintln!("wrote {}", path.display());
        return;
    }
    let Ok(expected) = std::fs::read_to_string(&path) else {
        // every device can build the portable f32 plans, so that golden has to exist
        assert!(class != "portable-f32", "missing golden {}", path.display());
        eprintln!("no golden {} for this device class, skipped", path.display());
        return;
    };
    if expected.replace("\r\n", "\n") == actual {
        eprintln!("{name}.{class}: {} lines, identical", actual.lines().count());
        return;
    }
    let out = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target").join("golden-actual");
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join(format!("{name}.{class}.txt")), actual).unwrap();
    let (el, al): (Vec<&str>, Vec<&str>) = (expected.lines().collect(), actual.lines().collect());
    let i = el.iter().zip(&al).position(|(x, y)| x != y).unwrap_or(el.len().min(al.len()));
    panic!("golden plan {name}.{class} differs at line {} ({} vs {} lines):\n  expected: {}\n  actual:   {}\n(actual written to {})",
           i + 1, el.len(), al.len(), el.get(i).unwrap_or(&"<end>"), al.get(i).unwrap_or(&"<end>"), out.display());
}

#[test]
#[ignore]
fn plans_match_their_goldens() {
    // developer switches in the caller's environment change the plans (FH_KSPLIT, FH_NO_POOL, FH_CASCADE, ...)
    for (k, _) in std::env::vars_os().collect::<Vec<_>>() {
        if k.to_str().is_some_and(|k| k.starts_with("FH_") && k != "FH_UPDATE_GOLDENS") {
            std::env::remove_var(k);
        }
    }
    let mut seen = Vec::new();
    // a device without shader-f16 or tensor cores yields fewer classes (duplicates are skipped)
    for (tensor_cores, precision) in [(false, Precision::F32), (false, Precision::F16), (true, Precision::Auto)] {
        let opts =
            EngineOptions { tensor_cores, precision, autotune: false, tune_cache: None, ..EngineOptions::default() };
        let e = match Engine::load_with(&model_dir(), &opts) {
            Ok(e) => e,
            Err(e) if format!("{e:#}").contains("shader-f16") || format!("{e:#}").contains("adapter") => {
                eprintln!("skipped a class: {e:#}");
                continue;
            }
            Err(e) => panic!("engine: {e:#}"),
        };
        let class =
            format!("{}-{}", if e.gpu.coop { "tc" } else { "portable" }, if e.gpu.f32_mode { "f32" } else { "f16" });
        if seen.contains(&class) {
            continue;
        }
        eprintln!("class {class} on {}", e.gpu.name);
        for c in CONFIGS.iter().filter(|c| c.model.is_empty()) {
            check(c.name, &class, &dump_ext(&e, c));
        }
        for model in ["flyhighfg2", "flyhighfg2s"] {
            let e = Engine::load_with(&model_dir().join(model), &opts).expect(model);
            for c in CONFIGS.iter().filter(|c| c.model == model) {
                check(c.name, &class, &dump_ext(&e, c));
            }
        }
        check("video-720p-cadence", &class, &dump_video(&e));
        check("cpu-256x192", &class, &dump_cpu(&e));
        seen.push(class);
    }
    assert!(!seen.is_empty(), "no device class could be built");
    if std::env::var_os("FH_UPDATE_GOLDENS").is_some() {
        let left: Vec<_> = ["tc-f16", "portable-f16"].into_iter().filter(|c| !seen.iter().any(|s| s == c)).collect();
        assert!(left.is_empty(), "this device builds no {left:?} plans: their goldens are as they were");
    }
}
