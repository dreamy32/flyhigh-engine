// The Core and the Stream over C; the tests that need a GPU are ignored by default.
use flyhigh::{
    fh_engine_create, fh_engine_destroy, fh_engine_info, fh_engine_options_default, fh_generator_create,
    fh_generator_destroy, fh_generator_pop, fh_generator_push, fh_model_destroy, fh_model_from_bytes, fh_model_info,
    fh_model_load, fh_options_init, fh_session_add_input, fh_session_add_output, fh_session_create, fh_session_destroy,
    fh_session_mid, fh_session_options_default, fh_session_pair, fh_session_read_rgba, fh_session_report_json,
    fh_session_write_rgba, fh_stream_add_output, fh_stream_classify, fh_stream_create, fh_stream_destroy,
    fh_stream_generate, fh_stream_next_input, fh_stream_options_default, fh_stream_push, fh_stream_push_idle,
    fh_stream_read_rgba, fh_stream_remove_input, fh_stream_remove_output, fh_stream_set_warp_options,
    fh_stream_write_rgba, fh_warp_options_init, FhClassification, FhOptions, FhPush, FhSessionOptions, FhStreamOptions,
    FhWarpOptions,
};
use flyhigh_engine::stream::{HeldFrames, Mode, SceneCut, StreamOptions};
use flyhigh_engine::{Blend, Contrail, Internal, PreciseMotion, RenderSampling, SessionOptions, StaticProtection};
use std::ffi::{c_char, CStr, CString};

const W: u32 = 256;
const H: u32 = 192;

fn last_error() -> String {
    unsafe { CStr::from_ptr(flyhigh::fh_last_error()) }.to_string_lossy().to_string()
}

#[test]
fn session_options_round_trip_through_the_c_struct() {
    let d = fh_session_options_default(1920, 1080);
    assert_eq!((d.width, d.height, d.internal_w, d.internal_h, d.k, d.repair, d.render), (1920, 1080, 0, 0, 0, 0, 0));
    assert_eq!(unsafe { d.to_rust() }.unwrap(), SessionOptions::new(1920, 1080));
    for o in [
        SessionOptions { internal: Internal::Frame, k: 2, ..SessionOptions::new(640, 480) },
        SessionOptions {
            internal: Internal::Size(428, 240),
            render: RenderSampling::Bicubic,
            ..SessionOptions::new(1280, 720)
        },
        SessionOptions {
            static_protection: Some(StaticProtection { frames: 12, tolerance: 6, cell: 2 }),
            fast_render: true,
            linear_t: true,
            keep_maps: true,
            ..SessionOptions::new(1920, 1080)
        },
        SessionOptions {
            protection_mask: true,
            nearest_source: true,
            precise_motion: PreciseMotion::On,
            ..SessionOptions::new(2560, 1440)
        },
        SessionOptions {
            precise_motion: PreciseMotion::Auto,
            precise_budget_ms: 2.5,
            precise_iterations: 2,
            refine: false,
            ..SessionOptions::new(1920, 1080)
        },
        SessionOptions { blend: Blend::Soft, pin: false, contrail: Contrail::Off, ..SessionOptions::new(1920, 1080) },
        SessionOptions { blend: Blend::Decisive, contrail: Contrail::On, ..SessionOptions::new(1280, 720) },
    ] {
        assert_eq!(unsafe { FhSessionOptions::from_rust(&o).to_rust() }.unwrap(), o);
    }
    let bad = FhSessionOptions { k: 7, ..fh_session_options_default(W, H) };
    assert!(unsafe { bad.to_rust() }.unwrap_err().contains("k"));
}

#[test]
fn stream_options_round_trip_through_the_c_struct() {
    let d = fh_stream_options_default();
    assert_eq!((d.mode, d.cadence, d.held_frames, d.inputs, d.outputs), (0, 0, 0, 4, 4));
    assert!((d.scene_cut - 0.06).abs() < 1e-6);
    assert_eq!(d.to_rust().unwrap(), StreamOptions::default());
    let o = StreamOptions {
        mode: Mode::Video,
        cadence: true,
        scene_cut: None,
        held_frames: Some(HeldFrames::default()),
        inputs: 6,
        outputs: 3,
    };
    assert_eq!(FhStreamOptions::from_rust(&o).to_rust().unwrap(), o);
    let custom = StreamOptions { scene_cut: Some(SceneCut { threshold: 0.2 }), ..StreamOptions::default() };
    let back = FhStreamOptions::from_rust(&custom).to_rust().unwrap();
    assert!((back.scene_cut.unwrap().threshold - 0.2).abs() < 1e-6);
    assert!(FhStreamOptions { mode: 5, ..fh_stream_options_default() }.to_rust().is_err());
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

fn assert_inbetween(got: &[u8]) {
    let (f0, f1, mid) = (frame(0.0), frame(8.0), frame(4.0));
    let (to_mid, to_f0, to_f1) = (mae(got, &mid), mae(got, &f0), mae(got, &f1));
    eprintln!("MAE to the true middle {to_mid:.2}, to f0 {to_f0:.2}, to f1 {to_f1:.2}");
    assert!(to_mid < to_f0 && to_mid < to_f1 && to_mid < 6.0, "the in-between lies between its neighbours");
}

#[test]
#[ignore]
fn a_c_host_generates_an_inbetween_through_the_core_and_the_stream() {
    let o = fh_engine_options_default();
    let e = unsafe { fh_engine_create(&o) };
    if e.is_null() {
        eprintln!("skipped: {}", last_error());
        return;
    }
    let dir = CString::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models")).unwrap();
    let m = unsafe { fh_model_load(dir.as_ptr()) };
    assert!(!m.is_null(), "{}", last_error());
    let mut json = vec![0u8; 4096];
    let n = unsafe { fh_engine_info(e, json.as_mut_ptr() as *mut c_char, json.len()) };
    assert!(n > 0, "{}", last_error());
    eprintln!("{}", std::str::from_utf8(&json[..n as usize]).unwrap());
    let n = unsafe { fh_model_info(m, json.as_mut_ptr() as *mut c_char, json.len()) };
    assert!(n > 0 && std::str::from_utf8(&json[..n as usize]).unwrap().contains("\"graph_ops\""));

    let so = fh_session_options_default(W, H);
    let s = unsafe { fh_session_create(e, m, &so) };
    assert!(!s.is_null(), "{}", last_error());
    let (a, b, out) = unsafe { (fh_session_add_input(s), fh_session_add_input(s), fh_session_add_output(s)) };
    assert_eq!((a, b, out), (0, 1, 0));
    let (f0, f1) = (frame(0.0), frame(8.0));
    assert_eq!(unsafe { fh_session_write_rgba(s, 0, f0.as_ptr(), f0.len()) }, 0);
    assert_eq!(unsafe { fh_session_write_rgba(s, 1, f1.as_ptr(), f1.len()) }, 0);
    assert_eq!(unsafe { fh_session_pair(s, 0, 1) }, 0, "{}", last_error());
    assert_eq!(unsafe { fh_session_mid(s, 0.5, 0) }, 0, "{}", last_error());
    let mut got = vec![0u8; (W * H * 4) as usize];
    let n = unsafe { fh_session_read_rgba(s, 0, got.as_mut_ptr(), got.len()) };
    assert_eq!(n as usize, got.len(), "{}", last_error());
    assert_inbetween(&got);
    assert!(unsafe { fh_session_mid(s, 0.5, 9) } < 0 && last_error().contains("bad output slot"));
    let n = unsafe { fh_session_report_json(s, json.as_mut_ptr() as *mut c_char, json.len()) };
    assert!(n > 0 && std::str::from_utf8(&json[..n as usize]).unwrap().contains("\"pair_steps\""));
    unsafe { fh_session_destroy(s) };

    let sto = fh_stream_options_default();
    let st = unsafe { fh_stream_create(e, m, &so, &sto) };
    assert!(!st.is_null(), "{}", last_error());
    let mut wo = unsafe { std::mem::zeroed::<FhWarpOptions>() };
    assert_eq!(unsafe { fh_warp_options_init(&mut wo, std::mem::size_of::<FhWarpOptions>()) }, 0);
    wo.reserved = 1;
    assert_eq!(unsafe { fh_stream_set_warp_options(st, e, &wo) }, -1);
    assert!(last_error().contains("reserved"), "{}", last_error());
    wo.reserved = 0;
    assert_eq!(unsafe { fh_stream_set_warp_options(st, e, &wo) }, 0, "{}", last_error());
    let s0 = unsafe { fh_stream_next_input(st, std::ptr::null(), 0) };
    assert_eq!(unsafe { fh_stream_write_rgba(st, e, s0 as u32, f0.as_ptr(), f0.len()) }, 0, "{}", last_error());
    let mut push = FhPush { ready: 0, base_slot: 0, stats_pending: 0, start_pts: 0.0, end_pts: 0.0 };
    assert_eq!(unsafe { fh_stream_push(st, e, s0 as u32, 0.0, &mut push) }, 0, "{}", last_error());
    assert_eq!(push.ready, 0, "one frame is no interval");
    let s1 = unsafe { fh_stream_next_input(st, &[s0 as u32] as *const u32, 1) };
    assert!(s1 >= 0 && s1 != s0);
    assert_eq!(unsafe { fh_stream_write_rgba(st, e, s1 as u32, f1.as_ptr(), f1.len()) }, 0);
    let mut c = FhClassification { kind: 9, mean: 0.0, max: 0.0, black: 0, motion: 0.0 };
    assert_eq!(unsafe { fh_stream_classify(st, e, s0 as u32, s1 as u32, &mut c) }, 1, "{}", last_error());
    assert!(c.mean > 0.08, "an 8 px shift of the soft pattern is over the cut threshold: {c:?}");
    assert_eq!(c.kind, 0, "and still motion: {c:?}");
    assert_eq!(unsafe { fh_stream_push(st, e, s1 as u32, 41.7, &mut push) }, 0, "{}", last_error());
    assert_eq!((push.ready, push.base_slot, push.start_pts, push.end_pts), (1, s0, 0.0, 41.7));
    assert_eq!(unsafe { fh_stream_generate(st, e, 0.0, 0) }, 0, "the source frame is enough at t 0");
    assert_eq!(unsafe { fh_stream_generate(st, e, 0.5, 0) }, 1, "{}", last_error());
    let n = unsafe { fh_stream_read_rgba(st, e, 0, got.as_mut_ptr(), got.len()) };
    assert_eq!(n as usize, got.len(), "{}", last_error());
    assert_inbetween(&got);
    let s2 = unsafe { fh_stream_next_input(st, &[s0 as u32, s1 as u32] as *const u32, 2) };
    assert!(s2 >= 0 && s2 != s0 && s2 != s1);
    let all = [0u32, 1, 2, 3];
    assert_eq!(unsafe { fh_stream_next_input(st, all.as_ptr(), all.len()) }, -1);
    assert!(last_error().contains("add inputs"), "{}", last_error());
    assert_eq!(unsafe { fh_stream_write_rgba(st, e, s2 as u32, f0.as_ptr(), f0.len()) }, 0);
    assert_eq!(unsafe { fh_stream_push_idle(st, e, s2 as u32, 83.4, &mut push) }, 0, "{}", last_error());
    assert_eq!(push.ready, 0);
    assert_eq!(unsafe { fh_stream_generate(st, e, 0.5, 0) }, 0, "{}", last_error());
    assert_eq!(unsafe { fh_stream_remove_input(st, e, s1 as u32) }, -1, "the stream still reads it");
    assert!(last_error().contains("still reads"), "{}", last_error());
    let spare = (0..4u32).find(|&i| ![s0, s1, s2].contains(&(i as i32))).unwrap();
    assert_eq!(unsafe { fh_stream_remove_input(st, e, spare) }, 0, "{}", last_error());
    assert_eq!(unsafe { fh_stream_write_rgba(st, e, spare, f0.as_ptr(), f0.len()) }, -1, "a removed slot is no slot");
    assert_eq!(unsafe { fh_stream_remove_output(st, e, 0) }, 0, "{}", last_error());
    assert_eq!(unsafe { fh_stream_read_rgba(st, e, 0, got.as_mut_ptr(), got.len()) }, -1);
    assert_eq!(unsafe { fh_stream_add_output(st, e) }, 0, "the next output takes the removed index");
    unsafe {
        fh_stream_destroy(st);
        fh_model_destroy(m);
        fh_engine_destroy(e);
    }
}

#[test]
#[ignore]
fn a_c_generator_takes_the_realtime_options_and_refuses_unknown_ones() {
    let e = unsafe { fh_engine_create(&fh_engine_options_default()) };
    if e.is_null() {
        eprintln!("skipped: {}", last_error());
        return;
    }
    let dir = CString::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/flyhighfg2s")).unwrap();
    let m = unsafe { fh_model_load(dir.as_ptr()) };
    assert!(!m.is_null(), "{}", last_error());
    let mut o = unsafe { std::mem::zeroed::<FhOptions>() };
    assert_eq!(unsafe { fh_options_init(&mut o, std::mem::size_of::<FhOptions>(), W, H) }, 0);
    assert_eq!((o.blend, o.skip_pin, o.contrail), (0, 0, 0));
    for (field, value, message) in [(0, 7, "unknown blend 7"), (2, 9, "unknown contrail 9")] {
        let mut bad = o;
        *[&mut bad.blend, &mut bad.skip_pin, &mut bad.contrail][field] = value;
        assert!(unsafe { fh_generator_create(e, m, &bad) }.is_null());
        assert!(last_error().contains(message), "{}", last_error());
    }
    let mut mids = Vec::new();
    for (blend, contrail) in [(0, 0), (2, 2)] {
        let o = FhOptions { blend, skip_pin: 1, contrail, fast_render: 1, ..o };
        let g = unsafe { fh_generator_create(e, m, &o) };
        assert!(!g.is_null(), "{}", last_error());
        let (f0, f1) = (frame(0.0), frame(8.0));
        assert_eq!(unsafe { fh_generator_push(g, f0.as_ptr(), f0.len(), 2) }, 1, "{}", last_error());
        let mut got = vec![0u8; (W * H * 4) as usize];
        let (mut phase, mut real) = (0f32, 0i32);
        assert_eq!(unsafe { fh_generator_pop(g, got.as_mut_ptr(), got.len(), &mut phase, &mut real) }, 1);
        assert_eq!(unsafe { fh_generator_push(g, f1.as_ptr(), f1.len(), 2) }, 2, "{}", last_error());
        assert_eq!(unsafe { fh_generator_pop(g, got.as_mut_ptr(), got.len(), &mut phase, &mut real) }, 1);
        assert_eq!((phase, real), (0.5, 0));
        assert_inbetween(&got);
        mids.push(got);
        unsafe { fh_generator_destroy(g) };
    }
    assert!(mae(&mids[0], &mids[1]) > 0.0, "soft blend without FH_Contrail is another render than the defaults");
    unsafe {
        fh_model_destroy(m);
        fh_engine_destroy(e);
    }
}

#[test]
fn a_malformed_model_is_an_error_message_over_c() {
    let graph = br#"{"ops": [{"op": "conv", "in": ["a"], "out": ["b"], "w": ["w0"]}]}"#;
    let manifest = br#"{"tensors": {"w0": {"shape": [2, "3"], "offset": 0}}}"#;
    let weights = [0u8; 64];
    let m = unsafe {
        fh_model_from_bytes(
            graph.as_ptr(),
            graph.len(),
            manifest.as_ptr(),
            manifest.len(),
            weights.as_ptr(),
            weights.len(),
        )
    };
    assert!(m.is_null());
    assert!(last_error().contains("tensor w0"), "{}", last_error());
}

#[test]
fn an_unknown_option_value_is_refused_not_replaced() {
    let o = flyhigh::FhEngineOptions { precision: 7, ..fh_engine_options_default() };
    assert!(unsafe { fh_engine_create(&o) }.is_null());
    assert!(last_error().contains("precision 7"), "{}", last_error());
}

#[test]
fn a_missing_model_directory_is_an_error() {
    let missing = CString::new("no such model directory").unwrap();
    assert!(unsafe { fh_model_load(missing.as_ptr()) }.is_null());
    assert!(!last_error().is_empty());
}

#[test]
fn a_panic_inside_a_call_becomes_an_error_not_an_abort() {
    let r = flyhigh::guard(-1, || -> i32 { panic!("boom") });
    assert_eq!(r, -1);
    assert!(last_error().contains("boom"), "{}", last_error());
}

#[test]
fn vulkan_interop_calls_check_their_arguments_over_c() {
    assert_eq!(flyhigh::fh_vk_row_pitch(1), 256);
    assert_eq!(flyhigh::fh_vk_row_pitch(1920), 7680);
    assert_eq!(flyhigh::fh_vk_row_pitch(1366), 5632);
    let memory = flyhigh::FhVkMemory { handle: 0, allocation_size: 0, memory_type_index: 0 };
    assert!(unsafe { flyhigh::fh_vk_buffer_import(std::ptr::null(), &memory, 1024) }.is_null());
    assert!(last_error().contains("null"), "{}", last_error());
    assert!(unsafe { flyhigh::fh_vk_semaphore_import(std::ptr::null(), 0, 1) }.is_null());
    assert_eq!(unsafe { flyhigh::fh_engine_vulkan_interop(std::ptr::null(), std::ptr::null_mut()) }, -1);
    assert_eq!(unsafe { flyhigh::fh_vk_signal(std::ptr::null(), std::ptr::null(), 1) }, -1);
    unsafe {
        flyhigh::fh_vk_buffer_destroy(std::ptr::null_mut());
        flyhigh::fh_vk_semaphore_destroy(std::ptr::null_mut());
    }
}
