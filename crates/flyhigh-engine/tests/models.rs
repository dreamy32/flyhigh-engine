use flyhigh_engine::Model;
use serde_json::{json, Value};
use std::path::PathBuf;

fn models_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models")
}

#[test]
fn catalogue_matches_the_shipped_manifests() {
    let cat: Value = serde_json::from_slice(&std::fs::read(models_dir().join("models.json")).unwrap()).unwrap();
    let models = cat["models"].as_array().unwrap();
    assert_eq!(models[0]["dir"], ".", "the default model first");
    assert_eq!(models.len(), 3, "FlyHighFG, FlyHighFG2 and FlyHighFG2s");
    for m in models {
        let dir = models_dir().join(m["dir"].as_str().unwrap());
        for f in m["files"].as_array().unwrap() {
            assert!(dir.join(f.as_str().unwrap()).exists(), "missing {}", f);
        }
        let man: Value = serde_json::from_slice(&std::fs::read(dir.join("flyhighfg.json")).unwrap()).unwrap();
        let meta = &man["meta"];
        assert_eq!(m["name"], meta["model"]);
        assert_eq!(m["train_step"], meta["train_step"]);
        assert_eq!(m["params"], meta["n_params"]);
        assert_eq!(m["k_range"], meta["K_range"]);
        assert_eq!(m["default_k"], meta["default_K"]);
        assert_eq!(m["render_sampling"], meta["render_sampling"]);
        assert_eq!(m["dtype"], meta["dtype"]);
        if let Err(e) = Model::from_dir(&dir) {
            panic!("{}: {e:#}", m["id"]);
        }
    }
}

fn load(graph: &Value, manifest: &Value, weights: Vec<u8>) -> Result<usize, String> {
    Model::from_bytes(graph.to_string().as_bytes(), manifest.to_string().as_bytes(), weights)
        .map(|m| m.info().tensors)
        .map_err(|e| e.to_string())
}

fn manifest(tensors: Value) -> Value {
    json!({ "meta": { "model": "t", "format_version": 1 }, "tensors": tensors })
}

#[test]
fn a_well_formed_model_loads_and_the_shipped_one_passes_the_same_checks() {
    let zeros = |name: &str, ch: u64| json!({ "op": "zeros", "in": ["A"], "out": [name], "ch": ch });
    let graph = json!({ "ops": [
        { "op": "conv", "in": ["A"], "out": ["b"], "w": ["w0", "b0", "s0"] },
        zeros("flow_tq", 4), zeros("vis_tq", 3), zeros("R_t", 3),
        { "op": "render_pix", "in": ["A", "B", "flow_tq", "vis_tq", "R_t"], "out": ["render"] }
    ] });
    let man = manifest(json!({
        "w0": { "shape": [2, 3, 3, 3], "offset": 0 },
        "b0": { "shape": [2], "offset": 54 },
        "s0": { "shape": [2], "offset": 56 }
    }));
    assert_eq!(load(&graph, &man, vec![0; 116]), Ok(3));
    assert!(Model::from_dir(&models_dir()).is_ok());
}

#[test]
fn malformed_manifests_are_refused_not_panicked_on() {
    let graph = json!({ "ops": [{ "op": "conv", "in": ["a"], "out": ["b"], "w": ["w0"] }] });
    let cases: [(&str, Value, usize); 7] = [
        ("non-integer dimension", json!({ "w0": { "shape": [2, "3"], "offset": 0 } }), 64),
        ("float dimension", json!({ "w0": { "shape": [2, 1.5], "offset": 0 } }), 64),
        ("zero dimension", json!({ "w0": { "shape": [0], "offset": 32 } }), 64),
        ("negative offset", json!({ "w0": { "shape": [2], "offset": -4 } }), 64),
        ("past the end", json!({ "w0": { "shape": [2], "offset": 31 } }), 64),
        ("overflowing shape", json!({ "w0": { "shape": [u64::MAX, 2], "offset": 0 } }), 64),
        ("overflowing offset", json!({ "w0": { "shape": [2], "offset": u64::MAX } }), 64),
    ];
    for (what, tensors, n) in cases {
        let r = load(&graph, &manifest(tensors), vec![0; n]);
        assert!(r.is_err(), "{what}: loaded");
        assert!(r.unwrap_err().contains("tensor w0"), "{what}: the error names the tensor");
    }
    assert!(load(&graph, &json!({ "tensors": [] }), vec![0; 64]).is_err());
    assert!(Model::from_bytes(b"{\"ops\": [{\"op\": \"conv\"}]}", b"\x00\xff not json", vec![0; 8]).is_err());
}

#[test]
fn a_graph_that_names_what_the_manifest_lacks_is_refused() {
    let man = manifest(json!({ "w0": { "shape": [2], "offset": 0 } }));
    let missing = json!({ "ops": [{ "op": "conv", "in": ["a"], "out": ["b"], "w": ["w0", "nope"] }] });
    assert!(load(&missing, &man, vec![0; 4]).unwrap_err().contains("nope"));
    let film = json!({ "ops": [{ "op": "film_mlp", "in": ["t"], "out": ["f"] }] });
    assert!(load(&film, &man, vec![0; 4]).unwrap_err().contains("film.film.0.weight"));
    let nameless = json!({ "ops": [{ "in": ["a"], "out": ["b"] }] });
    assert!(load(&nameless, &man, vec![0; 4]).unwrap_err().contains("no name"));
    let bad_operand = json!({ "ops": [{ "op": "add", "in": ["a", 7], "out": ["b"] }] });
    assert!(load(&bad_operand, &man, vec![0; 4]).unwrap_err().contains("non-string"));
    let nested = json!({ "ops": [{ "op": "repeat", "times": 2, "body": [{ "op": "conv", "in": ["a"], "out": ["b"], "w": ["gone"] }] }] });
    assert!(load(&nested, &man, vec![0; 4]).unwrap_err().contains("gone"));
    let bodyless = json!({ "ops": [{ "op": "repeat", "times": 2 }] });
    assert!(load(&bodyless, &man, vec![0; 4]).unwrap_err().contains("body"));
}

#[test]
fn a_graph_the_builder_cannot_run_is_refused_at_load() {
    let man = manifest(json!({ "w0": { "shape": [2, 3], "offset": 0 }, "v0": { "shape": [2], "offset": 6 } }));
    let cases = [
        ("unknown op", json!({ "op": "transpose", "in": ["a"], "out": ["b"] }), "lacks"),
        ("too few inputs", json!({ "op": "add", "in": ["a"], "out": ["b"] }), "add.in has 1"),
        ("no output", json!({ "op": "luma", "in": ["a"] }), "luma.out has 0"),
        ("too few weights", json!({ "op": "conv", "in": ["a"], "out": ["b"], "w": ["w0", "w0"] }), "conv.w has 2"),
        ("flat conv weight", json!({ "op": "conv2d", "in": ["a"], "out": ["b"], "w": ["v0", "v0"] }), "dimensions"),
        ("missing attribute", json!({ "op": "slice", "in": ["a"], "out": ["b"], "a": 0 }), "slice.b"),
        ("text for a number", json!({ "op": "clamp", "in": ["a"], "out": ["b"], "lo": 0, "hi": "1" }), "clamp.hi"),
        ("negative integer", json!({ "op": "avgpool", "in": ["a"], "out": ["b"], "k": -2 }), "avgpool.k"),
        ("interpolate without a size", json!({ "op": "interpolate", "in": ["a"], "out": ["b"] }), "scale"),
        (
            "a scale of nothing",
            json!({ "op": "interpolate", "in": ["a"], "out": ["b"], "scale": 0 }),
            "interpolate.scale",
        ),
        ("pooling by 0", json!({ "op": "avgpool", "in": ["a"], "out": ["b"], "k": 0 }), "avgpool.k"),
        (
            "a stride of 0",
            json!({ "op": "conv2d", "in": ["a"], "out": ["b"], "w": ["w0", "v0"], "stride": 0 }),
            "conv2d.stride",
        ),
        (
            "a stride in text",
            json!({ "op": "conv2d", "in": ["a"], "out": ["b"], "w": ["w0", "v0"], "stride": "2" }),
            "conv2d.stride",
        ),
        ("no passes", json!({ "op": "repeat", "times": 0, "body": [] }), "repeat.times"),
        ("upsample weights", json!({ "op": "convex_upsample", "in": ["a", "f"], "out": ["b"] }), "up.w.weight"),
    ];
    for (what, op, message) in cases {
        let err = load(&json!({ "ops": [op] }), &man, vec![0; 16]).expect_err(what);
        assert!(err.contains(message), "{what}: {err}");
    }
    let nested =
        json!({ "ops": [{ "op": "repeat", "times": 2, "body": [{ "op": "warp", "in": ["a"], "out": ["b"] }] }] });
    assert!(load(&nested, &man, vec![0; 16]).unwrap_err().contains("warp.in"));
}

#[test]
fn the_render_and_the_manifest_agree_on_the_visibility_classes() {
    let zeros = |name: &str, ch: u64| json!({ "op": "zeros", "in": ["A"], "out": [name], "ch": ch });
    let render = |classes: u64| {
        let op =
            json!({ "op": "render_pix", "in": ["A", "B", "flow_tq", "vis_tq"], "out": ["render"], "classes": classes });
        json!({ "ops": [zeros("flow_tq", 4), zeros("vis_tq", classes), op] })
    };
    let man = |vis: Option<u64>| {
        let mut m = manifest(json!({}));
        m["meta"]["format_version"] = json!(2);
        if let Some(v) = vis {
            m["meta"]["vis_classes"] = json!(v);
        }
        m
    };
    assert!(load(&render(4), &man(Some(4)), vec![]).is_ok());
    assert!(load(&render(4), &man(None), vec![]).unwrap_err().contains("vis_classes"));
    let three = json!({ "ops": [
        zeros("flow_tq", 4), zeros("vis_tq", 3), zeros("R_t", 3),
        { "op": "render_pix", "in": ["A", "B", "flow_tq", "vis_tq", "R_t"], "out": ["render"] }
    ] });
    assert!(load(&three, &man(Some(4)), vec![]).unwrap_err().contains("vis_classes"));
    assert!(load(&three, &man(None), vec![]).is_ok());
}

#[test]
fn a_graph_that_feeds_an_op_the_wrong_channels_is_refused_at_load() {
    let zeros = |name: &str, ch: u64| json!({ "op": "zeros", "in": ["A"], "out": [name], "ch": ch });
    let man = |version: u64| {
        let mut m = manifest(json!({
            "w0": { "shape": [36, 5, 3, 3], "offset": 0 },
            "b0": { "shape": [36], "offset": 1620 },
            "s": { "shape": [1], "offset": 1656 }
        }));
        m["meta"]["format_version"] = json!(version);
        m
    };
    let render = |vis: u64| {
        let op = json!({ "op": "render_pix", "in": ["A", "B", "flow_tq", "vis_tq"], "out": ["render"], "classes": 4 });
        vec![zeros("flow_tq", 4), zeros("vis_tq", vis), op]
    };
    let cases = [
        ("three visibility planes for four classes", render(3), 2, "vis_tq has 3 channels"),
        ("a tensor no op made", vec![json!({ "op": "add", "in": ["A", "x"], "out": ["o"] })], 2, "reads x"),
        (
            "two planes of motion for the contrail features",
            vec![zeros("f", 2), json!({ "op": "contrail_feats", "in": ["f"], "out": ["k"] })],
            2,
            "f has 2 channels",
        ),
        (
            "upsample weights for another hidden state",
            vec![zeros("h", 4), json!({ "op": "convex_upsample", "in": ["h", "A"], "out": ["o"], "w": ["w0", "b0"] })],
            2,
            "[36, 4, 3, 3]",
        ),
        (
            "a conv weight for another input",
            vec![json!({ "op": "conv2d", "in": ["A"], "out": ["o"], "w": ["w0", "b0"] })],
            2,
            "A has 3 channels",
        ),
        (
            "global matching on features of 6 channels",
            vec![zeros("p", 6), zeros("q", 6), json!({ "op": "gmatch", "in": ["p", "q"], "out": ["m"], "w": ["s"] })],
            2,
            "multiple of 4",
        ),
        (
            "a format 2 op in a format 1 model",
            vec![zeros("p", 4), zeros("q", 4), json!({ "op": "gmatch", "in": ["p", "q"], "out": ["m"], "w": ["s"] })],
            1,
            "format_version 2",
        ),
    ];
    let with_vis = |version: u64| {
        let mut m = man(version);
        m["meta"]["vis_classes"] = json!(4);
        m
    };
    for (what, ops, version, message) in cases {
        let rendered = ops.iter().any(|op| op["op"] == "render_pix");
        let m = if rendered { with_vis(version) } else { man(version) };
        let err = load(&json!({ "ops": ops }), &m, vec![0; 3314]).expect_err(what);
        assert!(err.contains(message), "{what}: {err}");
    }
    assert!(load(&json!({ "ops": render(4) }), &with_vis(2), vec![0; 3314]).is_ok());
    // the builder finds the render's tensors by name
    for (from, to) in [("flow_tq", "motion"), ("render\"", "frame\"")] {
        let graph = json!({ "ops": render(4) }).to_string().replace(from, to);
        let err = load(&serde_json::from_str(&graph).unwrap(), &with_vis(2), vec![0; 3314]).expect_err(to);
        assert!(err.contains("the last op is not render_pix"), "{to}: {err}");
    }
}
