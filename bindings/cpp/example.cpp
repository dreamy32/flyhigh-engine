// The C++ wrapper in use: an in-between through a Session and through the Generator, the camera warp's calls on a
// Stream, then a Pacer driven by synthetic ticks. Build next to the
// C example (see examples/c/CMakeLists.txt) or by hand:
//   g++ -std=c++17 -I crates/flyhigh-capi/include bindings/cpp/example.cpp -L target/release -lflyhigh -o flyhigh_cpp_example
#include "flyhigh.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

static const uint32_t W = 256, H = 192;

static std::vector<uint8_t> frame(float dx) {
    std::vector<uint8_t> v(static_cast<size_t>(W) * H * 4);
    for (uint32_t y = 0; y < H; y++) {
        float w = y * 0.05f;
        for (uint32_t x = 0; x < W; x++) {
            float u = (x - dx) * 0.07f;
            uint8_t* p = &v[(static_cast<size_t>(y) * W + x) * 4];
            p[0] = static_cast<uint8_t>(128.0f + 100.0f * std::sin(u));
            p[1] = static_cast<uint8_t>(128.0f + 100.0f * std::cos(u * 0.7f + w));
            p[2] = static_cast<uint8_t>(128.0f + 90.0f * std::sin(u + w));
            p[3] = 255;
        }
    }
    return v;
}

static double mae(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); i++) s += std::fabs(double(a[i]) - double(b[i]));
    return s / double(a.size());
}

int main(int argc, char** argv) try {
    fh::Engine engine;
    fh::Model model(argc > 1 ? argv[1] : "models");
    std::printf("engine: %s\nmodel: %s\n", engine.info().c_str(), model.info().c_str());

    fh::Session s(engine, model, fh::Session::options(W, H));
    auto a = s.addInput(), b = s.addInput(), out = s.addOutput();
    s.write(a, frame(0.0f));
    s.write(b, frame(8.0f));
    s.pair(a, b);
    s.mid(0.5f, out);
    auto got = s.read(out);
    std::vector<uint8_t> own(got.size());
    s.read(out, own.data(), own.size());
    if (own != got) throw fh::Error("read into the host's buffer differs from read()");
    double toMid = mae(got, frame(4.0f)), toF0 = mae(got, frame(0.0f)), toF1 = mae(got, frame(8.0f));
    std::printf("in-between: MAE to the true middle %.2f, to f0 %.2f, to f1 %.2f\n", toMid, toF0, toF1);
    std::printf("pair %.3f ms, generated frame %.3f ms\n", s.pairTimed(a, b), s.midTimed(0.5f, out));

    // the Generator with the light model: the in-between, then the source frame, of each push
    std::string dir = argc > 1 ? argv[1] : "models";
    fh::Model light(dir + "/flyhighfg2s");
    FhOptions go = fh::Generator::options(W, H);
    go.fast_render = 1;
    fh::Generator g(engine, light, go);
    g.push(frame(0.0f));
    auto shown = g.push(frame(8.0f));
    double genMid = shown.size() == 2 && !shown[0].real && shown[0].phase == 0.5f && shown[1].real
                        ? mae(shown[0].rgba, frame(4.0f))
                        : 99.0;
    auto at = g.pushAt(frame(16.0f), {0.25f, 0.75f});
    bool genOk = genMid < 6.0 && at.size() == 3 && at[0].phase == 0.25f && at[1].phase == 0.75f && at[2].real;
    std::printf("generator: MAE to the true middle %.2f, push_at %zu frames\n", genMid, at.size());

    // the camera warp stays off until the mouse calibration holds
    fh::Stream st(engine, model, fh::Session::options(W, H), fh::Stream::options());
    FhWarpOptions wo = fh::Stream::warpOptions();
    wo.hfov_deg = 90.0;
    st.setWarpOptions(wo);
    int s0 = st.nextInput();
    st.write(static_cast<uint32_t>(s0), frame(0.0f));
    st.push(static_cast<uint32_t>(s0), 0.0);
    int s1 = st.nextInput({static_cast<uint32_t>(s0)});
    st.write(static_cast<uint32_t>(s1), frame(8.0f));
    st.push(static_cast<uint32_t>(s1), 41.7);
    bool generated = st.generate(0.5f, 0);
    st.mouse(42.0, 5.0, 0.0);
    st.setMouseCaptured(true);
    bool warped = st.warp(0, 0, 43.0, true);
    bool warpOk = generated && !warped && st.report().find("\"hfov_deg\":90") != std::string::npos;
    std::printf("camera warp: generated %d, warped %d, options %s\n", generated, warped, warpOk ? "set" : "missing");

    // the Pacer alone: 120 Hz ticks and a 24 fps source, every request generated at once
    fh::Pacer pacer;
    std::vector<FhRequest> reqs;
    double t = 0.0, nextSrc = 5.0;
    uint32_t n = 0, presents = 0, drops = 0;
    while (t < 6000.0) {
        if (nextSrc <= t) {
            FhSourceFrame f{n % 8, n * 1000.0 / 24.0, 0, 1, 10.0, 0};
            pacer.sourceFrame(t, f, reqs);
            for (auto& r : reqs) pacer.generated(t, r.id, 0);
            n++;
            nextSrc += 1000.0 / 24.0;
        }
        FhTick tick = pacer.tick(t, reqs);
        presents += tick.has_present;
        drops += tick.dropped;
        for (auto& r : reqs) pacer.generated(t, r.id, static_cast<uint32_t>(r.id % 8));
        t += 1000.0 / 120.0;
    }
    std::printf("pacer: %u presents in 6 s, %u drops\n%s\n", presents, drops, pacer.report().substr(0, 200).c_str());
    bool ok = toMid < toF0 && toMid < toF1 && toMid < 6.0 && genOk && warpOk && presents > 400 && drops == 0;
    std::puts(ok ? "ok" : "not ok");
    return ok ? 0 : 2;
} catch (const fh::Error& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
