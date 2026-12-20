// FlyHigh Engine for C++: RAII over the C ABI (include/flyhigh.h), header only, C++17.
//
//   fh::Engine engine;                                     // the device
//   fh::Model model("models");                             // graph.json, flyhighfg.json, flyhighfg.bin
//   fh::Session s(engine, model, fh::Session::options(1920, 1080));
//   auto a = s.addInput(), b = s.addInput(), out = s.addOutput();
//   s.write(a, frame0); s.write(b, frame1);
//   s.pair(a, b); s.mid(0.5f, out);
//   std::vector<uint8_t> rgba = s.read(out);
//
// Every failed call throws fh::Error with the engine's message. Handles are movable, not copyable; destroy order is
// the C++ scope order (sessions and streams before the engine they were created on).
#pragma once
#include "flyhigh.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fh {

class Error : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

namespace detail {
inline Error last(const char* what) { return Error(std::string(what) + ": " + fh_last_error()); }
inline int check(int rc, const char* what) {
    if (rc < 0) throw last(what);
    return rc;
}
template <typename F>
inline std::string json(F fn, const char* what) {
    std::string buf(1 << 16, '\0');
    for (;;) {
        int n = fn(buf.data(), buf.size());
        if (n >= 0) {
            buf.resize(static_cast<size_t>(n));
            return buf;
        }
        std::string msg = fh_last_error();
        if (msg.find("buffer too small") != std::string::npos && buf.size() < (1u << 26)) {
            buf.resize(buf.size() * 4);
            continue;
        }
        throw Error(std::string(what) + ": " + msg);
    }
}
// Every options struct comes from here, so a library of another ABI is refused before any struct crosses it.
template <typename T, typename F, typename... A>
inline T options(F init, const char* what, A... a) {
    uint32_t major = 0, minor = 0;
    fh_abi_version(&major, &minor);
    if (major != FH_ABI_MAJOR || minor < FH_ABI_MINOR)
        throw Error("the loaded flyhigh library has C ABI " + std::to_string(major) + "." + std::to_string(minor) +
                    ", this header needs " + std::to_string(FH_ABI_MAJOR) + "." + std::to_string(FH_ABI_MINOR) +
                    " or a later minor");
    T o{};
    check(init(&o, sizeof o, a...), what);
    return o;
}
}  // namespace detail

enum class GpuPriority : uint32_t { Normal = 0, Realtime = 1 };

/// The GPU scheduling priority of the whole process; `Realtime` goes ahead of a game's frames. False where the platform
/// has no such control (only Windows has).
inline bool setGpuPriority(GpuPriority priority) {
    return detail::check(fh_set_gpu_priority(static_cast<uint32_t>(priority)), "fh_set_gpu_priority") == 1;
}

template <typename T, void (*Destroy)(T*)>
class Handle {
public:
    Handle() = default;
    explicit Handle(T* h) : h_(h) {}
    Handle(Handle&& o) noexcept : h_(o.h_) { o.h_ = nullptr; }
    Handle& operator=(Handle&& o) noexcept {
        if (this != &o) {
            reset();
            h_ = o.h_;
            o.h_ = nullptr;
        }
        return *this;
    }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    ~Handle() { reset(); }
    T* get() const { return h_; }
    explicit operator bool() const { return h_ != nullptr; }
    void reset() {
        if (h_) Destroy(h_);
        h_ = nullptr;
    }

private:
    T* h_ = nullptr;
};

/// The device; one per GPU.
class Engine {
public:
    static FhEngineOptions options() {
        return detail::options<FhEngineOptions>(fh_engine_options_init, "fh_engine_options_init");
    }
    Engine() : Engine(options()) {}
    explicit Engine(const FhEngineOptions& o) : h_(fh_engine_create(&o)) {
        if (!h_) throw detail::last("fh_engine_create");
    }
    FhEngine* get() const { return h_.get(); }
    /// {"name","class","tensor_cores","timestamps","bgra_storage","shader_compiler"}
    std::string info() const {
        return detail::json([&](char* b, size_t n) { return fh_engine_info(h_.get(), b, n); }, "fh_engine_info");
    }
    std::string report() const {
        return detail::json([&](char* b, size_t n) { return fh_engine_report_json(h_.get(), b, n); }, "fh_engine_report_json");
    }

private:
    Handle<FhEngine, fh_engine_destroy> h_;
};

/// Weights and graph.
class Model {
public:
    explicit Model(const std::string& dir) : h_(fh_model_load(dir.c_str())) {
        if (!h_) throw detail::last("fh_model_load");
    }
    static Model fromBytes(const std::vector<uint8_t>& graph, const std::vector<uint8_t>& manifest,
                           const std::vector<uint8_t>& weights) {
        FhModel* m = fh_model_from_bytes(graph.data(), graph.size(), manifest.data(), manifest.size(), weights.data(),
                                         weights.size());
        if (!m) throw detail::last("fh_model_from_bytes");
        return Model(m);
    }
    FhModel* get() const { return h_.get(); }
    std::string info() const {
        return detail::json([&](char* b, size_t n) { return fh_model_info(h_.get(), b, n); }, "fh_model_info");
    }

private:
    explicit Model(FhModel* m) : h_(m) {}
    Handle<FhModel, fh_model_destroy> h_;
};

/// The plans for one frame size: two frames in, one frame at phase t out.
class Session {
public:
    static FhSessionOptions options(uint32_t width, uint32_t height) {
        return detail::options<FhSessionOptions>(fh_session_options_init, "fh_session_options_init", width, height);
    }
    Session(const Engine& e, const Model& m, const FhSessionOptions& o)
        : e_(e.get()), h_(fh_session_create(e.get(), m.get(), &o)), w_(o.width), hgt_(o.height),
          px_(o.frame_format == 1 ? 8 : 4) {
        if (!h_) throw detail::last("fh_session_create");
    }
    FhSession* get() const { return h_.get(); }
    uint32_t addInput() { return static_cast<uint32_t>(detail::check(fh_session_add_input(h_.get()), "fh_session_add_input")); }
    uint32_t addOutput() { return static_cast<uint32_t>(detail::check(fh_session_add_output(h_.get()), "fh_session_add_output")); }
    void write(uint32_t slot, const uint8_t* rgba, size_t len) {
        detail::check(fh_session_write_rgba(h_.get(), slot, rgba, len), "fh_session_write_rgba");
    }
    void write(uint32_t slot, const std::vector<uint8_t>& rgba) { write(slot, rgba.data(), rgba.size()); }
    /// The protection mask (protection_mask): width * height bytes, 0 interpolates; from the next pair.
    void writeMask(const uint8_t* mask, size_t len) { detail::check(fh_session_write_mask(h_.get(), mask, len), "fh_session_write_mask"); }
    void writeMask(const std::vector<uint8_t>& mask) { writeMask(mask.data(), mask.size()); }
    /// A D3D11 texture shared through an NT handle as an input slot, no copy (fh_session_import_d3d11, Windows).
    uint32_t importD3D11(intptr_t handle, uint32_t width, uint32_t height) {
        return static_cast<uint32_t>(
            detail::check(fh_session_import_d3d11(h_.get(), e_, handle, width, height), "fh_session_import_d3d11"));
    }
    /// A shared D3D11 texture as an output slot (fh_session_import_output_d3d11, Windows); D3D11 reads it after a fence
    /// signal (`VkSemaphore::d3d11Fence`).
    uint32_t importOutputD3D11(intptr_t handle, uint32_t width, uint32_t height) {
        return static_cast<uint32_t>(detail::check(
            fh_session_import_output_d3d11(h_.get(), e_, handle, width, height), "fh_session_import_output_d3d11"));
    }
    /// RGBA8 bytes, or the texels of HDR frames (`frame_format`).
    std::vector<uint8_t> read(uint32_t slot) const {
        std::vector<uint8_t> v(static_cast<size_t>(w_) * hgt_ * px_);
        read(slot, v.data(), v.size());
        return v;
    }
    /// The frame into the host's own buffer of `cap` bytes, at least a frame's.
    void read(uint32_t slot, uint8_t* buf, size_t cap) const {
        detail::check(fh_session_read_rgba(h_.get(), slot, buf, cap), "fh_session_read_rgba");
    }
    void pair(uint32_t a, uint32_t b) { detail::check(fh_session_pair(h_.get(), a, b), "fh_session_pair"); }
    void mid(float t, uint32_t out) { detail::check(fh_session_mid(h_.get(), t, out), "fh_session_mid"); }
    void generate(uint32_t a, uint32_t b, float t, uint32_t out) {
        detail::check(fh_session_generate(h_.get(), a, b, t, out), "fh_session_generate");
    }
    /// GPU milliseconds, or a negative number without timestamp queries.
    double pairTimed(uint32_t a, uint32_t b) {
        double ms = -1.0;
        return detail::check(fh_session_pair_timed(h_.get(), a, b, &ms), "fh_session_pair_timed") == 1 ? ms : -1.0;
    }
    double midTimed(float t, uint32_t out) {
        double ms = -1.0;
        return detail::check(fh_session_mid_timed(h_.get(), t, out, &ms), "fh_session_mid_timed") == 1 ? ms : -1.0;
    }
    void warmUp() { detail::check(fh_session_warm_up(h_.get()), "fh_session_warm_up"); }
    std::string report() const {
        return detail::json([&](char* b, size_t n) { return fh_session_report_json(h_.get(), b, n); }, "fh_session_report_json");
    }

private:
    const FhEngine* e_;
    Handle<FhSession, fh_session_destroy> h_;
    uint32_t w_, hgt_, px_;
};

/// Frames with timestamps in, intervals out (ARCHITECTURE.md).
class Stream {
public:
    static FhStreamOptions options() {
        return detail::options<FhStreamOptions>(fh_stream_options_init, "fh_stream_options_init");
    }
    Stream(const Engine& e, const Model& m, const FhSessionOptions& so, const FhStreamOptions& o)
        : e_(e.get()), h_(fh_stream_create(e.get(), m.get(), &so, &o)), w_(so.width), hgt_(so.height),
          px_(so.frame_format == 1 ? 8 : 4) {
        if (!h_) throw detail::last("fh_stream_create");
    }
    FhStream* get() const { return h_.get(); }
    uint32_t addInput() { return static_cast<uint32_t>(detail::check(fh_stream_add_input(h_.get(), e_), "fh_stream_add_input")); }
    uint32_t addOutput() { return static_cast<uint32_t>(detail::check(fh_stream_add_output(h_.get(), e_), "fh_stream_add_output")); }
    /// A D3D11 texture shared through an NT handle as an input slot of the ring, no copy (fh_stream_import_d3d11,
    /// Windows); `removeInput` releases it.
    uint32_t importD3D11(intptr_t handle, uint32_t width, uint32_t height) {
        return static_cast<uint32_t>(
            detail::check(fh_stream_import_d3d11(h_.get(), e_, handle, width, height), "fh_stream_import_d3d11"));
    }
    /// A shared D3D11 texture as an output slot (fh_stream_import_output_d3d11, Windows); D3D11 reads it after a fence
    /// signal (`VkSemaphore::d3d11Fence`).
    uint32_t importOutputD3D11(intptr_t handle, uint32_t width, uint32_t height) {
        return static_cast<uint32_t>(detail::check(
            fh_stream_import_output_d3d11(h_.get(), e_, handle, width, height), "fh_stream_import_output_d3d11"));
    }
    /// Releases a slot (an input not among the last frames pushed); the next slot added takes its index.
    void removeInput(uint32_t slot) { detail::check(fh_stream_remove_input(h_.get(), e_, slot), "fh_stream_remove_input"); }
    void removeOutput(uint32_t out) { detail::check(fh_stream_remove_output(h_.get(), e_, out), "fh_stream_remove_output"); }
    /// The slot to write the next frame into, or -1 when the ring is exhausted.
    int nextInput(const std::vector<uint32_t>& inUse = {}) {
        return fh_stream_next_input(h_.get(), inUse.data(), inUse.size());
    }
    void write(uint32_t slot, const uint8_t* rgba, size_t len) {
        detail::check(fh_stream_write_rgba(h_.get(), e_, slot, rgba, len), "fh_stream_write_rgba");
    }
    void write(uint32_t slot, const std::vector<uint8_t>& rgba) { write(slot, rgba.data(), rgba.size()); }
    void writeMask(const uint8_t* mask, size_t len) { detail::check(fh_stream_write_mask(h_.get(), e_, mask, len), "fh_stream_write_mask"); }
    void writeMask(const std::vector<uint8_t>& mask) { writeMask(mask.data(), mask.size()); }
    /// true and `out` filled; false = take the pair as motion (no classifier, or every readback in flight).
    bool classify(uint32_t previous, uint32_t slot, FhClassification& out) {
        return detail::check(fh_stream_classify(h_.get(), e_, previous, slot, &out), "fh_stream_classify") == 1;
    }
    FhPush push(uint32_t slot, double pts) {
        FhPush p{};
        detail::check(fh_stream_push(h_.get(), e_, slot, pts, &p), "fh_stream_push");
        return p;
    }
    /// `push` for a frame nothing will be generated before (`Pacer::wantsPair()` is false): the pair stage is left out.
    FhPush pushIdle(uint32_t slot, double pts) {
        FhPush p{};
        detail::check(fh_stream_push_idle(h_.get(), e_, slot, pts, &p), "fh_stream_push_idle");
        return p;
    }
    /// The pair stage of the pushes from now on in `n` slices (`Pacer::pairSlices()`; 1 = whole): `push` submits the
    /// first, `slice` one more per display tick after the present and returns the slices left.
    void setPairSlices(uint32_t n) { detail::check(fh_stream_set_pair_slices(h_.get(), n), "fh_stream_set_pair_slices"); }
    /// A region (w or h 0 = the whole frame) and, with exact 0..255, every pixel of it compared (-1 = sampled test).
    void setHeldTest(uint32_t x, uint32_t y, uint32_t w, uint32_t h, int exact) {
        detail::check(fh_stream_set_held_test(h_.get(), x, y, w, h, exact), "fh_stream_set_held_test");
    }
    uint32_t slice() { return static_cast<uint32_t>(detail::check(fh_stream_slice(h_.get()), "fh_stream_slice")); }
    uint32_t slicesLeft() const {
        return static_cast<uint32_t>(detail::check(fh_stream_slices_left(h_.get()), "fh_stream_slices_left"));
    }
    void resolveStats() { detail::check(fh_stream_resolve_stats(h_.get(), e_), "fh_stream_resolve_stats"); }
    bool realReplaced() const { return detail::check(fh_stream_real_replaced(h_.get()), "fh_stream_real_replaced") != 0; }
    /// true when the output slot holds the frame; false when the source frame is enough (t 0 with no re-timing, or a
    /// held frame in video mode).
    bool generate(float t, uint32_t out) { return detail::check(fh_stream_generate(h_.get(), e_, t, out), "fh_stream_generate") == 1; }
    std::vector<uint8_t> read(uint32_t out) const {
        std::vector<uint8_t> v(static_cast<size_t>(w_) * hgt_ * px_);
        read(out, v.data(), v.size());
        return v;
    }
    /// The frame into the host's own buffer of `cap` bytes, at least a frame's.
    void read(uint32_t out, uint8_t* buf, size_t cap) const {
        detail::check(fh_stream_read_rgba(h_.get(), e_, out, buf, cap), "fh_stream_read_rgba");
    }
    void warmUp() { detail::check(fh_stream_warm_up(h_.get(), e_), "fh_stream_warm_up"); }
    void reset() { detail::check(fh_stream_reset(h_.get()), "fh_stream_reset"); }
    static FhWarpOptions warpOptions() {
        return detail::options<FhWarpOptions>(fh_warp_options_init, "fh_warp_options_init");
    }
    /// The camera warp's options, at any time.
    void setWarpOptions(const FhWarpOptions& o) {
        detail::check(fh_stream_set_warp_options(h_.get(), e_, &o), "fh_stream_set_warp_options");
    }
    /// Mouse counts at time t for the camera warp; t on the clock of push's pts.
    void mouse(double t, double dx, double dy) { detail::check(fh_stream_mouse(h_.get(), e_, t, dx, dy), "fh_stream_mouse"); }
    void setMouseCaptured(bool captured) {
        detail::check(fh_stream_set_mouse_captured(h_.get(), captured ? 1u : 0u), "fh_stream_set_mouse_captured");
    }
    /// The frame about to be presented at `now` (input slot, or output slot with `output`) turned by the mouse motion
    /// since, into output slot `out`. true: present `out`; false: the warp is off, present the frame as it is.
    bool warp(uint32_t slot, uint32_t out, double now, bool output = false) {
        return detail::check(fh_stream_warp(h_.get(), e_, output ? 1u : 0u, slot, out, now), "fh_stream_warp") == 1;
    }
    /// A frame from the host's Vulkan device into input slot `slot`, after `wait` reaches `value`.
    void copyIn(uint32_t slot, const FhVkBuffer* b, uint32_t bytesPerRow, const FhVkSemaphore* wait = nullptr,
                uint64_t value = 0) {
        detail::check(fh_stream_copy_in(h_.get(), e_, slot, b, bytesPerRow, wait, value), "fh_stream_copy_in");
    }
    /// Output slot `out` into the host's buffer, then `signal` at `value`.
    void copyOut(uint32_t out, const FhVkBuffer* b, uint32_t bytesPerRow, const FhVkSemaphore* signal = nullptr,
                 uint64_t value = 0) const {
        detail::check(fh_stream_copy_out(h_.get(), e_, out, b, bytesPerRow, signal, value), "fh_stream_copy_out");
    }
    std::string report() const {
        return detail::json([&](char* b, size_t n) { return fh_stream_report_json(h_.get(), b, n); }, "fh_stream_report_json");
    }

private:
    const FhEngine* e_;
    Handle<FhStream, fh_stream_destroy> h_;
    uint32_t w_, hgt_, px_;
};

/// The CPU convenience: source frames in, the frames to display out, in order, each as RGBA8 bytes. It uploads and
/// reads back every frame; GPU hosts use the Stream.
class Generator {
public:
    struct Frame {
        std::vector<uint8_t> rgba;
        float phase;
        bool real;
    };
    static FhOptions options(uint32_t width, uint32_t height) {
        return detail::options<FhOptions>(fh_options_init, "fh_options_init", width, height);
    }
    Generator(const Engine& e, const Model& m, const FhOptions& o)
        : h_(fh_generator_create(e.get(), m.get(), &o)), w_(o.width), hgt_(o.height) {
        if (!h_) throw detail::last("fh_generator_create");
    }
    FhGenerator* get() const { return h_.get(); }
    /// Pushes until the first that queues frames: 1 in realtime (the source frame itself), 3 in video.
    int warmup() const { return detail::check(fh_generator_warmup(h_.get()), "fh_generator_warmup"); }
    /// One source frame; factor 2 = one in-between per source frame. The frames it queued, in display order.
    std::vector<Frame> push(const std::vector<uint8_t>& rgba, uint32_t factor = 2) {
        detail::check(fh_generator_push(h_.get(), rgba.data(), rgba.size(), factor), "fh_generator_push");
        return popAll();
    }
    /// Realtime: one source frame and the in-betweens at the given phases in (0, 1), in that order.
    std::vector<Frame> pushAt(const std::vector<uint8_t>& rgba, const std::vector<float>& phases) {
        detail::check(fh_generator_push_at(h_.get(), rgba.data(), rgba.size(), phases.data(), phases.size()),
                      "fh_generator_push_at");
        return popAll();
    }

private:
    std::vector<Frame> popAll() {
        std::vector<Frame> frames;
        for (;;) {
            Frame f{std::vector<uint8_t>(static_cast<size_t>(w_) * hgt_ * 4), 0.0f, false};
            int real = 0;
            if (detail::check(fh_generator_pop(h_.get(), f.rgba.data(), f.rgba.size(), &f.phase, &real), "fh_generator_pop") == 0)
                return frames;
            f.real = real != 0;
            frames.push_back(std::move(f));
        }
    }
    Handle<FhGenerator, fh_generator_destroy> h_;
    uint32_t w_, hgt_;
};

/// Memory exported by the host's Vulkan device (fh_vk_buffer_import).
class VkBuffer {
public:
    VkBuffer(const Engine& e, const FhVkMemory& m, uint64_t size) : h_(fh_vk_buffer_import(e.get(), &m, size)) {
        if (!h_) throw detail::last("fh_vk_buffer_import");
    }
    FhVkBuffer* get() const { return h_.get(); }

private:
    Handle<FhVkBuffer, fh_vk_buffer_destroy> h_;
};

/// A semaphore exported by the host's Vulkan device (fh_vk_semaphore_import).
class VkSemaphore {
public:
    VkSemaphore(const Engine& e, intptr_t handle, bool timeline)
        : h_(fh_vk_semaphore_import(e.get(), handle, timeline ? 1u : 0u)) {
        if (!h_) throw detail::last("fh_vk_semaphore_import");
    }
    /// A shared ID3D11Fence as a timeline semaphore (fh_d3d11_fence_import, Windows).
    static VkSemaphore d3d11Fence(const Engine& e, intptr_t handle) { return VkSemaphore(fh_d3d11_fence_import(e.get(), handle)); }
    FhVkSemaphore* get() const { return h_.get(); }

private:
    explicit VkSemaphore(FhVkSemaphore* h) : h_(h) {
        if (!h_) throw detail::last("fh_d3d11_fence_import");
    }
    Handle<FhVkSemaphore, fh_vk_semaphore_destroy> h_;
};

/// What to present on this display tick and what to generate (ARCHITECTURE.md); milliseconds of the host's
/// monotonic clock.
class Pacer {
public:
    static FhPacerOptions options() {
        return detail::options<FhPacerOptions>(fh_pacer_options_init, "fh_pacer_options_init");
    }
    Pacer() : Pacer(options()) {}
    explicit Pacer(const FhPacerOptions& o) : h_(fh_pacer_create(&o)) {
        if (!h_) throw detail::last("fh_pacer_create");
    }
    FhPacer* get() const { return h_.get(); }
    void setOptions(double now, const FhPacerOptions& o) { detail::check(fh_pacer_set_options(h_.get(), now, &o), "fh_pacer_set_options"); }
    /// The tick, with the requests of this tick in `requests`.
    FhTick tick(double now, std::vector<FhRequest>& requests) {
        FhTick t{};
        detail::check(fh_pacer_tick(h_.get(), now, &t), "fh_pacer_tick");
        fetch(t.requests, requests);
        return t;
    }
    /// Between ticks, for a host that presents at any moment: what is due now, like `tick`. Poll after `generated`
    /// and at `nextDue`, and keep calling `tick` every tick.
    FhTick poll(double now, std::vector<FhRequest>& requests) {
        FhTick t{};
        detail::check(fh_pacer_poll(h_.get(), now, &t), "fh_pacer_poll");
        fetch(t.requests, requests);
        return t;
    }
    /// When to poll next unless a frame is generated before (may be past); infinity with nothing queued.
    double nextDue() const { return fh_pacer_next_due(h_.get()); }
    /// A source frame with its kind; the requests to generate before the pair changes come back in `requests`.
    void sourceFrame(double now, const FhSourceFrame& f, std::vector<FhRequest>& requests) {
        int n = detail::check(fh_pacer_source_frame(h_.get(), now, &f), "fh_pacer_source_frame");
        fetch(static_cast<uint32_t>(n), requests);
    }
    /// After `sourceFrame` and the push of that frame: the requests from the new pair that are due soon.
    void pairReady(double now, std::vector<FhRequest>& requests) {
        int n = detail::check(fh_pacer_pair_ready(h_.get(), now), "fh_pacer_pair_ready");
        fetch(static_cast<uint32_t>(n), requests);
    }
    void generated(double now, uint64_t request, uint32_t output) {
        detail::check(fh_pacer_generated(h_.get(), now, request, output), "fh_pacer_generated");
    }
    void skipped(uint64_t request) { detail::check(fh_pacer_skipped(h_.get(), request), "fh_pacer_skipped"); }
    /// Until when generating `request` is still worth it (host ms; for a re-time, the slot of the source frame it
    /// replaces, which can be before its due_ms); negative once the pacer no longer waits for it.
    double deadline(uint64_t request) const { return fh_pacer_request_deadline(h_.get(), request); }
    /// After `sourceFrame`: whether the pair that frame closed will be generated from; false: `Stream::pushIdle`.
    bool wantsPair() const { return detail::check(fh_pacer_wants_pair(h_.get()), "fh_pacer_wants_pair") == 1; }
    /// After `sourceFrame`: the slices to cut the new pair into (`Stream::setPairSlices`), 1 = whole.
    uint32_t pairSlices() const {
        return static_cast<uint32_t>(detail::check(fh_pacer_pair_slices(h_.get()), "fh_pacer_pair_slices"));
    }
    /// stage 0 pair, 1 mid, 2 present; false when ignored inside the settle window.
    bool costSample(double now, uint32_t stage, double ms) {
        return detail::check(fh_pacer_cost_sample(h_.get(), now, stage, ms), "fh_pacer_cost_sample") == 1;
    }
    void hostStall(double now, double ms) { detail::check(fh_pacer_host_stall(h_.get(), now, ms), "fh_pacer_host_stall"); }
    void modeChange(double now) { detail::check(fh_pacer_mode_change(h_.get(), now), "fh_pacer_mode_change"); }
    void reset(double now) { detail::check(fh_pacer_reset(h_.get(), now), "fh_pacer_reset"); }
    /// Records every call from now on as a trace v1; trace() reads it.
    void record(const std::string& host) { detail::check(fh_pacer_record(h_.get(), host.c_str()), "fh_pacer_record"); }
    std::string trace() const {
        return detail::json([&](char* b, size_t n) { return fh_pacer_trace_json(h_.get(), b, n); }, "fh_pacer_trace_json");
    }
    std::string report() const {
        return detail::json([&](char* b, size_t n) { return fh_pacer_report_json(h_.get(), b, n); }, "fh_pacer_report_json");
    }

private:
    void fetch(uint32_t n, std::vector<FhRequest>& out) {
        out.resize(n);
        if (n) detail::check(fh_pacer_requests(h_.get(), out.data(), out.size()), "fh_pacer_requests");
    }
    Handle<FhPacer, fh_pacer_destroy> h_;
};

}  // namespace fh
