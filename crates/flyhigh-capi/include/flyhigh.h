/* FlyHigh Engine: C ABI (crates/flyhigh-capi, docs/api-c.md). Link against flyhigh (.dll / .so / .dylib / .a).
 *
 * The engine's layers behind opaque handles:
 *   FhEngine     the device (fh_engine_*): one per GPU, sessions and streams share it
 *   FhModel      weights and graph (fh_model_*): CPU data, several may live beside one engine
 *   FhSession    the plans for one frame size (fh_session_*): two frames in, one frame at phase t out
 *   FhStream     frames with timestamps in, intervals out (fh_stream_*): the ring, the pair classifier, cadence
 *   FhPacer      what to present on this display tick and what to generate (fh_pacer_*): pure logic, no clock
 *   FhGenerator  the CPU convenience (fh_generator_*): source frames in, the frames to display out, in order
 * Frames cross this ABI as RGBA8 bytes (width * height * 4), or for HDR frames (frame_format, ABI 1.15) as their texels:
 * rgba16float 8 bytes a pixel, rgb10a2unorm 4; GPU frames come in through the interop calls (fh_session_import_d3d11,
 * fh_stream_import_d3d11; fh_vk_* from the host's own Vulkan device).
 * Threads: an engine, the models given to it and every session, stream and generator made from them share state;
 * use that group from one thread at a time. A pacer shares nothing.
 * Errors: a call returns NULL or -1 and fh_last_error() holds the message.
 * Options: start from fh_*_options_init(&o, sizeof o, ...) and change what you need. Every options struct begins with
 * `size`, the bytes of the host's build of it: a library newer than the host keeps its defaults for the fields the
 * host does not know.
 * ABI: FH_ABI_MAJOR / FH_ABI_MINOR are what this header describes, fh_abi_version() what the loaded library has. A host
 * built for (M, m) runs on any library (M, m') with m' >= m.
 */
#ifndef FLYHIGH_RUNTIME_H
#define FLYHIGH_RUNTIME_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define FH_ABI_MAJOR 1
#define FH_ABI_MINOR 15
void         fh_abi_version(uint32_t* major, uint32_t* minor);
/* ABI 1.4: the GPU scheduling priority of the whole process, 0 normal, 1 realtime (ahead of a game's frames). 1 set,
 * 0 where the platform has no such control (only Windows has), -1 error */
int          fh_set_gpu_priority(uint32_t priority);

typedef struct FhEngine FhEngine;
typedef struct FhModel FhModel;
typedef struct FhSession FhSession;
typedef struct FhStream FhStream;
typedef struct FhPacer FhPacer;
typedef struct FhGenerator FhGenerator;

/* message of the last failed call on this thread (empty string if none) */
const char*  fh_last_error(void);

typedef struct FhEngineOptions {
    uint32_t size;              /* sizeof the struct as the host built it: fh_engine_options_init sets it */
    uint32_t backend;           /* 0 automatic (default), 1 Vulkan, 2 DX12, 3 Metal, 4 OpenGL */
    uint32_t tensor_cores;      /* 1 = cooperative-matrix kernels on NVIDIA over Vulkan (default), 0 = portable only */
    uint32_t autotune;          /* 1 = time conv kernels per shape when a session is built (default), 0 = fixed */
    const char* adapter;        /* NULL = the high-performance GPU (default); "#1", "10de:2803", "4060", "low-power";
                                   ABI 1.15: "luid:<16 hex>" (Windows), "uuid:<32 hex>" (Vulkan): fh_adapters_json */
    uint32_t precision;         /* 0 automatic (default: f16 where the GPU has shader-f16, else f32), 1 f16, 2 f32 */
    const char* tune_cache;     /* NULL (default) or a directory: autotune results persist there, timed once per GPU / driver */
    uint32_t compact_memory;    /* 1 = small allocator blocks (default) */
    const char* dxc_path;       /* Windows DX12: directory or path of dxcompiler.dll (dxil.dll beside it). NULL (default) =
                                   beside this library, then the DLL search path; without it FXC: slow compiles, no f16 */
} FhEngineOptions;

int          fh_engine_options_init(FhEngineOptions* out, size_t size);      /* 0, or -1 for a size it does not know */
FhEngineOptions fh_engine_options_default(void);                              /* deprecated: fh_engine_options_init */
FhEngine*    fh_engine_create(const FhEngineOptions* options);               /* NULL options = the defaults */
void         fh_engine_destroy(FhEngine* engine);                             /* after its sessions and streams */
/* JSON {"name","class":"tc-f16"|"portable-f16"|"portable-f32","tensor_cores","timestamps","bgra_storage",
 *       "shader_compiler":"dxc"|"fxc"|null (DX12 only)}; bytes or -1 */
int          fh_engine_info(const FhEngine* engine, char* buf, size_t cap);
/* JSON: the device, kernels compiled so far, autotune entries, tensor bytes; bytes written or -1 */
int          fh_engine_report_json(const FhEngine* engine, char* buf, size_t cap);

FhModel*     fh_model_load(const char* dir);                /* graph.json, flyhighfg.json, flyhighfg.bin in dir */
FhModel*     fh_model_from_bytes(const uint8_t* graph_json, size_t graph_len, const uint8_t* manifest_json, size_t manifest_len,
                                 const uint8_t* weights, size_t weights_len);
void         fh_model_destroy(FhModel* model);
/* JSON {"name","train_step","graph_ops","tensors","render_sampling","format_version"}; bytes written or -1 */
int          fh_model_info(const FhModel* model, char* buf, size_t cap);

typedef struct FhSessionOptions {
    uint32_t size;              /* sizeof the struct as the host built it: fh_session_options_init sets it */
    uint32_t width, height;     /* frame size (>= 64 x 64) */
    uint32_t internal_w, internal_h;   /* network resolution; 0,0 = automatic (480-line rung above 960 px, else the frame) */
    uint32_t k;                 /* fine-flow iterations 1..3; 0 = auto (default, ABI 1.7): a stream times 2 and keeps them
                                   within precise_budget_ms, else 1 */
    uint32_t repair;            /* periodic-structure repair: 0 off (default from ABI 1.7), 1 safe, 2 aggressive (drawn content) */
    uint32_t render;            /* 0 = the model's sampler (default), 1 = bilinear, 2 = bicubic */
    uint32_t keep_static;       /* 1 = static protection: pixels unchanged for static_frames frames (HUD, logos) are kept */
    uint32_t static_frames;     /* unchanged source frames before a pixel is protected (default 8) */
    uint32_t static_tolerance;  /* largest change, 0..255 levels, still counted as unchanged (default 4) */
    uint32_t fast_render;       /* 1 = render from the source textures (same quality, cheaper per generated frame) */
    uint32_t linear_t;          /* 1 = with fast_render: the t-dependent network once per pair, phases scaled linearly */
    uint32_t keep_maps;         /* 1 = keep the repair maps after the pair (the Stream's cadence; raises repair to 1) */
    uint32_t protection_mask;   /* 1 = the host paints pixels never interpolated (fh_session_write_mask), with or without keep_static */
    const char* tune;           /* NULL or the autotune table text for this device and size */
    uint32_t nearest_source;    /* 1 = where the two warps disagree over a region, the nearer source frame alone (exact render only) */
    uint32_t precise_motion;    /* 1 = above 960 px, motion on 400 lines refined on 800 (more GPU time per pair); 2 = auto
                                   (ABI 1.6): a stream keeps it when its pair fits precise_budget_ms, measured at fh_stream_warm_up (refined twice
                                   instead of three times when only that fits) */
    double   precise_budget_ms; /* precise_motion 2 or k 0: the most GPU ms a source frame of a 60 fps source may cost
                                   at x2, pair stage, t-dependent network and one frame (0 = the default, 6; ABI 1.6);
                                   source_fps and factor say what the source and the output are */
    uint32_t precise_iterations; /* refinements of precise motion 1..3, 0 = three; precise_motion 2 starts there and steps
                                    down (ABI 1.8): a host that remembers the stage a device kept skips timing the ones above */
    uint32_t skip_refine;       /* 1 = leave the residual head of the t-dependent network out: cheaper on slow GPUs, a
                                   little softer on drawn content (ABI 1.9; 0 runs it, the default) */
    uint32_t static_cell;       /* 2 = static protection tests and keeps cells of 2 x 2 pixels: a quarter of its GPU time,
                                   fast_render only, no protection_mask (ABI 1.10; 0 or 1 = each pixel, the default) */
    uint32_t blend;             /* where the two warps disagree (ABI 1.11): 0 = FH_V1, a region takes one source by the
                                   visibility vote around it, with linear_t the nearer one off the middle (needs
                                   fast_render, else 2; the default); 1 = decisive, each pixel its own; 2 = soft,
                                   weighted by visibility (a stream in video mode keeps 2) */
    uint32_t skip_pin;          /* 1 = no FH_Pin: with fast_render, pixels that stand on the screen while the world
                                   behind them moves keep the sources' mean (ABI 1.11; 0 keeps it, the default; a
                                   stream in video mode leaves it out) */
    uint32_t contrail;          /* FH_Contrail, models that bend the motion path (ABI 1.11): 0 = the bend, a learned one
                                   faded out on large moves while the camera warp is on (the default); 1 = always;
                                   2 = off (a stream in video mode leaves it out) */
    uint32_t factor;            /* precise_motion 2 or k 0: the frames shown per source frame; a stage's cost counts its
                                   factor - 1 in-betweens (ABI 1.14; 0 = 2, the default) */
    uint32_t static_anchor;     /* FH_Anchor, with keep_static and fast_render (ABI 1.15, in the place of 1.14's reserved
                                   field): 0 = auto (the default), all of it where precise_motion 2 or k 0 time it,
                                   the stage search giving the hold and then FH_Anchor up before a smaller network,
                                   and with fixed settings or in a Core session the dense contours only; 1 = all of it
                                   (overlays the world shows through by their dense contours, text, digits and
                                   crosshairs cell by cell), never given up; 2 = the dense contours only; 3 = off */
    double   source_fps;        /* precise_motion 2 or k 0: the source's frame rate; the budget follows its frame
                                   interval, precise_budget_ms at 60 fps (ABI 1.14; 0 = 60, the default) */
    uint32_t frame_format;      /* the texels of the frames in and out (ABI 1.15): 0 = rgba8 (the default), 1 = rgba16float,
                                   2 = rgb10a2unorm (where the device writes it from a compute shader); HDR frames need
                                   fast_render and repair 0 or 1, the imports take the same format */
    uint32_t encoding;          /* what the values mean (ABI 1.15): 0 = sRGB (the default; rgba16float may go past 1.0),
                                   1 = linear scRGB (rgba16float only), 2 = PQ BT.2020 */
    float    sdr_white;         /* where SDR white sits (ABI 1.15): linear frames its value (1.0 = 80 nits; a Windows HDR
                                   desktop: SDR white level / 80), PQ frames nits; 0 = 1.0 and 203 nits (the default) */
    float    headroom;          /* how far the content goes above SDR white, in times it (ABI 1.15; 0 = 16, the default);
                                   1 = SDR content in an HDR format, treated exactly as SDR frames */
    uint32_t crosswind;         /* FH_Crosswind (ABI 1.15): 1 = with fast_render and linear_t, rows alike scrolled more
                                   than a row a frame (a list, text) take the shift of the whole picture the regions
                                   around them agree on; 0 = off, the default */
    uint32_t vernier;           /* FH_Vernier (ABI 1.15): 1 = with fast_render and linear_t, the motion moved by a
                                   step of a fraction of a pixel where the warped frames still differ; 0 = off, the
                                   default */
} FhSessionOptions;

int          fh_session_options_init(FhSessionOptions* out, size_t size, uint32_t width, uint32_t height);
FhSessionOptions fh_session_options_default(uint32_t width, uint32_t height);   /* deprecated: fh_session_options_init */
FhSession*   fh_session_create(const FhEngine* engine, const FhModel* model, const FhSessionOptions* options);
void         fh_session_destroy(FhSession* session);                          /* as fh_stream_destroy */
int          fh_session_add_input(FhSession* session);                        /* the new slot's index, or -1 */
int          fh_session_add_output(FhSession* session);
int          fh_session_write_rgba(const FhSession* session, uint32_t slot, const uint8_t* rgba, size_t len);
int          fh_session_write_mask(const FhSession* session, const uint8_t* mask, size_t len);   /* width * height bytes, 0 interpolates; from the next pair */
/* waits for the GPU; bytes written (width * height * 4; HDR frames their texels) or -1 */
int          fh_session_read_rgba(const FhSession* session, uint32_t slot, uint8_t* buf, size_t cap);
int          fh_session_pair(const FhSession* session, uint32_t a, uint32_t b);    /* the motion of the interval (a, b) */
int          fh_session_mid(const FhSession* session, float t, uint32_t out);      /* phase t of the last pair into out */
int          fh_session_generate(const FhSession* session, uint32_t a, uint32_t b, float t, uint32_t out);
/* GPU time in ms: 1 = measured (ms filled), 0 = no timestamp queries on this device, -1 = error */
int          fh_session_pair_timed(const FhSession* session, uint32_t a, uint32_t b, double* ms);
int          fh_session_mid_timed(const FhSession* session, float t, uint32_t out, double* ms);
int          fh_session_warm_up(FhSession* session);                          /* compile every kernel before the first frame */
/* Windows: a D3D11 texture shared through an NT handle (D3D11_RESOURCE_MISC_SHARED_NTHANDLE) becomes an input slot of the
 * session without a copy (DX12 engine from ABI 1.5, or Vulkan with VK_KHR_external_memory_win32); the slot, or -1
 * (elsewhere always -1).
 * Import before the first D3D11 write and before fh_*_warm_up: NVIDIA's driver counts a texture written before the
 * import twice in the process's video memory, and the warm-up then runs on the imported slots instead of its own. */
int          fh_session_import_d3d11(FhSession* session, const FhEngine* engine, intptr_t handle, uint32_t width, uint32_t height);
/* ABI 1.3, Windows: a shared D3D11 texture as an output slot; fh_session_mid writes into it, no copy. rgba8unorm,
 * created with D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE; the slot, or -1. D3D11 reads it after the
 * engine wrote it: fh_vk_signal on a fence from fh_d3d11_fence_import, then ID3D11DeviceContext4::Wait. */
int          fh_session_import_output_d3d11(FhSession* session, const FhEngine* engine, intptr_t handle, uint32_t width, uint32_t height);
int          fh_session_report_json(const FhSession* session, char* buf, size_t cap);

typedef struct FhStreamOptions {
    uint32_t size;              /* sizeof the struct as the host built it: fh_stream_options_init sets it */
    uint32_t mode;              /* 0 realtime (default), 1 video (one frame of lookahead) */
    uint32_t cadence;           /* video: 1 = re-time elements animated on 2s (anime) */
    double   scene_cut;         /* mean-difference threshold (0..1) above which a pair is tested for a cut; 0 = never (default 0.06) */
    uint32_t held_frames;       /* 1 = detect repeated frames (default 0) */
    double   held_mean, held_max;   /* their thresholds; 0 = the defaults 0.0033 / 0.06 */
    uint32_t inputs, outputs;   /* slots created up front (default 4 / 4; 8 MB each at 1080p): a host that imports
                                   its own textures sets 0 and adds what it needs */
} FhStreamOptions;

typedef struct FhClassification {
    uint32_t kind;              /* 0 motion, 1 scene cut, 2 held frame */
    float    mean, max;         /* mean and largest per-cell difference, 0..1 */
    uint32_t black;             /* 1 = the frames are identical */
    double   motion;            /* the Pacer's motion units (0..765) */
} FhClassification;

typedef struct FhPush {
    uint32_t ready;             /* 1 = an interval can be generated now */
    int32_t  base_slot;         /* the real frame that starts it (present it unless fh_stream_real_replaced) */
    uint32_t stats_pending;     /* 1 = fh_stream_resolve_stats before generating (video + cadence) */
    double   start_pts, end_pts;
} FhPush;

int          fh_stream_options_init(FhStreamOptions* out, size_t size);
FhStreamOptions fh_stream_options_default(void);                              /* deprecated: fh_stream_options_init */
FhStream*    fh_stream_create(const FhEngine* engine, const FhModel* model, const FhSessionOptions* session, const FhStreamOptions* options);
void         fh_stream_destroy(FhStream* stream);                             /* waits for the GPU's work so far: its memory is free on return */
int          fh_stream_add_input(FhStream* stream, const FhEngine* engine);
int          fh_stream_add_output(FhStream* stream, const FhEngine* engine);
/* the slot to write the next frame into: never one the stream still reads nor one of the n slots in in_use; -1 = add inputs */
int          fh_stream_next_input(FhStream* stream, const uint32_t* in_use, size_t n);
int          fh_stream_write_rgba(const FhStream* stream, const FhEngine* engine, uint32_t slot, const uint8_t* rgba, size_t len);
int          fh_stream_write_mask(const FhStream* stream, const FhEngine* engine, const uint8_t* mask, size_t len);
/* the pair (previous, slot) before pushing it, waiting for the GPU: 1 = out filled, 0 = take it as motion, -1 = error */
int          fh_stream_classify(FhStream* stream, const FhEngine* engine, uint32_t previous, uint32_t slot, FhClassification* out);
/* the newest frame is in slot with timestamp pts (the host's units, usually media ms): runs its pair; 0 / -1 */
int          fh_stream_push(FhStream* stream, const FhEngine* engine, uint32_t slot, double pts, FhPush* out);
/* fh_stream_push for a frame nothing will be generated before (fh_pacer_wants_pair returned 0): the pair stage is left
 * out, out->ready is 0 and fh_stream_generate writes nothing until the next push; in video mode this is fh_stream_push */
int          fh_stream_push_idle(FhStream* stream, const FhEngine* engine, uint32_t slot, double pts, FhPush* out);
/* ABI 1.12: the pair stage of the pushes from now on cut into n slices (0 or 1 = whole, the default; realtime, video
 * mode pushes whole), so the host's presents go between them: fh_stream_push submits the first, fh_stream_slice one
 * more per display tick after the present (returns the slices left, 0 = the pair is all submitted: then
 * fh_pacer_pair_ready). Anything else run on the stream first submits the slices left; frames are those of a whole
 * pair. n comes from fh_pacer_pair_slices */
int          fh_stream_set_pair_slices(FhStream* stream, uint32_t n);
int          fh_stream_slice(FhStream* stream);
int          fh_stream_slices_left(const FhStream* stream);
int          fh_stream_resolve_stats(FhStream* stream, const FhEngine* engine);
int          fh_stream_real_replaced(const FhStream* stream);
/* phase t of the current interval into out: 1 = written, 0 = the source frame is enough, -1 = error */
int          fh_stream_generate(FhStream* stream, const FhEngine* engine, float t, uint32_t out);
int          fh_stream_read_rgba(const FhStream* stream, const FhEngine* engine, uint32_t out, uint8_t* buf, size_t cap);
int          fh_stream_warm_up(FhStream* stream, const FhEngine* engine);
int          fh_stream_import_d3d11(FhStream* stream, const FhEngine* engine, intptr_t handle, uint32_t width, uint32_t height);   /* as fh_session_import_d3d11 */
int          fh_stream_import_output_d3d11(FhStream* stream, const FhEngine* engine, intptr_t handle, uint32_t width, uint32_t height);   /* ABI 1.3, as fh_session_import_output_d3d11 */
/* ABI 1.3: release a slot (the engine's texture, or its hold on an imported one: an import keeps the memory counted
 * in the process until then); the next slot added takes its index, fh_stream_next_input skips it meanwhile.
 * -1 for an input the stream still reads (one of the last frames pushed); the host keeps the slots it presents. */
int          fh_stream_remove_input(FhStream* stream, const FhEngine* engine, uint32_t slot);
int          fh_stream_remove_output(FhStream* stream, const FhEngine* engine, uint32_t out);
int          fh_stream_reset(FhStream* stream);                               /* seek, decoder gap */
/* camera warp, experimental (ARCHITECTURE.md): mouse counts at t, on the clock of push's pts (then arrival times in
 * host ms); the first call starts it. warp: the frame about to be presented at now (input slot, or output slot when
 * output is 1) turned by the mouse motion since, into output slot out: 1 = present out, 0 = off, present the frame
 * as it is */
int          fh_stream_mouse(FhStream* stream, const FhEngine* engine, double t, double dx, double dy);
int          fh_stream_set_mouse_captured(FhStream* stream, uint32_t captured);
int          fh_stream_warp(FhStream* stream, const FhEngine* engine, uint32_t output, uint32_t slot, uint32_t out, double now);

/* the camera warp's options (docs/options.md), set at any time; before the first mouse input they wait for it */
typedef struct FhWarpOptions {
    uint32_t size;              /* sizeof the struct as the host built it: fh_warp_options_init sets it */
    uint32_t lock_confirm;      /* moving pairs in a row that lock a block before the render keeps it (1..255, default 2) */
    double hfov_deg;            /* the game's horizontal field of view, 10..170 (default 106); the zoomed one while a scope is up */
    float lock_margin;          /* a block is locked when standing still explains it better than the turn by this (default 6/255) */
    float lock_rel;             /* and by this share of the turned difference (default 0.3); higher locks fewer blocks */
    float lock_still;           /* and its difference in place stays under this (default 4/255) */
    float lock_still_rel;       /* and under this share of the turned difference (default 0.25) */
    uint32_t middles;           /* 1 = with fast_render, a generated frame is drawn from the camera the mouse had at its own
                                   moment instead of the blend of its sources' cameras (ABI 1.11; default 0) */
    uint32_t reserved;          /* 0 */
} FhWarpOptions;

int          fh_warp_options_init(FhWarpOptions* out, size_t size);
int          fh_stream_set_warp_options(FhStream* stream, const FhEngine* engine, const FhWarpOptions* options);
int          fh_stream_report_json(const FhStream* stream, char* buf, size_t cap);

/* Pacer: the engine's scheduler for a host with its own display loop (ARCHITECTURE.md).
 * Pure logic, no clock: every call takes `now`, the host's monotonic milliseconds. Per display tick call
 * fh_pacer_tick, present what it says, generate the requests (fh_pacer_requests) through the stream and report
 * each with fh_pacer_generated. Per source frame, once its kind is known, call fh_pacer_source_frame, generate the
 * requests it returns, then push the frame: with fh_stream_push when fh_pacer_wants_pair says the new pair will be
 * generated from, with fh_stream_push_idle when not. Frames are the host's own ids (slot indices). A host that ticks
 * on another thread may get a request for the new pair between fh_pacer_source_frame and that push: hold it until
 * the push, do not drop it. After the push, fh_pacer_pair_ready (ABI 1.2) gives the requests from the new pair that
 * are due soon at once instead of with the next tick: generate them like a tick's. */
typedef struct FhPacerOptions {
    uint32_t size;              /* sizeof the struct as the host built it: fh_pacer_options_init sets it */
    uint32_t mode;              /* 0 auto (default), 1 a fixed factor, 2 the display's rate, 3 target_fps */
    uint32_t factor;            /* mode 1: presentations per source frame, 1..32 */
    double   target_fps;        /* mode 3 */
    uint32_t max_factor;        /* ceiling of auto, 1..32 (default 8; past 8 raise queue_capacity too) */
    double   fps_limit;         /* auto capped at this rate, 0 = none */
    uint32_t lookahead;         /* 1 = the generated interval is one frame back (video mode of the stream) */
    uint32_t limit_to_display;  /* 1 (default) = the refresh rate is a ceiling; 0 = generate above it */
    uint32_t fill_display;      /* mode 2: 1 = fill the whole panel rate instead of leaving the headroom */
    double   display_headroom;  /* share of the refresh rate the planner may use (0.97) */
    double   compute_budget;    /* share of the source interval the GPU may spend per interval (0.9) */
    double   delay_floor_ms, delay_max_ms;        /* presentation delay window (60, 180) */
    double   lateness_intervals;                  /* how late a frame may still be shown, in output intervals (3) */
    uint32_t queue_capacity;                      /* pending presentations (24) */
    double   pressure_tau_ms;                     /* drop pressure memory (300) */
    double   penalty_up, penalty_burst, penalty_min_gap_ms;   /* AIMD thresholds (1.2, 3, 500) */
    uint32_t penalty_max;                         /* steps auto may lose (3) */
    double   recovery_after_ms;                   /* clean time before auto recovers a step (6000) */
    double   stall_window_ms, stall_rate_limit;   /* drops within the window after a host stall are exempt (20, 4 per 2 s) */
    double   settle_ms;                           /* drops exempt after fh_pacer_mode_change (1200) */
    uint32_t motion_adaptive;                     /* 1 (default) = fewer mids on fast scenes */
    double   min_present_interval_ms;             /* the host's present spacing limit (0; Firefox 7) */
    double   playback_rate;                       /* media seconds per wall second (1) */
    double   mid_cost_seed_ms, pair_cost_seed_ms; /* assumed GPU costs until measured (10, 4) */
    uint32_t gpu_timestamps;                      /* 1 (default) = the host measures GPU time, probes make sense */
    uint32_t low_latency;                         /* 1 = games: the least presentation delay that still fits the work */
    double   spread;                              /* ABI 1.4, low_latency: share of an interval the in-betweens take
                                                     (1); ABI 1.15: 0 = auto */
    uint32_t slice_pair;                          /* ABI 1.12: 1 = the host submits a pair over 1.5 ticks in slices
                                                     (fh_pacer_pair_slices); 0 (default) = whole */
    uint32_t uneven_source;                       /* ABI 1.13, low_latency: a source whose frames come unevenly, 0
                                                     (default) fast: the least delay, the pictures as uneven as the
                                                     frames; 1 even: an even grid, about a source interval more delay */
    uint32_t half_rate;                           /* ABI 1.15, low_latency: auto for a source near half the display's
                                                     rate, 0 (default) smooth: x2 kept, with the in-betweens the ticks
                                                     have room for; 1 fast: x1 kept, the least delay */
    uint32_t timestamps;                          /* ABI 1.15: what pts is, 0 (default) content: the moment the picture
                                                     shows; 1 arrival: the moment the frame came, the pacer works out
                                                     the moment it shows (a capture host that cannot tell whether the
                                                     game holds a frame limiter) */
} FhPacerOptions;

typedef struct FhSourceFrame {
    uint32_t id;                /* the host's id of the frame (a slot index) */
    double   pts_ms;            /* media or capture time */
    uint32_t kind;              /* 0 motion, 1 scene cut, 2 held frame */
    uint32_t has_motion;        /* 1 = `motion` is set (the pair's mean difference in 0..765 units) */
    double   motion;
    uint32_t skipped;           /* frames the host knows it missed before this one */
} FhSourceFrame;

typedef struct FhRequest {
    uint64_t id;
    uint32_t previous, current; /* the pair: phase t of (previous, current) */
    float    t;
    double   due_ms;            /* wanted on screen at */
    uint32_t retime;            /* 1 = the interval's real slot re-timed (t 0); the stream may say the source is enough: fh_pacer_skipped */
    uint32_t probe;             /* 1 = run whatever the budget says, so the cost sample teaches the controller */
} FhRequest;

typedef struct FhTick {
    uint32_t has_present;       /* 1 = show frame_kind / frame_id now */
    uint32_t frame_kind;        /* 0 = one of the host's source frames, 1 = an output slot */
    uint32_t frame_id;
    double   due_ms, late_ms;
    uint32_t mid;               /* 1 = a generated frame */
    uint32_t fallback;          /* 1 = the generated frame was not there in time; this is its anchor */
    uint32_t factor;            /* the factor in force */
    uint32_t dropped;           /* frames skipped on this tick */
    uint32_t requests;          /* frames to generate now: fh_pacer_requests */
} FhTick;

int          fh_pacer_options_init(FhPacerOptions* out, size_t size);
FhPacerOptions fh_pacer_options_default(void);                                /* deprecated: fh_pacer_options_init */
FhPacer*     fh_pacer_create(const FhPacerOptions* options);                 /* NULL options = the defaults */
void         fh_pacer_destroy(FhPacer* pacer);
int          fh_pacer_set_options(FhPacer* pacer, double now, const FhPacerOptions* options);   /* live; 0 / -1 */
int          fh_pacer_tick(FhPacer* pacer, double now, FhTick* out);          /* 0 / -1 */
/* ABI 1.4, for a host that presents at any moment (tearing, variable refresh): between ticks, what is due now, like
 * fh_pacer_tick. Poll after fh_pacer_generated and at fh_pacer_next_due, and keep calling fh_pacer_tick every tick */
int          fh_pacer_poll(FhPacer* pacer, double now, FhTick* out);          /* 0 / -1 */
/* ABI 1.4: when to poll next unless a frame is generated before (may be past); INFINITY with nothing queued, NaN on error */
double       fh_pacer_next_due(const FhPacer* pacer);
/* returns how many requests must be generated before the pair changes (fh_pacer_requests), or -1 */
int          fh_pacer_source_frame(FhPacer* pacer, double now, const FhSourceFrame* frame);
/* copies the requests of the last tick / source_frame into buf (at most cap); returns how many there are in all: more
 * than cap means some were not copied, call again with a larger buf */
int          fh_pacer_requests(const FhPacer* pacer, FhRequest* buf, size_t cap);
int          fh_pacer_generated(FhPacer* pacer, double now, uint64_t request, uint32_t output);   /* generated into output slot */
int          fh_pacer_skipped(FhPacer* pacer, uint64_t request);             /* the source frame is enough */
/* until when generating a request is still worth it (host ms, ABI 1.1); -1 once the pacer no longer waits for it.
 * An in-between reported generated by then is shown, until the entry after it is due, so later than its due_ms;
 * a re-time (retime 1, video) only until the source frame it replaces is shown, which can be before its due_ms. A
 * host that saves GPU time drops a request past this, not past due_ms */
double       fh_pacer_request_deadline(const FhPacer* pacer, uint64_t request);
/* after fh_pacer_source_frame and the push of that frame: requests from the new pair due soon (fh_pacer_requests), -1 */
int          fh_pacer_pair_ready(FhPacer* pacer, double now);
/* after fh_pacer_source_frame: 1 = the pair that frame closed will be generated from, 0 = not (a cut, a held frame,
 * a factor of 1: fh_stream_push_idle), -1 = error */
int          fh_pacer_wants_pair(const FhPacer* pacer);
/* ABI 1.12, after fh_pacer_source_frame: the slices to cut the new pair into (fh_stream_set_pair_slices), 1 = whole;
 * above 1 the pair's in-betweens wait for fh_pacer_pair_ready after the last slice (at the latest a tick later), -1 */
int          fh_pacer_pair_slices(const FhPacer* pacer);
/* stage 0 pair, 1 mid, 2 present; 1 = taken, 0 = ignored inside the settle window (measure again), -1 = error */
int          fh_pacer_cost_sample(FhPacer* pacer, double now, uint32_t stage, double ms);
int          fh_pacer_host_stall(FhPacer* pacer, double now, double ms);
int          fh_pacer_mode_change(FhPacer* pacer, double now);               /* fullscreen, resize: a settle window */
int          fh_pacer_reset(FhPacer* pacer, double now);                     /* seek, new source */
int          fh_pacer_report_json(const FhPacer* pacer, char* buf, size_t cap);   /* bytes written or -1 */
int          fh_pacer_record(FhPacer* pacer, const char* host);                /* record the calls from now on as trace v1 */
int          fh_pacer_trace_json(const FhPacer* pacer, char* buf, size_t cap);    /* the recording; bytes written or -1 */

typedef struct FhOptions {
    uint32_t size;              /* sizeof the struct as the host built it: fh_options_init sets it */
    uint32_t width, height;     /* frame size (>= 64 x 64) */
    uint32_t k;                 /* fine-flow iterations 1..3; 0 = auto (default): 2, or 1 on the coarse level of precise motion, at most the model's default_K (ABI 1.7) */
    uint32_t internal_w, internal_h;   /* network resolution; 0,0 = automatic (480-line rung above 960 px, else the frame) */
    uint32_t mode;              /* 0 realtime (default), 1 video (one frame of lookahead) */
    uint32_t repair;            /* periodic-structure repair: 0 off (default from ABI 1.7), 1 safe, 2 aggressive (drawn content) */
    uint32_t cadence;           /* video mode only: 1 = re-time elements animated on 2s (default 0) */
    uint32_t render_sampling;   /* 0 = the model's (default), 1 = bilinear, 2 = bicubic */
    uint32_t keep_static;       /* 1 = static protection: pixels unchanged for static_frames frames (HUD, logos) are kept */
    uint32_t static_frames;     /* unchanged source frames before a pixel is protected (default 8; 0 = default) */
    uint32_t static_tolerance;  /* largest change, 0..255 levels, still counted as unchanged (default 4) */
    uint32_t fast_render;       /* 1 = render from the source textures (same quality, cheaper per generated frame) */
    uint32_t linear_t;          /* 1 = with fast_render: the t-dependent network once per pair, phases scaled linearly */
    uint32_t blend;             /* realtime (ABI 1.11): as FhSessionOptions.blend; 0 = FH_V1 (the default) */
    uint32_t skip_pin;          /* realtime (ABI 1.11): as FhSessionOptions.skip_pin; 0 keeps FH_Pin (the default) */
    uint32_t contrail;          /* realtime (ABI 1.11): as FhSessionOptions.contrail; a generator has no camera warp,
                                   so 0 (the default) bends as 1 does */
} FhOptions;

int          fh_options_init(FhOptions* out, size_t size, uint32_t width, uint32_t height);
FhOptions    fh_options_default(uint32_t width, uint32_t height);            /* deprecated: fh_options_init */
FhGenerator* fh_generator_create(const FhEngine* engine, const FhModel* model, const FhOptions* options);
void         fh_generator_destroy(FhGenerator* generator);                    /* as fh_stream_destroy */
/* pushes until the first push that queues frames: 1 (realtime: the source frame itself) or 3 (video: lookahead) */
int          fh_generator_warmup(const FhGenerator* generator);
/* push one source frame; returns the number of output frames now queued (pop them before the next push), or -1 */
int          fh_generator_push(FhGenerator* generator, const uint8_t* rgba, size_t len, uint32_t factor);
/* realtime: push one source frame and queue the in-betweens at the n phases in (0, 1), in that order, then the frame
 * itself (the first push queues only the frame); returns as fh_generator_push, -1 in video mode or for a phase
 * outside (0, 1) (ABI 1.11) */
int          fh_generator_push_at(FhGenerator* generator, const uint8_t* rgba, size_t len, const float* phases,
                                  size_t n);
/* pop the next output frame into rgba (cap >= width*height*4); 1 = frame written (phase / real filled, either may be
 * NULL), 0 = queue empty, -1 = error */
int          fh_generator_pop(FhGenerator* generator, uint8_t* rgba, size_t cap, float* phase, int* real);

/* Vulkan interop: frames from the host's own Vulkan device (Windows, Linux).
 * The host exports memory and semaphores on the same GPU (compare its deviceUUID with fh_engine_vulkan_interop's):
 * NT handles on Windows (OPAQUE_WIN32), file descriptors on Linux (OPAQUE_FD; owned by the engine once imported).
 * Frames cross as RGBA8 rows of fh_vk_row_pitch(width) bytes in buffers: a dedicated allocation for a buffer with
 * TRANSFER_SRC | TRANSFER_DST usage, imported with the exporter's allocation size and memory type index.
 * copy_in waits on a semaphore before the engine reads the frame, copy_out signals one after the engine wrote it.
 * Values: a timeline semaphore takes the value to wait for / signal (above 0); a binary one takes 0 and needs its
 * signal submitted before the wait. */
typedef struct FhVkBuffer FhVkBuffer;
typedef struct FhVkSemaphore FhVkSemaphore;
typedef struct FhVkMemory {
    intptr_t handle;
    uint64_t allocation_size;
    uint32_t memory_type_index;
} FhVkMemory;

int            fh_engine_vulkan_interop(const FhEngine* engine, uint8_t* uuid);   /* 1 supported (uuid: 16 bytes or NULL), 0 not, -1 */
uint32_t       fh_vk_row_pitch(uint32_t width);
FhVkBuffer*    fh_vk_buffer_import(const FhEngine* engine, const FhVkMemory* memory, uint64_t size);
void           fh_vk_buffer_destroy(FhVkBuffer* buffer);
FhVkSemaphore* fh_vk_semaphore_import(const FhEngine* engine, intptr_t handle, uint32_t timeline);
/* ABI 1.3, Windows: a shared ID3D11Fence (D3D11_FENCE_FLAG_SHARED, its NT handle) as a timeline semaphore, or on the
 * DX12 engine (ABI 1.5) as a D3D12 fence, for fh_vk_signal: no Vulkan device on the host's side. */
FhVkSemaphore* fh_d3d11_fence_import(const FhEngine* engine, intptr_t handle);
void           fh_vk_semaphore_destroy(FhVkSemaphore* semaphore);                  /* waits for the engine's queue */
int            fh_vk_signal(const FhEngine* engine, const FhVkSemaphore* semaphore, uint64_t value);   /* nothing copied */
int            fh_stream_copy_in(FhStream* stream, const FhEngine* engine, uint32_t slot, const FhVkBuffer* buffer, uint32_t bytes_per_row, const FhVkSemaphore* wait, uint64_t value);
int            fh_stream_copy_out(const FhStream* stream, const FhEngine* engine, uint32_t out, const FhVkBuffer* buffer, uint32_t bytes_per_row, const FhVkSemaphore* signal, uint64_t value);
int            fh_session_copy_in(FhSession* session, const FhEngine* engine, uint32_t slot, const FhVkBuffer* buffer, uint32_t bytes_per_row, const FhVkSemaphore* wait, uint64_t value);
int            fh_session_copy_out(const FhSession* session, const FhEngine* engine, uint32_t out, const FhVkBuffer* buffer, uint32_t bytes_per_row, const FhVkSemaphore* signal, uint64_t value);

/* ABI 1.15: what a host of a capture, a player or a game stream asks around its frames (docs/integration.md, "The GPU
 * and what it costs"). */

/* the engine's release version ("0.25.1"), static */
const char*  fh_version(void);
/* the kind of the last failed call on this thread, 0 before the first failure */
#define FH_ERROR_FAILED            1
#define FH_ERROR_BUFFER_TOO_SMALL  2   /* a JSON call's buf: call again with a larger one (the message has the size) */
#define FH_ERROR_DEVICE_LOST       3   /* fh_engine_lost: destroy everything made on the engine, then the engine */
int          fh_last_error_code(void);
/* JSON array: the adapters fh_engine_create tries with these options (NULL = defaults), in that order, each next one
 * only when the one before makes no device: {"selector","name","backend","device_type","vendor","device","luid",
 * "uuid"}; selector picks it as FhEngineOptions.adapter ("luid:<16 hex>" on Windows, "uuid:<32 hex>" for Vulkan
 * elsewhere). fh_engine_info adds "adapter" (the same entry for the one in use) and "skipped" ({"name","backend",
 * "reason"} for each adapter tried before it). Bytes or -1 */
int          fh_adapters_json(const FhEngineOptions* options, char* buf, size_t cap);
/* 1 = the device is lost (a driver reset, a GPU removed): destroy the streams, sessions, generators and the engine,
 * create a new engine. 0 = it works, -1 error. Asks the device without waiting; once the loss is known every call
 * given this engine fails with FH_ERROR_DEVICE_LOST */
int          fh_engine_lost(const FhEngine* engine);

typedef struct FhCosts {
    double   pair_ms;           /* GPU ms of the pair stage with the work once a pair before its first in-between
                                   (linear_t: the t-dependent network), once per source frame; NaN = not measured */
    double   mid_ms;            /* GPU ms of one in-between; NaN the same */
    uint64_t bytes;             /* GPU memory the stream reserves: its plans and the slots it made */
} FhCosts;

/* what a stream of the model with these options would cost on this device, without opening it: the times a stream of
 * the same options measured here (fh_stream_measure_costs, fh_stream_gpu_times; with tune_cache remembered across
 * runs), the memory by building its plans and freeing them; stream options NULL = defaults. 0 / -1 (options the
 * device cannot hold fail as fh_stream_create would) */
int          fh_engine_estimate(const FhEngine* engine, const FhModel* model, const FhSessionOptions* session,
                                const FhStreamOptions* options, FhCosts* out);
/* after fh_stream_warm_up, before the first real frame: times the pair stage and one in-between (about half a second
 * of GPU work, waited for), remembers them for fh_engine_estimate, ends with fh_stream_reset. 0 / -1 */
int          fh_stream_measure_costs(FhStream* stream, const FhEngine* engine, FhCosts* out);

typedef struct FhGpuTimes {
    double   pair_ms;           /* GPU ms of the latest pair stage that came back; NaN before the first */
    double   mid_ms;            /* of the latest in-between */
    uint64_t pairs, mids;       /* how many came back so far: a new sample for fh_pacer_cost_sample when one grew */
} FhGpuTimes;

/* 1 = the stream's pushes and in-betweens go out under timestamp queries from now on (0 = not, the default) */
int          fh_stream_set_gpu_timing(FhStream* stream, uint32_t on);
/* the GPU times of those that have come back, never waiting; 0 / -1 */
int          fh_stream_gpu_times(FhStream* stream, const FhEngine* engine, FhGpuTimes* out);
/* fh_stream_classify without the wait: 1 started, 0 no classifier or every readback in flight (take it as motion),
 * -1 error (also while the one begun before is not back); fh_stream_classified: 1 back (out filled), 0 still on its
 * way (ask on the next tick), -1 error or none */
int          fh_stream_classify_begin(FhStream* stream, const FhEngine* engine, uint32_t previous, uint32_t slot);
int          fh_stream_classified(FhStream* stream, const FhEngine* engine, FhClassification* out);

/* fh_stream_create with a ladder of count models, models[0] first. Under the auto settings (precise_motion 2
 * or k 0) the warm-up walks the stages of all of them, the larger network first and at one size the models in their
 * order, so a cheaper model takes over where the first would step below the network it holds; a model's network is
 * built only when the walk reaches one of its stages. fh_stream_report_json's "model" and "model_index" say which
 * runs. The models stay the host's. */
FhStream*      fh_stream_create_ladder(const FhEngine* engine, const FhModel* const* models, size_t count, const FhSessionOptions* session, const FhStreamOptions* options);
/* fh_engine_estimate for a stream of a ladder: the costs of the model it starts on, the one whose stage a warm-up with
 * these options kept on this device, else models[0]. A ladder stream remembers what it measures under the model that
 * runs, so fh_engine_estimate of that model alone gives the same times. 0 / -1 */
int            fh_engine_estimate_ladder(const FhEngine* engine, const FhModel* const* models, size_t count,
                                         const FhSessionOptions* session, const FhStreamOptions* options, FhCosts* out);
/* what makes a frame new rather than a repeat of the last one the host accepted (pass that one's slot as previous to
 * fh_stream_classify or fh_stream_classify_begin; drop a repeat): the region x, y, w, h in frame pixels (w or h 0 =
 * the whole frame, the default) and, with exact 0..255, every pixel of it compared, a repeat only when no channel
 * differs by more than that many levels (0 for a capture; -1 = the sampled, noise-tolerant test of held_frames, the
 * default). With exact a repeat is kind 2 whether or not held_frames is on. 0 / -1 */
int            fh_stream_set_held_test(FhStream* stream, uint32_t x, uint32_t y, uint32_t w, uint32_t h, int exact);
/* fh_stream_warm_up in steps, for a host that keeps other streams of the engine, or its own loop, going meanwhile:
 * fh_stream_warm_up_begin once (the warm-up runs; 0 / -1), then fh_stream_warm_up_step until it returns 2. A step
 * returns 0 when the GPU still has the run it times (nothing done: call again after other work), 1 when it did a piece
 * (took a stage's pair to time, submitted a timed run or found it back, applied a batch of runs, built the next stage),
 * 2 when the stream is warmed up as fh_stream_warm_up leaves it, with the same stage kept, -1 on error. No step waits
 * on the GPU, and the stream keeps at most one timed run on it, so work submitted between steps waits behind one pair
 * at most; on a device without timestamp queries a timing step waits for its batch. The longest step builds a stage
 * (with autotune it also times the convolution shapes new to the GPU, once per GPU where a tune cache is kept).
 * Until 2 the stream takes no frames (fh_stream_push and fh_stream_generate fail). The threading rule above holds for
 * steps as for any call: a host that locks the engine's group locks it for one step, and uses the other streams of the
 * engine between steps. */
int            fh_stream_warm_up_begin(FhStream* stream, const FhEngine* engine);
int            fh_stream_warm_up_step(FhStream* stream, const FhEngine* engine);
/* fh_stream_measure_costs in steps, as the warm-up above: begin, then step until 2, when out holds the costs */
int            fh_stream_measure_costs_begin(FhStream* stream, const FhEngine* engine);
int            fh_stream_measure_costs_step(FhStream* stream, const FhEngine* engine, FhCosts* out);
/* The kernels compiled on the engine's device so far, a JSON array of names: what a host records after a warm-up to
 * pass to fh_engine_precompile at its next start. Bytes written or -1 (FH_ERROR_BUFFER_TOO_SMALL: call again with more
 * room) */
int            fh_engine_compiled_kernels_json(const FhEngine* engine, char* buf, size_t cap);
/* Compiles the count named kernels not compiled yet (a name compiled already, or unknown to this version, is skipped);
 * how many it compiled, or -1. A first open on a driver that has not seen the engine's kernels compiles them inside
 * fh_stream_create and the warm-up's steps that build a stage. A host that wants no long call passes the names it
 * recorded at an earlier run before fh_stream_create, one name a call with its other work between the calls, until it
 * has passed every name; a call costs the compiles of the names it passes, nothing for one compiled before. */
int            fh_engine_precompile(const FhEngine* engine, const char* const* names, size_t count);

#ifdef __cplusplus
}
#endif
#endif
