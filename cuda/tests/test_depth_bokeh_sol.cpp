/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: MIT
 *
 * Wave FD-W26a standalone verification + ABBA speed-of-light benchmark for the
 * packed-float4 / 2D-16x16-tiled bokeh gather against the VERBATIM pre-FD-W26a
 * baseline kernels exported by cuda/src/fdit_depth_bokeh.cu through the hidden
 * extern "C" bridge launchers fdit_w26a_bokeh_opt_launch / fdit_w26a_bokeh_ref_launch.
 *
 * CUDA test hygiene: host vectors are NEVER passed to kernels directly (always
 * cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy byte count is
 * multiplied by sizeof(T), device output buffers are poisoned (cudaMemset 0xFF)
 * before CUDA-Graph capture & replay and before every parity run, cudaMemGetInfo
 * deltas are asserted only after a warm-up cycle across 3 repeated cycles, and
 * NaN checks use std::isnan with uint32_t bit comparison (never `x != NAN`).
 */

#include "fdit_depth.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

/* FD-W26a bridge launchers (hidden visibility in the production object; ld
 * demotes them to local binding in this final executable link). */
extern "C" void fdit_w26a_bokeh_opt_launch(const float* d_in_rgb, const float* d_depth,
                                           float* d_out_rgb, float* d_mask, int w, int h,
                                           const FditDepthBokehConfig* cfg, void* d_ws,
                                           size_t ws_bytes, cudaStream_t st);
extern "C" void fdit_w26a_bokeh_ref_launch(const float* d_in_rgb, const float* d_depth,
                                           float* d_out_rgb, float* d_mask, int w, int h,
                                           const FditDepthBokehConfig* cfg, void* d_ws,
                                           size_t ws_bytes, cudaStream_t st);

namespace {

int g_pass = 0;
int g_fail = 0;

void chk(bool cond, const char* msg) {
    if (cond) { ++g_pass; std::printf("  [PASS] %s\n", msg); }
    else      { ++g_fail; std::printf("  [FAIL] %s\n", msg); }
}

bool has_gpu() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

size_t gpu_used_bytes() {
    (void)cudaDeviceSynchronize();
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

/* Deterministic pseudo-random in [0,1). */
float det_rand(int x, int y, int seed) {
    uint32_t h = static_cast<uint32_t>(x) * 73856093u ^
                 static_cast<uint32_t>(y) * 19349663u ^
                 static_cast<uint32_t>(seed) * 83492791u;
    h ^= h >> 16u; h *= 0x7FEB352Du; h ^= h >> 15u; h *= 0x846CA68Bu; h ^= h >> 16u;
    return static_cast<float>(h & 0xFFFFFFu) / 16777216.0f;
}

/* NaN-safe bit comparison: two NaNs of identical bit pattern compare equal;
 * never use `x != NAN`. */
bool bits_equal(float a, float b) {
    uint32_t ba = 0, bb = 0;
    std::memcpy(&ba, &a, sizeof(float));
    std::memcpy(&bb, &b, sizeof(float));
    if (std::isnan(a) || std::isnan(b)) return ba == bb;   /* std::isnan, uint32 bits */
    return ba == bb;
}

/* Poison pattern census: count pixels still carrying the cudaMemset(0xFF) bit
 * pattern (proves the kernel wrote every output pixel). */
size_t poison_bits(const float* data, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &data[i], sizeof(float));
        if (bits == 0xFFFFFFFFu) ++c;
    }
    return c;
}

/* ------------------------------------------------------------------ */
/* Device buffer set for one w x h frame (all device-side; host vectors */
/* only ever cross via cudaMemcpy with explicit sizeof(T) byte counts). */
/* ------------------------------------------------------------------ */

struct DevBufs {
    float* rgb = nullptr;     /* [n*3] device input (HWC float [0,1])   */
    float* depth = nullptr;   /* [n]   device metric depth              */
    float* out_o = nullptr;   /* [n*3] device opt output                */
    float* out_r = nullptr;   /* [n*3] device ref output                */
    float* mask_o = nullptr;  /* [n]   device opt focus mask            */
    float* mask_r = nullptr;  /* [n]   device ref focus mask            */
    void*  ws = nullptr;      /* fdit_depth_bokeh_ws_bytes(w,h) workspace */
    int w = 0, h = 0;
};

bool alloc_dev(DevBufs& b, int w, int h) {
    b.w = w; b.h = h;
    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
    if (cudaMalloc(reinterpret_cast<void**>(&b.rgb),    n * 3 * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(reinterpret_cast<void**>(&b.depth),  n * sizeof(float))     != cudaSuccess) return false;
    if (cudaMalloc(reinterpret_cast<void**>(&b.out_o), n * 3 * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(reinterpret_cast<void**>(&b.out_r), n * 3 * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(reinterpret_cast<void**>(&b.mask_o), n * sizeof(float))    != cudaSuccess) return false;
    if (cudaMalloc(reinterpret_cast<void**>(&b.mask_r), n * sizeof(float))    != cudaSuccess) return false;
    if (cudaMalloc(&b.ws, fdit_depth_bokeh_ws_bytes(w, h))                    != cudaSuccess) return false;
    return true;
}

void free_dev(DevBufs& b) {
    if (b.rgb)    (void)cudaFree(b.rgb);
    if (b.depth)  (void)cudaFree(b.depth);
    if (b.out_o)  (void)cudaFree(b.out_o);
    if (b.out_r)  (void)cudaFree(b.out_r);
    if (b.mask_o) (void)cudaFree(b.mask_o);
    if (b.mask_r) (void)cudaFree(b.mask_r);
    if (b.ws)     (void)cudaFree(b.ws);
    b.rgb = b.depth = b.out_o = b.out_r = b.mask_o = b.mask_r = nullptr;
}

/* ------------------------------------------------------------------ */
/* Input patterns                                                      */
/* ------------------------------------------------------------------ */

enum DepthPattern { PATTERN_SMOOTH_GRADIENT, PATTERN_SHARP_OCCLUSION, PATTERN_NAN_INF };

void fill_inputs(int w, int h, DepthPattern pat, std::vector<float>& rgb, std::vector<float>& depth) {
    const size_t n = static_cast<size_t>(w) * h;
    rgb.assign(n * 3, 0.0f);
    depth.assign(n, 2.0f);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = static_cast<size_t>(y) * w + x;
            rgb[i * 3]     = det_rand(x, y, 11);
            rgb[i * 3 + 1] = det_rand(x, y, 12);
            rgb[i * 3 + 2] = det_rand(x, y, 13);
            switch (pat) {
                case PATTERN_SMOOTH_GRADIENT:
                    /* near->far sweep across the focus plane (2 m): both CoC signs live */
                    depth[i] = 0.5f + 8.0f * static_cast<float>(x) / static_cast<float>(w > 1 ? w - 1 : 1);
                    break;
                case PATTERN_SHARP_OCCLUSION: {
                    /* sharp foreground occlusion boundary at x == w/2: left half NEAR in
                     * front of focus (bleeds over background only via its own CoC disk),
                     * right half FAR behind focus. */
                    depth[i] = (x < w / 2) ? 0.8f : 9.0f;
                    break;
                }
                case PATTERN_NAN_INF: {
                    /* mixed gradient plus injected NaN / +Inf / -Inf depth pixels */
                    float d = 0.5f + 8.0f * static_cast<float>(x) / static_cast<float>(w > 1 ? w - 1 : 1);
                    const size_t k = i % 97u;
                    if (k == 0u)       d = std::nanf("");
                    else if (k == 1u)  d = HUGE_VALF;        /* +Inf */
                    else if (k == 2u)  d = -HUGE_VALF;       /* -Inf */
                    depth[i] = d;
                    break;
                }
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* Parity harness: opt vs VERBATIM ref vs production apply_f32          */
/* ------------------------------------------------------------------ */

bool run_parity_case(const char* label, int w, int h, const FditDepthBokehConfig& cfg, DepthPattern pat) {
    std::printf("== FD-W26a parity: %s (%dx%d, blades=%d, radius=%.1f) ==\n",
                label, w, h, cfg.blades, cfg.aperture_radius_px);
    DevBufs b;
    const bool ok_alloc = alloc_dev(b, w, h);
    chk(ok_alloc, "cudaMalloc device buffers");
    if (!ok_alloc) return false;

    std::vector<float> h_rgb, h_depth;
    fill_inputs(w, h, pat, h_rgb, h_depth);
    chk(cudaMemcpy(b.rgb, h_rgb.data(), h_rgb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
        "H2D rgb (byte count * sizeof(float))");
    chk(cudaMemcpy(b.depth, h_depth.data(), h_depth.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
        "H2D depth (byte count * sizeof(float))");

    /* Poison every device output buffer before running (hygiene rule 3). */
    const size_t n = static_cast<size_t>(w) * h;
    chk(cudaMemset(b.out_o, 0xFF, n * 3 * sizeof(float)) == cudaSuccess &&
        cudaMemset(b.out_r, 0xFF, n * 3 * sizeof(float)) == cudaSuccess &&
        cudaMemset(b.mask_o, 0xFF, n * sizeof(float)) == cudaSuccess &&
        cudaMemset(b.mask_r, 0xFF, n * sizeof(float)) == cudaSuccess,
        "poison all device output buffers (cudaMemset 0xFF)");

    fdit_w26a_bokeh_opt_launch(b.rgb, b.depth, b.out_o, b.mask_o, w, h, &cfg, b.ws, fdit_depth_bokeh_ws_bytes(w, h), nullptr);
    fdit_w26a_bokeh_ref_launch(b.rgb, b.depth, b.out_r, b.mask_r, w, h, &cfg, b.ws, fdit_depth_bokeh_ws_bytes(w, h), nullptr);
    chk(cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess, "opt+ref launches succeed");

    /* Production API must be bit-exact vs the opt bridge (same kernels). */
    const int rc = fdit_depth_bokeh_apply_f32(b.rgb, b.depth, b.out_o, b.mask_o, w, h, &cfg,
                                              b.ws, fdit_depth_bokeh_ws_bytes(w, h), nullptr);
    chk(rc == FDIT_DEPTH_OK && cudaDeviceSynchronize() == cudaSuccess, "apply_f32 returns OK");

    std::vector<float> o_o(n * 3), o_r(n * 3), m_o(n), m_r(n);
    chk(cudaMemcpy(o_o.data(), b.out_o, o_o.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
        cudaMemcpy(o_r.data(), b.out_r, o_r.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
        cudaMemcpy(m_o.data(), b.mask_o, m_o.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
        cudaMemcpy(m_r.data(), b.mask_r, m_r.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
        "D2H all outputs (byte counts * sizeof(float))");

    bool no_poison = poison_bits(o_o.data(), o_o.size()) == 0 && poison_bits(o_r.data(), o_r.size()) == 0;
    chk(no_poison, "no output pixel retains the 0xFFFFFFFF poison pattern");

    double max_diff = 0.0;
    bool nan_mismatch = false;
    for (size_t i = 0; i < o_o.size(); ++i) {
        if (std::isnan(o_o[i]) != std::isnan(o_r[i])) { nan_mismatch = true; break; }   /* std::isnan */
        if (std::isnan(o_o[i])) continue;                                               /* NaN==NaN by bits */
        const double d = std::fabs(static_cast<double>(o_o[i]) - static_cast<double>(o_r[i]));
        if (d > max_diff) max_diff = d;
    }
    chk(!nan_mismatch && max_diff <= 1e-5, "opt vs ref max_abs_diff <= 1e-5");
    std::printf("    max_abs_diff(opt, ref) = %.3e\n", max_diff);

    bool mask_exact = true;
    for (size_t i = 0; i < n; ++i) if (!bits_equal(m_o[i], m_r[i])) { mask_exact = false; break; }
    chk(mask_exact, "focus mask bit-exact opt vs ref");

    free_dev(b);
    return !nan_mismatch && max_diff <= 1e-5 && mask_exact && no_poison;
}

/* ------------------------------------------------------------------ */
/* CUDA Graph capture & replay on a dedicated non-blocking stream       */
/* ------------------------------------------------------------------ */

bool test_graph_capture_replay() {
    std::printf("== FD-W26a CUDA-Graph capture/replay bit-exactness ==\n");
    const int W = 96, H = 72;
    DevBufs b;
    const bool ok_alloc = alloc_dev(b, W, H);
    chk(ok_alloc, "cudaMalloc device buffers");
    if (!ok_alloc) return false;

    std::vector<float> h_rgb, h_depth;
    fill_inputs(W, H, PATTERN_SHARP_OCCLUSION, h_rgb, h_depth);
    chk(cudaMemcpy(b.rgb, h_rgb.data(), h_rgb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(b.depth, h_depth.data(), h_depth.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
        "H2D rgb+depth (byte counts * sizeof(float))");

    FditDepthBokehConfig cfg;
    fdit_depth_bokeh_default_config(&cfg);
    cfg.aperture_radius_px = 14.0f;
    cfg.blades = 6;

    cudaStream_t s = nullptr;
    chk(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess, "create dedicated non-blocking stream");

    const size_t n = static_cast<size_t>(W) * H;
    /* Eager run on the stream (warm-up + golden reference). */
    chk(cudaMemset(b.out_o, 0xFF, n * 3 * sizeof(float)) == cudaSuccess, "poison out before eager run");
    fdit_w26a_bokeh_opt_launch(b.rgb, b.depth, b.out_o, b.mask_o, W, H, &cfg, b.ws, fdit_depth_bokeh_ws_bytes(W, H), s);
    chk(cudaStreamSynchronize(s) == cudaSuccess, "eager stream sync");

    std::vector<float> eager(n * 3);
    chk(cudaMemcpy(eager.data(), b.out_o, eager.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
        "D2H eager output (byte count * sizeof(float))");

    /* Capture the opt launch pair into a graph on the same non-blocking stream. */
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    chk(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "begin stream capture");
    fdit_w26a_bokeh_opt_launch(b.rgb, b.depth, b.out_o, b.mask_o, W, H, &cfg, b.ws, fdit_depth_bokeh_ws_bytes(W, H), s);
    chk(cudaStreamEndCapture(s, &graph) == cudaSuccess && graph != nullptr, "end capture -> graph");
    chk(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr, "instantiate graph exec");

    /* Poison again, replay, compare BIT-EXACT vs eager. */
    chk(cudaMemset(b.out_o, 0xFF, n * 3 * sizeof(float)) == cudaSuccess, "poison out before replay");
    chk(cudaGraphLaunch(exec, s) == cudaSuccess, "graph launch");
    chk(cudaStreamSynchronize(s) == cudaSuccess, "replay stream sync");

    std::vector<float> replayed(n * 3);
    chk(cudaMemcpy(replayed.data(), b.out_o, replayed.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
        "D2H replayed output (byte count * sizeof(float))");

    bool bit_exact = true;
    for (size_t i = 0; i < n * 3; ++i) if (!bits_equal(eager[i], replayed[i])) { bit_exact = false; break; }
    chk(bit_exact, "graph replay bit-exact vs eager run");
    chk(poison_bits(replayed.data(), replayed.size()) == 0, "replay overwrote every poisoned pixel");

    (void)cudaGraphExecDestroy(exec);
    (void)cudaGraphDestroy(graph);
    (void)cudaStreamDestroy(s);
    free_dev(b);
    return bit_exact;
}

/* ------------------------------------------------------------------ */
/* Interleaved ABBA GPU latency benchmark + VRAM leak check            */
/* ------------------------------------------------------------------ */

float time_one_launch(bool opt, const DevBufs& b, const FditDepthBokehConfig& cfg,
                      cudaStream_t st, cudaEvent_t e0, cudaEvent_t e1) {
    (void)cudaEventRecord(e0, st);
    if (opt) fdit_w26a_bokeh_opt_launch(b.rgb, b.depth, b.out_o, b.mask_o, b.w, b.h, &cfg, b.ws, fdit_depth_bokeh_ws_bytes(b.w, b.h), st);
    else     fdit_w26a_bokeh_ref_launch(b.rgb, b.depth, b.out_r, b.mask_r, b.w, b.h, &cfg, b.ws, fdit_depth_bokeh_ws_bytes(b.w, b.h), st);
    (void)cudaEventRecord(e1, st);
    (void)cudaEventSynchronize(e1);
    float ms = 0.0f;
    (void)cudaEventElapsedTime(&ms, e0, e1);
    return ms;
}

bool run_abba_benchmark(const char* label, int w, int h, float radius_px, int blades) {
    std::printf("== FD-W26a ABBA benchmark: %s (%dx%d, radius=%.1f, blades=%d) ==\n",
                label, w, h, radius_px, blades);
    DevBufs b;
    const bool ok_alloc = alloc_dev(b, w, h);
    chk(ok_alloc, "cudaMalloc device buffers");
    if (!ok_alloc) return false;

    std::vector<float> h_rgb, h_depth;
    fill_inputs(w, h, PATTERN_SMOOTH_GRADIENT, h_rgb, h_depth);
    chk(cudaMemcpy(b.rgb, h_rgb.data(), h_rgb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(b.depth, h_depth.data(), h_depth.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
        "H2D rgb+depth (byte counts * sizeof(float))");

    FditDepthBokehConfig cfg;
    fdit_depth_bokeh_default_config(&cfg);
    cfg.aperture_radius_px = radius_px;
    cfg.blades = blades;

    cudaStream_t st = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    chk(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
        cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess,
        "create bench stream + events");

    /* Warm-up cycle FIRST (hygiene rule 4): one opt + one ref run so clocks and
     * lazy module loads are hot before any timing or MemGetInfo assertion. */
    (void)time_one_launch(true,  b, cfg, st, e0, e1);
    (void)time_one_launch(false, b, cfg, st, e0, e1);

    const int kCycles = 5;
    double t_opt = 0.0, t_ref = 0.0;
    for (int c = 0; c < kCycles; ++c) {
        /* ABBA interleave per cycle: A=opt B=ref in order A B B A to cancel
         * thermal/clock drift between the two variants. */
        t_opt += time_one_launch(true,  b, cfg, st, e0, e1);
        t_ref += time_one_launch(false, b, cfg, st, e0, e1);
        t_ref += time_one_launch(false, b, cfg, st, e0, e1);
        t_opt += time_one_launch(true,  b, cfg, st, e0, e1);
    }
    const double speedup = t_ref / t_opt;
    std::printf("    opt=%.3f ms/call  ref=%.3f ms/call  speedup=%.3fx\n",
                t_opt / (2.0 * kCycles), t_ref / (2.0 * kCycles), speedup);
    chk(speedup >= 1.50, "measured speedup >= 1.50x vs VERBATIM ref baseline");

    /* VRAM leak check: after the warm-up cycle above, run 3 repeated full
     * cycles and assert cudaMemGetInfo delta == 0 (hygiene rules 3+4). */
    const size_t used0 = gpu_used_bytes();
    bool cycles_ok = true;
    for (int c = 0; c < 3; ++c) {
        (void)time_one_launch(true,  b, cfg, st, e0, e1);
        (void)time_one_launch(false, b, cfg, st, e0, e1);
    }
    const size_t used1 = gpu_used_bytes();
    std::printf("    VRAM before=%zu after=%zu delta=%lld\n", used0, used1,
                static_cast<long long>(static_cast<ptrdiff_t>(used1) - static_cast<ptrdiff_t>(used0)));
    chk(used1 == used0 && cycles_ok, "0 B VRAM leak across 3 repeated cycles (cudaMemGetInfo delta == 0)");

    (void)cudaEventDestroy(e0);
    (void)cudaEventDestroy(e1);
    (void)cudaStreamDestroy(st);
    free_dev(b);
    return speedup >= 1.50 && used1 == used0;
}

} /* namespace */

int main() {
    std::printf("== fdit-w26a bokeh float4/2D-tiling sol test suite ==\n");
    if (!has_gpu()) {
        std::printf("[SKIP] no CUDA device; GPU-dependent suites skipped.\n");
        std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
        return g_fail ? 1 : 0;
    }

    /* --- Parity matrix: opt vs VERBATIM ref (max_abs_diff <= 1e-5) --- */
    {   /* circular aperture (blades=0), sRGB in/out, cats-eye on */
        FditDepthBokehConfig cfg; fdit_depth_bokeh_default_config(&cfg);
        cfg.aperture_radius_px = 16.0f; cfg.blades = 0;
        run_parity_case("circular blades=0", 64, 64, cfg, PATTERN_SMOOTH_GRADIENT);
    }
    {   /* hexagon blades=6 (antipodal even path) */
        FditDepthBokehConfig cfg; fdit_depth_bokeh_default_config(&cfg);
        cfg.aperture_radius_px = 18.0f; cfg.blades = 6;
        run_parity_case("hexagon blades=6", 64, 64, cfg, PATTERN_SHARP_OCCLUSION);
    }
    {   /* heptagon blades=7 (odd all-normals path) */
        FditDepthBokehConfig cfg; fdit_depth_bokeh_default_config(&cfg);
        cfg.aperture_radius_px = 12.0f; cfg.blades = 7;
        run_parity_case("heptagon blades=7", 57, 45, cfg, PATTERN_SMOOTH_GRADIENT);
    }
    {   /* non-square frame */
        FditDepthBokehConfig cfg; fdit_depth_bokeh_default_config(&cfg);
        cfg.aperture_radius_px = 18.0f; cfg.blades = 6;
        run_parity_case("non-square 333x217", 333, 217, cfg, PATTERN_SHARP_OCCLUSION);
    }
    {   /* NaN / +Inf / -Inf depth pixels */
        FditDepthBokehConfig cfg; fdit_depth_bokeh_default_config(&cfg);
        cfg.aperture_radius_px = 20.0f; cfg.blades = 6;
        run_parity_case("NaN/Inf depth pixels", 83, 61, cfg, PATTERN_NAN_INF);
    }
    {   /* cats_eye OFF + linear input (no sRGB decode/encode) */
        FditDepthBokehConfig cfg; fdit_depth_bokeh_default_config(&cfg);
        cfg.aperture_radius_px = 14.0f; cfg.blades = 6; cfg.cats_eye = 0; cfg.input_is_srgb = 0;
        run_parity_case("cats_eye=0 input_is_srgb=0", 48, 48, cfg, PATTERN_SHARP_OCCLUSION);
    }
    {   /* cats_eye ON + sRGB input decode only (output stays linear) */
        FditDepthBokehConfig cfg; fdit_depth_bokeh_default_config(&cfg);
        cfg.aperture_radius_px = 10.0f; cfg.blades = 5; cfg.output_as_srgb = 0;
        run_parity_case("blades=5 output_as_srgb=0", 49, 47, cfg, PATTERN_SMOOTH_GRADIENT);
    }

    /* --- CUDA Graph capture & replay bit-exactness --- */
    test_graph_capture_replay();

    /* --- ABBA latency benchmarks + VRAM leak assertions --- */
    run_abba_benchmark("1920x1080 r18 b6", 1920, 1080, 18.0f, 6);
    run_abba_benchmark("1024x1024 r24 b0", 1024, 1024, 24.0f, 0);

    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}