/* Ferrite-DiT Wave FD-W30e — test_lens_match_sol.cpp
 * Standalone verification + ABBA speed-of-light benchmark for the 3-Kernel Speed-of-Light lens
 * matching pipeline (fdit_lens_match.cu) against the VERBATIM legacy 9-launch path selected per
 * call via getenv("FDIT_LENS_MATCH_LEGACY") (setenv/unsetenv from this single test process).
 * Covers every contract item:
 *   1. Cold-pool 26MP (6240x4160) SoL peak scratch VRAM measured FIRST (before any Legacy or
 *      large-image call so geometric x2 pool growth cannot inflate the delta): sol_scratch_mb
 *      <= 560.0 (5 planes ~495 MiB vs legacy 6 planes ~594 MiB) + 0 B VRAM leak across 3
 *      repeated cycles after one warm-up.
 *   2. SoL vs Legacy parity across 320x240 sRGB (default), 320x240 linear, 320x240 partial
 *      opacity 0.63, 7x5 hostile patterns (NaN/Inf/FLT_MAX/-0/denormal), 1x1, 513x37 odd prime
 *      dims, 1920x1080 2K, 1024x768 max-radius (mtf_fine_px=12, mtf_coarse_px=96), 3840x3584
 *      high-res: 0 NaN outputs, max_abs <= 5e-6f, exact bitwise +0.0f on a 128x96 black frame,
 *      exact 0-bit-diff opacity=0 passthrough (hostile bit patterns survive untouched).
 *   3. In-place (d_dst == d_src) == out-of-place 0-BIT-DIFF (uint32_t compare, poisoned dst) for
 *      BOTH opacity=1.0f AND opacity=0.65f.
 *   4. CUDA Graph capture & replay (512x384, warm up first, poison dst before capture AND every
 *      replay, 3 cycles): 0-BIT-DIFF vs eager SoL AND 0 B VRAM delta per cycle.
 *   5. ABBA speedup benchmark (Legacy -> SoL -> SoL -> Legacy, 2 warmup + 10 timed iters each via
 *      cudaEventElapsedTime) at 26MP (opacity=1.0 & opacity=0.7) and 2K, asserting 26MP speedup
 *      >= 1.50x.
 * CUDA test hygiene honored throughout: host vectors are NEVER passed to kernels directly (always
 * cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy byte count is an explicit sizeof(T)
 * product, device output buffers are poisoned (cudaMemset 0xFF -> NaN bit pattern) before apply /
 * graph capture / every replay, the leak bench warms up once before asserting delta == 0 exactly,
 * and NaN checks use std::isnan with uint32_t bit comparison (never `x != NAN`).
 */

#include "fdit_lens_match.h"

#include <cuda_runtime.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

/* Contract layout pins re-asserted in the test TU (C++ consumers). */
static_assert(sizeof(FditLensMatchConfig) == 96, "FditLensMatchConfig must be exactly 96 bytes");
static_assert(alignof(FditLensMatchConfig) == 4, "FditLensMatchConfig must be 4-byte aligned");

/* ------------------------------------------------------------------ */
/* Tiny check harness (house style). */
/* ------------------------------------------------------------------ */

static int g_checks = 0;
static int g_fails  = 0;
static int g_sec_base = 0;

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) { ++g_fails;                                               \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg)); }       \
    } while (0)

#define CUDA_OK(call)                                                           \
    do {                                                                        \
        cudaError_t e_ = (call);                                                \
        if (e_ != cudaSuccess) { ++g_fails;                                     \
            std::printf("CUDA FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__,      \
                        #call, cudaGetErrorString(e_)); }                       \
    } while (0)

static void sec_begin() { g_sec_base = g_fails; }
static void sec(const char* name) {
    std::printf("%s %s\n", (g_fails == g_sec_base) ? "PASS" : "FAIL", name);
}

/* ------------------------------------------------------------------ */
/* Deterministic PRNG (splitmix64) + imagery generators. */
/* ------------------------------------------------------------------ */

static uint64_t fd_t_sm64(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static float fd_t_u01(uint64_t* s) { return (float)((fd_t_sm64(s) >> 11) * (1.0 / 9007199254740992.0)); }

/* mode 0: smooth multi-octave random imagery in [-0.15, 1.15] (exercises clamps/pearl/gamut).
 * mode 1: hostile — every channel gets a rotating palette of NaN/Inf/-Inf/FLT_MAX/-FLT_MAX/
 * -0.0f/denormal plus random values, so sanitization paths are hit on both engines. */
static void fd_t_fill_src(std::vector<float>& v, int w, int h, uint64_t seed, int mode) {
    v.resize((size_t)w * (size_t)h * 3u);
    uint64_t s = seed;
    const float hostile[] = { std::numeric_limits<float>::quiet_NaN(),
                              std::numeric_limits<float>::infinity(),
                             -std::numeric_limits<float>::infinity(),
                              std::numeric_limits<float>::max(),
                             -std::numeric_limits<float>::max(),
                             -0.0f,
                              1.0e-42f,          /* denormal */
                              0.5f, -0.25f, 1.25f };
    for (size_t p = 0; p < v.size(); p += 3u) {
        const float bx = fd_t_u01(&s), by = fd_t_u01(&s);
        for (int c = 0; c < 3; ++c) {
            float val;
            if (mode == 1) {
                const size_t k = p / 3u + (size_t)c;            /* global channel counter */
                val = (k % 2u == 0u)
                    ? hostile[(k / 2u) % 10u]                   /* rotates across ALL 10 entries */
                    : (-0.15f + 1.30f * fd_t_u01(&s));
            } else {
                val = -0.15f + 1.30f * (0.6f * bx + 0.4f * by) + 0.2f * fd_t_u01(&s);
            }
            v[p + (size_t)c] = val;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Device buffer helpers (cudaMalloc only — host vectors never reach a kernel). */
/* ------------------------------------------------------------------ */

struct DevBuf { float* p = nullptr; size_t n = 0; };

static void db_alloc(DevBuf& b, size_t n_floats) {
    if (b.p != nullptr && b.n >= n_floats) return;
    if (b.p != nullptr) cudaFree(b.p);
    b.p = nullptr; b.n = 0;
    CUDA_OK(cudaMalloc((void**)&b.p, n_floats * sizeof(float)));   /* explicit sizeof(T) */
    b.n = n_floats;
}

static void db_free(DevBuf& b) { if (b.p != nullptr) { cudaFree(b.p); b.p = nullptr; b.n = 0; } }

static void db_upload(const DevBuf& b, const std::vector<float>& h) {
    CUDA_OK(cudaMemcpy(b.p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
}

static void db_download(std::vector<float>& out, const DevBuf& b, size_t n_floats) {
    out.resize(n_floats);
    CUDA_OK(cudaMemcpy(out.data(), b.p, n_floats * sizeof(float), cudaMemcpyDeviceToHost));
}

/* Poison with the all-ones bit pattern (a NaN payload): any pixel the pipeline fails to write is
 * detectable by both numeric and uint32_t bitwise comparison. */
static void db_poison(const DevBuf& b) { CUDA_OK(cudaMemset(b.p, 0xFF, b.n * sizeof(float))); }

/* ------------------------------------------------------------------ */
/* Comparison helpers (std::isnan never `x != NAN`; NaN bits via uint32_t). */
/* ------------------------------------------------------------------ */

static size_t fd_t_nan_count(const std::vector<float>& v) {
    size_t n = 0;
    for (float f : v) if (std::isnan(f)) ++n;
    return n;
}

static uint32_t fd_t_bits(float f) { uint32_t b; memcpy(&b, &f, sizeof(b)); return b; }

static bool fd_t_nan_bit_equal(float a, float b) {
    const uint32_t ba = fd_t_bits(a), bb = fd_t_bits(b);
    if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b) && ba == bb;
    return a == b;
}

static double fd_t_max_abs(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (fd_t_nan_bit_equal(a[i], b[i])) continue;      /* identical incl. NaN bits */
        const double d = std::fabs((double)a[i] - (double)b[i]);
        if (d > m) m = d;
    }
    return m;
}

static bool fd_t_bitwise_equal(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (fd_t_bits(a[i]) != fd_t_bits(b[i])) return false;   /* NaN bits compared as uint32_t */
    }
    return true;
}

/* ------------------------------------------------------------------ */
/* Engine invocation with the per-call dynamic legacy toggle. */
/* ------------------------------------------------------------------ */

static void fd_t_set_legacy(bool on) {
    if (on) setenv("FDIT_LENS_MATCH_LEGACY", "1", 1);
    else    unsetenv("FDIT_LENS_MATCH_LEGACY");
}

/* Run one apply on the given engine; returns rc and downloads dst into out. */
static int fd_t_run(bool legacy, const DevBuf& src, DevBuf& dst, int w, int h,
                    const FditLensMatchConfig& cfg, std::vector<float>& out) {
    fd_t_set_legacy(legacy);
    const int rc = fdit_lens_match_apply_rgb_f32(src.p, dst.p, w, h, &cfg, nullptr);
    fd_t_set_legacy(false);                                /* default back to SoL */
    CUDA_OK(cudaDeviceSynchronize());
    if (rc == 0) db_download(out, dst, (size_t)w * (size_t)h * 3u);
    return rc;
}

/* Same but without the D2H download (VRAM-footprint / leak cycles only). */
static int fd_t_run_nodl(bool legacy, const DevBuf& src, DevBuf& dst, int w, int h,
                         const FditLensMatchConfig& cfg) {
    fd_t_set_legacy(legacy);
    const int rc = fdit_lens_match_apply_rgb_f32(src.p, dst.p, w, h, &cfg, nullptr);
    fd_t_set_legacy(false);
    CUDA_OK(cudaDeviceSynchronize());
    return rc;
}

/* Generic SoL-vs-Legacy parity case: 0 NaN in the SoL output + max_abs <= 5e-6. */
static bool fd_t_parity(const char* name, int w, int h, const FditLensMatchConfig& cfg,
                        int src_mode, uint64_t seed, const DevBuf& src, DevBuf& dstA, DevBuf& dstB) {
    sec_begin();
    std::vector<float> hs, leg, sol;
    fd_t_fill_src(hs, w, h, seed, src_mode);
    db_upload(src, hs);

    db_poison(dstA); db_poison(dstB);
    CHECK(fd_t_run(true,  src, dstA, w, h, cfg, leg) == 0, name);
    db_poison(dstB);
    CHECK(fd_t_run(false, src, dstB, w, h, cfg, sol) == 0, name);

    CHECK(fd_t_nan_count(sol) == 0u, name);                       /* 0 NaN outputs */
    const double ma = fd_t_max_abs(leg, sol);
    std::printf("  parity %-28s %dx%d max_abs=%.3e\n", name, w, h, ma);
    CHECK(ma <= 5e-6, name);
    const bool ok = (g_fails == g_sec_base);
    sec(name);
    return ok;
}

/* ------------------------------------------------------------------ */
/* ABBA benchmark helper: 2 warmup + 10 timed iters via cudaEventElapsedTime. */
/* ------------------------------------------------------------------ */

static double fd_t_bench_ms(bool legacy, const DevBuf& src, DevBuf& dst, int w, int h,
                            const FditLensMatchConfig& cfg) {
    fd_t_set_legacy(legacy);
    for (int i = 0; i < 2; ++i) {                               /* warm up once per engine */
        CHECK(fdit_lens_match_apply_rgb_f32(src.p, dst.p, w, h, &cfg, nullptr) == 0, "bench warmup rc");
    }
    CUDA_OK(cudaDeviceSynchronize());
    cudaEvent_t t0, t1;
    CUDA_OK(cudaEventCreate(&t0)); CUDA_OK(cudaEventCreate(&t1));
    CUDA_OK(cudaEventRecord(t0, nullptr));
    for (int i = 0; i < 10; ++i) {
        CHECK(fdit_lens_match_apply_rgb_f32(src.p, dst.p, w, h, &cfg, nullptr) == 0, "bench iter rc");
    }
    CUDA_OK(cudaEventRecord(t1, nullptr));
    CUDA_OK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms, t0, t1));
    CUDA_OK(cudaEventDestroy(t0)); CUDA_OK(cudaEventDestroy(t1));
    fd_t_set_legacy(false);
    return (double)ms / 10.0;
}

/* ------------------------------------------------------------------ */

int main() {
    const size_t PX26 = (size_t)6240 * (size_t)4160;            /* 26MP cold-pool frame */
    const size_t N26  = PX26 * 3u;

    /* Shared device buffers sized for the largest frame ever touched here. */
    DevBuf d_src, d_dstA, d_dstB;
    db_alloc(d_src, N26); db_alloc(d_dstA, N26); db_alloc(d_dstB, N26);

    FditLensMatchConfig dflt;
    fdit_lens_match_default_config(&dflt);

    fd_t_set_legacy(false);                                      /* start on the SoL path */

    /* ================================================================== */
    /* 1. Cold-pool 26MP SoL peak scratch VRAM — measured FIRST, before any */
    /*    Legacy or large-image call (geometric x2 pool growth cannot       */
    /*    inflate the delta), then 0 B leak across 3 cycles after warm-up.  */
    /* ================================================================== */
    sec_begin();
    {
        std::vector<float> hs;
        fd_t_fill_src(hs, 6240, 4160, 0xF30E1ull, 0);
        db_upload(d_src, hs);

        size_t free_a = 0, tot = 0;
        CUDA_OK(cudaMemGetInfo(&free_a, &tot));                  /* also forces context init */
        CHECK(fd_t_run_nodl(false, d_src, d_dstA, 6240, 4160, dflt) == 0,
              "26MP cold SoL rc==0");                            /* allocates the 5-plane pool */
        size_t free_b = 0;
        CUDA_OK(cudaMemGetInfo(&free_b, &tot));
        const double sol_scratch_mb = (double)(free_a - free_b) / (1024.0 * 1024.0);
        std::printf("  cold-pool 26MP SoL scratch = %.1f MiB\n", sol_scratch_mb);
        CHECK(sol_scratch_mb <= 560.0, "26MP SoL scratch <= 560 MiB (5 planes vs legacy 6)");
        CHECK(sol_scratch_mb >= 450.0, "26MP SoL scratch actually allocated (>= 450 MiB)");

        /* Warm up ONCE, then assert delta == 0 exactly across 3 repeated cycles. */
        CHECK(fd_t_run_nodl(false, d_src, d_dstA, 6240, 4160, dflt) == 0,
              "26MP leak warmup rc==0");
        bool leak_ok = true; long long last_delta = -1;
        for (int c = 0; c < 3; ++c) {
            size_t fa = 0, fb = 0;
            if (cudaMemGetInfo(&fa, &tot) != cudaSuccess) { leak_ok = false; break; }
            if (fd_t_run_nodl(false, d_src, d_dstA, 6240, 4160, dflt) != 0) { leak_ok = false; break; }
            if (cudaMemGetInfo(&fb, &tot) != cudaSuccess) { leak_ok = false; break; }
            const long long delta = (long long)fa - (long long)fb;   /* must be EXACTLY 0 */
            last_delta = delta;
            if (delta != 0) leak_ok = false;
        }
        CHECK(leak_ok && last_delta == 0, "26MP SoL: 0 B VRAM delta across 3 cycles");
    }
    sec("cold-pool 26MP SoL VRAM + leak");

    /* ================================================================== */
    /* 2. SoL vs Legacy parity across the full matrix of dims/modes.       */
    /* ================================================================== */
    fd_t_parity("320x240 sRGB default",   320, 240,  dflt,                                        0, 11ull, d_src, d_dstA, d_dstB);
    { FditLensMatchConfig c = dflt; c.input_is_linear = 1;
      fd_t_parity("320x240 linear",       320, 240,  c,                                           0, 22ull, d_src, d_dstA, d_dstB); }
    { FditLensMatchConfig c = dflt; c.opacity = 0.63f;
      fd_t_parity("320x240 opacity 0.63", 320, 240,  c,                                           0, 33ull, d_src, d_dstA, d_dstB); }
    fd_t_parity("7x5 hostile patterns",     7,   5,  dflt,                                        1, 44ull, d_src, d_dstA, d_dstB);
    fd_t_parity("1x1",                       1,   1,  dflt,                                        1, 55ull, d_src, d_dstA, d_dstB);
    fd_t_parity("513x37 odd dims",        513,  37,  dflt,                                        0, 66ull, d_src, d_dstA, d_dstB);
    fd_t_parity("1920x1080 2K",          1920,1080,  dflt,                                        0, 77ull, d_src, d_dstA, d_dstB);
    { FditLensMatchConfig c = dflt; c.mtf_fine_px = 12.0f; c.mtf_coarse_px = 96.0f;
      fd_t_parity("1024x768 max radius",1024, 768,  c,                                           0, 88ull, d_src, d_dstA, d_dstB); }
    fd_t_parity("3840x3584 high-res",   3840,3584,  dflt,                                        0, 99ull, d_src, d_dstA, d_dstB);

    /* Exact bitwise +0.0f on a black frame (SoL path). */
    sec_begin();
    {
        const int W = 128, H = 96;
        std::vector<float> black((size_t)W * H * 3u, 0.0f), sol;
        db_upload(d_src, black);
        db_poison(d_dstB);
        CHECK(fd_t_run(false, d_src, d_dstB, W, H, dflt, sol) == 0, "black frame rc==0");
        bool all_zero_bits = true;
        for (float f : sol) if (fd_t_bits(f) != 0x00000000u) all_zero_bits = false;
        CHECK(all_zero_bits, "128x96 black frame: every output bit exactly +0.0f");
    }
    sec("black frame bitwise +0.0f");

    /* Exact 0-bit-diff opacity=0 passthrough with hostile bit patterns surviving untouched. */
    sec_begin();
    {
        const int W = 67, H = 41;
        std::vector<float> hs, sol;
        fd_t_fill_src(hs, W, H, 123ull, 1);                      /* hostile palette incl. NaN/Inf */
        db_upload(d_src, hs);
        FditLensMatchConfig c = dflt; c.opacity = 0.0f;
        db_poison(d_dstB);
        CHECK(fd_t_run(false, d_src, d_dstB, W, H, c, sol) == 0, "opacity=0 rc==0");
        CHECK(fd_t_bitwise_equal(hs, sol), "opacity=0 passthrough: exact 0-bit-diff vs source");
    }
    sec("opacity=0 exact passthrough");

    /* ================================================================== */
    /* 3. In-place (d_dst == d_src) == out-of-place 0-BIT-DIFF for both    */
    /*    opacity=1.0 and opacity=0.65 (poisoned dst each run).            */
    /* ================================================================== */
    for (int op_idx = 0; op_idx < 2; ++op_idx) {
        sec_begin();
        const float op = (op_idx == 0) ? 1.0f : 0.65f;
        const char* nm = (op_idx == 0) ? "in-place opacity=1.0" : "in-place opacity=0.65";
        std::vector<float> hs, oop, ip;
        fd_t_fill_src(hs, 512, 384, 7u + (uint64_t)op_idx, 0);
        FditLensMatchConfig c = dflt; c.opacity = op;

        db_upload(d_src, hs);                                    /* out-of-place run */
        db_poison(d_dstA);
        CHECK(fd_t_run(false, d_src, d_dstA, 512, 384, c, oop) == 0, nm);

        db_upload(d_src, hs);                                    /* in-place run: dst == src */
        fd_t_set_legacy(false);
        CHECK(fdit_lens_match_apply_rgb_f32(d_src.p, d_src.p, 512, 384, &c, nullptr) == 0, nm);
        CUDA_OK(cudaDeviceSynchronize());
        db_download(ip, d_src, (size_t)512 * 384u * 3u);

        CHECK(fd_t_bitwise_equal(oop, ip), nm);
        sec(nm);
    }

    /* ================================================================== */
    /* 4. CUDA Graph capture & replay (512x384): warm up first, poison dst */
    /*    before capture AND every replay, 3 cycles: 0-bit-diff vs eager   */
    /*    SoL AND 0 B VRAM delta per cycle.                                */
    /* ================================================================== */
    sec_begin();
    {
        const int W = 512, H = 384;
        std::vector<float> hs, eager, rep;
        fd_t_fill_src(hs, W, H, 31337ull, 0);
        db_upload(d_src, hs);

        db_poison(d_dstA);                                       /* warm up ONCE eagerly first */
        CHECK(fd_t_run(false, d_src, d_dstA, W, H, dflt, eager) == 0, "graph warmup rc==0");

        db_poison(d_dstB);                                       /* poison before capture */
        cudaStream_t st; cudaGraph_t graph; cudaGraphExec_t exec;
        CUDA_OK(cudaStreamCreate(&st));
        CUDA_OK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        const int cap_rc = fdit_lens_match_apply_rgb_f32(d_src.p, d_dstB.p, W, H, &dflt, st);
        CUDA_OK(cudaStreamEndCapture(st, &graph));
        CHECK(cap_rc == 0, "graph capture rc==0");
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CUDA_OK(cudaGraphDestroy(graph));

        size_t tot = 0; bool rep_ok = true; long long last_delta = -1;
        for (int c = 0; c < 3; ++c) {
            db_poison(d_dstB);                                   /* poison before EVERY replay */
            CUDA_OK(cudaStreamSynchronize(st));
            size_t fa = 0, fb = 0;
            if (cudaMemGetInfo(&fa, &tot) != cudaSuccess) { rep_ok = false; break; }
            CUDA_OK(cudaGraphLaunch(exec, st));
            CUDA_OK(cudaStreamSynchronize(st));
            if (cudaMemGetInfo(&fb, &tot) != cudaSuccess) { rep_ok = false; break; }
            const long long delta = (long long)fa - (long long)fb;   /* must be EXACTLY 0 */
            last_delta = delta;
            if (delta != 0) rep_ok = false;
            db_download(rep, d_dstB, (size_t)W * H * 3u);
            if (!fd_t_bitwise_equal(eager, rep)) rep_ok = false;
        }
        CHECK(rep_ok && last_delta == 0, "graph replay: 0-bit-diff vs eager SoL + 0 B VRAM delta x3");
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaStreamDestroy(st));
    }
    sec("CUDA graph capture/replay");

    /* ================================================================== */
    /* 5. ABBA speedup benchmark: Legacy -> SoL -> SoL -> Legacy with 2    */
    /*    warmup + 10 timed iters each; assert 26MP speedup >= 1.50x.      */
    /* ================================================================== */
    struct BenchResult { double leg_ms, sol_ms; };
    auto run_abba = [&](int w, int h, float opacity, const char* nm) -> BenchResult {
        FditLensMatchConfig c = dflt; c.opacity = opacity;
        std::vector<float> hs;
        fd_t_fill_src(hs, w, h, 4242ull, 0);
        db_upload(d_src, hs);
        const double l1 = fd_t_bench_ms(true,  d_src, d_dstA, w, h, c);
        const double s1 = fd_t_bench_ms(false, d_src, d_dstA, w, h, c);
        const double s2 = fd_t_bench_ms(false, d_src, d_dstB, w, h, c);
        const double l2 = fd_t_bench_ms(true,  d_src, d_dstA, w, h, c);
        const BenchResult r = { 0.5 * (l1 + l2), 0.5 * (s1 + s2) };
        std::printf("  ABBA %-22s %dx%d op=%.1f  legacy=%.3f ms  sol=%.3f ms  speedup=%.2fx\n",
                    nm, w, h, (double)opacity, r.leg_ms, r.sol_ms, r.leg_ms / r.sol_ms);
        return r;
    };

    sec_begin();
    const BenchResult b26a = run_abba(6240, 4160, 1.0f, "26MP opacity=1.0");
    const BenchResult b26b = run_abba(6240, 4160, 0.7f, "26MP opacity=0.7");
    run_abba(1920, 1080, 1.0f, "2K opacity=1.0");                /* reported, not asserted */
    CHECK(b26a.leg_ms / b26a.sol_ms >= 1.50, "26MP opacity=1.0 speedup >= 1.50x");
    CHECK(b26b.leg_ms / b26b.sol_ms >= 1.50, "26MP opacity=0.7 speedup >= 1.50x");
    sec("ABBA speedup benchmark");

    /* ------------------------------------------------------------------ */
    db_free(d_src); db_free(d_dstA); db_free(d_dstB);

    std::printf("TOTAL checks=%d fails=%d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
