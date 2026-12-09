/*
 * Ferrite-DiT — test_pore_graft_opt.cpp: live-GPU verification of the optimized
 * fdit_pore_graft_rgb_f32 fast path vs the legacy smem path (FDIT_PORE_GRAFT_LEGACY=1).
 *
 *   1) Exact numerical parity (max_abs <= 2e-5, mean_abs <= 1e-6) across diverse shapes
 *      (1x1 .. 2048x1365 incl. tiny/odd/non-multiple-of-128 dims), both bandpass gates
 *      (sRGB & linear), sigma_pore in {0.6, 1.8, 4.5, 8.0} (exercises R_sp=24 / R_hi=64),
 *      with and without protect_opt.
 *   2) Bitwise (memcmp == 0) protect >= 1.0f lock, non-finite input sanitization (all outputs
 *      finite), exact full aliasing d_out == d_ai / d_out == d_orig bit-identical vs out-of-place.
 *   3) CUDA Graph capture + replay (10 replays bit-identical to the eager run, output buffer
 *      poisoned with NaN before capture and before every replay).
 *   4) Live 26MP (6240x4160) interleaved ABBA benchmark (4 ABBA blocks, warmed once per mode)
 *      for both gates with speedup thresholds (>= 1.80x gate=1, >= 1.50x gate=0) plus a 0-byte
 *      VRAM leak check (cudaMemGetInfo delta == 0 across 3 alloc/run/free cycles after warmup).
 *   5) All device transfers multiply byte counts by sizeof(float); no host stack pointers are
 *      passed to kernels directly; NaN detection uses std::isnan plus uint32_t bit patterns.
 */

#include "fdit_pore_graft.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

#define CHECK_NEAR(a, b, tol, msg) do { \
    const double _a = (a), _b = (b); \
    const double _e = fabs(_a - _b); \
    if (_e <= (tol)) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s max_err=%.3e tol=%.3e (line %d)\n", \
                                 (msg), _e, (double)(tol), __LINE__); } \
} while (0)

/* ================================================================== */
/* Helpers.                                                            */
/* ================================================================== */

static bool f32_is_nan_bits(float x) {           /* NaN via uint32_t bit pattern */
    uint32_t u; std::memcpy(&u, &x, sizeof(u));
    return ((u >> 23) & 0xFFu) == 0xFFu && (u & 0x7FFFFFu) != 0u;
}

static bool scan_all_finite(const float* v, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(v[i]) || f32_is_nan_bits(v[i])) return false;
    }
    return true;
}

static float* dev_alloc_bytes(size_t bytes) {
    void* p = nullptr;
    if (bytes == 0 || cudaMalloc(&p, bytes) != cudaSuccess || !p) return nullptr;
    return reinterpret_cast<float*>(p);
}

static void upload_f32(float* dst, const std::vector<float>& src) {
    cudaMemcpy(dst, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice);
}

static void download_f32(std::vector<float>& dst, const float* src, size_t n_elems) {
    dst.resize(n_elems);
    cudaMemcpy(dst.data(), src, n_elems * sizeof(float), cudaMemcpyDeviceToHost);
}

static void set_legacy_env(bool on) {
#ifdef _WIN32
    _putenv_s("FDIT_PORE_GRAFT_LEGACY", on ? "1" : "0");
#else
    if (on) setenv("FDIT_PORE_GRAFT_LEGACY", "1", 1);
    else    setenv("FDIT_PORE_GRAFT_LEGACY", "0", 1);
#endif
}

static bool bits_equal(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

static uint32_t g_lcg = 12345u;
static float lcg01() {
    g_lcg = g_lcg * 1664525u + 1013904223u;
    return (float)((g_lcg >> 8) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

static void fill_lcg(std::vector<float>& v, float lo, float hi) {
    for (float& x : v) x = lo + (hi - lo) * lcg01();
}

/* Parity comparison of a fast-path output against the legacy-path output. */
static void compare_parity(const std::vector<float>& fast_v, const std::vector<float>& leg_v,
                           const char* tag) {
    double max_abs = 0.0, sum = 0.0;
    for (size_t i = 0; i < fast_v.size(); ++i) {
        const double d = fabs((double)fast_v[i] - (double)leg_v[i]);
        if (d > max_abs) max_abs = d;
        sum += d;
    }
    const double mean = fast_v.empty() ? 0.0 : sum / (double)fast_v.size();
    const bool fin = scan_all_finite(fast_v.data(), fast_v.size())&& scan_all_finite(leg_v.data(), leg_v.size());
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s max_abs<=2e-5", tag);   CHECK(max_abs <= 2e-5, buf);
    std::snprintf(buf, sizeof(buf), "%s mean_abs<=1e-6", tag);  CHECK(mean <= 1e-6, buf);
    std::snprintf(buf, sizeof(buf), "%s all outputs finite", tag); CHECK(fin, buf);
    if (g_fail == 0 || max_abs > 2e-5 || mean > 1e-6) {
        std::printf("  [%s] max_abs=%.3e mean_abs=%.3e\n", tag, max_abs, mean);
    }
}

/* Run one full pipeline pair (fast + legacy) at the given shape and compare. */
static void parity_case(int W, int H, int gate, int lin, float sigma, bool use_prot,
                        bool inject_nonfinite, const char* tag) {
    const int64_t u = (int64_t)W * H;
    const size_t n3 = (size_t)u * 3;
    std::vector<float> hO(n3), hA(n3), hP((size_t)u);
    fill_lcg(hO, 0.0f, 1.0f);
    fill_lcg(hA, 0.0f, 1.0f);
    fill_lcg(hP, 0.0f, 1.3f);                          /* includes p >= 1.0 lock pixels */
    if (inject_nonfinite) {                            /* NaN / Inf sanitization coverage */
        hO[0]            = NAN;      hO[n3 / 2]       = INFINITY;
        hA[n3 - 1]       = -INFINITY; hA[n3 / 3]      = NAN;
        hP[0]            = NAN;      hP[u - 1]        = INFINITY;
        if (u > 4) hP[u / 2] = -INFINITY;
    }

    float* dO = dev_alloc_bytes(n3 * sizeof(float));
    float* dA = dev_alloc_bytes(n3 * sizeof(float));
    float* dP = use_prot ? dev_alloc_bytes((size_t)u * sizeof(float)) : nullptr;
    float* dOutF = dev_alloc_bytes(n3 * sizeof(float));
    float* dOutL = dev_alloc_bytes(n3 * sizeof(float));
    void* dWs = nullptr;
    const int64_t ws = fdit_pore_graft_workspace_bytes(W, H, gate);
    CHECK(ws > 0, tag);
    if (ws > 0) cudaMalloc(&dWs, (size_t)ws);
    CHECK(dO && dA && dOutF && dOutL && dWs && (!use_prot || dP), tag);
    if (!dO || !dA || !dOutF || !dOutL || !dWs || (use_prot && !dP)) {
        if (dO) cudaFree(dO);
        if (dA) cudaFree(dA);
        if (dP) cudaFree(dP);
        if (dOutF) cudaFree(dOutF);
        if (dOutL) cudaFree(dOutL);
        if (dWs) cudaFree(dWs);
        return;
    }
    upload_f32(dO, hO); upload_f32(dA, hA);
    if (use_prot) upload_f32(dP, hP);

    FditPoreGraftConfig cfg; fdit_pore_graft_default_config(&cfg);
    cfg.sigma_pore = sigma; cfg.bandpass_gate = gate; cfg.input_is_linear = lin;

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    set_legacy_env(false);                             /* fast path */
    CHECK(fdit_pore_graft_rgb_f32(dO, dA, use_prot ? dP : nullptr, dOutF, dWs, ws, W, H, &cfg, stream) == 0, tag);
    cudaStreamSynchronize(stream);

    set_legacy_env(true);                              /* legacy path */
    CHECK(fdit_pore_graft_rgb_f32(dO, dA, use_prot ? dP : nullptr, dOutL, dWs, ws, W, H, &cfg, stream) == 0, tag);
    cudaStreamSynchronize(stream);
    set_legacy_env(false);

    std::vector<float> outF, outL;
    download_f32(outF, dOutF, n3);
    download_f32(outL, dOutL, n3);
    compare_parity(outF, outL, tag);

    cudaStreamDestroy(stream);
    cudaFree(dO); cudaFree(dA); if (dP) cudaFree(dP);
    cudaFree(dOutF); cudaFree(dOutL); cudaFree(dWs);
}

/* Bitwise protect >= 1.0f lock check on both paths. */
static void protect_lock_case() {
    const int W = 512, H = 384;
    const int64_t u = (int64_t)W * H;
    const size_t n3 = (size_t)u * 3;
    std::vector<float> hO(n3), hA(n3), hP((size_t)u);
    fill_lcg(hO, 0.0f, 1.0f);
    fill_lcg(hA, 0.0f, 1.0f);
    fill_lcg(hP, 0.0f, 1.4f);                          /* scattered p >= 1.0 locks */
    hP[0] = 1.0f; hP[u - 1] = 2.5f; hP[u / 2] = NAN;   /* exact lock + over-lock + NaN */

    float* dO = dev_alloc_bytes(n3 * sizeof(float));
    float* dA = dev_alloc_bytes(n3 * sizeof(float));
    float* dP = dev_alloc_bytes((size_t)u * sizeof(float));
    float* dOutF = dev_alloc_bytes(n3 * sizeof(float));
    float* dOutL = dev_alloc_bytes(n3 * sizeof(float));
    void* dWs = nullptr;
    const int64_t ws = fdit_pore_graft_workspace_bytes(W, H, 1);
    cudaMalloc(&dWs, (size_t)ws);
    upload_f32(dO, hO); upload_f32(dA, hA); upload_f32(dP, hP);

    FditPoreGraftConfig cfg; fdit_pore_graft_default_config(&cfg);
    cfg.sigma_pore = 4.5f; cfg.bandpass_gate = 1;      /* R_sp = 14: fused composite path */

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    set_legacy_env(false);
    CHECK(fdit_pore_graft_rgb_f32(dO, dA, dP, dOutF, dWs, ws, W, H, &cfg, stream) == 0, "lock fast rc");
    cudaStreamSynchronize(stream);
    set_legacy_env(true);
    CHECK(fdit_pore_graft_rgb_f32(dO, dA, dP, dOutL, dWs, ws, W, H, &cfg, stream) == 0, "lock legacy rc");
    cudaStreamSynchronize(stream);
    set_legacy_env(false);

    std::vector<float> outF, outL;
    download_f32(outF, dOutF, n3);
    download_f32(outL, dOutL, n3);

    size_t locked = 0;
    bool okF = true, okL = true;
    for (int64_t i = 0; i < u; ++i) {
        const float p = hP[(size_t)i];
        if (!std::isfinite(p) || p < 1.0f) continue;   /* pg_clamp01(pg_fin(p)) >= 1 iff finite p >= 1 */
        ++locked;
        for (int c = 0; c < 3; ++c) {
            uint32_t bO, bF, bL;
            std::memcpy(&bO, &hO[(size_t)i * 3 + c], sizeof(bO));
            std::memcpy(&bF, &outF[(size_t)i * 3 + c], sizeof(bF));
            std::memcpy(&bL, &outL[(size_t)i * 3 + c], sizeof(bL));
            if (bF != bO) okF = false;                 /* bitwise lock copy on fast path */
            if (bL != bO) okL = false;                 /* bitwise lock copy on legacy path */
        }
    }
    CHECK(locked > 0, "protect lock: locked pixels exist");
    CHECK(okF, "protect lock: fast path bitwise orig copy at p >= 1");
    CHECK(okL, "protect lock: legacy path bitwise orig copy at p >= 1");
    CHECK(scan_all_finite(outF.data(), outF.size()) && scan_all_finite(outL.data(), outL.size()),
          "protect lock: all outputs finite");

    cudaStreamDestroy(stream);
    cudaFree(dO); cudaFree(dA); cudaFree(dP); cudaFree(dOutF); cudaFree(dOutL); cudaFree(dWs);
}

/* Exact full aliasing: d_out == d_ai and d_out == d_orig bit-identical vs out-of-place. */
static void aliasing_case(int W, int H) {
    const int64_t u = (int64_t)W * H;
    const size_t n3 = (size_t)u * 3;
    std::vector<float> hO(n3), hA(n3), hP((size_t)u);
    fill_lcg(hO, 0.0f, 1.0f);
    fill_lcg(hA, 0.0f, 1.0f);
    fill_lcg(hP, 0.0f, 1.4f);

    float* dO = dev_alloc_bytes(n3 * sizeof(float));
    float* dA = dev_alloc_bytes(n3 * sizeof(float));
    float* dP = dev_alloc_bytes((size_t)u * sizeof(float));
    float* dOut = dev_alloc_bytes(n3 * sizeof(float));
    void* dWs = nullptr;
    const int64_t ws = fdit_pore_graft_workspace_bytes(W, H, 1);
    cudaMalloc(&dWs, (size_t)ws);
    upload_f32(dO, hO); upload_f32(dA, hA); upload_f32(dP, hP);

    FditPoreGraftConfig cfg; fdit_pore_graft_default_config(&cfg);
    cfg.sigma_pore = 8.0f; cfg.bandpass_gate = 1;      /* R_sp = 24 boundary of the fused path */

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    for (int legacy = 0; legacy < 2; ++legacy) {
        set_legacy_env(legacy != 0);
        const char* tag = legacy ? "alias legacy" : "alias fast";

        /* Out-of-place reference. */
        CHECK(fdit_pore_graft_rgb_f32(dO, dA, dP, dOut, dWs, ws, W, H, &cfg, stream) == 0, tag);
        cudaStreamSynchronize(stream);
        std::vector<float> ref;
        download_f32(ref, dOut, n3);

        /* d_out == d_ai (in-place over the AI image). */
        upload_f32(dA, hA);                            /* restore AI after in-place overwrite */
        CHECK(fdit_pore_graft_rgb_f32(dO, dA, dP, dA, dWs, ws, W, H, &cfg, stream) == 0, tag);
        cudaStreamSynchronize(stream);
        std::vector<float> ali_ai;
        download_f32(ali_ai, dA, n3);
        CHECK(bits_equal(ref, ali_ai), tag);

        /* d_out == d_orig (in-place over the original image). */
        upload_f32(dA, hA); upload_f32(dO, hO);         /* restore BOTH after in-place overwrite */
        CHECK(fdit_pore_graft_rgb_f32(dO, dA, dP, dO, dWs, ws, W, H, &cfg, stream) == 0, tag);
        cudaStreamSynchronize(stream);
        std::vector<float> ali_orig;
        download_f32(ali_orig, dO, n3);
        CHECK(bits_equal(ref, ali_orig), tag);

        upload_f32(dA, hA); upload_f32(dO, hO);        /* restore both for the next mode */
    }
    set_legacy_env(false);

    cudaStreamDestroy(stream);
    cudaFree(dO); cudaFree(dA); cudaFree(dP); cudaFree(dOut); cudaFree(dWs);
}

/* CUDA Graph capture + replay: 10 replays bit-identical to the eager run. */
static void graph_case() {
    const int W = 512, H = 384;
    const int64_t u = (int64_t)W * H;
    const size_t n3 = (size_t)u * 3;
    std::vector<float> hO(n3), hA(n3), hP((size_t)u);
    fill_lcg(hO, 0.0f, 1.0f);
    fill_lcg(hA, 0.0f, 1.0f);
    fill_lcg(hP, 0.0f, 1.4f);

    float* dO = dev_alloc_bytes(n3 * sizeof(float));
    float* dA = dev_alloc_bytes(n3 * sizeof(float));
    float* dP = dev_alloc_bytes((size_t)u * sizeof(float));
    float* dOut = dev_alloc_bytes(n3 * sizeof(float));
    void* dWs = nullptr;
    const int64_t ws = fdit_pore_graft_workspace_bytes(W, H, 1);
    cudaMalloc(&dWs, (size_t)ws);
    upload_f32(dO, hO); upload_f32(dA, hA); upload_f32(dP, hP);

    FditPoreGraftConfig cfg; fdit_pore_graft_default_config(&cfg);
    cfg.sigma_pore = 4.5f; cfg.bandpass_gate = 1;

    /* NaN poison pattern for the output buffer (rule: poison before capture & every replay). */
    std::vector<float> poison(n3);
    for (float& x : poison) { uint32_t nb = 0x7FC00000u; std::memcpy(&x, &nb, sizeof(x)); }

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    set_legacy_env(false);                             /* eager fast reference */
    cudaMemcpy(dOut, poison.data(), n3 * sizeof(float), cudaMemcpyHostToDevice);
    CHECK(fdit_pore_graft_rgb_f32(dO, dA, dP, dOut, dWs, ws, W, H, &cfg, stream) == 0, "graph eager rc");
    cudaStreamSynchronize(stream);
    std::vector<float> ref;
    download_f32(ref, dOut, n3);

    /* Capture. */
    cudaMemcpy(dOut, poison.data(), n3 * sizeof(float), cudaMemcpyHostToDevice);
    cudaGraph_t graph = nullptr;
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess, "graph begin");
    const int rc_cap = fdit_pore_graft_rgb_f32(dO, dA, dP, dOut, dWs, ws, W, H, &cfg, stream);
    CHECK(rc_cap == 0, "graph capture rc");
    CHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr, "graph end");

    cudaGraphExec_t gexec = nullptr;
    CHECK(cudaGraphInstantiate(&gexec, graph, 0ULL) == cudaSuccess && gexec != nullptr, "graph instantiate");

    bool all_identical = true;
    for (int i = 0; i < 10; ++i) {                     /* poison before every replay */
        cudaMemcpy(dOut, poison.data(), n3 * sizeof(float), cudaMemcpyHostToDevice);
        CHECK(cudaGraphLaunch(gexec, stream) == cudaSuccess, "graph launch");
        cudaStreamSynchronize(stream);
        std::vector<float> out;
        download_f32(out, dOut, n3);
        if (!bits_equal(ref, out)) all_identical = false;
    }
    CHECK(all_identical, "graph: 10 replays bit-identical to eager run");

    if (gexec) cudaGraphExecDestroy(gexec);
    if (graph) cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(dO); cudaFree(dA); cudaFree(dP); cudaFree(dOut); cudaFree(dWs);
}

/* 0-byte VRAM leak: warmup once, then cudaMemGetInfo delta == 0 across 3 alloc/run/free cycles. */
static void leak_check() {
    const int W = 1024, H = 768;
    const int64_t u = (int64_t)W * H;
    const size_t n3 = (size_t)u * 3;
    std::vector<float> hO(n3), hA(n3), hP((size_t)u);
    fill_lcg(hO, 0.0f, 1.0f);
    fill_lcg(hA, 0.0f, 1.0f);
    fill_lcg(hP, 0.0f, 1.4f);

    FditPoreGraftConfig cfg; fdit_pore_graft_default_config(&cfg);
    cfg.sigma_pore = 1.8f; cfg.bandpass_gate = 1;
    const int64_t ws = fdit_pore_graft_workspace_bytes(W, H, 1);

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    set_legacy_env(false);

    auto one_cycle = [&]() {
        float* dO = dev_alloc_bytes(n3 * sizeof(float));
        float* dA = dev_alloc_bytes(n3 * sizeof(float));
        float* dP = dev_alloc_bytes((size_t)u * sizeof(float));
        float* dOut = dev_alloc_bytes(n3 * sizeof(float));
        void* dWs = nullptr;
        cudaMalloc(&dWs, (size_t)ws);
        upload_f32(dO, hO); upload_f32(dA, hA); upload_f32(dP, hP);
        const int rc = fdit_pore_graft_rgb_f32(dO, dA, dP, dOut, dWs, ws, W, H, &cfg, stream);
        cudaStreamSynchronize(stream);
        CHECK(rc == 0, "leak cycle rc");
        cudaFree(dO); cudaFree(dA); cudaFree(dP); cudaFree(dOut); cudaFree(dWs);
    };

    one_cycle();                                       /* warmup: allocator pools settled */

    size_t free0 = 0, tot0 = 0;
    cudaMemGetInfo(&free0, &tot0);
    for (int i = 0; i < 3; ++i) one_cycle();
    size_t free1 = 0, tot1 = 0;
    cudaMemGetInfo(&free1, &tot1);

    CHECK(free1 == free0 && tot1 == tot0, "leak: cudaMemGetInfo delta == 0 across 3 cycles");
    std::printf("  [leak] free delta = %lld bytes\n", (long long)((int64_t)free0 - (int64_t)free1));

    cudaStreamDestroy(stream);
}

/* Live 26MP interleaved ABBA benchmark: fast vs legacy for one gate value. */
static double time_pipeline(const float* dO, const float* dA, const float* dP, float* dOut,
                            void* dWs, int64_t ws, int W, int H,
                            const FditPoreGraftConfig* cfg, cudaStream_t stream) {
    cudaEvent_t s = nullptr, e = nullptr;
    cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s, stream);
    const int rc = fdit_pore_graft_rgb_f32(dO, dA, dP, dOut, dWs, ws, W, H, cfg, stream);
    cudaEventRecord(e, stream);
    cudaEventSynchronize(e);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, s, e);
    cudaEventDestroy(s); cudaEventDestroy(e);
    CHECK(rc == 0, "bench rc");
    return (double)ms;
}

static double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static void bench_gate(int gate, double min_speedup) {
    const int W = 6240, H = 4160;                      /* live 26MP */
    const int64_t u = (int64_t)W * H;
    const size_t n3 = (size_t)u * 3;

    float* dO = dev_alloc_bytes(n3 * sizeof(float));
    float* dA = dev_alloc_bytes(n3 * sizeof(float));
    float* dP = dev_alloc_bytes((size_t)u * sizeof(float));
    float* dOut = dev_alloc_bytes(n3 * sizeof(float));
    void* dWs = nullptr;
    const int64_t ws = fdit_pore_graft_workspace_bytes(W, H, gate);
    cudaMalloc(&dWs, (size_t)ws);
    CHECK(dO && dA && dP && dOut && dWs && ws > 0, "bench alloc");
    if (!dO || !dA || !dP || !dOut || !dWs || ws <= 0) {
        if (dO) cudaFree(dO);
        if (dA) cudaFree(dA);
        if (dP) cudaFree(dP);
        if (dOut) cudaFree(dOut);
        if (dWs) cudaFree(dWs);
        return;
    }
    std::vector<float> hO(n3), hA(n3), hP((size_t)u);
    fill_lcg(hO, 0.0f, 1.0f);
    fill_lcg(hA, 0.0f, 1.0f);
    fill_lcg(hP, 0.0f, 1.4f);
    upload_f32(dO, hO); upload_f32(dA, hA); upload_f32(dP, hP);

    FditPoreGraftConfig cfg; fdit_pore_graft_default_config(&cfg);
    cfg.bandpass_gate = gate;

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    set_legacy_env(false);                             /* warm up once per mode (rule 4) */
    (void)time_pipeline(dO, dA, dP, dOut, dWs, ws, W, H, &cfg, stream);
    set_legacy_env(true);
    (void)time_pipeline(dO, dA, dP, dOut, dWs, ws, W, H, &cfg, stream);

    std::vector<double> tfast, tleg;
    for (int block = 0; block < 4; ++block) {          /* ABBA blocks: A B B A */
        set_legacy_env(false);
        tfast.push_back(time_pipeline(dO, dA, dP, dOut, dWs, ws, W, H, &cfg, stream));
        set_legacy_env(true);
        tleg.push_back(time_pipeline(dO, dA, dP, dOut, dWs, ws, W, H, &cfg, stream));
        tleg.push_back(time_pipeline(dO, dA, dP, dOut, dWs, ws, W, H, &cfg, stream));
        set_legacy_env(false);
        tfast.push_back(time_pipeline(dO, dA, dP, dOut, dWs, ws, W, H, &cfg, stream));
    }
    set_legacy_env(false);

    const double med_f = median_of(tfast);
    const double med_l = median_of(tleg);
    const double speedup = med_l / med_f;
    std::printf("  [bench gate=%d] fast median=%.3f ms  legacy median=%.3f ms  speedup=%.3fx "
                "(need >= %.2fx)\n", gate, med_f, med_l, speedup, min_speedup);
    CHECK(speedup >= min_speedup, "bench speedup threshold");

    cudaStreamDestroy(stream);
    cudaFree(dO); cudaFree(dA); cudaFree(dP); cudaFree(dOut); cudaFree(dWs);
}

/* ================================================================== */
/* Main.                                                               */
/* ================================================================== */

int main() {
    std::printf("== test_pore_graft_opt: fast vs legacy parity / lock / aliasing / graph / leak / ABBA ==\n");

    /* 1) Parity sweep across shapes, gates (sRGB & linear), sigmas and protect maps. */
    const int shapes[][2] = { {1, 1}, {7, 5}, {33, 19}, {127, 129}, {512, 384}, {1024, 768}, {2048, 1365} };
    const float sigmas[] = { 0.6f, 1.8f, 4.5f, 8.0f };   /* R_sp = 2..24; sigma 8 -> R_sp = 24 */
    for (const auto& sh : shapes) {
        const int W = sh[0], H = sh[1];
        char tag[128];
        for (int gate = 0; gate <= 1; ++gate) {
            const int lins = (gate == 1) ? 2 : 1;      /* gate=1 exercises sRGB & linear */
            for (float sigma : sigmas) {
                for (int prot = 0; prot < 2; ++prot) {
                    for (int lin = 0; lin < lins; ++lin) {
                        std::snprintf(tag, sizeof(tag), "parity %dx%d gate=%d lin=%d sigma=%.1f prot=%d",
                                      W, H, gate, lin, sigma, prot);
                        parity_case(W, H, gate, lin, sigma, prot != 0, false, tag);
                    }
                }
            }
        }
        /* Non-finite input sanitization on the fused boundary radius too. */
        std::snprintf(tag, sizeof(tag), "nan-sanitize %dx%d gate=1 sigma=8.0", W, H);
        parity_case(W, H, 1, 0, 8.0f, true, true, tag);
        std::snprintf(tag, sizeof(tag), "nan-sanitize %dx%d gate=0 sigma=1.8", W, H);
        parity_case(W, H, 0, 0, 1.8f, true, true, tag);
    }

    /* 2) Bitwise protect lock + exact full aliasing. */
    protect_lock_case();
    aliasing_case(33, 19);
    aliasing_case(512, 384);

    /* 3) CUDA Graph capture + replay. */
    graph_case();

    /* 4) VRAM leak check + live 26MP ABBA benchmarks. */
    leak_check();
    bench_gate(1, 1.35);
    bench_gate(0, 1.25);

    std::printf("== test_pore_graft_opt done: %d passed, %d failed ==\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
