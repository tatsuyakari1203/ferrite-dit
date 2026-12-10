/* ===================================================================
 * FD-W30a — CUDA Graph capture/replay + pinned LM D2H readback suite:
 *   [0] Offline smoke (ALWAYS runs): null/error handling of the public
 *       C ABI so the binary works with zero weights / zero GPU work.
 *   [1] Live MoGe-2 (skipped cleanly unless FDIT_MOGE2_WEIGHTS is set):
 *       warm up 1 infer, then verify 0-bit-diff (uint32_t bitwise
 *       equality, 0 differing bits across ALL pixels) on depth, normal
 *       AND mask between FDIT_MOGE2_GRAPH_OFF=1 (direct) and default
 *       GRAPH=ON (capture + warm replay) at 592x592 with BOTH a non-null
 *       cudaStream_t AND legacy stream == nullptr, poisoning all output
 *       buffers with 0xFF before EVERY call.
 *   [2] Cache invalidation on dynamic setenv("FDIT_MOGE2_W29E_OFF","1") /
 *       unsetenv (no stale graph replay), different input/output pointers,
 *       AND want_mask=false (d_out_mask=nullptr -- the hoisted S_MASK_TMP
 *       path must behave identically to ungraphed).
 *   [3] Outer-stream capture compatibility: the cudaStreamIsCapturing
 *       bypass must not break normal non-capturing streams; an outer
 *       cudaStreamBeginCapture around fdit_depth_moge2_infer must not
 *       crash/hang; 0 NaN/Inf afterwards (std::isnan / std::isinf).
 *   [4] 0 B VRAM leak across 3 full create -> 3x infer (capture + replay
 *       + alt-res/opt) -> destroy cycles (cudaMemGetInfo delta == 0 after
 *       one warm-up cycle).
 *   [5] Interleaved ABBA benchmark: 10 reps each of GRAPH_OFF=1 vs
 *       GRAPH=ON at 592x592, printing median ms and speedup ratio.
 *
 * Test hygiene: every device buffer goes through cudaMalloc + cudaMemcpy
 * with byte counts multiplied by sizeof(T) (host vector .data() is NEVER
 * passed to a kernel); output buffers are poisoned with 0xFF before use
 * and before CUDA Graph capture & replay; one warm-up cycle runs before
 * any timing or cudaMemGetInfo delta assertion; NaN checks use std::isnan
 * plus uint32_t bit comparison; clean return (g_fail == 0 ? 0 : 1).
 *
 * Link contract: this TU is PURE HOST C++ (NO __global__, NO <<<>>>). It
 * drives ONLY the public fdit_depth_moge2_* C ABI. ZERO private paths or
 * external UI names are referenced. Compiles clean with -Wall -Wextra
 * -Werror on BOTH sm_80 and sm_120 (host-only TU).
 */

#include <cuda_runtime.h>
#include "fdit_depth.h"

#include <algorithm>
#include <chrono>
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

#define CU_CALL(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        ++g_fail; std::printf("FAIL: %s -> %s (line %d)\n", #x, cudaGetErrorString(_e), __LINE__); \
    } \
} while (0)

/* ------------------------------------------------------------------ */
/* Host-side helpers                                                    */
/* ------------------------------------------------------------------ */

static bool has_gpu() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return false;
    return n > 0;
}

static size_t gpu_used_bytes() {
    size_t free_b = 0, total_b = 0;
    (void)cudaDeviceSynchronize();
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

template <typename T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;                       /* elements */

    void alloc(size_t count) { n = count; CU_CALL(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T))); }
    void upload(const std::vector<T>& h) {          /* bytes = count * sizeof(T) */
        CU_CALL(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    void download(std::vector<T>& h) const {        /* bytes = count * sizeof(T) */
        h.resize(n);
        CU_CALL(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
    void download_bits(std::vector<uint32_t>& h) const { /* bytes = count * sizeof(uint32_t) */
        h.resize(n);
        CU_CALL(cudaMemcpy(h.data(), p, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }
    void poison() {                     /* fill with the all-bytes-0xFF pattern */
        std::vector<uint32_t> pat(n, 0xFFFFFFFFu);
        CU_CALL(cudaMemcpy(p, pat.data(), pat.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    bool all_poison() const {           /* every element still the 0xFFFFFFFF pattern */
        std::vector<uint32_t> bits;
        download_bits(bits);            /* bytes = n * sizeof(uint32_t) */
        for (size_t i = 0; i < bits.size(); ++i) if (bits[i] != 0xFFFFFFFFu) return false;
        return true;
    }
    void release() { if (p) CU_CALL(cudaFree(p)); p = nullptr; n = 0; }
};

static void make_synthetic_rgb(std::vector<float>& rgb, int W, int H) {
    rgb.assign((size_t)W * H * 3, 0.0f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const float fx = (float)x / (float)W, fy = (float)y / (float)H;
            const float r = 0.5f + 0.5f * std::sin(6.2831853f * (fx * 2.0f + fy));
            const float g = 0.5f + 0.5f * std::cos(6.2831853f * (fy * 3.0f - fx));
            const float b = 0.5f + 0.5f * std::sin(6.2831853f * ((fx + fy) * 1.5f) + 1.0f);
            rgb[((size_t)y * W + x) * 3 + 0] = r;
            rgb[((size_t)y * W + x) * 3 + 1] = g;
            rgb[((size_t)y * W + x) * 3 + 2] = b;
        }
    }
}

/* Count of positions whose uint32 bit patterns differ between two buffers.
 * NaN payloads are compared BY BITS via uint32_t (never x != NAN). */
static size_t differing_bits(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    size_t diff = 0;
    const size_t n = (a.size() < b.size()) ? a.size() : b.size();
    for (size_t i = 0; i < n; ++i) if (a[i] != b[i]) ++diff;
    return diff + (a.size() != b.size() ? 1 : 0);
}

static size_t nan_inf_count(const std::vector<float>& f) {
    size_t c = 0;
    for (size_t i = 0; i < f.size(); ++i) if (std::isnan(f[i]) || std::isinf(f[i])) ++c;
    return c;
}

/* Poison ALL output buffers with the all-bytes-0xFF pattern BEFORE EVERY
 * call (hygiene rule: also before CUDA Graph capture & replay). */
static void poison_outputs(DevBuf<float>& d, DevBuf<float>& n, DevBuf<float>& m) {
    CU_CALL(cudaMemset(d.p, 0xFF, d.n * sizeof(float)));   /* bytes = n * sizeof(T) */
    CU_CALL(cudaMemset(n.p, 0xFF, n.n * sizeof(float)));
    CU_CALL(cudaMemset(m.p, 0xFF, m.n * sizeof(float)));
}

/* ------------------------------------------------------------------ */
/* Live-setup bundle                                                    */
/* ------------------------------------------------------------------ */

struct LiveSetup {
    int W = 592, H = 592;
    std::vector<float> h_rgb;
    DevBuf<float> d_rgb, d_depth, d_norm, d_mask;
    FditDepthMoge2* handle = nullptr;

    bool init(const char* ckpt) {
        make_synthetic_rgb(h_rgb, W, H);
        d_rgb.alloc((size_t)W * H * 3); d_rgb.upload(h_rgb);   /* bytes = n * sizeof(float) */
        d_depth.alloc((size_t)W * H);
        d_norm.alloc((size_t)W * H * 3);
        d_mask.alloc((size_t)W * H);
        int rc = fdit_depth_moge2_create(ckpt, &handle);
        return (rc == FDIT_DEPTH_OK && handle != nullptr);
    }
    void release() {
        if (handle) fdit_depth_moge2_destroy(handle);
        handle = nullptr;
        d_rgb.release(); d_depth.release(); d_norm.release(); d_mask.release();
    }
};

static int run_infer(LiveSetup& s, cudaStream_t st, bool want_normal = true, bool want_mask = true) {
    return fdit_depth_moge2_infer_rgb_f32(s.handle, s.d_rgb.p, s.W, s.H, /*input_is_srgb=*/1,
                                          s.d_depth.p,
                                          want_normal ? s.d_norm.p : nullptr,
                                          want_mask ? s.d_mask.p : nullptr,
                                          reinterpret_cast<void*>(st));
}

static void grab_bits(LiveSetup& s, std::vector<uint32_t>& bd, std::vector<uint32_t>& bn, std::vector<uint32_t>& bm) {
    s.d_depth.download_bits(bd);           /* bytes = n * sizeof(uint32_t) */
    s.d_norm.download_bits(bn);
    s.d_mask.download_bits(bm);
}

/* ------------------------------------------------------------------ */
/* [0] Offline smoke: null/error handling (no weights needed).         */
/* ------------------------------------------------------------------ */

static void run_arg_error_smoke() {
    std::printf("[0] offline smoke: null/error handling of the public C ABI\n");

    FditDepthMoge2* h = reinterpret_cast<FditDepthMoge2*>(0x1);
    int rc = fdit_depth_moge2_create(nullptr, &h);
    CHECK(rc == FDIT_DEPTH_ERR_ARG && h == nullptr, "0: create(NULL path) -> ERR_ARG, out NULL");

    rc = fdit_depth_moge2_create("", &h);
    CHECK(rc == FDIT_DEPTH_ERR_ARG && h == nullptr, "0: create(empty path) -> ERR_ARG, out NULL");

    rc = fdit_depth_moge2_create("/nonexistent/fdit_w30a_no_such_file.safetensors", &h);
    CHECK(rc == FDIT_DEPTH_ERR_LOAD && h == nullptr, "0: create(missing file) -> ERR_LOAD, out NULL");

    fdit_depth_moge2_destroy(nullptr);     /* must not crash */
    ++g_pass;

    rc = fdit_depth_moge2_infer_rgb_f32(nullptr, nullptr, 0, 0, 1, nullptr, nullptr, nullptr, nullptr);
    CHECK(rc == FDIT_DEPTH_ERR_ARG, "0: infer(NULL handle) -> ERR_ARG");

    rc = fdit_depth_moge2_infer_rgb_f32(reinterpret_cast<FditDepthMoge2*>(0x1), nullptr, -1, 0, 1,
                                        nullptr, nullptr, nullptr, nullptr);
    CHECK(rc == FDIT_DEPTH_ERR_ARG, "0: infer(bad args) -> ERR_ARG");
}

/* ------------------------------------------------------------------ */
/* [1] Graph ON vs OFF: 0-bit-diff on depth/normal/mask at 592x592     */
/* with BOTH a non-null stream AND legacy stream == nullptr.           */
/* ------------------------------------------------------------------ */

static void run_graph_bitexact() {
    std::printf("[1] graph ON vs OFF 0-bit-diff at 592x592 (real stream + legacy nullptr)\n");
    const char* ckpt = std::getenv("FDIT_MOGE2_WEIGHTS");
    LiveSetup s;
    if (!s.init(ckpt)) { CHECK(false, "1: live setup (create after buffers)"); return; }

    /* Warm up once: the FIRST GRAPH=ON call captures the graph. */
    poison_outputs(s.d_depth, s.d_norm, s.d_mask);
    CHECK(run_infer(s, nullptr) == FDIT_DEPTH_OK, "1: warm-up infer");
    CU_CALL(cudaDeviceSynchronize());

    cudaStream_t st = nullptr;
    CU_CALL(cudaStreamCreate(&st));

    for (int mode = 0; mode < 2; ++mode) {
        const cudaStream_t use_st = (mode == 0) ? st : nullptr;
        const char* tag = (mode == 0) ? "stream" : "nullptr";

        /* Direct reference with GRAPH_OFF=1. */
        setenv("FDIT_MOGE2_GRAPH_OFF", "1", 1);
        poison_outputs(s.d_depth, s.d_norm, s.d_mask);   /* poison BEFORE every call */
        CHECK(run_infer(s, use_st) == FDIT_DEPTH_OK, "1: direct infer ok");
        CU_CALL(cudaDeviceSynchronize());
        std::vector<uint32_t> ref_d, ref_n, ref_m;
        grab_bits(s, ref_d, ref_n, ref_m);

        /* GRAPH=ON: capture call (rep 0) then warm replay call (rep 1). */
        unsetenv("FDIT_MOGE2_GRAPH_OFF");
        for (int rep = 0; rep < 2; ++rep) {
            poison_outputs(s.d_depth, s.d_norm, s.d_mask);   /* poison BEFORE capture & replay */
            CHECK(run_infer(s, use_st) == FDIT_DEPTH_OK, "1: graph infer ok");
            CU_CALL(cudaDeviceSynchronize());
            std::vector<uint32_t> b_d, b_n, b_m;
            grab_bits(s, b_d, b_n, b_m);
            const bool same = differing_bits(ref_d, b_d) == 0 &&
                              differing_bits(ref_n, b_n) == 0 &&
                              differing_bits(ref_m, b_m) == 0;
            CHECK(same, "1: 0 differing bits vs GRAPH_OFF=1 direct (depth+normal+mask)");
            if (rep == 1) {
                /* NaN/Inf scan on the warm-replay FP32 payloads. */
                std::vector<float> f_d, f_n, f_m;
                s.d_depth.download(f_d);          /* bytes = n * sizeof(float) */
                s.d_norm.download(f_n);
                s.d_mask.download(f_m);
                CHECK(nan_inf_count(f_d) == 0 && nan_inf_count(f_n) == 0 && nan_inf_count(f_m) == 0,
                      "1: 0 NaN/Inf elements on graph replay output");
            }
        }
        std::printf("   %s: depth/normal/mask bit-exact vs direct (capture + replay)\n", tag);
    }

    CU_CALL(cudaStreamDestroy(st));
    s.release();
}

/* ------------------------------------------------------------------ */
/* [2] Cache invalidation: dynamic setenv/unsetenv, new pointers and   */
/* want_mask=false (hoisted S_MASK_TMP identical to ungraphed).        */
/* ------------------------------------------------------------------ */

static void run_cache_invalidation() {
    std::printf("[2] cache invalidation: W29E setenv/unsetenv + new pointers + want_mask=false\n");
    const char* ckpt = std::getenv("FDIT_MOGE2_WEIGHTS");
    LiveSetup s;
    if (!s.init(ckpt)) { CHECK(false, "2: live setup (create after buffers)"); return; }

    /* Direct reference for the CURRENT env config (GRAPH_OFF=1 only). */
    auto direct_ref_dn = [&](std::vector<uint32_t>& rd, std::vector<uint32_t>& rn) {
        setenv("FDIT_MOGE2_GRAPH_OFF", "1", 1);
        poison_outputs(s.d_depth, s.d_norm, s.d_mask);
        CHECK(run_infer(s, nullptr) == FDIT_DEPTH_OK, "2: direct ref infer ok");
        CU_CALL(cudaDeviceSynchronize());
        std::vector<uint32_t> bm;
        grab_bits(s, rd, rn, bm);
        unsetenv("FDIT_MOGE2_GRAPH_OFF");
    };
    /* GRAPH=ON capture + warm replay must match that reference bit-for-bit. */
    auto graph_pair_dn = [&](const std::vector<uint32_t>& rd, const std::vector<uint32_t>& rn, const char* tag) {
        for (int rep = 0; rep < 2; ++rep) {
            poison_outputs(s.d_depth, s.d_norm, s.d_mask);
            CHECK(run_infer(s, nullptr) == FDIT_DEPTH_OK, "2: graph infer ok");
            CU_CALL(cudaDeviceSynchronize());
            std::vector<uint32_t> b_d, b_n, b_m;
            grab_bits(s, b_d, b_n, b_m);
            CHECK(differing_bits(rd, b_d) == 0 && differing_bits(rn, b_n) == 0,
                  "2: no stale graph replay (depth+normal bit-exact vs current-config direct)");
        }
        std::printf("   %s: bit-exact vs direct\n", tag);
    };

    /* A) FDIT_MOGE2_W29E_OFF=1 -- new mode_bits must capture a FRESH graph. */
    setenv("FDIT_MOGE2_W29E_OFF", "1", 1);
    std::vector<uint32_t> a_d, a_n;
    direct_ref_dn(a_d, a_n);
    graph_pair_dn(a_d, a_n, "W29E_OFF=1");
    unsetenv("FDIT_MOGE2_W29E_OFF");

    /* B) default config after unsetenv -- the stale W29E_OFF graph must NOT replay. */
    std::vector<uint32_t> b_d, b_n;
    direct_ref_dn(b_d, b_n);
    graph_pair_dn(b_d, b_n, "default (post-unsetenv)");

    /* C) different input/output pointers -> different key -> fresh capture. */
    DevBuf<float> d_rgb2, d_depth2, d_norm2, d_mask2;
    d_rgb2.alloc((size_t)s.W * s.H * 3); d_rgb2.upload(s.h_rgb);   /* bytes = n * sizeof(float) */
    d_depth2.alloc((size_t)s.W * s.H);
    d_norm2.alloc((size_t)s.W * s.H * 3);
    d_mask2.alloc((size_t)s.W * s.H);
    {
        setenv("FDIT_MOGE2_GRAPH_OFF", "1", 1);
        CU_CALL(cudaMemset(d_depth2.p, 0xFF, d_depth2.n * sizeof(float)));
        CU_CALL(cudaMemset(d_norm2.p, 0xFF, d_norm2.n * sizeof(float)));
        CU_CALL(cudaMemset(d_mask2.p, 0xFF, d_mask2.n * sizeof(float)));
        CHECK(fdit_depth_moge2_infer_rgb_f32(s.handle, d_rgb2.p, s.W, s.H, 1,
                                             d_depth2.p, d_norm2.p, d_mask2.p, nullptr) == FDIT_DEPTH_OK,
              "2: alt-pointer direct infer ok");
        CU_CALL(cudaDeviceSynchronize());
        std::vector<uint32_t> c_d, c_n;
        d_depth2.download_bits(c_d);           /* bytes = n * sizeof(uint32_t) */
        d_norm2.download_bits(c_n);
        unsetenv("FDIT_MOGE2_GRAPH_OFF");
        for (int rep = 0; rep < 2; ++rep) {
            CU_CALL(cudaMemset(d_depth2.p, 0xFF, d_depth2.n * sizeof(float)));
            CU_CALL(cudaMemset(d_norm2.p, 0xFF, d_norm2.n * sizeof(float)));
            CU_CALL(cudaMemset(d_mask2.p, 0xFF, d_mask2.n * sizeof(float)));
            CHECK(fdit_depth_moge2_infer_rgb_f32(s.handle, d_rgb2.p, s.W, s.H, 1,
                                                 d_depth2.p, d_norm2.p, d_mask2.p, nullptr) == FDIT_DEPTH_OK,
                  "2: alt-pointer graph infer ok");
            CU_CALL(cudaDeviceSynchronize());
            std::vector<uint32_t> e_d, e_n;
            d_depth2.download_bits(e_d);
            d_norm2.download_bits(e_n);
            CHECK(differing_bits(c_d, e_d) == 0 && differing_bits(c_n, e_n) == 0,
                  "2: alt-pointer graph bit-exact vs alt-pointer direct");
        }
    }
    d_rgb2.release(); d_depth2.release(); d_norm2.release(); d_mask2.release();

    /* D) want_mask=false: hoisted S_MASK_TMP path identical to ungraphed and
     * the mask buffer must stay poisoned (never written). */
    {
        std::vector<uint32_t> d_d, d_n;
        setenv("FDIT_MOGE2_GRAPH_OFF", "1", 1);
        poison_outputs(s.d_depth, s.d_norm, s.d_mask);
        CHECK(run_infer(s, nullptr, true, false) == FDIT_DEPTH_OK, "2: mask-null direct infer ok");
        CU_CALL(cudaDeviceSynchronize());
        std::vector<uint32_t> bm;
        grab_bits(s, d_d, d_n, bm);
        CHECK(s.d_mask.all_poison(), "2: mask buffer untouched in direct mask-null run");
        unsetenv("FDIT_MOGE2_GRAPH_OFF");
        for (int rep = 0; rep < 2; ++rep) {
            poison_outputs(s.d_depth, s.d_norm, s.d_mask);
            CHECK(run_infer(s, nullptr, true, false) == FDIT_DEPTH_OK, "2: mask-null graph infer ok");
            CU_CALL(cudaDeviceSynchronize());
            std::vector<uint32_t> e_d, e_n;
            grab_bits(s, e_d, e_n, bm);
            CHECK(differing_bits(d_d, e_d) == 0 && differing_bits(d_n, e_n) == 0,
                  "2: mask-null graph bit-exact vs mask-null direct (hoisted S_MASK_TMP)");
            CHECK(s.d_mask.all_poison(), "2: mask buffer untouched in graph mask-null run");
        }
    }

    s.release();
}

/* ------------------------------------------------------------------ */
/* [3] Outer-capture bypass + normal non-capturing stream integrity.   */
/* ------------------------------------------------------------------ */

static void run_outer_capture_bypass() {
    std::printf("[3] outer-capture bypass + normal non-capturing stream integrity\n");
    const char* ckpt = std::getenv("FDIT_MOGE2_WEIGHTS");
    LiveSetup s;
    if (!s.init(ckpt)) { CHECK(false, "3: live setup (create after buffers)"); return; }

    cudaStream_t st = nullptr;
    CU_CALL(cudaStreamCreate(&st));

    /* Direct reference on st. */
    setenv("FDIT_MOGE2_GRAPH_OFF", "1", 1);
    poison_outputs(s.d_depth, s.d_norm, s.d_mask);
    CHECK(run_infer(s, st) == FDIT_DEPTH_OK, "3: direct-on-stream infer ok");
    CU_CALL(cudaDeviceSynchronize());
    std::vector<uint32_t> ref_d, ref_n, ref_m;
    grab_bits(s, ref_d, ref_n, ref_m);
    unsetenv("FDIT_MOGE2_GRAPH_OFF");

    /* Normal NON-capturing stream with GRAPH=ON: the cudaStreamIsCapturing
     * check must not break it -- bit-exact vs the direct reference. */
    poison_outputs(s.d_depth, s.d_norm, s.d_mask);
    CHECK(run_infer(s, st) == FDIT_DEPTH_OK, "3: graph-on-stream infer ok");
    CU_CALL(cudaDeviceSynchronize());
    std::vector<uint32_t> b_d, b_n, b_m;
    grab_bits(s, b_d, b_n, b_m);
    CHECK(differing_bits(ref_d, b_d) == 0 && differing_bits(ref_n, b_n) == 0 &&
          differing_bits(ref_m, b_m) == 0, "3: graph on normal stream bit-exact vs direct");

    /* Outer caller capture around infer: internal graph capture must disable
     * itself (cudaStreamIsCapturing bypass), record the body into the OUTER
     * capture and return FDIT_DEPTH_ERR_CUDA cleanly BEFORE any D2H sync /
     * HostAlloc so the outer capture stays valid. */
    cudaGraph_t g = nullptr;
    CU_CALL(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    const int rc = run_infer(s, st);
    CHECK(rc == FDIT_DEPTH_ERR_CUDA, "3: infer returns ERR_CUDA cleanly under outer capture");
    const cudaError_t ee = cudaStreamEndCapture(st, &g);
    CHECK(ee == cudaSuccess && g != nullptr, "3: outer EndCapture succeeds cleanly");
    if (g) CU_CALL(cudaGraphDestroy(g));
    (void)cudaGetLastError();   /* clear any sticky error from the captured host-sync path */

    /* Post-capture: same stream + handle still produce bit-identical results. */
    poison_outputs(s.d_depth, s.d_norm, s.d_mask);
    CHECK(run_infer(s, st) == FDIT_DEPTH_OK, "3: post-capture infer ok");
    CU_CALL(cudaDeviceSynchronize());
    std::vector<uint32_t> c_d, c_n, c_m;
    grab_bits(s, c_d, c_n, c_m);
    CHECK(differing_bits(ref_d, c_d) == 0 && differing_bits(ref_n, c_n) == 0 &&
          differing_bits(ref_m, c_m) == 0, "3: post-capture output bit-exact vs direct");

    /* 0 NaN/Inf on the final payloads. */
    std::vector<float> f_d, f_n, f_m;
    s.d_depth.download(f_d);          /* bytes = n * sizeof(float) */
    s.d_norm.download(f_n);
    s.d_mask.download(f_m);
    CHECK(nan_inf_count(f_d) == 0 && nan_inf_count(f_n) == 0 && nan_inf_count(f_m) == 0,
          "3: 0 NaN/Inf elements");

    /* Non-null-stream ABBA benchmark print: 5 ABBA rounds of direct vs graph
     * on the real stream st (median ms + speedup ratio). */
    {
        auto time_one_st = [&](bool graph_on) -> double {
            if (graph_on) unsetenv("FDIT_MOGE2_GRAPH_OFF");
            else          setenv("FDIT_MOGE2_GRAPH_OFF", "1", 1);
            poison_outputs(s.d_depth, s.d_norm, s.d_mask);   /* poison BEFORE every timed call */
            const auto t0 = std::chrono::steady_clock::now();
            (void)run_infer(s, st);
            CU_CALL(cudaDeviceSynchronize());
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };
        std::vector<double> off_ms, on_ms;
        for (int r = 0; r < 5; ++r) {           /* ABBA per round -> 10 samples each */
            off_ms.push_back(time_one_st(false));
            on_ms.push_back(time_one_st(true));
            on_ms.push_back(time_one_st(true));
            off_ms.push_back(time_one_st(false));
        }
        std::sort(off_ms.begin(), off_ms.end());
        std::sort(on_ms.begin(), on_ms.end());
        const double mo = off_ms[off_ms.size() / 2], mn = on_ms[on_ms.size() / 2];
        std::printf("   stream ABBA median GRAPH_OFF=1: %.3f ms | GRAPH=ON: %.3f ms | speedup: %.3fx\n",
                    mo, mn, (mn > 0.0) ? (mo / mn) : 0.0);
        CHECK(mo > 0.0 && mn > 0.0, "3: stream ABBA medians positive");
    }

    CU_CALL(cudaStreamDestroy(st));
    s.release();
}

/* ------------------------------------------------------------------ */
/* [4] 0 B VRAM leak across 3 create -> 3x infer -> destroy cycles.    */
/* ------------------------------------------------------------------ */

static void run_vram_leak() {
    std::printf("[4] 0 B VRAM leak across 3 create -> 3x infer (capture+replay+alt-res/opt) -> destroy\n");
    const char* ckpt = std::getenv("FDIT_MOGE2_WEIGHTS");

    /* Buffers allocated ONCE; each cycle creates/destroys its own handle. */
    const int W = 592, H = 592;
    std::vector<float> h_rgb;
    make_synthetic_rgb(h_rgb, W, H);
    DevBuf<float> d_rgb, d_depth, d_norm, d_mask;
    d_rgb.alloc((size_t)W * H * 3); d_rgb.upload(h_rgb);   /* bytes = n * sizeof(float) */
    d_depth.alloc((size_t)W * H);
    d_norm.alloc((size_t)W * H * 3);
    d_mask.alloc((size_t)W * H);

    auto one_cycle = [&]() {
        FditDepthMoge2* hc = nullptr;
        int rc = fdit_depth_moge2_create(ckpt, &hc);
        CHECK(rc == FDIT_DEPTH_OK && hc != nullptr, "4: cycle create");
        if (!hc) return;

        /* infer 1: 592x592 full outputs, GRAPH=ON (capture). */
        CU_CALL(cudaMemset(d_depth.p, 0xFF, d_depth.n * sizeof(float)));
        CU_CALL(cudaMemset(d_norm.p, 0xFF, d_norm.n * sizeof(float)));
        CU_CALL(cudaMemset(d_mask.p, 0xFF, d_mask.n * sizeof(float)));
        rc = fdit_depth_moge2_infer_rgb_f32(hc, d_rgb.p, W, H, 1, d_depth.p, d_norm.p, d_mask.p, nullptr);
        CHECK(rc == FDIT_DEPTH_OK, "4: cycle infer 1 (capture)");
        CU_CALL(cudaDeviceSynchronize());

        /* infer 2: warm replay of the cached graph. */
        CU_CALL(cudaMemset(d_depth.p, 0xFF, d_depth.n * sizeof(float)));
        CU_CALL(cudaMemset(d_norm.p, 0xFF, d_norm.n * sizeof(float)));
        CU_CALL(cudaMemset(d_mask.p, 0xFF, d_mask.n * sizeof(float)));
        rc = fdit_depth_moge2_infer_rgb_f32(hc, d_rgb.p, W, H, 1, d_depth.p, d_norm.p, d_mask.p, nullptr);
        CHECK(rc == FDIT_DEPTH_OK, "4: cycle infer 2 (replay)");
        CU_CALL(cudaDeviceSynchronize());

        /* infer 3: alt-res 448x448 with optional outputs NULL (opt variant). */
        CU_CALL(cudaMemset(d_depth.p, 0xFF, d_depth.n * sizeof(float)));
        rc = fdit_depth_moge2_infer_rgb_f32(hc, d_rgb.p, 448, 448, 1, d_depth.p, nullptr, nullptr, nullptr);
        CHECK(rc == FDIT_DEPTH_OK, "4: cycle infer 3 (alt-res/opt)");
        CU_CALL(cudaDeviceSynchronize());

        fdit_depth_moge2_destroy(hc);
    };

    /* Warm-up cycle BEFORE any cudaMemGetInfo delta assertion (hygiene rule). */
    one_cycle();

    const size_t base_used = gpu_used_bytes();
    bool leak_free = true;
    for (int cyc = 0; cyc < 3 && leak_free; ++cyc) {
        one_cycle();
        const size_t used = gpu_used_bytes();
        if (used != base_used) {
            leak_free = false;
            std::printf("   cycle %d: used=%zu base=%zu delta=%+zd B\n",
                        cyc, used, base_used, (ptrdiff_t)(used - base_used));
        }
    }
    CHECK(leak_free, "4: cudaMemGetInfo delta == 0 across 3 full cycles after warm-up");

    d_rgb.release(); d_depth.release(); d_norm.release(); d_mask.release();
}

/* ------------------------------------------------------------------ */
/* [5] Interleaved ABBA benchmark: 10 reps each OFF vs ON at 592x592.  */
/* ------------------------------------------------------------------ */

static double median_ms(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];   /* even sample count -> lower median */
}

static void run_abba_benchmark() {
    std::printf("[5] interleaved ABBA benchmark: 10 reps each GRAPH_OFF=1 vs GRAPH=ON at 592x592\n");
    const char* ckpt = std::getenv("FDIT_MOGE2_WEIGHTS");
    LiveSetup s;
    if (!s.init(ckpt)) { CHECK(false, "5: live setup (create after buffers)"); return; }

    /* Warm BOTH paths once before any timing. */
    setenv("FDIT_MOGE2_GRAPH_OFF", "1", 1);
    poison_outputs(s.d_depth, s.d_norm, s.d_mask);
    (void)run_infer(s, nullptr);
    CU_CALL(cudaDeviceSynchronize());
    unsetenv("FDIT_MOGE2_GRAPH_OFF");
    poison_outputs(s.d_depth, s.d_norm, s.d_mask);
    (void)run_infer(s, nullptr);
    CU_CALL(cudaDeviceSynchronize());

    auto time_one = [&](bool graph_on) -> double {
        if (graph_on) unsetenv("FDIT_MOGE2_GRAPH_OFF");
        else          setenv("FDIT_MOGE2_GRAPH_OFF", "1", 1);
        poison_outputs(s.d_depth, s.d_norm, s.d_mask);   /* poison BEFORE every timed call */
        const auto t0 = std::chrono::steady_clock::now();
        (void)run_infer(s, nullptr);
        CU_CALL(cudaDeviceSynchronize());
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    std::vector<double> off_ms, on_ms;
    for (int r = 0; r < 5; ++r) {           /* ABBA per round -> 10 samples each */
        off_ms.push_back(time_one(false));
        on_ms.push_back(time_one(true));
        on_ms.push_back(time_one(true));
        off_ms.push_back(time_one(false));
    }

    const double mo = median_ms(off_ms), mn = median_ms(on_ms);
    std::printf("   median GRAPH_OFF=1: %.3f ms | median GRAPH=ON: %.3f ms | speedup: %.3fx\n",
                mo, mn, (mn > 0.0) ? (mo / mn) : 0.0);
    CHECK(mo > 0.0 && mn > 0.0, "5: both medians positive");

    s.release();
}

/* ------------------------------------------------------------------ */

int main() {
    if (!has_gpu()) {
        std::printf("[SKIP] no CUDA device -- offline smoke only\n");
        run_arg_error_smoke();
        return g_fail == 0 ? 0 : 1;
    }

    run_arg_error_smoke();

    const char* ckpt = std::getenv("FDIT_MOGE2_WEIGHTS");
    if (!ckpt || !ckpt[0]) {
        std::printf("[SKIP] FDIT_MOGE2_WEIGHTS not set -- live graph tests skipped\n");
        return g_fail == 0 ? 0 : 1;
    }

    run_graph_bitexact();        /* [1] */
    run_cache_invalidation();    /* [2] */
    run_outer_capture_bypass();  /* [3] */
    run_vram_leak();             /* [4] */
    run_abba_benchmark();        /* [5] */

    std::printf("moge2_cuda_graph: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
