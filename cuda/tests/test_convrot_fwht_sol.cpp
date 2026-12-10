/* FD-W32k standalone test: fdit_convrot_fwht256 Zero-Dynamic-SMEM
 * Register-Resident Speed-of-Light ConvRot FWHT-256 + SwiGLU/Concat INT8
 * Quantization path (FDIT_CONVROT_SOL_LEGACY != "1").
 * [0] Error/alignment/alias contract pins (SoL path must reject identically;
 *     adaln K > 4096 keeps cudaErrorInvalidValue on BOTH paths).
 * [1] Exact 0-bit-diff parity matrix vs FDIT_CONVROT_SOL_LEGACY=1 on ALL 4
 *     APIs with hostile BF16 inputs (zeros, +/-bf16 max, subnormals, Inf,
 *     NaN payloads, random bits): memcmp == 0 on q_out AND uint32_t bit
 *     equality on scale_out (std::isnan checked, never x != NAN).
 * [2] CUDA Graph capture + 3x poisoned replay (0-bit-diff) for convrot
 *     (K=12288), swiglu_convrot (K=14336) and concat_swiglu (3072+9216).
 * [3] Warm-up once, then 3-cycle cudaMemGetInfo delta == 0 VRAM leak audit.
 * [4] True palindromic ABBA benchmark (A-B-B-A x2, both paths warmed up
 *     first) at M = 2048 & M = 4096 tokens on production shapes.
 * Pure host C++20 — no __global__, no <<<>>> launches anywhere in this file;
 * every device buffer is cudaMalloc'd and populated exclusively via
 * cudaMemcpy H2D with sizeof-scaled byte counts; device outputs are poisoned
 * (0x5A for q_out, 0x7FC00000 NaN for scale_out) before EVERY run. */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "ferrite_dit_api.h"

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { std::printf("FAIL %s @%d\n", msg, __LINE__); ++g_fail; } \
} while (0)

#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); ++g_fail; } } while (0)

/* Env toggle helpers: the implementation getenv()s FDIT_CONVROT_SOL_LEGACY on
 * EVERY call, never cached in a static bool. */
static void set_legacy(int on) {
    if (on) setenv("FDIT_CONVROT_SOL_LEGACY", "1", 1);
    else    unsetenv("FDIT_CONVROT_SOL_LEGACY");
}

static uint32_t fbits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed != 0 ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
};

/* Hostile BF16 bit patterns: zeros, +/-bf16 max, subnormals, Inf, NaN
 * payloads and raw random bits. */
static uint16_t hostile_bf16_bits(Rng& rng) {
    uint64_t r = rng.next();
    switch (r & 15u) {
    case 0:  return 0x0000u; /* +0 */
    case 1:  return 0x8000u; /* -0 */
    case 2:  return 0x7F7Fu; /* +bf16 max */
    case 3:  return 0xFF7Fu; /* -bf16 max */
    case 4:  return 0x0001u; /* +smallest subnormal */
    case 5:  return 0x8001u; /* -smallest subnormal */
    case 6:  return 0x7F80u; /* +Inf */
    case 7:  return 0xFF80u; /* -Inf */
    case 8:  return 0x7FC0u; /* quiet NaN */
    case 9:  return 0x7FA3u; /* NaN payload */
    case 10: return 0xFFC1u; /* negative NaN payload */
    case 11: return 0x007Fu; /* tiny normal */
    case 12: return 0x3F80u; /* +1.0 */
    case 13: return 0xBF80u; /* -1.0 */
    default: return static_cast<uint16_t>(rng.next() & 0xFFFFu); /* random bits */
    }
}

static void fill_host_bf16(std::vector<uint16_t>& v, size_t n, uint64_t seed) {
    Rng rng(seed);
    v.resize(n);
    for (size_t i = 0; i < n; ++i) v[i] = hostile_bf16_bits(rng);
}

struct DevBuf {
    void* p = nullptr;
    size_t bytes = 0;
    void alloc(size_t b) { bytes = b; CU(cudaMalloc(&p, bytes)); }
    void release() { if (p != nullptr) cudaFree(p); p = nullptr; bytes = 0; }
    void upload(const void* h) { CU(cudaMemcpy(p, h, bytes, cudaMemcpyHostToDevice)); }
    int8_t* i8() const { return static_cast<int8_t*>(p); }
    float* f32() const { return static_cast<float*>(p); }
};

/* Poison device outputs before EVERY run: 0x5A for q_out, 0x7FC00000 NaN for
 * scale_out (byte counts always sizeof-scaled). */
static void poison_q(DevBuf& q) { CU(cudaMemset(q.p, 0x5A, q.bytes)); }
static void poison_scale(DevBuf& s) {
    const size_t n = s.bytes / sizeof(uint32_t);
    std::vector<uint32_t> nanpat(n, 0x7FC00000u);
    CU(cudaMemcpy(s.p, nanpat.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
}

/* Scale parity: std::isnan agreement + uint32_t bit equality (never x != NAN). */
static bool scales_bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) != std::isnan(b[i])) return false;
        if (fbits(a[i]) != fbits(b[i])) return false;
    }
    return true;
}

static bool scales_finite(const std::vector<float>& s) {
    for (size_t i = 0; i < s.size(); ++i) {
        if (std::isnan(s[i]) || std::isinf(s[i])) return false;
    }
    return true;
}

/* ------------------------------------------------------------------ */
/* [1] Parity runners: SoL vs LEGACY, EXACT 0-bit-diff on q_out AND   */
/*     scale_out for every shape / M / hostile-input combination.     */
/* ------------------------------------------------------------------ */

static void parity_convrot(int M, int K, uint64_t seed) {
    std::vector<uint16_t> xh;
    fill_host_bf16(xh, static_cast<size_t>(M) * K, seed);
    DevBuf x, ql, qs, sl, ss;
    x.alloc(static_cast<size_t>(M) * K * sizeof(uint16_t)); x.upload(xh.data());
    ql.alloc(static_cast<size_t>(M) * K);
    qs.alloc(static_cast<size_t>(M) * K);
    sl.alloc(static_cast<size_t>(M) * sizeof(float));
    ss.alloc(static_cast<size_t>(M) * sizeof(float));

    std::vector<int8_t> qL(static_cast<size_t>(M) * K), qS(static_cast<size_t>(M) * K);
    std::vector<float> sL(M), sS(M);

    set_legacy(1); poison_q(ql); poison_scale(sl);
    CHECK(fdit_convrot_quant_i8_bf16(x.p, ql.i8(), sl.f32(), M, K, nullptr) == cudaSuccess, "convrot legacy call");
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(qL.data(), ql.p, qL.size(), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(sL.data(), sl.p, sL.size() * sizeof(float), cudaMemcpyDeviceToHost));

    set_legacy(0); poison_q(qs); poison_scale(ss);
    CHECK(fdit_convrot_quant_i8_bf16(x.p, qs.i8(), ss.f32(), M, K, nullptr) == cudaSuccess, "convrot sol call");
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(qS.data(), qs.p, qS.size(), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(sS.data(), ss.p, sS.size() * sizeof(float), cudaMemcpyDeviceToHost));

    CHECK(std::memcmp(qL.data(), qS.data(), qL.size()) == 0, "convrot q_out 0-bit-diff");
    CHECK(scales_bit_equal(sL, sS), "convrot scale_out 0-bit-diff");
    CHECK(scales_finite(sS), "convrot scale finite (amax >= 0 => no NaN/Inf)");

    x.release(); ql.release(); qs.release(); sl.release(); ss.release();
}

static void parity_swiglu(int M, int K, uint64_t seed) {
    std::vector<uint16_t> xh;
    fill_host_bf16(xh, static_cast<size_t>(M) * 2 * K, seed);
    DevBuf x, ql, qs, sl, ss;
    x.alloc(static_cast<size_t>(M) * 2 * K * sizeof(uint16_t)); x.upload(xh.data());
    ql.alloc(static_cast<size_t>(M) * K);
    qs.alloc(static_cast<size_t>(M) * K);
    sl.alloc(static_cast<size_t>(M) * sizeof(float));
    ss.alloc(static_cast<size_t>(M) * sizeof(float));

    std::vector<int8_t> qL(static_cast<size_t>(M) * K), qS(static_cast<size_t>(M) * K);
    std::vector<float> sL(M), sS(M);

    set_legacy(1); poison_q(ql); poison_scale(sl);
    CHECK(fdit_swiglu_convrot_quant_i8_bf16(x.p, ql.i8(), sl.f32(), M, K, nullptr) == cudaSuccess, "swiglu legacy call");
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(qL.data(), ql.p, qL.size(), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(sL.data(), sl.p, sL.size() * sizeof(float), cudaMemcpyDeviceToHost));

    set_legacy(0); poison_q(qs); poison_scale(ss);
    CHECK(fdit_swiglu_convrot_quant_i8_bf16(x.p, qs.i8(), ss.f32(), M, K, nullptr) == cudaSuccess, "swiglu sol call");
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(qS.data(), qs.p, qS.size(), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(sS.data(), ss.p, sS.size() * sizeof(float), cudaMemcpyDeviceToHost));

    CHECK(std::memcmp(qL.data(), qS.data(), qL.size()) == 0, "swiglu q_out 0-bit-diff");
    CHECK(scales_bit_equal(sL, sS), "swiglu scale_out 0-bit-diff");
    CHECK(scales_finite(sS), "swiglu scale finite");

    x.release(); ql.release(); qs.release(); sl.release(); ss.release();
}

static void parity_concat(int M, int H, int mlp_h, uint64_t seed) {
    std::vector<uint16_t> ah, gh;
    fill_host_bf16(ah, static_cast<size_t>(M) * H, seed);
    fill_host_bf16(gh, static_cast<size_t>(M) * 2 * mlp_h, seed + 0xABCDEFull);
    const size_t k_tot = static_cast<size_t>(H) + mlp_h;
    DevBuf a, g, ql, qs, sl, ss;
    a.alloc(static_cast<size_t>(M) * H * sizeof(uint16_t)); a.upload(ah.data());
    g.alloc(static_cast<size_t>(M) * 2 * mlp_h * sizeof(uint16_t)); g.upload(gh.data());
    ql.alloc(k_tot * M);
    qs.alloc(k_tot * M);
    sl.alloc(static_cast<size_t>(M) * sizeof(float));
    ss.alloc(static_cast<size_t>(M) * sizeof(float));

    std::vector<int8_t> qL(k_tot * M), qS(k_tot * M);
    std::vector<float> sL(M), sS(M);

    set_legacy(1); poison_q(ql); poison_scale(sl);
    CHECK(fdit_concat_swiglu_convrot_quant_i8_bf16(a.p, g.p, ql.i8(), sl.f32(), M, H, mlp_h, nullptr) == cudaSuccess,
          "concat legacy call");
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(qL.data(), ql.p, qL.size(), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(sL.data(), sl.p, sL.size() * sizeof(float), cudaMemcpyDeviceToHost));

    set_legacy(0); poison_q(qs); poison_scale(ss);
    CHECK(fdit_concat_swiglu_convrot_quant_i8_bf16(a.p, g.p, qs.i8(), ss.f32(), M, H, mlp_h, nullptr) == cudaSuccess,
          "concat sol call");
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(qS.data(), qs.p, qS.size(), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(sS.data(), ss.p, sS.size() * sizeof(float), cudaMemcpyDeviceToHost));

    CHECK(std::memcmp(qL.data(), qS.data(), qL.size()) == 0, "concat q_out 0-bit-diff");
    CHECK(scales_bit_equal(sL, sS), "concat scale_out 0-bit-diff");
    CHECK(scales_finite(sS), "concat scale finite");

    a.release(); g.release(); ql.release(); qs.release(); sl.release(); ss.release();
}

static void parity_adaln(int M, int K, uint64_t seed) {
    std::vector<uint16_t> xh, mh, sh;
    fill_host_bf16(xh, static_cast<size_t>(M) * K, seed);
    fill_host_bf16(mh, static_cast<size_t>(K), seed + 0x1234567ull);
    fill_host_bf16(sh, static_cast<size_t>(K), seed + 0x7654321ull);
    DevBuf x, ms, mb_, ql, qs, sl, ss;
    x.alloc(static_cast<size_t>(M) * K * sizeof(uint16_t)); x.upload(xh.data());
    ms.alloc(static_cast<size_t>(K) * sizeof(uint16_t)); ms.upload(mh.data());
    mb_.alloc(static_cast<size_t>(K) * sizeof(uint16_t)); mb_.upload(sh.data());
    ql.alloc(static_cast<size_t>(M) * K);
    qs.alloc(static_cast<size_t>(M) * K);
    sl.alloc(static_cast<size_t>(M) * sizeof(float));
    ss.alloc(static_cast<size_t>(M) * sizeof(float));

    std::vector<int8_t> qL(static_cast<size_t>(M) * K), qS(static_cast<size_t>(M) * K);
    std::vector<float> sL(M), sS(M);

    set_legacy(1); poison_q(ql); poison_scale(sl);
    CHECK(fdit_adaln_convrot_quant_i8_bf16(x.p, ms.p, mb_.p, ql.i8(), sl.f32(), M, K, 1e-6f, nullptr) == cudaSuccess,
          "adaln legacy call");
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(qL.data(), ql.p, qL.size(), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(sL.data(), sl.p, sL.size() * sizeof(float), cudaMemcpyDeviceToHost));

    set_legacy(0); poison_q(qs); poison_scale(ss);
    CHECK(fdit_adaln_convrot_quant_i8_bf16(x.p, ms.p, mb_.p, qs.i8(), ss.f32(), M, K, 1e-6f, nullptr) == cudaSuccess,
          "adaln sol call");
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(qS.data(), qs.p, qS.size(), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(sS.data(), ss.p, sS.size() * sizeof(float), cudaMemcpyDeviceToHost));

    CHECK(std::memcmp(qL.data(), qS.data(), qL.size()) == 0, "adaln q_out 0-bit-diff");
    CHECK(scales_bit_equal(sL, sS), "adaln scale_out 0-bit-diff");
    CHECK(scales_finite(sS), "adaln scale finite");

    x.release(); ms.release(); mb_.release(); ql.release(); qs.release(); sl.release(); ss.release();
}

/* ------------------------------------------------------------------ */
/* [2] CUDA Graph capture + 3x poisoned replay (0-bit-diff).          */
/* ------------------------------------------------------------------ */

template <typename Launch>
static void graph_replay_parity(Launch launch, DevBuf& q, DevBuf& s,
                                const std::vector<int8_t>& qref, const std::vector<float>& sref,
                                const char* name) {
    cudaStream_t st = nullptr;
    CU(cudaStreamCreate(&st));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CU(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    launch(st);
    CU(cudaStreamEndCapture(st, &graph));
    CHECK(graph != nullptr, "graph capture non-null");
    if (graph == nullptr) { cudaStreamDestroy(st); return; }
    CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess, "graph instantiate");
    for (int rep = 0; rep < 3; ++rep) {
        poison_q(q); poison_scale(s); /* poison before EVERY replay */
        CU(cudaGraphLaunch(exec, st));
        CU(cudaStreamSynchronize(st));
        std::vector<int8_t> qh(qref.size());
        std::vector<float> sh(sref.size());
        CU(cudaMemcpy(qh.data(), q.p, q.bytes, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(sh.data(), s.p, s.bytes, cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(qh.data(), qref.data(), qref.size()) == 0, "graph replay q_out 0-bit-diff");
        CHECK(scales_bit_equal(sh, sref), "graph replay scale_out 0-bit-diff");
    }
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(st);
    (void)name;
}

static void graph_tests() {
    /* convrot_quant K=12288 (kGPW=2 path), M=17. */
    {
        const int M = 17, K = 12288;
        std::vector<uint16_t> xh;
        fill_host_bf16(xh, static_cast<size_t>(M) * K, 0xC0FFEEull);
        DevBuf x, q, s;
        x.alloc(static_cast<size_t>(M) * K * sizeof(uint16_t)); x.upload(xh.data());
        q.alloc(static_cast<size_t>(M) * K);
        s.alloc(static_cast<size_t>(M) * sizeof(float));

        set_legacy(0); poison_q(q); poison_scale(s);
        CHECK(fdit_convrot_quant_i8_bf16(x.p, q.i8(), s.f32(), M, K, nullptr) == cudaSuccess, "graph convrot eager");
        CU(cudaDeviceSynchronize());
        std::vector<int8_t> qref(static_cast<size_t>(M) * K);
        std::vector<float> sref(M);
        CU(cudaMemcpy(qref.data(), q.p, q.bytes, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(sref.data(), s.p, s.bytes, cudaMemcpyDeviceToHost));

        graph_replay_parity([&](cudaStream_t st) {
            fdit_convrot_quant_i8_bf16(x.p, q.i8(), s.f32(), M, K, st);
        }, q, s, qref, sref, "convrot K=12288");
        x.release(); q.release(); s.release();
    }
    /* swiglu_convrot_quant K=14336 (kGPW=2 path), M=17. */
    {
        const int M = 17, K = 14336;
        std::vector<uint16_t> xh;
        fill_host_bf16(xh, static_cast<size_t>(M) * 2 * K, 0xFACEFEEDull);
        DevBuf x, q, s;
        x.alloc(static_cast<size_t>(M) * 2 * K * sizeof(uint16_t)); x.upload(xh.data());
        q.alloc(static_cast<size_t>(M) * K);
        s.alloc(static_cast<size_t>(M) * sizeof(float));

        set_legacy(0); poison_q(q); poison_scale(s);
        CHECK(fdit_swiglu_convrot_quant_i8_bf16(x.p, q.i8(), s.f32(), M, K, nullptr) == cudaSuccess, "graph swiglu eager");
        CU(cudaDeviceSynchronize());
        std::vector<int8_t> qref(static_cast<size_t>(M) * K);
        std::vector<float> sref(M);
        CU(cudaMemcpy(qref.data(), q.p, q.bytes, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(sref.data(), s.p, s.bytes, cudaMemcpyDeviceToHost));

        graph_replay_parity([&](cudaStream_t st) {
            fdit_swiglu_convrot_quant_i8_bf16(x.p, q.i8(), s.f32(), M, K, st);
        }, q, s, qref, sref, "swiglu K=14336");
        x.release(); q.release(); s.release();
    }
    /* concat_swiglu_convrot_quant (3072 + 9216 = 12288), M=17. */
    {
        const int M = 17, H = 3072, mlp_h = 9216;
        const size_t k_tot = static_cast<size_t>(H) + mlp_h;
        std::vector<uint16_t> ah, gh;
        fill_host_bf16(ah, static_cast<size_t>(M) * H, 0x5A5A5A5Au);
        fill_host_bf16(gh, static_cast<size_t>(M) * 2 * mlp_h, 0xA5A5A5A5u);
        DevBuf a, g, q, s;
        a.alloc(static_cast<size_t>(M) * H * sizeof(uint16_t)); a.upload(ah.data());
        g.alloc(static_cast<size_t>(M) * 2 * mlp_h * sizeof(uint16_t)); g.upload(gh.data());
        q.alloc(k_tot * M);
        s.alloc(static_cast<size_t>(M) * sizeof(float));

        set_legacy(0); poison_q(q); poison_scale(s);
        CHECK(fdit_concat_swiglu_convrot_quant_i8_bf16(a.p, g.p, q.i8(), s.f32(), M, H, mlp_h, nullptr) == cudaSuccess,
              "graph concat eager");
        CU(cudaDeviceSynchronize());
        std::vector<int8_t> qref(k_tot * M);
        std::vector<float> sref(M);
        CU(cudaMemcpy(qref.data(), q.p, q.bytes, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(sref.data(), s.p, s.bytes, cudaMemcpyDeviceToHost));

        graph_replay_parity([&](cudaStream_t st) {
            fdit_concat_swiglu_convrot_quant_i8_bf16(a.p, g.p, q.i8(), s.f32(), M, H, mlp_h, st);
        }, q, s, qref, sref, "concat 3072+9216");
        a.release(); g.release(); q.release(); s.release();
    }
}

/* ------------------------------------------------------------------ */
/* [3] 3-cycle 0 B VRAM leak audit (warm up once first).              */
/* ------------------------------------------------------------------ */

static void run_all_apis_once() {
    const int M = 8;
    std::vector<uint16_t> xh, mh;
    fill_host_bf16(xh, static_cast<size_t>(M) * 4096, 0x1234ull);
    fill_host_bf16(mh, 4096u * 2u, 0x5678ull);
    DevBuf x, ms, mb_, q, s;
    x.alloc(static_cast<size_t>(M) * 4096 * sizeof(uint16_t)); x.upload(xh.data());
    ms.alloc(4096u * sizeof(uint16_t)); ms.upload(mh.data());
    mb_.alloc(4096u * sizeof(uint16_t)); mb_.upload(mh.data() + 4096u);
    q.alloc(static_cast<size_t>(M) * 4096);
    s.alloc(static_cast<size_t>(M) * sizeof(float));

    set_legacy(0);
    CHECK(fdit_convrot_quant_i8_bf16(x.p, q.i8(), s.f32(), M, 4096, nullptr) == cudaSuccess, "leak convrot");
    CHECK(fdit_adaln_convrot_quant_i8_bf16(x.p, ms.p, mb_.p, q.i8(), s.f32(), M, 4096, 1e-6f, nullptr) == cudaSuccess,
          "leak adaln");
    CHECK(fdit_swiglu_convrot_quant_i8_bf16(x.p, q.i8(), s.f32(), M, 2048, nullptr) == cudaSuccess, "leak swiglu");
    /* attn == mlp_gu == x is legal (only q_out aliasing is rejected); both
     * views are exactly [M, 2*2048] bf16 = the full x buffer. */
    CHECK(fdit_concat_swiglu_convrot_quant_i8_bf16(x.p, x.p, q.i8(), s.f32(), M, 2048, 2048, nullptr) == cudaSuccess,
          "leak concat");
    CU(cudaDeviceSynchronize());

    x.release(); ms.release(); mb_.release(); q.release(); s.release();
}

static void vram_leak_audit() {
    run_all_apis_once(); /* warm up once before auditing */
    size_t free0 = 0, total0 = 0;
    CU(cudaMemGetInfo(&free0, &total0));
    for (int cycle = 0; cycle < 3; ++cycle) run_all_apis_once();
    size_t free1 = 0, total1 = 0;
    CU(cudaMemGetInfo(&free1, &total1));
    CHECK(free1 == free0, "3-cycle VRAM leak audit delta == 0");
    std::printf("VRAM audit: free %zu -> %zu bytes (delta %lld)\n",
                free0, free1, static_cast<long long>(free1) - static_cast<long long>(free0));
}

/* ------------------------------------------------------------------ */
/* [4] True palindromic ABBA benchmark (A-B-B-A x2).                  */
/* ------------------------------------------------------------------ */

template <typename Fn>
static double bench_ms(Fn fn, int iters) {
    fn(); /* per-segment warm-up inside the timed region's path */
    CU(cudaDeviceSynchronize());
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    CU(cudaDeviceSynchronize());
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(iters);
}

template <typename Call>
static void abba_shape(const char* name, Call call, int iters) {
    set_legacy(1); bench_ms(call, iters); /* warm legacy path */
    set_legacy(0); bench_ms(call, iters); /* warm SoL path */
    double a_sum = 0.0, b_sum = 0.0;
    for (int round = 0; round < 2; ++round) {
        set_legacy(1); const double a1 = bench_ms(call, iters);
        set_legacy(0); const double b1 = bench_ms(call, iters);
        const double b2 = bench_ms(call, iters); /* env still SoL */
        set_legacy(1); const double a2 = bench_ms(call, iters);
        const double a_mid = 0.5 * (a1 + a2);
        const double b_mid = 0.5 * (b1 + b2);
        a_sum += a_mid; b_sum += b_mid;
        std::printf("ABBA %s round %d: legacy %.3f ms | sol %.3f ms\n", name, round, a_mid, b_mid);
    }
    const double a_avg = a_sum * 0.5, b_avg = b_sum * 0.5;
    std::printf("ABBA %s avg: legacy %.3f ms | sol %.3f ms | speedup %.2fx\n",
                name, a_avg, b_avg, (b_avg > 0.0) ? (a_avg / b_avg) : 0.0);
    CHECK(a_avg > 0.0 && b_avg > 0.0, "ABBA timings positive");
}

static void benchmarks() {
    const int Ms[2] = {2048, 4096};

    /* convrot_quant production shapes. */
    {
        const int Ks[3] = {7168, 12288, 16384};
        const int max_k = 16384, max_m = 4096;
        DevBuf x, q, s;
        x.alloc(static_cast<size_t>(max_m) * max_k * sizeof(uint16_t));
        std::vector<uint16_t> xh;
        fill_host_bf16(xh, static_cast<size_t>(max_m) * max_k, 0xBEEFull);
        x.upload(xh.data());
        q.alloc(static_cast<size_t>(max_m) * max_k);
        s.alloc(static_cast<size_t>(max_m) * sizeof(float));
        for (int mi = 0; mi < 2; ++mi) {
            for (int ki = 0; ki < 3; ++ki) {
                const int M = Ms[mi], K = Ks[ki];
                char name[64];
                std::snprintf(name, sizeof(name), "convrot M=%d K=%d", M, K);
                abba_shape(name, [&] { fdit_convrot_quant_i8_bf16(x.p, q.i8(), s.f32(), M, K, nullptr); }, 4);
            }
        }
        x.release(); q.release(); s.release();
    }

    /* swiglu_convrot_quant production shapes. */
    {
        const int Ks[4] = {9216, 12288, 14336, 16384};
        const int max_k = 16384, max_m = 4096;
        DevBuf x, q, s;
        x.alloc(static_cast<size_t>(max_m) * 2 * max_k * sizeof(uint16_t));
        std::vector<uint16_t> xh;
        fill_host_bf16(xh, static_cast<size_t>(max_m) * 2 * max_k, 0xFEEDull);
        x.upload(xh.data());
        q.alloc(static_cast<size_t>(max_m) * max_k);
        s.alloc(static_cast<size_t>(max_m) * sizeof(float));
        for (int mi = 0; mi < 2; ++mi) {
            for (int ki = 0; ki < 4; ++ki) {
                const int M = Ms[mi], K = Ks[ki];
                char name[64];
                std::snprintf(name, sizeof(name), "swiglu M=%d K=%d", M, K);
                abba_shape(name, [&] { fdit_swiglu_convrot_quant_i8_bf16(x.p, q.i8(), s.f32(), M, K, nullptr); }, 4);
            }
        }
        x.release(); q.release(); s.release();
    }

    /* concat_swiglu_convrot_quant production shapes. */
    {
        const int pairs[2][2] = {{3072, 9216}, {4096, 16384}};
        const int max_h = 4096, max_mlp = 16384, max_m = 4096;
        DevBuf a, g, q, s;
        a.alloc(static_cast<size_t>(max_m) * max_h * sizeof(uint16_t));
        g.alloc(static_cast<size_t>(max_m) * 2 * max_mlp * sizeof(uint16_t));
        std::vector<uint16_t> ah, gh;
        fill_host_bf16(ah, static_cast<size_t>(max_m) * max_h, 0xAAAAull);
        fill_host_bf16(gh, static_cast<size_t>(max_m) * 2 * max_mlp, 0xBBBBull);
        a.upload(ah.data());
        g.upload(gh.data());
        q.alloc(static_cast<size_t>(max_m) * (max_h + max_mlp));
        s.alloc(static_cast<size_t>(max_m) * sizeof(float));
        for (int mi = 0; mi < 2; ++mi) {
            for (int pi = 0; pi < 2; ++pi) {
                const int M = Ms[mi], H = pairs[pi][0], mlp_h = pairs[pi][1];
                char name[80];
                std::snprintf(name, sizeof(name), "concat M=%d (%d,%d)", M, H, mlp_h);
                abba_shape(name, [&] { fdit_concat_swiglu_convrot_quant_i8_bf16(a.p, g.p, q.i8(), s.f32(), M, H, mlp_h, nullptr); }, 4);
            }
        }
        a.release(); g.release(); q.release(); s.release();
    }
}

/* ------------------------------------------------------------------ */

int main() {
    /* [0] Error / alignment / alias contract pins (identical on both paths). */
    for (int legacy = 1; legacy >= 0; --legacy) {
        set_legacy(legacy != 0);
        const char* tag = legacy ? "legacy" : "sol";
        char msg[96];
        std::snprintf(msg, sizeof(msg), "%s convrot K-not-multiple-of-256 reject", tag);
        CHECK(fdit_convrot_quant_i8_bf16(nullptr, nullptr, nullptr, 1, 255, nullptr) == cudaErrorInvalidValue, msg);
        std::snprintf(msg, sizeof(msg), "%s adaln K=4352 reject (n_groups>16)", tag);
        DevBuf x4352, q4352, s4352;
        x4352.alloc(4352u * sizeof(uint16_t));
        q4352.alloc(4352u);
        s4352.alloc(sizeof(float));
        CHECK(fdit_adaln_convrot_quant_i8_bf16(x4352.p, x4352.p, x4352.p, q4352.i8(), s4352.f32(), 1, 4352, 1e-6f, nullptr)
              == cudaErrorInvalidValue, msg);
        x4352.release(); q4352.release(); s4352.release();
        std::snprintf(msg, sizeof(msg), "%s concat alias reject", tag);
        DevBuf xa, qa, sa;
        xa.alloc(256u * sizeof(uint16_t));
        qa.alloc(512u);
        sa.alloc(sizeof(float));
        CHECK(fdit_concat_swiglu_convrot_quant_i8_bf16(qa.i8(), xa.p, qa.i8(), sa.f32(), 1, 256, 256, nullptr)
              == cudaErrorInvalidValue, msg);
        xa.release(); qa.release(); sa.release();
        std::snprintf(msg, sizeof(msg), "%s swiglu null reject", tag);
        CHECK(fdit_swiglu_convrot_quant_i8_bf16(nullptr, nullptr, nullptr, 1, 256, nullptr) == cudaErrorInvalidValue, msg);
    }

    /* [1] Exact 0-bit-diff parity matrices. */
    {
        const int Ks[] = {256, 3072, 4096, 5376, 7168, 8960, 9216, 12288, 14336, 16384, 17152, 20480};
        const int Ms[] = {1, 17, 128, 512};
        uint64_t seed = 0x9E3779B97F4A7C15ull;
        for (int ki = 0; ki < static_cast<int>(sizeof(Ks) / sizeof(Ks[0])); ++ki) {
            for (int mi = 0; mi < static_cast<int>(sizeof(Ms) / sizeof(Ms[0])); ++mi) {
                parity_convrot(Ms[mi], Ks[ki], seed += 0x100000001B3ull);
            }
        }
        std::printf("convrot parity matrix done (pass=%d fail=%d)\n", g_pass, g_fail);
    }
    {
        const int Ks[] = {256, 3072, 8960, 9216, 12288, 14336, 16384, 17152};
        const int Ms[] = {1, 17, 256};
        uint64_t seed = 0xDEADBEEFCAFEBABEull;
        for (int ki = 0; ki < static_cast<int>(sizeof(Ks) / sizeof(Ks[0])); ++ki) {
            for (int mi = 0; mi < static_cast<int>(sizeof(Ms) / sizeof(Ms[0])); ++mi) {
                parity_swiglu(Ms[mi], Ks[ki], seed += 0x2B0D0E7ull);
            }
        }
        std::printf("swiglu parity matrix done (pass=%d fail=%d)\n", g_pass, g_fail);
    }
    {
        const int pairs[][2] = {{256, 256}, {3072, 9216}, {4096, 12288}, {4096, 16384}, {3072, 14336}};
        const int Ms[] = {1, 17, 256};
        uint64_t seed = 0x0123456789ABCDEFull;
        for (int pi = 0; pi < static_cast<int>(sizeof(pairs) / sizeof(pairs[0])); ++pi) {
            for (int mi = 0; mi < static_cast<int>(sizeof(Ms) / sizeof(Ms[0])); ++mi) {
                parity_concat(Ms[mi], pairs[pi][0], pairs[pi][1], seed += 0x3C4D5E6ull);
            }
        }
        std::printf("concat parity matrix done (pass=%d fail=%d)\n", g_pass, g_fail);
    }
    {
        const int Ks[] = {256, 3072, 4096};
        const int Ms[] = {1, 17, 256};
        uint64_t seed = 0xFEDCBA9876543210ull;
        for (int ki = 0; ki < static_cast<int>(sizeof(Ks) / sizeof(Ks[0])); ++ki) {
            for (int mi = 0; mi < static_cast<int>(sizeof(Ms) / sizeof(Ms[0])); ++mi) {
                parity_adaln(Ms[mi], Ks[ki], seed += 0x4D5E6F7ull);
            }
        }
        std::printf("adaln parity matrix done (pass=%d fail=%d)\n", g_pass, g_fail);
    }

    /* [2] CUDA Graph capture + 3x poisoned replay. */
    graph_tests();
    std::printf("graph replay tests done (pass=%d fail=%d)\n", g_pass, g_fail);

    /* [3] VRAM leak audit. */
    vram_leak_audit();

    /* [4] Palindromic ABBA benchmarks. */
    benchmarks();

    set_legacy(0);
    std::printf("== convrot fwht sol: pass=%d fail=%d ==\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}