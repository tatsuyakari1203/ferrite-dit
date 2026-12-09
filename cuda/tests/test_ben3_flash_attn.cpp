/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: MIT
 *
 * Wave FD-W26i — standalone verification & ABBA benchmark for the Pure-PTX
 * TF32 Tensor-Core FlashAttention-2 kernel k_attn
 * (mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32, dim3((T+63)/64, 12) x
 * dim3(128), one warp per 16 Q rows) inside fdit_ben3.cu. BEN3 layout:
 * separate Q, K, V, O buffers each [T, 768] (kD = 12 heads x kHd = 64).
 *
 *   a) Numerical parity vs an independent FP64 CPU reference at real BEN3-ish
 *      token counts T = 1, 15, 33, 64, 137, 577 (random inputs):
 *        - q_scale = 1.0f : max_abs <= 1e-3, cosine >= 0.999999
 *        - q_scale = 16.0f: max_abs <= 5e-3, cosine >= 0.99999
 *      plus the lossless power-of-2 case: all-zero Q at T = 1, 4, 16, 32, 64
 *      with exact half-integer V -> uniform attention weights that are exact
 *      powers of two and TF32-lossless: max_abs <= 1e-6, cosine >= 0.9999999.
 *   b) Multi-head & single-head NaN isolation (std::isnan + uint32_t bits):
 *      a NaN in ONLY head 5 of row 7 taints ONLY O[7, 5*64..6*64); every other
 *      head and row stays finite (never x != NAN).
 *   c) CUDA Graph capture & replay on a DEDICATED cudaStreamNonBlocking stream
 *      with a poisoned (0x7FC0DEADu) output buffer: poison verified present
 *      before replay; replay result bit-exact vs the eager launch.
 *   d) Interleaved ABBA GPU latency vs the VERBATIM pre-FD-W26i scalar FP32
 *      32x32 SMEM reference kernel (fdit_w26i_ben3_attn_ref_launch) at
 *      T = 1029 AND REAL BEN3 T = 4101 (H = 12, D = 64): speedup >= 4.00x on
 *      BOTH, opt-vs-ref parity (!nan_hit, max_abs <= 1e-3, cosine >= 0.999999)
 *      on BOTH, and 0 B VRAM leak (cudaMemGetInfo delta == 0 across 3 repeated
 *      cycles after one warm-up cycle).
 *
 * Test hygiene: every device buffer goes through cudaMalloc + cudaMemcpy with
 * sizeof(T)-multiplied byte counts (host vector .data() is NEVER passed to a
 * kernel); output buffers are poisoned before CUDA Graph capture & replay;
 * rng() % N results are static_cast<int> BEFORE any subtraction; NaN checks use
 * std::isnan plus uint32_t bit comparison; the production object keeps every
 * kernel as a static __global__ at file scope and both bridge launchers carry
 * hidden visibility (NM_GLOBAL_CLEAN: nm -g never shows a kernel name or any
 * "fdit_w26i_" substring -- this TU references BOTH launchers so the linker
 * localizes their hidden symbols in the final binary).
 *
 * Link contract: this TU is PURE HOST C++ (nvcc compiles .cpp as host code). It
 * drives the internal kernels through the two extern "C" bridge launchers that
 * fdit_ben3.cu exports for this test (fdit_w26i_ben3_attn_opt_launch /
 * fdit_w26i_ben3_attn_ref_launch).
 */

#include <cuda_runtime.h>
#include "fdit_alpha_decoder.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

extern "C" void fdit_w26i_ben3_attn_opt_launch(const float* Q, const float* K,
                                               const float* V, float* O,
                                               int T, cudaStream_t st);
extern "C" void fdit_w26i_ben3_attn_ref_launch(const float* Q, const float* K,
                                               const float* V, float* O,
                                               int T, cudaStream_t st);

/* ------------------------------------------------------------------ */
/* Link shims for the standalone test binary                            */
/* ------------------------------------------------------------------ */
/* This gate compiles ONLY fdit_ben3.cu + this TU into one executable, so  */
/* the four alpha-decoder entry points referenced by fdit_ben3.cu's cutout /
 * infer paths must resolve HERE (their production implementations live in  
 * fdit_alpha_decoder.cu inside libferrite_dit.so). None of them is ever    
 * invoked by the FD-W26i attention tests: the bodies below fill the        
 * documented Germer 2020 config defaults exactly and mirror the           
 * production argument-validation convention (-1 null/bad dims, -2 bad      
 * params, -3 entry point not linked into this standalone unit).            
 * ---------------------------------------------------------------------- */

extern "C" {

FDIT_API void fdit_alpha_foreground_ml_default_config(FditForegroundMlConfig* cfg) {
    if (!cfg) return;
    std::memset(cfg, 0, sizeof(*cfg));
    cfg->input_is_srgb = 1;
    cfg->reg_eps       = 1e-5f;
    cfg->grad_weight   = 1.0f;
    cfg->solid_thresh  = 0.999f;
    cfg->n_small_iters = 16;
    cfg->n_big_iters   = 2;
    cfg->small_size    = 32;
    cfg->sor_omega     = 1.0f;
}

FDIT_API int32_t fdit_alpha_estimate_foreground_ml_f16(
    const void* rgba_in_f16, void* rgba_out_f16, void* out_bg_rgb_f16_opt,
    int32_t width, int32_t height, const FditForegroundMlConfig* cfg_opt,
    void* d_ws_opt, size_t ws_bytes, cudaStream_t stream) {
    (void)rgba_in_f16; (void)rgba_out_f16; (void)out_bg_rgb_f16_opt;
    (void)cfg_opt; (void)d_ws_opt; (void)ws_bytes; (void)stream;
    if (!rgba_in_f16 || !rgba_out_f16 || width <= 0 || height <= 0 ||
        width > 32768 || height > 32768) return -1;
    if ((reinterpret_cast<uintptr_t>(rgba_in_f16) & 1u) != 0u ||
        (reinterpret_cast<uintptr_t>(rgba_out_f16) & 1u) != 0u ||
        (out_bg_rgb_f16_opt && (reinterpret_cast<uintptr_t>(out_bg_rgb_f16_opt) & 1u) != 0u))
        return -2;
    return -3;   /* full MLFE pyramid lives in fdit_alpha_decoder.cu */
}

FDIT_API int32_t fdit_alpha_guided_refine_f32(
    const void* guide_rgb_f16, const float* alpha_in_f32, float* alpha_out_f32,
    int32_t width, int32_t height, int32_t guide_channels, int32_t radius,
    float eps, int32_t input_is_srgb, void* d_ws_opt, size_t ws_bytes,
    cudaStream_t stream) {
    (void)guide_rgb_f16; (void)alpha_in_f32; (void)alpha_out_f32;
    (void)input_is_srgb; (void)d_ws_opt; (void)ws_bytes; (void)stream;
    if (!guide_rgb_f16 || !alpha_in_f32 || !alpha_out_f32 ||
        width <= 0 || height <= 0 || width > 32768 || height > 32768) return -1;
    if ((guide_channels != 3 && guide_channels != 4) ||
        radius < 1 || radius > 64 ||
        !std::isfinite(eps) || !(eps > 0.0f) || eps > 100.0f) return -2;
    return -3;   /* full guided filter lives in fdit_alpha_decoder.cu */
}

FDIT_API int32_t fdit_alpha_pack_rgba8_from_f16(
    const void* rgba_f16, uint8_t* out_rgba8,
    int32_t width, int32_t height, int32_t apply_srgb, int32_t is_premul,
    cudaStream_t stream) {
    (void)rgba_f16; (void)out_rgba8; (void)apply_srgb; (void)is_premul; (void)stream;
    if (!rgba_f16 || !out_rgba8 || width <= 0 || height <= 0 ||
        width > 32768 || height > 32768) return -1;
    return -3;   /* full packer kernel lives in fdit_alpha_decoder.cu */
}

} // extern "C"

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

static double cosine_host(const double* a, const double* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    if (na == 0.0 && nb == 0.0) return 1.0;   /* both all-zero -> identical */
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / std::sqrt(na * nb);
}

static double max_abs_host(const double* a, const double* b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

/* NaN/Inf census via std::isnan / std::isinf (never `x != NAN`) plus a
 * uint32_t-bit comparison against the 0x7FC0DEADu poison pattern. */
struct BadCensus { size_t nan_count = 0; size_t inf_count = 0; size_t poison_bits = 0; };
static BadCensus census(const float* data, size_t n) {
    BadCensus c;
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(data[i])) ++c.nan_count;
        if (std::isinf(data[i])) ++c.inf_count;
        uint32_t bits = 0;
        std::memcpy(&bits, &data[i], sizeof(float));
        if (bits == 0x7FC0DEADu) ++c.poison_bits;   /* untouched poison word */
    }
    return c;
}

/* Device buffer: cudaMalloc + cudaMemcpy only (host .data() never reaches a
 * kernel); every byte count multiplied by sizeof(T). */
struct DevBuf {
    float* p = nullptr;
    size_t n = 0;                       /* floats */

    void alloc(size_t count) { n = count; CU_CALL(cudaMalloc(&p, n * sizeof(float))); }
    void upload(const std::vector<float>& h) {
        CU_CALL(cudaMemcpy(p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    void download(std::vector<float>& h) const {
        h.resize(n);
        CU_CALL(cudaMemcpy(h.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
    }
    void poison() {                     /* fill with 0x7FC0DEADu bit pattern */
        std::vector<uint32_t> pat(n, 0x7FC0DEADu);
        CU_CALL(cudaMemcpy(p, pat.data(), pat.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    bool all_poison() const {           /* verify every word == 0x7FC0DEADu */
        std::vector<float> h; download(h);
        for (size_t i = 0; i < h.size(); ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, &h[i], sizeof(float));
            if (bits != 0x7FC0DEADu) return false;
        }
        return true;
    }
    void release() { if (p) CU_CALL(cudaFree(p)); p = nullptr; n = 0; }
};

/* FP64 CPU reference: per head h, row r: s_j = 0.125 * dot(Q[r], K[j]) over the
 * 64-dim slice, softmax over j < T, out = sum_j p_j * V[j]. */
static void attn_ref_fp64(const std::vector<float>& Q, const std::vector<float>& K,
                          const std::vector<float>& V, int T, std::vector<double>& out) {
    out.assign((size_t)T * 768, 0.0);
    for (int h = 0; h < 12; ++h) {
        for (int r = 0; r < T; ++r) {
            const float* qr = &Q[(size_t)r * 768 + h * 64];
            std::vector<double> s((size_t)T);
            double mx = -1e300;
            for (int j = 0; j < T; ++j) {
                const float* kr = &K[(size_t)j * 768 + h * 64];
                double dot = 0.0;
                for (int d = 0; d < 64; ++d) dot += (double)qr[d] * (double)kr[d];
                s[(size_t)j] = dot * 0.125;
                if (s[(size_t)j] > mx) mx = s[(size_t)j];
            }
            double lsum = 0.0;
            for (int j = 0; j < T; ++j) { s[(size_t)j] = std::exp(s[(size_t)j] - mx); lsum += s[(size_t)j]; }
            for (int d = 0; d < 64; ++d) {
                double acc = 0.0;
                for (int j = 0; j < T; ++j) acc += s[(size_t)j] * (double)V[(size_t)j * 768 + h * 64 + d];
                out[(size_t)r * 768 + h * 64 + d] = acc / lsum;
            }
        }
    }
}

static void fill_random(std::vector<float>& v, size_t n, float scale, uint32_t seed) {
    v.resize(n);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (size_t i = 0; i < n; ++i) v[i] = u(rng) * scale;
}

/* ------------------------------------------------------------------ */
/* (a) Numerical parity vs FP64 CPU reference                           */
/* ------------------------------------------------------------------ */

static void test_parity_fp64() {
    std::printf("[a] FP64 parity vs TF32 Tensor-Core k_attn\n");
    const int Ts[6] = {1, 15, 33, 64, 137, 577};
    DevBuf dq, dk, dv, dout;
    for (int ti = 0; ti < 6; ++ti) {
        const int T = Ts[ti];
        const size_t n = (size_t)T * 768;
        std::vector<float> Q, K, V, got;
        std::vector<double> ref, got_d;

        /* --- random q_scale = 1.0f --- */
        fill_random(Q, n, 1.0f, 1234u + (uint32_t)T);
        fill_random(K, n, 1.0f, 5678u + (uint32_t)T);
        fill_random(V, n, 1.0f, 9012u + (uint32_t)T);
        dq.alloc(n); dk.alloc(n); dv.alloc(n); dout.alloc(n);
        dq.upload(Q); dk.upload(K); dv.upload(V); dout.poison();
        fdit_w26i_ben3_attn_opt_launch(dq.p, dk.p, dv.p, dout.p, T, 0);
        CU_CALL(cudaStreamSynchronize(0));
        dout.download(got);
        attn_ref_fp64(Q, K, V, T, ref);
        got_d.assign(got.begin(), got.end());
        BadCensus c1 = census(got.data(), got.size());
        double ma1 = max_abs_host(ref.data(), got_d.data(), ref.size());
        double cs1 = cosine_host(ref.data(), got_d.data(), ref.size());
        char msg[160];
        std::snprintf(msg, sizeof(msg), "a: T=%d q_scale=1 max_abs<=1e-3 (got %.3e)", T, ma1);
        CHECK(c1.nan_count == 0 && c1.inf_count == 0 && ma1 <= 1e-3 && cs1 >= 0.999999, msg);

        /* --- extreme q_scale = 16.0f --- */
        fill_random(Q, n, 16.0f, 2468u + (uint32_t)T);
        dq.upload(Q); dout.poison();
        fdit_w26i_ben3_attn_opt_launch(dq.p, dk.p, dv.p, dout.p, T, 0);
        CU_CALL(cudaStreamSynchronize(0));
        dout.download(got);
        attn_ref_fp64(Q, K, V, T, ref);
        got_d.assign(got.begin(), got.end());
        BadCensus c2 = census(got.data(), got.size());
        double ma2 = max_abs_host(ref.data(), got_d.data(), ref.size());
        double cs2 = cosine_host(ref.data(), got_d.data(), ref.size());
        std::snprintf(msg, sizeof(msg), "a: T=%d q_scale=16 max_abs<=5e-3 (got %.3e)", T, ma2);
        CHECK(c2.nan_count == 0 && c2.inf_count == 0 && ma2 <= 5e-3 && cs2 >= 0.99999, msg);

        dq.release(); dk.release(); dv.release(); dout.release();
    }

    /* --- lossless power-of-2 case: all-zero Q (uniform attention weights are
     * exact powers of two for T in {1,4,16,32,64}) + exact half-integer V --- */
    const int Ts2[5] = {1, 4, 16, 32, 64};
    for (int ti = 0; ti < 5; ++ti) {
        const int T = Ts2[ti];
        const size_t n = (size_t)T * 768;
        std::vector<float> Q(n, 0.0f), K, V, got;
        std::vector<double> ref, got_d;
        fill_random(K, n, 1.0f, 1357u + (uint32_t)T);
        V.resize(n);
        {   /* exact half-integers: k * 0.5 with k in {-3..3} */
            std::mt19937 rng(7777u + (uint32_t)T);
            for (size_t i = 0; i < n; ++i) {
                const int k = static_cast<int>(rng() % 7) - 3;   /* static_cast<int> BEFORE subtraction */
                V[i] = 0.5f * (float)k;
            }
        }
        DevBuf dq2, dk2, dv2, do2;
        dq2.alloc(n); dk2.alloc(n); dv2.alloc(n); do2.alloc(n);
        dq2.upload(Q); dk2.upload(K); dv2.upload(V); do2.poison();
        fdit_w26i_ben3_attn_opt_launch(dq2.p, dk2.p, dv2.p, do2.p, T, 0);
        CU_CALL(cudaStreamSynchronize(0));
        do2.download(got);
        attn_ref_fp64(Q, K, V, T, ref);
        got_d.assign(got.begin(), got.end());
        BadCensus c3 = census(got.data(), got.size());
        double ma3 = max_abs_host(ref.data(), got_d.data(), ref.size());
        double cs3 = cosine_host(ref.data(), got_d.data(), ref.size());
        char msg[160];
        std::snprintf(msg, sizeof(msg), "a: lossless T=%d max_abs<=1e-6 (got %.3e)", T, ma3);
        CHECK(c3.nan_count == 0 && c3.inf_count == 0 && ma3 <= 1e-6 && cs3 >= 0.9999999, msg);
        dq2.release(); dk2.release(); dv2.release(); do2.release();
    }
}

/* ------------------------------------------------------------------ */
/* (b) Multi-head & single-head NaN isolation                           */
/* ------------------------------------------------------------------ */

static void test_nan_isolation() {
    std::printf("[b] NaN isolation: head 5 row 7 taints ONLY O[7, 5*64..6*64)\n");
    const int T = 64;
    const size_t n = (size_t)T * 768;
    std::vector<float> Q, K, V, got;
    fill_random(Q, n, 1.0f, 4242u);
    fill_random(K, n, 1.0f, 4343u);
    fill_random(V, n, 1.0f, 4444u);
    /* NaN in ONLY head 5 of row 7 of Q. */
    for (int d = 0; d < 64; ++d) Q[(size_t)7 * 768 + 5 * 64 + d] = std::nanf("");

    DevBuf dq, dk, dv, dout;
    dq.alloc(n); dk.alloc(n); dv.alloc(n); dout.alloc(n);
    dq.upload(Q); dk.upload(K); dv.upload(V); dout.poison();
    CHECK(dout.all_poison(), "b: output poisoned before launch");
    fdit_w26i_ben3_attn_opt_launch(dq.p, dk.p, dv.p, dout.p, T, 0);
    CU_CALL(cudaStreamSynchronize(0));
    dout.download(got);

    bool tainted_ok = true, rest_finite = true;
    for (int r = 0; r < T; ++r) {
        for (int col = 0; col < 768; ++col) {
            const float v = got[(size_t)r * 768 + col];
            const bool in_taint = (r == 7 && col >= 5 * 64 && col < 6 * 64);
            uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(float));
            if (in_taint) {
                if (!std::isnan(v)) tainted_ok = false;          /* must be NaN */
            } else {
                if (std::isnan(v) || std::isinf(v)) rest_finite = false;
                if (bits == 0x7FC0DEADu) rest_finite = false;     /* untouched poison */
            }
        }
    }
    CHECK(tainted_ok, "b: O[7, 5*64..6*64) fully NaN");
    CHECK(rest_finite, "b: every other head/row finite and unpoisoned");

    dq.release(); dk.release(); dv.release(); dout.release();
}

/* ------------------------------------------------------------------ */
/* (c) CUDA Graph capture & replay on dedicated non-blocking stream     */
/* ------------------------------------------------------------------ */

static void test_cuda_graph() {
    std::printf("[c] CUDA Graph capture & replay (poisoned buffer, bit-exact vs eager)\n");
    const int T = 137;
    const size_t n = (size_t)T * 768;
    std::vector<float> Q, K, V, eager, replayed;
    fill_random(Q, n, 1.0f, 8181u);
    fill_random(K, n, 1.0f, 8282u);
    fill_random(V, n, 1.0f, 8383u);

    DevBuf dq, dk, dv, dout;
    dq.alloc(n); dk.alloc(n); dv.alloc(n); dout.alloc(n);
    dq.upload(Q); dk.upload(K); dv.upload(V);

    cudaStream_t st = nullptr;
    CU_CALL(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    /* Eager run first (the ground truth for bit-exactness). */
    dout.poison();
    CHECK(dout.all_poison(), "c: poison present before eager run");
    fdit_w26i_ben3_attn_opt_launch(dq.p, dk.p, dv.p, dout.p, T, st);
    CU_CALL(cudaStreamSynchronize(st));
    dout.download(eager);

    /* Re-poison and verify the poison is present BEFORE replay. */
    dout.poison();
    CHECK(dout.all_poison(), "c: poison verified present before graph replay");

    /* Capture the opt launch into a graph on the dedicated stream. */
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CU_CALL(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    fdit_w26i_ben3_attn_opt_launch(dq.p, dk.p, dv.p, dout.p, T, st);
    CU_CALL(cudaStreamEndCapture(st, &graph));
    CHECK(graph != nullptr, "c: graph captured");
    if (graph) {
        CU_CALL(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CU_CALL(cudaGraphLaunch(exec, st));
        CU_CALL(cudaStreamSynchronize(st));
        dout.download(replayed);
        bool bit_exact = (replayed.size() == eager.size());
        for (size_t i = 0; bit_exact && i < replayed.size(); ++i) {
            uint32_t ba = 0, bb = 0;
            std::memcpy(&ba, &eager[i], sizeof(float));
            std::memcpy(&bb, &replayed[i], sizeof(float));
            if (ba != bb) bit_exact = false;   /* uint32_t bit comparison */
        }
        CHECK(bit_exact, "c: graph replay bit-exact vs eager launch");
        BadCensus c = census(replayed.data(), replayed.size());
        CHECK(c.nan_count == 0 && c.inf_count == 0 && c.poison_bits == 0,
              "c: replayed output finite and fully overwritten");
        if (exec) CU_CALL(cudaGraphExecDestroy(exec));
        if (graph) CU_CALL(cudaGraphDestroy(graph));
    }

    CU_CALL(cudaStreamDestroy(st));
    dq.release(); dk.release(); dv.release(); dout.release();
}

/* ------------------------------------------------------------------ */
/* (d) Interleaved ABBA benchmark vs VERBATIM scalar reference          */
/* ------------------------------------------------------------------ */

typedef void (*launch_fn)(const float*, const float*, const float*, float*, int, cudaStream_t);

static double bench_once(launch_fn fn, const DevBuf& Q, const DevBuf& K, const DevBuf& V,
                         DevBuf& O, int T, cudaStream_t st) {
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    CU_CALL(cudaEventCreate(&e0));
    CU_CALL(cudaEventCreate(&e1));
    CU_CALL(cudaEventRecord(e0, st));
    fn(Q.p, K.p, V.p, O.p, T, st);
    CU_CALL(cudaEventRecord(e1, st));
    CU_CALL(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CU_CALL(cudaEventElapsedTime(&ms, e0, e1));
    CU_CALL(cudaEventDestroy(e0));
    CU_CALL(cudaEventDestroy(e1));
    return (double)ms;
}

static void test_abba_one_T(int T) {
    std::printf("[d] ABBA benchmark at T=%d (speedup >= 4.00x vs verbatim scalar ref)\n", T);
    const size_t n = (size_t)T * 768;
    std::vector<float> Q, K, V;
    fill_random(Q, n, 1.0f, (uint32_t)(T * 3 + 11));
    fill_random(K, n, 1.0f, (uint32_t)(T * 5 + 13));
    fill_random(V, n, 1.0f, (uint32_t)(T * 7 + 17));

    DevBuf dq, dk, dv, dopt, dref;
    dq.alloc(n); dk.alloc(n); dv.alloc(n); dopt.alloc(n); dref.alloc(n);
    dq.upload(Q); dk.upload(K); dv.upload(V);

    cudaStream_t st = nullptr;
    CU_CALL(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    /* Opt-vs-ref parity on this shape. */
    dopt.poison(); dref.poison();
    fdit_w26i_ben3_attn_opt_launch(dq.p, dk.p, dv.p, dopt.p, T, st);
    fdit_w26i_ben3_attn_ref_launch(dq.p, dk.p, dv.p, dref.p, T, st);
    CU_CALL(cudaStreamSynchronize(st));
    std::vector<float> gopt, gref;
    dopt.download(gopt); dref.download(gref);
    BadCensus co = census(gopt.data(), gopt.size());
    BadCensus cr = census(gref.data(), gref.size());
    std::vector<double> a(gopt.begin(), gopt.end()), b(gref.begin(), gref.end());
    double ma = max_abs_host(a.data(), b.data(), a.size());
    double cs = cosine_host(a.data(), b.data(), a.size());
    char msg[200];
    std::snprintf(msg, sizeof(msg), "d: T=%d opt-vs-ref parity (!nan_hit, max_abs<=1e-3 %.3e, cos>=0.999999 %.7f)",
                  T, ma, cs);
    CHECK(co.nan_count == 0 && co.inf_count == 0 && co.poison_bits == 0 &&
          cr.nan_count == 0 && cr.inf_count == 0 && cr.poison_bits == 0 &&
          ma <= 1e-3 && cs >= 0.999999, msg);

    /* One warm-up cycle before any timing or leak assertion. */
    bench_once(fdit_w26i_ben3_attn_opt_launch, dq, dk, dv, dopt, T, st);
    bench_once(fdit_w26i_ben3_attn_ref_launch, dq, dk, dv, dref, T, st);

    /* Interleaved ABBA: per round A B B A; keep the min of each arm. */
    const int rounds = (T <= 1029) ? 7 : 5;
    double t_opt = 1e300, t_ref = 1e300;
    for (int r = 0; r < rounds; ++r) {
        const double a1 = bench_once(fdit_w26i_ben3_attn_opt_launch, dq, dk, dv, dopt, T, st);
        const double b1 = bench_once(fdit_w26i_ben3_attn_ref_launch, dq, dk, dv, dref, T, st);
        const double b2 = bench_once(fdit_w26i_ben3_attn_ref_launch, dq, dk, dv, dref, T, st);
        const double a2 = bench_once(fdit_w26i_ben3_attn_opt_launch, dq, dk, dv, dopt, T, st);
        t_opt = std::min(t_opt, std::min(a1, a2));
        t_ref = std::min(t_ref, std::min(b1, b2));
    }
    const double speedup = t_ref / t_opt;
    std::snprintf(msg, sizeof(msg), "d: T=%d speedup >= 4.00x (got %.2fx: opt %.3f ms vs ref %.3f ms)",
                  T, speedup, t_opt, t_ref);
    CHECK(speedup >= 4.00, msg);

    /* 0 B VRAM leak across 3 repeated alloc/launch/free cycles (post warm-up). */
    const size_t base_used = gpu_used_bytes();
    bool leak_free = true;
    for (int cyc = 0; cyc < 3 && leak_free; ++cyc) {
        DevBuf lq, lk, lv, lo;
        lq.alloc(n); lk.alloc(n); lv.alloc(n); lo.alloc(n);
        lq.upload(Q); lk.upload(K); lv.upload(V);
        fdit_w26i_ben3_attn_opt_launch(lq.p, lk.p, lv.p, lo.p, T, st);
        CU_CALL(cudaStreamSynchronize(st));
        lq.release(); lk.release(); lv.release(); lo.release();
        const size_t used = gpu_used_bytes();
        if (used != base_used) {
            leak_free = false;
            std::printf("  leak cycle %d: used %zu vs base %zu\n", cyc, used, base_used);
        }
    }
    CHECK(leak_free, "d: 0 B VRAM leak across 3 cycles after warm-up");

    CU_CALL(cudaStreamDestroy(st));
    dq.release(); dk.release(); dv.release(); dopt.release(); dref.release();
}

static void test_abba() {
    test_abba_one_T(1029);
    test_abba_one_T(4101);   /* REAL BEN3 token count */
}

/* ------------------------------------------------------------------ */

int main() {
    if (!has_gpu()) {
        std::printf("NO GPU available -- skipping FD-W26i BEN3 flash-attn tests.\n");
        return 0;
    }
    test_parity_fp64();
    test_nan_isolation();
    test_cuda_graph();
    test_abba();
    std::printf("\nFD-W26i test_ben3_flash_attn: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
