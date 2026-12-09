/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: MIT
 *
 * Wave FD-W27a — standalone verification & honest ABBA benchmark for the
 * Pure-PTX BF16 Tensor-Core FlashAttention-2 kernel k_moge2_flash_attn_bf16
 * (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, dim3((T+63)/64, 6) x
 * dim3(128), one warp per 16 Q rows, Br = 64 / Bc = 32, FP32 online softmax &
 * FP32 O accumulators) inside fdit_depth_moge2.cu. MoGe-2 layout: FUSED
 * qkv [T, 1152] (Q=[0..384), K=[384..768), V=[768..1152)) and att [T, 384]
 * (kHeads = 6 x kHeadDim = 64). The EXACT architecture of BEN3 k_attn_bf16:
 * 9,728 B SMEM (Ks_u32[32][36] + transposed Vs_T_u32[64][20]), 4+2 k-steps,
 * zero-shuffle P repack, cvt.rn.bf16x2.f32 packing, lane^4 V-pair shuffle.
 *
 *   a) Parity & boundary tests:
 *      - exact uniform case (Q = K = 0 -> uniform weights, exact half-integer
 *        V) at EVERY boundary T = 1, 7, 31, 32, 33, 63, 64, 65, 129, 1029,
 *        1370: max_abs <= 1e-5 vs an independent FP64 reference.
 *      - extreme logits [-20, +20] (online softmax stability): crafted exact
 *        BF16 logits spanning the full range -> 0 NaN / 0 Inf, cos >= 0.999.
 *      - random parity vs FP64 reference AND vs the TF32 m16n8k8 kernel
 *        fdit_w26d_attn_opt_launch at T = 17 and T = 65 (the two shapes that
 *        catch any m16n8k16 operand-order bug) at q_scale = 1.0 AND 16.0.
 *   b) Multi-head NaN isolation (std::isnan + uint32_t bits): a NaN in ONLY
 *      head 3 of row 7 of Q taints ONLY att[7, 3*64..4*64); every other head
 *      and row stays finite and unpoisoned (never x != NAN).
 *   c) Poisoned (all-bytes 0xFF) output buffer + CUDA Graph capture & replay on
 *      a DEDICATED cudaStreamNonBlocking stream: poison verified present before
 *      capture & before EVERY replay; both replays bit-exact (uint32 word
 *      compare) vs the eager launch; 0 B VRAM leak across 3 cycles.
 *   d) Honest interleaved ABBA timing (BF16 m16n8k16 vs TF32 m16n8k8
 *      fdit_w26d_attn_opt_launch) at T = 1370 (real MoGe-2 37x37+1 tokens)
 *      AND T = 4097 (high-res MoGe-2): prints exact tf32_ms / bf16_ms /
 *      speedup_vs_tf32 and asserts speedup >= 1.25 at T = 4097 on SM >= 80;
 *      BF16-vs-TF32 parity on both shapes; one warm-up cycle before asserting
 *      cudaMemGetInfo delta == 0 across 3 repeated cycles (0 B VRAM leak).
 *   e) Live E2E MoGe-2 (moge2_vits_fp16.safetensors, gracefully skipped only
 *      if absent): default BF16 attn vs FDIT_MOGE2_ATTN_TF32=1 on a
 *      deterministic synthetic 518x518 RGB image -> depth_cosine > 0.999,
 *      normal_cosine > 0.998, 0 NaN/Inf, 0 B VRAM leak across 3 cycles, and
 *      prints the warm E2E median ms for BOTH ladders.
 *
 * Test hygiene: every device buffer goes through cudaMalloc + cudaMemcpy with
 * sizeof(T)-multiplied byte counts (host vector .data() is NEVER passed to a
 * kernel); output buffers are poisoned (all bytes 0xFF) before CUDA Graph
 * capture & replay; rng() % N results are static_cast<int> BEFORE any
 * subtraction; NaN checks use std::isnan plus uint32_t bit comparison; the
 * production object keeps every kernel as a static __global__ at file scope
 * and both bridge launchers carry hidden visibility (NM_GLOBAL_CLEAN: nm -g
 * never shows a kernel name or any "fdit_w2" substring -- this TU references
 * BOTH launchers so the linker localizes their hidden symbols in the final
 * binary). No link shims are needed here: the gate compiles
 * fdit_depth_moge2.cu + this TU into one executable.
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
#include <fstream>
#include <random>
#include <vector>

extern "C" void fdit_w27a_moge2_attn_bf16_launch(const float* qkv, float* att,
                                                 int T, cudaStream_t st);
extern "C" void fdit_w26d_attn_opt_launch(const float* qkv, float* att, int T,
                                          cudaStream_t st);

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
/* Constants mirroring fdit_depth_moge2.cu.                            */
/* ------------------------------------------------------------------ */

static constexpr int kDim       = 384;             /* ViT embed dim            */
static constexpr int kHeads     = 6;               /* attention heads          */
static constexpr int kHeadDim   = 64;              /* dims per head            */
static constexpr int kQkvStride = 3 * kDim;        /* 1152 floats / row        */

/* ------------------------------------------------------------------ */
/* Host-side helpers                                                    */
/* ------------------------------------------------------------------ */

static bool has_gpu() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return false;
    return n > 0;
}

static int cc_major() {
    int dev = 0, maj = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return 0;
    return maj;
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

static double cosine_host_f(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i]; na += (double)a[i] * (double)a[i]; nb += (double)b[i] * (double)b[i];
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / std::sqrt(na * nb);
}

/* NaN/Inf census via std::isnan / std::isinf (never `x != NAN`) plus a
 * uint32_t-bit comparison against the all-bytes-0xFF poison pattern. */
struct BadCensus { size_t nan_count = 0; size_t inf_count = 0; size_t poison_bits = 0; };
static BadCensus census(const float* data, size_t n) {
    BadCensus c;
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(data[i])) ++c.nan_count;
        if (std::isinf(data[i])) ++c.inf_count;
        uint32_t bits = 0;
        std::memcpy(&bits, &data[i], sizeof(float));
        if (bits == 0xFFFFFFFFu) ++c.poison_bits;   /* untouched poison word */
    }
    return c;
}

static bool f32_bits_equal(float a, float b) {
    uint32_t ba = 0, bb = 0;
    std::memcpy(&ba, &a, sizeof(float));
    std::memcpy(&bb, &b, sizeof(float));
    return ba == bb;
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
    void poison() {                     /* fill with the all-bytes-0xFF pattern */
        std::vector<uint32_t> pat(n, 0xFFFFFFFFu);
        CU_CALL(cudaMemcpy(p, pat.data(), pat.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    bool all_poison() const {           /* verify every word == 0xFFFFFFFFu */
        std::vector<float> h; download(h);
        for (size_t i = 0; i < h.size(); ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, &h[i], sizeof(float));
            if (bits != 0xFFFFFFFFu) return false;
        }
        return true;
    }
    void release() { if (p) CU_CALL(cudaFree(p)); p = nullptr; n = 0; }
};

/* FP64 CPU reference on the FUSED qkv layout: per head h, row r:
 * s_j = 0.125 * dot(Q[r,h,:], K[j,h,:]) over the 64-dim slices at offsets
 * +0 / +384 of the [T, 1152] rows, softmax over j < T, out = sum_j p_j *
 * V[j,h,:] written to att [T, 384] at offset +768. */
static void attn_ref_fp64(const std::vector<float>& qkv, int T, std::vector<double>& out) {
    out.assign((size_t)T * kDim, 0.0);
    for (int h = 0; h < kHeads; ++h) {
        for (int r = 0; r < T; ++r) {
            const float* qr = &qkv[(size_t)r * kQkvStride + h * kHeadDim];
            std::vector<double> s((size_t)T);
            double mx = -1e300;
            for (int j = 0; j < T; ++j) {
                const float* kr = &qkv[(size_t)j * kQkvStride + kDim + h * kHeadDim];
                double dot = 0.0;
                for (int d = 0; d < kHeadDim; ++d) dot += (double)qr[d] * (double)kr[d];
                s[(size_t)j] = dot * 0.125;
                if (s[(size_t)j] > mx) mx = s[(size_t)j];
            }
            double lsum = 0.0;
            for (int j = 0; j < T; ++j) { s[(size_t)j] = std::exp(s[(size_t)j] - mx); lsum += s[(size_t)j]; }
            for (int d = 0; d < kHeadDim; ++d) {
                double acc = 0.0;
                for (int j = 0; j < T; ++j) acc += s[(size_t)j] * (double)qkv[(size_t)j * kQkvStride + 2 * kDim + h * kHeadDim + d];
                out[(size_t)r * kDim + h * kHeadDim + d] = acc / lsum;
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

/* Exact half-integer V values: k * 0.5 with k in {-3..3} -- lossless in BF16. */
static void fill_half_int(std::vector<float>& v, size_t n, uint32_t seed) {
    v.resize(n);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < n; ++i) {
        const int k = static_cast<int>(rng() % 7) - 3;   /* static_cast<int> BEFORE subtraction */
        v[i] = 0.5f * (float)k;
    }
}

/* Build a fused qkv [T, 1152] host buffer from independent Q/K/V random fills. */
static void build_qkv(std::vector<float>& qkv, int T, uint32_t seed, float q_scale) {
    qkv.assign((size_t)T * kQkvStride, 0.0f);
    std::vector<float> q, k, v;
    fill_random(q, (size_t)T * kDim, q_scale, seed);
    fill_random(k, (size_t)T * kDim, 1.0f, seed ^ 0xA5A5F00Du);
    fill_random(v, (size_t)T * kDim, 1.0f, seed ^ 0x5EED1234u);
    for (int t = 0; t < T; ++t) {
        std::memcpy(&qkv[(size_t)t * kQkvStride], &q[(size_t)t * kDim], (size_t)kDim * sizeof(float));
        std::memcpy(&qkv[(size_t)t * kQkvStride + kDim], &k[(size_t)t * kDim], (size_t)kDim * sizeof(float));
        std::memcpy(&qkv[(size_t)t * kQkvStride + 2 * kDim], &v[(size_t)t * kDim], (size_t)kDim * sizeof(float));
    }
}

static bool file_exists(const char* path) {
    std::ifstream f(path, std::ios::binary);
    return f.good();
}

static void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    ::setenv(k, v, 1);
#endif
}

static void unset_env(const char* k) {
#ifdef _WIN32
    _putenv_s(k, "");
#else
    ::unsetenv(k);
#endif
}

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n % 2 == 1) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* ------------------------------------------------------------------ */
/* (a) Parity & boundary tests                                          */
/* ------------------------------------------------------------------ */

static void test_parity_boundary() {
    std::printf("[a] parity & boundary: exact uniform case at every boundary T\n");
    /* Exact small-integer case: Q = K = 0 -> every logit is exactly 0 -> uniform
     * weights p_j = 1 (exact in BF16) and O = mean(V) over exact half-integer V.
     * Every intermediate is exact in FP32, so the only rounding is the final
     * division -> max_abs <= 1e-5 (in practice ~1e-7) vs the FP64 reference. */
    const int Ts[11] = {1, 7, 31, 32, 33, 63, 64, 65, 129, 1029, 1370};
    for (int ti = 0; ti < 11; ++ti) {
        const int T = Ts[ti];
        const size_t nq = (size_t)T * kQkvStride;
        const size_t na = (size_t)T * kDim;
        std::vector<float> qkv(nq, 0.0f), V, got;
        std::vector<double> ref, got_d;
        fill_half_int(V, (size_t)T * kDim, 7777u + (uint32_t)T);
        for (int t = 0; t < T; ++t)   /* Q = K = 0 already; splice V at +768 */
            std::memcpy(&qkv[(size_t)t * kQkvStride + 2 * kDim], &V[(size_t)t * kDim], (size_t)kDim * sizeof(float));

        DevBuf dqkv, dout;
        dqkv.alloc(nq); dout.alloc(na);
        dqkv.upload(qkv); dout.poison();
        CHECK(dout.all_poison(), "a: output poisoned before launch");
        fdit_w27a_moge2_attn_bf16_launch(dqkv.p, dout.p, T, 0);
        CU_CALL(cudaStreamSynchronize(0));
        dout.download(got);
        attn_ref_fp64(qkv, T, ref);
        got_d.assign(got.begin(), got.end());
        BadCensus c = census(got.data(), got.size());
        double ma = max_abs_host(ref.data(), got_d.data(), ref.size());
        char msg[160];
        std::snprintf(msg, sizeof(msg), "a: exact uniform T=%d max_abs<=1e-5 (got %.3e)", T, ma);
        CHECK(c.nan_count == 0 && c.inf_count == 0 && c.poison_bits == 0 && ma <= 1e-5, msg);
        dqkv.release(); dout.release();
    }

    std::printf("[a] extreme logits [-20, +20]: online softmax stability\n");
    /* Crafted EXACT BF16 logits: Q[r][0] = 8, K[j][0] = L[j] (multiples of 0.5 in
     * [-20, +20], min = -20 and max = +20 attained), everything else zero ->
     * s_j = 0.125 * 8 * L[j] = L[j] exactly. P is rounded to BF16 for the P@V
     * MMA, so parity vs FP64 holds within ~max|V| * 2^-9; the point of this test
     * is ZERO NaN / ZERO Inf across the full exp range e^-40..e^+40. */
    {
        const int T = 65;
        const size_t nq = (size_t)T * kQkvStride;
        const size_t na = (size_t)T * kDim;
        std::vector<float> qkv(nq, 0.0f), V, got;
        std::vector<double> ref, got_d;
        std::vector<float> L((size_t)T);
        for (int j = 0; j < T; ++j) {   /* span exactly [-20, +20] in half steps */
            const double raw = -20.0 + 40.0 * (double)j / (double)(T - 1);
            L[(size_t)j] = std::round(raw * 2.0) * 0.5f;
        }
        CHECK(L[0] == -20.0f && L[T - 1] == 20.0f, "a: crafted logits attain -20 and +20 exactly");
        for (int r = 0; r < T; ++r) qkv[(size_t)r * kQkvStride + 0] = 8.0f;          /* head 0 dim 0 of Q */
        for (int j = 0; j < T; ++j) qkv[(size_t)j * kQkvStride + kDim + 0] = L[(size_t)j]; /* head 0 dim 0 of K */
        fill_half_int(V, (size_t)T * kDim, 31337u);
        for (int t = 0; t < T; ++t)
            std::memcpy(&qkv[(size_t)t * kQkvStride + 2 * kDim], &V[(size_t)t * kDim], (size_t)kDim * sizeof(float));

        DevBuf dqkv, dout;
        dqkv.alloc(nq); dout.alloc(na);
        dqkv.upload(qkv); dout.poison();
        fdit_w27a_moge2_attn_bf16_launch(dqkv.p, dout.p, T, 0);
        CU_CALL(cudaStreamSynchronize(0));
        dout.download(got);
        attn_ref_fp64(qkv, T, ref);
        got_d.assign(got.begin(), got.end());
        BadCensus c = census(got.data(), got.size());
        double ma = max_abs_host(ref.data(), got_d.data(), ref.size());
        double cs = cosine_host(ref.data(), got_d.data(), ref.size());
        char msg[200];
        std::snprintf(msg, sizeof(msg),
                      "a: extreme logits T=%d (!nan/inf/poison, cos>=0.999 %.7f)", T, cs);
        CHECK(c.nan_count == 0 && c.inf_count == 0 && c.poison_bits == 0 && cs >= 0.999, msg);
        dqkv.release(); dout.release();
    }

    std::printf("[a] random parity vs FP64 ref / TF32 kernel at T=17,65 (q_scale 1 & 16)\n");
    /* The two shapes called out by the pitfall list: any m16n8k16 operand-order
     * bug (a0/a1/a2/a3 or b0/b1 swap, or a cvt.rn.bf16x2 hi/lo swap) produces
     * O(1) errors here. */
    const int Ts2[2] = {17, 65};
    for (int ti = 0; ti < 2; ++ti) {
        const int T = Ts2[ti];
        const size_t nq = (size_t)T * kQkvStride;
        const size_t na = (size_t)T * kDim;
        std::vector<float> qkv, got, gtf32;
        std::vector<double> ref, got_d, gtf32_d;

        DevBuf dqkv, dout, dtf;
        dqkv.alloc(nq); dout.alloc(na); dtf.alloc(na);

        /* --- random q_scale = 1.0f --- */
        build_qkv(qkv, T, static_cast<uint32_t>(T * 7919 + 17), 1.0f);
        dqkv.upload(qkv);
        dout.poison(); dtf.poison();
        fdit_w27a_moge2_attn_bf16_launch(dqkv.p, dout.p, T, 0);
        fdit_w26d_attn_opt_launch(dqkv.p, dtf.p, T, 0);
        CU_CALL(cudaStreamSynchronize(0));
        dout.download(got); dtf.download(gtf32);
        attn_ref_fp64(qkv, T, ref);
        got_d.assign(got.begin(), got.end());
        gtf32_d.assign(gtf32.begin(), gtf32.end());
        BadCensus c1 = census(got.data(), got.size());
        double ma1 = max_abs_host(ref.data(), got_d.data(), ref.size());
        double cs1 = cosine_host(ref.data(), got_d.data(), ref.size());
        double ma1t = max_abs_host(gtf32_d.data(), got_d.data(), gtf32_d.size());
        char msg[240];
        std::snprintf(msg, sizeof(msg),
                      "a: T=%d q_scale=1 bf16-vs-fp64 max_abs<=2e-2 (%.3e) cos>=0.999 (%.7f)", T, ma1, cs1);
        CHECK(c1.nan_count == 0 && c1.inf_count == 0 && c1.poison_bits == 0 && ma1 <= 2e-2 && cs1 >= 0.999, msg);
        std::snprintf(msg, sizeof(msg), "a: T=%d q_scale=1 bf16-vs-tf32 max_abs<=3e-2 (%.3e)", T, ma1t);
        CHECK(ma1t <= 3e-2, msg);

        /* --- extreme q_scale = 16.0f --- */
        build_qkv(qkv, T, static_cast<uint32_t>(T * 104729 + 5), 16.0f);
        dqkv.upload(qkv);
        dout.poison(); dtf.poison();
        fdit_w27a_moge2_attn_bf16_launch(dqkv.p, dout.p, T, 0);
        fdit_w26d_attn_opt_launch(dqkv.p, dtf.p, T, 0);
        CU_CALL(cudaStreamSynchronize(0));
        dout.download(got); dtf.download(gtf32);
        attn_ref_fp64(qkv, T, ref);
        got_d.assign(got.begin(), got.end());
        gtf32_d.assign(gtf32.begin(), gtf32.end());
        BadCensus c2 = census(got.data(), got.size());
        double ma2 = max_abs_host(ref.data(), got_d.data(), ref.size());
        double cs2 = cosine_host(ref.data(), got_d.data(), ref.size());
        double ma2t = max_abs_host(gtf32_d.data(), got_d.data(), gtf32_d.size());
        std::snprintf(msg, sizeof(msg),
                      "a: T=%d q_scale=16 bf16-vs-fp64 max_abs<=4e-2 (%.3e) cos>=0.998 (%.7f)", T, ma2, cs2);
        CHECK(c2.nan_count == 0 && c2.inf_count == 0 && c2.poison_bits == 0 && ma2 <= 4e-2 && cs2 >= 0.998, msg);
        std::snprintf(msg, sizeof(msg), "a: T=%d q_scale=16 bf16-vs-tf32 max_abs<=5e-2 (%.3e)", T, ma2t);
        CHECK(ma2t <= 5e-2, msg);

        dqkv.release(); dout.release(); dtf.release();
    }
}

/* ------------------------------------------------------------------ */
/* (b) Multi-head NaN isolation                                         */
/* ------------------------------------------------------------------ */

static void test_nan_isolation() {
    std::printf("[b] NaN isolation: head 3 row 7 taints ONLY att[7, 3*64..4*64)\n");
    const int T = 64;
    const size_t nq = (size_t)T * kQkvStride;
    const size_t na = (size_t)T * kDim;
    std::vector<float> qkv, got;
    build_qkv(qkv, T, 4242u, 1.0f);
    /* NaN in ONLY head 3 of row 7 of Q. */
    for (int d = 0; d < kHeadDim; ++d) qkv[(size_t)7 * kQkvStride + 3 * kHeadDim + d] = std::nanf("");

    DevBuf dqkv, dout;
    dqkv.alloc(nq); dout.alloc(na);
    dqkv.upload(qkv); dout.poison();
    CHECK(dout.all_poison(), "b: output poisoned before launch");
    fdit_w27a_moge2_attn_bf16_launch(dqkv.p, dout.p, T, 0);
    CU_CALL(cudaStreamSynchronize(0));
    dout.download(got);

    bool tainted_ok = true, rest_finite = true;
    for (int r = 0; r < T; ++r) {
        for (int col = 0; col < kDim; ++col) {
            const float v = got[(size_t)r * kDim + col];
            const bool in_taint = (r == 7 && col >= 3 * kHeadDim && col < 4 * kHeadDim);
            uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(float));
            if (in_taint) {
                if (!std::isnan(v)) tainted_ok = false;          /* must be NaN */
            } else {
                if (std::isnan(v) || std::isinf(v)) rest_finite = false;
                if (bits == 0xFFFFFFFFu) rest_finite = false;     /* untouched poison */
            }
        }
    }
    CHECK(tainted_ok, "b: att[7, 3*64..4*64) fully NaN");
    CHECK(rest_finite, "b: every other head/row finite and unpoisoned");

    dqkv.release(); dout.release();
}

/* ------------------------------------------------------------------ */
/* (c) CUDA Graph capture & replay on dedicated non-blocking stream     */
/* ------------------------------------------------------------------ */

static void test_cuda_graph() {
    std::printf("[c] CUDA Graph capture & replay (0xFF-poisoned buffer, bit-exact vs eager)\n");
    const int T = 137;
    const size_t nq = (size_t)T * kQkvStride;
    const size_t na = (size_t)T * kDim;
    std::vector<float> qkv, eager;
    build_qkv(qkv, T, 8181u, 1.0f);

    DevBuf dqkv, dout;
    dqkv.alloc(nq); dout.alloc(na);
    dqkv.upload(qkv);

    cudaStream_t st = nullptr;
    CU_CALL(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    /* Eager run first (the ground truth for bit-exactness). */
    dout.poison();
    CHECK(dout.all_poison(), "c: poison present before eager run");
    fdit_w27a_moge2_attn_bf16_launch(dqkv.p, dout.p, T, st);
    CU_CALL(cudaStreamSynchronize(st));
    dout.download(eager);

    /* Capture the launch into a graph (capture does NOT execute). */
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CU_CALL(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    fdit_w27a_moge2_attn_bf16_launch(dqkv.p, dout.p, T, st);
    CU_CALL(cudaStreamEndCapture(st, &graph));
    CHECK(graph != nullptr, "c: graph captured");
    CU_CALL(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    /* Replay #1: re-poison + verify BEFORE replay, then bit-exact compare. */
    dout.poison();
    CHECK(dout.all_poison(), "c: poison verified present before replay #1");
    CU_CALL(cudaGraphLaunch(exec, st));
    CU_CALL(cudaStreamSynchronize(st));
    std::vector<float> rep1;
    dout.download(rep1);
    bool exact1 = rep1.size() == eager.size();
    for (size_t i = 0; exact1 && i < rep1.size(); ++i) exact1 = f32_bits_equal(rep1[i], eager[i]);
    CHECK(exact1, "c: replay #1 bit-exact vs eager (uint32 word compare)");

    /* Replay #2: same protocol again. */
    dout.poison();
    CHECK(dout.all_poison(), "c: poison verified present before replay #2");
    CU_CALL(cudaGraphLaunch(exec, st));
    CU_CALL(cudaStreamSynchronize(st));
    std::vector<float> rep2;
    dout.download(rep2);
    bool exact2 = rep2.size() == eager.size();
    for (size_t i = 0; exact2 && i < rep2.size(); ++i) exact2 = f32_bits_equal(rep2[i], eager[i]);
    CHECK(exact2, "c: replay #2 bit-exact vs eager (uint32 word compare)");

    CU_CALL(cudaGraphExecDestroy(exec));
    CU_CALL(cudaGraphDestroy(graph));
    CU_CALL(cudaStreamDestroy(st));

    /* 0 B VRAM leak across 3 full alloc/capture/replay/free cycles. */
    const size_t base_used = gpu_used_bytes();
    bool leak_free = true;
    for (int cyc = 0; cyc < 3 && leak_free; ++cyc) {
        DevBuf lq, lo;
        lq.alloc(nq); lo.alloc(na);
        lq.upload(qkv);
        cudaStream_t st2 = nullptr;
        CU_CALL(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking));
        cudaGraph_t g2 = nullptr; cudaGraphExec_t e2 = nullptr;
        CU_CALL(cudaStreamBeginCapture(st2, cudaStreamCaptureModeGlobal));
        fdit_w27a_moge2_attn_bf16_launch(lq.p, lo.p, T, st2);
        CU_CALL(cudaStreamEndCapture(st2, &g2));
        CU_CALL(cudaGraphInstantiate(&e2, g2, nullptr, nullptr, 0));
        CU_CALL(cudaGraphLaunch(e2, st2));
        CU_CALL(cudaStreamSynchronize(st2));
        CU_CALL(cudaGraphExecDestroy(e2));
        CU_CALL(cudaGraphDestroy(g2));
        CU_CALL(cudaStreamDestroy(st2));
        lq.release(); lo.release();
        const size_t used = gpu_used_bytes();
        if (used != base_used) {
            leak_free = false;
            std::printf("  leak cycle %d: used %zu vs base %zu\n", cyc, used, base_used);
        }
    }
    CHECK(leak_free, "c: 0 B VRAM leak across 3 graph cycles");

    dqkv.release(); dout.release();
}

/* ------------------------------------------------------------------ */
/* (d) Honest interleaved ABBA timing: BF16 m16n8k16 vs TF32 m16n8k8   */
/* ------------------------------------------------------------------ */

static double bench_once(void (*fn)(const float*, float*, int, cudaStream_t),
                         const DevBuf& dqkv, DevBuf& dout, int T, cudaStream_t st) {
    cudaEvent_t e0, e1;
    CU_CALL(cudaEventCreate(&e0));
    CU_CALL(cudaEventCreate(&e1));
    CU_CALL(cudaEventRecord(e0, st));
    fn(dqkv.p, dout.p, T, st);
    CU_CALL(cudaEventRecord(e1, st));
    CU_CALL(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CU_CALL(cudaEventElapsedTime(&ms, e0, e1));
    CU_CALL(cudaEventDestroy(e0));
    CU_CALL(cudaEventDestroy(e1));
    return (double)ms;
}

static void test_abba_one_T(int T) {
    std::printf("[d] ABBA benchmark at T=%d (BF16 m16n8k16 vs TF32 m16n8k8)\n", T);
    const size_t nq = (size_t)T * kQkvStride;
    const size_t na = (size_t)T * kDim;
    std::vector<float> qkv;
    build_qkv(qkv, T, static_cast<uint32_t>(T * 3 + 11), 1.0f);

    DevBuf dqkv, dbf16, dtf32;
    dqkv.alloc(nq); dbf16.alloc(na); dtf32.alloc(na);
    dqkv.upload(qkv);

    cudaStream_t st = nullptr;
    CU_CALL(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    /* BF16-vs-TF32 parity on this shape. */
    dbf16.poison(); dtf32.poison();
    fdit_w27a_moge2_attn_bf16_launch(dqkv.p, dbf16.p, T, st);
    fdit_w26d_attn_opt_launch(dqkv.p, dtf32.p, T, st);
    CU_CALL(cudaStreamSynchronize(st));
    std::vector<float> gbf16, gtf32;
    dbf16.download(gbf16); dtf32.download(gtf32);
    BadCensus cb = census(gbf16.data(), gbf16.size());
    BadCensus ct = census(gtf32.data(), gtf32.size());
    std::vector<double> a(gbf16.begin(), gbf16.end()), b(gtf32.begin(), gtf32.end());
    double ma = max_abs_host(a.data(), b.data(), a.size());
    double cs = cosine_host(a.data(), b.data(), a.size());
    char msg[240];
    std::snprintf(msg, sizeof(msg), "d: T=%d bf16-vs-tf32 parity (!nan_hit/poison, max_abs<=3e-2 %.3e, cos>=0.999 %.7f)",
                  T, ma, cs);
    CHECK(cb.nan_count == 0 && cb.inf_count == 0 && cb.poison_bits == 0 &&
          ct.nan_count == 0 && ct.inf_count == 0 && ct.poison_bits == 0 &&
          ma <= 3e-2 && cs >= 0.999, msg);

    /* One warm-up cycle per arm before ANY timing or leak assertion. */
    bench_once(fdit_w27a_moge2_attn_bf16_launch, dqkv, dbf16, T, st);
    bench_once(fdit_w26d_attn_opt_launch, dqkv, dtf32, T, st);

    /* Interleaved ABBA: per round A B B A; keep the min of each arm. */
    const int rounds = (T <= 1370) ? 7 : 5;
    double t_bf16 = 1e300, t_tf32 = 1e300;
    for (int r = 0; r < rounds; ++r) {
        const double a1 = bench_once(fdit_w27a_moge2_attn_bf16_launch, dqkv, dbf16, T, st);
        const double b1 = bench_once(fdit_w26d_attn_opt_launch, dqkv, dtf32, T, st);
        const double b2 = bench_once(fdit_w26d_attn_opt_launch, dqkv, dtf32, T, st);
        const double a2 = bench_once(fdit_w27a_moge2_attn_bf16_launch, dqkv, dbf16, T, st);
        t_bf16 = std::min(t_bf16, std::min(a1, a2));
        t_tf32 = std::min(t_tf32, std::min(b1, b2));
    }
    const double speedup = t_tf32 / t_bf16;
    std::printf("  T=%d tf32_ms=%.4f bf16_ms=%.4f speedup_vs_tf32=%.4fx\n", T, t_tf32, t_bf16, speedup);
    if (T == 4097 && cc_major() >= 8) {
        std::snprintf(msg, sizeof(msg), "d: T=4097 speedup_vs_tf32 >= 1.25x on SM>=80 (got %.4fx)", speedup);
        CHECK(speedup >= 1.25, msg);
    }

    /* 0 B VRAM leak across 3 repeated alloc/launch/free cycles (post warm-up). */
    const size_t base_used = gpu_used_bytes();
    bool leak_free = true;
    for (int cyc = 0; cyc < 3 && leak_free; ++cyc) {
        DevBuf lq, lb, lt;
        lq.alloc(nq); lb.alloc(na); lt.alloc(na);
        lq.upload(qkv);
        fdit_w27a_moge2_attn_bf16_launch(lq.p, lb.p, T, st);
        fdit_w26d_attn_opt_launch(lq.p, lt.p, T, st);
        CU_CALL(cudaStreamSynchronize(st));
        lq.release(); lb.release(); lt.release();
        const size_t used = gpu_used_bytes();
        if (used != base_used) {
            leak_free = false;
            std::printf("  leak cycle %d: used %zu vs base %zu\n", cyc, used, base_used);
        }
    }
    CHECK(leak_free, "d: 0 B VRAM leak across 3 cycles after warm-up");

    CU_CALL(cudaStreamDestroy(st));
    dqkv.release(); dbf16.release(); dtf32.release();
}

static void test_abba() {
    test_abba_one_T(1370);   /* REAL MoGe-2 token count (37x37 + cls) */
    test_abba_one_T(4097);   /* high-res MoGe-2 token count */
}

/* ------------------------------------------------------------------ */
/* (e) Live E2E MoGe-2: default BF16 attn vs FDIT_MOGE2_ATTN_TF32=1    */
/* ------------------------------------------------------------------ */

/* Deterministic synthetic 518x518 sRGB image (no external file needed). */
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

static double time_infer(FditDepthMoge2* h, const float* d_rgb, float* d_depth, float* d_norm, int W, int H) {
    auto t0 = std::chrono::steady_clock::now();
    const int rc = fdit_depth_moge2_infer_rgb_f32(h, d_rgb, W, H, /*input_is_srgb=*/1,
                                                  d_depth, d_norm, nullptr, nullptr);
    CU_CALL(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (rc != FDIT_DEPTH_OK) std::printf("  [WARN] timed infer rc=%d\n", rc);
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static void test_live_e2e() {
    std::printf("[e] live E2E MoGe-2: BF16 attn vs FDIT_MOGE2_ATTN_TF32=1\n");
    const char* ckpt = std::getenv("FDIT_MOGE2_CKPT");
    if (!ckpt || !ckpt[0]) ckpt = "/home/kari/ComfyUI/models/geometry_estimation/moge2_vits_fp16.safetensors";
    if (!file_exists(ckpt)) { std::printf("  [SKIP] %s not found\n", ckpt); return; }

    const int W = 518, H = 518;
    std::vector<float> h_rgb;
    make_synthetic_rgb(h_rgb, W, H);

    float* d_rgb = nullptr; float* d_depth = nullptr; float* d_norm = nullptr;
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_rgb), h_rgb.size() * sizeof(float)));
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_depth), (size_t)W * H * sizeof(float)));
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_norm), (size_t)W * H * 3 * sizeof(float)));
    if (!d_rgb || !d_depth || !d_norm) {
        if (d_rgb) (void)cudaFree(d_rgb); if (d_depth) (void)cudaFree(d_depth); if (d_norm) (void)cudaFree(d_norm);
        return;
    }
    /* H2D with byte count multiplied by sizeof(T) (hygiene rules #1/#2). */
    CU_CALL(cudaMemcpy(d_rgb, h_rgb.data(), h_rgb.size() * sizeof(float), cudaMemcpyHostToDevice));

    FditDepthMoge2* h = nullptr;
    int rc = fdit_depth_moge2_create(ckpt, &h);
    CHECK(rc == FDIT_DEPTH_OK && h != nullptr, "e: create MoGe-2 handle");
    if (rc != FDIT_DEPTH_OK || !h) {
        if (d_rgb) (void)cudaFree(d_rgb); if (d_depth) (void)cudaFree(d_depth); if (d_norm) (void)cudaFree(d_norm);
        return;
    }

    /* ---- BF16 ladder run (default: env unset) ---- */
    unset_env("FDIT_MOGE2_ATTN_TF32");
    CU_CALL(cudaMemset(d_depth, 0xFF, (size_t)W * H * sizeof(float)));          /* poison */
    CU_CALL(cudaMemset(d_norm, 0xFF, (size_t)W * H * 3 * sizeof(float)));       /* poison */
    (void)time_infer(h, d_rgb, d_depth, d_norm, W, H);                          /* warm-up cycle */
    std::vector<double> tB;
    for (int i = 0; i < 5; ++i) tB.push_back(time_infer(h, d_rgb, d_depth, d_norm, W, H));
    const double medB = median_of(tB);

    std::vector<float> h_depthB((size_t)W * H), h_normB((size_t)W * H * 3);
    CU_CALL(cudaMemcpy(h_depthB.data(), d_depth, h_depthB.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CU_CALL(cudaMemcpy(h_normB.data(), d_norm, h_normB.size() * sizeof(float), cudaMemcpyDeviceToHost));
    BadCensus cb = census(h_depthB.data(), h_depthB.size());
    BadCensus cn = census(h_normB.data(), h_normB.size());
    CHECK(cb.nan_count == 0 && cb.inf_count == 0 && cb.poison_bits == 0, "e: BF16 depth finite and unpoisoned");
    CHECK(cn.nan_count == 0 && cn.inf_count == 0 && cn.poison_bits == 0, "e: BF16 normal finite and unpoisoned");

    /* ---- TF32 ladder run (FDIT_MOGE2_ATTN_TF32=1, same handle) ---- */
    set_env("FDIT_MOGE2_ATTN_TF32", "1");
    CU_CALL(cudaMemset(d_depth, 0xFF, (size_t)W * H * sizeof(float)));          /* poison */
    CU_CALL(cudaMemset(d_norm, 0xFF, (size_t)W * H * 3 * sizeof(float)));       /* poison */
    (void)time_infer(h, d_rgb, d_depth, d_norm, W, H);                          /* warm-up cycle */
    std::vector<double> tT;
    for (int i = 0; i < 5; ++i) tT.push_back(time_infer(h, d_rgb, d_depth, d_norm, W, H));
    const double medT = median_of(tT);

    std::vector<float> h_depthT((size_t)W * H), h_normT((size_t)W * H * 3);
    CU_CALL(cudaMemcpy(h_depthT.data(), d_depth, h_depthT.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CU_CALL(cudaMemcpy(h_normT.data(), d_norm, h_normT.size() * sizeof(float), cudaMemcpyDeviceToHost));
    BadCensus ct = census(h_depthT.data(), h_depthT.size());
    BadCensus mnt = census(h_normT.data(), h_normT.size());
    CHECK(ct.nan_count == 0 && ct.inf_count == 0 && ct.poison_bits == 0, "e: TF32 depth finite and unpoisoned");
    CHECK(mnt.nan_count == 0 && mnt.inf_count == 0 && mnt.poison_bits == 0, "e: TF32 normal finite and unpoisoned");

    const double depth_cos = cosine_host_f(h_depthB.data(), h_depthT.data(), h_depthB.size());
    const double norm_cos = cosine_host_f(h_normB.data(), h_normT.data(), h_normB.size());
    std::printf("  BF16 warm E2E median=%.2f ms | TF32 warm E2E median=%.2f ms\n", medB, medT);
    std::printf("  depth cosine=%.6f (need >0.999), normal cosine=%.6f (need >0.998)\n", depth_cos, norm_cos);
    CHECK(depth_cos > 0.999, "e: depth_cosine > 0.999 (BF16 vs TF32 attn)");
    CHECK(norm_cos > 0.998, "e: normal_cosine > 0.998 (BF16 vs TF32 attn)");

    /* 0 B VRAM leak across 3 repeated create/infer/destroy cycles (post warm-up). */
    const size_t base_used = gpu_used_bytes();
    bool leak_free = true;
    for (int cyc = 0; cyc < 3 && leak_free; ++cyc) {
        FditDepthMoge2* hc = nullptr;
        if (fdit_depth_moge2_create(ckpt, &hc) != FDIT_DEPTH_OK || !hc) { leak_free = false; break; }
        CU_CALL(cudaMemset(d_depth, 0xFF, (size_t)W * H * sizeof(float)));
        CU_CALL(cudaMemset(d_norm, 0xFF, (size_t)W * H * 3 * sizeof(float)));
        (void)time_infer(hc, d_rgb, d_depth, d_norm, W, H);
        fdit_depth_moge2_destroy(hc);
        const size_t used = gpu_used_bytes();
        if (used != base_used) {
            leak_free = false;
            std::printf("  leak cycle %d: used %zu vs base %zu\n", cyc, used, base_used);
        }
    }
    CHECK(leak_free, "e: 0 B VRAM leak across 3 create/infer/destroy cycles after warm-up");

    fdit_depth_moge2_destroy(h);
    if (d_rgb) (void)cudaFree(d_rgb);
    if (d_depth) (void)cudaFree(d_depth);
    if (d_norm) (void)cudaFree(d_norm);
}

/* ------------------------------------------------------------------ */

int main() {
    if (!has_gpu()) {
        std::printf("NO GPU available -- skipping FD-W27a MoGe-2 BF16 flash-attn tests.\n");
        return 0;
    }
    test_parity_boundary();
    test_nan_isolation();
    test_cuda_graph();
    test_abba();
    test_live_e2e();
    std::printf("\nFD-W27a test_moge2_bf16_flash_attn: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
