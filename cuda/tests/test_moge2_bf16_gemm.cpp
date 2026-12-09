/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: MIT
 *
 * Wave FD-W27b — standalone verification & honest ABBA benchmark for the
 * Pure-PTX BF16 Tensor-Core GEMM kernel k_gemm_bf16 (mma.sync.aligned.
 * m16n8k16.row.col.f32.bf16.bf16.f32, BM=BN=64, BK=32 BF16 elements per
 * k-step = 16 packed bf16x2 SMEM words per row, dim3(128) = 4 warps in a
 * 2x2 grid, acc[2][4][4] FP32 accumulators, 10,240 B SMEM) inside
 * fdit_depth_moge2.cu, vs the TF32 m16n8k8 baseline kernel k_gemm
 * (fdit_w27b_gemm_tf32_launch).
 *
 *   a) Exact small-integer parity (max_abs == 0.0f) across ALL 5 epilogue
 *      modes (0..4), bias/gamma NULL & non-NULL, strided ldc > N guard
 *      columns (verified untouched 0xFF poison bits!), odd/boundary shapes
 *      including K=1, K=2 (UV neck!), K=3, K=17, K=31, K=32, K=33, K=63,
 *      K=64, K=65, scale-head (1x384x384, 1x1x384), output_blocks
 *      (296x3x32, 296x1x32) and non-16B-aligned pointer offsets (+1 float
 *      offset forcing the scalar pack path). Integers in [-3,3] are exact
 *      in BF16 and every partial sum stays an exact FP32 integer (< 2^24),
 *      so ANY lane-mapping bug shows up as diff != 0.0. Mode 1 (gelu) is
 *      crafted so the pre-activation is exactly 0 (gelu(0) = 0 on both
 *      sides); mode 2 uses gamma == 1.0f exactly so FMA contraction cannot
 *      diverge from the CPU mul+add order.
 *   b) BF16-rounded exact CPU reference parity (round A,W to IEEE BF16
 *      RN-to-even on the CPU, accumulate FP32) on random inputs across all
 *      modes & ViT shapes (1370x1152x384, 1370x1536x384, 1370x384x1536):
 *      max_abs <= 1e-3 and cos >= 0.999999 vs the BF16-rounded ref; AND vs
 *      the raw FP32 CPU ref: cos >= 0.999 with 0 NaN / 0 Inf on the GPU.
 *   c) NaN propagation & row/col isolation (std::isnan + uint32_t bit
 *      inspection, never x != NAN): a NaN in A row r taints ONLY row r; a
 *      NaN in W row c taints ONLY col c; guard cols stay poisoned.
 *   d) Poisoned (all-bytes 0xFF) output buffer + CUDA Graph capture & replay
 *      on a DEDICATED cudaStreamNonBlocking stream: poison verified present
 *      before capture & before EVERY replay; bit-exact uint32_t match vs the
 *      eager launch; 0 B VRAM leak across 3 cycles after 1 warm-up cycle.
 *   e) Honest interleaved ABBA timing (BF16 m16n8k16 vs TF32 m16n8k8
 *      fdit_w27b_gemm_tf32_launch) on ViT shapes (1370, 1536, 384, mode=1),
 *      (1370, 384, 1536, mode=2) and (1370, 1152, 384, mode=0): prints exact
 *      tf32_ms / bf16_ms / speedup_vs_tf32 and asserts speedup >= 1.20 on
 *      the two MLP shapes on SM >= 80; 0 B VRAM leak across 3 cycles after
 *      one warm-up cycle.
 *   f) Live E2E MoGe-2 (moge2_vits_fp16.safetensors via env FERRITE_MOGE2_MODEL
 *      or /home/kari/ComfyUI/models/geometry_estimation/moge2_vits_fp16.safetensors,
 *      gracefully skipped ONLY if absent): default BF16 GEMM
 *      (FDIT_MOGE2_GEMM_TF32 unset) vs FDIT_MOGE2_GEMM_TF32=1 on a synthetic
 *      518x518 RGB image -> depth_cosine >= 0.999, normal_cosine >= 0.998,
 *      0 NaN/Inf, 0 B VRAM leak across 3 cycles, prints the warm E2E median
 *      ms for both ladders.
 *
 * Test hygiene: every device buffer goes through cudaMalloc + cudaMemcpy with
 * sizeof(T)-multiplied byte counts (host vector .data() is NEVER passed to a
 * kernel; the +1-float unaligned case allocates M*K+1 floats and passes
 * d_A + 1); output buffers are poisoned (all bytes 0xFF) before CUDA Graph
 * capture & replay; rng() % N results are static_cast<int> BEFORE any
 * subtraction; NaN checks use std::isnan plus uint32_t bit comparison; one
 * warm-up cycle runs before any cudaMemGetInfo delta assertion; clean return
 * (g_fail == 0 ? 0 : 1).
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

/* Mirror of the file-scope struct in fdit_depth_moge2.cu (same field order /
 * types; both TUs are compiled by the same nvcc so layouts agree exactly). */
struct GemmSpec {
    const float* A;       /* [M, K] row-major             */
    const float* W;       /* [N, K] row-major (out-major) */
    const float* bias;    /* [N] or null                  */
    const float* res;     /* [M, ldc] residual (mode 2/3) or null */
    const float* gamma;   /* [N] scale (mode 2) or null   */
    int M, N, K;
    int ldc;              /* output row stride            */
    int mode;             /* 0 bias | 1 gelu | 2 ls_res | 3 res | 4 relu */
};

extern "C" void fdit_w27b_gemm_bf16_launch(const GemmSpec& s, float* C, cudaStream_t st);
extern "C" void fdit_w27b_gemm_tf32_launch(const GemmSpec& s, float* C, cudaStream_t st);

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
/* Device buffer: cudaMalloc + cudaMemcpy only (host .data() never      */
/* reaches a kernel); every byte count multiplied by sizeof(T).         */
/* ------------------------------------------------------------------ */

struct DevBuf {
    float* p = nullptr;
    size_t n = 0;                       /* floats */

    void alloc(size_t count) { n = count; CU_CALL(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(float))); }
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

/* ------------------------------------------------------------------ */
/* CPU references                                                       */
/* ------------------------------------------------------------------ */

/* IEEE BF16 round-to-nearest-even of one FP32 value, returned as the FP32
 * number with the low mantissa bits zeroed (exactly what cvt.rn.bf16x2.f32
 * produces on the device). */
static float round_bf16_cpu(float x) {
    uint32_t b = 0;
    std::memcpy(&b, &x, sizeof(b));
    const uint32_t lsb = (b >> 16) & 1u;
    b += 0x7FFFu + lsb;                 /* RN-to-even tie break */
    const uint32_t r = b >> 16;
    float out = 0.0f;
    const uint32_t ob = r << 16;
    std::memcpy(&out, &ob, sizeof(out));
    return out;
}

/* Naive CPU reference mirroring gemm_epilogue exactly (all 5 modes). When
 * round_inputs is true, A and W are rounded to BF16 first (the device packs
 * them with cvt.rn.bf16x2.f32 before the MMA); accumulation is FP32 in both. */
static void cpu_reference(const std::vector<float>& A, const std::vector<float>& W,
                          const std::vector<float>* bias, const std::vector<float>* res,
                          const std::vector<float>* gamma, std::vector<float>& out,
                          int M, int N, int K, int ldc, int mode, bool round_inputs) {
    out.assign(static_cast<size_t>(M) * static_cast<size_t>(ldc), 0.0f);
    for (int m = 0; m < M; ++m) {
        const float* a_row = &A[static_cast<size_t>(m) * K];
        for (int n = 0; n < N; ++n) {
            const float* w_row = &W[static_cast<size_t>(n) * K];
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float a = round_inputs ? round_bf16_cpu(a_row[k]) : a_row[k];
                const float w = round_inputs ? round_bf16_cpu(w_row[k]) : w_row[k];
                acc += a * w;
            }
            float v = acc;
            if (bias != nullptr) v += (*bias)[n];
            switch (mode) {
                case 1: v = 0.5f * v * (1.0f + std::erff(v * 0.70710678118654752f)); break;
                case 2: v = ((gamma != nullptr) ? (*gamma)[n] : 1.0f) * v
                            + (*res)[static_cast<size_t>(m) * ldc + n]; break;
                case 3: v += (*res)[static_cast<size_t>(m) * ldc + n]; break;
                case 4: v = fmaxf(v, 0.0f); break;
                default: break;
            }
            out[static_cast<size_t>(m) * ldc + n] = v;
        }
    }
}

/* Dual reference: ONE pass computing BOTH the raw-FP32 and the BF16-rounded
 * reference outputs (halves the CPU cost of test (b)). */
static void cpu_reference_dual(const std::vector<float>& A, const std::vector<float>& W,
                               const std::vector<float>* bias, const std::vector<float>* res,
                               const std::vector<float>* gamma, std::vector<float>& out_raw,
                               std::vector<float>& out_bf16, int M, int N, int K, int ldc, int mode) {
    const size_t n_out = static_cast<size_t>(M) * static_cast<size_t>(ldc);
    out_raw.assign(n_out, 0.0f);
    out_bf16.assign(n_out, 0.0f);
    for (int m = 0; m < M; ++m) {
        const float* a_row = &A[static_cast<size_t>(m) * K];
        for (int n = 0; n < N; ++n) {
            const float* w_row = &W[static_cast<size_t>(n) * K];
            float acc_r = 0.0f, acc_b = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float a = a_row[k], w = w_row[k];
                acc_r += a * w;
                acc_b += round_bf16_cpu(a) * round_bf16_cpu(w);
            }
            float vr = acc_r, vb = acc_b;
            if (bias != nullptr) { vr += (*bias)[n]; vb += (*bias)[n]; }
            switch (mode) {
                case 1: vr = 0.5f * vr * (1.0f + std::erff(vr * 0.70710678118654752f));
                        vb = 0.5f * vb * (1.0f + std::erff(vb * 0.70710678118654752f)); break;
                case 2: vr = ((gamma != nullptr) ? (*gamma)[n] : 1.0f) * vr
                            + (*res)[static_cast<size_t>(m) * ldc + n];
                        vb = ((gamma != nullptr) ? (*gamma)[n] : 1.0f) * vb
                            + (*res)[static_cast<size_t>(m) * ldc + n]; break;
                case 3: vr += (*res)[static_cast<size_t>(m) * ldc + n];
                        vb += (*res)[static_cast<size_t>(m) * ldc + n]; break;
                case 4: vr = fmaxf(vr, 0.0f); vb = fmaxf(vb, 0.0f); break;
                default: break;
            }
            out_raw[static_cast<size_t>(m) * ldc + n] = vr;
            out_bf16[static_cast<size_t>(m) * ldc + n] = vb;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Random / comparison helpers                                          */
/* ------------------------------------------------------------------ */

static void fill_random(std::vector<float>& v, size_t n, uint32_t seed, float scale) {
    v.resize(n);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (size_t i = 0; i < n; ++i) v[i] = u(rng) * scale;
}

/* Exact small integers in [-3,3]: static_cast<int> BEFORE any subtraction. */
static void fill_small_int(std::vector<float>& v, size_t n, uint32_t seed) {
    v.resize(n);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < n; ++i) v[i] = static_cast<float>(static_cast<int>(rng() % 7) - 3);
}

static double cosine_sim_f(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        /* Skip entries where either side is NaN: NaN-position coincidence is
         * asserted strictly by the caller; cosine runs over finite pairs. */
        if (std::isnan(a[i]) || std::isnan(b[i])) continue;
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

/* True iff raw bits are a genuine NaN payload (all-ones exponent, non-zero
 * mantissa). Compared via uint32_t -- never via x != NAN. */
static bool is_nan_bits(uint32_t bits) {
    return ((bits >> 23) & 0xFFu) == 0xFFu && (bits & 0x7FFFFFu) != 0u;
}

static bool f32_bits_equal(float a, float b) {
    uint32_t ba = 0, bb = 0;
    std::memcpy(&ba, &a, sizeof(float));
    std::memcpy(&bb, &b, sizeof(float));
    return ba == bb;
}

/* NaN/Inf/poison census via std::isnan / std::isinf plus uint32_t-bit compare. */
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

/* ------------------------------------------------------------------ */
/* (a) Exact small-integer parity runner                                */
/* ------------------------------------------------------------------ */

/* One exact case: integer A/W in [-3,3], optional bias/gamma/res, optional
 * +1-float pointer offsets forcing the scalar pack path, guard-column poison
 * check when ldc > N. mode==1 crafts bias = -acc so the pre-gelu value is
 * exactly 0 (gelu(0)=0 on both sides); mode==2 uses gamma == 1.0f exactly so
 * GPU FMA contraction cannot diverge from the CPU mul+add order. */
static void run_exact_case(int M, int N, int K, int ldc, int mode, bool use_bias,
                           bool use_gamma, uint32_t seed, int a_offset, int w_offset) {
    const size_t n_a = static_cast<size_t>(M) * K;
    const size_t n_w = static_cast<size_t>(N) * K;
    const size_t n_out = static_cast<size_t>(M) * ldc;

    std::vector<float> h_a, h_w, h_b, h_res, h_gam, h_ref, h_gpu;
    fill_small_int(h_a, n_a, seed);
    fill_small_int(h_w, n_w, seed ^ 0x9E3779B9u);

    if (mode == 1) {
        /* Craft: every A row identical to row 0 -> acc[m][n] constant over m;
         * bias[n] = -acc[0][n] makes the pre-gelu value exactly 0. */
        for (int m = 1; m < M; ++m)
            std::memcpy(&h_a[static_cast<size_t>(m) * K], &h_a[0], K * sizeof(float));
        h_b.assign(static_cast<size_t>(N), 0.0f);
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += h_a[k] * h_w[static_cast<size_t>(n) * K + k];
            h_b[n] = -acc;                       /* exact integer float */
        }
        use_bias = true;
    } else if (use_bias) {
        fill_small_int(h_b, static_cast<size_t>(N), seed ^ 0xC2B2AE35u);
    }
    if (mode == 2 || mode == 3) {
        fill_small_int(h_res, n_out, seed ^ 0x1234ABCDu);
    }
    if (use_gamma) {   /* EXACTLY 1.0f: FMA(v*1+res) == mul+add bit-for-bit */
        h_gam.assign(static_cast<size_t>(N), 1.0f);
    }

    DevBuf d_a, d_w, d_b, d_res, d_gam, d_out;
    d_a.alloc(n_a + static_cast<size_t>(a_offset));   /* +1 float -> unaligned */
    /* Upload AT the pointer offset so the kernel's d_a.p + a_offset view sees
     * h_a (bytes = count*sizeof(float); host .data() never reaches a kernel). */
    CU_CALL(cudaMemcpy(d_a.p + a_offset, h_a.data(), n_a * sizeof(float), cudaMemcpyHostToDevice));
    d_w.alloc(n_w + static_cast<size_t>(w_offset));
    CU_CALL(cudaMemcpy(d_w.p + w_offset, h_w.data(), n_w * sizeof(float), cudaMemcpyHostToDevice));
    if (use_bias) { d_b.alloc(static_cast<size_t>(N)); d_b.upload(h_b); } else { d_b.alloc(1); }
    if (mode == 2 || mode == 3) { d_res.alloc(n_out); d_res.upload(h_res); } else { d_res.alloc(1); }
    if (use_gamma) { d_gam.alloc(static_cast<size_t>(N)); d_gam.upload(h_gam); } else { d_gam.alloc(1); }
    d_out.alloc(n_out);
    d_out.poison();                                   /* all-bytes 0xFF */

    GemmSpec g{d_a.p + a_offset, d_w.p + w_offset, use_bias ? d_b.p : nullptr,
               (mode == 2 || mode == 3) ? d_res.p : nullptr,
               use_gamma ? d_gam.p : nullptr, M, N, K, ldc, mode};
    fdit_w27b_gemm_bf16_launch(g, d_out.p, 0);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "exact: bf16 kernel launch");

    cpu_reference(h_a, h_w, use_bias ? &h_b : nullptr,
                  (mode == 2 || mode == 3) ? &h_res : nullptr,
                  use_gamma ? &h_gam : nullptr, h_ref, M, N, K, ldc, mode, false);
    d_out.download(h_gpu);

    /* Guard against NaN: a stray poison bit would make std::fabs(NaN-x) NaN
     * and silently mask the failure. std::isnan + explicit flag. */
    double max_abs = 0.0;
    bool nan_hit = false;
    for (int m = 0; m < M && !nan_hit; ++m) {
        for (int n = 0; n < N; ++n) {
            const size_t i = static_cast<size_t>(m) * ldc + n;
            if (std::isnan(h_ref[i]) || std::isnan(h_gpu[i])) { nan_hit = true; break; }
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(h_ref[i]) - h_gpu[i]));
        }
    }
    char tag[192];
    std::snprintf(tag, sizeof(tag),
                  "exact-int M=%d N=%d K=%d ldc=%d mode=%d b=%d g=%d off=(%d,%d)",
                  M, N, K, ldc, mode, use_bias ? 1 : 0, use_gamma ? 1 : 0, a_offset, w_offset);
    CHECK(!nan_hit, tag);
    CHECK(max_abs == 0.0, tag);   /* EXACT zero: proves fragment mapping */

    /* Guard columns (n >= N when ldc > N) must still hold the 0xFF poison. */
    if (ldc > N) {
        bool guard_ok = true;
        for (int m = 0; m < M && guard_ok; ++m) {
            for (int n = N; n < ldc; ++n) {
                uint32_t bits = 0;
                std::memcpy(&bits, &h_gpu[static_cast<size_t>(m) * ldc + n], sizeof(bits));
                if (bits != 0xFFFFFFFFu) { guard_ok = false; break; }
            }
        }
        std::snprintf(tag, sizeof(tag), "exact-int M=%d N=%d K=%d ldc=%d guard-cols", M, N, K, ldc);
        CHECK(guard_ok, tag);
    }

    d_a.release(); d_w.release(); d_b.release(); d_res.release(); d_gam.release(); d_out.release();
}

static void run_exact_sweep() {
    std::printf("[a] exact small-integer parity: K sweep x modes x bias/gamma combos\n");
    const int Ks[10] = {1, 2, 3, 17, 31, 32, 33, 63, 64, 65};
    uint32_t seed = 0xFD27B000u;
    for (int ki = 0; ki < 10; ++ki) {
        const int K = Ks[ki];
        /* strided ldc > N guard shape + aligned tile shape */
        const int shapes[2][3] = { {17, 23, 29}, {64, 64, 64} };
        for (int si = 0; si < 2; ++si) {
            const int M = shapes[si][0], N = shapes[si][1], ldc = shapes[si][2];
            for (int mode = 0; mode <= 4; ++mode) {
                run_exact_case(M, N, K, ldc, mode, false, false, seed += 0x9E3779B9u, 0, 0);
                run_exact_case(M, N, K, ldc, mode, true, false, seed += 0x9E3779B9u, 0, 0);
                if (mode == 2)   /* gamma non-NULL variant (exactly 1.0f) */
                    run_exact_case(M, N, K, ldc, mode, true, true, seed += 0x9E3779B9u, 0, 0);
            }
        }
    }

    std::printf("[a] scale-head shapes (1x384x384, 1x1x384)\n");
    for (int mode = 0; mode <= 4; ++mode) {
        run_exact_case(1, 384, 384, 384, mode, false, false, seed += 0x9E3779B9u, 0, 0);
        run_exact_case(1, 384, 384, 384, mode, true, false, seed += 0x9E3779B9u, 0, 0);
        run_exact_case(1, 1, 384, 1, mode, false, false, seed += 0x9E3779B9u, 0, 0);
        run_exact_case(1, 1, 384, 1, mode, true, false, seed += 0x9E3779B9u, 0, 0);
    }

    std::printf("[a] output_blocks shapes (296x3x32 ldc=8 guard, 296x1x32)\n");
    for (int mode = 0; mode <= 4; ++mode) {
        run_exact_case(296, 3, 32, 8, mode, false, false, seed += 0x9E3779B9u, 0, 0);
        run_exact_case(296, 3, 32, 8, mode, true, false, seed += 0x9E3779B9u, 0, 0);
        run_exact_case(296, 1, 32, 4, mode, false, false, seed += 0x9E3779B9u, 0, 0);
        run_exact_case(296, 1, 32, 4, mode, true, false, seed += 0x9E3779B9u, 0, 0);
    }

    std::printf("[a] non-16B-aligned pointer offsets (+1 float -> scalar pack path)\n");
    run_exact_case(17, 23, 17, 29, 0, false, false, seed += 0x9E3779B9u, 1, 0);
    run_exact_case(17, 23, 17, 29, 0, true, false, seed += 0x9E3779B9u, 1, 1);
    run_exact_case(64, 64, 65, 64, 3, true, false, seed += 0x9E3779B9u, 1, 0);
    run_exact_case(33, 48, 32, 80, 4, false, false, seed += 0x9E3779B9u, 1, 1);
}

/* ------------------------------------------------------------------ */
/* (b) BF16-rounded reference parity on ViT shapes                     */
/* ------------------------------------------------------------------ */

static void run_bf16_parity_case(int M, int N, int K, int ldc, int mode) {
    const size_t n_a = static_cast<size_t>(M) * K;
    const size_t n_w = static_cast<size_t>(N) * K;
    const size_t n_out = static_cast<size_t>(M) * ldc;

    /* Scale inputs so FP32 accumulation-order noise stays far under the
     * 1e-3 absolute bound while cosine stays meaningful. */
    const float scale = std::max(0.03f, std::min(0.5f, 1.0f / std::sqrt(static_cast<float>(K))));

    std::vector<float> h_a, h_w, h_b, h_res, h_gam;
    fill_random(h_a, n_a, static_cast<uint32_t>(M * 7919 + K * 104729 + mode), scale);
    fill_random(h_w, n_w, static_cast<uint32_t>(N * 15485863u + K * 2654435761u + mode), scale);
    fill_random(h_b, static_cast<size_t>(N), static_cast<uint32_t>(N * 40503u + mode), 0.5f);
    if (mode == 2 || mode == 3)
        fill_random(h_res, n_out, static_cast<uint32_t>(M * ldc * 2246822519u + mode), 0.5f);
    if (mode == 2) {
        fill_random(h_gam, static_cast<size_t>(N), static_cast<uint32_t>(N * 31415926u + mode), 0.5f);
        for (auto& g : h_gam) g = 0.5f + std::fabs(g);   /* positive scales around 1.0 */
    }

    DevBuf d_a, d_w, d_b, d_res, d_gam, d_out;
    d_a.alloc(n_a);   d_a.upload(h_a);
    d_w.alloc(n_w);   d_w.upload(h_w);
    d_b.alloc(static_cast<size_t>(N)); d_b.upload(h_b);
    if (mode == 2 || mode == 3) { d_res.alloc(n_out); d_res.upload(h_res); } else { d_res.alloc(1); }
    if (mode == 2) { d_gam.alloc(static_cast<size_t>(N)); d_gam.upload(h_gam); } else { d_gam.alloc(1); }
    d_out.alloc(n_out);
    d_out.poison();

    GemmSpec g{d_a.p, d_w.p, d_b.p,
               (mode == 2 || mode == 3) ? d_res.p : nullptr,
               mode == 2 ? d_gam.p : nullptr, M, N, K, ldc, mode};
    fdit_w27b_gemm_bf16_launch(g, d_out.p, 0);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "bf16-parity: kernel launch");

    std::vector<float> h_raw_ref, h_bf16_ref;
    cpu_reference_dual(h_a, h_w, &h_b,
                       (mode == 2 || mode == 3) ? &h_res : nullptr,
                       mode == 2 ? &h_gam : nullptr, h_raw_ref, h_bf16_ref, M, N, K, ldc, mode);
    std::vector<float> h_gpu;
    d_out.download(h_gpu);

    BadCensus c = census(h_gpu.data(), h_gpu.size());
    double max_bf16 = 0.0;
    bool nan_hit = false;
    for (size_t i = 0; i < h_gpu.size() && !nan_hit; ++i) {
        if (std::isnan(h_gpu[i]) || std::isnan(h_bf16_ref[i])) { nan_hit = true; break; }
        max_bf16 = std::max(max_bf16, std::fabs(static_cast<double>(h_bf16_ref[i]) - h_gpu[i]));
    }
    const double cos_bf16 = cosine_sim_f(h_bf16_ref, h_gpu);
    const double cos_raw = cosine_sim_f(h_raw_ref, h_gpu);
    char tag[224];
    std::snprintf(tag, sizeof(tag),
                  "bf16-parity M=%d N=%d K=%d mode=%d (!nan/poison, max_abs<=1e-3 %.3e, cos>=0.999999 %.7f)",
                  M, N, K, mode, max_bf16, cos_bf16);
    CHECK(c.nan_count == 0 && c.inf_count == 0 && c.poison_bits == 0 && !nan_hit &&
          max_bf16 <= 1e-3 && cos_bf16 >= 0.999999, tag);
    std::snprintf(tag, sizeof(tag), "bf16-parity M=%d N=%d K=%d mode=%d vs-raw-fp32 cos>=0.999 (%.7f)",
                  M, N, K, mode, cos_raw);
    CHECK(cos_raw >= 0.999, tag);

    d_a.release(); d_w.release(); d_b.release(); d_res.release(); d_gam.release(); d_out.release();
}

static void run_bf16_parity_sweep() {
    std::printf("[b] BF16-rounded reference parity on ViT shapes (all 5 modes)\n");
    struct Case { int M, N, K; };
    const Case vit[3] = { {1370, 1152, 384}, {1370, 1536, 384}, {1370, 384, 1536} };
    for (int ci = 0; ci < 3; ++ci) {
        for (int mode = 0; mode <= 4; ++mode)
            run_bf16_parity_case(vit[ci].M, vit[ci].N, vit[ci].K, vit[ci].N, mode);
    }
}

/* ------------------------------------------------------------------ */
/* (c) NaN propagation & row/col isolation                             */
/* ------------------------------------------------------------------ */

static void run_nan_isolation() {
    std::printf("[c] NaN isolation: A row r taints ONLY row r; W row c taints ONLY col c\n");
    const int M = 70, N = 70, K = 64, ldc = 80;   /* ldc > N -> guard columns */
    const size_t n_a = static_cast<size_t>(M) * K;
    const size_t n_w = static_cast<size_t>(N) * K;
    const size_t n_out = static_cast<size_t>(M) * ldc;

    /* --- case 1: NaN in A row 7 (every k of that row) --- */
    {
        std::vector<float> h_a, h_w;
        fill_random(h_a, n_a, 0xC0FFEE01u, 0.25f);
        fill_random(h_w, n_w, 0xC0FFEE02u, 0.25f);
        const uint32_t nan_bits = 0x7FC00000u;
        for (int k = 0; k < K; ++k) std::memcpy(&h_a[static_cast<size_t>(7) * K + k], &nan_bits, sizeof(nan_bits));

        DevBuf d_a, d_w, d_out;
        d_a.alloc(n_a); d_a.upload(h_a);
        d_w.alloc(n_w); d_w.upload(h_w);
        d_out.alloc(n_out); d_out.poison();

        GemmSpec g{d_a.p, d_w.p, nullptr, nullptr, nullptr, M, N, K, ldc, 0};
        fdit_w27b_gemm_bf16_launch(g, d_out.p, 0);
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "nan: A-row launch");
        std::vector<float> h_gpu;
        d_out.download(h_gpu);

        bool taint_ok = true, rest_ok = true;
        for (int m = 0; m < M && (taint_ok && rest_ok); ++m) {
            for (int n = 0; n < N; ++n) {
                const float v = h_gpu[static_cast<size_t>(m) * ldc + n];
                uint32_t bits = 0;
                std::memcpy(&bits, &v, sizeof(bits));
                if (m == 7) {
                    if (!std::isnan(v) || !is_nan_bits(bits)) taint_ok = false;
                } else {
                    if (std::isnan(v) || std::isinf(v)) rest_ok = false;
                    if (bits == 0xFFFFFFFFu) rest_ok = false;   /* untouched poison */
                }
            }
        }
        CHECK(taint_ok, "c: NaN in A row 7 taints ALL of row 7 (std::isnan + bits)");
        CHECK(rest_ok, "c: every other row finite and unpoisoned");

        /* guard columns untouched */
        bool guard_ok = true;
        for (int m = 0; m < M && guard_ok; ++m) {
            for (int n = N; n < ldc; ++n) {
                uint32_t bits = 0;
                std::memcpy(&bits, &h_gpu[static_cast<size_t>(m) * ldc + n], sizeof(bits));
                if (bits != 0xFFFFFFFFu) { guard_ok = false; break; }
            }
        }
        CHECK(guard_ok, "c: guard cols keep 0xFF poison after A-row NaN");

        d_a.release(); d_w.release(); d_out.release();
    }

    /* --- case 2: NaN in W row 30 (every k of that row) --- */
    {
        std::vector<float> h_a, h_w;
        fill_random(h_a, n_a, 0xBADF00D1u, 0.25f);
        fill_random(h_w, n_w, 0xBADF00D2u, 0.25f);
        const uint32_t nan_bits = 0x7FC0DEADu;
        for (int k = 0; k < K; ++k) std::memcpy(&h_w[static_cast<size_t>(30) * K + k], &nan_bits, sizeof(nan_bits));

        DevBuf d_a, d_w, d_out;
        d_a.alloc(n_a); d_a.upload(h_a);
        d_w.alloc(n_w); d_w.upload(h_w);
        d_out.alloc(n_out); d_out.poison();

        GemmSpec g{d_a.p, d_w.p, nullptr, nullptr, nullptr, M, N, K, ldc, 0};
        fdit_w27b_gemm_bf16_launch(g, d_out.p, 0);
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "nan: W-row launch");
        std::vector<float> h_gpu;
        d_out.download(h_gpu);

        bool taint_ok = true, rest_ok = true;
        for (int m = 0; m < M && (taint_ok && rest_ok); ++m) {
            for (int n = 0; n < N; ++n) {
                const float v = h_gpu[static_cast<size_t>(m) * ldc + n];
                uint32_t bits = 0;
                std::memcpy(&bits, &v, sizeof(bits));
                if (n == 30) {
                    if (!std::isnan(v) || !is_nan_bits(bits)) taint_ok = false;
                } else {
                    if (std::isnan(v) || std::isinf(v)) rest_ok = false;
                    if (bits == 0xFFFFFFFFu) rest_ok = false;
                }
            }
        }
        CHECK(taint_ok, "c: NaN in W row 30 taints ALL of col 30 (std::isnan + bits)");
        CHECK(rest_ok, "c: every other col finite and unpoisoned");

        d_a.release(); d_w.release(); d_out.release();
    }
}

/* ------------------------------------------------------------------ */
/* (d) CUDA Graph capture & replay on dedicated non-blocking stream    */
/* ------------------------------------------------------------------ */

static void run_graph_test() {
    std::printf("[d] CUDA Graph capture & replay (0xFF-poisoned buffer, bit-exact vs eager)\n");
    const int M = 131, N = 97, K = 64;
    const size_t n_a = static_cast<size_t>(M) * K;
    const size_t n_w = static_cast<size_t>(N) * K;
    const size_t n_out = static_cast<size_t>(M) * N;

    std::vector<float> h_a, h_w, h_b;
    fill_random(h_a, n_a, 0xFD1727Bu, 0.125f);
    fill_random(h_w, n_w, 0xA5A5F00Du, 0.125f);
    fill_random(h_b, static_cast<size_t>(N), 0x5EED1234u, 0.5f);

    DevBuf d_a, d_w, d_b, d_out_eager, d_out_graph;
    d_a.alloc(n_a);   d_a.upload(h_a);
    d_w.alloc(n_w);   d_w.upload(h_w);
    d_b.alloc(static_cast<size_t>(N)); d_b.upload(h_b);

    GemmSpec a{d_a.p, d_w.p, d_b.p, nullptr, nullptr, M, N, K, N, 1};

    cudaStream_t st = nullptr;
    CU_CALL(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    /* Eager run first (the ground truth for bit-exactness). */
    d_out_eager.alloc(n_out);
    d_out_eager.poison();
    CHECK(d_out_eager.all_poison(), "d: poison present before eager run");
    fdit_w27b_gemm_bf16_launch(a, d_out_eager.p, st);
    CU_CALL(cudaStreamSynchronize(st));
    std::vector<float> eager;
    d_out_eager.download(eager);

    /* Poison the graph output buffer with distinct bits BEFORE capture. */
    d_out_graph.alloc(n_out);
    d_out_graph.poison();
    CHECK(d_out_graph.all_poison(), "d: poison verified present before capture");

    /* Capture the BF16-kernel launch into a graph on the DEDICATED stream. */
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CU_CALL(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    fdit_w27b_gemm_bf16_launch(a, d_out_graph.p, st);
    CU_CALL(cudaStreamEndCapture(st, &graph));
    CHECK(graph != nullptr, "d: graph captured");
    CU_CALL(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    /* Replay #1: re-poison + verify BEFORE replay, then bit-exact compare. */
    d_out_graph.poison();
    CHECK(d_out_graph.all_poison(), "d: poison verified present before replay #1");
    CU_CALL(cudaGraphLaunch(exec, st));
    CU_CALL(cudaStreamSynchronize(st));
    std::vector<float> rep1;
    d_out_graph.download(rep1);
    bool exact1 = rep1.size() == eager.size();
    for (size_t i = 0; exact1 && i < rep1.size(); ++i) exact1 = f32_bits_equal(rep1[i], eager[i]);
    CHECK(exact1, "d: replay #1 bit-exact vs eager (uint32 word compare)");

    /* Replay #2: same protocol again. */
    d_out_graph.poison();
    CHECK(d_out_graph.all_poison(), "d: poison verified present before replay #2");
    CU_CALL(cudaGraphLaunch(exec, st));
    CU_CALL(cudaStreamSynchronize(st));
    std::vector<float> rep2;
    d_out_graph.download(rep2);
    bool exact2 = rep2.size() == eager.size();
    for (size_t i = 0; exact2 && i < rep2.size(); ++i) exact2 = f32_bits_equal(rep2[i], eager[i]);
    CHECK(exact2, "d: replay #2 bit-exact vs eager (uint32 word compare)");

    CU_CALL(cudaGraphExecDestroy(exec));
    CU_CALL(cudaGraphDestroy(graph));

    /* One warm-up cycle, THEN assert 0 B VRAM leak across 3 full
     * alloc/capture/replay/free cycles (cudaMemGetInfo delta == 0). */
    {
        DevBuf lq, lb, lo;
        lq.alloc(n_a); lb.alloc(n_w); lo.alloc(n_out);
        lq.upload(h_a); lb.upload(h_w);
        cudaStream_t st2 = nullptr;
        CU_CALL(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking));
        cudaGraph_t g2 = nullptr; cudaGraphExec_t e2 = nullptr;
        CU_CALL(cudaStreamBeginCapture(st2, cudaStreamCaptureModeGlobal));
        fdit_w27b_gemm_bf16_launch(GemmSpec{lq.p, lb.p, nullptr, nullptr, nullptr, M, N, K, N, 1}, lo.p, st2);
        CU_CALL(cudaStreamEndCapture(st2, &g2));
        CU_CALL(cudaGraphInstantiate(&e2, g2, nullptr, nullptr, 0));
        CU_CALL(cudaGraphLaunch(e2, st2));
        CU_CALL(cudaStreamSynchronize(st2));
        CU_CALL(cudaGraphExecDestroy(e2));
        CU_CALL(cudaGraphDestroy(g2));
        CU_CALL(cudaStreamDestroy(st2));
        lq.release(); lb.release(); lo.release();
    }
    const size_t base_used = gpu_used_bytes();
    bool leak_free = true;
    for (int cyc = 0; cyc < 3 && leak_free; ++cyc) {
        DevBuf lq, lb, lo;
        lq.alloc(n_a); lb.alloc(n_w); lo.alloc(n_out);
        lq.upload(h_a); lb.upload(h_w);
        cudaStream_t st2 = nullptr;
        CU_CALL(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking));
        cudaGraph_t g2 = nullptr; cudaGraphExec_t e2 = nullptr;
        CU_CALL(cudaStreamBeginCapture(st2, cudaStreamCaptureModeGlobal));
        fdit_w27b_gemm_bf16_launch(GemmSpec{lq.p, lb.p, nullptr, nullptr, nullptr, M, N, K, N, 1}, lo.p, st2);
        CU_CALL(cudaStreamEndCapture(st2, &g2));
        CU_CALL(cudaGraphInstantiate(&e2, g2, nullptr, nullptr, 0));
        CU_CALL(cudaGraphLaunch(e2, st2));
        CU_CALL(cudaStreamSynchronize(st2));
        CU_CALL(cudaGraphExecDestroy(e2));
        CU_CALL(cudaGraphDestroy(g2));
        CU_CALL(cudaStreamDestroy(st2));
        lq.release(); lb.release(); lo.release();
        const size_t used = gpu_used_bytes();
        if (used != base_used) {
            leak_free = false;
            std::printf("  leak cycle %d: used %zu vs base %zu\n", cyc, used, base_used);
        }
    }
    CHECK(leak_free, "d: 0 B VRAM leak across 3 graph cycles after warm-up");

    CU_CALL(cudaStreamDestroy(st));
    d_a.release(); d_w.release(); d_b.release(); d_out_eager.release(); d_out_graph.release();
}

/* ------------------------------------------------------------------ */
/* (e) Honest interleaved ABBA timing: BF16 m16n8k16 vs TF32 m16n8k8   */
/* ------------------------------------------------------------------ */

using LaunchFn = void (*)(const GemmSpec&, float*, cudaStream_t);

static double bench_once(LaunchFn fn, const GemmSpec& g, float* out, cudaStream_t st) {
    cudaEvent_t e0, e1;
    CU_CALL(cudaEventCreate(&e0));
    CU_CALL(cudaEventCreate(&e1));
    CU_CALL(cudaEventRecord(e0, st));
    fn(g, out, st);
    CU_CALL(cudaEventRecord(e1, st));
    CU_CALL(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CU_CALL(cudaEventElapsedTime(&ms, e0, e1));
    CU_CALL(cudaEventDestroy(e0));
    CU_CALL(cudaEventDestroy(e1));
    return (double)ms;
}

struct BenchCase {
    const char* name;
    int M, N, K, ldc, mode;
    bool use_bias, use_gamma;
    std::vector<float> h_a, h_w, h_b, h_res, h_gam;
    DevBuf d_a, d_w, d_b, d_res, d_gam, d_bf16, d_tf32;
    GemmSpec g_bf16, g_tf32;

    void setup(uint32_t seed) {
        const float scale = std::max(0.03f, std::min(0.5f, 1.0f / std::sqrt(static_cast<float>(K))));
        fill_random(h_a, static_cast<size_t>(M) * K, seed, scale);
        fill_random(h_w, static_cast<size_t>(N) * K, seed ^ 0x9E3779B9u, scale);
        if (use_bias) fill_random(h_b, static_cast<size_t>(N), seed ^ 0xC2B2AE35u, 0.5f);
        if (mode == 2 || mode == 3) fill_random(h_res, static_cast<size_t>(M) * ldc, seed ^ 0x1234ABCDu, 0.5f);
        if (use_gamma) {
            fill_random(h_gam, static_cast<size_t>(N), seed ^ 0x77AA3311u, 0.5f);
            for (auto& x : h_gam) x = 0.5f + std::fabs(x);
        }
        d_a.alloc(h_a.size()); d_a.upload(h_a);
        d_w.alloc(h_w.size()); d_w.upload(h_w);
        if (use_bias) { d_b.alloc(h_b.size()); d_b.upload(h_b); } else { d_b.alloc(1); }
        if (mode == 2 || mode == 3) { d_res.alloc(h_res.size()); d_res.upload(h_res); } else { d_res.alloc(1); }
        if (use_gamma) { d_gam.alloc(h_gam.size()); d_gam.upload(h_gam); } else { d_gam.alloc(1); }
        d_bf16.alloc(static_cast<size_t>(M) * ldc);
        d_tf32.alloc(static_cast<size_t>(M) * ldc);
        g_bf16 = GemmSpec{d_a.p, d_w.p, use_bias ? d_b.p : nullptr,
                         (mode == 2 || mode == 3) ? d_res.p : nullptr,
                         use_gamma ? d_gam.p : nullptr, M, N, K, ldc, mode};
        g_tf32 = g_bf16;
    }
    void teardown() {
        d_a.release(); d_w.release(); d_b.release(); d_res.release(); d_gam.release();
        d_bf16.release(); d_tf32.release();
    }
};

static void run_abba_one(BenchCase& c) {
    std::printf("[e] ABBA benchmark %s: M=%d N=%d K=%d mode=%d (BF16 m16n8k16 vs TF32 m16n8k8)\n",
                c.name, c.M, c.N, c.K, c.mode);

    cudaStream_t st = nullptr;
    CU_CALL(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    /* One warm-up cycle per arm before ANY timing or leak assertion. */
    bench_once(fdit_w27b_gemm_bf16_launch, c.g_bf16, c.d_bf16.p, st);
    bench_once(fdit_w27b_gemm_tf32_launch, c.g_tf32, c.d_tf32.p, st);

    /* Interleaved ABBA: per round A B B A; keep the min of each arm. */
    const int rounds = 7;
    double t_bf16 = 1e300, t_tf32 = 1e300;
    for (int r = 0; r < rounds; ++r) {
        const double a1 = bench_once(fdit_w27b_gemm_bf16_launch, c.g_bf16, c.d_bf16.p, st);
        const double b1 = bench_once(fdit_w27b_gemm_tf32_launch, c.g_tf32, c.d_tf32.p, st);
        const double b2 = bench_once(fdit_w27b_gemm_tf32_launch, c.g_tf32, c.d_tf32.p, st);
        const double a2 = bench_once(fdit_w27b_gemm_bf16_launch, c.g_bf16, c.d_bf16.p, st);
        t_bf16 = std::min(t_bf16, std::min(a1, a2));
        t_tf32 = std::min(t_tf32, std::min(b1, b2));
    }
    const double speedup = t_tf32 / t_bf16;
    std::printf("  %s tf32_ms=%.4f bf16_ms=%.4f speedup_vs_tf32=%.4fx\n",
                c.name, t_tf32, t_bf16, speedup);

    /* Assert >= 1.20x on the two MLP shapes on SM >= 80. */
    const bool is_mlp = (std::strcmp(c.name, "mlp-fc1") == 0) || (std::strcmp(c.name, "mlp-fc2") == 0);
    if (is_mlp && cc_major() >= 8) {
        char msg[200];
        std::snprintf(msg, sizeof(msg), "e: %s speedup_vs_tf32 >= 1.20x on SM>=80 (got %.4fx)", c.name, speedup);
        CHECK(speedup >= 1.20, msg);
    }

    /* 0 B VRAM leak across 3 repeated alloc/launch/free cycles (post warm-up). */
    const size_t base_used = gpu_used_bytes();
    bool leak_free = true;
    for (int cyc = 0; cyc < 3 && leak_free; ++cyc) {
        DevBuf la, lw, lo;
        la.alloc(c.h_a.size()); lw.alloc(c.h_w.size()); lo.alloc(static_cast<size_t>(c.M) * c.ldc);
        la.upload(c.h_a); lw.upload(c.h_w);
        const GemmSpec lg{la.p, lw.p, nullptr, nullptr, nullptr, c.M, c.N, c.K, c.ldc, 0};
        fdit_w27b_gemm_bf16_launch(lg, lo.p, st);
        fdit_w27b_gemm_tf32_launch(lg, lo.p, st);
        CU_CALL(cudaStreamSynchronize(st));
        la.release(); lw.release(); lo.release();
        const size_t used = gpu_used_bytes();
        if (used != base_used) {
            leak_free = false;
            std::printf("  leak cycle %d (%s): used %zu vs base %zu\n", cyc, c.name, used, base_used);
        }
    }
    CHECK(leak_free, "e: 0 B VRAM leak across 3 cycles after warm-up");

    CU_CALL(cudaStreamDestroy(st));
}

static void run_abba() {
    BenchCase A; A.name = "mlp-fc1"; A.M = 1370; A.N = 1536; A.K = 384; A.ldc = 1536; A.mode = 1;
    A.use_bias = true; A.use_gamma = false; A.setup(0xFD27B100u);
    BenchCase B; B.name = "mlp-fc2"; B.M = 1370; B.N = 384; B.K = 1536; B.ldc = 384; B.mode = 2;
    B.use_bias = true; B.use_gamma = true; B.setup(0xFD27B200u);
    BenchCase C; C.name = "qkv"; C.M = 1370; C.N = 1152; C.K = 384; C.ldc = 1152; C.mode = 0;
    C.use_bias = false; C.use_gamma = false; C.setup(0xFD27B300u);

    run_abba_one(A);
    run_abba_one(B);
    run_abba_one(C);

    A.teardown(); B.teardown(); C.teardown();
}

/* ------------------------------------------------------------------ */
/* (f) Live E2E MoGe-2: default BF16 GEMM vs FDIT_MOGE2_GEMM_TF32=1    */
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
    std::printf("[f] live E2E MoGe-2: BF16 GEMM vs FDIT_MOGE2_GEMM_TF32=1\n");
    const char* ckpt = std::getenv("FERRITE_MOGE2_MODEL");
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
    CHECK(rc == FDIT_DEPTH_OK && h != nullptr, "f: create MoGe-2 handle");
    if (rc != FDIT_DEPTH_OK || !h) {
        if (d_rgb) (void)cudaFree(d_rgb); if (d_depth) (void)cudaFree(d_depth); if (d_norm) (void)cudaFree(d_norm);
        return;
    }

    /* ---- BF16 GEMM ladder run (default: env unset) ---- */
    unset_env("FDIT_MOGE2_GEMM_TF32");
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
    CHECK(cb.nan_count == 0 && cb.inf_count == 0 && cb.poison_bits == 0, "f: BF16 depth finite and unpoisoned");
    CHECK(cn.nan_count == 0 && cn.inf_count == 0 && cn.poison_bits == 0, "f: BF16 normal finite and unpoisoned");

    /* ---- TF32 GEMM ladder run (FDIT_MOGE2_GEMM_TF32=1, same handle) ---- */
    set_env("FDIT_MOGE2_GEMM_TF32", "1");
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
    CHECK(ct.nan_count == 0 && ct.inf_count == 0 && ct.poison_bits == 0, "f: TF32 depth finite and unpoisoned");
    CHECK(mnt.nan_count == 0 && mnt.inf_count == 0 && mnt.poison_bits == 0, "f: TF32 normal finite and unpoisoned");

    const double depth_cos = cosine_sim_f(h_depthB, h_depthT);
    const double norm_cos = cosine_sim_f(h_normB, h_normT);
    std::printf("  BF16 warm E2E median=%.2f ms | TF32 warm E2E median=%.2f ms\n", medB, medT);
    std::printf("  depth cosine=%.6f (need >=0.999), normal cosine=%.6f (need >=0.998)\n", depth_cos, norm_cos);
    CHECK(depth_cos >= 0.999, "f: depth_cosine >= 0.999 (BF16 vs TF32 gemm)");
    CHECK(norm_cos >= 0.998, "f: normal_cosine >= 0.998 (BF16 vs TF32 gemm)");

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
    CHECK(leak_free, "f: 0 B VRAM leak across 3 create/infer/destroy cycles after warm-up");

    fdit_depth_moge2_destroy(h);
    if (d_rgb) (void)cudaFree(d_rgb);
    if (d_depth) (void)cudaFree(d_depth);
    if (d_norm) (void)cudaFree(d_norm);
}

/* ------------------------------------------------------------------ */

int main() {
    if (!has_gpu()) {
        std::printf("NO GPU available -- skipping FD-W27b MoGe-2 BF16 GEMM tests.\n");
        return 0;
    }
    std::printf("== FD-W27b Pure-PTX BF16 Tensor-Core k_gemm_bf16 verification ==\n");
    run_exact_sweep();
    std::printf("   exact-integer sweep done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_bf16_parity_sweep();
    std::printf("   bf16-rounded parity sweep done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_nan_isolation();
    std::printf("   NaN isolation done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_graph_test();
    std::printf("   graph capture/replay done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_abba();
    std::printf("   benchmark done (fail=%d pass=%d)\n", g_fail, g_pass);
    test_live_e2e();
    std::printf("\nFD-W27b test_moge2_bf16_gemm: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
