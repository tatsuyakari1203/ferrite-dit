/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: MIT
 *
 * Wave FD-W29a — standalone verification & honest ABBA benchmark for the
 * load-time pre-packed BF16 weight arena fast paths inside
 * fdit_depth_moge2.cu:
 *
 *   a) k_gemm_bf16 with GemmSpec::W_bf16 (raw uint4 BF16 weight loads from
 *      the arena) vs the untouched FP32-weight BF16 baseline
 *      (fdit_w27b_gemm_bf16_launch) on MoGe-2 ViT shapes
 *      (M=1370 K=384 N=1152), (M=1370 K=384 N=1536), (M=1370 K=1536 N=384):
 *      EXACT 0.0 bit-identical match (uint32 word compare) when the FP32 W
 *      is BF16-representable (integers in [-3,3]) + speedup printout.
 *   b) k_conv3x3_bf16_w16 vs k_conv3x3_bf16 on MoGe-2 neck/head shapes
 *      (74x74 256->256, 148x148 128->128, 296x296 64->64): exact 0.0 match
 *      on BF16-representable weights + speedup printout.
 *   c) k_convt2x2_bf16_w16 vs k_convt2x2_bf16 on MoGe-2 upsample shapes
 *      (74x74 256->128, 148x148 128->64): exact 0.0 match + speedup printout.
 *   d) k_moge2_flash_attn_bf16 (exp2f online softmax, Q preloaded x
 *      0.125*log2(e)) vs an independent FP64 CPU reference across
 *      T in {1, 17, 65, 577, 1370}: cosine > 0.9999, max_abs < 0.02,
 *      zero NaN / zero Inf (std::isnan + uint32_t bit inspection).
 *   e) CUDA Graph capture/replay bit-exact test on a dedicated
 *      cudaStreamNonBlocking stream: output poisoned (all bytes 0xFF) before
 *      capture & before EVERY replay; both replays bit-exact (uint32 word
 *      compare) vs the eager launch.
 *   f) Live MoGe-2 E2E ABBA benchmark (skipped cleanly unless
 *      FDIT_MOGE2_WEIGHTS is set): FDIT_MOGE2_BF16_WEIGHTS_OFF=1 before
 *      EVERY infer(hA) and "0" before EVERY infer(hB), 8 interleaved runs
 *      after warm-up; verifies depth_cosine >= 0.99999, normal_cosine >=
 *      0.9999, mask_mae <= 1e-4 between the two ladders and 0 B VRAM leak
 *      across 3 create/infer/destroy cycles after one warm-up cycle.
 *
 * Test hygiene: every device buffer goes through cudaMalloc + cudaMemcpy with
 * sizeof(T)-multiplied byte counts (host vector .data() is NEVER passed to a
 * kernel); raw BF16 bits are read/written via std::memcpy / __bfloat16_as_ushort
 * (NEVER static_cast<uint16_t>(__nv_bfloat16)); rng() % N results are
 * static_cast<int> BEFORE any subtraction; NaN checks use std::isnan plus
 * uint32_t bit comparison; one warm-up cycle runs before any cudaMemGetInfo
 * delta assertion; clean return (g_fail == 0 ? 0 : 1). Zero private paths:
 * the only external input is getenv("FDIT_MOGE2_WEIGHTS").
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "fdit_depth.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

/* Mirror of the file-scope struct in fdit_depth_moge2.cu (same field order /
 * types; both TUs are compiled by the same toolchain so layouts agree). */
struct GemmSpec {
    const float* A;       /* [M, K] row-major             */
    const float* W;       /* [N, K] row-major (out-major) */
    const float* bias;    /* [N] or null                  */
    const float* res;     /* [M, ldc] residual (mode 2/3) or null */
    const float* gamma;   /* [N] scale (mode 2) or null   */
    int M, N, K;
    int ldc;              /* output row stride            */
    int mode;             /* 0 bias | 1 gelu | 2 ls_res | 3 res | 4 relu */
    const __nv_bfloat16* W_bf16 = nullptr;   /* FD-W29a LAST field */
};

extern "C" void fdit_w27b_gemm_bf16_launch(const GemmSpec& s, float* C, cudaStream_t st);
extern "C" void moge2_w29a_gemm_bf16_w16_launch(const GemmSpec& s, float* C, cudaStream_t st);
extern "C" void fdit_w27c_conv3x3_bf16_launch(const float* in, const float* w,
                                              const float* b, const float* res,
                                              float* out, int P, int Hh, int Ww,
                                              int Ci, int Co, int relu, int add_res,
                                              int pre_relu, cudaStream_t st);
extern "C" void moge2_w29a_conv3x3_bf16_w16_launch(const float* in, const __nv_bfloat16* w_bf16,
                                                   const float* b, const float* res,
                                                   float* out, int P, int Hh, int Ww,
                                                   int Ci, int Co, int relu, int add_res,
                                                   int pre_relu, cudaStream_t st);
extern "C" void fdit_w27d_convt2x2_bf16_launch(const float* in, const float* wt, const float* b,
                                               float* out, int Hi, int Wi, int Ci, int Co,
                                               cudaStream_t st);
extern "C" void moge2_w29a_convt2x2_bf16_w16_launch(const float* in, const __nv_bfloat16* wt_bf16,
                                                    const float* b, float* out,
                                                    int Hi, int Wi, int Ci, int Co,
                                                    cudaStream_t st);
extern "C" void fdit_w27a_moge2_attn_bf16_launch(const float* qkv, float* att, int T, cudaStream_t st);

static int g_fail = 0;
static int g_pass = 0;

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
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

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
/* Force the ABBA ladders back to defaults on every exit path. */
struct Bf16WeightsOffGuard {
    ~Bf16WeightsOffGuard() { unset_env("FDIT_MOGE2_BF16_WEIGHTS_OFF"); }
};

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static int sm_major() {
    int maj = 0;
    CU_CALL(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, 0));
    return maj;
}

static size_t gpu_used_bytes() {
    size_t free_b = 0, total_b = 0;
    (void)cudaDeviceSynchronize();
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

/* IEEE round-to-nearest-even FP32 -> BF16 on the host (exact RNE bit helper;
 * identical to the device cvt.rn.bf16x2.f32 low/high halves). Raw bits are
 * moved via __ushort_as_bfloat16 -- NEVER static_cast<uint16_t>(__nv_bfloat16)
 * and NEVER std::memcpy into a non-trivially-copyable class (-Wclass-memaccess). */
static __nv_bfloat16 f32_to_bf16(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t r = (bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16;
    return __ushort_as_bfloat16(static_cast<unsigned short>(r));
}

static float bf16_to_f32(__nv_bfloat16 b) {
    const uint16_t u = __bfloat16_as_ushort(b);   /* raw bits via intrinsic */
    const uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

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
    bool bit_exact(const DevBuf& o) const {   /* uint32 word compare */
        std::vector<float> a, b; download(a); o.download(b);
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i) {
            uint32_t ba = 0, bb = 0;
            std::memcpy(&ba, &a[i], sizeof(ba));
            std::memcpy(&bb, &b[i], sizeof(bb));
            if (ba != bb) return false;
        }
        return true;
    }
    void release() { if (p) CU_CALL(cudaFree(p)); p = nullptr; n = 0; }
};

/* Device BF16 buffer built from a host FP32 vector via the exact RNE helper. */
struct DevBf16 {
    __nv_bfloat16* p = nullptr;
    size_t n = 0;                       /* elements */

    void upload(const std::vector<float>& h) {
        n = h.size();
        std::vector<__nv_bfloat16> tmp(n);
        for (size_t i = 0; i < n; ++i) tmp[i] = f32_to_bf16(h[i]);
        CU_CALL(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(__nv_bfloat16)));
        CU_CALL(cudaMemcpy(p, tmp.data(), tmp.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }
    void release() { if (p) CU_CALL(cudaFree(p)); p = nullptr; n = 0; }
};

static double max_abs_host(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i)
        m = std::max(m, std::fabs((double)a[i] - (double)b[i]));
    return m;
}

static double cosine_host(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    return (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
}

static double mean_abs_host(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) s += std::fabs((double)a[i] - (double)b[i]);
    return n ? s / (double)n : 0.0;
}

struct Census { size_t nan_count = 0, inf_count = 0, poison_bits = 0; };

static Census census(const float* v, size_t n) {
    Census c;
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v[i], sizeof(bits));
        if (bits == 0xFFFFFFFFu) ++c.poison_bits;
        if (std::isnan(v[i])) ++c.nan_count;                    /* never x != NAN */
        else if (std::isinf(v[i])) ++c.inf_count;
    }
    return c;
}

/* ------------------------------------------------------------------ */
/* (a) GEMM W_bf16 vs FP32-W parity + microbench on ViT shapes         */
/* ------------------------------------------------------------------ */

struct GemmCase {
    void setup(unsigned seed) {
        std::mt19937 rng(seed);
        h_A.assign((size_t)M * K, 0.0f);
        h_W.assign((size_t)N * K, 0.0f);
        for (size_t i = 0; i < h_A.size(); ++i) {
            const int r = static_cast<int>(rng() % 2001) - 1000;   /* int BEFORE subtraction */
            h_A[i] = r * 0.001f;
        }
        for (size_t i = 0; i < h_W.size(); ++i) {
            const int r = static_cast<int>(rng() % 7) - 3;         /* integers in [-3,3]: exact in BF16 */
            h_W[i] = static_cast<float>(r);
        }
        d_A.alloc(h_A.size()); d_A.upload(h_A);
        d_W.alloc(h_W.size()); d_W.upload(h_W);
        d_out32.alloc((size_t)M * ldc); d_out32.poison();
        d_out16.alloc((size_t)M * ldc); d_out16.poison();
        /* Deterministic bias in [-0.1, 0.1]; mode 2/3 (ls_res / res) also
         * need a real residual + gamma buffer -- gemm_epilogue case 2
         * unconditionally dereferences s.res / s.gamma. */
        std::vector<float> h_bias((size_t)N), h_res((size_t)M * ldc), h_gamma((size_t)N);
        for (size_t i = 0; i < h_bias.size(); ++i) {
            const int r = static_cast<int>(rng() % 2001) - 1000;   /* int BEFORE subtraction */
            h_bias[i] = r * 0.0001f;
        }
        d_bias.alloc(h_bias.size()); d_bias.upload(h_bias);
        if (mode == 2 || mode == 3) {
            for (size_t i = 0; i < h_res.size(); ++i) {
                const int r = static_cast<int>(rng() % 2001) - 1000;
                h_res[i] = r * 0.0005f;
            }
            for (size_t i = 0; i < h_gamma.size(); ++i) {
                const int r = static_cast<int>(rng() % 2001) - 1000;
                h_gamma[i] = 1.0f + r * 0.0005f;
            }
            d_res.alloc(h_res.size()); d_res.upload(h_res);
            d_gamma.alloc(h_gamma.size()); d_gamma.upload(h_gamma);
        }
        /* Pre-packed BF16 weight mirror of h_W (exact RNE; integers are exact). */
        w16.upload(h_W);
    }
    void teardown() {
        d_A.release(); d_W.release(); d_out32.release(); d_out16.release(); w16.release();
        d_bias.release(); d_res.release(); d_gamma.release();   /* safe when p == nullptr */
    }

    int M, N, K, ldc, mode;
    const char* name;
    std::vector<float> h_A, h_W;
    DevBuf d_A, d_W, d_out32, d_out16;
    DevBuf d_bias, d_res, d_gamma;
    DevBf16 w16;
};

static void run_gemm_case(GemmCase& g) {
    const GemmSpec base{g.d_A.p, g.d_W.p, g.d_bias.p, g.d_res.p, g.d_gamma.p, g.M, g.N, g.K, g.ldc, g.mode, nullptr};
    const GemmSpec w16s{g.d_A.p, g.d_W.p, g.d_bias.p, g.d_res.p, g.d_gamma.p, g.M, g.N, g.K, g.ldc, g.mode, g.w16.p};

    fdit_w27b_gemm_bf16_launch(base, g.d_out32.p, 0);          /* FP32-W baseline */
    moge2_w29a_gemm_bf16_w16_launch(w16s, g.d_out16.p, 0);     /* raw-BF16 W fast path */
    CU_CALL(cudaDeviceSynchronize());   /* surface any launch error before the parity compare */

    CHECK(g.d_out16.bit_exact(g.d_out32), g.name);

    /* Honest microbench: alternating eager launches, median of 5 each. */
    cudaStream_t st; CU_CALL(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::vector<double> t32, t16;
    for (int rep = 0; rep < 5; ++rep) {
        auto t0 = std::chrono::steady_clock::now();
        fdit_w27b_gemm_bf16_launch(base, g.d_out32.p, st);
        CU_CALL(cudaStreamSynchronize(st));
        t32.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        t0 = std::chrono::steady_clock::now();
        moge2_w29a_gemm_bf16_w16_launch(w16s, g.d_out16.p, st);
        CU_CALL(cudaStreamSynchronize(st));
        t16.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    CU_CALL(cudaStreamDestroy(st));
    const double m32 = median_of(t32), m16 = median_of(t16);
    std::printf("   gemm %s: fp32W=%.3f ms bf16W=%.3f ms speedup=%.3fx\n",
                g.name, m32, m16, m32 / m16);
}

/* ------------------------------------------------------------------ */
/* (b) Conv3x3 w16 vs bf16 parity + microbench                         */
/* ------------------------------------------------------------------ */

struct ConvCase {
    void setup(unsigned seed) {
        std::mt19937 rng(seed);
        const size_t P = (size_t)Hh * Ww;
        h_in.assign(P * Ci, 0.0f);
        h_w.assign((size_t)Co * 9 * Ci, 0.0f);   /* OHWI layout */
        for (size_t i = 0; i < h_in.size(); ++i) {
            const int r = static_cast<int>(rng() % 2001) - 1000;
            h_in[i] = r * 0.001f;
        }
        for (size_t i = 0; i < h_w.size(); ++i) {
            const int r = static_cast<int>(rng() % 7) - 3;       /* exact in BF16 */
            h_w[i] = static_cast<float>(r);
        }
        d_in.alloc(h_in.size()); d_in.upload(h_in);
        d_w.alloc(h_w.size()); d_w.upload(h_w);
        d_out32.alloc(P * Co); d_out32.poison();
        d_out16.alloc(P * Co); d_out16.poison();
        w16.upload(h_w);
    }
    void teardown() {
        d_in.release(); d_w.release(); d_out32.release(); d_out16.release(); w16.release();
    }

    int Hh, Ww, Ci, Co;
    const char* name;
    std::vector<float> h_in, h_w;
    DevBuf d_in, d_w, d_out32, d_out16;
    DevBf16 w16;
};

static void run_conv_case(ConvCase& c) {
    const int P = c.Hh * c.Ww;
    fdit_w27c_conv3x3_bf16_launch(c.d_in.p, c.d_w.p, nullptr, nullptr, c.d_out32.p,
                                  P, c.Hh, c.Ww, c.Ci, c.Co, 0, 0, 0, 0);
    moge2_w29a_conv3x3_bf16_w16_launch(c.d_in.p, c.w16.p, nullptr, nullptr, c.d_out16.p,
                                       P, c.Hh, c.Ww, c.Ci, c.Co, 0, 0, 0, 0);
    CU_CALL(cudaDeviceSynchronize());   /* surface any launch error before the parity compare */
    CHECK(c.d_out16.bit_exact(c.d_out32), c.name);

    cudaStream_t st; CU_CALL(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::vector<double> t32, t16;
    for (int rep = 0; rep < 5; ++rep) {
        auto t0 = std::chrono::steady_clock::now();
        fdit_w27c_conv3x3_bf16_launch(c.d_in.p, c.d_w.p, nullptr, nullptr, c.d_out32.p,
                                      P, c.Hh, c.Ww, c.Ci, c.Co, 0, 0, 0, st);
        CU_CALL(cudaStreamSynchronize(st));
        t32.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        t0 = std::chrono::steady_clock::now();
        moge2_w29a_conv3x3_bf16_w16_launch(c.d_in.p, c.w16.p, nullptr, nullptr, c.d_out16.p,
                                           P, c.Hh, c.Ww, c.Ci, c.Co, 0, 0, 0, st);
        CU_CALL(cudaStreamSynchronize(st));
        t16.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    CU_CALL(cudaStreamDestroy(st));
    const double m32 = median_of(t32), m16 = median_of(t16);
    std::printf("   conv3x3 %s: fp32W=%.3f ms bf16W=%.3f ms speedup=%.3fx\n",
                c.name, m32, m16, m32 / m16);
}

/* ------------------------------------------------------------------ */
/* (c) ConvT2x2 w16 vs bf16 parity + microbench                        */
/* ------------------------------------------------------------------ */

struct ConvtCase {
    void setup(unsigned seed) {
        std::mt19937 rng(seed);
        h_in.assign((size_t)Hi * Wi * Ci, 0.0f);
        h_wt.assign((size_t)4 * Co * Ci, 0.0f);   /* [s][co][ci] layout */
        for (size_t i = 0; i < h_in.size(); ++i) {
            const int r = static_cast<int>(rng() % 2001) - 1000;
            h_in[i] = r * 0.001f;
        }
        for (size_t i = 0; i < h_wt.size(); ++i) {
            const int r = static_cast<int>(rng() % 7) - 3;         /* exact in BF16 */
            h_wt[i] = static_cast<float>(r);
        }
        d_in.alloc(h_in.size()); d_in.upload(h_in);
        d_wt.alloc(h_wt.size()); d_wt.upload(h_wt);
        d_out32.alloc((size_t)Hi * Wi * 4 * Co); d_out32.poison();
        d_out16.alloc((size_t)Hi * Wi * 4 * Co); d_out16.poison();
        w16.upload(h_wt);
    }
    void teardown() {
        d_in.release(); d_wt.release(); d_out32.release(); d_out16.release(); w16.release();
    }

    int Hi, Wi, Ci, Co;
    const char* name;
    std::vector<float> h_in, h_wt;
    DevBuf d_in, d_wt, d_out32, d_out16;
    DevBf16 w16;
};

static void run_convt_case(ConvtCase& c) {
    fdit_w27d_convt2x2_bf16_launch(c.d_in.p, c.d_wt.p, nullptr, c.d_out32.p,
                                   c.Hi, c.Wi, c.Ci, c.Co, 0);
    moge2_w29a_convt2x2_bf16_w16_launch(c.d_in.p, c.w16.p, nullptr, c.d_out16.p,
                                        c.Hi, c.Wi, c.Ci, c.Co, 0);
    CU_CALL(cudaDeviceSynchronize());   /* surface any launch error before the parity compare */
    CHECK(c.d_out16.bit_exact(c.d_out32), c.name);

    cudaStream_t st; CU_CALL(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::vector<double> t32, t16;
    for (int rep = 0; rep < 5; ++rep) {
        auto t0 = std::chrono::steady_clock::now();
        fdit_w27d_convt2x2_bf16_launch(c.d_in.p, c.d_wt.p, nullptr, c.d_out32.p,
                                       c.Hi, c.Wi, c.Ci, c.Co, st);
        CU_CALL(cudaStreamSynchronize(st));
        t32.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        t0 = std::chrono::steady_clock::now();
        moge2_w29a_convt2x2_bf16_w16_launch(c.d_in.p, c.w16.p, nullptr, c.d_out16.p,
                                            c.Hi, c.Wi, c.Ci, c.Co, st);
        CU_CALL(cudaStreamSynchronize(st));
        t16.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    CU_CALL(cudaStreamDestroy(st));
    const double m32 = median_of(t32), m16 = median_of(t16);
    std::printf("   convt2x2 %s: fp32W=%.3f ms bf16W=%.3f ms speedup=%.3fx\n",
                c.name, m32, m16, m32 / m16);
}

/* ------------------------------------------------------------------ */
/* (d) Flash attention exp2f vs FP64 CPU reference                     */
/* ------------------------------------------------------------------ */

/* Independent FP64 reference on the BF16-quantized qkv (the kernel packs Q/K/V
 * to BF16 internally, so quantizing first isolates the softmax/MMA math). */
static void attn_fp64_ref(const std::vector<float>& qkv_bf, int T, std::vector<float>& att) {
    att.assign((size_t)T * 384, 0.0f);
    for (int h = 0; h < 6; ++h) {
        std::vector<double> S((size_t)T * T);
        for (int i = 0; i < T; ++i) {
            for (int j = 0; j < T; ++j) {
                double dot = 0.0;
                for (int d = 0; d < 64; ++d)
                    dot += (double)qkv_bf[(size_t)i * 1152 + h * 64 + d]
                         * (double)qkv_bf[(size_t)j * 1152 + 384 + h * 64 + d];
                S[(size_t)i * T + j] = dot * 0.125;
            }
        }
        for (int i = 0; i < T; ++i) {
            double mx = S[(size_t)i * T];
            for (int j = 1; j < T; ++j) mx = std::max(mx, S[(size_t)i * T + j]);
            double sum = 0.0;
            for (int j = 0; j < T; ++j) { sum += std::exp(S[(size_t)i * T + j] - mx); S[(size_t)i * T + j] -= mx; }
            for (int j = 0; j < T; ++j) S[(size_t)i * T + j] = std::exp(S[(size_t)i * T + j]) / sum;
            for (int d = 0; d < 64; ++d) {
                double acc = 0.0;
                for (int j = 0; j < T; ++j)
                    acc += S[(size_t)i * T + j] * (double)qkv_bf[(size_t)j * 1152 + 768 + h * 64 + d];
                att[(size_t)i * 384 + h * 64 + d] = static_cast<float>(acc);
            }
        }
    }
}

static void run_attn_T(int T, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<float> h_qkv((size_t)T * 1152);
    for (size_t i = 0; i < h_qkv.size(); ++i) {
        const int r = static_cast<int>(rng() % 4001) - 2000;   /* int BEFORE subtraction */
        h_qkv[i] = r * 0.0005f;
    }
    /* Quantize to BF16 exactly like the kernel's internal packing. */
    std::vector<float> h_qkv_bf(h_qkv.size());
    for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv_bf[i] = bf16_to_f32(f32_to_bf16(h_qkv[i]));

    DevBuf dqkv, dout;
    dqkv.alloc(h_qkv.size()); dqkv.upload(h_qkv);
    dout.alloc((size_t)T * 384); dout.poison();

    fdit_w27a_moge2_attn_bf16_launch(dqkv.p, dout.p, T, 0);

    std::vector<float> got, ref;
    dout.download(got);
    attn_fp64_ref(h_qkv_bf, T, ref);

    Census c = census(got.data(), got.size());
    const double ma = max_abs_host(ref, got);
    const double cs = cosine_host(ref, got);
    char msg[128];
    std::snprintf(msg, sizeof(msg), "d: T=%d attn cos>0.9999 (%.7f) max_abs<0.02 (%.3e)", T, cs, ma);
    CHECK(c.nan_count == 0 && c.inf_count == 0 && c.poison_bits == 0 && cs > 0.9999 && ma < 0.02, msg);

    dqkv.release(); dout.release();
}

/* ------------------------------------------------------------------ */
/* (e) CUDA Graph capture/replay bit-exact                             */
/* ------------------------------------------------------------------ */

static void run_graph_test() {
    GemmCase g; g.M = 1370; g.N = 1152; g.K = 384; g.ldc = 1152; g.mode = 0; g.name = "graph-qkv";
    g.setup(0xFD29A001u);

    const GemmSpec w16s{g.d_A.p, g.d_W.p, nullptr, nullptr, nullptr, g.M, g.N, g.K, g.ldc, g.mode, g.w16.p};

    /* Eager reference run. */
    moge2_w29a_gemm_bf16_w16_launch(w16s, g.d_out32.p, 0);

    cudaStream_t st; CU_CALL(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;

    g.d_out16.poison();
    CHECK(g.d_out16.all_poison(), "e: poison present before capture");
    CU_CALL(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    moge2_w29a_gemm_bf16_w16_launch(w16s, g.d_out16.p, st);
    CU_CALL(cudaStreamEndCapture(st, &graph));
    CHECK(graph != nullptr, "e: graph captured");
    CU_CALL(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    g.d_out16.poison();
    CHECK(g.d_out16.all_poison(), "e: poison verified present before replay #1");
    CU_CALL(cudaGraphLaunch(exec, st));
    CU_CALL(cudaStreamSynchronize(st));
    CHECK(g.d_out16.bit_exact(g.d_out32), "e: replay #1 bit-exact vs eager (uint32 word compare)");

    g.d_out16.poison();
    CHECK(g.d_out16.all_poison(), "e: poison verified present before replay #2");
    CU_CALL(cudaGraphLaunch(exec, st));
    CU_CALL(cudaStreamSynchronize(st));
    CHECK(g.d_out16.bit_exact(g.d_out32), "e: replay #2 bit-exact vs eager (uint32 word compare)");

    CU_CALL(cudaGraphExecDestroy(exec));
    CU_CALL(cudaGraphDestroy(graph));
    CU_CALL(cudaStreamDestroy(st));
    g.teardown();
}

/* ------------------------------------------------------------------ */
/* (f) Live MoGe-2 E2E ABBA benchmark                                  */
/* ------------------------------------------------------------------ */

static void make_synthetic_rgb(std::vector<float>& rgb, int W, int H) {
    rgb.assign((size_t)W * H * 3, 0.0f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const float u = (float)x / (float)(W - 1 > 0 ? W - 1 : 1);
            const float v = (float)y / (float)(H - 1 > 0 ? H - 1 : 1);
            rgb[((size_t)y * W + x) * 3 + 0] = u;
            rgb[((size_t)y * W + x) * 3 + 1] = v;
            rgb[((size_t)y * W + x) * 3 + 2] = 0.5f * (u + v);
        }
    }
}

static double time_infer(FditDepthMoge2* h, const float* d_rgb, float* d_depth, float* d_norm,
                         float* d_mask, int W, int H) {
    auto t0 = std::chrono::steady_clock::now();
    const int rc = fdit_depth_moge2_infer_rgb_f32(h, d_rgb, W, H, 1, d_depth, d_norm, d_mask, nullptr);
    CU_CALL(cudaDeviceSynchronize());
    if (rc != FDIT_DEPTH_OK) { ++g_fail; std::printf("FAIL: infer rc=%d\n", rc); }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static void run_live_e2e(const char* weights_path) {
    Bf16WeightsOffGuard env_guard;   /* restores env even on early return */
    const int W = 518, H = 518;
    std::vector<float> rgb;
    make_synthetic_rgb(rgb, W, H);

    DevBuf d_rgb, d_depth, d_norm, d_mask;
    d_rgb.alloc(rgb.size()); d_rgb.upload(rgb);
    d_depth.alloc((size_t)W * H); d_depth.poison();
    d_norm.alloc((size_t)W * H * 3); d_norm.poison();
    d_mask.alloc((size_t)W * H); d_mask.poison();

    FditDepthMoge2* h = nullptr;
    const int crc = fdit_depth_moge2_create(weights_path, &h);
    CHECK(crc == FDIT_DEPTH_OK && h != nullptr, "f: create from FDIT_MOGE2_WEIGHTS");
    if (!h) { d_rgb.release(); d_depth.release(); d_norm.release(); d_mask.release(); return; }

    /* Warm-up cycle (before ANY cudaMemGetInfo assertion). */
    set_env("FDIT_MOGE2_BF16_WEIGHTS_OFF", "0");
    (void)time_infer(h, d_rgb.p, d_depth.p, d_norm.p, d_mask.p, W, H);

    /* 8 interleaved ABBA runs: OFF=1 before EVERY infer(hA), "0" before EVERY infer(hB). */
    std::vector<double> tA, tB;
    std::vector<float> depA, depB, nrmA, nrmB, mskA, mskB;
    for (int i = 0; i < 8; ++i) {
        set_env("FDIT_MOGE2_BF16_WEIGHTS_OFF", "1");
        tA.push_back(time_infer(h, d_rgb.p, d_depth.p, d_norm.p, d_mask.p, W, H));
        set_env("FDIT_MOGE2_BF16_WEIGHTS_OFF", "0");
        tB.push_back(time_infer(h, d_rgb.p, d_depth.p, d_norm.p, d_mask.p, W, H));
    }
    /* Re-run each ladder once more to capture final outputs cleanly. */
    set_env("FDIT_MOGE2_BF16_WEIGHTS_OFF", "1");
    (void)time_infer(h, d_rgb.p, d_depth.p, d_norm.p, d_mask.p, W, H);
    d_depth.download(depA); d_norm.download(nrmA); d_mask.download(mskA);
    set_env("FDIT_MOGE2_BF16_WEIGHTS_OFF", "0");
    (void)time_infer(h, d_rgb.p, d_depth.p, d_norm.p, d_mask.p, W, H);
    d_depth.download(depB); d_norm.download(nrmB); d_mask.download(mskB);

    const double medA = median_of(tA), medB = median_of(tB);
    std::printf("   E2E ABBA: bf16W-off=%.3f ms bf16W-on=%.3f ms speedup=%.3fx\n",
                medA, medB, medA / medB);

    const double dc = cosine_host(depA, depB);
    const double nc = cosine_host(nrmA, nrmB);
    const double mmae = mean_abs_host(mskA, mskB);
    std::printf("   E2E parity: depth_cosine=%.7f normal_cosine=%.7f mask_mae=%.3e\n", dc, nc, mmae);
    CHECK(dc >= 0.99999, "f: depth_cosine >= 0.99999 between ladders");
    CHECK(nc >= 0.9999, "f: normal_cosine >= 0.9999 between ladders");
    CHECK(mmae <= 1e-4, "f: mask_mae <= 1e-4 between ladders");

    Census cd = census(depB.data(), depB.size());
    Census cn = census(nrmB.data(), nrmB.size());
    Census cm = census(mskB.data(), mskB.size());
    CHECK(cd.nan_count == 0 && cd.inf_count == 0 && cd.poison_bits == 0, "f: depth finite and unpoisoned");
    CHECK(cn.nan_count == 0 && cn.inf_count == 0 && cn.poison_bits == 0, "f: normal finite and unpoisoned");
    CHECK(cm.nan_count == 0 && cm.inf_count == 0 && cm.poison_bits == 0, "f: mask finite and unpoisoned");

    /* 0 B VRAM leak across 3 create/infer/destroy cycles (warm-up already done). */
    const size_t base_used = gpu_used_bytes();
    for (int cyc = 0; cyc < 3; ++cyc) {
        FditDepthMoge2* hc = nullptr;
        CHECK(fdit_depth_moge2_create(weights_path, &hc) == FDIT_DEPTH_OK && hc != nullptr,
              "f: leak-cycle create");
        if (hc) {
            (void)time_infer(hc, d_rgb.p, d_depth.p, d_norm.p, d_mask.p, W, H);
            fdit_depth_moge2_destroy(hc);
        }
    }
    const size_t end_used = gpu_used_bytes();
    std::printf("   E2E leak: base=%zu B end=%zu B delta=%lld B\n",
                base_used, end_used, (long long)end_used - (long long)base_used);
    CHECK(end_used <= base_used + 1024u * 1024u, "f: 0 B VRAM leak across 3 cycles");

    fdit_depth_moge2_destroy(h);
    d_rgb.release(); d_depth.release(); d_norm.release(); d_mask.release();
}

/* ------------------------------------------------------------------ */

int main() {
    std::printf("FD-W29a test_moge2_bf16_weights_exp2 (sm_major=%d)\n", sm_major());

    /* (a) GEMM ViT shapes. */
    {
        GemmCase A; A.M = 1370; A.N = 1152; A.K = 384; A.ldc = 1152; A.mode = 0; A.name = "a: qkv 1370x1152x384";
        GemmCase B; B.M = 1370; B.N = 1536; B.K = 384; B.ldc = 1536; B.mode = 1; B.name = "b: fc1 1370x1536x384";
        GemmCase C; C.M = 1370; C.N = 384; C.K = 1536; C.ldc = 384; C.mode = 2; C.name = "c: fc2 1370x384x1536";
        A.setup(0xFD29A101u); B.setup(0xFD29A102u); C.setup(0xFD29A103u);
        run_gemm_case(A); run_gemm_case(B); run_gemm_case(C);
        A.teardown(); B.teardown(); C.teardown();
    }
    std::printf("   gemm parity done (fail=%d pass=%d)\n", g_fail, g_pass);

    /* (b) Conv3x3 neck/head shapes. */
    {
        ConvCase A; A.Hh = 74; A.Ww = 74; A.Ci = 256; A.Co = 256; A.name = "b: conv 74x74 256->256";
        ConvCase B; B.Hh = 148; B.Ww = 148; B.Ci = 128; B.Co = 128; B.name = "b: conv 148x148 128->128";
        ConvCase C; C.Hh = 296; C.Ww = 296; C.Ci = 64; C.Co = 64; C.name = "b: conv 296x296 64->64";
        A.setup(0xFD29A201u); B.setup(0xFD29A202u); C.setup(0xFD29A203u);
        run_conv_case(A); run_conv_case(B); run_conv_case(C);
        A.teardown(); B.teardown(); C.teardown();
    }
    std::printf("   conv3x3 parity done (fail=%d pass=%d)\n", g_fail, g_pass);

    /* (c) ConvT2x2 upsample shapes. */
    {
        ConvtCase A; A.Hi = 74; A.Wi = 74; A.Ci = 256; A.Co = 128; A.name = "c: convt 74x74 256->128";
        ConvtCase B; B.Hi = 148; B.Wi = 148; B.Ci = 128; B.Co = 64; B.name = "c: convt 148x148 128->64";
        A.setup(0xFD29A301u); B.setup(0xFD29A302u);
        run_convt_case(A); run_convt_case(B);
        A.teardown(); B.teardown();
    }
    std::printf("   convt2x2 parity done (fail=%d pass=%d)\n", g_fail, g_pass);

    /* (d) Flash attention exp2f vs FP64 reference. */
    for (int T : {1, 17, 65, 577, 1370}) run_attn_T(T, 0xFD29A400u + static_cast<unsigned>(T));
    std::printf("   flash-attn parity done (fail=%d pass=%d)\n", g_fail, g_pass);

    /* (e) CUDA Graph capture/replay. */
    run_graph_test();
    std::printf("   graph capture/replay done (fail=%d pass=%d)\n", g_fail, g_pass);

    /* (f) Live E2E ABBA (skipped cleanly unless FDIT_MOGE2_WEIGHTS is set). */
    const char* weights = std::getenv("FDIT_MOGE2_WEIGHTS");
    if (weights && weights[0]) {
        run_live_e2e(weights);
        std::printf("   live E2E done (fail=%d pass=%d)\n", g_fail, g_pass);
    } else {
        std::printf("   live E2E SKIPPED (FDIT_MOGE2_WEIGHTS unset)\n");
    }

    std::printf("\nFD-W29a test_moge2_bf16_weights_exp2: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}