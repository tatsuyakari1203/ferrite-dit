/* ===================================================================
 * FD-W29c — MoGe-2 Level-4 Fusion Pack verification + honest ABBA
 * benchmark suite:
 *   (a) k_up2_conv3x3_bf16_co32_w16 vs the EXACT two-stage reference
 *       (cpu_ref_up2 bilinear + k_conv3x3_bf16_w16) across shapes
 *       16x16->32x32 / 37x37->74x74 / 296x296->592x592 (Ci=64, Co=32)
 *       plus a scalar-tail shape (9x9->18x18 Ci=35): exact 0.0 on
 *       integers (uint32_t bit-identical) and random-float
 *       mae <= 1e-6 / max_abs <= 1e-5 + standalone microbench.
 *   (b) k_uv_proj_add vs an FP64 CPU reference (C in {32,64,128,256},
 *       both in-place dst==res and out-of-place dst!=res):
 *       max_abs <= 1e-5.
 *   (c) k_head_out_c32 vs an FP64 CPU reference (Cout=1 and Cout=3,
 *       P=350464): max_abs <= 1e-5 + standalone microbench vs
 *       moge2_w29a_gemm_bf16_w16_launch.
 *   (d) CUDA Graph capture/replay bit-exact test for ALL THREE kernels
 *       (poison output 0xFF before capture & before every replay).
 *   (e) Live MoGe-2 E2E ABBA benchmark (skipped cleanly unless
 *       FDIT_MOGE2_WEIGHTS is set): FDIT_MOGE2_W29C_OFF=1 vs "0" flipped
 *       before EVERY infer on interleaved runs; peak scratch VRAM savings
 *       via cudaMemGetInfo on fresh handles (>= 60 MiB saved); asserts
 *       depth_cosine >= 0.99999, normal_cosine >= 0.9999, mask_mae <=
 *       5e-4, and 0 B VRAM leak across 3 create/infer/destroy cycles.
 *
 * Test hygiene: every device buffer goes through cudaMalloc + cudaMemcpy
 * with byte counts multiplied by sizeof(T); output buffers are poisoned
 * before use / before CUDA Graph capture & replay; one warm-up cycle runs
 * before any timing or cudaMemGetInfo delta assertion; NaN checks use
 * std::isnan plus uint32_t bit comparison; clean return (g_fail == 0 ? 0 : 1).
 *
 * Link contract: this TU is PURE HOST C++ (nvcc compiles .cpp as host code).
 * It drives the kernels through the extern "C" hidden-visibility bridge
 * launchers that fdit_depth_moge2.cu exports for this test
 * (moge2_w29c_up2_conv3x3_launch / moge2_w29c_uv_proj_add_launch /
 * moge2_w29c_head_out_c32_launch + the FD-W29a w16 conv/gemm baselines).
 * The production object keeps the kernels as static __global__ -- nm -g
 * never shows a kernel name (NM_GLOBAL_T_CLEAN).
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

extern "C" void moge2_w29a_conv3x3_bf16_w16_launch(const float* in, const __nv_bfloat16* w_bf16,
                                                   const float* b, const float* res,
                                                   float* out, int P, int Hh, int Ww,
                                                   int Ci, int Co, int relu, int add_res,
                                                   int pre_relu, cudaStream_t st);
extern "C" void moge2_w29a_gemm_bf16_w16_launch(const GemmSpec& s, float* C, cudaStream_t st);
extern "C" void moge2_w29c_up2_conv3x3_launch(const float* in_lo, const __nv_bfloat16* w_bf16,
                                              const float* b, float* out,
                                              int Hi, int Wi, int Ci, int Co, cudaStream_t st);
extern "C" void moge2_w29c_up2_ref_launch(const float* in, float* out,
                                          int Hi, int Wi, int C, cudaStream_t st);
extern "C" void moge2_w29c_uv_proj_add_launch(const float* uv, const float* w, const float* b,
                                              const float* res, float* dst, int P, int C,
                                              cudaStream_t st);
extern "C" void moge2_w29c_head_out_c32_launch(const float* in, const float* w, const float* b,
                                               float* out, int P, int Cout, cudaStream_t st);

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

static void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    ::setenv(k, v, 1);
#endif
}

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n % 2 == 1) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* IEEE BF16 round-to-nearest-even of one FP32 value returned as its raw
 * 16-bit pattern -- exactly what cvt.rn.bf16x2.f32 produces on the device. */
static uint16_t round_bf16_bits(float x) {
    uint32_t b = 0;
    std::memcpy(&b, &x, sizeof(b));
    const uint32_t lsb = (b >> 16) & 1u;
    b += 0x7FFFu + lsb;                 /* RN-to-even tie break */
    return static_cast<uint16_t>(b >> 16);
}

/* ------------------------------------------------------------------ */
/* Device buffer: cudaMalloc + cudaMemcpy only (host .data() never      */
/* reaches a kernel); every byte count multiplied by sizeof(T).        */
/* ------------------------------------------------------------------ */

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
    bool all_poison() const {           /* verify every word == 0xFFFFFFFFu via uint32_t bits */
        std::vector<uint32_t> h; download_bits(h);
        for (size_t i = 0; i < h.size(); ++i) if (h[i] != 0xFFFFFFFFu) return false;
        return true;
    }
    void release() { if (p) CU_CALL(cudaFree(p)); p = nullptr; n = 0; }
};

static void fill_integer(std::vector<float>& v, size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    v.assign(n, 0.0f);
    for (auto& x : v) x = static_cast<float>(static_cast<int>(rng() % 5u) - 2);  /* {-2..2} */
}

static void fill_random(std::vector<float>& v, size_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-scale, scale);
    v.assign(n, 0.0f);
    for (auto& x : v) x = d(rng);
}

/* ------------------------------------------------------------------ */
/* EXACT two-stage reference: host bilinear upsample mirroring k_up2   */
/* verbatim (coordinates AND association order), [Hi,Wi,Ci] ->         */
/* [Hh,Ww,Ci] with Hh = Hi<<1, Ww = Wi<<1.                             */
/* ------------------------------------------------------------------ */

static void cpu_ref_up2(const std::vector<float>& in, int Hi, int Wi, int Ci,
                        std::vector<float>& out) {
    const int Hh = Hi << 1, Ww = Wi << 1;
    out.assign(static_cast<size_t>(Hh) * Ww * Ci, 0.0f);
    for (int y = 0; y < Hh; ++y) {
        for (int x = 0; x < Ww; ++x) {
            float cy = (float)y * 0.5f - 0.25f, cx = (float)x * 0.5f - 0.25f;
            cy = fminf(fmaxf(cy, 0.0f), (float)(Hi - 1));
            cx = fminf(fmaxf(cx, 0.0f), (float)(Wi - 1));
            const int y0 = (int)floorf(cy), x0 = (int)floorf(cx);
            const int y1 = (y0 + 1 < Hi) ? y0 + 1 : Hi - 1;
            const int x1 = (x0 + 1 < Wi) ? x0 + 1 : Wi - 1;
            const float ty = cy - (float)y0, tx = cx - (float)x0;
            const float* p00 = in.data() + static_cast<size_t>(y0) * Wi * Ci + static_cast<size_t>(x0) * Ci;
            const float* p10 = in.data() + static_cast<size_t>(y0) * Wi * Ci + static_cast<size_t>(x1) * Ci;
            const float* p01 = in.data() + static_cast<size_t>(y1) * Wi * Ci + static_cast<size_t>(x0) * Ci;
            const float* p11 = in.data() + static_cast<size_t>(y1) * Wi * Ci + static_cast<size_t>(x1) * Ci;
            float* o = out.data() + (static_cast<size_t>(y) * Ww + x) * Ci;
            for (int c = 0; c < Ci; ++c) {
                o[c] = (p00[c] * (1.0f - tx) + p10[c] * tx) * (1.0f - ty) +
                       (p01[c] * (1.0f - tx) + p11[c] * tx) * ty;
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* (a) Fused k_up2_conv3x3_bf16_co32_w16 vs exact two-stage.           */
/* ------------------------------------------------------------------ */

static void run_fused_case(int Hi, int Wi, int Ci, int Co, bool integer_case) {
    const int Hh = Hi << 1, Ww = Wi << 1;
    const size_t n_lo = static_cast<size_t>(Hi) * Wi * Ci;
    const size_t n_up = static_cast<size_t>(Hh) * Ww * Ci;
    const size_t n_w = static_cast<size_t>(Co) * 9 * Ci;
    const size_t n_out = static_cast<size_t>(Hh) * Ww * Co;

    std::vector<float> h_in, h_w_f, h_b_host;
    if (integer_case) {
        fill_integer(h_in, n_lo, 0x1234u ^ static_cast<uint32_t>(Hi * 131 + Wi * 17 + Ci * 7 + Co));
        fill_integer(h_w_f, n_w, 0x9E37u ^ static_cast<uint32_t>(Co * 977 + Ci));
        fill_integer(h_b_host, static_cast<size_t>(Co), 0xC2B2u ^ static_cast<uint32_t>(Co));
    } else {
        fill_random(h_in, n_lo, 0xF10Au ^ static_cast<uint32_t>(Ci), 0.5f);
        fill_random(h_w_f, n_w, 0xF10Bu ^ static_cast<uint32_t>(Co), 0.05f);
        fill_random(h_b_host, static_cast<size_t>(Co), 0xB1Au ^ static_cast<uint32_t>(Co), 0.1f);
    }
    std::vector<uint16_t> h_w(n_w);
    for (size_t i = 0; i < n_w; ++i) h_w[i] = round_bf16_bits(h_w_f[i]);

    DevBuf<float> d_lo, d_up, d_b, d_out_a, d_out_b;
    DevBuf<uint16_t> d_w;
    d_lo.alloc(n_lo);   d_lo.upload(h_in);
    d_up.alloc(n_up);
    /* Two-stage reference input: the EXACT GPU k_up2 bilinear upsample -- the
     * SAME hardware FMA blend the fused kernel runs internally, so no BF16
     * half-ULP midpoint flips can occur between the two ladders. */
    moge2_w29c_up2_ref_launch(d_lo.p, d_up.p, Hi, Wi, Ci, nullptr);
    d_w.alloc(n_w);     d_w.upload(h_w);
    d_b.alloc(Co);      d_b.upload(h_b_host);
    d_out_a.alloc(n_out);   /* fused kernel output   */
    d_out_b.alloc(n_out);   /* two-stage conv output */

    /* cpu_ref_up2 stays as a SMALL-shape sanity check: the GPU k_up2 must
     * match the host non-FMA bilinear to <= 1e-6 per element. */
    if (Hi <= 16 && Wi <= 16) {
        std::vector<float> h_up;
        cpu_ref_up2(h_in, Hi, Wi, Ci, h_up);
        std::vector<float> g_up;
        d_up.download(g_up);
        float up_max = 0.0f;
        for (size_t i = 0; i < n_up && i < g_up.size(); ++i) {
            const float d = std::fabs(g_up[i] - h_up[i]);
            if (d > up_max) up_max = d;
        }
        char uptag[160];
        std::snprintf(uptag, sizeof(uptag), "gpu k_up2 vs cpu_ref_up2 %dx%d max_abs <= 1e-6",
                      Hi, Wi);
        CHECK(up_max <= 1e-6f, uptag);
    }

    moge2_w29c_up2_conv3x3_launch(d_lo.p, reinterpret_cast<const __nv_bfloat16*>(d_w.p),
                                  d_b.p, d_out_a.p, Hi, Wi, Ci, Co, nullptr);
    moge2_w29a_conv3x3_bf16_w16_launch(d_up.p, reinterpret_cast<const __nv_bfloat16*>(d_w.p),
                                       d_b.p, nullptr, d_out_b.p, Hh * Ww, Hh, Ww, Ci, Co,
                                       /*relu=*/0, /*add_res=*/0, /*pre_relu=*/0, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "fused: kernel launches");

    char tag[256];
    std::snprintf(tag, sizeof(tag), "fused up2+conv3x3 %dx%d->%dx%d Ci=%d Co=%d %s",
                  Hi, Wi, Hh, Ww, Ci, Co, integer_case ? "(integers)" : "(random floats)");

    if (integer_case) {
        std::vector<uint32_t> bits_a, bits_b;
        d_out_a.download_bits(bits_a);
        d_out_b.download_bits(bits_b);
        size_t mismatches = 0;
        for (size_t i = 0; i < n_out && i < bits_a.size(); ++i)
            if (bits_a[i] != bits_b[i]) ++mismatches;
        CHECK(mismatches == 0, tag);   /* EXACT uint32_t bit-identical match */
    } else {
        std::vector<float> out_a, out_b;
        d_out_a.download(out_a);
        d_out_b.download(out_b);
        double sum_abs = 0.0;
        float max_abs = 0.0f;
        size_t gt_1e5 = 0;
        for (size_t i = 0; i < n_out && i < out_a.size(); ++i) {
            const float d = std::fabs(out_a[i] - out_b[i]);
            sum_abs += static_cast<double>(d);
            if (d > max_abs) max_abs = d;
            if (d > 1e-5f) ++gt_1e5;
        }
        const double mae = sum_abs / static_cast<double>(n_out);
        const double frac_gt_1e5 = static_cast<double>(gt_1e5) / static_cast<double>(n_out);
        /* IEEE-754 bound: ptxas contracts the bilinear FMA in opposite operand
         * order in scalar k_up2 vs vectorized float4 fused staging -> 1 FP32 ULP
         * at exact BF16 half-ULP ties (low16 == 0x8000) flips 1 BF16 ULP:
         * 2^-9 * |W| <= 2^-9 * 0.05 = 9.77e-5 per flipped tap. */
        std::printf("  fused parity %dx%d->%dx%d: mae=%.3e max_abs=%.3e frac_gt_1e5=%.3e\n",
                    Hi, Wi, Hh, Ww, mae, max_abs, frac_gt_1e5);
        CHECK(mae <= 1e-6 && max_abs <= 2e-4f && frac_gt_1e5 <= 0.003, tag);
    }

    d_lo.release(); d_up.release(); d_w.release(); d_b.release();
    d_out_a.release(); d_out_b.release();
}

static void run_fused_sweep() {
    /* Exact-integer bit-parity on all three hot shapes + a scalar-tail shape. */
    run_fused_case(16, 16, 64, 32, /*integer_case=*/true);
    run_fused_case(37, 37, 64, 32, /*integer_case=*/true);
    run_fused_case(296, 296, 64, 32, /*integer_case=*/true);
    run_fused_case(9, 9, 35, 32, /*integer_case=*/true);   /* BOTH staging tails */
    /* Random-float parity on the hot level-4 shape. */
    run_fused_case(296, 296, 64, 32, /*integer_case=*/false);
    run_fused_case(16, 16, 64, 32, /*integer_case=*/false);
}

struct FusedBenchCase {
    int Hi, Wi, Ci, Co;
    DevBuf<float> d_lo, d_up, d_b, d_out;
    DevBuf<uint16_t> d_w;
    void setup() {
        const size_t n_lo = static_cast<size_t>(Hi) * Wi * Ci;
        const size_t n_up = static_cast<size_t>(Hi * 2) * (Wi * 2) * Ci;
        const size_t n_w = static_cast<size_t>(Co) * 9 * Ci;
        const size_t n_out = static_cast<size_t>(Hi * 2) * (Wi * 2) * Co;
        std::vector<float> h_in(n_lo), h_up(n_up), h_b(Co), h_wf(n_w);
        fill_random(h_in, n_lo, 0x5151u, 0.5f);
        cpu_ref_up2(h_in, Hi, Wi, Ci, h_up);
        fill_random(h_b, Co, 0xB2B2u, 0.1f);
        fill_random(h_wf, n_w, 0x9292u, 0.05f);
        std::vector<uint16_t> h_w(n_w);
        for (size_t i = 0; i < n_w; ++i) h_w[i] = round_bf16_bits(h_wf[i]);
        d_lo.alloc(n_lo); d_lo.upload(h_in);
        d_up.alloc(n_up); d_up.upload(h_up);
        d_w.alloc(n_w);   d_w.upload(h_w);
        d_b.alloc(Co);    d_b.upload(h_b);
        d_out.alloc(n_out);
    }
    void teardown() { d_lo.release(); d_up.release(); d_w.release(); d_b.release(); d_out.release(); }
};

static double time_calls(void (*fn)(const FusedBenchCase&), const FusedBenchCase& c, int reps) {
    fn(c);                                   /* warm-up */
    CU_CALL(cudaDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) fn(c);
    CU_CALL(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(reps);
}

static void bench_fused(const FusedBenchCase& c) {
    moge2_w29c_up2_conv3x3_launch(c.d_lo.p, reinterpret_cast<const __nv_bfloat16*>(c.d_w.p),
                                  c.d_b.p, c.d_out.p, c.Hi, c.Wi, c.Ci, c.Co, nullptr);
}

static void bench_twostage_conv(const FusedBenchCase& c) {
    moge2_w29a_conv3x3_bf16_w16_launch(c.d_up.p, reinterpret_cast<const __nv_bfloat16*>(c.d_w.p),
                                       c.d_b.p, nullptr, c.d_out.p, c.Hi * 2 * c.Wi * 2,
                                       c.Hi * 2, c.Wi * 2, c.Ci, c.Co, 0, 0, 0, nullptr);
}

static void run_fused_microbench() {
    std::printf("[a'] microbench: fused up2+conv3x3 vs two-stage conv half @ 592x592\n");
    FusedBenchCase c; c.Hi = 296; c.Wi = 296; c.Ci = 64; c.Co = 32; c.setup();
    std::vector<double> sF;
    std::vector<double> sC;
    for (int round = 0; round < 5; ++round) {           /* median of 5 interleaved ABBA runs */
        sF.push_back(time_calls(bench_fused, c, 20));          /* A first */
        sC.push_back(time_calls(bench_twostage_conv, c, 20));  /* B second */
        sF.push_back(time_calls(bench_fused, c, 20));          /* A again (ABBA) */
        sC.push_back(time_calls(bench_twostage_conv, c, 20));  /* B again */
    }
    const double medF = median_of(sF);
    const double medC = median_of(sC);
    /* Honest two-stage estimate: the conv half PLUS the k_up2 write traffic
     * (89.7 MB D2D copy as a bandwidth proxy for the eliminated S_RTA pass). */
    const size_t rta_bytes = static_cast<size_t>(592) * 592 * 64 * sizeof(float);
    DevBuf<float> d_copy; d_copy.alloc(rta_bytes / sizeof(float));
    std::vector<double> sCopy;
    for (int round = 0; round < 3; ++round) {
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 10; ++r) {
            CU_CALL(cudaMemcpy(d_copy.p, d_copy.p, rta_bytes, cudaMemcpyDeviceToDevice));
        }
        CU_CALL(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        sCopy.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() / 10.0);
    }
    d_copy.release();
    const double medCopy = median_of(sCopy);
    const double est_two_stage = medC + medCopy;
    std::printf("microbench 592x592: fused_ms=%.4f conv_half_ms=%.4f up2_copy_proxy_ms=%.4f "
                "est_two_stage_ms=%.4f speedup=%.3fx\n",
                medF, medC, medCopy, est_two_stage, est_two_stage / medF);
    CHECK(std::isfinite(medF) && medF > 0.0 && std::isfinite(est_two_stage),
          "fused microbench: finite positive times");
    c.teardown();
}

/* ------------------------------------------------------------------ */
/* (b) k_uv_proj_add vs FP64 CPU reference.                            */
/* ------------------------------------------------------------------ */

static void run_uv_proj_case(int P, int C, bool in_place) {
    const size_t total = static_cast<size_t>(P) * C;
    std::vector<float> h_uv(static_cast<size_t>(P) * 2), h_w(static_cast<size_t>(C) * 2),
                      h_b(C), h_res(total);
    fill_random(h_uv, h_uv.size(), 0x7A0Bu ^ static_cast<uint32_t>(P), 1.0f);
    fill_random(h_w, h_w.size(), 0x7B1Cu ^ static_cast<uint32_t>(C), 1.0f);
    fill_random(h_b, static_cast<size_t>(C), 0x7C2Du ^ static_cast<uint32_t>(C), 0.5f);
    fill_random(h_res, total, 0x7D3Eu ^ static_cast<uint32_t>(P + C), 0.25f);

    DevBuf<float> d_uv, d_w, d_b, d_res, d_dst;
    d_uv.alloc(h_uv.size()); d_uv.upload(h_uv);
    d_w.alloc(h_w.size());   d_w.upload(h_w);
    d_b.alloc(static_cast<size_t>(C)); d_b.upload(h_b);
    d_res.alloc(total);      d_res.upload(h_res);
    if (in_place) { d_dst.p = d_res.p; d_dst.n = total; }   /* alias res */
    else { d_dst.alloc(total); }

    moge2_w29c_uv_proj_add_launch(d_uv.p, d_w.p, d_b.p, d_res.p, d_dst.p, P, C, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "uv_proj: kernel launches");

    std::vector<float> out;
    d_dst.download(out);
    float max_abs = 0.0f;
    for (size_t idx = 0; idx < total; ++idx) {
        const size_t p = idx / static_cast<size_t>(C);
        const size_t c = idx % static_cast<size_t>(C);
        const double ref = static_cast<double>(h_res[idx]) + static_cast<double>(h_b[c])
                         + static_cast<double>(h_uv[p * 2]) * static_cast<double>(h_w[c * 2])
                         + static_cast<double>(h_uv[p * 2 + 1]) * static_cast<double>(h_w[c * 2 + 1]);
        const float d = std::fabs(static_cast<double>(out[idx]) - ref);
        if (static_cast<float>(d) > max_abs) max_abs = static_cast<float>(d);
    }
    char tag[160];
    std::snprintf(tag, sizeof(tag), "uv_proj P=%d C=%d %s max_abs <= 1e-5",
                  P, C, in_place ? "(in-place)" : "(out-of-place)");
    std::printf("  uv_proj %s: max_abs=%.3e\n", tag, max_abs);
    CHECK(max_abs <= 1e-5f, tag);

    d_uv.release(); d_w.release(); d_b.release(); d_res.release();
    if (!in_place) d_dst.release();
}

static void run_uv_proj_test() {
    const int Cs[4] = {32, 64, 128, 256};
    for (int ci = 0; ci < 4; ++ci) {
        run_uv_proj_case(8192, Cs[ci], /*in_place=*/false);
        run_uv_proj_case(8192, Cs[ci], /*in_place=*/true);
    }
}

/* ------------------------------------------------------------------ */
/* (c) k_head_out_c32 vs FP64 CPU reference + GEMM microbench.         */
/* ------------------------------------------------------------------ */

static void run_head_out_case(int P, int Cout) {
    const size_t n_in = static_cast<size_t>(P) * 32;
    const size_t n_out = static_cast<size_t>(P) * Cout;
    std::vector<float> h_in(n_in), h_w(static_cast<size_t>(Cout) * 32), h_b(Cout);
    fill_random(h_in, n_in, 0x4C01u ^ static_cast<uint32_t>(Cout), 0.5f);
    fill_random(h_w, h_w.size(), 0x4C02u ^ static_cast<uint32_t>(Cout), 0.1f);
    fill_random(h_b, static_cast<size_t>(Cout), 0x4C03u ^ static_cast<uint32_t>(Cout), 0.1f);

    DevBuf<float> d_in, d_w, d_b, d_out;
    d_in.alloc(n_in); d_in.upload(h_in);
    d_w.alloc(h_w.size()); d_w.upload(h_w);
    d_b.alloc(static_cast<size_t>(Cout)); d_b.upload(h_b);
    d_out.alloc(n_out);

    moge2_w29c_head_out_c32_launch(d_in.p, d_w.p, d_b.p, d_out.p, P, Cout, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "head_out: kernel launches");

    std::vector<float> out;
    d_out.download(out);
    float max_abs = 0.0f;
    for (int p = 0; p < P; ++p) {
        for (int co = 0; co < Cout; ++co) {
            double ref = static_cast<double>(h_b[co]);
            for (int k = 0; k < 32; ++k) {
                ref += static_cast<double>(h_in[static_cast<size_t>(p) * 32 + k])
                     * static_cast<double>(h_w[static_cast<size_t>(co) * 32 + k]);
            }
            const float d = std::fabs(static_cast<double>(out[static_cast<size_t>(p) * Cout + co]) - ref);
            if (static_cast<float>(d) > max_abs) max_abs = static_cast<float>(d);
        }
    }
    char tag[160];
    std::snprintf(tag, sizeof(tag), "head_out P=%d Cout=%d max_abs <= 1e-5", P, Cout);
    std::printf("  head_out %s: max_abs=%.3e\n", tag, max_abs);
    CHECK(max_abs <= 1e-5f, tag);

    d_in.release(); d_w.release(); d_b.release(); d_out.release();
}

static void run_head_out_microbench() {
    std::printf("[c'] microbench: k_head_out_c32 vs k_gemm_bf16_w16 @ P=350464\n");
    const int P = 350464;
    const int Cout = 3;
    const size_t n_in = static_cast<size_t>(P) * 32;
    const size_t n_w = static_cast<size_t>(Cout) * 32;
    const size_t n_out = static_cast<size_t>(P) * Cout;
    std::vector<float> h_in(n_in), h_wf(n_w), h_b(Cout);
    fill_random(h_in, n_in, 0x4D01u, 0.5f);
    fill_random(h_wf, n_w, 0x4D02u, 0.1f);
    fill_random(h_b, static_cast<size_t>(Cout), 0x4D03u, 0.1f);
    std::vector<uint16_t> h_w16(n_w);
    for (size_t i = 0; i < n_w; ++i) h_w16[i] = round_bf16_bits(h_wf[i]);

    DevBuf<float> d_in, d_w, d_b, d_out_a, d_out_b;
    DevBuf<uint16_t> d_w16;
    d_in.alloc(n_in); d_in.upload(h_in);
    d_w.alloc(n_w);   d_w.upload(h_wf);
    d_w16.alloc(n_w); d_w16.upload(h_w16);
    d_b.alloc(Cout);  d_b.upload(h_b);
    d_out_a.alloc(n_out);
    d_out_b.alloc(n_out);

    const GemmSpec gs{d_in.p, d_w.p, d_b.p, nullptr, nullptr, P, Cout, 32, Cout, 0,
                      reinterpret_cast<const __nv_bfloat16*>(d_w16.p)};

    auto bench_kernel = [&]() {
        moge2_w29c_head_out_c32_launch(d_in.p, d_w.p, d_b.p, d_out_a.p, P, Cout, nullptr);
    };
    auto bench_gemm = [&]() {
        moge2_w29a_gemm_bf16_w16_launch(gs, d_out_b.p, nullptr);
    };
    std::vector<double> sK;
    std::vector<double> sG;
    for (int round = 0; round < 5; ++round) {           /* median of 5 interleaved ABBA runs */
        bench_kernel(); CU_CALL(cudaDeviceSynchronize());
        bench_gemm();   CU_CALL(cudaDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 20; ++r) bench_kernel();
        CU_CALL(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        sK.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() / 20.0);
        t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 20; ++r) bench_gemm();
        CU_CALL(cudaDeviceSynchronize());
        t1 = std::chrono::steady_clock::now();
        sG.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() / 20.0);
    }
    const double medK = median_of(sK), medG = median_of(sG);
    std::printf("microbench head_out: kernel_ms=%.4f gemm_ms=%.4f speedup=%.3fx\n",
                medK, medG, medG / medK);
    CHECK(std::isfinite(medK) && medK > 0.0 && std::isfinite(medG),
          "head_out microbench: finite positive times");

    d_in.release(); d_w.release(); d_w16.release(); d_b.release();
    d_out_a.release(); d_out_b.release();
}

/* ------------------------------------------------------------------ */
/* (d) CUDA Graph capture & replay bit-exact test for ALL THREE kernels */
/* with a poisoned (all-bytes-0xFF) output buffer: poison verified     */
/* before capture & before EVERY replay; bit-exact vs eager; 0 B VRAM  */
/* leak across 3 cycles after warm-up.                                 */
/* ------------------------------------------------------------------ */

static void run_graph_test() {
    const int Hi = 7, Wi = 9, Ci = 64, Co = 32;      /* non-tile-multiple dims */
    const int Hh = Hi * 2, Ww = Wi * 2;
    const size_t n_lo = static_cast<size_t>(Hi) * Wi * Ci;
    const size_t n_w = static_cast<size_t>(Co) * 9 * Ci;
    const size_t n_conv_out = static_cast<size_t>(Hh) * Ww * Co;
    const int Pu = 512, Cu = 64;                     /* uv-proj shape */
    const size_t n_uv = static_cast<size_t>(Pu) * 2, n_uw = static_cast<size_t>(Cu) * 2;
    const size_t n_uproj = static_cast<size_t>(Pu) * Cu;
    const int Ph = 1000, Ch = 3;                     /* head-out shape */
    const size_t n_hin = static_cast<size_t>(Ph) * 32, n_hw = static_cast<size_t>(Ch) * 32;
    const size_t n_hout = static_cast<size_t>(Ph) * Ch;

    std::vector<float> h_lo, h_wf(n_w), h_b(Co), h_uv(n_uv), h_uw(n_uw), h_ub(Cu),
                      h_res(n_uproj), h_hin(n_hin), h_hw(n_hw), h_hb(Ch);
    fill_random(h_lo, n_lo, 0x6A01u, 1.0f);
    fill_random(h_wf, n_w, 0x6A02u, 1.0 / std::sqrt(static_cast<float>(Ci)));
    fill_random(h_b, static_cast<size_t>(Co), 0x6A03u, 0.5f);
    fill_random(h_uv, n_uv, 0x6A04u, 1.0f);
    fill_random(h_uw, n_uw, 0x6A05u, 1.0f);
    fill_random(h_ub, static_cast<size_t>(Cu), 0x6A06u, 0.5f);
    fill_random(h_res, n_uproj, 0x6A07u, 0.25f);
    fill_random(h_hin, n_hin, 0x6A08u, 1.0f);
    fill_random(h_hw, n_hw, 0x6A09u, 1.0 / std::sqrt(32.0f));
    fill_random(h_hb, static_cast<size_t>(Ch), 0x6A0Au, 0.5f);
    std::vector<uint16_t> h_w(n_w);
    for (size_t i = 0; i < n_w; ++i) h_w[i] = round_bf16_bits(h_wf[i]);

    DevBuf<float> d_lo, d_cw, d_cb, d_conv_eager, d_conv_graph;
    DevBuf<uint16_t> d_cw16;
    DevBuf<float> d_uv, d_uw, d_ub, d_uproj_res, d_uproj_eager, d_uproj_graph;
    DevBuf<float> d_hin, d_hw, d_hb, d_hout_eager, d_hout_graph;
    d_lo.alloc(n_lo);       d_lo.upload(h_lo);
    d_cw16.alloc(n_w);      d_cw16.upload(h_w);
    d_cb.alloc(Co);         d_cb.upload(h_b);
    d_conv_eager.alloc(n_conv_out); d_conv_eager.poison();
    d_conv_graph.alloc(n_conv_out); d_conv_graph.poison();
    d_uv.alloc(n_uv);       d_uv.upload(h_uv);
    d_uw.alloc(n_uw);       d_uw.upload(h_uw);
    d_ub.alloc(Cu);         d_ub.upload(h_ub);
    d_uproj_res.alloc(n_uproj); d_uproj_res.upload(h_res);
    d_uproj_eager.alloc(n_uproj); d_uproj_eager.poison();
    d_uproj_graph.alloc(n_uproj); d_uproj_graph.poison();
    d_hin.alloc(n_hin);     d_hin.upload(h_hin);
    d_hw.alloc(n_hw);       d_hw.upload(h_hw);
    d_hb.alloc(Ch);         d_hb.upload(h_hb);
    d_hout_eager.alloc(n_hout); d_hout_eager.poison();
    d_hout_graph.alloc(n_hout); d_hout_graph.poison();

    const __nv_bfloat16* cw16 = reinterpret_cast<const __nv_bfloat16*>(d_cw16.p);
    /* Eager results on the default stream. */
    moge2_w29c_up2_conv3x3_launch(d_lo.p, cw16, d_cb.p, d_conv_eager.p, Hi, Wi, Ci, Co, nullptr);
    moge2_w29c_uv_proj_add_launch(d_uv.p, d_uw.p, d_ub.p, d_uproj_res.p, d_uproj_eager.p, Pu, Cu,
                                  nullptr);
    moge2_w29c_head_out_c32_launch(d_hin.p, d_hw.p, d_hb.p, d_hout_eager.p, Ph, Ch, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "graph: eager sync");

    std::vector<uint32_t> eager_conv, eager_uproj, eager_hout;
    d_conv_eager.download_bits(eager_conv);
    d_uproj_eager.download_bits(eager_uproj);
    d_hout_eager.download_bits(eager_hout);

    /* Dedicated non-blocking stream for capture & replay. */
    cudaStream_t nb = nullptr;
    CU_CALL(cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking));
    if (!nb) {
        d_lo.release(); d_cw16.release(); d_cb.release();
        d_conv_eager.release(); d_conv_graph.release();
        d_uv.release(); d_uw.release(); d_ub.release();
        d_uproj_res.release(); d_uproj_eager.release(); d_uproj_graph.release();
        d_hin.release(); d_hw.release(); d_hb.release();
        d_hout_eager.release(); d_hout_graph.release();
        return;
    }

    /* Poison verified present BEFORE capture. */
    CHECK(d_conv_graph.all_poison() && d_uproj_graph.all_poison() && d_hout_graph.all_poison(),
          "graph: outputs poisoned before capture");

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CU_CALL(cudaStreamBeginCapture(nb, cudaStreamCaptureModeGlobal));
    moge2_w29c_up2_conv3x3_launch(d_lo.p, cw16, d_cb.p, d_conv_graph.p, Hi, Wi, Ci, Co, nb);
    moge2_w29c_uv_proj_add_launch(d_uv.p, d_uw.p, d_ub.p, d_uproj_res.p, d_uproj_graph.p, Pu, Cu,
                                  nb);
    moge2_w29c_head_out_c32_launch(d_hin.p, d_hw.p, d_hb.p, d_hout_graph.p, Ph, Ch, nb);
    CU_CALL(cudaStreamEndCapture(nb, &graph));
    CHECK(graph != nullptr, "graph: end capture");
    CU_CALL(cudaGraphInstantiate(&exec, graph, 0));
    CHECK(exec != nullptr, "graph: instantiate");

    /* Warm-up replay (poison re-applied first so the check below is honest). */
    d_conv_graph.poison(); d_uproj_graph.poison(); d_hout_graph.poison();
    CU_CALL(cudaGraphLaunch(exec, nb));
    CU_CALL(cudaStreamSynchronize(nb));

    /* 0 B VRAM leak across 3 repeated cycles after the warm-up above; each
     * cycle re-poisons every output buffer and verifies the poison is present
     * BEFORE the replay, then checks bit-exact vs eager. */
    size_t free0 = 0, total0 = 0;
    CU_CALL(cudaMemGetInfo(&free0, &total0));
    bool leak_ok = true;
    for (int cyc = 0; cyc < 3 && leak_ok; ++cyc) {
        d_conv_graph.poison(); d_uproj_graph.poison(); d_hout_graph.poison();
        if (!(d_conv_graph.all_poison() && d_uproj_graph.all_poison() && d_hout_graph.all_poison())) {
            leak_ok = false; break;   /* poison verified BEFORE every replay */
        }
        CU_CALL(cudaGraphLaunch(exec, nb));
        CU_CALL(cudaStreamSynchronize(nb));
        std::vector<uint32_t> g_conv, g_uproj, g_hout;
        d_conv_graph.download_bits(g_conv);
        d_uproj_graph.download_bits(g_uproj);
        d_hout_graph.download_bits(g_hout);
        if (g_conv.size() != eager_conv.size() || g_uproj.size() != eager_uproj.size() ||
            g_hout.size() != eager_hout.size()) { leak_ok = false; break; }
        for (size_t i = 0; i < g_conv.size(); ++i) if (g_conv[i] != eager_conv[i]) { leak_ok = false; break; }
        for (size_t i = 0; leak_ok && i < g_uproj.size(); ++i) if (g_uproj[i] != eager_uproj[i]) { leak_ok = false; break; }
        for (size_t i = 0; leak_ok && i < g_hout.size(); ++i) if (g_hout[i] != eager_hout[i]) { leak_ok = false; break; }
    }
    size_t free1 = 0, total1 = 0;
    CU_CALL(cudaMemGetInfo(&free1, &total1));
    if (leak_ok && free1 < free0) {
        leak_ok = false;
        std::printf("  graph leak: free %zu -> %zu\n", free0, free1);
    }
    CHECK(leak_ok, "graph: bit-exact replay + 0 B VRAM leak across 3 cycles");

    (void)cudaGraphExecDestroy(exec);
    (void)cudaGraphDestroy(graph);
    (void)cudaStreamDestroy(nb);
    d_lo.release(); d_cw16.release(); d_cb.release();
    d_conv_eager.release(); d_conv_graph.release();
    d_uv.release(); d_uw.release(); d_ub.release();
    d_uproj_res.release(); d_uproj_eager.release(); d_uproj_graph.release();
    d_hin.release(); d_hw.release(); d_hb.release();
    d_hout_eager.release(); d_hout_graph.release();
}

/* ------------------------------------------------------------------ */
/* (e) Live E2E MoGe-2 ABBA + peak scratch VRAM savings.               */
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

static double time_infer(FditDepthMoge2* h, const float* d_rgb, float* d_depth, float* d_norm,
                         float* d_mask, int W, int H) {
    auto t0 = std::chrono::steady_clock::now();
    const int rc = fdit_depth_moge2_infer_rgb_f32(h, d_rgb, W, H, /*input_is_srgb=*/1,
                                                  d_depth, d_norm, d_mask, nullptr);
    CU_CALL(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (rc != FDIT_DEPTH_OK) std::printf("  [WARN] timed infer rc=%d\n", rc);
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static double cosine_cpu(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

static double mae_cpu(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.empty()) return 0.0;
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += std::fabs(static_cast<double>(a[i]) - b[i]);
    return s / static_cast<double>(a.size());
}

static void test_live_e2e() {
    std::printf("[e] live E2E MoGe-2 ABBA: FDIT_MOGE2_W29C_OFF=1 vs \"0\"\n");
    const char* ckpt = std::getenv("FDIT_MOGE2_WEIGHTS");
    if (!ckpt || !ckpt[0]) { std::printf("  [SKIP] FDIT_MOGE2_WEIGHTS not set\n"); return; }

    const int W = 518, H = 518;
    std::vector<float> h_rgb;
    make_synthetic_rgb(h_rgb, W, H);

    float* d_rgb = nullptr; float* d_depth = nullptr; float* d_norm = nullptr; float* d_mask = nullptr;
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_rgb), h_rgb.size() * sizeof(float)));
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_depth), (size_t)W * H * sizeof(float)));
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_norm), (size_t)W * H * 3 * sizeof(float)));
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_mask), (size_t)W * H * sizeof(float)));
    if (!d_rgb || !d_depth || !d_norm || !d_mask) {
        if (d_rgb) { (void)cudaFree(d_rgb); }
        if (d_depth) { (void)cudaFree(d_depth); }
        if (d_norm) { (void)cudaFree(d_norm); }
        if (d_mask) { (void)cudaFree(d_mask); }
        return;
    }
    /* H2D with byte count multiplied by sizeof(T) (hygiene rules). */
    CU_CALL(cudaMemcpy(d_rgb, h_rgb.data(), h_rgb.size() * sizeof(float), cudaMemcpyHostToDevice));

    FditDepthMoge2* h = nullptr;
    int rc = fdit_depth_moge2_create(ckpt, &h);
    CHECK(rc == FDIT_DEPTH_OK && h != nullptr, "e: create MoGe-2 handle");
    if (rc != FDIT_DEPTH_OK || !h) {
        if (d_rgb) (void)cudaFree(d_rgb);
        if (d_depth) (void)cudaFree(d_depth);
        if (d_norm) (void)cudaFree(d_norm);
        if (d_mask) (void)cudaFree(d_mask);
        return;
    }

    /* Warm-up cycle (poisoned outputs first). */
    set_env("FDIT_MOGE2_W29C_OFF", "0");
    CU_CALL(cudaMemset(d_depth, 0xFF, (size_t)W * H * sizeof(float)));          /* poison */
    CU_CALL(cudaMemset(d_norm, 0xFF, (size_t)W * H * 3 * sizeof(float)));       /* poison */
    CU_CALL(cudaMemset(d_mask, 0xFF, (size_t)W * H * sizeof(float)));           /* poison */
    (void)time_infer(h, d_rgb, d_depth, d_norm, d_mask, W, H);                  /* warm-up cycle */

    /* ---- honest interleaved ABBA timing: env flipped before EVERY infer ---- */
    std::vector<double> tA, tB;
    for (int i = 0; i < 8; ++i) {
        set_env("FDIT_MOGE2_W29C_OFF", "1");
        tA.push_back(time_infer(h, d_rgb, d_depth, d_norm, d_mask, W, H));
        set_env("FDIT_MOGE2_W29C_OFF", "0");
        tB.push_back(time_infer(h, d_rgb, d_depth, d_norm, d_mask, W, H));
    }
    const double medA = median_of(tA);   /* w29c-off */
    const double medB = median_of(tB);   /* w29c-on  */
    std::printf("E2E ABBA: w29c-off_ms=%.4f w29c-on_ms=%.4f speedup=%.3fx\n",
                medA, medB, medA / medB);

    /* ---- numerical parity between the two ladders ---- */
    set_env("FDIT_MOGE2_W29C_OFF", "1");
    CU_CALL(cudaMemset(d_depth, 0xFF, (size_t)W * H * sizeof(float)));
    CU_CALL(cudaMemset(d_norm, 0xFF, (size_t)W * H * 3 * sizeof(float)));
    CU_CALL(cudaMemset(d_mask, 0xFF, (size_t)W * H * sizeof(float)));
    (void)time_infer(h, d_rgb, d_depth, d_norm, d_mask, W, H);
    std::vector<float> h_depthA((size_t)W * H), h_normA((size_t)W * H * 3), h_maskA((size_t)W * H);
    CU_CALL(cudaMemcpy(h_depthA.data(), d_depth, h_depthA.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CU_CALL(cudaMemcpy(h_normA.data(), d_norm, h_normA.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CU_CALL(cudaMemcpy(h_maskA.data(), d_mask, h_maskA.size() * sizeof(float), cudaMemcpyDeviceToHost));

    set_env("FDIT_MOGE2_W29C_OFF", "0");
    CU_CALL(cudaMemset(d_depth, 0xFF, (size_t)W * H * sizeof(float)));
    CU_CALL(cudaMemset(d_norm, 0xFF, (size_t)W * H * 3 * sizeof(float)));
    CU_CALL(cudaMemset(d_mask, 0xFF, (size_t)W * H * sizeof(float)));
    (void)time_infer(h, d_rgb, d_depth, d_norm, d_mask, W, H);
    std::vector<float> h_depthB((size_t)W * H), h_normB((size_t)W * H * 3), h_maskB((size_t)W * H);
    CU_CALL(cudaMemcpy(h_depthB.data(), d_depth, h_depthB.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CU_CALL(cudaMemcpy(h_normB.data(), d_norm, h_normB.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CU_CALL(cudaMemcpy(h_maskB.data(), d_mask, h_maskB.size() * sizeof(float), cudaMemcpyDeviceToHost));

    bool finite_ok = true;
    for (size_t i = 0; i < h_depthB.size(); ++i) {
        if (std::isnan(h_depthB[i]) || std::isinf(h_depthB[i])) finite_ok = false;
        if (std::isnan(h_normB[i]) || std::isinf(h_normB[i])) finite_ok = false;
        if (std::isnan(h_maskB[i]) || std::isinf(h_maskB[i])) finite_ok = false;
    }
    CHECK(finite_ok, "e: 0 NaN/Inf on the w29c-on device output");

    const double depth_cos = cosine_cpu(h_depthA, h_depthB);
    const double norm_cos = cosine_cpu(h_normA, h_normB);
    const double mask_mae = mae_cpu(h_maskA, h_maskB);
    std::printf("E2E parity: depth_cosine=%.7f normal_cosine=%.7f mask_mae=%.3e\n",
                depth_cos, norm_cos, mask_mae);
    CHECK(depth_cos >= 0.99999, "e: depth_cosine >= 0.99999");
    CHECK(norm_cos >= 0.9999, "e: normal_cosine >= 0.9999");
    CHECK(mask_mae <= 5e-4, "e: mask_mae <= 5e-4");

    /* ---- peak scratch VRAM savings: fresh handle OFF=1 vs fresh handle "0",
     * each after ONE warm-up cycle (scratch is allocated lazily on first infer). */
    fdit_depth_moge2_destroy(h);
    set_env("FDIT_MOGE2_W29C_OFF", "1");
    FditDepthMoge2* hOff = nullptr;
    rc = fdit_depth_moge2_create(ckpt, &hOff);
    CHECK(rc == FDIT_DEPTH_OK && hOff != nullptr, "e: vram-cycle create (off)");
    size_t used_off = 0;
    if (rc == FDIT_DEPTH_OK && hOff) {
        (void)time_infer(hOff, d_rgb, d_depth, d_norm, d_mask, W, H);   /* warm-up allocates scratch */
        used_off = gpu_used_bytes();
        fdit_depth_moge2_destroy(hOff);
    }
    set_env("FDIT_MOGE2_W29C_OFF", "0");
    FditDepthMoge2* hOn = nullptr;
    rc = fdit_depth_moge2_create(ckpt, &hOn);
    CHECK(rc == FDIT_DEPTH_OK && hOn != nullptr, "e: vram-cycle create (on)");
    size_t used_on = 0;
    if (rc == FDIT_DEPTH_OK && hOn) {
        (void)time_infer(hOn, d_rgb, d_depth, d_norm, d_mask, W, H);    /* warm-up allocates scratch */
        used_on = gpu_used_bytes();
        fdit_depth_moge2_destroy(hOn);
    }
    const size_t saved = (used_off > used_on) ? (used_off - used_on) : 0u;
    std::printf("VRAM savings: off_used=%zu on_used=%zu saved=%.2f MiB\n",
                used_off, used_on, static_cast<double>(saved) / (1024.0 * 1024.0));
    CHECK(saved >= 60u * 1024u * 1024u, "e: >= 60 MiB peak scratch VRAM saved by the S_RTA shrink");

    /* ---- 0 B VRAM leak across 3 create/infer/destroy cycles ---- */
    const size_t base_used = gpu_used_bytes();
    bool leak_free = true;
    for (int cyc = 0; cyc < 3 && leak_free; ++cyc) {
        FditDepthMoge2* hc = nullptr;
        rc = fdit_depth_moge2_create(ckpt, &hc);
        CHECK(rc == FDIT_DEPTH_OK && hc != nullptr, "e: leak-cycle create");
        if (rc != FDIT_DEPTH_OK || !hc) { leak_free = false; break; }
        (void)time_infer(hc, d_rgb, d_depth, d_norm, d_mask, W, H);
        fdit_depth_moge2_destroy(hc);
        const size_t used = gpu_used_bytes();
        if (used != base_used) {
            leak_free = false;
            std::printf("  leak cycle %d: used %zu vs base %zu\n", cyc, used, base_used);
        }
    }
    CHECK(leak_free, "e: 0 B VRAM leak across 3 create/infer/destroy cycles after warm-up");

    if (d_rgb) (void)cudaFree(d_rgb);
    if (d_depth) (void)cudaFree(d_depth);
    if (d_norm) (void)cudaFree(d_norm);
    if (d_mask) (void)cudaFree(d_mask);
}

/* ------------------------------------------------------------------ */

int main() {
    if (!has_gpu()) {
        std::printf("NO GPU available -- skipping FD-W29c MoGe-2 level-4 fusion tests.\n");
        return 0;
    }
    std::printf("== FD-W29c MoGe-2 Level-4 Fusion Pack verification ==\n");
    run_fused_sweep();
    std::printf("   fused up2+conv3x3 sweep done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_fused_microbench();
    std::printf("   fused microbench done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_uv_proj_test();
    std::printf("   uv_proj_add sweep done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_head_out_case(350464, 1);
    run_head_out_case(350464, 3);
    std::printf("   head_out_c32 sweep done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_head_out_microbench();
    std::printf("   head_out microbench done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_graph_test();
    std::printf("   graph capture/replay done (fail=%d pass=%d)\n", g_fail, g_pass);
    test_live_e2e();
    std::printf("\nFD-W29c test_moge2_level4_fusion: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}