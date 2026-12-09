/* ===================================================================
 * FD-W27d — Pure-PTX BF16 m16n8k16 Tensor-Core k_convt2x2_bf16 and
 * k_enc_proj_bf16 verification + honest ABBA suites against their TF32
 * m16n8k8 counterparts (k_convt2x2 / k_enc_proj) inside fdit_depth_moge2.cu.
 * Modeled after test_moge2_bf16_conv3x3.cpp and test_moge2_encproj.cpp.
 *
 *   a) k_convt2x2_bf16 exact small-integer parity (max_abs == 0.0 EXACTLY)
 *      across odd/boundary shapes (1x1 Ci=1 Co=1; 7x9 Ci=13 Co=19; 9x11
 *      Ci=31 Co=33; 17x19 Ci=32 Co=33; 11x13 Ci=33 Co=35) x {b=NULL, b!=NULL}
 *      AND unaligned +1-float-offset uploads (host data lands at d_in+1 /
 *      d_wt+1, NOT d_in+0 -- the kernel sees an unaligned base pointer).
 *   b) k_convt2x2_bf16 BF16-rounded exact CPU reference parity (in/wt rounded
 *      to IEEE BF16 RN-to-even on the CPU, FP32 accum) on real MoGe-2 shapes
 *      (74x74 Ci=256 Co=128, 148x148 Ci=128 Co=64, 296x296 Ci=64 Co=32):
 *      max_abs <= 1e-3, cos >= 0.999999 vs the BF16-rounded ref AND cos >=
 *      0.999 vs the raw FP32 ref; 2x2 NaN block isolation (one NaN input
 *      pixel taints EXACTLY its 2x2 parity output block); 0xFF-poisoned CUDA
 *      Graph capture & replay bit-exact vs eager; interleaved ABBA timing vs
 *      the TF32 kernel (speedup >= 1.20 on BOTH bench shapes on SM >= 80);
 *      0 B VRAM leak across 3 repeated cycles after one warm-up cycle.
 *   c) k_enc_proj_bf16 exact small-integer parity (max_abs == 0.0 EXACTLY) at
 *      P = 1, 17, 63, 64, 65, 576, 1369 with CLS row 0 poisoned with NaN --
 *      proving row 0 is skipped and never taints enc; BF16-rounded CPU ref
 *      parity (max_abs <= 1e-3, cos >= 0.999999); CLS-row NaN isolation (NaN
 *      in row 0 of tap5/tap11 produces 0 NaNs in enc) plus patch-row NaN
 *      isolation; 0xFF-poisoned CUDA Graph capture & replay; interleaved ABBA
 *      timing vs the TF32 kernel at P = 576 and P = 1369 (speedup >= 1.15 at
 *      P = 1369 on SM >= 80); 0 B VRAM leak across 3 repeated cycles.
 *   d) Live E2E MoGe-2 (env FERRITE_MOGE2_MODEL or
 *      /home/kari/ComfyUI/models/geometry_estimation/moge2_vits_fp16.safetensors,
 *      gracefully skipped ONLY if absent): compare 100% BF16 default vs 100%
 *      TF32 (ALL FIVE opt-out envs set: FDIT_MOGE2_ATTN_TF32, FDIT_MOGE2_GEMM_TF32,
 *      FDIT_MOGE2_CONV3X3_TF32, FDIT_MOGE2_CONVT_TF32, FDIT_MOGE2_ENCPROJ_TF32)
 *      AND vs FDIT_MOGE2_CONVT_TF32=1 alone -> depth_cosine >= 0.999,
 *      normal_cosine >= 0.998, 0 NaN/Inf, warm E2E median ms printed for both,
 *      0 B VRAM leak across 3 create/infer/destroy cycles after warm-up.
 *
 * Test hygiene: every device buffer goes through cudaMalloc + cudaMemcpy with
 * byte counts multiplied by sizeof(T) (host vector .data() is NEVER passed to
 * a kernel); the +1-float-offset cases upload h_in to d_ptr + off (NOT d_ptr +
 * 0!); output buffers are poisoned before use / before CUDA Graph capture &
 * replay; one warm-up cycle runs before any timing or cudaMemGetInfo delta
 * assertion; rng() % N results are static_cast<int>'ed BEFORE any subtraction;
 * NaN checks use std::isnan plus uint32_t bit comparison (never x != NAN);
 * clean return (g_fail == 0 ? 0 : 1).
 *
 * Link contract: this TU is PURE HOST C++ (nvcc compiles .cpp as host code).
 * It drives the kernels through the four extern "C" hidden-visibility bridge
 * launchers that fdit_depth_moge2.cu exports for this test
 * (fdit_w27d_convt2x2_bf16_launch / fdit_w27d_convt2x2_tf32_launch /
 * fdit_w27d_encproj_bf16_launch / fdit_w27d_encproj_tf32_launch). The
 * production object keeps k_convt2x2_bf16 / k_enc_proj_bf16 and their TF32
 * counterparts as static __global__ -- nm -g never shows a kernel name.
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
#include <limits>
#include <random>
#include <vector>

extern "C" void fdit_w27d_convt2x2_bf16_launch(const float* in, const float* wt, const float* b,
                                               float* out, int Hi, int Wi, int Ci, int Co,
                                               cudaStream_t st);
extern "C" void fdit_w27d_convt2x2_tf32_launch(const float* in, const float* wt, const float* b,
                                               float* out, int Hi, int Wi, int Ci, int Co,
                                               cudaStream_t st);
extern "C" void fdit_w27d_encproj_bf16_launch(const float* tap5, const float* tap11,
                                              const float* w0, const float* b0,
                                              const float* w1, const float* b1,
                                              float* enc, int P, cudaStream_t st);
extern "C" void fdit_w27d_encproj_tf32_launch(const float* tap5, const float* tap11,
                                              const float* w0, const float* b0,
                                              const float* w1, const float* b1,
                                              float* enc, int P, cudaStream_t st);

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
/* Constants mirroring fdit_depth_moge2.cu.                           */
/* ------------------------------------------------------------------ */

static constexpr int kDim = 384;   /* ViT embed dim */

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
/* reaches a kernel); every byte count multiplied by sizeof(T).        */
/* ------------------------------------------------------------------ */

struct DevBuf {
    float* p = nullptr;
    size_t n = 0;                       /* floats */

    void alloc(size_t count) { n = count; CU_CALL(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(float))); }
    void upload(const std::vector<float>& h) {          /* bytes = count * sizeof(float) */
        CU_CALL(cudaMemcpy(p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    void upload_off(const std::vector<float>& h, size_t off) {   /* unaligned base test: data lands at p+off */
        CU_CALL(cudaMemcpy(p + off, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    void download(std::vector<float>& h) const {        /* bytes = count * sizeof(float) */
        h.resize(n);
        CU_CALL(cudaMemcpy(h.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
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

/* Dual reference: ONE pass computing BOTH the raw-FP32 and the BF16-rounded
 * reference outputs for ConvTranspose2d(k=2, s=2). Weight layout [s][co][ci],
 * s = a*2 + b; out[(2y+a)*Wo + (2x+b)][co] = b[co] + sum_ci in[y,x,ci]*wt[s,co,ci].
 * The bias is added RAW (the device seeds the FP32 accumulators with it and
 * never BF16-rounds it). in/wt are rounded to BF16 RN-even for the bf16 ref. */
static void cpu_convt_dual(const std::vector<float>& h_in, const std::vector<float>& h_wt,
                           const std::vector<float>* h_b, int Hi, int Wi, int Ci, int Co,
                           std::vector<float>& out_raw, std::vector<float>& out_bf16) {
    const int Wo = Wi * 2;
    const size_t n_out = static_cast<size_t>(Hi) * Wi * 4 * Co;
    out_raw.assign(n_out, 0.0f);
    out_bf16.assign(n_out, 0.0f);
    std::vector<float> h_in_b(h_in.size()), h_wt_b(h_wt.size());
    for (size_t i = 0; i < h_in.size(); ++i) h_in_b[i] = round_bf16_cpu(h_in[i]);
    for (size_t i = 0; i < h_wt.size(); ++i) h_wt_b[i] = round_bf16_cpu(h_wt[i]);
    for (int iy = 0; iy < Hi; ++iy) {
        for (int ix = 0; ix < Wi; ++ix) {
            const float* in_row = &h_in[(static_cast<size_t>(iy) * Wi + ix) * Ci];
            const float* in_row_b = &h_in_b[(static_cast<size_t>(iy) * Wi + ix) * Ci];
            for (int s = 0; s < 4; ++s) {
                const int a = s >> 1, bp = s & 1;
                const int oy = iy * 2 + a, ox = ix * 2 + bp;
                float* orow = &out_raw[(static_cast<size_t>(oy) * Wo + ox) * Co];
                float* obrow = &out_bf16[(static_cast<size_t>(oy) * Wo + ox) * Co];
                for (int co = 0; co < Co; ++co) {
                    const float* w_row = &h_wt[(static_cast<size_t>(s) * Co + co) * Ci];
                    const float* w_row_b = &h_wt_b[(static_cast<size_t>(s) * Co + co) * Ci];
                    double acc_r = 0.0, acc_b = 0.0;
                    if (h_b != nullptr) { acc_r += static_cast<double>((*h_b)[co]); acc_b += static_cast<double>((*h_b)[co]); }
                    for (int ci = 0; ci < Ci; ++ci) {
                        acc_r += static_cast<double>(in_row[ci]) * static_cast<double>(w_row[ci]);
                        acc_b += static_cast<double>(in_row_b[ci]) * static_cast<double>(w_row_b[ci]);
                    }
                    orow[co] = static_cast<float>(acc_r);
                    obrow[co] = static_cast<float>(acc_b);
                }
            }
        }
    }
}

/* Dual reference for the fused dual-GEMM encoder projection:
 * enc[t,c] = b0[c]+b1[c] + sum_k tap5[t+1,k]*w0[c,k] + tap11[t+1,k]*w1[c,k]
 * (row 0 of each tap is the CLS token and is SKIPPED). Bias added RAW. */
static void cpu_encproj_dual(const std::vector<float>& tap5, const std::vector<float>& tap11,
                             const std::vector<float>& w0, const std::vector<float>& b0,
                             const std::vector<float>& w1, const std::vector<float>& b1,
                             int P, std::vector<float>& out_raw, std::vector<float>& out_bf16) {
    const size_t n_out = static_cast<size_t>(P) * kDim;
    out_raw.assign(n_out, 0.0f);
    out_bf16.assign(n_out, 0.0f);
    std::vector<float> t5b(tap5.size()), t11b(tap11.size()), w0b(w0.size()), w1b(w1.size());
    for (size_t i = 0; i < tap5.size(); ++i) t5b[i] = round_bf16_cpu(tap5[i]);
    for (size_t i = 0; i < tap11.size(); ++i) t11b[i] = round_bf16_cpu(tap11[i]);
    for (size_t i = 0; i < w0.size(); ++i) w0b[i] = round_bf16_cpu(w0[i]);
    for (size_t i = 0; i < w1.size(); ++i) w1b[i] = round_bf16_cpu(w1[i]);
    for (int t = 0; t < P; ++t) {
        float* orow = &out_raw[static_cast<size_t>(t) * kDim];
        float* obrow = &out_bf16[static_cast<size_t>(t) * kDim];
        for (int c = 0; c < kDim; ++c) {
            const float* a5 = &tap5[static_cast<size_t>(t + 1) * kDim];
            const float* a5b = &t5b[static_cast<size_t>(t + 1) * kDim];
            const float* a11 = &tap11[static_cast<size_t>(t + 1) * kDim];
            const float* a11b = &t11b[static_cast<size_t>(t + 1) * kDim];
            const float* wc0 = &w0[static_cast<size_t>(c) * kDim];
            const float* wc0b = &w0b[static_cast<size_t>(c) * kDim];
            const float* wc1 = &w1[static_cast<size_t>(c) * kDim];
            const float* wc1b = &w1b[static_cast<size_t>(c) * kDim];
            double acc_r = static_cast<double>(b0[c]) + static_cast<double>(b1[c]);
            double acc_b = static_cast<double>(b0[c]) + static_cast<double>(b1[c]);
            for (int k = 0; k < kDim; ++k) {
                acc_r += static_cast<double>(a5[k]) * static_cast<double>(wc0[k]);
                acc_b += static_cast<double>(a5b[k]) * static_cast<double>(wc0b[k]);
                acc_r += static_cast<double>(a11[k]) * static_cast<double>(wc1[k]);
                acc_b += static_cast<double>(a11b[k]) * static_cast<double>(wc1b[k]);
            }
            orow[c] = static_cast<float>(acc_r);
            obrow[c] = static_cast<float>(acc_b);
        }
    }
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

static uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, sizeof(u)); return u; }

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
/* Deterministic random fill helpers. rng() % N is static_cast<int>'ed */
/* BEFORE any subtraction.                                             */
/* ------------------------------------------------------------------ */

static void fill_random(std::vector<float>& v, size_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-scale, scale);
    v.assign(n, 0.0f);
    for (auto& x : v) x = d(rng);
}

static void fill_integer(std::vector<float>& v, size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    v.assign(n, 0.0f);
    for (auto& x : v) x = static_cast<float>(static_cast<int>(rng() % 5u) - 2);  /* {-2..2} */
}

/* ------------------------------------------------------------------ */
/* Launch helpers (device pointers only -- never host .data()).        */
/* ------------------------------------------------------------------ */

struct ConvtArgs {
    const float* in; const float* wt; const float* b; float* out;
    int Hi, Wi, Ci, Co;
};

static void launch_convt_bf16(const ConvtArgs& a, cudaStream_t st = 0) {
    fdit_w27d_convt2x2_bf16_launch(a.in, a.wt, a.b, a.out, a.Hi, a.Wi, a.Ci, a.Co, st);
}

static void launch_convt_tf32(const ConvtArgs& a, cudaStream_t st = 0) {
    fdit_w27d_convt2x2_tf32_launch(a.in, a.wt, a.b, a.out, a.Hi, a.Wi, a.Ci, a.Co, st);
}

struct EncArgs {
    const float* tap5; const float* tap11; const float* w0; const float* b0;
    const float* w1; const float* b1; float* enc; int P;
};

static void launch_enc_bf16(const EncArgs& a, cudaStream_t st = 0) {
    fdit_w27d_encproj_bf16_launch(a.tap5, a.tap11, a.w0, a.b0, a.w1, a.b1, a.enc, a.P, st);
}

static void launch_enc_tf32(const EncArgs& a, cudaStream_t st = 0) {
    fdit_w27d_encproj_tf32_launch(a.tap5, a.tap11, a.w0, a.b0, a.w1, a.b1, a.enc, a.P, st);
}

/* =================================================================== */
/* (a)+(b) k_convt2x2_bf16                                              */
/* =================================================================== */

/* Exact small-integer parity sweep over odd/boundary shapes x {b=NULL, b!=NULL}
 * x {aligned off=0, unaligned +1-float offset}. */
static void run_convt_integer_sweep() {
    struct Shape { int Hi, Wi, Ci, Co; };
    const Shape shapes[] = {
        {1, 1, 1, 1}, {7, 9, 13, 19}, {9, 11, 31, 33}, {17, 19, 32, 33}, {11, 13, 33, 35},
    };
    uint32_t seed = 0x1234ABCDu;
    for (const Shape& sh : shapes) {
        for (int use_bias = 0; use_bias <= 1; ++use_bias) {
            for (size_t off = 0; off <= 1; ++off) {   /* off=0 aligned, off=1 unaligned +1 float */
                const int Hi = sh.Hi, Wi = sh.Wi, Ci = sh.Ci, Co = sh.Co;
                const size_t n_in = static_cast<size_t>(Hi) * Wi * Ci;
                const size_t n_wt = static_cast<size_t>(4) * Co * Ci;
                const size_t n_out = static_cast<size_t>(Hi) * Wi * 4 * Co;

                std::vector<float> h_in, h_wt, h_b_host;
                fill_integer(h_in, n_in, seed);
                fill_integer(h_wt, n_wt, seed ^ 0x9E3779B9u);
                if (use_bias) fill_integer(h_b_host, static_cast<size_t>(Co), seed ^ 0xC2B2AE35u);

                DevBuf d_in, d_wt, d_b, d_out;
                d_in.alloc(n_in + off);   /* extra slot so data can land at p+off */
                d_wt.alloc(n_wt + off);
                if (use_bias) d_b.alloc(static_cast<size_t>(Co));
                d_out.alloc(n_out);
                d_out.poison();
                d_in.upload_off(h_in, off);     /* bytes = count * sizeof(float), lands at p+off */
                d_wt.upload_off(h_wt, off);
                if (use_bias) d_b.upload(h_b_host);

                std::vector<float> h_ref_raw, h_ref_bf16;
                cpu_convt_dual(h_in, h_wt, use_bias ? &h_b_host : nullptr, Hi, Wi, Ci, Co,
                               h_ref_raw, h_ref_bf16);

                ConvtArgs a{d_in.p + off, d_wt.p + off, use_bias ? d_b.p : nullptr, d_out.p,
                            Hi, Wi, Ci, Co};
                launch_convt_bf16(a);   /* eager result on the default stream */
                CHECK(cudaDeviceSynchronize() == cudaSuccess, "convt int: sync");

                std::vector<float> h_gpu;
                d_out.download(h_gpu);
                double max_abs = 0.0;
                bool nan_hit = false;
                for (size_t i = 0; i < n_out; ++i) {
                    if (std::isnan(h_gpu[i])) { nan_hit = true; break; }
                    const double e = std::fabs(static_cast<double>(h_ref_bf16[i]) - static_cast<double>(h_gpu[i]));
                    if (e > max_abs) max_abs = e;
                }
                char tag[256];
                std::snprintf(tag, sizeof(tag),
                              "convt int parity %dx%d Ci=%d Co=%d b=%d off=%zu",
                              Hi, Wi, Ci, Co, use_bias, off);
                CHECK(!nan_hit && max_abs == 0.0, tag);   /* EXACT zero: BF16 lossless on {-2..2} */

                d_in.release(); d_wt.release(); d_b.release(); d_out.release();
            }
        }
        seed ^= 0x5A5AA5A5u;
    }
}

/* BF16-rounded exact CPU ref parity on real MoGe-2 decoder shapes. */
static void run_convt_fp_sweep() {
    struct Shape { int Hi, Wi, Ci, Co; };
    const Shape shapes[] = {
        {74, 74, 256, 128}, {148, 148, 128, 64}, {296, 296, 64, 32},
    };
    uint32_t seed = 0xFEEDFACEu;
    for (const Shape& sh : shapes) {
        const int Hi = sh.Hi, Wi = sh.Wi, Ci = sh.Ci, Co = sh.Co;
        const size_t n_in = static_cast<size_t>(Hi) * Wi * Ci;
        const size_t n_wt = static_cast<size_t>(4) * Co * Ci;
        const size_t n_out = static_cast<size_t>(Hi) * Wi * 4 * Co;

        std::vector<float> h_in, h_wt, h_b_host;
        fill_random(h_in, n_in, seed, 1.0f);
        fill_random(h_wt, n_wt, seed ^ 0x9E3779B9u, 1.0f / std::sqrt(static_cast<float>(Ci)));
        fill_random(h_b_host, static_cast<size_t>(Co), seed ^ 0xC2B2AE35u, 0.5f);

        DevBuf d_in, d_wt, d_b, d_out;
        d_in.alloc(n_in); d_in.upload(h_in);
        d_wt.alloc(n_wt); d_wt.upload(h_wt);
        d_b.alloc(static_cast<size_t>(Co)); d_b.upload(h_b_host);
        d_out.alloc(n_out); d_out.poison();

        std::vector<float> h_ref_raw, h_ref_bf16;
        cpu_convt_dual(h_in, h_wt, &h_b_host, Hi, Wi, Ci, Co, h_ref_raw, h_ref_bf16);

        ConvtArgs a{d_in.p, d_wt.p, d_b.p, d_out.p, Hi, Wi, Ci, Co};
        launch_convt_bf16(a);
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "convt fp: sync");

        std::vector<float> h_gpu;
        d_out.download(h_gpu);
        double max_abs = 0.0;
        for (size_t i = 0; i < n_out; ++i) {
            const double e = std::fabs(static_cast<double>(h_ref_bf16[i]) - static_cast<double>(h_gpu[i]));
            if (e > max_abs) max_abs = e;
        }
        const double cos_bf16 = cosine_sim_f(h_ref_bf16, h_gpu);
        const double cos_raw = cosine_sim_f(h_ref_raw, h_gpu);
        const BadCensus c = census(h_gpu.data(), h_gpu.size());
        char tag[256];
        std::snprintf(tag, sizeof(tag), "convt bf16-ref parity %dx%d Ci=%d Co=%d (max_abs=%.3e)",
                      Hi, Wi, Ci, Co, max_abs);
        CHECK(max_abs <= 1e-3 && cos_bf16 >= 0.999999, tag);
        std::snprintf(tag, sizeof(tag), "convt raw-ref cos %dx%d Ci=%d Co=%d (cos=%.6f)",
                      Hi, Wi, Ci, Co, cos_raw);
        CHECK(cos_raw >= 0.999, tag);
        CHECK(c.nan_count == 0 && c.inf_count == 0 && c.poison_bits == 0, "convt fp: output finite and unpoisoned");

        d_in.release(); d_wt.release(); d_b.release(); d_out.release();
        seed ^= 0x2C68AC31u;
    }
}

/* 2x2 NaN block isolation: one NaN input pixel taints EXACTLY its four
 * parity output pixels (all Co channels); everything else stays finite. */
static void run_convt_nan_isolation() {
    const int Hi = 8, Wi = 8, Ci = 16, Co = 8;
    const int ny = 3, nx = 5;                    /* NaN input pixel */
    const size_t n_in = static_cast<size_t>(Hi) * Wi * Ci;
    const size_t n_wt = static_cast<size_t>(4) * Co * Ci;
    const size_t n_out = static_cast<size_t>(Hi) * Wi * 4 * Co;

    std::vector<float> h_in, h_wt;
    fill_random(h_in, n_in, 0xBADDFu, 1.0f);
    fill_random(h_wt, n_wt, 0xC0DECu, 0.25f);
    for (int ci = 0; ci < Ci; ++ci)              /* NaN across ALL channels of ONE pixel */
        h_in[(static_cast<size_t>(ny) * Wi + nx) * Ci + ci] = std::numeric_limits<float>::quiet_NaN();

    DevBuf d_in, d_wt, d_out;
    d_in.alloc(n_in); d_in.upload(h_in);
    d_wt.alloc(n_wt); d_wt.upload(h_wt);
    d_out.alloc(n_out); d_out.poison();

    ConvtArgs a{d_in.p, d_wt.p, nullptr, d_out.p, Hi, Wi, Ci, Co};
    launch_convt_bf16(a);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "convt nan: sync");

    std::vector<uint32_t> bits;
    d_out.download_bits(bits);
    size_t nan_count = 0;
    bool block_ok = true;
    for (int oy = 0; oy < Hi * 2; ++oy) {
        for (int ox = 0; ox < Wi * 2; ++ox) {
            const bool in_block = (oy >= ny * 2 && oy < ny * 2 + 2 && ox >= nx * 2 && ox < nx * 2 + 2);
            for (int co = 0; co < Co; ++co) {
                const uint32_t u = bits[(static_cast<size_t>(oy) * Wi * 2 + ox) * Co + co];
                const bool is_nan = is_nan_bits(u);   /* uint32_t bit compare -- never x != NAN */
                if (is_nan) ++nan_count;
                if (is_nan != in_block) block_ok = false;
            }
        }
    }
    CHECK(block_ok, "convt nan: NaN lands in EXACTLY the 2x2 parity block");
    CHECK(nan_count == static_cast<size_t>(4) * Co, "convt nan: exactly 4*Co NaNs");

    d_in.release(); d_wt.release(); d_out.release();
}

/* 0xFF-poisoned CUDA Graph capture & replay on a dedicated non-blocking stream. */
static void run_convt_graph_test() {
    const int Hi = 41, Wi = 53, Ci = 20, Co = 40;   /* non-tile-multiple dims */
    const size_t n_in = static_cast<size_t>(Hi) * Wi * Ci;
    const size_t n_wt = static_cast<size_t>(4) * Co * Ci;
    const size_t n_out = static_cast<size_t>(Hi) * Wi * 4 * Co;

    std::vector<float> h_in, h_wt, h_b_host;
    fill_random(h_in, n_in, 0x6BADu, 1.0f);
    fill_random(h_wt, n_wt, 0x9E37u, 1.0f / std::sqrt(static_cast<float>(Ci)));
    fill_random(h_b_host, static_cast<size_t>(Co), 0xC2B2u, 0.5f);

    DevBuf d_in, d_wt, d_b, d_eager, d_graph;
    d_in.alloc(n_in);   d_in.upload(h_in);
    d_wt.alloc(n_wt);   d_wt.upload(h_wt);
    d_b.alloc(Co);      d_b.upload(h_b_host);
    d_eager.alloc(n_out);   d_eager.poison();   /* all-bytes-0xFF poison */
    d_graph.alloc(n_out);   d_graph.poison();   /* all-bytes-0xFF poison */

    ConvtArgs a{d_in.p, d_wt.p, d_b.p, d_eager.p, Hi, Wi, Ci, Co};
    launch_convt_bf16(a);   /* eager result on the default stream */
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "convt graph: eager sync");

    std::vector<uint32_t> eager_bits;
    d_eager.download_bits(eager_bits);

    /* Dedicated non-blocking stream for capture & replay. */
    cudaStream_t nb = nullptr;
    CU_CALL(cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking));
    if (!nb) { d_in.release(); d_wt.release(); d_b.release(); d_eager.release(); d_graph.release(); return; }

    /* Poison verified present BEFORE capture. */
    CHECK(d_graph.all_poison(), "convt graph: output poisoned before capture");

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CU_CALL(cudaStreamBeginCapture(nb, cudaStreamCaptureModeGlobal));
    ConvtArgs ag{d_in.p, d_wt.p, d_b.p, d_graph.p, Hi, Wi, Ci, Co};
    launch_convt_bf16(ag, nb);   /* captured launch on the dedicated stream */
    CU_CALL(cudaStreamEndCapture(nb, &graph));
    CHECK(graph != nullptr, "convt graph: end capture");
    CU_CALL(cudaGraphInstantiate(&exec, graph, 0));
    CHECK(exec != nullptr, "convt graph: instantiate");

    /* Warm-up replay (poison re-applied first so the check below is honest). */
    d_graph.poison();
    CU_CALL(cudaGraphLaunch(exec, nb));
    CU_CALL(cudaStreamSynchronize(nb));

    /* 0 B VRAM leak across 3 repeated cycles after the warm-up above; each
     * cycle re-poisons the output buffer and verifies the poison is present
     * BEFORE the replay, then checks the replayed result bit-exact vs eager. */
    size_t free0 = 0, total0 = 0;
    CU_CALL(cudaMemGetInfo(&free0, &total0));
    bool leak_ok = true;
    for (int cyc = 0; cyc < 3 && leak_ok; ++cyc) {
        d_graph.poison();
        CHECK(d_graph.all_poison(), "convt graph: poison present before replay");
        CU_CALL(cudaGraphLaunch(exec, nb));
        CU_CALL(cudaStreamSynchronize(nb));
        std::vector<uint32_t> rep_bits;
        d_graph.download_bits(rep_bits);                     /* bytes = count * sizeof(uint32_t) */
        bool bit_exact = (rep_bits.size() == eager_bits.size());
        bool wrote_something = false;
        for (size_t i = 0; i < rep_bits.size() && bit_exact; ++i) {
            if (rep_bits[i] != eager_bits[i]) bit_exact = false;
            if (rep_bits[i] != 0xFFFFFFFFu) wrote_something = true;
        }
        char tag[96];
        std::snprintf(tag, sizeof(tag), "convt graph: cycle %d replay bit-exact vs eager", cyc);
        CHECK(bit_exact, tag);
        CHECK(wrote_something, "convt graph: replay actually overwrote the poison");
        size_t free1 = 0, total1 = 0;
        if (cudaMemGetInfo(&free1, &total1) != cudaSuccess) { leak_ok = false; break; }
        if (static_cast<long long>(free1) - static_cast<long long>(free0) != 0) leak_ok = false;
        free0 = free1; total0 = total1;
    }
    CHECK(leak_ok, "convt graph: 0 B VRAM leak across 3 cycles after warm-up");

    if (graph) cudaGraphDestroy(graph);
    if (exec) cudaGraphExecDestroy(exec);
    cudaStreamDestroy(nb);
    d_in.release(); d_wt.release(); d_b.release(); d_eager.release(); d_graph.release();
}

/* Interleaved ABBA GPU latency: BF16 m16n8k16 vs TF32 m16n8k8. */
struct ConvtBenchCase {
    DevBuf in, wt, b, out_bf16, out_tf32;
    ConvtArgs a_bf16{}, a_tf32{};
    const char* name = "";
};

static bool convt_bench_init(ConvtBenchCase& c, const char* name, int Hi, int Wi, int Ci, int Co) {
    c.name = name;
    const size_t n_in = static_cast<size_t>(Hi) * Wi * Ci;
    const size_t n_wt = static_cast<size_t>(4) * Co * Ci;
    const size_t n_out = static_cast<size_t>(Hi) * Wi * 4 * Co;
    std::vector<float> h_in, h_wt, h_b;
    fill_random(h_in, n_in, 0x1111u + static_cast<uint32_t>(Hi), 1.0f);
    fill_random(h_wt, n_wt, 0x2222u + static_cast<uint32_t>(Ci), 1.0f / std::sqrt(static_cast<float>(Ci)));
    fill_random(h_b, static_cast<size_t>(Co), 0x3333u + static_cast<uint32_t>(Co), 0.5f);
    c.in.alloc(n_in);     c.in.upload(h_in);
    c.wt.alloc(n_wt);     c.wt.upload(h_wt);
    c.b.alloc(Co);        c.b.upload(h_b);
    c.out_bf16.alloc(n_out); c.out_bf16.poison();
    c.out_tf32.alloc(n_out); c.out_tf32.poison();
    c.a_bf16 = ConvtArgs{c.in.p, c.wt.p, c.b.p, c.out_bf16.p, Hi, Wi, Ci, Co};
    c.a_tf32 = ConvtArgs{c.in.p, c.wt.p, c.b.p, c.out_tf32.p, Hi, Wi, Ci, Co};
    return c.in.p != nullptr && c.wt.p != nullptr && c.b.p != nullptr &&
           c.out_bf16.p != nullptr && c.out_tf32.p != nullptr;
}

static void convt_bench_free(ConvtBenchCase& c) {
    c.in.release(); c.wt.release(); c.b.release(); c.out_bf16.release(); c.out_tf32.release();
}

static float time_convt_calls(const ConvtArgs& a, void (*launch)(const ConvtArgs&, cudaStream_t), int reps) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0, 0);
    for (int r = 0; r < reps; ++r) launch(a, 0);
    cudaEventRecord(e1, 0);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms / static_cast<float>(reps);
}

static void run_convt_benchmark() {
    ConvtBenchCase A{}, B{};
    CHECK(convt_bench_init(A, "A 74x74 Ci=256 Co=128", 74, 74, 256, 128), "convt bench: alloc A");
    CHECK(convt_bench_init(B, "B 148x148 Ci=128 Co=64", 148, 148, 128, 64), "convt bench: alloc B");
    if (!A.in.p || !B.in.p) { convt_bench_free(A); convt_bench_free(B); return; }

    const int reps = 6;
    const int rounds = 4;

    /* ONE warm-up cycle before any timing / cudaMemGetInfo assertion. */
    launch_convt_bf16(A.a_bf16); launch_convt_tf32(A.a_tf32);
    launch_convt_bf16(B.a_bf16); launch_convt_tf32(B.a_tf32);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "convt bench: warm-up sync");

    float bestA_bf = 1e30f, bestA_tf = 1e30f;
    float bestB_bf = 1e30f, bestB_tf = 1e30f;

    /* Interleaved ABBA: bf16(A), tf32(A), tf32(B), bf16(B) per round so any
     * clock/thermal drift hits both kernels of a pair equally. */
    for (int r = 0; r < rounds; ++r) {
        const float tAb = time_convt_calls(A.a_bf16, launch_convt_bf16, reps);
        const float tAt = time_convt_calls(A.a_tf32, launch_convt_tf32, reps);
        const float tBt = time_convt_calls(B.a_tf32, launch_convt_tf32, reps);
        const float tBb = time_convt_calls(B.a_bf16, launch_convt_bf16, reps);
        bestA_bf = std::min(bestA_bf, tAb); bestA_tf = std::min(bestA_tf, tAt);
        bestB_bf = std::min(bestB_bf, tBb); bestB_tf = std::min(bestB_tf, tBt);
    }

    const double spA = static_cast<double>(bestA_tf) / static_cast<double>(bestA_bf);
    const double spB = static_cast<double>(bestB_tf) / static_cast<double>(bestB_bf);
    std::printf("ABBA bench %s: tf32_ms=%.4f bf16_ms=%.4f speedup_vs_tf32=%.3fx\n",
                A.name, bestA_tf, bestA_bf, spA);
    std::printf("ABBA bench %s: tf32_ms=%.4f bf16_ms=%.4f speedup_vs_tf32=%.3fx\n",
                B.name, bestB_tf, bestB_bf, spB);

    const bool sm80 = (cc_major() >= 8);
    if (sm80) {
        CHECK(spA >= 1.20, "convt bench: speedup A >= 1.20x on SM >= 80");
        CHECK(spB >= 1.20, "convt bench: speedup B >= 1.20x on SM >= 80");
    } else {
        std::printf("  [INFO] SM < 80: scalar fallback paths -- speedup thresholds skipped\n");
    }

    /* Sanity: BF16 kernel and the TF32 kernel must agree on the bench shapes. */
    launch_convt_bf16(A.a_bf16); launch_convt_tf32(A.a_tf32);
    launch_convt_bf16(B.a_bf16); launch_convt_tf32(B.a_tf32);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "convt bench: final sync");
    std::vector<float> oa, ta, ob, tb;
    A.out_bf16.download(oa); A.out_tf32.download(ta);
    B.out_bf16.download(ob); B.out_tf32.download(tb);
    double maxd = 0.0; bool nan_hit = false;
    for (size_t i = 0; i < oa.size(); ++i) {
        if (std::isnan(oa[i]) || std::isnan(ta[i])) { nan_hit = true; break; }
        maxd = std::max(maxd, std::fabs(static_cast<double>(oa[i]) - ta[i]));
    }
    CHECK(!nan_hit && maxd <= 5e-2, "convt bench: A bf16-vs-tf32 parity");
    double maxdB = 0.0; bool nan_hitB = false;
    for (size_t i = 0; i < ob.size(); ++i) {
        if (std::isnan(ob[i]) || std::isnan(tb[i])) { nan_hitB = true; break; }
        maxdB = std::max(maxdB, std::fabs(static_cast<double>(ob[i]) - tb[i]));
    }
    CHECK(!nan_hitB && maxdB <= 5e-2, "convt bench: B bf16-vs-tf32 parity");

    /* 0 B VRAM leak: free-memory delta == 0 across 3 repeated cycles after the
     * warm-up above (no allocations happen inside the cycles). */
    size_t free0 = 0, total0 = 0;
    CU_CALL(cudaMemGetInfo(&free0, &total0));
    bool leak_ok = true;
    for (int cyc = 0; cyc < 3 && leak_ok; ++cyc) {
        launch_convt_bf16(A.a_bf16); launch_convt_tf32(A.a_tf32);
        launch_convt_bf16(B.a_bf16); launch_convt_tf32(B.a_tf32);
        CU_CALL(cudaDeviceSynchronize());
        size_t free1 = 0, total1 = 0;
        if (cudaMemGetInfo(&free1, &total1) != cudaSuccess) { leak_ok = false; break; }
        if (static_cast<long long>(free1) - static_cast<long long>(free0) != 0) leak_ok = false;
        free0 = free1; total0 = total1;
    }
    CHECK(leak_ok, "convt bench: 0 B VRAM leak across 3 cycles");

    convt_bench_free(A); convt_bench_free(B);
}

/* =================================================================== */
/* (c) k_enc_proj_bf16                                                  */
/* =================================================================== */

/* Exact small-integer parity at P = 1, 17, 63, 64, 65, 576, 1369 with CLS row 0
 * poisoned with NaN -- proves row 0 is skipped and never taints enc. */
static void run_encproj_integer_sweep() {
    const int Ps[] = {1, 17, 63, 64, 65, 576, 1369};
    uint32_t seed = 0x0ABCDEF0u;
    for (int P : Ps) {
        const size_t n_tap = static_cast<size_t>(P + 1) * kDim;   /* row 0 = CLS */
        const size_t n_w = static_cast<size_t>(kDim) * kDim;
        const size_t n_out = static_cast<size_t>(P) * kDim;

        std::vector<float> h_t5, h_t11, h_w0, h_w1, h_b0, h_b1;
        fill_integer(h_t5, n_tap, seed);
        fill_integer(h_t11, n_tap, seed ^ 0x9E3779B9u);
        fill_integer(h_w0, n_w, seed ^ 0xC2B2AE35u);
        fill_integer(h_w1, n_w, seed ^ 0x85EBCA6Bu);
        fill_integer(h_b0, static_cast<size_t>(kDim), seed ^ 0xDEADBEEFu);
        fill_integer(h_b1, static_cast<size_t>(kDim), seed ^ 0x13579BDFu);
        /* Poison CLS row 0 of BOTH taps with NaN: must NEVER reach enc. */
        for (int c = 0; c < kDim; ++c) {
            h_t5[c] = std::numeric_limits<float>::quiet_NaN();
            h_t11[c] = std::numeric_limits<float>::quiet_NaN();
        }

        DevBuf d_t5, d_t11, d_w0, d_w1, d_b0, d_b1, d_out;
        d_t5.alloc(n_tap);   d_t5.upload(h_t5);
        d_t11.alloc(n_tap);  d_t11.upload(h_t11);
        d_w0.alloc(n_w);     d_w0.upload(h_w0);
        d_w1.alloc(n_w);     d_w1.upload(h_w1);
        d_b0.alloc(kDim);    d_b0.upload(h_b0);
        d_b1.alloc(kDim);    d_b1.upload(h_b1);
        d_out.alloc(n_out);  d_out.poison();

        std::vector<float> h_ref_raw, h_ref_bf16;
        cpu_encproj_dual(h_t5, h_t11, h_w0, h_b0, h_w1, h_b1, P, h_ref_raw, h_ref_bf16);

        EncArgs a{d_t5.p, d_t11.p, d_w0.p, d_b0.p, d_w1.p, d_b1.p, d_out.p, P};
        launch_enc_bf16(a);
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "encproj int: sync");

        std::vector<float> h_gpu;
        d_out.download(h_gpu);
        double max_abs = 0.0;
        bool nan_hit = false;
        for (size_t i = 0; i < n_out; ++i) {
            if (std::isnan(h_gpu[i])) { nan_hit = true; break; }
            const double e = std::fabs(static_cast<double>(h_ref_bf16[i]) - static_cast<double>(h_gpu[i]));
            if (e > max_abs) max_abs = e;
        }
        char tag[128];
        std::snprintf(tag, sizeof(tag), "encproj int parity P=%d", P);
        CHECK(!nan_hit && max_abs == 0.0, tag);   /* EXACT zero + CLS row never taints */

        d_t5.release(); d_t11.release(); d_w0.release(); d_w1.release();
        d_b0.release(); d_b1.release(); d_out.release();
        seed ^= 0x2F6D3B97u;
    }
}

/* BF16-rounded exact CPU ref parity at P = 576. */
static void run_encproj_fp_parity() {
    const int P = 576;
    const size_t n_tap = static_cast<size_t>(P + 1) * kDim;
    const size_t n_w = static_cast<size_t>(kDim) * kDim;
    const size_t n_out = static_cast<size_t>(P) * kDim;

    std::vector<float> h_t5, h_t11, h_w0, h_w1, h_b0, h_b1;
    fill_random(h_t5, n_tap, 0x77AAu, 1.0f);
    fill_random(h_t11, n_tap, 0x99BBu, 1.0f);
    fill_random(h_w0, n_w, 0xCCDDu, 1.0f / std::sqrt(static_cast<float>(kDim)));
    fill_random(h_w1, n_w, 0xEEFFu, 1.0f / std::sqrt(static_cast<float>(kDim)));
    fill_random(h_b0, static_cast<size_t>(kDim), 0x1234u, 0.5f);
    fill_random(h_b1, static_cast<size_t>(kDim), 0x5678u, 0.5f);

    DevBuf d_t5, d_t11, d_w0, d_w1, d_b0, d_b1, d_out;
    d_t5.alloc(n_tap);   d_t5.upload(h_t5);
    d_t11.alloc(n_tap);  d_t11.upload(h_t11);
    d_w0.alloc(n_w);     d_w0.upload(h_w0);
    d_w1.alloc(n_w);     d_w1.upload(h_w1);
    d_b0.alloc(kDim);    d_b0.upload(h_b0);
    d_b1.alloc(kDim);    d_b1.upload(h_b1);
    d_out.alloc(n_out);  d_out.poison();

    std::vector<float> h_ref_raw, h_ref_bf16;
    cpu_encproj_dual(h_t5, h_t11, h_w0, h_b0, h_w1, h_b1, P, h_ref_raw, h_ref_bf16);

    EncArgs a{d_t5.p, d_t11.p, d_w0.p, d_b0.p, d_w1.p, d_b1.p, d_out.p, P};
    launch_enc_bf16(a);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "encproj fp: sync");

    std::vector<float> h_gpu;
    d_out.download(h_gpu);
    double max_abs = 0.0;
    for (size_t i = 0; i < n_out; ++i) {
        const double e = std::fabs(static_cast<double>(h_ref_bf16[i]) - static_cast<double>(h_gpu[i]));
        if (e > max_abs) max_abs = e;
    }
    const double cos_bf16 = cosine_sim_f(h_ref_bf16, h_gpu);
    const double cos_raw = cosine_sim_f(h_ref_raw, h_gpu);
    const BadCensus c = census(h_gpu.data(), h_gpu.size());
    char tag[160];
    std::snprintf(tag, sizeof(tag), "encproj bf16-ref parity P=%d (max_abs=%.3e)", P, max_abs);
    CHECK(max_abs <= 1e-3 && cos_bf16 >= 0.999999, tag);
    std::snprintf(tag, sizeof(tag), "encproj raw-ref cos P=%d (cos=%.6f)", P, cos_raw);
    CHECK(cos_raw >= 0.999, tag);
    CHECK(c.nan_count == 0 && c.inf_count == 0 && c.poison_bits == 0, "encproj fp: output finite and unpoisoned");

    d_t5.release(); d_t11.release(); d_w0.release(); d_w1.release();
    d_b0.release(); d_b1.release(); d_out.release();
}

/* CLS-row NaN isolation (row 0 of tap5/tap11 -> 0 NaNs in enc) plus patch-row
 * NaN isolation (NaN in patch row t lands ONLY in enc row t). */
static void run_encproj_nan_isolation() {
    const int P = 33;
    const size_t n_tap = static_cast<size_t>(P + 1) * kDim;
    const size_t n_w = static_cast<size_t>(kDim) * kDim;
    const size_t n_out = static_cast<size_t>(P) * kDim;

    std::vector<float> h_t5, h_t11, h_w0, h_w1, h_b0, h_b1;
    fill_random(h_t5, n_tap, 0x4242u, 1.0f);
    fill_random(h_t11, n_tap, 0x8383u, 1.0f);
    fill_random(h_w0, n_w, 0xC4C4u, 0.25f);
    fill_random(h_w1, n_w, 0x8585u, 0.25f);
    fill_random(h_b0, static_cast<size_t>(kDim), 0x4646u, 0.5f);
    fill_random(h_b1, static_cast<size_t>(kDim), 0x8787u, 0.5f);

    /* CLS row 0 of BOTH taps = NaN; patch row t=7 of tap5 = NaN. */
    for (int c = 0; c < kDim; ++c) {
        h_t5[c] = std::numeric_limits<float>::quiet_NaN();
        h_t11[c] = std::numeric_limits<float>::quiet_NaN();
    }
    const int nan_row = 7;   /* patch row index t (global tap row t+1 = 8) */
    for (int k = 0; k < kDim; ++k)
        h_t5[static_cast<size_t>(nan_row + 1) * kDim + k] = std::numeric_limits<float>::quiet_NaN();

    DevBuf d_t5, d_t11, d_w0, d_w1, d_b0, d_b1, d_out;
    d_t5.alloc(n_tap);   d_t5.upload(h_t5);
    d_t11.alloc(n_tap);  d_t11.upload(h_t11);
    d_w0.alloc(n_w);     d_w0.upload(h_w0);
    d_w1.alloc(n_w);     d_w1.upload(h_w1);
    d_b0.alloc(kDim);    d_b0.upload(h_b0);
    d_b1.alloc(kDim);    d_b1.upload(h_b1);
    d_out.alloc(n_out);  d_out.poison();

    EncArgs a{d_t5.p, d_t11.p, d_w0.p, d_b0.p, d_w1.p, d_b1.p, d_out.p, P};
    launch_enc_bf16(a);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "encproj nan: sync");

    std::vector<uint32_t> bits;
    d_out.download_bits(bits);
    size_t nan_count = 0;
    bool rows_ok = true;
    for (int t = 0; t < P; ++t) {
        for (int c = 0; c < kDim; ++c) {
            const uint32_t u = bits[static_cast<size_t>(t) * kDim + c];
            const bool is_nan = is_nan_bits(u);   /* uint32_t bit compare -- never x != NAN */
            if (is_nan) ++nan_count;
            if (is_nan != (t == nan_row)) rows_ok = false;
        }
    }
    CHECK(nan_count == static_cast<size_t>(kDim), "encproj nan: CLS row never taints enc");
    CHECK(rows_ok && nan_count == static_cast<size_t>(kDim),
          "encproj nan: patch-row NaN lands ONLY in its own enc row");

    d_t5.release(); d_t11.release(); d_w0.release(); d_w1.release();
    d_b0.release(); d_b1.release(); d_out.release();
}

/* 0xFF-poisoned CUDA Graph capture & replay on a dedicated non-blocking stream. */
static void run_encproj_graph_test() {
    const int P = 300;   /* non-tile-multiple */
    const size_t n_tap = static_cast<size_t>(P + 1) * kDim;
    const size_t n_w = static_cast<size_t>(kDim) * kDim;
    const size_t n_out = static_cast<size_t>(P) * kDim;

    std::vector<float> h_t5, h_t11, h_w0, h_w1, h_b0, h_b1;
    fill_random(h_t5, n_tap, 0x6BADu, 1.0f);
    fill_random(h_t11, n_tap, 0x9E37u, 1.0f);
    fill_random(h_w0, n_w, 0xC2B2u, 1.0f / std::sqrt(static_cast<float>(kDim)));
    fill_random(h_w1, n_w, 0x85EBu, 1.0f / std::sqrt(static_cast<float>(kDim)));
    fill_random(h_b0, static_cast<size_t>(kDim), 0xF00Du, 0.5f);
    fill_random(h_b1, static_cast<size_t>(kDim), 0xBEEFu, 0.5f);

    DevBuf d_t5, d_t11, d_w0, d_w1, d_b0, d_b1, d_eager, d_graph;
    d_t5.alloc(n_tap);   d_t5.upload(h_t5);
    d_t11.alloc(n_tap);  d_t11.upload(h_t11);
    d_w0.alloc(n_w);     d_w0.upload(h_w0);
    d_w1.alloc(n_w);     d_w1.upload(h_w1);
    d_b0.alloc(kDim);    d_b0.upload(h_b0);
    d_b1.alloc(kDim);    d_b1.upload(h_b1);
    d_eager.alloc(n_out);  d_eager.poison();   /* all-bytes-0xFF poison */
    d_graph.alloc(n_out);  d_graph.poison();   /* all-bytes-0xFF poison */

    EncArgs a{d_t5.p, d_t11.p, d_w0.p, d_b0.p, d_w1.p, d_b1.p, d_eager.p, P};
    launch_enc_bf16(a);   /* eager result on the default stream */
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "encproj graph: eager sync");

    std::vector<uint32_t> eager_bits;
    d_eager.download_bits(eager_bits);

    /* Dedicated non-blocking stream for capture & replay. */
    cudaStream_t nb = nullptr;
    CU_CALL(cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking));
    if (!nb) {
        d_t5.release(); d_t11.release(); d_w0.release(); d_w1.release();
        d_b0.release(); d_b1.release(); d_eager.release(); d_graph.release();
        return;
    }

    /* Poison verified present BEFORE capture. */
    CHECK(d_graph.all_poison(), "encproj graph: output poisoned before capture");

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CU_CALL(cudaStreamBeginCapture(nb, cudaStreamCaptureModeGlobal));
    EncArgs ag{d_t5.p, d_t11.p, d_w0.p, d_b0.p, d_w1.p, d_b1.p, d_graph.p, P};
    launch_enc_bf16(ag, nb);   /* captured launch on the dedicated stream */
    CU_CALL(cudaStreamEndCapture(nb, &graph));
    CHECK(graph != nullptr, "encproj graph: end capture");
    CU_CALL(cudaGraphInstantiate(&exec, graph, 0));
    CHECK(exec != nullptr, "encproj graph: instantiate");

    /* Warm-up replay (poison re-applied first so the check below is honest). */
    d_graph.poison();
    CU_CALL(cudaGraphLaunch(exec, nb));
    CU_CALL(cudaStreamSynchronize(nb));

    /* 0 B VRAM leak across 3 repeated cycles after the warm-up above; each
     * cycle re-poisons the output buffer and verifies the poison is present
     * BEFORE the replay, then checks the replayed result bit-exact vs eager. */
    size_t free0 = 0, total0 = 0;
    CU_CALL(cudaMemGetInfo(&free0, &total0));
    bool leak_ok = true;
    for (int cyc = 0; cyc < 3 && leak_ok; ++cyc) {
        d_graph.poison();
        CHECK(d_graph.all_poison(), "encproj graph: poison present before replay");
        CU_CALL(cudaGraphLaunch(exec, nb));
        CU_CALL(cudaStreamSynchronize(nb));
        std::vector<uint32_t> rep_bits;
        d_graph.download_bits(rep_bits);                     /* bytes = count * sizeof(uint32_t) */
        bool bit_exact = (rep_bits.size() == eager_bits.size());
        bool wrote_something = false;
        for (size_t i = 0; i < rep_bits.size() && bit_exact; ++i) {
            if (rep_bits[i] != eager_bits[i]) bit_exact = false;
            if (rep_bits[i] != 0xFFFFFFFFu) wrote_something = true;
        }
        char tag[96];
        std::snprintf(tag, sizeof(tag), "encproj graph: cycle %d replay bit-exact vs eager", cyc);
        CHECK(bit_exact, tag);
        CHECK(wrote_something, "encproj graph: replay actually overwrote the poison");
        size_t free1 = 0, total1 = 0;
        if (cudaMemGetInfo(&free1, &total1) != cudaSuccess) { leak_ok = false; break; }
        if (static_cast<long long>(free1) - static_cast<long long>(free0) != 0) leak_ok = false;
        free0 = free1; total0 = total1;
    }
    CHECK(leak_ok, "encproj graph: 0 B VRAM leak across 3 cycles after warm-up");

    if (graph) cudaGraphDestroy(graph);
    if (exec) cudaGraphExecDestroy(exec);
    cudaStreamDestroy(nb);
    d_t5.release(); d_t11.release(); d_w0.release(); d_w1.release();
    d_b0.release(); d_b1.release(); d_eager.release(); d_graph.release();
}

/* Interleaved ABBA GPU latency: BF16 m16n8k16 vs TF32 m16n8k8 at P=576/1369. */
struct EncBenchCase {
    DevBuf t5, t11, w0, w1, b0, b1, out_bf16, out_tf32;
    EncArgs a_bf16{}, a_tf32{};
    const char* name = "";
};

static bool enc_bench_init(EncBenchCase& c, const char* name, int P) {
    c.name = name;
    const size_t n_tap = static_cast<size_t>(P + 1) * kDim;
    const size_t n_w = static_cast<size_t>(kDim) * kDim;
    const size_t n_out = static_cast<size_t>(P) * kDim;
    std::vector<float> h_t5, h_t11, h_w0, h_w1, h_b0, h_b1;
    fill_random(h_t5, n_tap, 0x1111u + static_cast<uint32_t>(P), 1.0f);
    fill_random(h_t11, n_tap, 0x2222u + static_cast<uint32_t>(P), 1.0f);
    fill_random(h_w0, n_w, 0x3333u + static_cast<uint32_t>(P), 1.0f / std::sqrt(static_cast<float>(kDim)));
    fill_random(h_w1, n_w, 0x4444u + static_cast<uint32_t>(P), 1.0f / std::sqrt(static_cast<float>(kDim)));
    fill_random(h_b0, static_cast<size_t>(kDim), 0x5555u + static_cast<uint32_t>(P), 0.5f);
    fill_random(h_b1, static_cast<size_t>(kDim), 0x6666u + static_cast<uint32_t>(P), 0.5f);
    c.t5.alloc(n_tap);   c.t5.upload(h_t5);
    c.t11.alloc(n_tap);  c.t11.upload(h_t11);
    c.w0.alloc(n_w);     c.w0.upload(h_w0);
    c.w1.alloc(n_w);     c.w1.upload(h_w1);
    c.b0.alloc(kDim);    c.b0.upload(h_b0);
    c.b1.alloc(kDim);    c.b1.upload(h_b1);
    c.out_bf16.alloc(n_out); c.out_bf16.poison();
    c.out_tf32.alloc(n_out); c.out_tf32.poison();
    c.a_bf16 = EncArgs{c.t5.p, c.t11.p, c.w0.p, c.b0.p, c.w1.p, c.b1.p, c.out_bf16.p, P};
    c.a_tf32 = EncArgs{c.t5.p, c.t11.p, c.w0.p, c.b0.p, c.w1.p, c.b1.p, c.out_tf32.p, P};
    return c.t5.p && c.t11.p && c.w0.p && c.w1.p && c.b0.p && c.b1.p &&
           c.out_bf16.p && c.out_tf32.p;
}

static void enc_bench_free(EncBenchCase& c) {
    c.t5.release(); c.t11.release(); c.w0.release(); c.w1.release();
    c.b0.release(); c.b1.release(); c.out_bf16.release(); c.out_tf32.release();
}

static float time_enc_calls(const EncArgs& a, void (*launch)(const EncArgs&, cudaStream_t), int reps) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0, 0);
    for (int r = 0; r < reps; ++r) launch(a, 0);
    cudaEventRecord(e1, 0);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms / static_cast<float>(reps);
}

static void run_encproj_benchmark() {
    EncBenchCase A{}, B{};
    CHECK(enc_bench_init(A, "A P=576", 576), "encproj bench: alloc A");
    CHECK(enc_bench_init(B, "B P=1369", 1369), "encproj bench: alloc B");
    if (!A.t5.p || !B.t5.p) { enc_bench_free(A); enc_bench_free(B); return; }

    const int reps = 6;
    const int rounds = 4;

    /* ONE warm-up cycle before any timing / cudaMemGetInfo assertion. */
    launch_enc_bf16(A.a_bf16); launch_enc_tf32(A.a_tf32);
    launch_enc_bf16(B.a_bf16); launch_enc_tf32(B.a_tf32);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "encproj bench: warm-up sync");

    float bestA_bf = 1e30f, bestA_tf = 1e30f;
    float bestB_bf = 1e30f, bestB_tf = 1e30f;

    /* Interleaved ABBA: bf16(A), tf32(A), tf32(B), bf16(B) per round so any
     * clock/thermal drift hits both kernels of a pair equally. */
    for (int r = 0; r < rounds; ++r) {
        const float tAb = time_enc_calls(A.a_bf16, launch_enc_bf16, reps);
        const float tAt = time_enc_calls(A.a_tf32, launch_enc_tf32, reps);
        const float tBt = time_enc_calls(B.a_tf32, launch_enc_tf32, reps);
        const float tBb = time_enc_calls(B.a_bf16, launch_enc_bf16, reps);
        bestA_bf = std::min(bestA_bf, tAb); bestA_tf = std::min(bestA_tf, tAt);
        bestB_bf = std::min(bestB_bf, tBb); bestB_tf = std::min(bestB_tf, tBt);
    }

    const double spA = static_cast<double>(bestA_tf) / static_cast<double>(bestA_bf);
    const double spB = static_cast<double>(bestB_tf) / static_cast<double>(bestB_bf);
    std::printf("ABBA bench %s: tf32_ms=%.4f bf16_ms=%.4f speedup_vs_tf32=%.3fx\n",
                A.name, bestA_tf, bestA_bf, spA);
    std::printf("ABBA bench %s: tf32_ms=%.4f bf16_ms=%.4f speedup_vs_tf32=%.3fx\n",
                B.name, bestB_tf, bestB_bf, spB);

    const bool sm80 = (cc_major() >= 8);
    if (sm80) {
        CHECK(spB >= 1.15, "encproj bench: speedup B (P=1369) >= 1.15x on SM >= 80");
    } else {
        std::printf("  [INFO] SM < 80: scalar fallback paths -- speedup thresholds skipped\n");
    }

    /* Sanity: BF16 kernel and the TF32 kernel must agree on the bench shapes. */
    launch_enc_bf16(A.a_bf16); launch_enc_tf32(A.a_tf32);
    launch_enc_bf16(B.a_bf16); launch_enc_tf32(B.a_tf32);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "encproj bench: final sync");
    std::vector<float> oa, ta, ob, tb;
    A.out_bf16.download(oa); A.out_tf32.download(ta);
    B.out_bf16.download(ob); B.out_tf32.download(tb);
    double maxd = 0.0; bool nan_hit = false;
    for (size_t i = 0; i < oa.size(); ++i) {
        if (std::isnan(oa[i]) || std::isnan(ta[i])) { nan_hit = true; break; }
        maxd = std::max(maxd, std::fabs(static_cast<double>(oa[i]) - ta[i]));
    }
    CHECK(!nan_hit && maxd <= 5e-2, "encproj bench: A bf16-vs-tf32 parity");
    double maxdB = 0.0; bool nan_hitB = false;
    for (size_t i = 0; i < ob.size(); ++i) {
        if (std::isnan(ob[i]) || std::isnan(tb[i])) { nan_hitB = true; break; }
        maxdB = std::max(maxdB, std::fabs(static_cast<double>(ob[i]) - tb[i]));
    }
    CHECK(!nan_hitB && maxdB <= 5e-2, "encproj bench: B bf16-vs-tf32 parity");

    /* 0 B VRAM leak: free-memory delta == 0 across 3 repeated cycles after the
     * warm-up above (no allocations happen inside the cycles). */
    size_t free0 = 0, total0 = 0;
    CU_CALL(cudaMemGetInfo(&free0, &total0));
    bool leak_ok = true;
    for (int cyc = 0; cyc < 3 && leak_ok; ++cyc) {
        launch_enc_bf16(A.a_bf16); launch_enc_tf32(A.a_tf32);
        launch_enc_bf16(B.a_bf16); launch_enc_tf32(B.a_tf32);
        CU_CALL(cudaDeviceSynchronize());
        size_t free1 = 0, total1 = 0;
        if (cudaMemGetInfo(&free1, &total1) != cudaSuccess) { leak_ok = false; break; }
        if (static_cast<long long>(free1) - static_cast<long long>(free0) != 0) leak_ok = false;
        free0 = free1; total0 = total1;
    }
    CHECK(leak_ok, "encproj bench: 0 B VRAM leak across 3 cycles");

    enc_bench_free(A); enc_bench_free(B);
}

/* =================================================================== */
/* (d) Live E2E MoGe-2                                                  */
/* =================================================================== */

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
    std::printf("[d] live E2E MoGe-2: 100%% BF16 vs 100%% TF32 vs CONVT-only TF32\n");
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
    CHECK(rc == FDIT_DEPTH_OK && h != nullptr, "d: create MoGe-2 handle");
    if (rc != FDIT_DEPTH_OK || !h) {
        if (d_rgb) (void)cudaFree(d_rgb); if (d_depth) (void)cudaFree(d_depth); if (d_norm) (void)cudaFree(d_norm);
        return;
    }

    /* ---- Run 1: 100% BF16 default (ALL five opt-out envs unset) ---- */
    unset_env("FDIT_MOGE2_ATTN_TF32");
    unset_env("FDIT_MOGE2_GEMM_TF32");
    unset_env("FDIT_MOGE2_CONV3X3_TF32");
    unset_env("FDIT_MOGE2_CONVT_TF32");
    unset_env("FDIT_MOGE2_ENCPROJ_TF32");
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
    CHECK(cb.nan_count == 0 && cb.inf_count == 0 && cb.poison_bits == 0, "d: BF16 depth finite and unpoisoned");
    CHECK(cn.nan_count == 0 && cn.inf_count == 0 && cn.poison_bits == 0, "d: BF16 normal finite and unpoisoned");

    /* ---- Run 2: 100% TF32 ladder (ALL FIVE opt-out envs set, same handle) ---- */
    set_env("FDIT_MOGE2_ATTN_TF32", "1");
    set_env("FDIT_MOGE2_GEMM_TF32", "1");
    set_env("FDIT_MOGE2_CONV3X3_TF32", "1");
    set_env("FDIT_MOGE2_CONVT_TF32", "1");
    set_env("FDIT_MOGE2_ENCPROJ_TF32", "1");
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
    CHECK(ct.nan_count == 0 && ct.inf_count == 0 && ct.poison_bits == 0, "d: TF32 depth finite and unpoisoned");
    CHECK(mnt.nan_count == 0 && mnt.inf_count == 0 && mnt.poison_bits == 0, "d: TF32 normal finite and unpoisoned");

    /* ---- Run 3: FDIT_MOGE2_CONVT_TF32=1 ALONE (all other envs unset) ---- */
    unset_env("FDIT_MOGE2_ATTN_TF32");
    unset_env("FDIT_MOGE2_GEMM_TF32");
    unset_env("FDIT_MOGE2_CONV3X3_TF32");
    set_env("FDIT_MOGE2_CONVT_TF32", "1");
    unset_env("FDIT_MOGE2_ENCPROJ_TF32");
    CU_CALL(cudaMemset(d_depth, 0xFF, (size_t)W * H * sizeof(float)));          /* poison */
    CU_CALL(cudaMemset(d_norm, 0xFF, (size_t)W * H * 3 * sizeof(float)));       /* poison */
    (void)time_infer(h, d_rgb, d_depth, d_norm, W, H);                          /* warm-up cycle */
    (void)time_infer(h, d_rgb, d_depth, d_norm, W, H);
    std::vector<float> h_depthC((size_t)W * H), h_normC((size_t)W * H * 3);
    CU_CALL(cudaMemcpy(h_depthC.data(), d_depth, h_depthC.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CU_CALL(cudaMemcpy(h_normC.data(), d_norm, h_normC.size() * sizeof(float), cudaMemcpyDeviceToHost));
    BadCensus cc = census(h_depthC.data(), h_depthC.size());
    BadCensus cnc = census(h_normC.data(), h_normC.size());
    CHECK(cc.nan_count == 0 && cc.inf_count == 0 && cc.poison_bits == 0, "d: CONVT-only depth finite and unpoisoned");
    CHECK(cnc.nan_count == 0 && cnc.inf_count == 0 && cnc.poison_bits == 0, "d: CONVT-only normal finite and unpoisoned");

    const double depth_cos = cosine_sim_f(h_depthB, h_depthT);
    const double norm_cos = cosine_sim_f(h_normB, h_normT);
    const double depth_cos_c = cosine_sim_f(h_depthB, h_depthC);
    const double norm_cos_c = cosine_sim_f(h_normB, h_normC);
    std::printf("  BF16 warm E2E median=%.2f ms | TF32 warm E2E median=%.2f ms\n", medB, medT);
    std::printf("  depth cosine=%.6f (need >=0.999), normal cosine=%.6f (need >=0.998) [BF16 vs TF32-all]\n",
                depth_cos, norm_cos);
    std::printf("  depth cosine=%.6f (need >=0.999), normal cosine=%.6f (need >=0.998) [BF16 vs CONVT-only]\n",
                depth_cos_c, norm_cos_c);
    CHECK(depth_cos >= 0.999, "d: depth_cosine >= 0.999 (BF16 vs TF32-all)");
    CHECK(norm_cos >= 0.998, "d: normal_cosine >= 0.998 (BF16 vs TF32-all)");
    CHECK(depth_cos_c >= 0.999, "d: depth_cosine >= 0.999 (BF16 vs CONVT-only)");
    CHECK(norm_cos_c >= 0.998, "d: normal_cosine >= 0.998 (BF16 vs CONVT-only)");

    /* Restore the default (all envs unset) before the leak cycles. */
    unset_env("FDIT_MOGE2_ATTN_TF32");
    unset_env("FDIT_MOGE2_GEMM_TF32");
    unset_env("FDIT_MOGE2_CONV3X3_TF32");
    unset_env("FDIT_MOGE2_CONVT_TF32");
    unset_env("FDIT_MOGE2_ENCPROJ_TF32");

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
    CHECK(leak_free, "d: 0 B VRAM leak across 3 create/infer/destroy cycles after warm-up");

    fdit_depth_moge2_destroy(h);
    if (d_rgb) (void)cudaFree(d_rgb);
    if (d_depth) (void)cudaFree(d_depth);
    if (d_norm) (void)cudaFree(d_norm);
}

/* ------------------------------------------------------------------ */

int main() {
    if (!has_gpu()) {
        std::printf("NO GPU available -- skipping FD-W27d MoGe-2 BF16 Convt2x2/EncProj tests.\n");
        return 0;
    }
    std::printf("== FD-W27d Pure-PTX BF16 Tensor-Core k_convt2x2_bf16 + k_enc_proj_bf16 verification ==\n");
    run_convt_integer_sweep();
    std::printf("   convt integer parity sweep done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_convt_fp_sweep();
    std::printf("   convt bf16-rounded parity sweep done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_convt_nan_isolation();
    std::printf("   convt NaN isolation done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_convt_graph_test();
    std::printf("   convt graph capture/replay done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_convt_benchmark();
    std::printf("   convt benchmark done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_encproj_integer_sweep();
    std::printf("   encproj integer parity sweep done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_encproj_fp_parity();
    std::printf("   encproj bf16-rounded parity done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_encproj_nan_isolation();
    std::printf("   encproj NaN isolation done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_encproj_graph_test();
    std::printf("   encproj graph capture/replay done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_encproj_benchmark();
    std::printf("   encproj benchmark done (fail=%d pass=%d)\n", g_fail, g_pass);
    test_live_e2e();
    std::printf("\nFD-W27d test_moge2_bf16_convt_encproj: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
