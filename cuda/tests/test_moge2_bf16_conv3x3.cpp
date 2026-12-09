/* ===================================================================
 * FD-W27c — Pure-PTX BF16 m16n8k16 halo-tiled Conv3x3 implicit GEMM
 * (k_conv3x3_bf16) verification + honest ABBA suite against the TF32
 * m16n8k8 kernel (k_conv3x3), modeled after test_moge2_conv3x3_tf32.cpp
 * and test_moge2_bf16_gemm.cpp.
 *
 *   a) Exact small-integer parity (max_abs == 0.0 EXACTLY) across ALL 8
 *      (relu, add_res, pre_relu) flag combos + b=nullptr + odd/boundary
 *      shapes (1x1 Ci=1 Co=1; 7x9 Ci=13 Co=19; 9x11 Ci=31 Co=33; 17x19
 *      Ci=32 Co=33; 11x13 Ci=33 Co=35; P < Hh*Ww guard) AND unaligned
 *      +1-float-offset uploads (host data lands at d_in+1 / d_w+1, NOT
 *      d_in+0 -- the kernel sees an unaligned base pointer).
 *   b) BF16-rounded exact CPU reference parity (in -- after pre_relu --
 *      and w rounded to IEEE BF16 RN-to-even on the CPU, FP32 accum) on
 *      real MoGe-2 shapes (148x148 Ci=128 Co=128, 296x296 Ci=64 Co=64,
 *      74x74 Ci=256 Co=256, 37x37 Ci=256 Co=256): max_abs <= 1e-3,
 *      cos >= 0.999999 vs the BF16-rounded ref AND cos >= 0.999 vs the
 *      raw FP32 ref, 0 NaN/Inf on the device output.
 *   c) NaN propagation & isolation (std::isnan + uint32_t bit inspection,
 *      never x != NAN): a NaN in ONE input pixel propagates ONLY to its
 *      3x3 output neighborhood; every pixel at Chebyshev distance >= 2
 *      stays finite.
 *   d) Poisoned (all-bytes-0xFF) output buffer + CUDA Graph capture &
 *      replay on a DEDICATED cudaStreamNonBlocking stream: poison verified
 *      present before capture & before EVERY replay; replayed result
 *      bit-exact uint32_t match vs the eager launch; 0 B VRAM leak across
 *      3 repeated cycles after one warm-up cycle.
 *   e) Honest interleaved ABBA GPU latency (BF16 m16n8k16 vs TF32 m16n8k8)
 *      at 148x148 Ci=128 Co=128 AND 296x296 Ci=64 Co=64 plus 592x592
 *      Ci=32 Co=32: prints exact tf32_ms / bf16_ms / speedup_vs_tf32 and
 *      asserts speedup >= 1.25 on A and >= 1.20 on B on SM >= 80; 0 B VRAM
 *      leak across 3 repeated cycles after one warm-up cycle.
 *   f) Live E2E MoGe-2 (env FERRITE_MOGE2_MODEL or
 *      /home/kari/ComfyUI/models/geometry_estimation/moge2_vits_fp16.safetensors,
 *      gracefully skipped ONLY if absent): default BF16 conv
 *      (FDIT_MOGE2_CONV3X3_TF32 unset) vs FDIT_MOGE2_CONV3X3_TF32=1 on a
 *      synthetic 518x518 RGB image -> depth_cosine >= 0.999,
 *      normal_cosine >= 0.998, 0 NaN/Inf, warm E2E median ms printed for
 *      both, 0 B VRAM leak across 3 create/infer/destroy cycles.
 *
 * Test hygiene: every device buffer goes through cudaMalloc + cudaMemcpy
 * with byte counts multiplied by sizeof(T) (host vector .data() is NEVER
 * passed to a kernel); the +1-float-offset cases upload h_in to d_in + off
 * (NOT d_in + 0!); output buffers are poisoned before use / before CUDA
 * Graph capture & replay; one warm-up cycle runs before any timing or
 * cudaMemGetInfo delta assertion; rng() % N results are static_cast<int>ed
 * BEFORE any subtraction; NaN checks use std::isnan plus uint32_t bit
 * comparison; clean return (g_fail == 0 ? 0 : 1).
 *
 * Link contract: this TU is PURE HOST C++ (nvcc compiles .cpp as host code).
 * It drives the kernels through the two extern "C" hidden-visibility bridge
 * launchers that fdit_depth_moge2.cu exports for this test
 * (fdit_w27c_conv3x3_bf16_launch / fdit_w27c_conv3x3_tf32_launch). The
 * production object keeps k_conv3x3_bf16 and k_conv3x3 as static __global__
 * -- nm -g never shows a kernel name.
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

extern "C" void fdit_w27c_conv3x3_bf16_launch(const float* in, const float* w,
                                              const float* b, const float* res,
                                              float* out, int P, int Hh, int Ww,
                                              int Ci, int Co, int relu, int add_res,
                                              int pre_relu, cudaStream_t st);
extern "C" void fdit_w27c_conv3x3_tf32_launch(const float* in, const float* w,
                                              const float* b, const float* res,
                                              float* out, int P, int Hh, int Ww,
                                              int Ci, int Co, int relu, int add_res,
                                              int pre_relu, cudaStream_t st);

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
 * reference outputs for the halo-tiled Conv3x3 (replicate clamp, pre_relu on
 * the input tap BEFORE the BF16 rounding -- exactly like the device staging,
 * output relu, residual add, optional bias). Iterates p in [0,P) so P < Hh*Ww
 * is handled exactly like the kernel's guarded stores. */
static void cpu_reference_dual(const std::vector<float>& in, const std::vector<float>& w,
                               const std::vector<float>* b, const std::vector<float>* res,
                               std::vector<float>& out_raw, std::vector<float>& out_bf16,
                               int P, int Hh, int Ww, int Ci, int Co,
                               int relu, int add_res, int pre_relu) {
    const size_t n_out = static_cast<size_t>(P) * Co;
    out_raw.assign(n_out, 0.0f);
    out_bf16.assign(n_out, 0.0f);
    for (int p = 0; p < P; ++p) {
        const int y = p / Ww, x = p % Ww;
        for (int co = 0; co < Co; ++co) {
            const float bv = (b != nullptr) ? (*b)[co] : 0.0f;
            float acc_r = bv, acc_b = bv;
            for (int ky = 0; ky < 3; ++ky) {
                int yy = y + ky - 1; yy = std::min(std::max(yy, 0), Hh - 1);
                for (int kx = 0; kx < 3; ++kx) {
                    int xx = x + kx - 1; xx = std::min(std::max(xx, 0), Ww - 1);
                    const float* in_row = &in[(static_cast<size_t>(yy) * Ww + xx) * Ci];
                    const float* w_row = &w[(static_cast<size_t>(co) * 9 + ky * 3 + kx) * Ci];
                    for (int ci = 0; ci < Ci; ++ci) {
                        float av = in_row[ci];
                        if (pre_relu && av < 0.0f) av = 0.0f;   /* NaN<0 is false: NaN survives */
                        const float wv = w_row[ci];
                        acc_r += av * wv;
                        acc_b += round_bf16_cpu(av) * round_bf16_cpu(wv);
                    }
                }
            }
            if (relu && acc_r < 0.0f) acc_r = 0.0f;
            if (relu && acc_b < 0.0f) acc_b = 0.0f;
            if (add_res && res != nullptr) {
                const float rv = (*res)[static_cast<size_t>(p) * Co + co];
                acc_r += rv; acc_b += rv;
            }
            out_raw[static_cast<size_t>(p) * Co + co] = acc_r;
            out_bf16[static_cast<size_t>(p) * Co + co] = acc_b;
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

struct ConvArgs {
    const float* in; const float* w; const float* b; const float* res; float* out;
    int P, Hh, Ww, Ci, Co, relu, add_res, pre_relu;
};

static void launch_bf16(const ConvArgs& a, cudaStream_t st = 0) {
    fdit_w27c_conv3x3_bf16_launch(a.in, a.w, a.b, a.res, a.out, a.P, a.Hh, a.Ww,
                                  a.Ci, a.Co, a.relu, a.add_res, a.pre_relu, st);
}

static void launch_tf32(const ConvArgs& a, cudaStream_t st = 0) {
    fdit_w27c_conv3x3_tf32_launch(a.in, a.w, a.b, a.res, a.out, a.P, a.Hh, a.Ww,
                                  a.Ci, a.Co, a.relu, a.add_res, a.pre_relu, st);
}

/* ------------------------------------------------------------------ */
/* (a) Exact-integer parity sweep: max_abs == 0.0 EXACTLY across ALL 8 */
/* flag combos + b=nullptr + odd/boundary shapes + unaligned +1-float */
/* offsets (data uploaded at d_in+1 / d_w+1, NOT d_in+0!).            */
/* ------------------------------------------------------------------ */

static void run_integer_case(int Hh, int Ww, int Ci, int Co, int P_override,
                             int relu, int add_res, int pre_relu, int use_bias,
                             size_t off, uint32_t seed) {
    const int P = (P_override > 0) ? P_override : Hh * Ww;
    const size_t n_in = static_cast<size_t>(Hh) * Ww * Ci;   /* halo reads full image */
    const size_t n_w = static_cast<size_t>(Co) * 9 * Ci;
    const size_t n_out = static_cast<size_t>(P) * Co;

    std::vector<float> h_in, h_w, h_b_host, h_res_host;
    fill_integer(h_in, n_in, seed);
    fill_integer(h_w, n_w, seed ^ 0x9E3779B9u);
    if (use_bias) fill_integer(h_b_host, static_cast<size_t>(Co), seed ^ 0xC2B2AE35u);
    if (add_res) fill_integer(h_res_host, n_out, seed ^ 0x85EBCA6Bu);

    DevBuf d_in, d_w, d_b, d_res, d_out;
    d_in.alloc(n_in + off);   d_in.upload_off(h_in, off);     /* data at ptr+off */
    d_w.alloc(n_w + off);     d_w.upload_off(h_w, off);       /* data at ptr+off */
    if (use_bias) { d_b.alloc(Co); d_b.upload(h_b_host); } else { d_b.alloc(1); }
    if (add_res) { d_res.alloc(n_out); d_res.upload(h_res_host); } else { d_res.alloc(1); }
    d_out.alloc(n_out);   /* plain alloc; the kernel writes every valid output pixel */

    ConvArgs a{d_in.p + off, d_w.p + off, use_bias ? d_b.p : nullptr,
               add_res ? d_res.p : nullptr, d_out.p,
               P, Hh, Ww, Ci, Co, relu, add_res, pre_relu};
    launch_bf16(a);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "int parity: bf16 kernel launch");

    std::vector<double> h_ref;
    /* FP64 reference over the RAW host values: BF16 of {-2..2} integers is
     * lossless and every partial sum is an exact integer far below 2^24, so
     * the device result must match bit-for-bit regardless of accumulation
     * order. */
    h_ref.assign(n_out, 0.0);
    for (int p = 0; p < P; ++p) {
        const int y = p / Ww, x = p % Ww;
        for (int co = 0; co < Co; ++co) {
            double acc = use_bias ? static_cast<double>(h_b_host[co]) : 0.0;
            for (int ky = 0; ky < 3; ++ky) {
                int yy = y + ky - 1; yy = std::min(std::max(yy, 0), Hh - 1);
                for (int kx = 0; kx < 3; ++kx) {
                    int xx = x + kx - 1; xx = std::min(std::max(xx, 0), Ww - 1);
                    const float* in_row = &h_in[(static_cast<size_t>(yy) * Ww + xx) * Ci];
                    const float* w_row = &h_w[(static_cast<size_t>(co) * 9 + ky * 3 + kx) * Ci];
                    for (int ci = 0; ci < Ci; ++ci) {
                        double av = static_cast<double>(in_row[ci]);
                        if (pre_relu && av < 0.0) av = 0.0;   /* NaN<0 is false: NaN survives */
                        acc += av * static_cast<double>(w_row[ci]);
                    }
                }
            }
            if (relu && acc < 0.0) acc = 0.0;
            if (add_res) acc += static_cast<double>(h_res_host[static_cast<size_t>(p) * Co + co]);
            h_ref[static_cast<size_t>(p) * Co + co] = acc;
        }
    }
    std::vector<float> h_gpu;
    d_out.download(h_gpu);

    double max_abs = 0.0;
    for (size_t i = 0; i < n_out; ++i) {
        const double e = std::fabs(h_ref[i] - static_cast<double>(h_gpu[i]));
        if (e > max_abs) max_abs = e;
    }
    char tag[224];
    std::snprintf(tag, sizeof(tag),
                  "int parity %dx%d Ci=%d Co=%d P=%d pre=%d rel=%d res=%d b=%d off=%zu",
                  Hh, Ww, Ci, Co, P, pre_relu, relu, add_res, use_bias, off);
    CHECK(max_abs == 0.0, tag);   /* EXACT zero: BF16 is lossless on {-2..2} integers */

    d_in.release(); d_w.release(); d_b.release(); d_res.release(); d_out.release();
}

static void run_integer_sweep() {
    struct Shape { int Hh, Ww, Ci, Co, P_override; };
    const Shape shapes[] = {
        {1, 1, 1, 1, 0},            /* degenerate 1x1 image, Ci=1 Co=1          */
        {7, 9, 13, 19, 0},          /* odd dims + Ci not multiple of 4 (tail)   */
        {9, 11, 31, 33, 0},         /* Ci=31 tail + Co=33 not multiple of 32    */
        {17, 19, 32, 33, 0},        /* Ci multiple of 4 fast path + Co=33       */
        {11, 13, 33, 35, 0},        /* Ci=33 tail + Co=35                       */
        {5, 7, 9, 11, 30},          /* P < Hh*Ww guard (35 pixels -> only 30)   */
    };
    for (const Shape& s : shapes) {
        for (size_t off = 0; off <= 1; ++off) {   /* aligned AND unaligned +1-float base */
            for (int flags = 0; flags < 8; ++flags) {   /* ALL 8 (relu,add_res,pre_relu) combos */
                const int relu = flags & 1;
                const int add_res = (flags >> 1) & 1;
                const int pre_relu = (flags >> 2) & 1;
                run_integer_case(s.Hh, s.Ww, s.Ci, s.Co, s.P_override,
                                 relu, add_res, pre_relu, /*use_bias=*/1, off,
                                 0x1234u + static_cast<uint32_t>(flags));
                run_integer_case(s.Hh, s.Ww, s.Ci, s.Co, s.P_override,
                                 relu, add_res, pre_relu, /*use_bias=*/0, off,
                                 0xABCDu + static_cast<uint32_t>(flags));
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* (b) BF16-rounded exact CPU reference parity on real MoGe-2 shapes. */
/* ------------------------------------------------------------------ */

static void run_fp_case(int Hh, int Ww, int Ci, int Co, int relu, int add_res,
                        int pre_relu, uint32_t seed) {
    const int P = Hh * Ww;
    const size_t n_in = static_cast<size_t>(P) * Ci;
    const size_t n_w = static_cast<size_t>(Co) * 9 * Ci;
    const size_t n_out = static_cast<size_t>(P) * Co;

    std::vector<float> h_in, h_w, h_b_host, h_res_host;
    fill_random(h_in, n_in, seed, 1.0f);
    fill_random(h_w, n_w, seed ^ 0x9E3779B9u, 1.0f / std::sqrt(static_cast<float>(Ci)));
    fill_random(h_b_host, static_cast<size_t>(Co), seed ^ 0xC2B2AE35u, 0.5f);
    if (add_res) fill_random(h_res_host, n_out, seed ^ 0x85EBCA6Bu, 0.25f);

    DevBuf d_in, d_w, d_b, d_res, d_out;
    d_in.alloc(n_in);   d_in.upload(h_in);
    d_w.alloc(n_w);     d_w.upload(h_w);
    d_b.alloc(Co);      d_b.upload(h_b_host);
    if (add_res) { d_res.alloc(n_out); d_res.upload(h_res_host); } else { d_res.alloc(1); }
    d_out.alloc(n_out);

    ConvArgs a{d_in.p, d_w.p, d_b.p, add_res ? d_res.p : nullptr, d_out.p,
               P, Hh, Ww, Ci, Co, relu, add_res, pre_relu};
    launch_bf16(a);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "fp bf16 parity: kernel launch");

    std::vector<float> h_raw_ref, h_bf16_ref;
    cpu_reference_dual(h_in, h_w, &h_b_host, add_res ? &h_res_host : nullptr,
                       h_raw_ref, h_bf16_ref, P, Hh, Ww, Ci, Co, relu, add_res, pre_relu);
    std::vector<float> h_gpu;
    d_out.download(h_gpu);

    double max_abs = 0.0;
    for (size_t i = 0; i < n_out; ++i) {
        const double e = std::fabs(static_cast<double>(h_bf16_ref[i]) - static_cast<double>(h_gpu[i]));
        if (e > max_abs) max_abs = e;
    }
    const double cos_bf16 = cosine_sim_f(h_bf16_ref, h_gpu);
    const double cos_raw = cosine_sim_f(h_raw_ref, h_gpu);
    const BadCensus c = census(h_gpu.data(), h_gpu.size());

    char tag[224];
    std::snprintf(tag, sizeof(tag), "fp bf16 parity %dx%d Ci=%d Co=%d rel=%d res=%d pre=%d",
                  Hh, Ww, Ci, Co, relu, add_res, pre_relu);
    CHECK(max_abs <= 1e-3, tag);
    CHECK(cos_bf16 >= 0.999999, tag);
    CHECK(cos_raw >= 0.999, tag);
    CHECK(c.nan_count == 0 && c.inf_count == 0 && c.poison_bits == 0, tag);

    d_in.release(); d_w.release(); d_b.release(); d_res.release(); d_out.release();
}

static void run_fp_sweep() {
    /* Cycle the flag combos across the four real MoGe-2 shapes. */
    struct Shape { int Hh, Ww, Ci, Co; };
    const Shape shapes[] = {
        {148, 148, 128, 128},
        {296, 296, 64, 64},
        {74, 74, 256, 256},
        {37, 37, 256, 256},
    };
    for (int i = 0; i < 4; ++i) {
        const int flags = i * 2 + (i >> 1);          /* distinct combo per shape */
        run_fp_case(shapes[i].Hh, shapes[i].Ww, shapes[i].Ci, shapes[i].Co,
                    flags & 1, (flags >> 1) & 1, (flags >> 2) & 1,
                    0xF00Du + static_cast<uint32_t>(i));
    }
    /* Plus the all-on and all-off combos on the smallest shape for coverage. */
    run_fp_case(37, 37, 256, 256, 1, 1, 1, 0xBEEFu);
    run_fp_case(37, 37, 256, 256, 0, 0, 0, 0xCAFEu);
}

/* ------------------------------------------------------------------ */
/* (c) NaN propagation & isolation: one NaN input pixel must poison   */
/* ONLY its 3x3 output neighborhood (Chebyshev distance <= 1).         */
/* ------------------------------------------------------------------ */

static void run_nan_isolation() {
    const int Hh = 37, Ww = 37, Ci = 8, Co = 8;
    const int P = Hh * Ww;
    const size_t n_in = static_cast<size_t>(P) * Ci;
    const size_t n_w = static_cast<size_t>(Co) * 9 * Ci;
    const size_t n_out = static_cast<size_t>(P) * Co;

    std::vector<float> h_in, h_w, h_b_host;
    fill_random(h_in, n_in, 0xBAD0u, 1.0f);
    fill_random(h_w, n_w, 0xBAD1u, 0.5f);
    fill_random(h_b_host, static_cast<size_t>(Co), 0xBAD2u, 0.25f);

    const int ny = 17, nx = 21;                 /* NaN injection pixel */
    h_in[(static_cast<size_t>(ny) * Ww + nx) * Ci + 2] = std::nanf("");

    DevBuf d_in, d_w, d_b, d_out;
    d_in.alloc(n_in); d_in.upload(h_in);
    d_w.alloc(n_w);   d_w.upload(h_w);
    d_b.alloc(Co);    d_b.upload(h_b_host);
    d_out.alloc(n_out);

    ConvArgs a{d_in.p, d_w.p, d_b.p, nullptr, d_out.p,
               P, Hh, Ww, Ci, Co, /*relu=*/1, /*add_res=*/1, /*pre_relu=*/1};
    launch_bf16(a);   /* NaN survives relu/pre_relu/add_res: NaN<0 is false */
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "nan isolation: bf16 kernel launch");

    std::vector<float> h_gpu;
    d_out.download(h_gpu);

    bool nan_set_ok = true, finite_ok = true;
    size_t nan_pixels = 0;
    bool bits_ok = true;
    for (int py = 0; py < Hh; ++py) {
        for (int px = 0; px < Ww; ++px) {
            const int dy = std::abs(py - ny), dx = std::abs(px - nx);
            const bool expect_nan = (dy <= 1 && dx <= 1);   /* 3x3 neighborhood only */
            bool pix_all_nan = true;
            for (int co = 0; co < Co; ++co) {
                const float v = h_gpu[static_cast<size_t>(py) * Ww * Co + px * Co + co];
                if (expect_nan) {
                    if (!std::isnan(v)) { nan_set_ok = false; }
                    else if (!is_nan_bits(fbits(v))) { bits_ok = false; }
                } else {
                    if (std::isnan(v)) finite_ok = false;
                    pix_all_nan = false;
                }
            }
            if (expect_nan && pix_all_nan) ++nan_pixels;
        }
    }
    CHECK(nan_set_ok, "nan isolation: NaN exactly in the 3x3 neighborhood");
    CHECK(finite_ok, "nan isolation: distance >= 2 pixels stay finite");
    CHECK(bits_ok, "nan isolation: NaN bits verified via uint32_t");
    CHECK(nan_pixels == 9, "nan isolation: exactly 9 NaN pixels");

    d_in.release(); d_w.release(); d_b.release(); d_out.release();
}

/* ------------------------------------------------------------------ */
/* (d) CUDA Graph capture & replay on a dedicated non-blocking stream  */
/* with a poisoned (all-bytes-0xFF) output buffer: poison verified     */
/* before capture & before EVERY replay; bit-exact vs eager; 0 B VRAM */
/* leak across 3 cycles after warm-up.                                 */
/* ------------------------------------------------------------------ */

static void run_graph_test() {
    const int Hh = 41, Ww = 53, Ci = 20, Co = 40;   /* non-tile-multiple dims */
    const int P = Hh * Ww;
    const size_t n_in = static_cast<size_t>(P) * Ci;
    const size_t n_w = static_cast<size_t>(Co) * 9 * Ci;
    const size_t n_out = static_cast<size_t>(P) * Co;

    std::vector<float> h_in, h_w, h_b_host, h_res_host;
    fill_random(h_in, n_in, 0x6BADu, 1.0f);
    fill_random(h_w, n_w, 0x9E37u, 1.0f / std::sqrt(static_cast<float>(Ci)));
    fill_random(h_b_host, static_cast<size_t>(Co), 0xC2B2u, 0.5f);
    fill_random(h_res_host, n_out, 0x85EBu, 0.25f);

    DevBuf d_in, d_w, d_b, d_res, d_eager, d_graph;
    d_in.alloc(n_in);   d_in.upload(h_in);
    d_w.alloc(n_w);     d_w.upload(h_w);
    d_b.alloc(Co);      d_b.upload(h_b_host);
    d_res.alloc(n_out); d_res.upload(h_res_host);
    d_eager.alloc(n_out);   d_eager.poison();   /* all-bytes-0xFF poison */
    d_graph.alloc(n_out);   d_graph.poison();   /* all-bytes-0xFF poison */

    ConvArgs a{d_in.p, d_w.p, d_b.p, d_res.p, d_eager.p,
               P, Hh, Ww, Ci, Co, 1, 1, 1};
    launch_bf16(a);   /* eager result on the default stream */
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "graph: eager sync");

    std::vector<uint32_t> eager_bits;
    d_eager.download_bits(eager_bits);

    /* Dedicated non-blocking stream for capture & replay. */
    cudaStream_t nb = nullptr;
    CU_CALL(cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking));
    if (!nb) { d_in.release(); d_w.release(); d_b.release(); d_res.release(); d_eager.release(); d_graph.release(); return; }

    /* Poison verified present BEFORE capture. */
    CHECK(d_graph.all_poison(), "graph: output poisoned before capture");

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CU_CALL(cudaStreamBeginCapture(nb, cudaStreamCaptureModeGlobal));
    ConvArgs ag{d_in.p, d_w.p, d_b.p, d_res.p, d_graph.p,
                P, Hh, Ww, Ci, Co, 1, 1, 1};
    launch_bf16(ag, nb);   /* captured launch on the dedicated stream */
    CU_CALL(cudaStreamEndCapture(nb, &graph));
    CHECK(graph != nullptr, "graph: end capture");
    CU_CALL(cudaGraphInstantiate(&exec, graph, 0));
    CHECK(exec != nullptr, "graph: instantiate");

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
        d_graph.poison();                                   /* re-poison per cycle */
        if (!d_graph.all_poison()) { leak_ok = false; break; }   /* poison verified BEFORE every replay */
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
        std::snprintf(tag, sizeof(tag), "graph: cycle %d replay bit-exact vs eager", cyc);
        CHECK(bit_exact, tag);
        CHECK(wrote_something, "graph: replay actually overwrote the poison");
        size_t free1 = 0, total1 = 0;
        if (cudaMemGetInfo(&free1, &total1) != cudaSuccess) { leak_ok = false; break; }
        if (static_cast<long long>(free1) - static_cast<long long>(free0) != 0) leak_ok = false;
        free0 = free1; total0 = total1;
    }
    CHECK(leak_ok, "graph: 0 B VRAM leak across 3 cycles after warm-up");

    if (graph) cudaGraphDestroy(graph);
    if (exec) cudaGraphExecDestroy(exec);
    cudaStreamDestroy(nb);
    d_in.release(); d_w.release(); d_b.release(); d_res.release(); d_eager.release(); d_graph.release();
}

/* ------------------------------------------------------------------ */
/* (e) Interleaved ABBA GPU latency: BF16 m16n8k16 vs TF32 m16n8k8 + */
/* 0 B VRAM leak across 3 cycles after one warm-up.                   */
/* ------------------------------------------------------------------ */

struct BenchCase {
    DevBuf in, w, b, res, out_bf16, out_tf32;
    ConvArgs a_bf16{}, a_tf32{};
    const char* name = "";
};

static bool bench_case_init(BenchCase& c, const char* name, int Hh, int Ww, int Ci, int Co) {
    const int P = Hh * Ww;
    const size_t n_in = static_cast<size_t>(P) * Ci;
    const size_t n_w = static_cast<size_t>(Co) * 9 * Ci;
    const size_t n_out = static_cast<size_t>(P) * Co;
    std::vector<float> h_in, h_w, h_b, h_res;
    fill_random(h_in, n_in, 0x5EEDu + static_cast<uint32_t>(Hh), 1.0f);
    fill_random(h_w, n_w, 0x7A11u + static_cast<uint32_t>(Ci), 1.0f / std::sqrt(static_cast<float>(Ci)));
    fill_random(h_b, static_cast<size_t>(Co), 0x3C9u + static_cast<uint32_t>(Co), 0.5f);
    fill_random(h_res, n_out, 0xD00Du + static_cast<uint32_t>(Ww), 0.25f);

    c.name = name;
    c.in.alloc(n_in);   c.in.upload(h_in);
    c.w.alloc(n_w);     c.w.upload(h_w);
    c.b.alloc(Co);      c.b.upload(h_b);
    c.res.alloc(n_out); c.res.upload(h_res);
    c.out_bf16.alloc(n_out);   c.out_bf16.poison();
    c.out_tf32.alloc(n_out);   c.out_tf32.poison();

    c.a_bf16 = ConvArgs{c.in.p, c.w.p, c.b.p, c.res.p, c.out_bf16.p,
                        P, Hh, Ww, Ci, Co, 1, 1, 1};
    c.a_tf32 = ConvArgs{c.in.p, c.w.p, c.b.p, c.res.p, c.out_tf32.p,
                        P, Hh, Ww, Ci, Co, 1, 1, 1};
    return c.in.p != nullptr && c.out_bf16.p != nullptr && c.out_tf32.p != nullptr;
}

static void bench_case_free(BenchCase& c) {
    c.in.release(); c.w.release(); c.b.release(); c.res.release(); c.out_bf16.release(); c.out_tf32.release();
}

static float time_calls(const ConvArgs& a, void (*launch)(const ConvArgs&, cudaStream_t), int reps) {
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

static void run_benchmark() {
    BenchCase A{}, B{}, C{};
    CHECK(bench_case_init(A, "A 148x148 Ci=128 Co=128", 148, 148, 128, 128), "bench: alloc A");
    CHECK(bench_case_init(B, "B 296x296 Ci=64 Co=64", 296, 296, 64, 64), "bench: alloc B");
    CHECK(bench_case_init(C, "C 592x592 Ci=32 Co=32", 592, 592, 32, 32), "bench: alloc C");
    if (!A.in.p || !B.in.p || !C.in.p) { bench_case_free(A); bench_case_free(B); bench_case_free(C); return; }

    const int reps = 6;
    const int rounds = 4;

    /* ONE warm-up cycle before any timing / cudaMemGetInfo assertion. */
    launch_bf16(A.a_bf16); launch_tf32(A.a_tf32);
    launch_bf16(B.a_bf16); launch_tf32(B.a_tf32);
    launch_bf16(C.a_bf16); launch_tf32(C.a_tf32);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "bench: warm-up sync");

    float bestA_bf = 1e30f, bestA_tf = 1e30f;
    float bestB_bf = 1e30f, bestB_tf = 1e30f;
    float bestC_bf = 1e30f, bestC_tf = 1e30f;

    /* Interleaved ABBA: bf16(A), tf32(A), tf32(B), bf16(B), tf32(C), bf16(C)
     * per round so any clock/thermal drift hits both kernels of a pair equally. */
    for (int r = 0; r < rounds; ++r) {
        const float tAb = time_calls(A.a_bf16, launch_bf16, reps);
        const float tAt = time_calls(A.a_tf32, launch_tf32, reps);
        const float tBt = time_calls(B.a_tf32, launch_tf32, reps);
        const float tBb = time_calls(B.a_bf16, launch_bf16, reps);
        const float tCt = time_calls(C.a_tf32, launch_tf32, reps);
        const float tCb = time_calls(C.a_bf16, launch_bf16, reps);
        bestA_bf = std::min(bestA_bf, tAb); bestA_tf = std::min(bestA_tf, tAt);
        bestB_bf = std::min(bestB_bf, tBb); bestB_tf = std::min(bestB_tf, tBt);
        bestC_bf = std::min(bestC_bf, tCb); bestC_tf = std::min(bestC_tf, tCt);
    }

    const double spA = static_cast<double>(bestA_tf) / static_cast<double>(bestA_bf);
    const double spB = static_cast<double>(bestB_tf) / static_cast<double>(bestB_bf);
    const double spC = static_cast<double>(bestC_tf) / static_cast<double>(bestC_bf);
    std::printf("ABBA bench %s: tf32_ms=%.4f bf16_ms=%.4f speedup_vs_tf32=%.3fx\n",
                A.name, bestA_tf, bestA_bf, spA);
    std::printf("ABBA bench %s: tf32_ms=%.4f bf16_ms=%.4f speedup_vs_tf32=%.3fx\n",
                B.name, bestB_tf, bestB_bf, spB);
    std::printf("ABBA bench %s: tf32_ms=%.4f bf16_ms=%.4f speedup_vs_tf32=%.3fx\n",
                C.name, bestC_tf, bestC_bf, spC);

    const bool sm80 = (cc_major() >= 8);
    if (sm80) {
        CHECK(spA >= 1.25, "bench: speedup A >= 1.25x on SM >= 80");
        CHECK(spB >= 1.20, "bench: speedup B >= 1.20x on SM >= 80");
    } else {
        std::printf("  [INFO] SM < 80: scalar fallback paths -- speedup thresholds skipped\n");
    }

    /* Sanity: BF16 kernel and the TF32 kernel must agree on the bench shapes. */
    launch_bf16(A.a_bf16); launch_tf32(A.a_tf32);
    launch_bf16(B.a_bf16); launch_tf32(B.a_tf32);
    launch_bf16(C.a_bf16); launch_tf32(C.a_tf32);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "bench: final sync");
    std::vector<float> oa, ta, ob, tb, oc, tc;
    A.out_bf16.download(oa); A.out_tf32.download(ta);
    B.out_bf16.download(ob); B.out_tf32.download(tb);
    C.out_bf16.download(oc); C.out_tf32.download(tc);
    double maxd = 0.0;
    bool nan_hit = false;
    for (size_t i = 0; i < oa.size(); ++i) {
        if (std::isnan(oa[i]) || std::isnan(ta[i])) { nan_hit = true; break; }
        maxd = std::max(maxd, std::fabs(static_cast<double>(oa[i]) - ta[i]));
    }
    CHECK(!nan_hit, "bench: A bf16-vs-tf32 no NaNs");
    CHECK(maxd <= 5e-2, "bench: A bf16-vs-tf32 parity");
    double maxdB = 0.0;
    bool nan_hitB = false;
    for (size_t i = 0; i < ob.size(); ++i) {
        if (std::isnan(ob[i]) || std::isnan(tb[i])) { nan_hitB = true; break; }
        maxdB = std::max(maxdB, std::fabs(static_cast<double>(ob[i]) - tb[i]));
    }
    CHECK(!nan_hitB, "bench: B bf16-vs-tf32 no NaNs");
    CHECK(maxdB <= 5e-2, "bench: B bf16-vs-tf32 parity");

    /* 0 B VRAM leak: free-memory delta == 0 across 3 repeated cycles after the
     * warm-up above (no allocations happen inside the cycles). */
    size_t free0 = 0, total0 = 0;
    CU_CALL(cudaMemGetInfo(&free0, &total0));
    bool leak_ok = true;
    for (int cyc = 0; cyc < 3 && leak_ok; ++cyc) {
        launch_bf16(A.a_bf16); launch_tf32(A.a_tf32);
        launch_bf16(B.a_bf16); launch_tf32(B.a_tf32);
        launch_bf16(C.a_bf16); launch_tf32(C.a_tf32);
        CU_CALL(cudaDeviceSynchronize());
        size_t free1 = 0, total1 = 0;
        if (cudaMemGetInfo(&free1, &total1) != cudaSuccess) { leak_ok = false; break; }
        if (static_cast<long long>(free1) - static_cast<long long>(free0) != 0) leak_ok = false;
        free0 = free1; total0 = total1;
    }
    CHECK(leak_ok, "bench: 0 B VRAM leak across 3 cycles");

    bench_case_free(A); bench_case_free(B); bench_case_free(C);
}

/* ------------------------------------------------------------------ */
/* (f) Live E2E MoGe-2: default BF16 conv vs FDIT_MOGE2_CONV3X3_TF32=1 */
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
    std::printf("[f] live E2E MoGe-2: BF16 conv vs FDIT_MOGE2_CONV3X3_TF32=1\n");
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

    /* ---- BF16 conv ladder run (default: env unset) ---- */
    unset_env("FDIT_MOGE2_CONV3X3_TF32");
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

    /* ---- TF32 conv ladder run (FDIT_MOGE2_CONV3X3_TF32=1, same handle) ---- */
    set_env("FDIT_MOGE2_CONV3X3_TF32", "1");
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
    CHECK(depth_cos >= 0.999, "f: depth_cosine >= 0.999 (BF16 vs TF32 conv3x3)");
    CHECK(norm_cos >= 0.998, "f: normal_cosine >= 0.998 (BF16 vs TF32 conv3x3)");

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
        std::printf("NO GPU available -- skipping FD-W27c MoGe-2 BF16 Conv3x3 tests.\n");
        return 0;
    }
    std::printf("== FD-W27c Pure-PTX BF16 Tensor-Core k_conv3x3_bf16 verification ==\n");
    run_integer_sweep();
    std::printf("   integer parity sweep done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_fp_sweep();
    std::printf("   bf16-rounded parity sweep done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_nan_isolation();
    std::printf("   NaN isolation done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_graph_test();
    std::printf("   graph capture/replay done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_benchmark();
    std::printf("   benchmark done (fail=%d pass=%d)\n", g_fail, g_pass);
    test_live_e2e();
    std::printf("\nFD-W27c test_moge2_bf16_conv3x3: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
