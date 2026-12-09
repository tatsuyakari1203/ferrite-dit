/* ===================================================================
 * FD-W28a — Pure-PTX BF16 m16n8k16 halo-tiled zero-im2col Conv3x3
 * implicit GEMM (k_ben3_conv3x3_bf16) verification + honest ABBA suite
 * for the BEN3 decoder (cuda/src/fdit_ben3.cu).
 *
 *   a) Exact-integer parity sweep (max_abs == 0.0 EXACTLY vs an FP64 golden
 *      reference) across Ci in {16,32,48,64,128,256}, Co in {16,32,48,64},
 *      H,W in {1,7,8,15,16,17,32,33,64} (non-multiples of the 32x8x16 tile +
 *      small boundary cases), ALL 4 (relu_in, relu_out) combos and nullable
 *      bias=nullptr vs non-null bias. BF16 of {-2..2} integers is lossless
 *      and every partial sum is an exact integer far below 2^24, so the
 *      Tensor-Core FP32 accumulation must match bit-for-bit.
 *   b) BF16-rounded random parity sweep on the real BEN3 Conv3x3 shapes
 *      (32x32 256->256, 64x64 256->256, 128x128 256->256, 256x256 256->256,
 *      512x512 256->128, 1024x1024 64->64, 1024x1024 64->32) with both
 *      relu_in={0,1} and relu_out={0,1}: cosine >= 0.99999 vs the BF16-
 *      rounded FP32-accumulation reference AND max_abs_err within the BF16
 *      rounding budget; full-output NaN/Inf/poison census == 0. Large frames
 *      evaluate a border-inclusive strided row subset for the reference
 *      (the device output itself is always fully checked by the census).
 *   c) NaN isolation: with relu_in=1 and relu_out=1 a NaN input pixel stays
 *      NaN IN PLACE and poisons ONLY its 3x3 output neighborhood (interior
 *      AND frame-corner injection); every pixel at Chebyshev distance >= 2
 *      stays finite; zero-padding at frame borders never reads OOB (the
 *      exact-parity sweep's 1x1 / border cases pin the zero-pad semantics).
 *   d) CUDA Graph capture & replay on a DEDICATED cudaStreamNonBlocking
 *      stream with a poisoned (all-bytes-0xFF) output buffer: poison verified
 *      present before capture & before EVERY replay; replayed result is a
 *      bit-exact uint32_t match vs the eager launch; 0 B VRAM leak across 3
 *      repeated cycles after one warm-up cycle.
 *   e) Microkernel ABBA timing on 1024x1024 64->64, 1024x1024 64->32,
 *      512x512 256->128 and 256x256 256->256: interleaved A/B event blocks
 *      with alternating order per round so clock/thermal drift hits both
 *      halves equally; prints warm median ms + GFLOP/s for both halves.
 *   f) Live BEN3 E2E ABBA benchmark & parity (skipped gracefully when no
 *      checkpoint is found): FDIT_BEN3_CONV3X3_LEGACY=0 (new BF16 implicit-
 *      GEMM default) vs FDIT_BEN3_CONV3X3_LEGACY=1 (legacy k_col_build_coal_
 *      bf16 + cublasLt + k_bias_relu ladder) on a synthetic 1024x1024 RGB
 *      image -> alpha cosine >= 0.9995, mae <= 0.002, 0 NaN/Inf, warm median
 *      ms printed for both + speedup, and 0 B VRAM leak across 3 repeated
 *      create/infer/destroy cycles after one warm-up cycle. Model path: argv[1],
 *      $FDIT_BEN3_MODEL, or standard relative/cache candidates built from $HOME.
 *
 * Test hygiene: every device buffer goes through cudaMalloc + cudaMemcpy with
 * byte counts multiplied by sizeof(T) (host vector .data() is NEVER passed to
 * a kernel); device output buffers are poisoned (cudaMemset / all-bytes-0xFF
 * uploads) before use and before CUDA Graph capture & replay; ONE warm-up
 * cycle runs before any timing or cudaMemGetInfo delta assertion; rng() % N
 * results are static_cast<int>'ed BEFORE any subtraction; NaN checks use
 * std::isnan plus uint32_t bit comparison (never x != NAN); clean return
 * (g_fail == 0 ? 0 : 1).
 *
 * Link contract: this TU is PURE HOST C++ (nvcc compiles .cpp as host code).
 * It drives the kernel through the ONE extern "C" hidden+weak bridge launcher
 * that fdit_ben3.cu exports for this test (ben3_w28a_conv3x3_bf16_launch). The
 * production object keeps k_ben3_conv3x3_bf16 as a static __global__ -- nm -g
 * never shows a kernel name and libferrite_dit.so keeps its exact dynamic
 * export count (zero public C ABI changes).
 */

#include "fdit_ben3.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

extern "C" void ben3_w28a_conv3x3_bf16_launch(const float* src, const __nv_bfloat16* w_bf16,
                                              const float* bias, float* dst,
                                              int Ci, int Hh, int Ww, int Co,
                                              int relu_in, int relu_out, cudaStream_t st);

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
/* Device buffers: cudaMalloc + cudaMemcpy only (host .data() never      */
/* reaches a kernel); every byte count multiplied by sizeof(T).        */
/* ------------------------------------------------------------------ */

struct DevBuf {
    float* p = nullptr;
    size_t n = 0;                       /* floats */

    void alloc(size_t count) { n = count; CU_CALL(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(float))); }
    void upload(const std::vector<float>& h) {          /* bytes = count * sizeof(float) */
        CU_CALL(cudaMemcpy(p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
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

struct DevBufBf16 {
    __nv_bfloat16* p = nullptr;
    size_t n = 0;                       /* bf16 elements */

    void alloc(size_t count) { n = count; CU_CALL(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(__nv_bfloat16))); }
    void upload(const std::vector<__nv_bfloat16>& h) {   /* bytes = count * sizeof(__nv_bfloat16) */
        CU_CALL(cudaMemcpy(p, h.data(), h.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }
    void release() { if (p) CU_CALL(cudaFree(p)); p = nullptr; n = 0; }
};

/* ------------------------------------------------------------------ */
/* CPU references                                                       */
/* ------------------------------------------------------------------ */

/* IEEE BF16 round-to-nearest-even of one FP32 value, returned as the FP32
 * number with the low mantissa bits zeroed (exactly what cvt.rn.bf16x2.f32
 * produces on the device). NaN payloads survive the round-trip. */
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

/* Host-side FP32 -> __nv_bfloat16 with the same RN-to-even rounding. */
static __nv_bfloat16 f32_to_bf16_host(float x) {
    uint32_t b = 0;
    std::memcpy(&b, &x, sizeof(b));
    const uint32_t lsb = (b >> 16) & 1u;
    b += 0x7FFFu + lsb;
    const uint16_t u = static_cast<uint16_t>(b >> 16);
    const __nv_bfloat16_raw r{u};
    return __nv_bfloat16(r);
}

/* FP64 golden reference over RAW host values for the integer sweep: NCHW src
 * [Ci,Hh,Ww], weights [Co,Ci,9] (tap = ky*3+kx), ZERO padding, relu_in clamp
 * before the multiply, FP32 bias init, relu_out clamp. Iterates every pixel. */
static void cpu_ref_fp64(const std::vector<float>& src, const std::vector<float>& w,
                         const std::vector<float>* bias, std::vector<double>& out,
                         int Hh, int Ww, int Ci, int Co, int relu_in, int relu_out) {
    const size_t HW = static_cast<size_t>(Hh) * Ww;
    out.assign(HW * static_cast<size_t>(Co), 0.0);
    for (int co = 0; co < Co; ++co) {
        for (int y = 0; y < Hh; ++y) {
            for (int x = 0; x < Ww; ++x) {
                double acc = bias ? static_cast<double>((*bias)[co]) : 0.0;
                for (int ky = 0; ky < 3; ++ky) {
                    const int iy = y + ky - 1;
                    if (iy < 0 || iy >= Hh) continue;               /* zero padding */
                    for (int kx = 0; kx < 3; ++kx) {
                        const int ix = x + kx - 1;
                        if (ix < 0 || ix >= Ww) continue;           /* zero padding */
                        const int tap = ky * 3 + kx;
                        for (int ci = 0; ci < Ci; ++ci) {
                            double av = static_cast<double>(src[static_cast<size_t>(ci) * HW + static_cast<size_t>(iy) * Ww + ix]);
                            if (relu_in && av < 0.0) av = 0.0;      /* NaN<0 is false: NaN survives */
                            acc += av * static_cast<double>(w[(static_cast<size_t>(co) * Ci + ci) * 9 + tap]);
                        }
                    }
                }
                if (relu_out && acc < 0.0) acc = 0.0;
                out[static_cast<size_t>(co) * HW + static_cast<size_t>(y) * Ww + x] = acc;
            }
        }
    }
}

/* BF16-rounded FP32-accumulation reference over a strided row subset: inputs
 * and weights are pre-rounded (round_bf16_cpu), relu_in already applied to the
 * input array BEFORE rounding (exactly like the device staging), bias added at
 * accumulator init, relu_out clamped after. Output layout NCHW [Co,Hh,Ww]; only
 * the rows listed in `rows` are filled. Inner loop runs contiguously over x. */
static void cpu_ref_bf16_rows(const std::vector<float>& in_r, const std::vector<float>& w_r,
                              const std::vector<float>* bias, std::vector<float>& out_ref,
                              const std::vector<int>& rows, int Hh, int Ww, int Ci, int Co, int relu_out) {
    const size_t HW = static_cast<size_t>(Hh) * Ww;
    out_ref.assign(HW * static_cast<size_t>(Co), 0.0f);
    for (int co = 0; co < Co; ++co) {
        for (int y : rows) {
            float* acc = &out_ref[static_cast<size_t>(co) * HW + static_cast<size_t>(y) * Ww];
            const float bv = bias ? (*bias)[co] : 0.0f;
            for (int x = 0; x < Ww; ++x) acc[x] = bv;
            for (int ky = 0; ky < 3; ++ky) {
                const int iy = y + ky - 1;
                if (iy < 0 || iy >= Hh) continue;                   /* zero padding */
                for (int kx = 0; kx < 3; ++kx) {
                    const int tap = ky * 3 + kx;
                    for (int ci = 0; ci < Ci; ++ci) {
                        const float wv = w_r[(static_cast<size_t>(co) * Ci + ci) * 9 + tap];
                        const float* in_row = &in_r[static_cast<size_t>(ci) * HW + static_cast<size_t>(iy) * Ww];
                        for (int x = 0; x < Ww; ++x) {
                            const int ix = x + kx - 1;
                            if (ix < 0 || ix >= Ww) continue;       /* zero padding */
                            acc[x] += in_row[ix] * wv;
                        }
                    }
                }
            }
        }
        if (relu_out) {
            for (int y : rows) {
                float* acc = &out_ref[static_cast<size_t>(co) * HW + static_cast<size_t>(y) * Ww];
                for (int x = 0; x < Ww; ++x) if (acc[x] < 0.0f) acc[x] = 0.0f;
            }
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
/* Launch helper (device pointers only -- never host .data()).         */
/* ------------------------------------------------------------------ */

struct ConvArgs {
    const float* src; const __nv_bfloat16* w; const float* b; float* dst;
    int Ci, Hh, Ww, Co, relu_in, relu_out;
};

static void launch_kernel(const ConvArgs& a, cudaStream_t st = 0) {
    ben3_w28a_conv3x3_bf16_launch(a.src, a.w, a.b, a.dst, a.Ci, a.Hh, a.Ww, a.Co, a.relu_in, a.relu_out, st);
}

/* Build the device-side BF16 weight buffer from host FP32 weights [Co,Ci,9]. */
static void upload_weights(DevBufBf16& d_w, const std::vector<float>& h_w) {
    std::vector<__nv_bfloat16> h_wb(h_w.size());
    for (size_t i = 0; i < h_w.size(); ++i) h_wb[i] = f32_to_bf16_host(h_w[i]);
    d_w.alloc(h_w.size());
    d_w.upload(h_wb);
}

/* ------------------------------------------------------------------ */
/* (a) Exact-integer parity sweep: max_abs == 0.0 EXACTLY vs the FP64   */
/* golden reference across every Ci/Co/H/W value of the contract lists, */
/* ALL 4 (relu_in, relu_out) combos and bias=nullptr vs non-null.       */
/* ------------------------------------------------------------------ */

static void run_integer_case(int Hh, int Ww, int Ci, int Co, int relu_in, int relu_out,
                             int use_bias, uint32_t seed) {
    const size_t HW = static_cast<size_t>(Hh) * Ww;
    const size_t n_in = HW * static_cast<size_t>(Ci);
    const size_t n_w = static_cast<size_t>(Co) * static_cast<size_t>(Ci) * 9u;
    const size_t n_out = HW * static_cast<size_t>(Co);

    std::vector<float> h_in, h_w, h_b;
    fill_integer(h_in, n_in, seed);
    fill_integer(h_w, n_w, seed ^ 0x9E3779B9u);
    if (use_bias) fill_integer(h_b, static_cast<size_t>(Co), seed ^ 0xC2B2AE35u);

    DevBuf d_in, d_b, d_out;
    DevBufBf16 d_w;
    d_in.alloc(n_in);   d_in.upload(h_in);
    upload_weights(d_w, h_w);
    if (use_bias) { d_b.alloc(static_cast<size_t>(Co)); d_b.upload(h_b); } else { d_b.alloc(1); }
    d_out.alloc(n_out); d_out.poison();   /* all-bytes-0xFF before every launch */

    ConvArgs a{d_in.p, d_w.p, use_bias ? d_b.p : nullptr, d_out.p, Ci, Hh, Ww, Co, relu_in, relu_out};
    launch_kernel(a);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "int parity: kernel launch");

    std::vector<double> ref;
    cpu_ref_fp64(h_in, h_w, use_bias ? &h_b : nullptr, ref, Hh, Ww, Ci, Co, relu_in, relu_out);

    std::vector<float> h_gpu;
    d_out.download(h_gpu);

    double max_abs = 0.0;
    for (size_t i = 0; i < n_out; ++i) {
        const double e = std::fabs(ref[i] - static_cast<double>(h_gpu[i]));
        if (e > max_abs) max_abs = e;
    }
    BadCensus cb = census(h_gpu.data(), n_out);
    char tag[256];
    std::snprintf(tag, sizeof(tag),
                  "int parity %dx%d Ci=%d Co=%d rel_in=%d rel_out=%d b=%d",
                  Hh, Ww, Ci, Co, relu_in, relu_out, use_bias);
    CHECK(max_abs == 0.0, tag);   /* EXACT zero: BF16 is lossless on {-2..2} integers */
    std::snprintf(tag, sizeof(tag), "int parity %dx%d Ci=%d Co=%d: no untouched poison", Hh, Ww, Ci, Co);
    CHECK(cb.poison_bits == 0 && cb.nan_count == 0 && cb.inf_count == 0, tag);

    d_in.release(); d_w.release(); d_b.release(); d_out.release();
}

static void run_integer_sweep() {
    struct Shape { int Hh, Ww, Ci, Co; };
    /* Curated case list covering EVERY contract value: Ci in {16,32,48,64,128,256},
     * Co in {16,32,48,64}, H/W in {1,7,8,15,16,17,32,33,64} (tile non-multiples +
     * small boundary cases) without exploding the FP64 reference cost. */
    const Shape shapes[] = {
        {1, 1, 16, 16},     /* degenerate 1x1 frame: zero-padding on ALL sides   */
        {7, 8, 32, 32},     /* odd dims below every tile dimension               */
        {8, 15, 48, 48},    /* H tile multiple / W non-multiple                  */
        {15, 16, 64, 16},   /* W tile multiple / H non-multiple                  */
        {16, 17, 128, 32},  /* both dims at tile boundaries +1                   */
        {17, 32, 256, 16},  /* Ci=256 tail chunk + Co=16 partial tile            */
        {32, 33, 16, 48},   /* H tile multiple / W=33 non-multiple               */
        {33, 64, 32, 64},   /* H=33 non-multiple + full-width W tile             */
        {64, 64, 64, 32},   /* full 8x8x... multi-tile frame                     */
        {7, 7, 256, 64},    /* tiny frame with the widest Ci/Co pair             */
        {15, 15, 128, 64},  /* mid-size non-multiple dims                        */
        {33, 33, 48, 16},   /* non-multiple both dims + Co=16                    */
        {64, 64, 128, 16},  /* big frame narrow Co                               */
        {17, 17, 32, 32},   /* exact tile dims                                   */
        {8, 8, 256, 48},    /* small frame widest Ci + Co=48                     */
        {16, 16, 48, 64}    /* exact tile dims with Co=64                        */
    };
    for (const Shape& s : shapes) {
        for (int relu_in = 0; relu_in <= 1; ++relu_in) {
            for (int relu_out = 0; relu_out <= 1; ++relu_out) {
                for (int use_bias = 0; use_bias <= 1; ++use_bias) {
                    run_integer_case(s.Hh, s.Ww, s.Ci, s.Co, relu_in, relu_out, use_bias,
                                     static_cast<uint32_t>(s.Hh * 7919 + s.Ww * 104729 + s.Ci * 15485863 + s.Co * 32452843));
                }
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* (b) BF16-rounded random parity sweep on the real BEN3 Conv3x3 shapes. */
/* ------------------------------------------------------------------ */

struct ShapeBench { int Hh, Ww, Ci, Co; int row_step; const char* name; };

static void run_random_shape(const ShapeBench& sh) {
    const int Hh = sh.Hh, Ww = sh.Ww, Ci = sh.Ci, Co = sh.Co;
    const size_t HW = static_cast<size_t>(Hh) * Ww;
    const size_t n_in = HW * static_cast<size_t>(Ci);
    const size_t n_w = static_cast<size_t>(Co) * static_cast<size_t>(Ci) * 9u;
    const size_t n_out = HW * static_cast<size_t>(Co);

    std::vector<float> h_src, h_w, h_b;
    fill_random(h_src, n_in, static_cast<uint32_t>(Hh * 2654435761u + Ww * 40503u + Ci), 1.0f);
    fill_random(h_w, n_w, static_cast<uint32_t>(Ci * 2246822519u + Co * 3266489917u),
                1.0f / std::sqrt(static_cast<float>(Ci)));
    fill_random(h_b, static_cast<size_t>(Co), static_cast<uint32_t>(Co * 69069u + Hh), 0.5f);

    /* Pre-rounded reference arrays: weights rounded once; inputs rounded once
     * per relu_in variant (relu_in clamps BEFORE the BF16 conversion). */
    std::vector<float> w_r(n_w);
    for (size_t i = 0; i < n_w; ++i) w_r[i] = round_bf16_cpu(h_w[i]);
    std::vector<float> in_r[2];
    for (int ri = 0; ri < 2; ++ri) {
        in_r[ri].resize(n_in);
        for (size_t i = 0; i < n_in; ++i) {
            float v = h_src[i];
            if (ri && v < 0.0f) v = 0.0f;      /* NaN<0 is false: NaN survives */
            in_r[ri][i] = round_bf16_cpu(v);
        }
    }

    /* Border-inclusive strided row subset for the reference on large frames. */
    std::vector<int> rows;
    for (int y = 0; y < Hh; ++y) {
        if (sh.row_step <= 1 || (y % sh.row_step) == 0 || y < 2 || y >= Hh - 2) rows.push_back(y);
    }

    DevBuf d_src, d_b, d_out;
    DevBufBf16 d_w;
    d_src.alloc(n_in); d_src.upload(h_src);
    upload_weights(d_w, h_w);
    d_b.alloc(static_cast<size_t>(Co)); d_b.upload(h_b);
    d_out.alloc(n_out); d_out.poison();

    /* BF16 rounding budget for a Ci*9-term sum of |products| <= ~0.5 with FP32
     * accumulation-order differences on top: ~1.2% of sqrt(Ci*9). */
    const float tol = 0.012f * std::sqrt(static_cast<float>(Ci) * 9.0f) + 1e-3f;

    for (int relu_in = 0; relu_in <= 1; ++relu_in) {
        std::vector<float> ref_rows;
        cpu_ref_bf16_rows(in_r[relu_in], w_r, &h_b, ref_rows, rows, Hh, Ww, Ci, Co, /*relu_out=*/0);

        for (int relu_out = 0; relu_out <= 1; ++relu_out) {
            ConvArgs a{d_src.p, d_w.p, d_b.p, d_out.p, Ci, Hh, Ww, Co, relu_in, relu_out};
            launch_kernel(a);
            CHECK(cudaDeviceSynchronize() == cudaSuccess, "bf16 parity: kernel launch");

            std::vector<float> h_gpu;
            d_out.download(h_gpu);

            BadCensus cb = census(h_gpu.data(), n_out);
            char tag[256];
            std::snprintf(tag, sizeof(tag), "%s rel_in=%d rel_out=%d: finite + unpoisoned", sh.name, relu_in, relu_out);
            CHECK(cb.nan_count == 0 && cb.inf_count == 0 && cb.poison_bits == 0, tag);

            /* Compare over the evaluated rows: cosine + BF16-tolerance max_abs. */
            std::vector<float> dev_v, ref_v;
            double max_abs = 0.0;
            for (int co = 0; co < Co; ++co) {
                for (int y : rows) {
                    const size_t base = static_cast<size_t>(co) * HW + static_cast<size_t>(y) * Ww;
                    for (int x = 0; x < Ww; ++x) {
                        const float dv = h_gpu[base + x];
                        float rv = ref_rows[base + x];
                        if (relu_out && rv < 0.0f) rv = 0.0f;
                        dev_v.push_back(dv); ref_v.push_back(rv);
                        const double e = std::fabs(static_cast<double>(dv) - static_cast<double>(rv));
                        if (e > max_abs) max_abs = e;
                    }
                }
            }
            const double cos = cosine_sim_f(dev_v, ref_v);
            std::snprintf(tag, sizeof(tag), "%s rel_in=%d rel_out=%d: cosine >= 0.99999 (%.6f)", sh.name, relu_in, relu_out, cos);
            CHECK(cos >= 0.99999, tag);
            std::snprintf(tag, sizeof(tag), "%s rel_in=%d rel_out=%d: max_abs %.4f <= BF16 tol %.4f", sh.name, relu_in, relu_out, max_abs, tol);
            CHECK(max_abs <= tol, tag);
        }
    }

    d_src.release(); d_w.release(); d_b.release(); d_out.release();
}

static void run_random_sweep() {
    const ShapeBench shapes[] = {
        {32, 32, 256, 256, 1, "32x32 256->256"},
        {64, 64, 256, 256, 1, "64x64 256->256"},
        {128, 128, 256, 256, 2, "128x128 256->256"},
        {256, 256, 256, 256, 4, "256x256 256->256"},
        {512, 512, 256, 128, 8, "512x512 256->128"},
        {1024, 1024, 64, 64, 8, "1024x1024 64->64"},
        {1024, 1024, 64, 32, 8, "1024x1024 64->32"}
    };
    for (const ShapeBench& s : shapes) run_random_shape(s);
}

/* ------------------------------------------------------------------ */
/* (c) NaN propagation & isolation: one NaN input pixel must poison   */
/* ONLY its 3x3 output neighborhood (Chebyshev distance <= 1), interior */
/* AND frame corner; zero-padding borders never read OOB.              */
/* ------------------------------------------------------------------ */

static void run_nan_case(int Hh, int Ww, int ny, int nx) {
    const int Ci = 8, Co = 8;
    const size_t HW = static_cast<size_t>(Hh) * Ww;
    const size_t n_in = HW * static_cast<size_t>(Ci);
    const size_t n_w = static_cast<size_t>(Co) * static_cast<size_t>(Ci) * 9u;
    const size_t n_out = HW * static_cast<size_t>(Co);

    std::vector<float> h_in, h_w, h_b;
    fill_random(h_in, n_in, 0xBAD0u + static_cast<uint32_t>(ny * 131 + nx), 1.0f);
    fill_random(h_w, n_w, 0xBAD1u + static_cast<uint32_t>(Hh * 7 + Ww), 0.5f);
    fill_random(h_b, static_cast<size_t>(Co), 0xBAD2u + static_cast<uint32_t>(Co), 0.25f);

    h_in[static_cast<size_t>(2) * HW + static_cast<size_t>(ny) * Ww + nx] = std::nanf("");

    DevBuf d_in, d_b, d_out;
    DevBufBf16 d_w;
    d_in.alloc(n_in); d_in.upload(h_in);
    upload_weights(d_w, h_w);
    d_b.alloc(static_cast<size_t>(Co)); d_b.upload(h_b);
    d_out.alloc(n_out); d_out.poison();

    ConvArgs a{d_in.p, d_w.p, d_b.p, d_out.p, Ci, Hh, Ww, Co, /*relu_in=*/1, /*relu_out=*/1};
    launch_kernel(a);   /* NaN survives relu_in/relu_out: NaN<0 is false */
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "nan isolation: kernel launch");

    std::vector<float> h_gpu;
    d_out.download(h_gpu);

    bool nan_set_ok = true, finite_ok = true, bits_ok = true;
    size_t nan_pixels = 0;
    for (int py = 0; py < Hh; ++py) {
        for (int px = 0; px < Ww; ++px) {
            const int dy = std::abs(py - ny), dx = std::abs(px - nx);
            const bool expect_nan = (dy <= 1 && dx <= 1);   /* 3x3 neighborhood only */
            bool pix_all_nan = true;
            for (int co = 0; co < Co; ++co) {
                const float v = h_gpu[static_cast<size_t>(co) * HW + static_cast<size_t>(py) * Ww + px];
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
    char tag[160];
    std::snprintf(tag, sizeof(tag), "nan isolation %dx%d inject(%d,%d): NaN exactly in the clipped 3x3 neighborhood", Hh, Ww, ny, nx);
    CHECK(nan_set_ok, tag);
    std::snprintf(tag, sizeof(tag), "nan isolation %dx%d inject(%d,%d): distance >= 2 pixels stay finite", Hh, Ww, ny, nx);
    CHECK(finite_ok, tag);
    std::snprintf(tag, sizeof(tag), "nan isolation %dx%d inject(%d,%d): NaN bits verified via uint32_t", Hh, Ww, ny, nx);
    CHECK(bits_ok, tag);

    d_in.release(); d_w.release(); d_b.release(); d_out.release();
}

static void run_nan_isolation() {
    run_nan_case(33, 37, 17, 21);   /* interior injection: exactly 9 NaN pixels */
    run_nan_case(9, 11, 0, 0);      /* frame-corner injection: clipped neighborhood */
}

/* ------------------------------------------------------------------ */
/* (d) CUDA Graph capture & replay on a dedicated non-blocking stream  */
/* with a poisoned (all-bytes-0xFF) output buffer: poison verified     */
/* before capture & before EVERY replay; bit-exact vs eager; 0 B VRAM */
/* leak across 3 cycles after warm-up.                                 */
/* ------------------------------------------------------------------ */

static void run_graph_test() {
    const int Hh = 41, Ww = 53, Ci = 20, Co = 40;   /* non-tile-multiple dims */
    const size_t HW = static_cast<size_t>(Hh) * Ww;
    const size_t n_in = HW * static_cast<size_t>(Ci);
    const size_t n_w = static_cast<size_t>(Co) * static_cast<size_t>(Ci) * 9u;
    const size_t n_out = HW * static_cast<size_t>(Co);

    std::vector<float> h_src, h_w, h_b;
    fill_random(h_src, n_in, 0x6BADu, 1.0f);
    fill_random(h_w, n_w, 0x9E37u, 1.0f / std::sqrt(static_cast<float>(Ci)));
    fill_random(h_b, static_cast<size_t>(Co), 0xC2B2u, 0.5f);

    DevBuf d_src, d_b, d_eager, d_graph;
    DevBufBf16 d_w;
    d_src.alloc(n_in); d_src.upload(h_src);
    upload_weights(d_w, h_w);
    d_b.alloc(static_cast<size_t>(Co)); d_b.upload(h_b);
    d_eager.alloc(n_out); d_eager.poison();   /* all-bytes-0xFF poison */
    d_graph.alloc(n_out); d_graph.poison();   /* all-bytes-0xFF poison */

    ConvArgs a{d_src.p, d_w.p, d_b.p, d_eager.p, Ci, Hh, Ww, Co, 1, 1};
    launch_kernel(a);   /* eager result on the default stream */
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "graph: eager sync");

    std::vector<uint32_t> eager_bits;
    d_eager.download_bits(eager_bits);

    /* Dedicated non-blocking stream for capture & replay. */
    cudaStream_t nb = nullptr;
    CU_CALL(cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking));
    if (!nb) { d_src.release(); d_w.release(); d_b.release(); d_eager.release(); d_graph.release(); return; }

    /* Poison verified present BEFORE capture. */
    CHECK(d_graph.all_poison(), "graph: output poisoned before capture");

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CU_CALL(cudaStreamBeginCapture(nb, cudaStreamCaptureModeGlobal));
    ConvArgs ag{d_src.p, d_w.p, d_b.p, d_graph.p, Ci, Hh, Ww, Co, 1, 1};
    launch_kernel(ag, nb);   /* captured launch on the dedicated stream */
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
    d_src.release(); d_w.release(); d_b.release(); d_eager.release(); d_graph.release();
}

/* ------------------------------------------------------------------ */
/* (e) Microkernel interleaved ABBA timing on the real BEN3 shapes.   */
/* ------------------------------------------------------------------ */

struct BenchCase {
    DevBuf src, b, out;
    DevBufBf16 w;
    ConvArgs a{};
    const char* name = "";
};

static bool bench_case_init(BenchCase& c, const char* name, int Hh, int Ww, int Ci, int Co) {
    const size_t HW = static_cast<size_t>(Hh) * Ww;
    const size_t n_in = HW * static_cast<size_t>(Ci);
    const size_t n_w = static_cast<size_t>(Co) * static_cast<size_t>(Ci) * 9u;
    const size_t n_out = HW * static_cast<size_t>(Co);
    std::vector<float> h_src, h_w, h_b;
    fill_random(h_src, n_in, static_cast<uint32_t>(Hh * 2654435761u + Ww), 1.0f);
    fill_random(h_w, n_w, static_cast<uint32_t>(Ci * 2246822519u + Co), 1.0f / std::sqrt(static_cast<float>(Ci)));
    fill_random(h_b, static_cast<size_t>(Co), static_cast<uint32_t>(Co * 69069u + Hh), 0.5f);

    c.name = name;
    c.src.alloc(n_in); c.src.upload(h_src);
    upload_weights(c.w, h_w);
    c.b.alloc(static_cast<size_t>(Co)); c.b.upload(h_b);
    c.out.alloc(n_out); c.out.poison();

    c.a = ConvArgs{c.src.p, c.w.p, c.b.p, c.out.p, Ci, Hh, Ww, Co, 1, 1};
    return c.src.p != nullptr && c.out.p != nullptr;
}

static void bench_case_free(BenchCase& c) {
    c.src.release(); c.w.release(); c.b.release(); c.out.release();
}

static float time_block(const ConvArgs& a, int reps) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0, 0);
    for (int r = 0; r < reps; ++r) launch_kernel(a, 0);
    cudaEventRecord(e1, 0);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms / static_cast<float>(reps);
}

static void run_benchmark() {
    struct BShape { int Hh, Ww, Ci, Co; const char* name; };
    const BShape shapes[] = {
        {1024, 1024, 64, 64, "1024x1024 64->64"},
        {1024, 1024, 64, 32, "1024x1024 64->32"},
        {512, 512, 256, 128, "512x512 256->128"},
        {256, 256, 256, 256, "256x256 256->256"}
    };
    const int reps = 5;
    const int rounds = 3;

    for (const BShape& s : shapes) {
        BenchCase c{};
        if (!bench_case_init(c, s.name, s.Hh, s.Ww, s.Ci, s.Co)) { bench_case_free(c); continue; }

        /* ONE warm-up cycle before any timing assertion. */
        launch_kernel(c.a);
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "bench: warm-up sync");

        /* Interleaved ABBA: half A and half B of the SAME kernel timed in
         * alternating order per round so any clock/thermal drift hits both
         * halves equally; per-launch medians are reported for both. */
        std::vector<double> tA, tB;
        for (int r = 0; r < rounds; ++r) {
            if (r & 1) { tB.push_back(time_block(c.a, reps)); tA.push_back(time_block(c.a, reps)); }
            else       { tA.push_back(time_block(c.a, reps)); tB.push_back(time_block(c.a, reps)); }
        }
        const double medA = median_of(tA);
        const double medB = median_of(tB);
        const double speedup = (medA > 0.0) ? (medB / medA) : 0.0;
        const double gflops = (medA > 0.0)
            ? (2.0 * static_cast<double>(s.Hh) * s.Ww * s.Co * s.Ci * 9.0) / (medA * 1e6) : 0.0;
        std::printf("ABBA bench %s: A_ms=%.4f B_ms=%.4f speedup=%.3fx %.1f GFLOP/s\n",
                    s.name, medA, medB, speedup, gflops);
        char tag[160];
        std::snprintf(tag, sizeof(tag), "bench %s: both ABBA halves timed (>0)", s.name);
        CHECK(medA > 0.0 && medB > 0.0, tag);
        std::snprintf(tag, sizeof(tag), "bench %s: ABBA halves agree within 2x (clock-stable)", s.name);
        CHECK(speedup >= 0.5 && speedup <= 2.0, tag);

        bench_case_free(c);
    }
}

/* ------------------------------------------------------------------ */
/* (f) Live BEN3 E2E ABBA benchmark & parity: FDIT_BEN3_CONV3X3_LEGACY=0 */
/* (new BF16 implicit-GEMM default) vs =1 (legacy im2col + cublasLt).   */
/* ------------------------------------------------------------------ */

static std::string find_model(int argc, char** argv) {
    if (argc > 1 && file_exists(argv[1])) return std::string(argv[1]);
    const char* env = std::getenv("FDIT_BEN3_MODEL");
    if (env && env[0] != '\0' && file_exists(env)) return std::string(env);
    std::vector<std::string> cands;
    cands.push_back("models/ben3/ben3_base.safetensors");
    cands.push_back("ben3_base.safetensors");
    const char* home = std::getenv("HOME");
    if (home && home[0] != '\0') {
        cands.push_back(std::string(home) + "/.cache/ferrite-dit/models/ben3/ben3_base.safetensors");
        cands.push_back(std::string(home) + "/ComfyUI/models/matting/ben3_base.safetensors");
    }
    for (const std::string& c : cands) if (file_exists(c.c_str())) return c;
    return std::string();
}

static double time_infer(FditBen3* h, const float* d_rgb, float* d_alpha) {
    int best = -1;
    const auto t0 = std::chrono::steady_clock::now();
    const int rc = fdit_ben3_infer_alpha_f32(h, d_rgb, 1024, 1024, /*input_is_srgb=*/1,
                                             d_alpha, &best, nullptr);
    CU_CALL(cudaDeviceSynchronize());
    const auto t1 = std::chrono::steady_clock::now();
    if (rc != FDIT_BEN3_OK) return -1.0;
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static void run_live_e2e(int argc, char** argv) {
    const std::string model = find_model(argc, argv);
    if (model.empty()) {
        std::printf("  [SKIP] no ben3_base.safetensors found (pass it as argv[1] or set FDIT_BEN3_MODEL)\n");
        return;
    }

    /* Synthetic deterministic 1024x1024 HWC RGB image in [0,1]. */
    std::vector<float> h_rgb(static_cast<size_t>(1024) * 1024 * 3);
    for (int y = 0; y < 1024; ++y) {
        for (int x = 0; x < 1024; ++x) {
            const float fx = static_cast<float>(x) / 1023.0f;
            const float fy = static_cast<float>(y) / 1023.0f;
            const float dx = fx - 0.5f, dy = fy - 0.5f;
            const float disk = (dx * dx + dy * dy < 0.09f) ? 1.0f : 0.0f;
            h_rgb[(static_cast<size_t>(y) * 1024 + x) * 3 + 0] = fx;
            h_rgb[(static_cast<size_t>(y) * 1024 + x) * 3 + 1] = std::min(1.0f, fy * 0.5f + disk);
            h_rgb[(static_cast<size_t>(y) * 1024 + x) * 3 + 2] = disk * 0.75f + fy * 0.25f;
        }
    }

    float* d_rgb = nullptr;
    float* d_alpha = nullptr;
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_rgb), h_rgb.size() * sizeof(float)));   /* bytes = count * sizeof(float) */
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_alpha), static_cast<size_t>(1024) * 1024 * sizeof(float)));
    if (!d_rgb || !d_alpha) { if (d_rgb) cudaFree(d_rgb); if (d_alpha) cudaFree(d_alpha); return; }
    CU_CALL(cudaMemcpy(d_rgb, h_rgb.data(), h_rgb.size() * sizeof(float), cudaMemcpyHostToDevice));

    /* Make sure the BF16 fast-decoder ladder is active on SM>=80 so the new
     * implicit-GEMM path actually dispatches for handle A. */
    unset_env("FDIT_BEN3_DECODER_LEGACY");
    unset_env("FDIT_BEN3_FP32_EXACT");
    unset_env("FDIT_BEN3_PRECISION");

    /* ---- Handle A: FDIT_BEN3_CONV3X3_LEGACY=0 (new BF16 implicit-GEMM) ---- */
    set_env("FDIT_BEN3_CONV3X3_LEGACY", "0");
    FditBen3* hA = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hA) == FDIT_BEN3_OK && hA != nullptr, "e2e: create (legacy=0)");
    if (!hA) { cudaFree(d_rgb); cudaFree(d_alpha); return; }

    CU_CALL(cudaMemset(d_alpha, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));   /* poison */
    (void)time_infer(hA, d_rgb, d_alpha);   /* warm-up cycle before timing/leak asserts */
    std::vector<double> tA;
    for (int i = 0; i < 5; ++i) tA.push_back(time_infer(hA, d_rgb, d_alpha));
    const double medA = median_of(tA);

    std::vector<float> h_alphaA(static_cast<size_t>(1024) * 1024);
    CU_CALL(cudaMemcpy(h_alphaA.data(), d_alpha, h_alphaA.size() * sizeof(float), cudaMemcpyDeviceToHost));

    /* ---- Handle B: FDIT_BEN3_CONV3X3_LEGACY=1 (legacy im2col + cublasLt) ---- */
    set_env("FDIT_BEN3_CONV3X3_LEGACY", "1");
    FditBen3* hB = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hB) == FDIT_BEN3_OK && hB != nullptr, "e2e: create (legacy=1)");
    if (!hB) { fdit_ben3_destroy(hA); cudaFree(d_rgb); cudaFree(d_alpha); return; }

    CU_CALL(cudaMemset(d_alpha, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));   /* poison */
    (void)time_infer(hB, d_rgb, d_alpha);   /* warm-up cycle */
    std::vector<double> tB;
    for (int i = 0; i < 5; ++i) tB.push_back(time_infer(hB, d_rgb, d_alpha));
    const double medB = median_of(tB);

    std::vector<float> h_alphaB(static_cast<size_t>(1024) * 1024);
    CU_CALL(cudaMemcpy(h_alphaB.data(), d_alpha, h_alphaB.size() * sizeof(float), cudaMemcpyDeviceToHost));

    fdit_ben3_destroy(hB);

    /* Parity + finiteness of both matte runs. */
    BadCensus ca = census(h_alphaA.data(), h_alphaA.size());
    BadCensus cb = census(h_alphaB.data(), h_alphaB.size());
    CHECK(ca.nan_count == 0 && ca.inf_count == 0 && ca.poison_bits == 0, "e2e: legacy=0 alpha finite and unpoisoned");
    CHECK(cb.nan_count == 0 && cb.inf_count == 0 && cb.poison_bits == 0, "e2e: legacy=1 alpha finite and unpoisoned");

    const double cos = cosine_sim_f(h_alphaA, h_alphaB);
    double mae = 0.0;
    for (size_t i = 0; i < h_alphaA.size(); ++i) mae += std::fabs(h_alphaA[i] - h_alphaB[i]);
    mae /= static_cast<double>(h_alphaA.size());

    std::printf("  E2E warm median: legacy=0 %.2f ms | legacy=1 %.2f ms | speedup %.3fx\n",
                medA, medB, (medA > 0.0) ? (medB / medA) : 0.0);
    std::printf("  alpha cosine=%.6f (need >= 0.9995), mae=%.6f (need <= 0.002)\n", cos, mae);
    CHECK(cos >= 0.9995, "e2e: alpha cosine >= 0.9995 (new BF16 implicit-GEMM vs legacy ladder)");
    CHECK(mae <= 0.002, "e2e: alpha mae <= 0.002");

    /* 0 B VRAM leak across 3 repeated create/infer/destroy cycles after the
     * warm-up cycles above (legacy=0 path). */
    set_env("FDIT_BEN3_CONV3X3_LEGACY", "0");
    const size_t base_used = gpu_used_bytes();
    bool leak_free = true;
    for (int cyc = 0; cyc < 3 && leak_free; ++cyc) {
        FditBen3* hc = nullptr;
        if (fdit_ben3_create(model.c_str(), &hc) != FDIT_BEN3_OK || !hc) { leak_free = false; break; }
        CU_CALL(cudaMemset(d_alpha, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
        (void)time_infer(hc, d_rgb, d_alpha);
        fdit_ben3_destroy(hc);
        const size_t used = gpu_used_bytes();
        if (used != base_used) {
            leak_free = false;
            std::printf("  leak cycle %d: used %zu vs base %zu\n", cyc, used, base_used);
        }
    }
    CHECK(leak_free, "e2e: 0 B VRAM leak across 3 create/infer/destroy cycles after warm-up");

    fdit_ben3_destroy(hA);
    cudaFree(d_rgb);
    cudaFree(d_alpha);
}

/* ------------------------------------------------------------------ */

int main(int argc, char** argv) {
    if (!has_gpu()) {
        std::printf("NO GPU available -- skipping FD-W28a BEN3 BF16 Conv3x3 tests.\n");
        return 0;
    }
    std::printf("== FD-W28a Pure-PTX BF16 Tensor-Core k_ben3_conv3x3_bf16 verification ==\n");
    run_integer_sweep();
    std::printf("   integer parity sweep done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_random_sweep();
    std::printf("   bf16-rounded parity sweep done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_nan_isolation();
    std::printf("   NaN isolation done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_graph_test();
    std::printf("   graph capture/replay done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_benchmark();
    std::printf("   benchmark done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_live_e2e(argc, argv);
    std::printf("\nFD-W28a test_ben3_bf16_conv3x3: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
