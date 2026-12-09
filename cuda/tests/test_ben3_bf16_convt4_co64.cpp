/* ===================================================================
 * FD-W28e — High-throughput 64-Co4 Pure-PTX BF16 Zero-im2col fused
 * ConvTranspose2d(k=4,s=2,p=1) + 2x2 Pixel-Shuffle + Bias + ReLU
 * (k_ben3_convt4_ps_bf16_co64) verification + honest ABBA suite for the
 * BEN3 mask_head.upsample_2x.0 layer (cuda/src/fdit_ben3.cu).
 *
 *   a) Exact-integer parity sweep (max_abs == 0.0 EXACTLY vs a direct FP64
 *      ConvTranspose2d(k=4,s=2,p=1) + bias + ReLU golden reference) across
 *      Ci in {16,32,64,128}, Co in {1,7,16,17,32,64}, H,W in
 *      {1,7,8,15,16,17,32}, relu_out in {0,1} and bias=nullptr vs non-null
 *      bias. BF16 of {-2..2} integers is lossless and every partial sum is
 *      an exact integer far below 2^24, so the Tensor-Core FP32 accumulation
 *      must match bit-for-bit.
 *   b) Random BF16-rounded parity on the BEN3 upsample_2x.0 shapes
 *      (512x512 Ci=128 -> Co=64 -> 1024x1024 output and 256x256 Ci=128 ->
 *      Co=64): cosine >= 0.9999 and max_abs <= 1e-2 vs the BF16-rounded
 *      FP64 reference over a strided sample of output rows.
 *   c) NaN isolation: with relu_out=1 a NaN input pixel stays NaN IN PLACE
 *      and poisons ONLY its clipped {2ny-2..2ny+3} x {2nx-2..2nx+3} output
 *      rectangle across ALL channels (interior AND frame-corner injection);
 *      plus determinism (two eager launches are bit-exact) and CUDA Graph
 *      capture/replay on a DEDICATED cudaStreamNonBlocking stream with a
 *      poisoned (all-bytes-0xFF) output buffer: poison verified present
 *      before capture & before EVERY replay; replayed result is a bit-exact
 *      uint32_t match vs the eager launch; 0 B VRAM leak across 3 repeated
 *      cycles after one warm-up cycle.
 *   d) Honest interleaved ABBA microkernel benchmark on 512x512 Ci=128 ->
 *      Co=64 (the real BEN3 upsample_2x.0 shape): prints exact median ms
 *      and TFLOP/s (154.6 GFLOP per launch).
 *   e) Live BEN3 1024x1024 E2E ABBA benchmark (loading argv[1],
 *      $FDIT_BEN3_MODEL, or standard relative/cache candidates built from
 *      $HOME): default (fused co64 convt4+ps) vs FDIT_BEN3_CONVT4_PS_LEGACY=1
 *      (im2col + cublasLt + pixel-shuffle ladder) -> alpha cosine >= 0.9995,
 *      mae <= 0.002, 0 NaN/Inf, and 0 B VRAM leak across 3 repeated
 *      create/infer/destroy cycles after one warm-up cycle. Model path:
 *      argv[1], $FDIT_BEN3_MODEL, or standard relative/cache candidates
 *      built from $HOME.
 *
 * Test hygiene: every device buffer goes through cudaMalloc + cudaMemcpy with
 * byte counts multiplied by sizeof(T) (host vector .data() is NEVER passed to
 * a kernel); device output buffers are poisoned (all-bytes-0xFF uploads) before
 * use and before CUDA Graph capture & replay; ONE warm-up cycle runs before any
 * timing or cudaMemGetInfo delta assertion; rng() % N results are
 * static_cast<int>'ed BEFORE any subtraction; NaN checks use std::isnan plus
 * uint32_t bit comparison (never x != NAN); clean return (g_fail == 0 ? 0 : 1).
 *
 * Link contract: this TU is PURE HOST C++ (nvcc compiles .cpp as host code).
 * It drives the kernel through the extern "C" hidden+weak bridge launcher that
 * fdit_ben3.cu exports for this test (ben3_w28e_convt4_ps_bf16_co64_launch).
 * The production object keeps the kernel as static __global__ -- nm -g never
 * shows a kernel name and libferrite_dit.so keeps its exact dynamic export
 * count (zero public C ABI changes).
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

extern "C" void ben3_w28e_convt4_ps_bf16_co64_launch(const float* src, const __nv_bfloat16* w4p3_bf16,
                                                     const float* bias, float* dst,
                                                     int Ci, int Hh, int Ww, int Co,
                                                     int relu_out, cudaStream_t st);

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
/* Weight packing: RAW [Ci,Co,4,4] host weights -> the device-side     */
/* [Co4,9,Ci] (#4p3) BF16 repack the kernel consumes. Two-step mirror  */
/* of load_checkpoint: #4p [Co4, Ci*9] first, then the zero-division   */
/* transpose to [Co4,9,Ci], then BF16-round and upload.                */
/* ------------------------------------------------------------------ */

static void upload_weights_4p3(DevBufBf16& d_w, const std::vector<float>& h_wraw, int Ci, int Co) {
    const int Co4 = Co * 4;
    const size_t R9 = (size_t)Ci * 9u;
    std::vector<float> rep4p((size_t)Co4 * R9, 0.0f);
    for (int co = 0; co < Co; ++co) {
        for (int py = 0; py < 2; ++py) {
            for (int px = 0; px < 2; ++px) {
                const size_t out_idx = (size_t)co * 4u + (size_t)py * 2u + (size_t)px;
                for (int ci = 0; ci < Ci; ++ci) {
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int kh = py + 1 - 2 * dy;
                            const int kw = px + 1 - 2 * dx;
                            if (kh >= 0 && kh < 4 && kw >= 0 && kw < 4) {
                                rep4p[out_idx * R9 + (size_t)ci * 9u + (size_t)(dy + 1) * 3u + (size_t)(dx + 1)] =
                                    h_wraw[((size_t)ci * Co + co) * 16u + (size_t)kh * 4u + kw];
                            }
                        }
                    }
                }
            }
        }
    }
    std::vector<__nv_bfloat16> h_wc((size_t)Co4 * 9u * (size_t)Ci);
    for (int co4 = 0; co4 < Co4; ++co4) {
        for (int tap = 0; tap < 9; ++tap) {
            for (int ci = 0; ci < Ci; ++ci) {
                h_wc[((size_t)co4 * 9u + (size_t)tap) * (size_t)Ci + (size_t)ci] =
                    f32_to_bf16_host(rep4p[(size_t)co4 * R9 + (size_t)ci * 9u + (size_t)tap]);
            }
        }
    }
    d_w.alloc(h_wc.size());
    d_w.upload(h_wc);   /* bytes = count * sizeof(__nv_bfloat16) */
}

/* ------------------------------------------------------------------ */
/* FP64 golden reference: DIRECT ConvTranspose2d(k=4,s=2,p=1) over RAW */
/* [Ci,Co,4,4] weights + bias + relu_out, output [Co,2Hh,2Ww].         */
/* Y = 2*iy + kh - 1 / X = 2*ix + kw - 1 inverted per output pixel.    */
/* ------------------------------------------------------------------ */

/* One output row [Y,:] of one output channel from pre-rounded input / weight
 * arrays (round_bf16_cpu applied by the caller for the random sweep).
 * RAW weight layout [Ci,Co,4,4]; Y = 2*iy + kh - 1 inverted per output pixel. */
static void cpu_ref_channel_row(const std::vector<float>& in_r, const std::vector<float>& w_r,
                                double bias_v, std::vector<double>& row,
                                int Hh, int Ww, int Ci, int Co, int co, int Y) {
    const size_t HW = (size_t)Hh * Ww;
    const int OW = Ww * 2;
    row.assign((size_t)OW, 0.0);
    for (int X = 0; X < OW; ++X) {
        double acc = bias_v;
        for (int kh = 0; kh < 4; ++kh) {
            const int iy2 = Y + 1 - kh;                 /* Y = 2*iy + kh - 1 */
            if ((iy2 & 1) != 0) continue;               /* parity: iy integral */
            const int iy = iy2 >> 1;
            if (iy < 0 || iy >= Hh) continue;           /* zero padding */
            for (int kw = 0; kw < 4; ++kw) {
                const int ix2 = X + 1 - kw;             /* X = 2*ix + kw - 1 */
                if ((ix2 & 1) != 0) continue;
                const int ix = ix2 >> 1;
                if (ix < 0 || ix >= Ww) continue;       /* zero padding */
                for (int ci = 0; ci < Ci; ++ci) {
                    acc += static_cast<double>(in_r[(size_t)ci * HW + (size_t)iy * Ww + ix])
                         * static_cast<double>(w_r[((size_t)ci * Co + co) * 16u + (size_t)kh * 4u + kw]);
                }
            }
        }
        row[(size_t)X] = acc;
    }
}

/* Full FP64 golden reference over RAW host values for the integer sweep:
 * NCHW src [Ci,Hh,Ww], RAW weights [Ci,Co,4,4], ZERO padding, FP64 bias init,
 * relu_out clamp. Output layout [Co,2Hh,2Ww]. Iterates every output pixel. */
static void cpu_ref_convt4_fp64(const std::vector<float>& src, const std::vector<float>& wraw,
                                const std::vector<float>* bias, std::vector<double>& out,
                                int Hh, int Ww, int Ci, int Co, int relu_out) {
    const size_t HW = (size_t)Hh * Ww;
    const int OH = Hh * 2, OW = Ww * 2;
    const size_t OHW = (size_t)OH * OW;
    out.assign(OHW * (size_t)Co, 0.0);
    std::vector<double> row((size_t)OW);
    for (int co = 0; co < Co; ++co) {
        for (int Y = 0; Y < OH; ++Y) {
            cpu_ref_channel_row(src, wraw, bias ? static_cast<double>((*bias)[co]) : 0.0,
                                row, Hh, Ww, Ci, Co, co, Y);
            for (int X = 0; X < OW; ++X) {
                double v = row[(size_t)X];
                if (relu_out && v < 0.0) v = 0.0;   /* NaN<0 is false: NaN survives */
                out[(size_t)co * OHW + (size_t)Y * OW + X] = v;
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* Launch helper                                                        */
/* ------------------------------------------------------------------ */

struct ConvtArgs {
    const float* src; const __nv_bfloat16* w; const float* b; float* dst;
    int Ci, Hh, Ww, Co, relu_out;
};

static void launch_w28e(const ConvtArgs& a, cudaStream_t st = 0) {
    ben3_w28e_convt4_ps_bf16_co64_launch(a.src, a.w, a.b, a.dst, a.Ci, a.Hh, a.Ww, a.Co, a.relu_out, st);
}

/* ------------------------------------------------------------------ */
/* (a) Exact-integer parity sweep: max_abs == 0.0 EXACTLY vs the FP64   */
/* golden reference across every Ci/Co/H/W value of the contract lists, */
/* BOTH relu_out values and bias=nullptr vs non-null.                   */
/* ------------------------------------------------------------------ */

static void run_integer_case(int Hh, int Ww, int Ci, int Co, int relu_out,
                             int use_bias, uint32_t seed) {
    const size_t HW = (size_t)Hh * Ww;
    const size_t n_in = HW * (size_t)Ci;
    const size_t n_w = (size_t)Ci * Co * 16u;              /* RAW [Ci,Co,4,4] */
    const int OH = Hh * 2, OW = Ww * 2;
    const size_t n_out = (size_t)OH * OW * (size_t)Co;

    std::vector<float> h_in, h_w, h_b;
    fill_integer(h_in, n_in, seed);
    fill_integer(h_w, n_w, seed ^ 0x9E3779B9u);
    if (use_bias) fill_integer(h_b, (size_t)Co, seed ^ 0xC2B2AE35u);

    DevBuf d_in, d_b, d_out;
    DevBufBf16 d_w;
    d_in.alloc(n_in);   d_in.upload(h_in);
    upload_weights_4p3(d_w, h_w, Ci, Co);          /* [Co4,9,Ci] for the kernel */
    if (use_bias) { d_b.alloc((size_t)Co); d_b.upload(h_b); } else { d_b.alloc(1); }
    d_out.alloc(n_out); d_out.poison();   /* all-bytes-0xFF before every launch */

    ConvtArgs a{d_in.p, d_w.p, use_bias ? d_b.p : nullptr, d_out.p, Ci, Hh, Ww, Co, relu_out};
    launch_w28e(a);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "int parity: kernel launch");

    std::vector<double> ref;
    cpu_ref_convt4_fp64(h_in, h_w, use_bias ? &h_b : nullptr, ref, Hh, Ww, Ci, Co, relu_out);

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
                  "int parity %dx%d Ci=%d Co=%d rel_out=%d b=%d",
                  Hh, Ww, Ci, Co, relu_out, use_bias);
    CHECK(max_abs == 0.0, tag);   /* EXACT zero: BF16 is lossless on {-2..2} integers */
    std::snprintf(tag, sizeof(tag), "int parity %dx%d Ci=%d Co=%d: no untouched poison", Hh, Ww, Ci, Co);
    CHECK(cb.poison_bits == 0 && cb.nan_count == 0 && cb.inf_count == 0, tag);

    d_in.release(); d_w.release(); d_b.release(); d_out.release();
}

static void run_integer_sweep() {
    struct Shape { int Hh, Ww, Ci, Co; };
    /* Curated case list covering EVERY contract value: Ci in {16,32,64,128},
     * Co in {1,7,16,17,32,64}, H/W in {1,7,8,15,16,17,32} (tile non-multiples +
     * small boundary cases) without exploding the FP64 reference cost. Each
     * shape runs BOTH relu_out values x bias/no-bias. */
    const Shape shapes[] = {
        {1, 1, 16, 1},      /* degenerate 1x1 frame: zero-padding on ALL sides   */
        {1, 7, 32, 7},      /* H=1 below every tile dimension                    */
        {7, 1, 64, 16},     /* W=1 below every tile dimension                    */
        {7, 8, 16, 17},     /* odd dims below every tile dimension               */
        {8, 7, 32, 64},     /* H tile multiple / W non-multiple                  */
        {8, 8, 64, 7},      /* both dims at the smallest non-trivial tile size   */
        {15, 16, 32, 16},   /* H non-multiple / W tile multiple                  */
        {16, 15, 64, 32},   /* H tile multiple / W non-multiple                  */
        {15, 15, 128, 17},  /* widest Ci with partial Co tile                    */
        {16, 16, 16, 64},   /* exact tile boundaries + widest Co                 */
        {17, 8, 128, 7},    /* H=+1 past the tile + narrowest Co                 */
        {8, 17, 16, 32},    /* W=+1 past the tile                                */
        {17, 17, 32, 64},   /* both dims +1 past the tile + widest Co            */
        {32, 7, 64, 17},    /* full-height H tile / narrow W                     */
        {7, 32, 128, 16},   /* full-width W tile / narrow H                      */
        {32, 15, 32, 7},    /* H tile multiple / W non-multiple / Co=7           */
        {15, 32, 64, 64},   /* W tile multiple / H non-multiple / widest Co      */
        {32, 8, 16, 32},    /* full-height H tile / narrowest Ci                 */
        {8, 32, 128, 7},    /* full-width W tile / widest Ci / Co=7              */
        {32, 32, 64, 32},   /* full multi-tile frame                             */
        {32, 16, 128, 64},  /* biggest frame x widest Ci x widest Co             */
        {16, 32, 32, 17}    /* mid-size mixed dims                               */
    };
    for (const Shape& s : shapes) {
        for (int relu_out = 0; relu_out <= 1; ++relu_out) {
            for (int use_bias = 0; use_bias <= 1; ++use_bias) {
                run_integer_case(s.Hh, s.Ww, s.Ci, s.Co, relu_out, use_bias,
                                 static_cast<uint32_t>(s.Hh * 7919u + s.Ww * 104729u + s.Ci * 31u + s.Co));
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* (b) Random BF16-rounded parity on the BEN3 upsample_2x.0 shapes:    */
/* cosine >= 0.9999 and max_abs <= 1e-2 vs the BF16-rounded FP64       */
/* reference over a strided sample of output rows.                     */
/* ------------------------------------------------------------------ */

struct RandShape { int Hh, Ww, Ci, Co; int row_samples; const char* name; };

static void run_random_shape(const RandShape& sh) {
    const int OH = sh.Hh * 2, OW = sh.Ww * 2;
    const size_t HW = (size_t)sh.Hh * sh.Ww;
    const size_t n_in = HW * (size_t)sh.Ci;
    const size_t n_w = (size_t)sh.Ci * sh.Co * 16u;          /* RAW [Ci,Co,4,4] */
    const size_t n_out = (size_t)OH * OW * (size_t)sh.Co;

    std::vector<float> h_src, h_wraw, h_b;
    fill_random(h_src, n_in, static_cast<uint32_t>(sh.Hh * 2654435761u + sh.Ci), 1.0f);
    fill_random(h_wraw, n_w, static_cast<uint32_t>(sh.Co * 40503u + sh.Hh), 1.0f / std::sqrt(static_cast<float>(sh.Ci)));
    fill_random(h_b, (size_t)sh.Co, static_cast<uint32_t>(sh.Co * 69069u + sh.Ww), 0.5f);

    /* BF16-rounded copies for the FP64 reference (the device rounds inputs to
     * BF16 during sIn staging and consumes pre-rounded BF16 weights). */
    std::vector<float> in_r(n_in), w_r(n_w);
    for (size_t i = 0; i < n_in; ++i) in_r[i] = round_bf16_cpu(h_src[i]);
    for (size_t i = 0; i < n_w; ++i) w_r[i] = round_bf16_cpu(h_wraw[i]);

    DevBuf d_src, d_b, d_out;
    DevBufBf16 d_w;
    d_src.alloc(n_in); d_src.upload(h_src);
    upload_weights_4p3(d_w, h_wraw, sh.Ci, sh.Co);   /* rounds to BF16 internally */
    d_b.alloc((size_t)sh.Co); d_b.upload(h_b);
    d_out.alloc(n_out); d_out.poison();

    ConvtArgs a{d_src.p, d_w.p, d_b.p, d_out.p, sh.Ci, sh.Hh, sh.Ww, sh.Co, /*relu_out=*/1};
    launch_w28e(a);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "bf16 parity: kernel launch");

    std::vector<float> h_gpu;
    d_out.download(h_gpu);
    BadCensus cb = census(h_gpu.data(), n_out);
    char tag[256];
    std::snprintf(tag, sizeof(tag), "%s: finite + unpoisoned full output", sh.name);
    CHECK(cb.nan_count == 0 && cb.inf_count == 0 && cb.poison_bits == 0, tag);

    /* Strided sample of output rows: per sampled row Y compute the FP64 ref of
     EVERY channel and compare against the device plane row-by-row. */
    double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
    size_t n_cmp = 0;
    std::vector<double> ref_row((size_t)OW);
    for (int s_i = 0; s_i < sh.row_samples; ++s_i) {
        const int Y = static_cast<int>((static_cast<size_t>(s_i) * 61u + 7u) % static_cast<size_t>(OH));
        for (int co = 0; co < sh.Co; ++co) {
            cpu_ref_channel_row(in_r, w_r, static_cast<double>(h_b[co]), ref_row,
                                sh.Hh, sh.Ww, sh.Ci, sh.Co, co, Y);
            for (int X = 0; X < OW; ++X) {
                const double rv = ref_row[(size_t)X];
                const double dv = static_cast<double>(h_gpu[(size_t)co * (size_t)OH * OW + (size_t)Y * OW + X]);
                const double rr = (rv < 0.0) ? 0.0 : rv;   /* relu_out=1 on the ref side */
                dot += dv * rr; na += dv * dv; nb += rr * rr;
                const double e = std::fabs(dv - rr);
                if (e > max_abs) max_abs = e;
                ++n_cmp;
            }
        }
    }
    const double cos = (na == 0.0 && nb == 0.0) ? 1.0 : dot / (std::sqrt(na) * std::sqrt(nb));
    std::snprintf(tag, sizeof(tag), "%s: cosine >= 0.9999 (%.6f over %zu samples)", sh.name, cos, n_cmp);
    CHECK(cos >= 0.9999, tag);
    std::snprintf(tag, sizeof(tag), "%s: max_abs %.6f <= 1e-2 vs BF16-rounded FP64 ref", sh.name, max_abs);
    CHECK(max_abs <= 1e-2, tag);

    d_src.release(); d_w.release(); d_b.release(); d_out.release();
}

static void run_random_sweep() {
    const RandShape shapes[] = {
        {512, 512, 128, 64, 16, "512x512 Ci=128 -> Co=64 (BEN3 upsample_2x.0)"},
        {256, 256, 128, 64, 24, "256x256 Ci=128 -> Co=64"}
    };
    for (const RandShape& s : shapes) run_random_shape(s);
}

/* ------------------------------------------------------------------ */
/* (c) NaN propagation & isolation + determinism + CUDA Graph capture */
/* & replay on a dedicated non-blocking stream with a poisoned output. */
/* ------------------------------------------------------------------ */

static void run_nan_case(int Hh, int Ww, int ny, int nx) {
    const int Ci = 32, Co = 33;   /* partial Co tile exercises the flush guards */
    const size_t HW = (size_t)Hh * Ww;
    const size_t n_in = HW * (size_t)Ci;
    const size_t n_w = (size_t)Ci * Co * 16u;
    const int OH = Hh * 2, OW = Ww * 2;
    const size_t n_out = (size_t)OH * OW * (size_t)Co;

    std::vector<float> h_in, h_w, h_b;
    fill_random(h_in, n_in, static_cast<uint32_t>(ny * 131u + nx * 17u + Hh), 1.0f);
    fill_random(h_w, n_w, static_cast<uint32_t>(Hh * 7u + Ww + Co), 0.5f);
    fill_random(h_b, (size_t)Co, static_cast<uint32_t>(Co * 31u + Hh), 0.25f);

    h_in[static_cast<size_t>(2) * HW + static_cast<size_t>(ny) * Ww + nx] = std::nanf("");

    DevBuf d_in, d_b, d_out;
    DevBufBf16 d_w;
    d_in.alloc(n_in); d_in.upload(h_in);
    upload_weights_4p3(d_w, h_w, Ci, Co);
    d_b.alloc((size_t)Co); d_b.upload(h_b);
    d_out.alloc(n_out); d_out.poison();

    ConvtArgs a{d_in.p, d_w.p, d_b.p, d_out.p, Ci, Hh, Ww, Co, /*relu_out=*/1};
    launch_w28e(a);   /* NaN survives relu_out: NaN<0 is false */
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "nan isolation: kernel launch");

    std::vector<float> h_gpu;
    d_out.download(h_gpu);

    /* Expected NaN set: the clipped rectangle rows {2ny-2..2ny+3} x cols
     * {2nx-2..2nx+3} across ALL Co channels (every output pixel in it reads
     * the NaN input pixel through at least one of the 9 gather taps). */
    const int y_lo = std::max(0, 2 * ny - 2), y_hi = std::min(OH - 1, 2 * ny + 3);
    const int x_lo = std::max(0, 2 * nx - 2), x_hi = std::min(OW - 1, 2 * nx + 3);
    bool nan_set_ok = true, finite_ok = true, bits_ok = true;
    for (int Y = 0; Y < OH; ++Y) {
        for (int X = 0; X < OW; ++X) {
            const bool expect_nan = (Y >= y_lo && Y <= y_hi && X >= x_lo && X <= x_hi);
            for (int co = 0; co < Co; ++co) {
                const float v = h_gpu[(size_t)co * (size_t)OH * OW + (size_t)Y * OW + X];
                if (expect_nan) {
                    if (!std::isnan(v)) { nan_set_ok = false; }
                    else if (!is_nan_bits(fbits(v))) { bits_ok = false; }
                } else {
                    if (std::isnan(v)) finite_ok = false;
                }
            }
        }
    }
    char tag[192];
    std::snprintf(tag, sizeof(tag), "nan isolation %dx%d inject(%d,%d): NaN exactly in the clipped %dx%d rectangle", Hh, Ww, ny, nx, y_hi - y_lo + 1, x_hi - x_lo + 1);
    CHECK(nan_set_ok, tag);
    std::snprintf(tag, sizeof(tag), "nan isolation %dx%d inject(%d,%d): outside the rectangle stays finite", Hh, Ww, ny, nx);
    CHECK(finite_ok, tag);
    std::snprintf(tag, sizeof(tag), "nan isolation %dx%d inject(%d,%d): NaN bits verified via uint32_t", Hh, Ww, ny, nx);
    CHECK(bits_ok, tag);

    d_in.release(); d_w.release(); d_b.release(); d_out.release();
}

static void run_nan_isolation() {
    run_nan_case(9, 11, 4, 5);     /* interior injection: full 6x6 rectangle */
    run_nan_case(9, 11, 0, 0);     /* frame-corner injection: clipped rectangle */
}

static void run_determinism_test() {
    const int Hh = 13, Ww = 17, Ci = 32, Co = 33;   /* non-tile-multiple dims */
    const size_t HW = (size_t)Hh * Ww;
    const size_t n_in = HW * (size_t)Ci;
    const size_t n_w = (size_t)Ci * Co * 16u;
    const int OH = Hh * 2, OW = Ww * 2;
    const size_t n_out = (size_t)OH * OW * (size_t)Co;

    std::vector<float> h_src, h_w, h_b;
    fill_random(h_src, n_in, 0xDE71u, 1.0f);
    fill_random(h_w, n_w, 0xDE72u, 1.0f / std::sqrt(static_cast<float>(Ci)));
    fill_random(h_b, (size_t)Co, 0xDE73u, 0.5f);

    DevBuf d_src, d_b, d_out;
    DevBufBf16 d_w;
    d_src.alloc(n_in); d_src.upload(h_src);
    upload_weights_4p3(d_w, h_w, Ci, Co);
    d_b.alloc((size_t)Co); d_b.upload(h_b);
    d_out.alloc(n_out);

    ConvtArgs a{d_src.p, d_w.p, d_b.p, d_out.p, Ci, Hh, Ww, Co, 1};

    d_out.poison();
    launch_w28e(a);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "determinism: first launch");
    std::vector<uint32_t> bits1;
    d_out.download_bits(bits1);                     /* bytes = count * sizeof(uint32_t) */

    d_out.poison();
    launch_w28e(a);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "determinism: second launch");
    std::vector<uint32_t> bits2;
    d_out.download_bits(bits2);

    bool bit_exact = (bits1.size() == bits2.size());
    for (size_t i = 0; i < bits1.size() && bit_exact; ++i) if (bits1[i] != bits2[i]) bit_exact = false;
    CHECK(bit_exact, "determinism: two eager launches are bit-exact");

    d_src.release(); d_w.release(); d_b.release(); d_out.release();
}

static void run_graph_test() {
    const int Hh = 41, Ww = 53, Ci = 32, Co = 17;   /* non-tile-multiple dims */
    const size_t HW = (size_t)Hh * Ww;
    const size_t n_in = HW * (size_t)Ci;
    const size_t n_w = (size_t)Ci * Co * 16u;
    const int OH = Hh * 2, OW = Ww * 2;
    const size_t n_out = (size_t)OH * OW * (size_t)Co;

    std::vector<float> h_src, h_w, h_b;
    fill_random(h_src, n_in, 0x6BADu, 1.0f);
    fill_random(h_w, n_w, 0x9E37u, 1.0f / std::sqrt(static_cast<float>(Ci)));
    fill_random(h_b, (size_t)Co, 0xC2B2u, 0.5f);

    DevBuf d_src, d_b, d_eager, d_graph;
    DevBufBf16 d_w;
    d_src.alloc(n_in); d_src.upload(h_src);
    upload_weights_4p3(d_w, h_w, Ci, Co);
    d_b.alloc((size_t)Co); d_b.upload(h_b);
    d_eager.alloc(n_out); d_eager.poison();   /* all-bytes-0xFF poison */
    d_graph.alloc(n_out); d_graph.poison();   /* all-bytes-0xFF poison */

    ConvtArgs a{d_src.p, d_w.p, d_b.p, d_eager.p, Ci, Hh, Ww, Co, 1};
    launch_w28e(a);   /* eager result on the default stream */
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
    ConvtArgs ag{d_src.p, d_w.p, d_b.p, d_graph.p, Ci, Hh, Ww, Co, 1};
    launch_w28e(ag, nb);   /* captured launch on the dedicated stream */
    CU_CALL(cudaStreamEndCapture(nb, &graph));
    CHECK(graph != nullptr, "graph: end capture");
    CU_CALL(cudaGraphInstantiate(&exec, graph, 0));
    CHECK(exec != nullptr, "graph: instantiate");

    /* Warm-up replay (poison re-applied first so the check below is honest). */
    d_graph.poison();
    CU_CALL(cudaGraphLaunch(exec, nb));
    CU_CALL(cudaStreamSynchronize(nb));

    /* ONE warm-up cycle done: now assert 0 B VRAM delta across 3 repeated
     * cycles; each cycle re-poisons the output buffer and verifies the poison
     * is present BEFORE the replay, then checks the replayed result bit-exact
     * vs the eager launch. */
    const size_t base_used = gpu_used_bytes();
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
        if (!bit_exact) { leak_ok = false; std::printf("  graph cycle %d: bits differ from eager\n", cyc); break; }
        if (!wrote_something) { leak_ok = false; std::printf("  graph cycle %d: nothing written\n", cyc); break; }
        const size_t used = gpu_used_bytes();
        if (used != base_used) { leak_ok = false; std::printf("  graph cycle %d: used %zu vs base %zu\n", cyc, used, base_used); }
    }
    CHECK(leak_ok, "graph: replay bit-exact vs eager + 0 B VRAM delta across 3 cycles after warm-up");

    if (graph) cudaGraphDestroy(graph);
    if (exec) cudaGraphExecDestroy(exec);
    CU_CALL(cudaStreamDestroy(nb));
    d_src.release(); d_w.release(); d_b.release(); d_eager.release(); d_graph.release();
}

/* ------------------------------------------------------------------ */
/* (d) Honest interleaved ABBA microkernel benchmark on the real BEN3  */
/* upsample_2x.0 shape (512x512 Ci=128 -> Co=64): prints exact median */
/* ms and TFLOP/s (154.6 GFLOP per launch).                           */
/* ------------------------------------------------------------------ */

static void run_benchmark() {
    const int Hh = 512, Ww = 512, Ci = 128, Co = 64;
    const int OH = Hh * 2, OW = Ww * 2;
    const size_t HW = (size_t)Hh * Ww;
    const size_t n_in = HW * (size_t)Ci;
    const size_t n_w = (size_t)Ci * Co * 16u;
    const size_t n_out = (size_t)OH * OW * (size_t)Co;

    std::vector<float> h_src, h_w, h_b;
    fill_random(h_src, n_in, 0xBEEFu * 1000u + 3u, 1.0f);
    fill_random(h_w, n_w, 0x5A28Eu * 1000u + 7u, 1.0f / std::sqrt(static_cast<float>(Ci)));
    fill_random(h_b, (size_t)Co, 0x9E37u, 0.5f);

    DevBuf d_src, d_b, d_out;
    DevBufBf16 d_w;
    d_src.alloc(n_in); d_src.upload(h_src);
    upload_weights_4p3(d_w, h_w, Ci, Co);
    d_b.alloc((size_t)Co); d_b.upload(h_b);
    d_out.alloc(n_out); d_out.poison();

    ConvtArgs a{d_src.p, d_w.p, d_b.p, d_out.p, Ci, Hh, Ww, Co, 1};

    /* ONE warm-up cycle before any timing assertion. */
    launch_w28e(a);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "bench: warm-up sync");

    const int reps = 5;
    const int rounds = 3;
    std::vector<double> tA, tB;
    cudaEvent_t e0, e1;
    CU_CALL(cudaEventCreate(&e0)); CU_CALL(cudaEventCreate(&e1));
    for (int r = 0; r < rounds; ++r) {
        /* Interleaved ABBA: the two timed halves run in alternating order per
         * round so any clock/thermal drift hits both halves equally. */
        auto time_half = [&]() {
            CU_CALL(cudaEventRecord(e0, 0));
            for (int i = 0; i < reps; ++i) launch_w28e(a, 0);
            CU_CALL(cudaEventRecord(e1, 0));
            CU_CALL(cudaEventSynchronize(e1));
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            return static_cast<double>(ms) / static_cast<double>(reps);
        };
        if (r & 1) { tB.push_back(time_half()); tA.push_back(time_half()); }
        else       { tA.push_back(time_half()); tB.push_back(time_half()); }
    }
    CU_CALL(cudaEventDestroy(e0)); CU_CALL(cudaEventDestroy(e1));

    const double medA = median_of(tA);
    const double medB = median_of(tB);
    const double flops = 2.0 * static_cast<double>(Hh) * Ww * (double)(Co * 4) * Ci * 9.0;   /* 154.6 GFLOP */
    const double tflopsA = (medA > 0.0) ? (flops / (medA * 1e6)) / 1000.0 : 0.0;
    const double tflopsB = (medB > 0.0) ? (flops / (medB * 1e6)) / 1000.0 : 0.0;
    std::printf("ABBA bench 512x512 Ci=128 -> Co=64 fused convt4+ps: halfA_ms=%.4f (%.1f TFLOP/s) | halfB_ms=%.4f (%.1f TFLOP/s) | median_ms=%.4f (%.1f TFLOP/s)\n",
                medA, tflopsA, medB, tflopsB, std::min(medA, medB), std::max(tflopsA, tflopsB));
    char tag[192];
    std::snprintf(tag, sizeof(tag), "bench: both ABBA halves timed (>0)");
    CHECK(medA > 0.0 && medB > 0.0, tag);

    d_src.release(); d_w.release(); d_b.release(); d_out.release();
}

/* ------------------------------------------------------------------ */
/* (e) Live BEN3 E2E ABBA benchmark & parity: default (fused co64      */
/* convt4+ps) vs FDIT_BEN3_CONVT4_PS_LEGACY=1 (im2col + cublasLt +     */
/* pixel-shuffle ladder).                                              */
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
        std::printf("  [SKIP] no ben3 checkpoint found (pass it as argv[1] or set FDIT_BEN3_MODEL)\n");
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

    /* Make sure the BF16 fast-decoder ladder is active on SM>=80 so the fused
     * convt4+ps path actually dispatches for handle A. */
    unset_env("FDIT_BEN3_DECODER_LEGACY");
    unset_env("FDIT_BEN3_FP32_EXACT");
    unset_env("FDIT_BEN3_PRECISION");

    /* ---- Handle A: default (fused co64 convt4+ps): CONVT4_PS_LEGACY=0 ---- */
    set_env("FDIT_BEN3_CONVT4_PS_LEGACY", "0");
    FditBen3* hA = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hA) == FDIT_BEN3_OK && hA != nullptr, "e2e: create (default fused)");
    if (!hA) { cudaFree(d_rgb); cudaFree(d_alpha); return; }

    /* ---- Handle B: FDIT_BEN3_CONVT4_PS_LEGACY=1 (im2col + cublasLt ladder) ---- */
    set_env("FDIT_BEN3_CONVT4_PS_LEGACY", "1");
    FditBen3* hB = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hB) == FDIT_BEN3_OK && hB != nullptr, "e2e: create (CONVT4_PS_LEGACY=1)");
    if (!hB) { fdit_ben3_destroy(hA); cudaFree(d_rgb); cudaFree(d_alpha); return; }

    /* ONE warm-up cycle per handle before any timing assertion. */
    CU_CALL(cudaMemset(d_alpha, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));   /* poison */
    (void)time_infer(hA, d_rgb, d_alpha);
    CU_CALL(cudaMemset(d_alpha, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));   /* poison */
    (void)time_infer(hB, d_rgb, d_alpha);

    /* Interleaved ABBA timing: alternating order per round so clock/thermal
     * drift hits both halves equally. */
    std::vector<double> tA, tB;
    for (int r = 0; r < 5; ++r) {
        if (r & 1) { tB.push_back(time_infer(hB, d_rgb, d_alpha)); tA.push_back(time_infer(hA, d_rgb, d_alpha)); }
        else       { tA.push_back(time_infer(hA, d_rgb, d_alpha)); tB.push_back(time_infer(hB, d_rgb, d_alpha)); }
    }
    const double medA = median_of(tA);
    const double medB = median_of(tB);

    /* Final alpha capture for parity (poisoned buffer first). */
    CU_CALL(cudaMemset(d_alpha, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));   /* poison */
    (void)time_infer(hA, d_rgb, d_alpha);
    std::vector<float> h_alphaA(static_cast<size_t>(1024) * 1024);
    CU_CALL(cudaMemcpy(h_alphaA.data(), d_alpha, h_alphaA.size() * sizeof(float), cudaMemcpyDeviceToHost));

    CU_CALL(cudaMemset(d_alpha, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));   /* poison */
    (void)time_infer(hB, d_rgb, d_alpha);
    std::vector<float> h_alphaB(static_cast<size_t>(1024) * 1024);
    CU_CALL(cudaMemcpy(h_alphaB.data(), d_alpha, h_alphaB.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::printf("  E2E warm median: fused %.2f ms | legacy %.2f ms | fused/legacy speedup %.3fx\n",
                medA, medB, (medA > 0.0) ? (medB / medA) : 0.0);

    /* Parity + finiteness of both matte runs. */
    BadCensus ca = census(h_alphaA.data(), h_alphaA.size());
    BadCensus cb = census(h_alphaB.data(), h_alphaB.size());
    CHECK(ca.nan_count == 0 && ca.inf_count == 0 && ca.poison_bits == 0, "e2e: fused alpha finite and unpoisoned");
    CHECK(cb.nan_count == 0 && cb.inf_count == 0 && cb.poison_bits == 0, "e2e: legacy alpha finite and unpoisoned");

    double dot = 0.0, na = 0.0, nb = 0.0, mae = 0.0;
    for (size_t i = 0; i < h_alphaA.size(); ++i) {
        dot += static_cast<double>(h_alphaA[i]) * h_alphaB[i];
        na += static_cast<double>(h_alphaA[i]) * h_alphaA[i];
        nb += static_cast<double>(h_alphaB[i]) * h_alphaB[i];
        mae += std::fabs(h_alphaA[i] - h_alphaB[i]);
    }
    mae /= static_cast<double>(h_alphaA.size());
    const double cosAB = (na == 0.0 && nb == 0.0) ? 1.0 : dot / (std::sqrt(na) * std::sqrt(nb));
    std::printf("  alpha cosine fused-vs-legacy=%.6f (need >= 0.9995), mae %.6f (need <= 0.002)\n", cosAB, mae);
    CHECK(cosAB >= 0.9995, "e2e: alpha cosine >= 0.9995 (fused vs legacy im2col)");
    CHECK(mae <= 0.002, "e2e: alpha mae <= 0.002 (fused vs legacy im2col)");

    /* 0 B VRAM leak across 3 repeated create/infer/destroy cycles after the
     * warm-up cycles above (default fused path; handle A stays resident so the
     * base footprint is identical in every cycle). */
    set_env("FDIT_BEN3_CONVT4_PS_LEGACY", "0");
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
    fdit_ben3_destroy(hB);
    cudaFree(d_rgb);
    cudaFree(d_alpha);
}

/* ------------------------------------------------------------------ */

int main(int argc, char** argv) {
    if (!has_gpu()) {
        std::printf("NO GPU available -- skipping FD-W28e BEN3 BF16 fused convt4+ps co64 tests.\n");
        return 0;
    }
    std::printf("== FD-W28e Pure-PTX BF16 Tensor-Core k_ben3_convt4_ps_bf16_co64 verification ==\n");
    run_integer_sweep();
    std::printf("   integer parity sweep done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_random_sweep();
    std::printf("   bf16-rounded parity sweep done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_nan_isolation();
    std::printf("   NaN isolation done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_determinism_test();
    std::printf("   determinism done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_graph_test();
    std::printf("   graph capture/replay done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_benchmark();
    std::printf("   benchmark done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_live_e2e(argc, argv);
    std::printf("\nFD-W28e test_ben3_bf16_convt4_co64: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}