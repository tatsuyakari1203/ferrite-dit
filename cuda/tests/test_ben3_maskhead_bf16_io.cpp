/* ===================================================================
 * FD-W28i — BEN3 End-to-End BF16-IO Mask-Head Pipeline verification &
 * honest ABBA suite for cuda/src/fdit_ben3.cu:
 *
 *   a) Exact-integer bit-parity of ALL FIVE new BF16-IO kernels vs their
 *      FP32-IO counterparts AND vs FP64 CPU references: with exact-BF16
 *      integer inputs/weights every intermediate is lossless in BF16, so
 *      the BF16 output halfwords are BIT-IDENTICAL to round_bf16(FP32 out)
 *      and max_abs == 0.0 EXACTLY vs the FP64 golden.
 *   b) Random-float parity of the full 5-layer mask_head chain (output_conv1
 *      + upsample_2x.0 + upsample_2x.2 + mask_heads.0 + mask_heads.2):
 *      BF16-IO chain vs FP32-IO chain cosine >= 0.9999 (BF16 truncation of
 *      the four intermediate scratch tensors is the ONLY difference).
 *   c) Standalone microbench of the 5-layer mask_head chain comparing the
 *      FP32-IO ladder vs the BF16-IO ladder (warm medians printed).
 *   d) CUDA Graph capture/replay bit-exact test chaining ALL FIVE new
 *      kernels on a dedicated cudaStreamNonBlocking stream: outputs poisoned
 *      before capture and before EVERY replay, replays bit-exact vs eager.
 *   e) Live BEN3 1024x1024 E2E ABBA benchmark (only when FDIT_BEN3_WEIGHTS
 *      is set to an existing checkpoint; cleanly skipped otherwise):
 *      A = FDIT_BEN3_MASKHEAD_BF16_OFF=1 (FD-W28h FP32 scratch baseline) vs
 *      B = "0" (FD-W28i BF16-IO mask_head), env re-set BEFORE EVERY infer
 *      call, 8 interleaved runs each after warm-up; verifying bestA == bestB,
 *      alpha cosine >= 0.9999, mae <= 0.001, peak scratch VRAM savings
 *      >= 380 MiB between two fresh handles via cudaMemGetInfo (the four
 *      mask_head scratch tensors S_OC1/S_UPS/S_MH2/S_MH3 halve to BF16), and
 *      0 B VRAM leak across 3 create/infer/destroy cycles.
 *
 * Test hygiene: every device buffer goes through cudaMalloc + cudaMemcpy with
 * byte counts multiplied by sizeof(T) (host vector .data() is NEVER passed to
 * a kernel); device output buffers are poisoned (all-bytes-0xFF / all-bytes-
 * 0xFFFF uploads) before use and before CUDA Graph capture & replay; NaN
 * checks use std::isnan plus uint32_t bit comparison (never x != NAN); BF16
 * raw bits go through memcpy / __nv_bfloat16_raw -- NEVER static_cast<uint16_t>
 * (__nv_bfloat16); clean return (g_fail == 0 ? 0 : 1).
 *
 * Link contract: this TU is PURE HOST C++. It drives the kernels through the
 * extern "C" hidden+weak bridge launchers fdit_ben3.cu exports for this test
 * (ben3_w28i_conv3x3_co64_f32_bf16_launch, ben3_w28i_conv3x3_co64_bf16_io_launch,
 * ben3_w28i_convt4_ps_bf16io_launch, ben3_w28i_conv3x3_co32_bf16io_launch,
 * ben3_w28i_conv1x1_sig_bf16_launch) plus the pre-existing FP32-IO bridges
 * (ben3_w28c_conv3x3_bf16_co64_launch, ben3_w28e_convt4_ps_bf16_co64_launch,
 * ben3_w28g_conv3x3_bf16_co32_fast_launch, ben3_w28g_conv1x1_c32_to_1_sigmoid_launch)
 * and the public fdit_ben3_create / fdit_ben3_infer_alpha_f32 / fdit_ben3_destroy
 * ABI for the live E2E half. The weights path comes from getenv("FDIT_BEN3_WEIGHTS")
 * with a safe argv[1] fallback -- zero private paths anywhere in this file.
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

extern "C" void ben3_w28i_conv3x3_co64_f32_bf16_launch(const float* src, const __nv_bfloat16* w3x3_bf16,
                                                       const float* bias, __nv_bfloat16* dst_bf16,
                                                       int Ci, int Hh, int Ww, int Co,
                                                       int relu_in, int relu_out, cudaStream_t st);
extern "C" void ben3_w28i_conv3x3_co64_bf16_io_launch(const __nv_bfloat16* src_bf16, const __nv_bfloat16* w3x3_bf16,
                                                      const float* bias, __nv_bfloat16* dst_bf16,
                                                      int Ci, int Hh, int Ww, int Co,
                                                      int relu_in, int relu_out, cudaStream_t st);
extern "C" void ben3_w28i_convt4_ps_bf16io_launch(const __nv_bfloat16* src_bf16, const __nv_bfloat16* w4p3_bf16,
                                                  const float* bias, __nv_bfloat16* dst_bf16,
                                                  int Ci, int Hh, int Ww, int Co, int relu_out, cudaStream_t st);
extern "C" void ben3_w28i_conv3x3_co32_bf16io_launch(const __nv_bfloat16* src_bf16, const __nv_bfloat16* w3x3_bf16,
                                                     const float* bias, __nv_bfloat16* dst_bf16,
                                                     int Ci, int Hh, int Ww, int Co,
                                                     int relu_in, int relu_out, cudaStream_t st);
extern "C" void ben3_w28i_conv1x1_sig_bf16_launch(const __nv_bfloat16* src_bf16, const float* w,
                                                  const float* bias, float* dst, int Sdst, cudaStream_t st);

/* Pre-existing FP32-IO counterparts used as parity references. */
extern "C" void ben3_w28c_conv3x3_bf16_co64_launch(const float* src, const __nv_bfloat16* w3x3_bf16,
                                                   const float* bias, float* dst,
                                                   int Ci, int Hh, int Ww, int Co,
                                                   int relu_in, int relu_out, cudaStream_t st);
extern "C" void ben3_w28e_convt4_ps_bf16_co64_launch(const float* src, const __nv_bfloat16* w4p3_bf16,
                                                     const float* bias, float* dst,
                                                     int Ci, int Hh, int Ww, int Co, int relu_out, cudaStream_t st);
extern "C" void ben3_w28g_conv3x3_bf16_co32_fast_launch(const float* src, const __nv_bfloat16* w3x3_bf16,
                                                        const float* bias, float* dst,
                                                        int Ci, int Hh, int Ww, int Co,
                                                        int relu_in, int relu_out, cudaStream_t st);
extern "C" void ben3_w28g_conv1x1_c32_to_1_sigmoid_launch(const float* src, const float* w,
                                                          const float* bias, float* dst, int Sdst, cudaStream_t st);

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
    void download_bits(std::vector<uint16_t>& h) const { /* bytes = count * sizeof(uint16_t) */
        h.resize(n);
        CU_CALL(cudaMemcpy(h.data(), p, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    }
    void poison() {                     /* fill with the all-bytes-0xFFFF pattern */
        std::vector<uint16_t> pat(n, 0xFFFFu);
        CU_CALL(cudaMemcpy(p, pat.data(), pat.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    }
    bool all_poison() const {           /* verify every halfword == 0xFFFFu via uint16_t bits */
        std::vector<uint16_t> h; download_bits(h);
        for (size_t i = 0; i < h.size(); ++i) if (h[i] != 0xFFFFu) return false;
        return true;
    }
    void release() { if (p) CU_CALL(cudaFree(p)); p = nullptr; n = 0; }
};

/* ------------------------------------------------------------------ */
/* CPU references & bit helpers                                         */
/* ------------------------------------------------------------------ */

/* IEEE BF16 round-to-nearest-even of one FP32 value, returned as the FP32
 * number with the low mantissa bits zeroed (exactly what cvt.rn.bf16x2.f32 /
 * __float2bfloat16 produce on the device). NaN payloads survive the round-trip. */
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

static uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, sizeof(u)); return u; }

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

/* FP32 -> BF16 halfword bits via the same RN-to-even rule as the device. */
static uint16_t f32_to_bf16_bits(float x) {
    return static_cast<uint16_t>(fbits(round_bf16_cpu(x)) >> 16);
}

/* BF16 halfword bits -> FP32 value (low mantissa bits zeroed). */
static float bf16_bits_to_f32(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

static double cosine_sim_f(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) || std::isnan(b[i])) continue;
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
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
/* Weight packing helpers (device pointers only -- never host .data()). */
/* ------------------------------------------------------------------ */

/* Zero-division [Co,Ci,9] -> [Co,9,Ci] (#c3) repack on the host:
 * out[((co*9+tap)*Ci)+ci] = in[((co*Ci+ci)*9)+tap], then BF16-round and upload. */
static void upload_weights_c3(DevBufBf16& d_w, const std::vector<float>& h_w_oihw, int Co, int Ci) {
    const size_t n = static_cast<size_t>(Co) * static_cast<size_t>(Ci) * 9u;
    std::vector<__nv_bfloat16> h_wc(n);
    for (int co = 0; co < Co; ++co) {
        for (int tap = 0; tap < 9; ++tap) {
            for (int ci = 0; ci < Ci; ++ci) {
                const float v = h_w_oihw[(static_cast<size_t>(co) * Ci + ci) * 9u + tap];
                h_wc[(static_cast<size_t>(co) * 9u + tap) * Ci + ci] = f32_to_bf16_host(v);
            }
        }
    }
    d_w.alloc(n);
    d_w.upload(h_wc);
}

/* Direct BF16 upload of an already-[Co4,9,Ci] (#4p3)-layout host weight vector. */
static void upload_weights_4p3(DevBufBf16& d_w, const std::vector<float>& h_w) {
    std::vector<__nv_bfloat16> h_wc(h_w.size());
    for (size_t i = 0; i < h_w.size(); ++i) h_wc[i] = f32_to_bf16_host(h_w[i]);
    d_w.alloc(h_w.size());
    d_w.upload(h_wc);
}

/* ------------------------------------------------------------------ */
/* FP64 CPU references                                                  */
/* ------------------------------------------------------------------ */

/* Conv3x3 golden: NCHW src [Ci,Hh,Ww], weights [Co,Ci,9] (tap = ky*3+kx), ZERO
 * padding, relu_in clamp before the multiply, FP32 bias init, relu_out clamp. */
static void cpu_ref_conv3x3(const std::vector<float>& src, const std::vector<float>& w,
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

/* ConvT4 s2 p1 + 2x2 pixel-shuffle golden over the [Co4,9,Ci] (#4p3) layout:
 * output pixel (co, oy=2y+py_sub, ox=2x+px_sub) with co4 = co*4+py_sub*2+px_sub
 * gathers the 3x3 input neighborhood (dy,dx) in {-1,0,+1}^2 via tap=(dy+1)*3+(dx+1),
 * ZERO padding, FP32 bias init per output channel co, relu_out clamp. */
static void cpu_ref_convt4_ps(const std::vector<float>& src, const std::vector<float>& w4p3,
                              const std::vector<float>* bias, std::vector<double>& out,
                              int Hh, int Ww, int Ci, int Co, int relu_out) {
    const size_t HW = static_cast<size_t>(Hh) * Ww;
    const int OH = Hh * 2, OW = Ww * 2;
    const size_t OHW = static_cast<size_t>(OH) * OW;
    out.assign(OHW * static_cast<size_t>(Co), 0.0);
    for (int co = 0; co < Co; ++co) {
        for (int py_sub = 0; py_sub < 2; ++py_sub) {
            for (int px_sub = 0; px_sub < 2; ++px_sub) {
                const int co4 = co * 4 + py_sub * 2 + px_sub;
                for (int y = 0; y < Hh; ++y) {
                    for (int x = 0; x < Ww; ++x) {
                        double acc = bias ? static_cast<double>((*bias)[co]) : 0.0;
                        for (int dy = -1; dy <= 1; ++dy) {
                            const int iy = y + dy;
                            if (iy < 0 || iy >= Hh) continue;       /* zero padding */
                            for (int dx = -1; dx <= 1; ++dx) {
                                const int ix = x + dx;
                                if (ix < 0 || ix >= Ww) continue;   /* zero padding */
                                const int tap = (dy + 1) * 3 + (dx + 1);
                                for (int ci = 0; ci < Ci; ++ci) {
                                    acc += static_cast<double>(src[static_cast<size_t>(ci) * HW + static_cast<size_t>(iy) * Ww + ix])
                                         * static_cast<double>(w4p3[(static_cast<size_t>(co4) * 9u + tap) * Ci + ci]);
                                }
                            }
                        }
                        if (relu_out && acc < 0.0) acc = 0.0;
                        out[static_cast<size_t>(co) * OHW + static_cast<size_t>(2 * y + py_sub) * OW + (2 * x + px_sub)] = acc;
                    }
                }
            }
        }
    }
}

/* Conv1x1(32 -> 1) + sigmoid golden over [32,Sdst] BF16-IO source layout. */
static void cpu_ref_conv1x1_sig(const std::vector<float>& src, const std::vector<float>& w,
                                float bias, std::vector<double>& out, int Sdst) {
    out.assign(static_cast<size_t>(Sdst), 0.0);
    for (int idx = 0; idx < Sdst; ++idx) {
        double acc = static_cast<double>(bias);
        for (int c = 0; c < 32; ++c) {
            acc += static_cast<double>(src[static_cast<size_t>(c) * Sdst + idx]) * static_cast<double>(w[c]);
        }
        out[idx] = 1.0 / (1.0 + std::exp(-acc));
    }
}

/* ------------------------------------------------------------------ */
/* (a) Exact-integer bit-parity of all five new kernels vs their        */
/* FP32-IO counterparts AND the FP64 golden references.                 */
/* ------------------------------------------------------------------ */

/* Conv3x3 Co>32 family: runs the FP32-IO co64 kernel and BOTH new BF16-IO
 * variants on identical exact-BF16 integer data and asserts the BF16 output
 * halfwords are BIT-IDENTICAL to round_bf16(FP32 out) plus max_abs == 0.0 vs
 * the FP64 golden. */
static void run_co64_int_case(int Hh, int Ww, int Ci, int Co, int relu_in, int relu_out, int use_bias, uint32_t seed) {
    const size_t HW = static_cast<size_t>(Hh) * Ww;
    const size_t n_in = HW * static_cast<size_t>(Ci);
    const size_t n_w = static_cast<size_t>(Co) * static_cast<size_t>(Ci) * 9u;
    const size_t n_out = HW * static_cast<size_t>(Co);

    std::vector<float> h_in, h_w, h_b;
    fill_integer(h_in, n_in, seed);
    fill_integer(h_w, n_w, seed ^ 0x9E3779B9u);
    if (use_bias) fill_integer(h_b, static_cast<size_t>(Co), seed ^ 0xC2B2AE35u);

    DevBuf d_in, d_b, d_out_f32;
    DevBufBf16 d_in_b, d_w, d_out_b;
    d_in.alloc(n_in);     d_in.upload(h_in);
    d_out_f32.alloc(n_out); d_out_f32.poison();
    std::vector<__nv_bfloat16> h_inb(n_in);
    for (size_t i = 0; i < n_in; ++i) h_inb[i] = f32_to_bf16_host(h_in[i]);   /* lossless on integers */
    d_in_b.alloc(n_in);   d_in_b.upload(h_inb);
    upload_weights_c3(d_w, h_w, Co, Ci);
    d_out_b.alloc(n_out); d_out_b.poison();
    if (use_bias) { d_b.alloc(static_cast<size_t>(Co)); d_b.upload(h_b); } else { d_b.alloc(1); }

    const float* bp = use_bias ? d_b.p : nullptr;
    ben3_w28c_conv3x3_bf16_co64_launch(d_in.p, d_w.p, bp, d_out_f32.p, Ci, Hh, Ww, Co, relu_in, relu_out, nullptr);
    ben3_w28i_conv3x3_co64_f32_bf16_launch(d_in.p, d_w.p, bp, d_out_b.p, Ci, Hh, Ww, Co, relu_in, relu_out, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "co64 int: f32_to_bf16 launch");

    std::vector<float> h_f32;
    d_out_f32.download(h_f32);
    std::vector<uint16_t> bits_f2b;
    d_out_b.download_bits(bits_f2b);
    bool bit_exact = bits_f2b.size() == n_out;
    for (size_t i = 0; i < n_out && bit_exact; ++i) {
        if (bits_f2b[i] != f32_to_bf16_bits(h_f32[i])) bit_exact = false;
    }
    char tag[256];
    std::snprintf(tag, sizeof(tag), "co64 f32_to_bf16 %dx%d Ci=%d Co=%d ri=%d ro=%d b=%d: BIT-IDENTICAL vs round_bf16(FP32 out)",
                  Hh, Ww, Ci, Co, relu_in, relu_out, use_bias);
    CHECK(bit_exact, tag);

    /* BF16-IO variant on the same integer data must produce the SAME bits. */
    d_out_b.poison();
    ben3_w28i_conv3x3_co64_bf16_io_launch(d_in_b.p, d_w.p, bp, d_out_b.p, Ci, Hh, Ww, Co, relu_in, relu_out, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "co64 int: bf16_io launch");
    std::vector<uint16_t> bits_bio;
    d_out_b.download_bits(bits_bio);
    bool io_bit_exact = bits_bio.size() == n_out;
    for (size_t i = 0; i < n_out && io_bit_exact; ++i) {
        if (bits_bio[i] != f32_to_bf16_bits(h_f32[i])) io_bit_exact = false;
    }
    std::snprintf(tag, sizeof(tag), "co64 bf16_io %dx%d Ci=%d Co=%d ri=%d ro=%d b=%d: BIT-IDENTICAL vs round_bf16(FP32 out)",
                  Hh, Ww, Ci, Co, relu_in, relu_out, use_bias);
    CHECK(io_bit_exact, tag);

    /* FP64 golden: max_abs == 0.0 EXACTLY (BF16 is lossless on {-2..2} integers). */
    std::vector<double> ref;
    cpu_ref_conv3x3(h_in, h_w, use_bias ? &h_b : nullptr, ref, Hh, Ww, Ci, Co, relu_in, relu_out);
    double max_abs = 0.0;
    for (size_t i = 0; i < n_out; ++i) {
        const double e = std::fabs(ref[i] - static_cast<double>(bf16_bits_to_f32(bits_bio[i])));
        if (e > max_abs) max_abs = e;
    }
    std::snprintf(tag, sizeof(tag), "co64 %dx%d Ci=%d Co=%d: max_abs == 0.0 vs FP64 golden", Hh, Ww, Ci, Co);
    CHECK(max_abs == 0.0, tag);

    BadCensus cb = census(h_f32.data(), n_out);
    std::snprintf(tag, sizeof(tag), "co64 %dx%d: no untouched poison / NaN / Inf", Hh, Ww);
    CHECK(cb.poison_bits == 0 && cb.nan_count == 0 && cb.inf_count == 0, tag);

    d_in.release(); d_in_b.release(); d_w.release(); d_b.release(); d_out_f32.release(); d_out_b.release();
}

/* ConvT4 pixel-shuffle integer parity: FP32-IO vs BF16-IO vs FP64 golden. */
static void run_convt4_int_case(int Hh, int Ww, int Ci, int Co, int relu_out, int use_bias, uint32_t seed) {
    const size_t HW = static_cast<size_t>(Hh) * Ww;
    const int OH = Hh * 2, OW = Ww * 2;
    const size_t OHW = static_cast<size_t>(OH) * OW;
    const size_t n_in = HW * static_cast<size_t>(Ci);
    const size_t Co4 = static_cast<size_t>(Co) * 4u;
    const size_t n_w = Co4 * 9u * static_cast<size_t>(Ci);
    const size_t n_out = OHW * static_cast<size_t>(Co);

    std::vector<float> h_in, h_w4p3, h_b;
    fill_integer(h_in, n_in, seed);
    fill_integer(h_w4p3, n_w, seed ^ 0x9E3779B9u);
    if (use_bias) fill_integer(h_b, static_cast<size_t>(Co), seed ^ 0xC2B2AE35u);

    DevBuf d_in, d_b, d_out_f32;
    DevBufBf16 d_in_b, d_w, d_out_b;
    d_in.alloc(n_in);     d_in.upload(h_in);
    d_out_f32.alloc(n_out); d_out_f32.poison();
    std::vector<__nv_bfloat16> h_inb(n_in);
    for (size_t i = 0; i < n_in; ++i) h_inb[i] = f32_to_bf16_host(h_in[i]);
    d_in_b.alloc(n_in);   d_in_b.upload(h_inb);
    upload_weights_4p3(d_w, h_w4p3);
    d_out_b.alloc(n_out); d_out_b.poison();
    if (use_bias) { d_b.alloc(static_cast<size_t>(Co)); d_b.upload(h_b); } else { d_b.alloc(1); }

    const float* bp = use_bias ? d_b.p : nullptr;
    ben3_w28e_convt4_ps_bf16_co64_launch(d_in.p, d_w.p, bp, d_out_f32.p, Ci, Hh, Ww, Co, relu_out, nullptr);
    ben3_w28i_convt4_ps_bf16io_launch(d_in_b.p, d_w.p, bp, d_out_b.p, Ci, Hh, Ww, Co, relu_out, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "convt4 int: kernel launches");

    std::vector<float> h_f32;
    std::vector<uint16_t> bits_bio;
    d_out_f32.download(h_f32);
    d_out_b.download_bits(bits_bio);

    bool bit_exact = bits_bio.size() == n_out;
    for (size_t i = 0; i < n_out && bit_exact; ++i) {
        if (bits_bio[i] != f32_to_bf16_bits(h_f32[i])) bit_exact = false;
    }
    char tag[256];
    std::snprintf(tag, sizeof(tag), "convt4 bf16io %dx%d Ci=%d Co=%d ro=%d b=%d: BIT-IDENTICAL vs round_bf16(FP32 out)",
                  Hh, Ww, Ci, Co, relu_out, use_bias);
    CHECK(bit_exact, tag);

    std::vector<double> ref;
    cpu_ref_convt4_ps(h_in, h_w4p3, use_bias ? &h_b : nullptr, ref, Hh, Ww, Ci, Co, relu_out);
    double max_abs = 0.0;
    for (size_t i = 0; i < n_out; ++i) {
        const double e = std::fabs(ref[i] - static_cast<double>(bf16_bits_to_f32(bits_bio[i])));
        if (e > max_abs) max_abs = e;
    }
    std::snprintf(tag, sizeof(tag), "convt4 %dx%d Ci=%d Co=%d: max_abs == 0.0 vs FP64 golden", Hh, Ww, Ci, Co);
    CHECK(max_abs == 0.0, tag);

    BadCensus cb = census(h_f32.data(), n_out);
    std::snprintf(tag, sizeof(tag), "convt4 %dx%d: no untouched poison / NaN / Inf", Hh, Ww);
    CHECK(cb.poison_bits == 0 && cb.nan_count == 0 && cb.inf_count == 0, tag);

    d_in.release(); d_in_b.release(); d_w.release(); d_b.release(); d_out_f32.release(); d_out_b.release();
}

/* Conv3x3 Co<=32 fast-family integer parity: FP32-IO vs BF16-IO vs FP64 golden. */
static void run_co32_int_case(int Hh, int Ww, int Ci, int Co, int relu_in, int relu_out, int use_bias, uint32_t seed) {
    const size_t HW = static_cast<size_t>(Hh) * Ww;
    const size_t n_in = HW * static_cast<size_t>(Ci);
    const size_t n_w = static_cast<size_t>(Co) * static_cast<size_t>(Ci) * 9u;
    const size_t n_out = HW * static_cast<size_t>(Co);

    std::vector<float> h_in, h_w, h_b;
    fill_integer(h_in, n_in, seed);
    fill_integer(h_w, n_w, seed ^ 0x9E3779B9u);
    if (use_bias) fill_integer(h_b, static_cast<size_t>(Co), seed ^ 0xC2B2AE35u);

    DevBuf d_in, d_b, d_out_f32;
    DevBufBf16 d_in_b, d_w, d_out_b;
    d_in.alloc(n_in);     d_in.upload(h_in);
    d_out_f32.alloc(n_out); d_out_f32.poison();
    std::vector<__nv_bfloat16> h_inb(n_in);
    for (size_t i = 0; i < n_in; ++i) h_inb[i] = f32_to_bf16_host(h_in[i]);
    d_in_b.alloc(n_in);   d_in_b.upload(h_inb);
    upload_weights_c3(d_w, h_w, Co, Ci);
    d_out_b.alloc(n_out); d_out_b.poison();
    if (use_bias) { d_b.alloc(static_cast<size_t>(Co)); d_b.upload(h_b); } else { d_b.alloc(1); }

    const float* bp = use_bias ? d_b.p : nullptr;
    ben3_w28g_conv3x3_bf16_co32_fast_launch(d_in.p, d_w.p, bp, d_out_f32.p, Ci, Hh, Ww, Co, relu_in, relu_out, nullptr);
    ben3_w28i_conv3x3_co32_bf16io_launch(d_in_b.p, d_w.p, bp, d_out_b.p, Ci, Hh, Ww, Co, relu_in, relu_out, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "co32 int: kernel launches");

    std::vector<float> h_f32;
    std::vector<uint16_t> bits_bio;
    d_out_f32.download(h_f32);
    d_out_b.download_bits(bits_bio);

    bool bit_exact = bits_bio.size() == n_out;
    for (size_t i = 0; i < n_out && bit_exact; ++i) {
        if (bits_bio[i] != f32_to_bf16_bits(h_f32[i])) bit_exact = false;
    }
    char tag[256];
    std::snprintf(tag, sizeof(tag), "co32 bf16io %dx%d Ci=%d Co=%d ri=%d ro=%d b=%d: BIT-IDENTICAL vs round_bf16(FP32 out)",
                  Hh, Ww, Ci, Co, relu_in, relu_out, use_bias);
    CHECK(bit_exact, tag);

    std::vector<double> ref;
    cpu_ref_conv3x3(h_in, h_w, use_bias ? &h_b : nullptr, ref, Hh, Ww, Ci, Co, relu_in, relu_out);
    double max_abs = 0.0;
    for (size_t i = 0; i < n_out; ++i) {
        const double e = std::fabs(ref[i] - static_cast<double>(bf16_bits_to_f32(bits_bio[i])));
        if (e > max_abs) max_abs = e;
    }
    std::snprintf(tag, sizeof(tag), "co32 %dx%d Ci=%d Co=%d: max_abs == 0.0 vs FP64 golden", Hh, Ww, Ci, Co);
    CHECK(max_abs == 0.0, tag);

    BadCensus cb = census(h_f32.data(), n_out);
    std::snprintf(tag, sizeof(tag), "co32 %dx%d: no untouched poison / NaN / Inf", Hh, Ww);
    CHECK(cb.poison_bits == 0 && cb.nan_count == 0 && cb.inf_count == 0, tag);

    d_in.release(); d_in_b.release(); d_w.release(); d_b.release(); d_out_f32.release(); d_out_b.release();
}

/* Conv1x1(32->1)+sigmoid integer parity: with exact-BF16 integer source/weights the
 * FP32-IO and BF16-IO kernels compute IDENTICAL FP32 accumulators -> BIT-EXACT FP32
 * outputs plus max_abs == 0.0 vs the FP64 golden sigmoid. */
static void run_sig_int_case(int Sdst, int use_bias_val, uint32_t seed) {
    const size_t n_src = 32u * static_cast<size_t>(Sdst);
    std::vector<float> h_src, h_w;
    fill_integer(h_src, n_src, seed);
    fill_integer(h_w, 32, seed ^ 0xC2B2AE35u);
    const float bv = use_bias_val ? 0.5f : 0.0f;

    DevBuf d_src_f32, d_w, d_b, d_out_f32, d_out_bf16;
    DevBufBf16 d_src_b;
    d_src_f32.alloc(n_src); d_src_f32.upload(h_src);
    std::vector<__nv_bfloat16> h_srcb(n_src);
    for (size_t i = 0; i < n_src; ++i) h_srcb[i] = f32_to_bf16_host(h_src[i]);
    d_src_b.alloc(n_src);   d_src_b.upload(h_srcb);
    d_w.alloc(32);          d_w.upload(h_w);
    d_b.alloc(1);           { std::vector<float> hb(1, bv); d_b.upload(hb); }
    d_out_f32.alloc(static_cast<size_t>(Sdst)); d_out_f32.poison();
    d_out_bf16.alloc(static_cast<size_t>(Sdst)); d_out_bf16.poison();

    ben3_w28g_conv1x1_c32_to_1_sigmoid_launch(d_src_f32.p, d_w.p, d_b.p, d_out_f32.p, Sdst, nullptr);
    ben3_w28i_conv1x1_sig_bf16_launch(d_src_b.p, d_w.p, d_b.p, d_out_bf16.p, Sdst, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "sig int: kernel launches");

    std::vector<uint32_t> a32, b32;
    d_out_f32.download_bits(a32);
    d_out_bf16.download_bits(b32);
    bool bit_exact = a32.size() == b32.size() && a32.size() == static_cast<size_t>(Sdst);
    for (size_t i = 0; bit_exact && i < a32.size(); ++i) if (a32[i] != b32[i]) bit_exact = false;
    char tag[192];
    std::snprintf(tag, sizeof(tag), "sig bf16 Sdst=%d: BIT-EXACT vs FP32-IO kernel on lossless-integer input", Sdst);
    CHECK(bit_exact, tag);

    std::vector<double> ref;
    cpu_ref_conv1x1_sig(h_src, h_w, bv, ref, Sdst);
    std::vector<float> h_out;
    d_out_bf16.download(h_out);
    double max_abs = 0.0;
    for (int i = 0; i < Sdst; ++i) {
        const double e = std::fabs(ref[i] - static_cast<double>(h_out[i]));
        if (e > max_abs) max_abs = e;
    }
    std::snprintf(tag, sizeof(tag), "sig Sdst=%d: max_abs <= 1e-7 vs FP64 golden sigmoid", Sdst);
    CHECK(max_abs <= 1e-7, tag);

    BadCensus cb = census(h_out.data(), static_cast<size_t>(Sdst));
    CHECK(cb.poison_bits == 0 && cb.nan_count == 0 && cb.inf_count == 0, "sig: no untouched poison / NaN / Inf");

    d_src_f32.release(); d_src_b.release(); d_w.release(); d_b.release();
    d_out_f32.release(); d_out_bf16.release();
}

static void run_integer_parity() {
    /* Co>32 family (output_conv1 shape class + upsample_2x.2 shape class). */
    run_co64_int_case(17, 17, 64, 64, 0, 0, 1, 0x51A0u + 1u);
    run_co64_int_case(8, 15, 48, 80, 1, 1, 0, 0x51A0u + 2u);
    run_co64_int_case(7, 8, 32, 48, 0, 1, 1, 0x51A0u + 3u);
    run_co64_int_case(16, 16, 64, 64, 1, 0, 1, 0x51A0u + 4u);
    /* ConvT4 pixel-shuffle family (upsample_2x.0 shape class). */
    run_convt4_int_case(9, 9, 64, 8, 1, 1, 0x51A0u + 5u);
    run_convt4_int_case(5, 7, 48, 4, 0, 0, 0x51A0u + 6u);
    run_convt4_int_case(8, 8, 64, 17, 1, 1, 0x51A0u + 7u);
    /* Co<=32 fast family (mask_heads.{best}.0 shape class). */
    run_co32_int_case(17, 17, 64, 32, 0, 1, 1, 0x51A0u + 8u);
    run_co32_int_case(8, 15, 48, 16, 1, 0, 0, 0x51A0u + 9u);
    run_co32_int_case(7, 7, 32, 32, 0, 0, 1, 0x51A0u + 10u);
    /* Conv1x1+sigmoid family (mask_heads.{best}.2 shape class). */
    run_sig_int_case(4096, 1, 0x51A0u + 11u);
    run_sig_int_case(257, 0, 0x51A0u + 12u);
}

/* ------------------------------------------------------------------ */
/* (b)+(c) Random-float chain parity & microbench: the full 5-layer     */
/* mask_head ladder (output_conv1 -> upsample_2x.0 -> upsample_2x.2 -> */
/* mask_heads.0 -> mask_heads.2) at BEN3 geometry scaled to fit the     */
/* runtime gate: FP32-IO ladder vs BF16-IO ladder.                      */
/* ------------------------------------------------------------------ */

struct ChainBufs {
    DevBuf p1;                 /* FP32 [256,H*W] input of output_conv1 */
    DevBufBf16 oc1;            /* BF16 [128,(H/2)*W/2] */
    DevBufBf16 ups;            /* BF16 [64,H*W] */
    DevBufBf16 mh2;            /* BF16 [64,H*W] */
    DevBufBf16 mh3;            /* BF16 [32,H*W] */
    DevBuf alpha;              /* FP32 [H*W] */
    /* FP32-IO ladder intermediates (the pre-W28i scratch geometry at full FP32 width). */
    DevBuf oc1_f32;            /* FP32 [128,(H/2)*W/2] */
    DevBuf ups_f32;            /* FP32 [64,H*W] */
    DevBuf mh2_f32;            /* FP32 [64,H*W] */
    DevBuf mh3_f32;            /* FP32 [32,H*W] */
    DevBufBf16 w_oc1, w_up0, w_up2, w_mh0;
    DevBuf b_oc1, b_up0, b_up2, b_mh0, w_mh2, b_mh2;
};

/* Runs one full ladder pass. bf16_io selects the new kernels; otherwise the
 * pre-existing FP32-IO bridges run the identical geometry. */
static void run_chain(const ChainBufs& c, int Hh0, bool bf16_io) {
    /* output_conv1 (stride=1, pad=1, 256 -> 128) runs at Hh x Ww where Hh = Hh0/2:
     * P1 [256,Hh*Ww] -> S_OC1 [128,(Hh0/2)*(Hh0/2)] -- the SAME geometry as BEN3's
     * 512x512 output_conv1 feeding the 128x512x512 scratch tensor. */
    const int Hh = Hh0 / 2, Ww = Hh0 / 2;          /* S_OC1 geometry */
    if (bf16_io) {
        ben3_w28i_conv3x3_co64_f32_bf16_launch(c.p1.p, c.w_oc1.p, c.b_oc1.p, c.oc1.p,
                                               256, Hh, Ww, 128, 0, 0, nullptr);
        ben3_w28i_convt4_ps_bf16io_launch(c.oc1.p, c.w_up0.p, c.b_up0.p, c.ups.p,
                                          128, Hh, Ww, 64, 1, nullptr);
        ben3_w28i_conv3x3_co64_bf16_io_launch(c.ups.p, c.w_up2.p, c.b_up2.p, c.mh2.p,
                                              64, Hh * 2, Ww * 2, 64, 0, 1, nullptr);
        ben3_w28i_conv3x3_co32_bf16io_launch(c.mh2.p, c.w_mh0.p, c.b_mh0.p, c.mh3.p,
                                             64, Hh * 2, Ww * 2, 32, 0, 1, nullptr);
        ben3_w28i_conv1x1_sig_bf16_launch(c.mh3.p, c.w_mh2.p, c.b_mh2.p, c.alpha.p, Hh * 2 * Ww * 2, nullptr);
    } else {
        ben3_w28c_conv3x3_bf16_co64_launch(c.p1.p, c.w_oc1.p, c.b_oc1.p, c.oc1_f32.p,
                                           256, Hh, Ww, 128, 0, 0, nullptr);
        ben3_w28e_convt4_ps_bf16_co64_launch(c.oc1_f32.p, c.w_up0.p, c.b_up0.p,
                                             c.ups_f32.p, 128, Hh, Ww, 64, 1, nullptr);
        ben3_w28c_conv3x3_bf16_co64_launch(c.ups_f32.p, c.w_up2.p, c.b_up2.p,
                                           c.mh2_f32.p, 64, Hh * 2, Ww * 2, 64, 0, 1, nullptr);
        ben3_w28g_conv3x3_bf16_co32_fast_launch(c.mh2_f32.p, c.w_mh0.p, c.b_mh0.p,
                                                c.mh3_f32.p, 64, Hh * 2, Ww * 2, 32, 0, 1, nullptr);
        ben3_w28g_conv1x1_c32_to_1_sigmoid_launch(c.mh3_f32.p, c.w_mh2.p, c.b_mh2.p,
                                                  c.alpha.p, Hh * 2 * Ww * 2, nullptr);
    }
}

static void alloc_chain(ChainBufs& c, int Hh0) {
    const int Hh = Hh0 / 2;
    const size_t n_p1 = 256u * static_cast<size_t>(Hh) * Hh;      /* P1 lives at the output_conv1 INPUT geometry */
    const size_t n_oc1 = 128u * static_cast<size_t>(Hh) * Hh;
    const size_t n_ups = 64u * static_cast<size_t>(Hh0) * Hh0;      /* 2x upsample of oc1 */
    const size_t n_mh3 = 32u * static_cast<size_t>(Hh0) * Hh0;
    const size_t n_alpha = static_cast<size_t>(Hh0) * Hh0;
    c.p1.alloc(n_p1);
    c.oc1.alloc(n_oc1);   c.oc1.poison();
    c.ups.alloc(n_ups);   c.ups.poison();
    c.mh2.alloc(n_ups);   c.mh2.poison();
    c.mh3.alloc(n_mh3);   c.mh3.poison();
    c.alpha.alloc(n_alpha); c.alpha.poison();
    c.oc1_f32.alloc(n_oc1);
    c.ups_f32.alloc(n_ups);
    c.mh2_f32.alloc(n_ups);
    c.mh3_f32.alloc(n_mh3);
    /* Weights: [Co,Ci,9] OIHW host vectors repacked to #c3 / #4p3 BF16 device buffers.
     * Kaiming-scaled random weights (scale = 1/sqrt(Ci*9), rounded through BF16 by the
     * upload helpers): {-2..2} integers across FOUR stacked conv layers explode the
     * logits to +-1e7 and saturate the sigmoid into random sign flips. */
    std::vector<float> w_oc1, w_up0_oihw_like, w_up2, w_mh0;
    fill_random(w_oc1, 128u * 256u * 9u, 0xC4A10u + 1u, 1.0f / std::sqrt(256.0f * 9.0f));
    fill_random(w_up0_oihw_like, 256u * 128u * 9u, 0xC4A10u + 2u, 1.0f / std::sqrt(128.0f * 9.0f)); /* Co4=256 sub-pixel channels */
    fill_random(w_up2, 64u * 64u * 9u, 0xC4A10u + 3u, 1.0f / std::sqrt(64.0f * 9.0f));
    fill_random(w_mh0, 32u * 64u * 9u, 0xC4A10u + 4u, 1.0f / std::sqrt(64.0f * 9.0f));
    upload_weights_c3(c.w_oc1, w_oc1, 128, 256);
    /* #4p3 layout is [Co4,9,Ci] directly -- build it from the OIHW-like vector above. */
    upload_weights_4p3(c.w_up0, w_up0_oihw_like);
    upload_weights_c3(c.w_up2, w_up2, 64, 64);
    upload_weights_c3(c.w_mh0, w_mh0, 32, 64);
    std::vector<float> b(128); fill_random(b, 128, 0xC4A10u + 5u, 0.5f);   c.b_oc1.alloc(128); c.b_oc1.upload(b);
    b.assign(64, 0.0f); fill_random(b, 64, 0xC4A10u + 6u, 0.5f);            c.b_up0.alloc(64);  c.b_up0.upload(b);
    b.assign(64, 0.0f); fill_random(b, 64, 0xC4A10u + 7u, 0.5f);            c.b_up2.alloc(64);  c.b_up2.upload(b);
    b.assign(32, 0.0f); fill_random(b, 32, 0xC4A10u + 8u, 0.5f);            c.b_mh0.alloc(32);  c.b_mh0.upload(b);
    b.assign(32, 0.0f); fill_random(b, 32, 0xC4A10u + 9u, 0.25f);           c.w_mh2.alloc(32);  c.w_mh2.upload(b);
    b.assign(1, 0.0f);  fill_random(b, 1, 0xC4A10u + 10u, 0.25f);           c.b_mh2.alloc(1);   c.b_mh2.upload(b);
}

static void free_chain(ChainBufs& c) {
    c.p1.release(); c.oc1.release(); c.ups.release(); c.mh2.release(); c.mh3.release(); c.alpha.release();
    c.oc1_f32.release(); c.ups_f32.release(); c.mh2_f32.release(); c.mh3_f32.release();
    c.w_oc1.release(); c.w_up0.release(); c.w_up2.release(); c.w_mh0.release();
    c.b_oc1.release(); c.b_up0.release(); c.b_up2.release(); c.b_mh0.release();
    c.w_mh2.release(); c.b_mh2.release();
}

static void run_chain_parity_and_bench() {
    const int Hh0 = 64;                       /* BEN3 geometry / 16: masks at 64^2 */
    ChainBufs c;
    alloc_chain(c, Hh0);

    std::vector<float> h_p1(static_cast<size_t>(256) * (Hh0 / 2) * (Hh0 / 2));   /* P1 at the output_conv1 INPUT geometry */
    fill_random(h_p1, h_p1.size(), 0xFACEBEEFu + Hh0, 1.0f);
    c.p1.upload(h_p1);

    /* Parity: FP32-IO ladder vs BF16-IO ladder on the same input. */
    run_chain(c, Hh0, false);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "chain: FP32-IO ladder sync");
    std::vector<float> alpha_f32;
    c.alpha.download(alpha_f32);

    run_chain(c, Hh0, true);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "chain: BF16-IO ladder sync");
    std::vector<float> alpha_bf16;
    c.alpha.download(alpha_bf16);

    const double cosC = cosine_sim_f(alpha_f32, alpha_bf16);
    double maeC = 0.0;
    for (size_t i = 0; i < alpha_f32.size(); ++i) maeC += std::fabs(alpha_f32[i] - alpha_bf16[i]);
    maeC /= static_cast<double>(alpha_f32.size());
    char tag[192];
    std::snprintf(tag, sizeof(tag), "chain %dx%d: BF16-IO vs FP32-IO cosine >= 0.9999 (got %.6f)", Hh0, Hh0, cosC);
    CHECK(cosC >= 0.9999, tag);
    std::snprintf(tag, sizeof(tag), "chain %dx%d: BF16-IO vs FP32-IO mae <= 0.01 (got %.6f)", Hh0, Hh0, maeC);
    CHECK(maeC <= 0.01, tag);

    BadCensus cb = census(alpha_bf16.data(), alpha_bf16.size());
    CHECK(cb.nan_count == 0 && cb.inf_count == 0 && cb.poison_bits == 0, "chain: alpha finite and unpoisoned");

    /* Microbench: warm-up then 5 interleaved timed passes of each ladder. */
    for (int i = 0; i < 2; ++i) { run_chain(c, Hh0, false); run_chain(c, Hh0, true); }
    std::vector<double> tF, tB;
    for (int i = 0; i < 5; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        run_chain(c, Hh0, false);
        CU_CALL(cudaDeviceSynchronize());
        tF.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        t0 = std::chrono::steady_clock::now();
        run_chain(c, Hh0, true);
        CU_CALL(cudaDeviceSynchronize());
        tB.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    const double medF = median_of(tF), medB = median_of(tB);
    std::printf("  mask_head chain microbench (%dx%d): FP32-IO %.3f ms | BF16-IO %.3f ms | speedup %.3fx\n",
                Hh0, Hh0, medF, medB, (medB > 0.0) ? (medF / medB) : 0.0);
    CHECK(medF > 0.0 && medB > 0.0, "chain microbench: both ladders timed");

    free_chain(c);

    /* Realistic-bandwidth microbench at Hh0 = 256 (masks at 256^2, < 3 ms per pass). */
    const int Hh0b = 256;
    ChainBufs cbig;
    alloc_chain(cbig, Hh0b);
    std::vector<float> h_pb(static_cast<size_t>(256) * (Hh0b / 2) * (Hh0b / 2));
    fill_random(h_pb, h_pb.size(), 0xFACEBEEFu + Hh0b, 1.0f);
    cbig.p1.upload(h_pb);
    for (int i = 0; i < 2; ++i) { run_chain(cbig, Hh0b, false); run_chain(cbig, Hh0b, true); }
    std::vector<double> tFb, tBb;
    for (int i = 0; i < 5; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        run_chain(cbig, Hh0b, false);
        CU_CALL(cudaDeviceSynchronize());
        tFb.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        t0 = std::chrono::steady_clock::now();
        run_chain(cbig, Hh0b, true);
        CU_CALL(cudaDeviceSynchronize());
        tBb.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    const double medFb = median_of(tFb), medBb = median_of(tBb);
    std::printf("  mask_head chain microbench (%dx%d): FP32-IO %.3f ms | BF16-IO %.3f ms | speedup %.3fx\n",
                Hh0b, Hh0b, medFb, medBb, (medBb > 0.0) ? (medFb / medBb) : 0.0);
    CHECK(medFb > 0.0 && medBb > 0.0, "chain microbench (256): both ladders timed");

    free_chain(cbig);
}

/* ------------------------------------------------------------------ */
/* (d) CUDA Graph capture/replay on a dedicated non-blocking stream     */
/* with poisoned outputs + bit-exact replays vs the eager chain.        */
/* ------------------------------------------------------------------ */

static void run_graph_test() {
    const int Hh0 = 32;                       /* small geometry: fast captures */
    ChainBufs c;
    alloc_chain(c, Hh0);
    std::vector<float> h_p1(static_cast<size_t>(256) * (Hh0 / 2) * (Hh0 / 2));   /* P1 at the output_conv1 INPUT geometry */
    fill_random(h_p1, h_p1.size(), 0x6BADu + Hh0, 1.0f);
    c.p1.upload(h_p1);

    /* Eager reference chain on the default stream. */
    run_chain(c, Hh0, true);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "graph: eager chain sync");
    std::vector<float> alpha_eager;
    c.alpha.download(alpha_eager);

    /* Dedicated non-blocking stream for capture & replay. */
    cudaStream_t nb = nullptr;
    CU_CALL(cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    bool leak_ok = true;
    size_t free0 = 0, total0 = 0;
    if (!nb) goto cleanup;

    /* The eager chain above OVERWROTE every output buffer -- re-poison all five so the
     * check below truly verifies the poisoned state BEFORE capture. */
    c.oc1.poison(); c.ups.poison(); c.mh2.poison(); c.mh3.poison(); c.alpha.poison();
    CHECK(c.oc1.all_poison() && c.ups.all_poison() && c.mh2.all_poison() && c.mh3.all_poison() && c.alpha.all_poison(),
          "graph: all outputs poisoned before capture");

    {
        const int Hh = Hh0 / 2;
        CU_CALL(cudaStreamBeginCapture(nb, cudaStreamCaptureModeGlobal));
        ben3_w28i_conv3x3_co64_f32_bf16_launch(c.p1.p, c.w_oc1.p, c.b_oc1.p, c.oc1.p, 256, Hh, Hh, 128, 0, 0, nb);
        ben3_w28i_convt4_ps_bf16io_launch(c.oc1.p, c.w_up0.p, c.b_up0.p, c.ups.p, 128, Hh, Hh, 64, 1, nb);
        ben3_w28i_conv3x3_co64_bf16_io_launch(c.ups.p, c.w_up2.p, c.b_up2.p, c.mh2.p, 64, Hh0, Hh0, 64, 0, 1, nb);
        ben3_w28i_conv3x3_co32_bf16io_launch(c.mh2.p, c.w_mh0.p, c.b_mh0.p, c.mh3.p, 64, Hh0, Hh0, 32, 0, 1, nb);
        ben3_w28i_conv1x1_sig_bf16_launch(c.mh3.p, c.w_mh2.p, c.b_mh2.p, c.alpha.p, Hh0 * Hh0, nb);
        CU_CALL(cudaStreamEndCapture(nb, &graph));
    }
    CHECK(graph != nullptr, "graph: end capture");
    CU_CALL(cudaGraphInstantiate(&exec, graph, 0));
    CHECK(exec != nullptr, "graph: instantiate");

    /* Warm-up replay after re-poisoning every output. */
    c.oc1.poison(); c.ups.poison(); c.mh2.poison(); c.mh3.poison(); c.alpha.poison();
    CU_CALL(cudaGraphLaunch(exec, nb));
    CU_CALL(cudaStreamSynchronize(nb));

    CU_CALL(cudaMemGetInfo(&free0, &total0));
    for (int cyc = 0; cyc < 3 && leak_ok; ++cyc) {
        c.oc1.poison(); c.ups.poison(); c.mh2.poison(); c.mh3.poison(); c.alpha.poison();
        if (!(c.oc1.all_poison() && c.ups.all_poison() && c.mh2.all_poison() && c.mh3.all_poison() && c.alpha.all_poison())) {
            leak_ok = false; break;   /* poison verified BEFORE every replay */
        }
        CU_CALL(cudaGraphLaunch(exec, nb));
        CU_CALL(cudaStreamSynchronize(nb));

        std::vector<float> alpha_replay;
        c.alpha.download(alpha_replay);
        bool bit_exact = alpha_replay.size() == alpha_eager.size();
        for (size_t i = 0; bit_exact && i < alpha_replay.size(); ++i) {
            if (fbits(alpha_replay[i]) != fbits(alpha_eager[i])) bit_exact = false;
        }
        char tag[96];
        std::snprintf(tag, sizeof(tag), "graph: cycle %d replay bit-exact vs eager chain", cyc);
        CHECK(bit_exact, tag);

        size_t free1 = 0, total1 = 0;
        if (cudaMemGetInfo(&free1, &total1) != cudaSuccess) { leak_ok = false; break; }
        if (static_cast<long long>(free1) - static_cast<long long>(free0) != 0) leak_ok = false;
        free0 = free1;
    }
    CHECK(leak_ok, "graph: 0 B VRAM leak across 3 cycles after warm-up");

    if (graph) cudaGraphDestroy(graph);
    if (exec) cudaGraphExecDestroy(exec);
    cudaStreamDestroy(nb);

cleanup:
    free_chain(c);
}

/* ------------------------------------------------------------------ */
/* (e) Live BEN3 E2E ABBA benchmark: A = FDIT_BEN3_MASKHEAD_BF16_OFF=1 */
/* (FD-W28h FP32 scratch baseline) vs B = "0" (FD-W28i BF16-IO mask     */
/* head). Skipped cleanly when FDIT_BEN3_WEIGHTS is unset / missing.   */
/* ------------------------------------------------------------------ */

static double time_infer(FditBen3* h, const float* d_rgb, float* d_alpha, int* best_out) {
    int best = -1;
    const auto t0 = std::chrono::steady_clock::now();
    const int rc = fdit_ben3_infer_alpha_f32(h, d_rgb, 1024, 1024, /*input_is_srgb=*/1,
                                             d_alpha, &best, nullptr);
    CU_CALL(cudaDeviceSynchronize());
    const auto t1 = std::chrono::steady_clock::now();
    if (rc != FDIT_BEN3_OK) return -1.0;
    if (best_out) *best_out = best;
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static void run_live_e2e(int argc, char** argv) {
    std::string model;
    const char* env_w = std::getenv("FDIT_BEN3_WEIGHTS");
    if (env_w && env_w[0] != '\0' && file_exists(env_w)) model = env_w;
    else if (argc > 1 && file_exists(argv[1])) model = argv[1];
    if (model.empty()) {
        std::printf("  [SKIP] no BEN3 weights (set FDIT_BEN3_WEIGHTS or pass it as argv[1])\n");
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
    float* d_alphaA = nullptr;
    float* d_alphaB = nullptr;
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_rgb), h_rgb.size() * sizeof(float)));   /* bytes = count * sizeof(float) */
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_alphaA), static_cast<size_t>(1024) * 1024 * sizeof(float)));
    CU_CALL(cudaMalloc(reinterpret_cast<void**>(&d_alphaB), static_cast<size_t>(1024) * 1024 * sizeof(float)));
    if (!d_rgb || !d_alphaA || !d_alphaB) {
        if (d_rgb)    cudaFree(d_rgb);
        if (d_alphaA) cudaFree(d_alphaA);
        if (d_alphaB) cudaFree(d_alphaB);
        return;
    }
    CU_CALL(cudaMemcpy(d_rgb, h_rgb.data(), h_rgb.size() * sizeof(float), cudaMemcpyHostToDevice));

    /* Make sure the BF16 ladders and the fused ViT path are active on SM>=80 and that
     * NO other runtime opt-out interferes with the honest ABBA comparison. */
    unset_env("FDIT_BEN3_DECODER_LEGACY");
    unset_env("FDIT_BEN3_FP32_EXACT");
    unset_env("FDIT_BEN3_PRECISION");
    set_env("FDIT_BEN3_VIT_FUSED_OFF", "0");
    set_env("FDIT_BEN3_ATTN_BF16_IO_OFF", "0");
    set_env("FDIT_BEN3_CONV3X3_LEGACY", "0");
    set_env("FDIT_BEN3_CONV3X3_CO64_OFF", "0");
    set_env("FDIT_BEN3_W28G_OFF", "0");   /* BOTH handles keep the W28g pack live */
    set_env("FDIT_BEN3_W28H_OFF", "0");   /* BOTH handles keep the W28h pack live */

    /* ---- Handle A: FD-W28h FP32-scratch baseline (MASKHEAD_BF16_OFF=1) ---- */
    set_env("FDIT_BEN3_MASKHEAD_BF16_OFF", "1");
    FditBen3* hA = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hA) == FDIT_BEN3_OK && hA != nullptr, "e2e: create (W28h baseline MASKHEAD_BF16_OFF=1)");
    if (!hA) { cudaFree(d_rgb); cudaFree(d_alphaA); cudaFree(d_alphaB); return; }

    /* ---- Handle B: FD-W28i BF16-IO mask_head pipeline ---- */
    set_env("FDIT_BEN3_MASKHEAD_BF16_OFF", "0");
    FditBen3* hB = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hB) == FDIT_BEN3_OK && hB != nullptr, "e2e: create (FD-W28i BF16-IO mask_head)");
    if (!hB) { fdit_ben3_destroy(hA); cudaFree(d_rgb); cudaFree(d_alphaA); cudaFree(d_alphaB); return; }

    /* Warm-up cycle per handle before any timing / leak assert. ben3_w28i_off() is read
     * INSIDE infer_core() per call -- so the env must be set BEFORE EVERY time_infer call. */
    CU_CALL(cudaMemset(d_alphaA, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
    CU_CALL(cudaMemset(d_alphaB, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
    int bestAwarm = -1, bestBwarm = -1;
    set_env("FDIT_BEN3_MASKHEAD_BF16_OFF", "1");
    (void)time_infer(hA, d_rgb, d_alphaA, &bestAwarm);
    set_env("FDIT_BEN3_MASKHEAD_BF16_OFF", "0");
    (void)time_infer(hB, d_rgb, d_alphaB, &bestBwarm);

    /* 8 interleaved runs each (ABBA pairs), env re-set before every run. */
    std::vector<double> tA, tB;
    int bestA = -1, bestB = -1;
    for (int i = 0; i < 8; ++i) {
        set_env("FDIT_BEN3_MASKHEAD_BF16_OFF", "1");
        tA.push_back(time_infer(hA, d_rgb, d_alphaA, &bestA));
        set_env("FDIT_BEN3_MASKHEAD_BF16_OFF", "0");
        tB.push_back(time_infer(hB, d_rgb, d_alphaB, &bestB));
    }
    const double medA = median_of(tA), medB = median_of(tB);

    std::vector<float> h_alphaA(static_cast<size_t>(1024) * 1024);
    std::vector<float> h_alphaB(static_cast<size_t>(1024) * 1024);
    CU_CALL(cudaMemcpy(h_alphaA.data(), d_alphaA, h_alphaA.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CU_CALL(cudaMemcpy(h_alphaB.data(), d_alphaB, h_alphaB.size() * sizeof(float), cudaMemcpyDeviceToHost));

    BadCensus ca = census(h_alphaA.data(), h_alphaA.size());
    BadCensus cb = census(h_alphaB.data(), h_alphaB.size());
    CHECK(ca.nan_count == 0 && ca.inf_count == 0 && ca.poison_bits == 0, "e2e: baseline alpha finite and unpoisoned");
    CHECK(cb.nan_count == 0 && cb.inf_count == 0 && cb.poison_bits == 0, "e2e: BF16-IO alpha finite and unpoisoned");

    CHECK(bestA == bestB && bestA >= 0 && bestA < 3, "e2e: best hypothesis identical (baseline vs BF16-IO)");

    const double cosB = cosine_sim_f(h_alphaA, h_alphaB);
    double maeB = 0.0;
    for (size_t i = 0; i < h_alphaA.size(); ++i) maeB += std::fabs(h_alphaA[i] - h_alphaB[i]);
    maeB /= static_cast<double>(h_alphaA.size());

    std::printf("  E2E warm median: W28h %.2f ms | W28i %.2f ms | W28h/W28i speedup %.3fx\n",
                medA, medB, (medB > 0.0) ? (medA / medB) : 0.0);
    std::printf("  alpha cosine baseline-vs-BF16IO=%.6f (need >= 0.9999), mae %.6f (need <= 0.001), best %d vs %d\n",
                cosB, maeB, bestA, bestB);
    CHECK(cosB >= 0.9999, "e2e: alpha cosine >= 0.9999 (baseline vs BF16-IO)");
    CHECK(maeB <= 0.001, "e2e: alpha mae <= 0.001 (baseline vs BF16-IO)");

    /* Peak VRAM savings: fresh baseline handle alone vs fresh BF16-IO handle alone via
     * cudaMemGetInfo after ONE warm-up infer each (expected ~384 MiB from S_OC1/S_UPS/
     * S_MH2/S_MH3 halving to BF16). */
    fdit_ben3_destroy(hA);
    fdit_ben3_destroy(hB);
    set_env("FDIT_BEN3_MASKHEAD_BF16_OFF", "1");
    FditBen3* hA2 = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hA2) == FDIT_BEN3_OK && hA2 != nullptr, "e2e: create (baseline for VRAM probe)");
    size_t usedA = 0;
    if (hA2) {
        CU_CALL(cudaMemset(d_alphaA, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
        set_env("FDIT_BEN3_MASKHEAD_BF16_OFF", "1");   /* opt-out read in infer_core */
        (void)time_infer(hA2, d_rgb, d_alphaA, nullptr);
        usedA = gpu_used_bytes();
        fdit_ben3_destroy(hA2);
    }
    set_env("FDIT_BEN3_MASKHEAD_BF16_OFF", "0");
    FditBen3* hB2 = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hB2) == FDIT_BEN3_OK && hB2 != nullptr, "e2e: create (BF16-IO for VRAM probe)");
    size_t usedB = 0;
    if (hB2) {
        CU_CALL(cudaMemset(d_alphaB, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
        set_env("FDIT_BEN3_MASKHEAD_BF16_OFF", "0");   /* opt-in read in infer_core */
        (void)time_infer(hB2, d_rgb, d_alphaB, nullptr);
        usedB = gpu_used_bytes();
        fdit_ben3_destroy(hB2);
    }
    if (hA2 && hB2 && usedA > 0 && usedB > 0) {
        const long long saved = static_cast<long long>(usedA) - static_cast<long long>(usedB);
        std::printf("  peak scratch VRAM: baseline %zu B | BF16-IO %zu B | saved %lld B (~%.2f MiB)\n",
                    usedA, usedB, saved, static_cast<double>(saved) / (1024.0 * 1024.0));
        CHECK(saved >= 380LL * 1024LL * 1024LL, "e2e: BF16-IO saves >= 380 MiB peak scratch VRAM vs baseline");
    } else {
        CHECK(false, "e2e: VRAM probe handles created");
    }

    /* 0 B VRAM leak across 3 repeated create/infer/destroy cycles after the warm-up
     * cycles above (FD-W28i path). */
    const size_t base_used = gpu_used_bytes();
    bool leak_free = true;
    for (int cyc = 0; cyc < 3 && leak_free; ++cyc) {
        FditBen3* hc = nullptr;
        if (fdit_ben3_create(model.c_str(), &hc) != FDIT_BEN3_OK || !hc) { leak_free = false; break; }
        CU_CALL(cudaMemset(d_alphaB, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
        set_env("FDIT_BEN3_MASKHEAD_BF16_OFF", "0");   /* opt-in read in infer_core */
        (void)time_infer(hc, d_rgb, d_alphaB, nullptr);
        fdit_ben3_destroy(hc);
        const size_t used = gpu_used_bytes();
        if (used != base_used) {
            leak_free = false;
            std::printf("  leak cycle %d: used %zu vs base %zu\n", cyc, used, base_used);
        }
    }
    CHECK(leak_free, "e2e: 0 B VRAM leak across 3 create/infer/destroy cycles after warm-up");

    cudaFree(d_rgb);
    cudaFree(d_alphaA);
    cudaFree(d_alphaB);
}

/* ------------------------------------------------------------------ */

int main(int argc, char** argv) {
    if (!has_gpu()) {
        std::printf("NO GPU available -- skipping FD-W28i BEN3 BF16-IO mask_head tests.\n");
        return 0;
    }
    std::printf("== FD-W28i BEN3 End-to-End BF16-IO Mask-Head Pipeline verification ==\n");

    /* (a) Exact-integer bit-parity of all five new kernels. */
    run_integer_parity();
    std::printf("   integer bit-parity done (fail=%d pass=%d)\n", g_fail, g_pass);

    /* (b)+(c) Random-float chain parity + microbench. */
    run_chain_parity_and_bench();
    std::printf("   chain parity/microbench done (fail=%d pass=%d)\n", g_fail, g_pass);

    /* (d) CUDA Graph capture/replay for all five new kernels. */
    run_graph_test();
    std::printf("   graph capture/replay done (fail=%d pass=%d)\n", g_fail, g_pass);

    /* (e) Live BEN3 E2E ABBA benchmark. */
    run_live_e2e(argc, argv);
    std::printf("   live E2E ABBA done (fail=%d pass=%d)\n", g_fail, g_pass);

    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}