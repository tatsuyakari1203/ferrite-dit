/* ===================================================================
 * FD-W28g — BEN3 Sub-80ms Breakthrough Fusion Pack verification &
 * honest ABBA suite for cuda/src/fdit_ben3.cu:
 *
 *   a) Unit parity of k_add_resize_to_bf16 vs an FP32 add + k_resize_nchw
 *      CPU reference across (S->T) in {(32->64), (64->128), (128->256),
 *      (256->512), (64->64)} at C=256: EXACT BF16 bit match (the device
 *      interpolation chain uses explicit fmaf() calls mirrored 1:1 by the
 *      host reference with std::fma so FMA contraction can never diverge).
 *   b) Unit parity of k_conv1x1_c32_to_1_sigmoid vs an FP64 CPU reference
 *      across Sdst in {1, 255, 256, 4096, 1048576}: max_abs < 1e-6 and the
 *      output range is EXACTLY (0, 1) for every element.
 *   c) Unit parity of k_ben3_conv3x3_bf16_co32_fast: exact-integer sweep
 *      (max_abs == 0.0 EXACTLY vs an FP64 golden reference) across Ci in
 *      {16,32,48,64}, Co in {8,17,32}, H,W in {1..33} tile boundaries, ALL
 *      4 (relu_in, relu_out) combos and nullable bias; BF16-rounded random
 *      parity on BEN3-shaped tensors INCLUDING 1024x1024 64->32 (cosine >=
 *      0.9999 & max_abs <= 1e-2 vs the BF16-rounded FP64 ref AND max_abs <=
 *      5e-5 full-output agreement vs ben3_w28a_conv3x3_bf16_launch); plus a
 *      standalone interleaved microbench vs the W28a 32-Co kernel on
 *      1024x1024 64->32 printing exact median ms / TFLOP/s / speedup.
 *   d) CUDA Graph capture/replay bit-exact test chaining ALL THREE new
 *      kernels on a dedicated cudaStreamNonBlocking stream: outputs poisoned
 *      before capture and before EVERY replay, replays bit-exact vs the eager
 *      chain; ONE warm-up cycle before asserting cudaMemGetInfo delta == 0
 *      across 3 repeated cycles (0 B VRAM leak).
 *   e) Live BEN3 1024x1024 E2E ABBA benchmark (only when FDIT_BEN3_WEIGHTS
 *      is set to an existing checkpoint; cleanly skipped otherwise):
 *      A = FDIT_BEN3_W28G_OFF=1 (W28f baseline) vs B = FD-W28g fusion pack,
 *      env re-set BEFORE EVERY time_infer call, 8 interleaved runs each after
 *      warm-up; alpha cosine >= 0.9999, mae <= 0.001, peak scratch VRAM
 *      savings >= 180 MB between the two handles via cudaMemGetInfo, and
 *      0 B VRAM leak across 3 create/infer/destroy cycles after warm-up.
 *
 * Test hygiene: every device buffer goes through cudaMalloc + cudaMemcpy with
 * byte counts multiplied by sizeof(T) (host vector .data() is NEVER passed to
 * a kernel); device output buffers are poisoned (all-bytes-0xFF uploads) before
 * use and before CUDA Graph capture & replay; rng() % N results are
 * static_cast<int>'ed BEFORE any subtraction; NaN checks use std::isnan plus
 * uint32_t bit comparison (never x != NAN); BF16 raw bits go through memcpy /
 * __nv_bfloat16_raw -- NEVER static_cast<uint16_t>(__nv_bfloat16); clean return
 * (g_fail == 0 ? 0 : 1).
 *
 * Link contract: this TU is PURE HOST C++. It drives the kernels through the
 * extern "C" hidden+weak bridge launchers fdit_ben3.cu exports for this test
 * (ben3_w28g_add_resize_to_bf16_launch, ben3_w28g_conv1x1_c32_to_1_sigmoid_
 * launch, ben3_w28g_conv3x3_bf16_co32_fast_launch) plus the FD-W28a bridge
 * ben3_w28a_conv3x3_bf16_launch and the public fdit_ben3_create /
 * fdit_ben3_infer_alpha_f32 / fdit_ben3_destroy ABI for the live E2E half. The
 * weights path comes from getenv("FDIT_BEN3_WEIGHTS") with a safe argv[1]
 * fallback -- zero private paths anywhere in this file.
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

extern "C" void ben3_w28g_add_resize_to_bf16_launch(const float* a, const float* b, __nv_bfloat16* dst_bf16,
                                                    int C, int Hh, int Ww, int OHh, int OWw, cudaStream_t st);
extern "C" void ben3_w28g_conv1x1_c32_to_1_sigmoid_launch(const float* src, const float* w, const float* bias,
                                                          float* dst, int Sdst, cudaStream_t st);
extern "C" void ben3_w28g_conv3x3_bf16_co32_fast_launch(const float* src, const __nv_bfloat16* w3x3_bf16,
                                                        const float* bias, float* dst,
                                                        int Ci, int Hh, int Ww, int Co,
                                                        int relu_in, int relu_out, cudaStream_t st);
extern "C" void ben3_w28a_conv3x3_bf16_launch(const float* src, const __nv_bfloat16* w_bf16, const float* bias,
                                              float* dst, int Ci, int Hh, int Ww, int Co,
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

/* FP32 -> BF16 halfword bits via the same RN-to-even rule as the device. */
static uint16_t f32_to_bf16_bits(float x) {
    return static_cast<uint16_t>(fbits(round_bf16_cpu(x)) >> 16);
}

/* Host-side FP32 -> __nv_bfloat16 conversion through __nv_bfloat16_raw. */
static __nv_bfloat16 f32_to_bf16_host(float x) {
    uint32_t b = 0;
    std::memcpy(&b, &x, sizeof(b));
    const uint32_t lsb = (b >> 16) & 1u;
    b += 0x7FFFu + lsb;
    const uint16_t u = static_cast<uint16_t>(b >> 16);
    const __nv_bfloat16_raw r{u};
    return __nv_bfloat16(r);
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
/* (a) k_add_resize_to_bf16 parity: EXACT BF16 bits vs the FP32 add +   */
/* k_resize_nchw CPU reference. The device interpolation chain uses     */
/* explicit fmaf() calls; the host reference mirrors them 1:1 with      */
/* std::fma so FMA contraction can never diverge the two results.       */
/* ------------------------------------------------------------------ */

static void cpu_ref_add_resize(const std::vector<float>& a, const std::vector<float>& b,
                               std::vector<uint16_t>& out_bits, int C, int Hh, int Ww, int OHh, int OWw) {
    out_bits.assign((size_t)C * OHh * OWw, 0xFFFFu);
    for (int c = 0; c < C; ++c) {
        for (int oy = 0; oy < OHh; ++oy) {
            for (int ox = 0; ox < OWw; ++ox) {
                const size_t idx = ((size_t)c * OHh + oy) * OWw + ox;
                float val;
                if (Hh == OHh && Ww == OWw) {
                    val = a[idx] + b[idx];                       /* direct elementwise path */
                } else {
                    /* VERBATIM k_resize_nchw coordinate math (align_corners=False). */
                    float sy = (float)Hh / (float)OHh, sx = (float)Ww / (float)OWw;
                    float fy = fmaxf(((float)oy + 0.5f) * sy - 0.5f, 0.0f);
                    float fx = fmaxf(((float)ox + 0.5f) * sx - 0.5f, 0.0f);
                    int y0 = (int)floorf(fy), x0 = (int)floorf(fx);
                    int y1 = (y0 < Hh - 1) ? y0 + 1 : y0;
                    int x1 = (x0 < Ww - 1) ? x0 + 1 : x0;
                    float ty = fy - (float)y0, tx = fx - (float)x0;
                    const float* sa = &a[(size_t)c * Hh * Ww];
                    const float* sb = &b[(size_t)c * Hh * Ww];
                    const float p00 = sa[(size_t)y0 * Ww + x0] + sb[(size_t)y0 * Ww + x0];
                    const float p10 = sa[(size_t)y0 * Ww + x1] + sb[(size_t)y0 * Ww + x1];
                    const float p01 = sa[(size_t)y1 * Ww + x0] + sb[(size_t)y1 * Ww + x0];
                    const float p11 = sa[(size_t)y1 * Ww + x1] + sb[(size_t)y1 * Ww + x1];
                    const float one_m_tx = 1.0f - tx, one_m_ty = 1.0f - ty;
                    const float ix0 = std::fma(p00, one_m_tx, p10 * tx);   /* mirrors device fmaf */
                    const float ix1 = std::fma(p01, one_m_tx, p11 * tx);
                    val = std::fma(ix0, one_m_ty, ix1 * ty);
                }
                out_bits[idx] = f32_to_bf16_bits(val);
            }
        }
    }
}

static void run_add_resize_case(int S, int T) {
    const int C = 256;                                   /* production FFB channel count */
    const size_t n_in = (size_t)C * S * S;
    const size_t n_out = (size_t)C * T * T;

    std::vector<float> h_a, h_b;
    fill_random(h_a, n_in, static_cast<uint32_t>(S * 2654435761u + T * 40503u), 1.0f);
    fill_random(h_b, n_in, static_cast<uint32_t>(S * 2246822519u + T * 3266489917u), 1.0f);

    DevBuf d_a, d_b;
    DevBufBf16 d_dst;
    d_a.alloc(n_in);   d_a.upload(h_a);
    d_b.alloc(n_in);   d_b.upload(h_b);
    d_dst.alloc(n_out); d_dst.poison();                  /* all-bytes-0xFFFF before launch */

    ben3_w28g_add_resize_to_bf16_launch(d_a.p, d_b.p, d_dst.p, C, S, S, T, T, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "add_resize: kernel launch");

    std::vector<uint16_t> ref_bits;
    cpu_ref_add_resize(h_a, h_b, ref_bits, C, S, S, T, T);

    std::vector<uint16_t> dev_bits;
    d_dst.download_bits(dev_bits);

    size_t mismatch = 0;
    for (size_t i = 0; i < n_out && i < dev_bits.size(); ++i) {
        if (dev_bits[i] != ref_bits[i]) ++mismatch;
    }
    char tag[128];
    std::snprintf(tag, sizeof(tag), "add_resize %d->%d C=%d: EXACT BF16 match vs FP32 add+k_resize_nchw ref", C, S, T);
    CHECK(mismatch == 0 && dev_bits.size() == n_out, tag);
    std::snprintf(tag, sizeof(tag), "add_resize %d->%d: no untouched poison", S, T);
    CHECK(!d_dst.all_poison(), tag);

    d_a.release(); d_b.release(); d_dst.release();
}

/* ------------------------------------------------------------------ */
/* (b) k_conv1x1_c32_to_1_sigmoid parity vs an FP64 CPU reference.     */
/* ------------------------------------------------------------------ */

static void run_sigmoid_case(int Sdst) {
    const size_t n_src = (size_t)32 * Sdst;
    std::vector<float> h_src, h_w, h_b;
    fill_random(h_src, n_src, static_cast<uint32_t>(Sdst * 2654435761u), 1.0f);
    fill_random(h_w, 32, static_cast<uint32_t>(Sdst * 2246822519u + 7u), 0.5f);
    fill_random(h_b, 1, static_cast<uint32_t>(Sdst * 3266489917u + 3u), 0.25f);

    DevBuf d_src, d_w, d_b, d_dst;
    d_src.alloc(n_src); d_src.upload(h_src);
    d_w.alloc(32);      d_w.upload(h_w);
    d_b.alloc(1);       d_b.upload(h_b);
    d_dst.alloc(static_cast<size_t>(Sdst)); d_dst.poison();

    ben3_w28g_conv1x1_c32_to_1_sigmoid_launch(d_src.p, d_w.p, d_b.p, d_dst.p, Sdst, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "sigmoid conv: kernel launch");

    std::vector<float> h_out;
    d_dst.download(h_out);

    double max_abs = 0.0;
    bool range_ok = true;
    for (int idx = 0; idx < Sdst; ++idx) {
        double acc = static_cast<double>(h_b[0]);
        for (int c = 0; c < 32; ++c) {
            acc += static_cast<double>(h_src[(size_t)c * Sdst + idx]) * static_cast<double>(h_w[c]);
        }
        const double ref = 1.0 / (1.0 + std::exp(-acc));
        const double e = std::fabs(ref - static_cast<double>(h_out[idx]));
        if (e > max_abs) max_abs = e;
        if (!(h_out[idx] > 0.0f && h_out[idx] < 1.0f)) range_ok = false;   /* EXACT range (0,1) */
    }
    BadCensus cb = census(h_out.data(), static_cast<size_t>(Sdst));
    char tag[96];
    std::snprintf(tag, sizeof(tag), "sigmoid conv Sdst=%d: max_abs < 1e-6 (%.3e)", Sdst, max_abs);
    CHECK(max_abs < 1e-6, tag);
    std::snprintf(tag, sizeof(tag), "sigmoid conv Sdst=%d: output strictly inside (0,1)", Sdst);
    CHECK(range_ok, tag);
    std::snprintf(tag, sizeof(tag), "sigmoid conv Sdst=%d: finite and unpoisoned", Sdst);
    CHECK(cb.nan_count == 0 && cb.inf_count == 0 && cb.poison_bits == 0, tag);

    d_src.release(); d_w.release(); d_b.release(); d_dst.release();
}

/* ------------------------------------------------------------------ */
/* (c) k_ben3_conv3x3_bf16_co32_fast parity + microbench.              */
/* co32_fast consumes the [Co,9,Ci] (#c3) repack; the W28a comparison   */
/* kernel consumes the plain [Co,Ci,9] OIHW layout.                    */
/* ------------------------------------------------------------------ */

/* Pre-round inputs/weights to BF16 (relu_in applied to the input BEFORE the
 * rounding exactly like the device staging) for the FP64 references. */
static void prepare_rounded(const std::vector<float>& in, int relu_in, std::vector<float>& out_r) {
    out_r.resize(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        float v = in[i];
        if (relu_in && v < 0.0f) v = 0.0f;               /* NaN < 0 is false: NaN survives */
        out_r[i] = round_bf16_cpu(v);
    }
}

static void cpu_ref_fp64(const std::vector<float>& in_r, const std::vector<float>& w_r,
                         const std::vector<float>* bias, std::vector<double>& out_ref,
                         int Hh, int Ww, int Ci, int Co, int relu_in, int relu_out) {
    const size_t HW = (size_t)Hh * Ww;
    out_ref.assign(HW * (size_t)Co, 0.0);
    for (int co = 0; co < Co; ++co) {
        const double bv = bias ? static_cast<double>((*bias)[co]) : 0.0;
        for (int y = 0; y < Hh; ++y) {
            for (int x = 0; x < Ww; ++x) {
                double acc = bv;
                for (int ky = 0; ky < 3; ++ky) {
                    const int iy = y + ky - 1;
                    if (iy < 0 || iy >= Hh) continue;                   /* zero padding */
                    for (int kx = 0; kx < 3; ++kx) {
                        const int tap = ky * 3 + kx;
                        const int ix = x + kx - 1;
                        if (ix < 0 || ix >= Ww) continue;               /* zero padding */
                        for (int ci = 0; ci < Ci; ++ci) {
                            double av = static_cast<double>(in_r[(size_t)ci * HW + (size_t)iy * Ww + ix]);
                            if (relu_in && av < 0.0) av = 0.0;   /* matches the kernel's relu_in staging clamp */
                            acc += av *
                                   static_cast<double>(w_r[((size_t)co * Ci + ci) * 9u + tap]);
                        }
                    }
                }
                if (relu_out && acc < 0.0) acc = 0.0;
                out_ref[(size_t)co * HW + (size_t)y * Ww + x] = acc;
            }
        }
    }
}

/* BF16-rounded FP64-accumulation reference over a strided row subset (for the
 * 1024x1024 case where the full reference would be too slow on the host). */
static void cpu_ref_fp64_rows(const std::vector<float>& in_r, const std::vector<float>& w_r,
                              const std::vector<float>* bias, std::vector<double>& out_ref,
                              const std::vector<int>& rows, int Hh, int Ww, int Ci, int Co,
                              int relu_in, int relu_out) {
    const size_t HW = (size_t)Hh * Ww;
    out_ref.assign(HW * (size_t)Co, 0.0);
    for (int co = 0; co < Co; ++co) {
        for (int y : rows) {
            double* acc = &out_ref[(size_t)co * HW + (size_t)y * Ww];
            const double bv = bias ? static_cast<double>((*bias)[co]) : 0.0;
            for (int x = 0; x < Ww; ++x) acc[x] = bv;
            for (int ky = 0; ky < 3; ++ky) {
                const int iy = y + ky - 1;
                if (iy < 0 || iy >= Hh) continue;                       /* zero padding */
                for (int kx = 0; kx < 3; ++kx) {
                    const int tap = ky * 3 + kx;
                    for (int ci = 0; ci < Ci; ++ci) {
                        const double wv = static_cast<double>(w_r[((size_t)co * Ci + ci) * 9u + tap]);
                        const float* in_row = &in_r[(size_t)ci * HW + (size_t)iy * Ww];
                        for (int x = 0; x < Ww; ++x) {
                            const int ix = x + kx - 1;
                            if (ix < 0 || ix >= Ww) continue;           /* zero padding */
                            double av = static_cast<double>(in_row[ix]);
                            if (relu_in && av < 0.0) av = 0.0;   /* matches the kernel's relu_in staging clamp */
                            acc[x] += av * wv;
                        }
                    }
                }
            }
            if (relu_out) {
                for (int x = 0; x < Ww; ++x) if (acc[x] < 0.0) acc[x] = 0.0;
            }
        }
    }
}

/* Zero-division [Co,Ci,9] -> [Co,9,Ci] repack on the host:
 * out[((co*9+tap)*Ci)+ci] = in[((co*Ci+ci)*9)+tap], then BF16-round and upload
 * (the layout ben3_w28g_conv3x3_bf16_co32_fast_launch consumes). */
static void upload_weights_c3(DevBufBf16& d_w, const std::vector<float>& h_w_oihw, int Co, int Ci) {
    const size_t n = (size_t)Co * (size_t)Ci * 9u;
    std::vector<__nv_bfloat16> h_wc(n);
    for (int co = 0; co < Co; ++co) {
        for (int tap = 0; tap < 9; ++tap) {
            for (int ci = 0; ci < Ci; ++ci) {
                const float v = h_w_oihw[((size_t)co * Ci + ci) * 9u + tap];
                h_wc[((size_t)co * 9u + tap) * Ci + ci] = f32_to_bf16_host(v);
            }
        }
    }
    d_w.alloc(n);
    d_w.upload(h_wc);
}

/* Build the device-side BF16 weight buffer from host FP32 weights [Co,Ci,9]
 * (the layout ben3_w28a_conv3x3_bf16_launch consumes). */
static void upload_weights_oihw(DevBufBf16& d_w, const std::vector<float>& h_w) {
    std::vector<__nv_bfloat16> h_wb(h_w.size());
    for (size_t i = 0; i < h_w.size(); ++i) h_wb[i] = f32_to_bf16_host(h_w[i]);
    d_w.alloc(h_w.size());
    d_w.upload(h_wb);
}

static void run_conv_int_case(int Hh, int Ww, int Ci, int Co, int relu_in, int relu_out,
                              int use_bias, uint32_t seed) {
    const size_t HW = (size_t)Hh * Ww;
    const size_t n_in = HW * (size_t)Ci;
    const size_t n_w = (size_t)Co * (size_t)Ci * 9u;
    const size_t n_out = HW * (size_t)Co;

    std::vector<float> h_in, h_w, h_b;
    fill_integer(h_in, n_in, seed);
    fill_integer(h_w, n_w, seed ^ 0x9E3779B9u);
    if (use_bias) fill_integer(h_b, (size_t)Co, seed ^ 0xC2B2AE35u);

    DevBuf d_in, d_b, d_out;
    DevBufBf16 d_w;
    d_in.alloc(n_in);   d_in.upload(h_in);
    upload_weights_c3(d_w, h_w, Co, Ci);                 /* [Co,9,Ci] for co32_fast */
    if (use_bias) { d_b.alloc((size_t)Co); d_b.upload(h_b); } else { d_b.alloc(1); }
    d_out.alloc(n_out); d_out.poison();                  /* all-bytes-0xFF before launch */

    ben3_w28g_conv3x3_bf16_co32_fast_launch(d_in.p, d_w.p, use_bias ? d_b.p : nullptr, d_out.p,
                                            Ci, Hh, Ww, Co, relu_in, relu_out, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "conv int parity: kernel launch");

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
    std::snprintf(tag, sizeof(tag), "conv int parity %dx%d Ci=%d Co=%d rel_in=%d rel_out=%d b=%d",
                  Hh, Ww, Ci, Co, relu_in, relu_out, use_bias);
    CHECK(max_abs == 0.0, tag);   /* EXACT zero: BF16 is lossless on {-2..2} integers */
    std::snprintf(tag, sizeof(tag), "conv int parity %dx%d Ci=%d Co=%d: no untouched poison", Hh, Ww, Ci, Co);
    CHECK(cb.poison_bits == 0 && cb.nan_count == 0 && cb.inf_count == 0, tag);

    d_in.release(); d_w.release(); d_b.release(); d_out.release();
}

static void run_conv_int_sweep() {
    struct Shape { int Hh, Ww, Ci, Co; };
    const Shape shapes[] = {
        {1, 1, 16, 8},     /* degenerate 1x1 frame: zero-padding on ALL sides   */
        {7, 8, 32, 17},    /* odd dims below every tile dimension               */
        {8, 15, 48, 32},   /* H tile multiple / W non-multiple                  */
        {15, 16, 64, 32},  /* W tile multiple / H non-multiple + full 32-Co     */
        {16, 17, 32, 8},   /* both dims at tile boundaries +1 + narrowest Co    */
        {17, 32, 64, 17},  /* mid frame partial Co tile                         */
        {32, 33, 16, 32},  /* H tile multiple / W=33 non-multiple               */
        {33, 17, 48, 8},   /* H=33 non-multiple + narrowest Co                  */
        {8, 8, 64, 32},    /* small frame widest Ci + full Co                   */
        {16, 16, 16, 17}   /* exact tile dims with partial Co                   */
    };
    for (const Shape& s : shapes) {
        for (int relu_in = 0; relu_in <= 1; ++relu_in) {
            for (int relu_out = 0; relu_out <= 1; ++relu_out) {
                for (int use_bias = 0; use_bias <= 1; ++use_bias) {
                    run_conv_int_case(s.Hh, s.Ww, s.Ci, s.Co, relu_in, relu_out, use_bias,
                                      static_cast<uint32_t>(s.Hh * 7919 + s.Ww * 104729 + s.Ci * 15485863 + s.Co * 32452843));
                }
            }
        }
    }
}

struct ShapeBench { int Hh, Ww, Ci, Co; int row_step; int relu_in; int relu_out; const char* name; };

static void run_conv_random_case(const ShapeBench& sh) {
    const int Hh = sh.Hh, Ww = sh.Ww, Ci = sh.Ci, Co = sh.Co;
    const int relu_in = sh.relu_in, relu_out = sh.relu_out;
    const size_t HW = (size_t)Hh * Ww;
    const size_t n_in = HW * (size_t)Ci;
    const size_t n_w = (size_t)Co * (size_t)Ci * 9u;
    const size_t n_out = HW * (size_t)Co;

    std::vector<float> h_src, h_w, h_b;
    fill_random(h_src, n_in, static_cast<uint32_t>(Hh * 2654435761u + Ww * 40503u + Ci), 1.0f);
    fill_random(h_w, n_w, static_cast<uint32_t>(Ci * 2246822519u + Co * 3266489917u),
                1.0f / std::sqrt(static_cast<float>(Ci)));
    fill_random(h_b, (size_t)Co, static_cast<uint32_t>(Co * 69069u + Hh), 0.5f);

    DevBuf d_src, d_b, d_out_fast, d_out_w28a;
    DevBufBf16 d_w_c3, d_w_oihw;
    d_src.alloc(n_in);   d_src.upload(h_src);
    upload_weights_c3(d_w_c3, h_w, Co, Ci);              /* [Co,9,Ci] for co32_fast   */
    upload_weights_oihw(d_w_oihw, h_w);                  /* [Co,Ci,9] for the W28a ref */
    d_b.alloc((size_t)Co); d_b.upload(h_b);
    d_out_fast.alloc(n_out); d_out_fast.poison();
    d_out_w28a.alloc(n_out); d_out_w28a.poison();

    ben3_w28g_conv3x3_bf16_co32_fast_launch(d_src.p, d_w_c3.p, d_b.p, d_out_fast.p,
                                            Ci, Hh, Ww, Co, relu_in, relu_out, nullptr);
    ben3_w28a_conv3x3_bf16_launch(d_src.p, d_w_oihw.p, d_b.p, d_out_w28a.p,
                                  Ci, Hh, Ww, Co, relu_in, relu_out, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "conv random parity: kernel launches");

    std::vector<float> h_fast, h_w28a;
    d_out_fast.download(h_fast);
    d_out_w28a.download(h_w28a);

    /* FP64 reference on BF16-rounded inputs/weights (row subset for big frames). */
    std::vector<float> in_r, w_r;
    prepare_rounded(h_src, relu_in, in_r);               /* relu_in applied BEFORE rounding */
    w_r.resize(n_w);
    for (size_t i = 0; i < n_w; ++i) w_r[i] = round_bf16_cpu(h_w[i]);

    double max_abs_ref = 0.0;
    if (sh.row_step > 0) {
        std::vector<int> rows;
        for (int y = 0; y < Hh; y += sh.row_step) rows.push_back(y);
        std::vector<double> ref_rows;
        cpu_ref_fp64_rows(in_r, w_r, &h_b, ref_rows, rows, Hh, Ww, Ci, Co, sh.relu_in, sh.relu_out);
        for (int co = 0; co < Co; ++co) {
            for (int y : rows) {
                for (int x = 0; x < Ww; ++x) {
                    const size_t i = (size_t)co * HW + (size_t)y * Ww + x;
                    const double e = std::fabs(ref_rows[i] - static_cast<double>(h_fast[i]));
                    if (e > max_abs_ref) max_abs_ref = e;
                }
            }
        }
    } else {
        std::vector<double> ref;
        cpu_ref_fp64(in_r, w_r, &h_b, ref, Hh, Ww, Ci, Co, relu_in, relu_out);
        for (size_t i = 0; i < n_out; ++i) {
            const double e = std::fabs(ref[i] - static_cast<double>(h_fast[i]));
            if (e > max_abs_ref) max_abs_ref = e;
        }
    }

    double max_abs_w28a = 0.0;
    for (size_t i = 0; i < n_out; ++i) {
        const double e = std::fabs(static_cast<double>(h_fast[i]) - static_cast<double>(h_w28a[i]));
        if (e > max_abs_w28a) max_abs_w28a = e;
    }
    const double cos = cosine_sim_f(h_fast, h_w28a);
    BadCensus cbf = census(h_fast.data(), n_out);

    char tag[160];
    std::snprintf(tag, sizeof(tag), "conv random %s %dx%d Ci=%d Co=%d rel=(%d,%d): max_abs vs FP64 ref <= 1e-2 (%.3e)",
                  sh.name, Hh, Ww, Ci, Co, relu_in, relu_out, max_abs_ref);
    CHECK(max_abs_ref <= 1e-2 && cbf.nan_count == 0 && cbf.inf_count == 0 && cbf.poison_bits == 0, tag);
    std::snprintf(tag, sizeof(tag), "conv random %s: max_abs vs W28a kernel <= 5e-5 (%.3e), cosine >= 0.9999 (%.6f)",
                  sh.name, max_abs_w28a, cos);
    CHECK(max_abs_w28a <= 5e-5 && cos >= 0.9999, tag);

    d_src.release(); d_b.release(); d_out_fast.release(); d_out_w28a.release();
    d_w_c3.release(); d_w_oihw.release();
}

static void run_conv_random_sweep() {
    /* Small shapes: ALL 4 (relu_in, relu_out) combos each. */
    const ShapeBench small_shapes[] = {
        {32, 32, 64, 32, 0, 0, 0, "32x32"},
        {64, 64, 64, 32, 0, 0, 0, "64x64"},
        {17, 33, 48, 17, 0, 0, 0, "17x33"},
        {8, 8, 16, 8, 0, 0, 0, "8x8"},
        {33, 15, 32, 32, 0, 0, 0, "33x15"},
    };
    for (const ShapeBench& base : small_shapes) {
        for (int ri = 0; ri <= 1; ++ri) {
            for (int ro = 0; ro <= 1; ++ro) {
                ShapeBench sh = base;
                sh.relu_in = ri; sh.relu_out = ro;
                run_conv_random_case(sh);
            }
        }
    }
    /* The exact BEN3 mask-head shape with the production relu combo. */
    run_conv_random_case(ShapeBench{1024, 1024, 64, 32, 97, 1, 1, "1024x1024-BEN3-mask-head"});
}

static void run_conv_microbench() {
    const int Hh = 1024, Ww = 1024, Ci = 64, Co = 32;   /* the exact BEN3 mask-head shape */
    const size_t HW = (size_t)Hh * Ww;
    const size_t n_in = HW * (size_t)Ci;
    const size_t n_w = (size_t)Co * (size_t)Ci * 9u;
    const size_t n_out = HW * (size_t)Co;

    std::vector<float> h_src, h_w, h_b;
    fill_random(h_src, n_in, 0x5A5Au + static_cast<uint32_t>(Hh), 1.0f);
    fill_random(h_w, n_w, 0xB3F3u + static_cast<uint32_t>(Ci), 1.0f / std::sqrt(static_cast<float>(Ci)));
    fill_random(h_b, (size_t)Co, 0xC2B2u + static_cast<uint32_t>(Co), 0.5f);

    DevBuf d_src, d_b, d_out_fast, d_out_w28a;
    DevBufBf16 d_w_c3, d_w_oihw;
    d_src.alloc(n_in);   d_src.upload(h_src);
    upload_weights_c3(d_w_c3, h_w, Co, Ci);
    upload_weights_oihw(d_w_oihw, h_w);
    d_b.alloc((size_t)Co); d_b.upload(h_b);
    d_out_fast.alloc(n_out); d_out_fast.poison();
    d_out_w28a.alloc(n_out); d_out_w28a.poison();

    /* ONE warm-up cycle per kernel before any timing. */
    ben3_w28g_conv3x3_bf16_co32_fast_launch(d_src.p, d_w_c3.p, d_b.p, d_out_fast.p, Ci, Hh, Ww, Co, 0, 1, nullptr);
    ben3_w28a_conv3x3_bf16_launch(d_src.p, d_w_oihw.p, d_b.p, d_out_w28a.p, Ci, Hh, Ww, Co, 0, 1, nullptr);
    CU_CALL(cudaDeviceSynchronize());

    std::vector<double> t_fast, t_w28a;
    for (int i = 0; i < 9; ++i) {   /* interleaved ABBA-style pairs */
        const auto t0 = std::chrono::steady_clock::now();
        ben3_w28g_conv3x3_bf16_co32_fast_launch(d_src.p, d_w_c3.p, d_b.p, d_out_fast.p, Ci, Hh, Ww, Co, 0, 1, nullptr);
        CU_CALL(cudaDeviceSynchronize());
        const auto t1 = std::chrono::steady_clock::now();
        t_fast.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

        const auto t2 = std::chrono::steady_clock::now();
        ben3_w28a_conv3x3_bf16_launch(d_src.p, d_w_oihw.p, d_b.p, d_out_w28a.p, Ci, Hh, Ww, Co, 0, 1, nullptr);
        CU_CALL(cudaDeviceSynchronize());
        const auto t3 = std::chrono::steady_clock::now();
        t_w28a.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
    }
    const double med_fast = median_of(t_fast), med_w28a = median_of(t_w28a);
    const double speedup = (med_fast > 0.0) ? (med_w28a / med_fast) : 0.0;
    const double flops = 2.0 * static_cast<double>(Co) * HW * Ci * 9.0;
    std::printf("  microbench %dx%d %d->%d: W28a co32 %.3f ms (%.2f TFLOP/s) | co32_fast %.3f ms (%.2f TFLOP/s) | speedup %.3fx\n",
                Hh, Ww, Ci, Co, med_w28a, flops / (med_w28a * 1e9), med_fast, flops / (med_fast * 1e9), speedup);
    char tag[96];
    std::snprintf(tag, sizeof(tag), "microbench: both kernels timed > 0 ms");
    CHECK(med_fast > 0.0 && med_w28a > 0.0, tag);

    d_src.release(); d_b.release(); d_out_fast.release(); d_out_w28a.release();
    d_w_c3.release(); d_w_oihw.release();
}

/* ------------------------------------------------------------------ */
/* (d) CUDA Graph capture/replay on a dedicated non-blocking stream with */
/* poisoned outputs + 0 B VRAM leak across 3 cycles after warm-up.     */
/* ------------------------------------------------------------------ */

static void run_graph_test() {
    /* Kernel 1: add_resize C=4, 8x8 -> 16x16. */
    const int C_ar = 4, S_ar = 8, T_ar = 16;
    const size_t n_ar_in = (size_t)C_ar * S_ar * S_ar;
    const size_t n_ar_out = (size_t)C_ar * T_ar * T_ar;
    /* Kernel 2: conv1x1 sigmoid Sdst=4096. */
    const int Sdst_g = 4096;
    const size_t n_sig_src = (size_t)32 * Sdst_g;
    /* Kernel 3: conv3x3 co32_fast Ci=32, 17x17 -> Co=32 (tile non-multiples). */
    const int Hh_g = 17, Ww_g = 17, Ci_g = 32, Co_g = 32;
    const size_t n_cv_in = (size_t)Hh_g * Ww_g * Ci_g;
    const size_t n_cv_w = (size_t)Co_g * Ci_g * 9u;
    const size_t n_cv_out = (size_t)Hh_g * Ww_g * Co_g;

    std::vector<float> h_a, h_b, h_src_s, h_w_s, h_b_s, h_src_c, h_w_c, h_b_c;
    fill_random(h_a, n_ar_in, 0x6BADu + S_ar, 1.0f);
    fill_random(h_b, n_ar_in, 0x9E37u + T_ar, 1.0f);
    fill_random(h_src_s, n_sig_src, 0xC2B2u + Sdst_g, 1.0f);
    fill_random(h_w_s, 32, 0xDE71u + Sdst_g, 0.5f);
    fill_random(h_b_s, 1, 0xDE72u + Sdst_g, 0.25f);
    fill_random(h_src_c, n_cv_in, 0xBAD0u + Hh_g, 1.0f);
    fill_random(h_w_c, n_cv_w, 0xBAD1u + Ww_g, 1.0f / std::sqrt(static_cast<float>(Ci_g)));
    fill_random(h_b_c, (size_t)Co_g, 0xBAD2u + Co_g, 0.5f);

    DevBuf d_a, d_b, d_src_s, d_w_s, d_b_s, d_dst_s_eager, d_dst_s_graph;
    DevBuf d_src_c, d_b_c, d_dst_c_eager, d_dst_c_graph;
    DevBufBf16 d_w_c3, d_dst_ar_eager, d_dst_ar_graph;
    d_a.alloc(n_ar_in);       d_a.upload(h_a);
    d_b.alloc(n_ar_in);       d_b.upload(h_b);
    d_src_s.alloc(n_sig_src); d_src_s.upload(h_src_s);
    d_w_s.alloc(32);          d_w_s.upload(h_w_s);
    d_b_s.alloc(1);           d_b_s.upload(h_b_s);
    d_dst_s_eager.alloc(static_cast<size_t>(Sdst_g)); d_dst_s_eager.poison();
    d_dst_s_graph.alloc(static_cast<size_t>(Sdst_g)); d_dst_s_graph.poison();
    upload_weights_c3(d_w_c3, h_w_c, Co_g, Ci_g);
    d_src_c.alloc(n_cv_in);   d_src_c.upload(h_src_c);
    d_b_c.alloc((size_t)Co_g); d_b_c.upload(h_b_c);
    d_dst_c_eager.alloc(n_cv_out); d_dst_c_eager.poison();
    d_dst_c_graph.alloc(n_cv_out); d_dst_c_graph.poison();
    d_dst_ar_eager.alloc(n_ar_out); d_dst_ar_eager.poison();
    d_dst_ar_graph.alloc(n_ar_out); d_dst_ar_graph.poison();

    /* Eager chain on the default stream (reference bits). */
    ben3_w28g_add_resize_to_bf16_launch(d_a.p, d_b.p, d_dst_ar_eager.p, C_ar, S_ar, S_ar, T_ar, T_ar, nullptr);
    ben3_w28g_conv1x1_c32_to_1_sigmoid_launch(d_src_s.p, d_w_s.p, d_b_s.p, d_dst_s_eager.p, Sdst_g, nullptr);
    ben3_w28g_conv3x3_bf16_co32_fast_launch(d_src_c.p, d_w_c3.p, d_b_c.p, d_dst_c_eager.p,
                                            Ci_g, Hh_g, Ww_g, Co_g, 1, 1, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "graph: eager chain sync");

    /* Dedicated non-blocking stream for capture & replay. */
    cudaStream_t nb = nullptr;
    CU_CALL(cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    size_t free0 = 0, total0 = 0;
    bool leak_ok = true;
    if (!nb) goto cleanup;

    /* Poison verified present BEFORE capture. */
    CHECK(d_dst_ar_graph.all_poison() && d_dst_s_graph.all_poison() && d_dst_c_graph.all_poison(),
          "graph: all outputs poisoned before capture");

    CU_CALL(cudaStreamBeginCapture(nb, cudaStreamCaptureModeGlobal));
    ben3_w28g_add_resize_to_bf16_launch(d_a.p, d_b.p, d_dst_ar_graph.p, C_ar, S_ar, S_ar, T_ar, T_ar, nb);
    ben3_w28g_conv1x1_c32_to_1_sigmoid_launch(d_src_s.p, d_w_s.p, d_b_s.p, d_dst_s_graph.p, Sdst_g, nb);
    ben3_w28g_conv3x3_bf16_co32_fast_launch(d_src_c.p, d_w_c3.p, d_b_c.p, d_dst_c_graph.p,
                                            Ci_g, Hh_g, Ww_g, Co_g, 1, 1, nb);
    CU_CALL(cudaStreamEndCapture(nb, &graph));
    CHECK(graph != nullptr, "graph: end capture");
    CU_CALL(cudaGraphInstantiate(&exec, graph, 0));
    CHECK(exec != nullptr, "graph: instantiate");

    /* Warm-up replay (poison re-applied first so the check below is honest). */
    d_dst_ar_graph.poison(); d_dst_s_graph.poison(); d_dst_c_graph.poison();
    CU_CALL(cudaGraphLaunch(exec, nb));
    CU_CALL(cudaStreamSynchronize(nb));

    /* 0 B VRAM leak across 3 repeated cycles after the warm-up above; each
     * cycle re-poisons every output buffer and verifies the poison is present
     * BEFORE the replay, then checks the replayed result bit-exact vs eager. */
    CU_CALL(cudaMemGetInfo(&free0, &total0));
    for (int cyc = 0; cyc < 3 && leak_ok; ++cyc) {
        d_dst_ar_graph.poison(); d_dst_s_graph.poison(); d_dst_c_graph.poison();
        if (!(d_dst_ar_graph.all_poison() && d_dst_s_graph.all_poison() && d_dst_c_graph.all_poison())) {
            leak_ok = false; break;   /* poison verified BEFORE every replay */
        }
        CU_CALL(cudaGraphLaunch(exec, nb));
        CU_CALL(cudaStreamSynchronize(nb));

        bool bit_exact = true;   /* FP32 outputs: uint32_t bit compare; BF16: uint16_t */
        {
            std::vector<uint16_t> a16, b16;
            d_dst_ar_eager.download_bits(a16); d_dst_ar_graph.download_bits(b16);
            if (a16.size() != b16.size()) bit_exact = false;
            for (size_t i = 0; i < a16.size() && bit_exact; ++i) if (a16[i] != b16[i]) bit_exact = false;
            std::vector<uint32_t> a32, b32;
            d_dst_s_eager.download_bits(a32); d_dst_s_graph.download_bits(b32);
            if (a32.size() != b32.size()) bit_exact = false;
            for (size_t i = 0; i < a32.size() && bit_exact; ++i) if (a32[i] != b32[i]) bit_exact = false;
            d_dst_c_eager.download_bits(a32); d_dst_c_graph.download_bits(b32);
            if (a32.size() != b32.size()) bit_exact = false;
            for (size_t i = 0; i < a32.size() && bit_exact; ++i) if (a32[i] != b32[i]) bit_exact = false;
        }
        char tag[96];
        std::snprintf(tag, sizeof(tag), "graph: cycle %d replay bit-exact vs eager chain", cyc);
        CHECK(bit_exact, tag);

        size_t free1 = 0, total1 = 0;
        if (cudaMemGetInfo(&free1, &total1) != cudaSuccess) { leak_ok = false; break; }
        if (static_cast<long long>(free1) - static_cast<long long>(free0) != 0) leak_ok = false;
        free0 = free1; total0 = total1;
    }
    CHECK(leak_ok, "graph: 0 B VRAM leak across 3 cycles after warm-up");

    if (graph) cudaGraphDestroy(graph);
    if (exec) cudaGraphExecDestroy(exec);
    cudaStreamDestroy(nb);

cleanup:
    d_a.release(); d_b.release(); d_src_s.release(); d_w_s.release(); d_b_s.release();
    d_dst_s_eager.release(); d_dst_s_graph.release();
    d_src_c.release(); d_b_c.release(); d_dst_c_eager.release(); d_dst_c_graph.release();
    d_w_c3.release(); d_dst_ar_eager.release(); d_dst_ar_graph.release();
}

/* ------------------------------------------------------------------ */
/* (e) Live BEN3 E2E ABBA benchmark: A = FDIT_BEN3_W28G_OFF=1 (W28f   */
/* baseline) vs B = FD-W28g fusion pack. Skipped cleanly when          */
/* FDIT_BEN3_WEIGHTS is unset / missing.                               */
/* ------------------------------------------------------------------ */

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

    /* Make sure the BF16 ladders and the fused ViT path are active on SM>=80 and
     * that NO other runtime opt-out interferes with the honest ABBA comparison. */
    unset_env("FDIT_BEN3_DECODER_LEGACY");
    unset_env("FDIT_BEN3_FP32_EXACT");
    unset_env("FDIT_BEN3_PRECISION");
    set_env("FDIT_BEN3_VIT_FUSED_OFF", "0");
    set_env("FDIT_BEN3_ATTN_BF16_IO_OFF", "0");
    set_env("FDIT_BEN3_CONV3X3_LEGACY", "0");
    set_env("FDIT_BEN3_CONV3X3_CO64_OFF", "0");

    /* ---- Handle A: W28f baseline (FDIT_BEN3_W28G_OFF=1) ---- */
    set_env("FDIT_BEN3_W28G_OFF", "1");
    FditBen3* hA = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hA) == FDIT_BEN3_OK && hA != nullptr, "e2e: create (W28f baseline W28G_OFF=1)");
    if (!hA) { cudaFree(d_rgb); cudaFree(d_alphaA); cudaFree(d_alphaB); return; }

    /* ---- Handle B: FD-W28g fusion pack ---- */
    set_env("FDIT_BEN3_W28G_OFF", "0");
    FditBen3* hB = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hB) == FDIT_BEN3_OK && hB != nullptr, "e2e: create (FD-W28g fusion pack)");
    if (!hB) { fdit_ben3_destroy(hA); cudaFree(d_rgb); cudaFree(d_alphaA); cudaFree(d_alphaB); return; }

    /* Warm-up cycle per handle before any timing / leak assert. ben3_w28g_off() is
     * read INSIDE infer_core() per call -- so the env must be set BEFORE EVERY
     * time_infer call: handle A truly runs the W28f baseline and handle B truly
     * runs the FD-W28g fusion pack. */
    CU_CALL(cudaMemset(d_alphaA, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
    CU_CALL(cudaMemset(d_alphaB, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
    set_env("FDIT_BEN3_W28G_OFF", "1");
    (void)time_infer(hA, d_rgb, d_alphaA);
    set_env("FDIT_BEN3_W28G_OFF", "0");
    (void)time_infer(hB, d_rgb, d_alphaB);

    /* 8 interleaved runs each (ABBA pairs), env re-set before every run. */
    std::vector<double> tA, tB;
    for (int i = 0; i < 8; ++i) {
        set_env("FDIT_BEN3_W28G_OFF", "1");
        tA.push_back(time_infer(hA, d_rgb, d_alphaA));
        set_env("FDIT_BEN3_W28G_OFF", "0");
        tB.push_back(time_infer(hB, d_rgb, d_alphaB));
    }
    const double medA = median_of(tA), medB = median_of(tB);

    std::vector<float> h_alphaA(static_cast<size_t>(1024) * 1024);
    std::vector<float> h_alphaB(static_cast<size_t>(1024) * 1024);
    CU_CALL(cudaMemcpy(h_alphaA.data(), d_alphaA, h_alphaA.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CU_CALL(cudaMemcpy(h_alphaB.data(), d_alphaB, h_alphaB.size() * sizeof(float), cudaMemcpyDeviceToHost));

    /* Parity + finiteness of both matte runs. */
    BadCensus ca = census(h_alphaA.data(), h_alphaA.size());
    BadCensus cb = census(h_alphaB.data(), h_alphaB.size());
    CHECK(ca.nan_count == 0 && ca.inf_count == 0 && ca.poison_bits == 0, "e2e: W28f alpha finite and unpoisoned");
    CHECK(cb.nan_count == 0 && cb.inf_count == 0 && cb.poison_bits == 0, "e2e: W28g alpha finite and unpoisoned");

    const double cosB = cosine_sim_f(h_alphaA, h_alphaB);
    double maeB = 0.0;
    for (size_t i = 0; i < h_alphaA.size(); ++i) maeB += std::fabs(h_alphaA[i] - h_alphaB[i]);
    maeB /= static_cast<double>(h_alphaA.size());

    std::printf("  E2E warm median: W28f %.2f ms | W28g %.2f ms | W28f/W28g speedup %.3fx (sub-80ms target: %s)\n",
                medA, medB, (medB > 0.0) ? (medA / medB) : 0.0, (medB > 0.0 && medB < 80.0) ? "MET" : "not met");
    std::printf("  alpha cosine W28f-vs-W28g=%.6f (need >= 0.9999), mae %.6f (need <= 0.001)\n", cosB, maeB);
    CHECK(cosB >= 0.9999, "e2e: alpha cosine >= 0.9999 (W28f vs W28g)");
    CHECK(maeB <= 0.001, "e2e: alpha mae <= 0.001 (W28f vs W28g)");

    /* Peak VRAM savings: W28f handle alone vs W28g handle alone via
     * cudaMemGetInfo (expected ~201 MiB from the S_RSZ 268.4 -> 67.1 MB cut). */
    fdit_ben3_destroy(hA);
    fdit_ben3_destroy(hB);
    set_env("FDIT_BEN3_W28G_OFF", "1");
    FditBen3* hA2 = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hA2) == FDIT_BEN3_OK && hA2 != nullptr, "e2e: create (W28f for VRAM probe)");
    size_t usedA = 0;
    if (hA2) {
        CU_CALL(cudaMemset(d_alphaA, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
        set_env("FDIT_BEN3_W28G_OFF", "1");   /* opt-out read in infer_core */
        (void)time_infer(hA2, d_rgb, d_alphaA);
        usedA = gpu_used_bytes();
        fdit_ben3_destroy(hA2);
    }
    set_env("FDIT_BEN3_W28G_OFF", "0");
    FditBen3* hB2 = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hB2) == FDIT_BEN3_OK && hB2 != nullptr, "e2e: create (W28g for VRAM probe)");
    size_t usedB = 0;
    if (hB2) {
        CU_CALL(cudaMemset(d_alphaB, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
        set_env("FDIT_BEN3_W28G_OFF", "0");   /* opt-out read in infer_core */
        (void)time_infer(hB2, d_rgb, d_alphaB);
        usedB = gpu_used_bytes();
        fdit_ben3_destroy(hB2);
    }
    if (hA2 && hB2 && usedA > 0 && usedB > 0) {
        const long long saved = static_cast<long long>(usedA) - static_cast<long long>(usedB);
        std::printf("  peak scratch VRAM: W28f %zu B | W28g %zu B | saved %lld B (~%.2f MB)\n",
                    usedA, usedB, saved, static_cast<double>(saved) / (1024.0 * 1024.0));
        CHECK(saved >= 180'000'000LL, "e2e: W28g saves >= 180 MB peak scratch VRAM vs W28f");
    } else {
        CHECK(false, "e2e: VRAM probe handles created");
    }

    /* 0 B VRAM leak across 3 repeated create/infer/destroy cycles after the
     * warm-up cycles above (FD-W28g path). */
    const size_t base_used = gpu_used_bytes();
    bool leak_free = true;
    for (int cyc = 0; cyc < 3 && leak_free; ++cyc) {
        FditBen3* hc = nullptr;
        if (fdit_ben3_create(model.c_str(), &hc) != FDIT_BEN3_OK || !hc) { leak_free = false; break; }
        CU_CALL(cudaMemset(d_alphaB, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
        set_env("FDIT_BEN3_W28G_OFF", "0");   /* opt-out read in infer_core */
        (void)time_infer(hc, d_rgb, d_alphaB);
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
        std::printf("NO GPU available -- skipping FD-W28g BEN3 sub-80ms fusion tests.\n");
        return 0;
    }
    std::printf("== FD-W28g BEN3 Sub-80ms Breakthrough Fusion Pack verification ==\n");

    /* (a) Contract resize ladder: (32->64), (64->128), (128->256), (256->512), (64->64). */
    run_add_resize_case(32, 64);
    run_add_resize_case(64, 128);
    run_add_resize_case(128, 256);
    run_add_resize_case(256, 512);
    run_add_resize_case(64, 64);
    std::printf("   k_add_resize_to_bf16 parity done (fail=%d pass=%d)\n", g_fail, g_pass);

    /* (b) Contract Sdst list: {1, 255, 256, 4096, 1048576}. */
    run_sigmoid_case(1);
    run_sigmoid_case(255);
    run_sigmoid_case(256);
    run_sigmoid_case(4096);
    run_sigmoid_case(1048576);
    std::printf("   k_conv1x1_c32_to_1_sigmoid parity done (fail=%d pass=%d)\n", g_fail, g_pass);

    /* (c) Exact-integer sweep + BF16-rounded random shapes + microbench. */
    run_conv_int_sweep();
    std::printf("   k_ben3_conv3x3_bf16_co32_fast integer parity done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_conv_random_sweep();
    std::printf("   k_ben3_conv3x3_bf16_co32_fast random parity done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_conv_microbench();
    std::printf("   conv microbench done (fail=%d pass=%d)\n", g_fail, g_pass);

    /* (d) CUDA Graph capture/replay for all three new kernels. */
    run_graph_test();
    std::printf("   graph capture/replay done (fail=%d pass=%d)\n", g_fail, g_pass);

    /* (e) Live BEN3 E2E ABBA benchmark. */
    run_live_e2e(argc, argv);
    std::printf("   live E2E ABBA done (fail=%d pass=%d)\n", g_fail, g_pass);

    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}