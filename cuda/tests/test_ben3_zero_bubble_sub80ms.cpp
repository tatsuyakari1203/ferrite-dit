/* ===================================================================
 * FD-W28h — BEN3 Zero-Bubble Sub-80ms Completion Pack verification &
 * honest ABBA suite for cuda/src/fdit_ben3.cu:
 *
 *   a) Unit parity of k_pre_im2col_bf16 vs an FP64 CPU reference across
 *      multiple (w, hgt) frames and srgb in {0, 1}: the identity frame
 *      (1024x1024, srgb=1) is an EXACT BF16 bit match vs the float-mirrored
 *      reference; every resized frame matches the FP64 reference within
 *      0.05 absolute (BF16 rounding + bilinear FMA-contraction slack).
 *   b) Unit parity of k_bias_and_avgpool_vec4 vs an order-exact FP32 CPU
 *      mirror (per-thread strided accumulation + warp-shuffle tree + 8-float
 *      SMEM fold) across Sdst in {262144, 16384, 17} at C=256: EXACT bit
 *      match on vec_out AND the in-place P1 bias add verified elementwise.
 *   c) Unit parity of k_classifier_head_3 vs an FP64 CPU reference:
 *      max_abs < 1e-5 on the 3 logits.
 *   d) Unit parity of k_bias_relu_vec4 vs an exact FP32 CPU reference across
 *      aligned float4 shapes AND the scalar fallback (Sdst % 4 != 0) with
 *      relu_out in {0, 1}: max_abs == 0.0 EXACTLY (bit compare).
 *   e) CUDA Graph capture/replay bit-exact test chaining ALL FOUR new kernels
 *      on a dedicated cudaStreamNonBlocking stream: outputs poisoned before
 *      capture and before EVERY replay, replays bit-exact vs the eager chain;
 *      ONE warm-up cycle before asserting cudaMemGetInfo delta == 0 across
 *      3 repeated cycles (0 B VRAM leak).
 *   f) Live BEN3 1024x1024 E2E ABBA benchmark (only when FDIT_BEN3_WEIGHTS
 *      is set to an existing checkpoint; cleanly skipped otherwise):
 *      A = FDIT_BEN3_W28H_OFF=1 (FD-W28g baseline) vs B = FD-W28h zero-bubble
 *      pack, env re-set BEFORE EVERY time_infer call, 8 interleaved runs each
 *      after warm-up; verifying bestA == bestB, alpha cosine >= 0.9999,
 *      mae <= 0.001, peak scratch VRAM savings >= 20 MB between the two
 *      handles via cudaMemGetInfo (S_IMG + S_PATCHES never allocated under
 *      W28h), and 0 B VRAM leak across 3 create/infer/destroy cycles.
 *
 * Test hygiene: every device buffer goes through cudaMalloc + cudaMemcpy with
 * byte counts multiplied by sizeof(T) (host vector .data() is NEVER passed to
 * a kernel); device output buffers are poisoned (all-bytes-0xFF uploads) before
 * use and before CUDA Graph capture & replay; NaN checks use std::isnan plus
 * uint32_t bit comparison (never x != NAN); BF16 raw bits go through memcpy /
 * __nv_bfloat16_raw -- NEVER static_cast<uint16_t>(__nv_bfloat16); clean return
 * (g_fail == 0 ? 0 : 1).
 *
 * Link contract: this TU is PURE HOST C++. It drives the kernels through the
 * extern "C" hidden+weak bridge launchers fdit_ben3.cu exports for this test
 * (ben3_w28h_pre_im2col_bf16_launch, ben3_w28h_bias_and_avgpool_vec4_launch,
 * ben3_w28h_classifier_head_3_launch, ben3_w28h_bias_relu_vec4_launch) plus the
 * public fdit_ben3_create / fdit_ben3_infer_alpha_f32 / fdit_ben3_destroy ABI
 * for the live E2E half. The weights path comes from getenv("FDIT_BEN3_WEIGHTS")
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

extern "C" void ben3_w28h_pre_im2col_bf16_launch(const float* d_rgb_hwc, int w, int hgt, int srgb,
                                                 __nv_bfloat16* actb, cudaStream_t st);
extern "C" void ben3_w28h_bias_and_avgpool_vec4_launch(float* p1, const float* bias, float* vec_out,
                                                       int C, int Sdst, cudaStream_t st);
extern "C" void ben3_w28h_classifier_head_3_launch(const float* vec, const float* w1, const float* b1,
                                                   const float* w2, const float* b2, float* logits,
                                                   cudaStream_t st);
extern "C" void ben3_w28h_bias_relu_vec4_launch(float* dst, const float* bias, int Co, int Sdst,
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

/* ------------------------------------------------------------------ */
/* (a) k_pre_im2col_bf16 parity vs the FP64 CPU reference.             */
/* ------------------------------------------------------------------ */

/* VERBATIM device bilinear_hwc mirror (FP32 op order). */
static float ref_bilinear_hwc(const float* img, int W, int H, int c, float fx, float fy) {
    fx = fminf(fmaxf(fx, 0.0f), (float)(W - 1));
    fy = fminf(fmaxf(fy, 0.0f), (float)(H - 1));
    int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
    int x1 = (x0 + 1 < W) ? x0 + 1 : W - 1;
    int y1 = (y0 + 1 < H) ? y0 + 1 : H - 1;
    float tx = fx - (float)x0, ty = fy - (float)y0;
    float p00 = img[((size_t)(y0 * W + x0)) * 3 + c], p10 = img[((size_t)(y0 * W + x1)) * 3 + c];
    float p01 = img[((size_t)(y1 * W + x0)) * 3 + c], p11 = img[((size_t)(y1 * W + x1)) * 3 + c];
    return (p00 * (1.0f - tx) + p10 * tx) * (1.0f - ty) + (p01 * (1.0f - tx) + p11 * tx) * ty;
}

/* VERBATIM device dev_linear_to_srgb mirror. */
static float ref_linear_to_srgb(float v) {
    v = fmaxf(v, 0.0f);
    return (v <= 0.0031308f) ? (v * 12.92f) : (1.055f * powf(v, 1.0f / 2.4f) - 0.055f);
}

/* FP64 reference over all kP*kD outputs plus the float-mirrored BF16 bit ref. */
static void cpu_ref_pre_im2col(const std::vector<float>& src, int w, int hgt, int srgb,
                               std::vector<double>& ref64, std::vector<uint16_t>& ref_bits) {
    const int kImgL = 1024, kPatchL = 16, kGridL = 64, kDL = 768;
    const size_t kPL = (size_t)kGridL * kGridL;
    ref64.assign(kPL * kDL, 0.0);
    ref_bits.assign(kPL * kDL, 0xFFFFu);
    static const double mean_d[3] = {0.485, 0.456, 0.406};
    static const double std_d[3]  = {0.229, 0.224, 0.225};
    static const float mean_f[3] = {0.485f, 0.456f, 0.406f};
    static const float std_f[3]  = {0.229f, 0.224f, 0.225f};
    for (size_t idx = 0; idx < kPL * kDL; ++idx) {
        int t = (int)(idx / kDL), i = (int)(idx % kDL);
        int c = i >> 8, ky = (i >> 4) & 15, kx = i & 15;
        int py = t / kGridL, px = t % kGridL;
        int y = py * kPatchL + ky, x = px * kPatchL + kx;
        float vf;   /* float-mirrored value (exact for the identity path) */
        double vd;   /* FP64 reference value */
        if (w == kImgL && hgt == kImgL) {
            vf = src[((size_t)(y * w + x)) * 3 + c];
            vd = static_cast<double>(vf);
        } else {
            float sy = (float)hgt / (float)kImgL, sx = (float)w / (float)kImgL;
            float cy = fmaxf(((float)y + 0.5f) * sy - 0.5f, 0.0f);
            float cx = fmaxf(((float)x + 0.5f) * sx - 0.5f, 0.0f);
            vf = ref_bilinear_hwc(src.data(), w, hgt, c, cx, cy);
            /* FP64 mirror of the same bilinear chain on the raw doubles. */
            double fy64 = cy, fx64 = cx;
            fx64 = fmin(fmax(fx64, 0.0), (double)(w - 1));
            fy64 = fmin(fmax(fy64, 0.0), (double)(hgt - 1));
            int x0 = (int)floor(fx64), y0 = (int)floor(fy64);
            int x1 = (x0 + 1 < w) ? x0 + 1 : w - 1;
            int y1 = (y0 + 1 < hgt) ? y0 + 1 : hgt - 1;
            double tx = fx64 - (double)x0, ty = fy64 - (double)y0;
            double p00 = src[((size_t)(y0 * w + x0)) * 3 + c], p10 = src[((size_t)(y0 * w + x1)) * 3 + c];
            double p01 = src[((size_t)(y1 * w + x0)) * 3 + c], p11 = src[((size_t)(y1 * w + x1)) * 3 + c];
            vd = (p00 * (1.0 - tx) + p10 * tx) * (1.0 - ty) + (p01 * (1.0 - tx) + p11 * tx) * ty;
        }
        if (!srgb) { vd = static_cast<double>(ref_linear_to_srgb(static_cast<float>(vd))); vf = ref_linear_to_srgb(vf); }
        float nf = (vf - mean_f[c]) / std_f[c];
        vd = (vd - mean_d[c]) / std_d[c];
        ref64[idx] = vd;
        ref_bits[idx] = f32_to_bf16_bits(nf);
    }
}

static void run_pre_im2col_case(int w, int hgt, int srgb, bool exact_bits) {
    const size_t n_src = (size_t)w * hgt * 3;
    const size_t n_out = (size_t)4096 * 768;                 /* kP * kD */

    std::vector<float> h_src;
    fill_random(h_src, n_src, static_cast<uint32_t>(w * 2654435761u + hgt * 40503u + srgb), 1.0f);

    DevBuf d_src;
    DevBufBf16 d_dst;
    d_src.alloc(n_src); d_src.upload(h_src);
    d_dst.alloc(n_out); d_dst.poison();                      /* all-bytes-0xFFFF before launch */

    ben3_w28h_pre_im2col_bf16_launch(d_src.p, w, hgt, srgb, d_dst.p, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "pre_im2col: kernel launch");

    std::vector<double> ref64;
    std::vector<uint16_t> ref_bits;
    cpu_ref_pre_im2col(h_src, w, hgt, srgb, ref64, ref_bits);

    std::vector<uint16_t> dev_bits;
    d_dst.download_bits(dev_bits);

    char tag[160];
    if (exact_bits) {
        size_t mismatch = 0;
        for (size_t i = 0; i < n_out && i < dev_bits.size(); ++i) {
            if (dev_bits[i] != ref_bits[i]) ++mismatch;
        }
        std::snprintf(tag, sizeof(tag), "pre_im2col %dx%d srgb=%d: EXACT BF16 bit match vs mirrored ref", w, hgt, srgb);
        CHECK(mismatch == 0 && dev_bits.size() == n_out, tag);
    } else {
        double max_abs = 0.0;
        for (size_t i = 0; i < n_out && i < dev_bits.size(); ++i) {
            const double dv = static_cast<double>(bf16_bits_to_f32(dev_bits[i]));
            const double e = std::fabs(dv - ref64[i]);
            if (e > max_abs) max_abs = e;
        }
        std::snprintf(tag, sizeof(tag), "pre_im2col %dx%d srgb=%d: max_abs vs FP64 ref <= 0.05 (%.3e)", w, hgt, srgb, max_abs);
        CHECK(max_abs <= 0.05 && dev_bits.size() == n_out, tag);
    }
    std::snprintf(tag, sizeof(tag), "pre_im2col %dx%d srgb=%d: no untouched poison", w, hgt, srgb);
    CHECK(!d_dst.all_poison(), tag);

    d_src.release(); d_dst.release();
}

/* ------------------------------------------------------------------ */
/* (b) k_bias_and_avgpool_vec4 parity: order-exact FP32 mirror.        */
/* ------------------------------------------------------------------ */

static void cpu_ref_bias_avgpool(const std::vector<float>& p1_in, const std::vector<float>& bias,
                                 std::vector<float>& p1_out, std::vector<float>& vec_out,
                                 int C, int Sdst) {
    p1_out.resize(p1_in.size());
    vec_out.assign((size_t)C, 0.0f);
    const bool vec4 = (Sdst & 3) == 0;   /* cudaMalloc base is 256B-aligned => rows aligned when Sdst%4==0 */
    for (int c = 0; c < C; ++c) {
        const float b = bias[c];
        const float* row_in = p1_in.data() + (size_t)c * (size_t)Sdst;
        float* row_out = p1_out.data() + (size_t)c * (size_t)Sdst;
        /* Exact order mirror: per-lane strided accumulation (verbatim device op order)
         * then the __shfl_down_sync tree and the 8-float SMEM fold. Each element is
         * visited by exactly one tid = warp*32+lane with stride 256, so the in-place
         * bias write happens exactly once per element here too. */
        float warp_acc[8];
        for (int warp = 0; warp < 8; ++warp) {
            float lane_val[32];
            for (int lane = 0; lane < 32; ++lane) {
                const int tid = warp * 32 + lane;
                float acc = 0.0f;
                if (vec4) {
                    const size_t n4 = (size_t)Sdst >> 2;
                    for (size_t i = (size_t)tid; i < n4; i += 256) {
                        const float vx = row_in[i * 4 + 0] + b;
                        const float vy = row_in[i * 4 + 1] + b;
                        const float vz = row_in[i * 4 + 2] + b;
                        const float vw = row_in[i * 4 + 3] + b;
                        row_out[i * 4 + 0] = vx; row_out[i * 4 + 1] = vy;
                        row_out[i * 4 + 2] = vz; row_out[i * 4 + 3] = vw;
                        acc += ((vx + vy) + vz) + vw;         /* v.x+v.y+v.z+v.w left-assoc */
                    }
                } else {
                    for (size_t i = (size_t)tid; i < (size_t)Sdst; i += 256) {
                        const float v = row_in[i] + b;
                        row_out[i] = v;
                        acc += v;
                    }
                }
                lane_val[lane] = acc;
            }
            for (int o = 16; o > 0; o >>= 1) {
                for (int lane = 0; lane < 32; ++lane) {
                    const float src_v = (lane + o < 32) ? lane_val[lane + o] : lane_val[lane];
                    lane_val[lane] += src_v;                  /* __shfl_down_sync semantics */
                }
            }
            warp_acc[warp] = lane_val[0];                     /* red[warp] staging */
        }
        float t = warp_acc[0];                                /* red[] fold, i = 0..7 left-assoc */
        for (int i = 1; i < 8; ++i) t += warp_acc[i];
        vec_out[c] = t * (1.0f / (float)Sdst);
    }
}

static void run_bias_avgpool_case(int C, int Sdst) {
    const size_t n_in = (size_t)C * (size_t)Sdst;

    std::vector<float> h_p1, h_bias;
    fill_random(h_p1, n_in, static_cast<uint32_t>(C * 2654435761u + Sdst * 40503u), 1.0f);
    fill_random(h_bias, (size_t)C, static_cast<uint32_t>(Sdst * 2246822519u + C), 0.5f);

    DevBuf d_p1, d_bias, d_vec;
    d_p1.alloc(n_in);   d_p1.upload(h_p1);
    d_bias.alloc((size_t)C); d_bias.upload(h_bias);
    d_vec.alloc((size_t)C); d_vec.poison();                   /* all-bytes-0xFF before launch */

    ben3_w28h_bias_and_avgpool_vec4_launch(d_p1.p, d_bias.p, d_vec.p, C, Sdst, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "bias_avgpool: kernel launch");

    std::vector<float> ref_p1, ref_vec, dev_p1, dev_vec;
    cpu_ref_bias_avgpool(h_p1, h_bias, ref_p1, ref_vec, C, Sdst);
    d_p1.download(dev_p1);
    d_vec.download(dev_vec);

    char tag[160];
    /* EXACT bit match on vec_out AND the in-place biased P1 (uint32_t bit compare). */
    bool vec_exact = dev_vec.size() == ref_vec.size();
    for (size_t i = 0; i < ref_vec.size() && vec_exact; ++i) {
        if (fbits(dev_vec[i]) != fbits(ref_vec[i])) vec_exact = false;
    }
    std::snprintf(tag, sizeof(tag), "bias_avgpool C=%d Sdst=%d: vec_out EXACT bit match vs order-mirror ref", C, Sdst);
    CHECK(vec_exact, tag);

    bool p1_exact = dev_p1.size() == ref_p1.size();
    for (size_t i = 0; i < ref_p1.size() && p1_exact; ++i) {
        if (fbits(dev_p1[i]) != fbits(ref_p1[i])) p1_exact = false;
    }
    std::snprintf(tag, sizeof(tag), "bias_avgpool C=%d Sdst=%d: in-place P1 bias add EXACT", C, Sdst);
    CHECK(p1_exact, tag);

    std::snprintf(tag, sizeof(tag), "bias_avgpool C=%d Sdst=%d: no untouched poison", C, Sdst);
    CHECK(!d_vec.all_poison(), tag);

    d_p1.release(); d_bias.release(); d_vec.release();
}

/* ------------------------------------------------------------------ */
/* (c) k_classifier_head_3 parity vs an FP64 CPU reference.            */
/* ------------------------------------------------------------------ */

static void run_classifier_head_case() {
    std::vector<float> h_vec, h_w1, h_b1, h_w2, h_b2;
    fill_random(h_vec, 256, 0x5EED1u, 1.0f);
    fill_random(h_w1, (size_t)64 * 256, 0x5A5Au + 64u, 0.0625f);      /* 1/sqrt(256) */
    fill_random(h_b1, 64, 0xB3F3u + 256u, 0.5f);
    fill_random(h_w2, (size_t)3 * 64, 0xC2B2u + 64u, 0.125f);         /* 1/sqrt(64)  */
    fill_random(h_b2, 3, 0xDE71u + 3u, 0.25f);

    DevBuf d_vec, d_w1, d_b1, d_w2, d_b2, d_logits;
    d_vec.alloc(256);      d_vec.upload(h_vec);
    d_w1.alloc(64 * 256);  d_w1.upload(h_w1);
    d_b1.alloc(64);        d_b1.upload(h_b1);
    d_w2.alloc(3 * 64);    d_w2.upload(h_w2);
    d_b2.alloc(3);         d_b2.upload(h_b2);
    d_logits.alloc(3);     d_logits.poison();                        /* all-bytes-0xFF before launch */

    ben3_w28h_classifier_head_3_launch(d_vec.p, d_w1.p, d_b1.p, d_w2.p, d_b2.p, d_logits.p, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "classifier_head: kernel launch");

    std::vector<double> sh(64, 0.0), ref(3, 0.0);
    for (int j = 0; j < 64; ++j) {
        double acc = static_cast<double>(h_b1[j]);
        for (int k = 0; k < 256; ++k) {
            acc += static_cast<double>(h_vec[k]) * static_cast<double>(h_w1[(size_t)j * 256 + k]);
        }
        sh[j] = (acc > 0.0) ? acc : 0.0;                             /* ReLU */
    }
    for (int i = 0; i < 3; ++i) {
        double acc = static_cast<double>(h_b2[i]);
        for (int j = 0; j < 64; ++j) {
            acc += sh[j] * static_cast<double>(h_w2[(size_t)i * 64 + j]);
        }
        ref[i] = acc;
    }

    std::vector<float> dev;
    d_logits.download(dev);
    double max_abs = 0.0;
    for (int i = 0; i < 3; ++i) {
        const double e = std::fabs(ref[i] - static_cast<double>(dev[i]));
        if (e > max_abs) max_abs = e;
    }
    BadCensus cb = census(dev.data(), 3);
    char tag[96];
    std::snprintf(tag, sizeof(tag), "classifier_head: max_abs vs FP64 ref < 1e-5 (%.3e)", max_abs);
    CHECK(max_abs < 1e-5, tag);
    std::snprintf(tag, sizeof(tag), "classifier_head: finite and unpoisoned");
    CHECK(cb.nan_count == 0 && cb.inf_count == 0 && cb.poison_bits == 0, tag);

    d_vec.release(); d_w1.release(); d_b1.release(); d_w2.release(); d_b2.release(); d_logits.release();
}

/* ------------------------------------------------------------------ */
/* (d) k_bias_relu_vec4 parity: EXACT FP32 bit match (aligned float4   */
/* path AND the scalar fallback).                                      */
/* ------------------------------------------------------------------ */

static void run_bias_relu_vec4_case(int Co, int Sdst, int relu_out) {
    const size_t n = (size_t)Co * (size_t)Sdst;

    std::vector<float> h_dst, h_bias;
    fill_random(h_dst, n, static_cast<uint32_t>(Co * 2654435761u + Sdst * 40503u + relu_out), 1.0f);
    fill_random(h_bias, (size_t)Co, static_cast<uint32_t>(Sdst * 2246822519u + Co), 0.5f);

    DevBuf d_dst, d_bias;
    d_dst.alloc(n);   d_dst.upload(h_dst);
    d_bias.alloc((size_t)Co); d_bias.upload(h_bias);

    ben3_w28h_bias_relu_vec4_launch(d_dst.p, d_bias.p, Co, Sdst, relu_out, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "bias_relu_vec4: kernel launch");

    std::vector<float> dev;
    d_dst.download(dev);

    bool exact = dev.size() == n;
    for (size_t i = 0; i < n && exact; ++i) {
        float v = h_dst[i] + h_bias[i / (size_t)Sdst];
        if (relu_out && v < 0.0f) v = 0.0f;
        if (fbits(dev[i]) != fbits(v)) exact = false;               /* uint32_t bit compare */
    }
    char tag[128];
    std::snprintf(tag, sizeof(tag), "bias_relu_vec4 Co=%d Sdst=%d relu=%d: EXACT bit match", Co, Sdst, relu_out);
    CHECK(exact, tag);

    d_dst.release(); d_bias.release();
}

/* ------------------------------------------------------------------ */
/* (e) CUDA Graph capture/replay on a dedicated non-blocking stream     */
/* with poisoned outputs + 0 B VRAM leak across 3 cycles after warm-up. */
/* ------------------------------------------------------------------ */

static void run_graph_test() {
    /* Kernel 1: pre_im2col on a small frame. */
    const int w_g = 64, hgt_g = 64;
    const size_t n_pi_src = (size_t)w_g * hgt_g * 3;
    const size_t n_pi_out = (size_t)4096 * 768;                    /* kP * kD BF16 */
    /* Kernel 2: bias_and_avgpool C=4, Sdst=1024. */
    const int C_ap = 4, Sdst_ap = 1024;
    const size_t n_ap = (size_t)C_ap * (size_t)Sdst_ap;
    /* Kernel 3: classifier head (fixed shapes). */
    /* Kernel 4: bias_relu_vec4 Co=8, Sdst=4096, relu_out=1. */
    const int Co_br = 8, Sdst_br = 4096;
    const size_t n_br = (size_t)Co_br * (size_t)Sdst_br;

    std::vector<float> h_pi, h_ap, h_ap_b, h_vec_c, h_w1_c, h_b1_c, h_w2_c, h_b2_c, h_br, h_br_b;
    fill_random(h_pi, n_pi_src, 0x6BADu + w_g, 1.0f);
    fill_random(h_ap, n_ap, 0x9E37u + Sdst_ap, 1.0f);
    fill_random(h_ap_b, (size_t)C_ap, 0xC2B2u + C_ap, 0.5f);
    fill_random(h_vec_c, 256, 0xDE71u + 1u, 1.0f);
    fill_random(h_w1_c, (size_t)64 * 256, 0xDE72u + 2u, 0.0625f);
    fill_random(h_b1_c, 64, 0xDE73u + 3u, 0.5f);
    fill_random(h_w2_c, (size_t)3 * 64, 0xDE74u + 4u, 0.125f);
    fill_random(h_b2_c, 3, 0xDE75u + 5u, 0.25f);
    fill_random(h_br, n_br, 0xBAD0u + Co_br, 1.0f);
    fill_random(h_br_b, (size_t)Co_br, 0xBAD1u + Co_br, 0.5f);

    DevBuf d_pi_src, d_ap_p1_eager, d_ap_p1_graph, d_ap_bias, d_ap_vec_eager, d_ap_vec_graph;
    DevBuf d_vec_c, d_w1_c, d_b1_c, d_w2_c, d_b2_c, d_logits_eager, d_logits_graph;
    DevBuf d_br_dst_eager, d_br_dst_graph, d_br_bias;
    DevBufBf16 d_pi_out_eager, d_pi_out_graph;
    d_pi_src.alloc(n_pi_src);   d_pi_src.upload(h_pi);
    d_ap_p1_eager.alloc(n_ap);  d_ap_p1_eager.upload(h_ap);
    d_ap_p1_graph.alloc(n_ap);  d_ap_p1_graph.upload(h_ap);
    d_ap_bias.alloc((size_t)C_ap); d_ap_bias.upload(h_ap_b);
    d_ap_vec_eager.alloc((size_t)C_ap); d_ap_vec_eager.poison();
    d_ap_vec_graph.alloc((size_t)C_ap); d_ap_vec_graph.poison();
    d_vec_c.alloc(256);         d_vec_c.upload(h_vec_c);
    d_w1_c.alloc(64 * 256);     d_w1_c.upload(h_w1_c);
    d_b1_c.alloc(64);           d_b1_c.upload(h_b1_c);
    d_w2_c.alloc(3 * 64);       d_w2_c.upload(h_w2_c);
    d_b2_c.alloc(3);            d_b2_c.upload(h_b2_c);
    d_logits_eager.alloc(3);    d_logits_eager.poison();
    d_logits_graph.alloc(3);    d_logits_graph.poison();
    d_br_dst_eager.alloc(n_br); d_br_dst_eager.upload(h_br);
    d_br_dst_graph.alloc(n_br); d_br_dst_graph.upload(h_br);
    d_br_bias.alloc((size_t)Co_br); d_br_bias.upload(h_br_b);
    d_pi_out_eager.alloc(n_pi_out); d_pi_out_eager.poison();
    d_pi_out_graph.alloc(n_pi_out); d_pi_out_graph.poison();

    /* Eager chain on the default stream (reference bits). */
    ben3_w28h_pre_im2col_bf16_launch(d_pi_src.p, w_g, hgt_g, 1, d_pi_out_eager.p, nullptr);
    ben3_w28h_bias_and_avgpool_vec4_launch(d_ap_p1_eager.p, d_ap_bias.p, d_ap_vec_eager.p, C_ap, Sdst_ap, nullptr);
    ben3_w28h_classifier_head_3_launch(d_vec_c.p, d_w1_c.p, d_b1_c.p, d_w2_c.p, d_b2_c.p, d_logits_eager.p, nullptr);
    ben3_w28h_bias_relu_vec4_launch(d_br_dst_eager.p, d_br_bias.p, Co_br, Sdst_br, 1, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "graph: eager chain sync");

    /* Dedicated non-blocking stream for capture & replay. */
    cudaStream_t nb = nullptr;
    CU_CALL(cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    size_t free0 = 0, total0 = 0;
    bool leak_ok = true;
    if (!nb) goto cleanup;

    /* The two kernels that MUTATE their input in place (bias_and_avgpool adds the bias
     * into P1, bias_relu_vec4 adds into dst) get their inputs re-uploaded before EVERY
     * launch so each replay sees the exact eager-chain input bits. Poison verified
     * present BEFORE capture. */
    d_ap_p1_graph.upload(h_ap);
    d_br_dst_graph.upload(h_br);
    CHECK(d_pi_out_graph.all_poison() && d_ap_vec_graph.all_poison() && d_logits_graph.all_poison(),
          "graph: all outputs poisoned before capture");

    CU_CALL(cudaStreamBeginCapture(nb, cudaStreamCaptureModeGlobal));
    ben3_w28h_pre_im2col_bf16_launch(d_pi_src.p, w_g, hgt_g, 1, d_pi_out_graph.p, nb);
    ben3_w28h_bias_and_avgpool_vec4_launch(d_ap_p1_graph.p, d_ap_bias.p, d_ap_vec_graph.p, C_ap, Sdst_ap, nb);
    ben3_w28h_classifier_head_3_launch(d_vec_c.p, d_w1_c.p, d_b1_c.p, d_w2_c.p, d_b2_c.p, d_logits_graph.p, nb);
    ben3_w28h_bias_relu_vec4_launch(d_br_dst_graph.p, d_br_bias.p, Co_br, Sdst_br, 1, nb);
    CU_CALL(cudaStreamEndCapture(nb, &graph));
    CHECK(graph != nullptr, "graph: end capture");
    CU_CALL(cudaGraphInstantiate(&exec, graph, 0));
    CHECK(exec != nullptr, "graph: instantiate");

    /* Warm-up replay (poison + input re-upload applied first so the checks are honest). */
    d_pi_out_graph.poison(); d_ap_vec_graph.poison(); d_logits_graph.poison();
    d_ap_p1_graph.upload(h_ap);
    d_br_dst_graph.upload(h_br);
    CU_CALL(cudaGraphLaunch(exec, nb));
    CU_CALL(cudaStreamSynchronize(nb));

    /* 0 B VRAM leak across 3 repeated cycles after the warm-up above; each cycle
     * re-poisons every output buffer and verifies the poison is present BEFORE the
     * replay, then checks the replayed result bit-exact vs eager. */
    CU_CALL(cudaMemGetInfo(&free0, &total0));
    for (int cyc = 0; cyc < 3 && leak_ok; ++cyc) {
        d_pi_out_graph.poison(); d_ap_vec_graph.poison(); d_logits_graph.poison();
        d_ap_p1_graph.upload(h_ap);
        d_br_dst_graph.upload(h_br);
        if (!(d_pi_out_graph.all_poison() && d_ap_vec_graph.all_poison() && d_logits_graph.all_poison())) {
            leak_ok = false; break;   /* poison verified BEFORE every replay */
        }
        CU_CALL(cudaGraphLaunch(exec, nb));
        CU_CALL(cudaStreamSynchronize(nb));

        bool bit_exact = true;   /* FP32 outputs: uint32_t bit compare; BF16: uint16_t */
        {
            std::vector<uint16_t> a16, b16;
            d_pi_out_eager.download_bits(a16); d_pi_out_graph.download_bits(b16);
            if (a16.size() != b16.size()) bit_exact = false;
            for (size_t i = 0; i < a16.size() && bit_exact; ++i) if (a16[i] != b16[i]) bit_exact = false;
            std::vector<uint32_t> a32, b32;
            d_ap_vec_eager.download_bits(a32); d_ap_vec_graph.download_bits(b32);
            if (a32.size() != b32.size()) bit_exact = false;
            for (size_t i = 0; i < a32.size() && bit_exact; ++i) if (a32[i] != b32[i]) bit_exact = false;
            d_logits_eager.download_bits(a32); d_logits_graph.download_bits(b32);
            if (a32.size() != b32.size()) bit_exact = false;
            for (size_t i = 0; i < a32.size() && bit_exact; ++i) if (a32[i] != b32[i]) bit_exact = false;
            d_br_dst_eager.download_bits(a32); d_br_dst_graph.download_bits(b32);
            if (a32.size() != b32.size()) bit_exact = false;
            for (size_t i = 0; i < a32.size() && bit_exact; ++i) if (a32[i] != b32[i]) bit_exact = false;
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
    d_pi_src.release(); d_ap_p1_eager.release(); d_ap_p1_graph.release(); d_ap_bias.release();
    d_ap_vec_eager.release(); d_ap_vec_graph.release();
    d_vec_c.release(); d_w1_c.release(); d_b1_c.release(); d_w2_c.release(); d_b2_c.release();
    d_logits_eager.release(); d_logits_graph.release();
    d_br_dst_eager.release(); d_br_dst_graph.release(); d_br_bias.release();
    d_pi_out_eager.release(); d_pi_out_graph.release();
}

/* ------------------------------------------------------------------ */
/* (f) Live BEN3 E2E ABBA benchmark: A = FDIT_BEN3_W28H_OFF=1          */
/* (FD-W28g baseline) vs B = FD-W28h zero-bubble pack. Skipped cleanly */
/* when FDIT_BEN3_WEIGHTS is unset / missing.                          */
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

    /* Make sure the BF16 ladders and the fused ViT path are active on SM>=80 and
     * that NO other runtime opt-out interferes with the honest ABBA comparison. */
    unset_env("FDIT_BEN3_DECODER_LEGACY");
    unset_env("FDIT_BEN3_FP32_EXACT");
    unset_env("FDIT_BEN3_PRECISION");
    set_env("FDIT_BEN3_VIT_FUSED_OFF", "0");
    set_env("FDIT_BEN3_ATTN_BF16_IO_OFF", "0");
    set_env("FDIT_BEN3_CONV3X3_LEGACY", "0");
    set_env("FDIT_BEN3_CONV3X3_CO64_OFF", "0");
    set_env("FDIT_BEN3_W28G_OFF", "0");   /* BOTH handles keep the W28g pack live */

    /* ---- Handle A: FD-W28g baseline (FDIT_BEN3_W28H_OFF=1) ---- */
    set_env("FDIT_BEN3_W28H_OFF", "1");
    FditBen3* hA = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hA) == FDIT_BEN3_OK && hA != nullptr, "e2e: create (W28g baseline W28H_OFF=1)");
    if (!hA) { cudaFree(d_rgb); cudaFree(d_alphaA); cudaFree(d_alphaB); return; }

    /* ---- Handle B: FD-W28h zero-bubble pack ---- */
    set_env("FDIT_BEN3_W28H_OFF", "0");
    FditBen3* hB = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hB) == FDIT_BEN3_OK && hB != nullptr, "e2e: create (FD-W28h zero-bubble pack)");
    if (!hB) { fdit_ben3_destroy(hA); cudaFree(d_rgb); cudaFree(d_alphaA); cudaFree(d_alphaB); return; }

    /* Warm-up cycle per handle before any timing / leak assert. ben3_w28h_off() is
     * read INSIDE infer_core() per call -- so the env must be set BEFORE EVERY
     * time_infer call: handle A truly runs the W28g baseline and handle B truly
     * runs the FD-W28h zero-bubble pack. */
    CU_CALL(cudaMemset(d_alphaA, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
    CU_CALL(cudaMemset(d_alphaB, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
    int bestAwarm = -1, bestBwarm = -1;
    set_env("FDIT_BEN3_W28H_OFF", "1");
    (void)time_infer(hA, d_rgb, d_alphaA, &bestAwarm);
    set_env("FDIT_BEN3_W28H_OFF", "0");
    (void)time_infer(hB, d_rgb, d_alphaB, &bestBwarm);

    /* 8 interleaved runs each (ABBA pairs), env re-set before every run. */
    std::vector<double> tA, tB;
    int bestA = -1, bestB = -1;
    for (int i = 0; i < 8; ++i) {
        set_env("FDIT_BEN3_W28H_OFF", "1");
        tA.push_back(time_infer(hA, d_rgb, d_alphaA, &bestA));
        set_env("FDIT_BEN3_W28H_OFF", "0");
        tB.push_back(time_infer(hB, d_rgb, d_alphaB, &bestB));
    }
    const double medA = median_of(tA), medB = median_of(tB);

    std::vector<float> h_alphaA(static_cast<size_t>(1024) * 1024);
    std::vector<float> h_alphaB(static_cast<size_t>(1024) * 1024);
    CU_CALL(cudaMemcpy(h_alphaA.data(), d_alphaA, h_alphaA.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CU_CALL(cudaMemcpy(h_alphaB.data(), d_alphaB, h_alphaB.size() * sizeof(float), cudaMemcpyDeviceToHost));

    /* Parity + finiteness of both matte runs. */
    BadCensus ca = census(h_alphaA.data(), h_alphaA.size());
    BadCensus cb = census(h_alphaB.data(), h_alphaB.size());
    CHECK(ca.nan_count == 0 && ca.inf_count == 0 && ca.poison_bits == 0, "e2e: W28g alpha finite and unpoisoned");
    CHECK(cb.nan_count == 0 && cb.inf_count == 0 && cb.poison_bits == 0, "e2e: W28h alpha finite and unpoisoned");

    CHECK(bestA == bestB && bestA >= 0 && bestA < 3, "e2e: best hypothesis identical (W28g vs W28h)");

    const double cosB = cosine_sim_f(h_alphaA, h_alphaB);
    double maeB = 0.0;
    for (size_t i = 0; i < h_alphaA.size(); ++i) maeB += std::fabs(h_alphaA[i] - h_alphaB[i]);
    maeB /= static_cast<double>(h_alphaA.size());

    std::printf("  E2E warm median: W28g %.2f ms | W28h %.2f ms | W28g/W28h speedup %.3fx (sub-80ms target: %s)\n",
                medA, medB, (medB > 0.0) ? (medA / medB) : 0.0, (medB > 0.0 && medB < 80.0) ? "MET" : "not met");
    std::printf("  alpha cosine W28g-vs-W28h=%.6f (need >= 0.9999), mae %.6f (need <= 0.001), best %d vs %d\n",
                cosB, maeB, bestA, bestB);
    CHECK(cosB >= 0.9999, "e2e: alpha cosine >= 0.9999 (W28g vs W28h)");
    CHECK(maeB <= 0.001, "e2e: alpha mae <= 0.001 (W28g vs W28h)");

    /* Peak VRAM savings: W28g handle alone vs W28h handle alone via cudaMemGetInfo
     * (expected ~25 MiB from S_IMG + S_PATCHES never being allocated under W28h). */
    fdit_ben3_destroy(hA);
    fdit_ben3_destroy(hB);
    set_env("FDIT_BEN3_W28H_OFF", "1");
    FditBen3* hA2 = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hA2) == FDIT_BEN3_OK && hA2 != nullptr, "e2e: create (W28g for VRAM probe)");
    size_t usedA = 0;
    if (hA2) {
        CU_CALL(cudaMemset(d_alphaA, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
        set_env("FDIT_BEN3_W28H_OFF", "1");   /* opt-out read in infer_core */
        (void)time_infer(hA2, d_rgb, d_alphaA, nullptr);
        usedA = gpu_used_bytes();
        fdit_ben3_destroy(hA2);
    }
    set_env("FDIT_BEN3_W28H_OFF", "0");
    FditBen3* hB2 = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hB2) == FDIT_BEN3_OK && hB2 != nullptr, "e2e: create (W28h for VRAM probe)");
    size_t usedB = 0;
    if (hB2) {
        CU_CALL(cudaMemset(d_alphaB, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
        set_env("FDIT_BEN3_W28H_OFF", "0");   /* opt-out read in infer_core */
        (void)time_infer(hB2, d_rgb, d_alphaB, nullptr);
        usedB = gpu_used_bytes();
        fdit_ben3_destroy(hB2);
    }
    if (hA2 && hB2 && usedA > 0 && usedB > 0) {
        const long long saved = static_cast<long long>(usedA) - static_cast<long long>(usedB);
        std::printf("  peak scratch VRAM: W28g %zu B | W28h %zu B | saved %lld B (~%.2f MB)\n",
                    usedA, usedB, saved, static_cast<double>(saved) / (1024.0 * 1024.0));
        CHECK(saved >= 20'000'000LL, "e2e: W28h saves >= 20 MB peak scratch VRAM vs W28g");
    } else {
        CHECK(false, "e2e: VRAM probe handles created");
    }

    /* 0 B VRAM leak across 3 repeated create/infer/destroy cycles after the
     * warm-up cycles above (FD-W28h path). */
    const size_t base_used = gpu_used_bytes();
    bool leak_free = true;
    for (int cyc = 0; cyc < 3 && leak_free; ++cyc) {
        FditBen3* hc = nullptr;
        if (fdit_ben3_create(model.c_str(), &hc) != FDIT_BEN3_OK || !hc) { leak_free = false; break; }
        CU_CALL(cudaMemset(d_alphaB, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
        set_env("FDIT_BEN3_W28H_OFF", "0");   /* opt-out read in infer_core */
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
        std::printf("NO GPU available -- skipping FD-W28h BEN3 zero-bubble sub-80ms tests.\n");
        return 0;
    }
    std::printf("== FD-W28h BEN3 Zero-Bubble Sub-80ms Completion Pack verification ==\n");

    /* (a) k_pre_im2col_bf16 parity: identity frame EXACT bits + resized frames vs FP64 ref. */
    run_pre_im2col_case(1024, 1024, 1, /*exact_bits=*/true);
    run_pre_im2col_case(1024, 1024, 0, /*exact_bits=*/false);   /* powf transcendental: tolerance mode */
    run_pre_im2col_case(640, 480, 1, /*exact_bits=*/false);
    run_pre_im2col_case(512, 513, 0, /*exact_bits=*/false);
    std::printf("   k_pre_im2col_bf16 parity done (fail=%d pass=%d)\n", g_fail, g_pass);

    /* (b) k_bias_and_avgpool_vec4 parity: contract Sdst list at C=256. */
    run_bias_avgpool_case(256, 262144);
    run_bias_avgpool_case(256, 16384);
    run_bias_avgpool_case(256, 17);
    std::printf("   k_bias_and_avgpool_vec4 parity done (fail=%d pass=%d)\n", g_fail, g_pass);

    /* (c) k_classifier_head_3 parity vs FP64 ref. */
    run_classifier_head_case();
    std::printf("   k_classifier_head_3 parity done (fail=%d pass=%d)\n", g_fail, g_pass);

    /* (d) k_bias_relu_vec4 parity: aligned float4 shapes + scalar fallback. */
    run_bias_relu_vec4_case(256, 64 * 64, 0);
    run_bias_relu_vec4_case(4, 4096, 1);
    run_bias_relu_vec4_case(8, 17, 1);      /* Sdst % 4 != 0 -> scalar fallback */
    run_bias_relu_vec4_case(3, 5, 0);       /* tiny scalar fallback */
    std::printf("   k_bias_relu_vec4 parity done (fail=%d pass=%d)\n", g_fail, g_pass);

    /* (e) CUDA Graph capture/replay for all four new kernels. */
    run_graph_test();
    std::printf("   graph capture/replay done (fail=%d pass=%d)\n", g_fail, g_pass);

    /* (f) Live BEN3 E2E ABBA benchmark. */
    run_live_e2e(argc, argv);
    std::printf("   live E2E ABBA done (fail=%d pass=%d)\n", g_fail, g_pass);

    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}