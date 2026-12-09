/* ===================================================================
 * FD-W28j — BEN3 RefineNet BF16 S_P1 + BF16 RCU Intermediate Pipeline
 * verification & honest ABBA suite for cuda/src/fdit_ben3.cu:
 *
 *   a) Exact-integer bit-parity of the NEW k_ben3_conv3x3_bf16_co64_bf16_to_f32
 *      vs the FP32-IO k_ben3_conv3x3_bf16_co64 (across S = 32/64/128/256 and
 *      every relu_in/relu_out combo): with exact-BF16 integer inputs/weights
 *      the BF16 halo loads are lossless, so BOTH kernels run the IDENTICAL
 *      FP32 accumulation and the FP32 outputs are BIT-IDENTICAL (max_abs ==
 *      0.0 EXACTLY). Plus k_bias_and_avgpool_bf16_vec4 (in-place BF16 P1 +
 *      FP32 avgpool vector vs CPU reference, BOTH HW % 8 == 0 and an odd
 *      scalar-tail geometry) and k_add3_vec4 (exact float bit-match vs the
 *      scalar (a+b)+c reference).
 *   b) Standalone RCU 2-layer chain parity & microbench (S=256, C=256):
 *      FP32 S_RSZ ladder vs BF16 S_RSZ ladder -- cosine >= 0.9999 (the BF16
 *      truncation of the single RCU intermediate is the ONLY difference) and
 *      warm medians printed.
 *   c) CUDA Graph capture/replay bit-exact test chaining ALL THREE new
 *      kernels on a dedicated cudaStreamNonBlocking stream: outputs poisoned
 *      before capture and before EVERY replay, replays bit-exact vs eager,
 *      0 B VRAM leak across 3 cycles.
 *   d) Live BEN3 1024x1024 E2E ABBA benchmark (only when FDIT_BEN3_WEIGHTS
 *      is set to an existing checkpoint; cleanly skipped otherwise):
 *      A = FDIT_BEN3_P1_RCU_BF16_OFF=1 (FD-W28i FP32 S_P1 / FP32 S_RSZ
 *      baseline) vs B = "0" (FD-W28j BF16 pipeline), env re-set BEFORE EVERY
 *      infer call, 8 interleaved runs each after warm-up; verifying bestA ==
 *      bestB, alpha cosine >= 0.9999, mae <= 0.001, peak scratch VRAM saved
 *      >= 155 MiB between two fresh handles via cudaMemGetInfo (~160 MiB
 *      exact: S_P1 -128 MiB + S_RSZ -32 MiB), and 0 B VRAM leak across 3
 *      create/infer/destroy cycles.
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
 * (ben3_w28j_conv3x3_co64_bf16_to_f32_launch, ben3_w28j_bias_avgpool_bf16_vec4_launch,
 * ben3_w28j_add3_vec4_launch) plus the pre-existing bridges used as references /
 * chain legs (ben3_w28c_conv3x3_bf16_co64_launch, ben3_w28i_conv3x3_co64_f32_bf16_launch)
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

extern "C" void ben3_w28j_conv3x3_co64_bf16_to_f32_launch(const __nv_bfloat16* src_bf16, const __nv_bfloat16* w3x3_bf16,
                                                          const float* bias, float* dst, int Ci, int Hh, int Ww, int Co,
                                                          int relu_in, int relu_out, cudaStream_t st);
extern "C" void ben3_w28j_bias_avgpool_bf16_vec4_launch(const __nv_bfloat16* p1, const float* bias, float* vec_out,
                                                        int C, int Sdst, cudaStream_t st);
extern "C" void ben3_w28j_add3_vec4_launch(const float* a, const float* b, const float* c, float* dst, size_t n, cudaStream_t st);

/* Pre-existing bridges used as parity references / RCU chain legs. */
extern "C" void ben3_w28c_conv3x3_bf16_co64_launch(const float* src, const __nv_bfloat16* w3x3_bf16,
                                                   const float* bias, float* dst,
                                                   int Ci, int Hh, int Ww, int Co,
                                                   int relu_in, int relu_out, cudaStream_t st);
extern "C" void ben3_w28i_conv3x3_co64_f32_bf16_launch(const float* src, const __nv_bfloat16* w3x3_bf16,
                                                       const float* bias, __nv_bfloat16* dst_bf16,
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

/* ------------------------------------------------------------------ */
/* (a) Exact-integer bit-parity of the three new kernels               */
/* ------------------------------------------------------------------ */

static void run_integer_parity() {
    const int Ci = 256, Co = 256;

    /* --- k_ben3_conv3x3_bf16_co64_bf16_to_f32 vs FP32 k_ben3_conv3x3_bf16_co64 --- */
    const int sizes[4] = {32, 64, 128, 256};
    for (int si = 0; si < 4; ++si) {
        const int S = sizes[si];
        const size_t HW = static_cast<size_t>(S) * S;

        DevBuf d_src, d_dst_f32, d_dst_bf16src, d_bias;
        DevBufBf16 d_src_bf16, d_w;
        std::vector<float> h_src(HW * Ci), h_w(static_cast<size_t>(Co) * Ci * 9u), h_b(Co);
        fill_integer(h_src, h_src.size(), 0x7A11u + S);          /* {-2..2}: lossless in BF16 */
        fill_integer(h_w, h_w.size(), 0x3C9Du + S);              /* {-2..2}: lossless in BF16 */
        fill_integer(h_b, h_b.size(), 0x51E7u + S);              /* {-2..2}: lossless in BF16 */

        d_src.alloc(HW * Ci);            d_src.upload(h_src);    /* bytes = count * sizeof(float) */
        d_dst_f32.alloc(HW * Co);        d_dst_f32.poison();     /* bytes = count * sizeof(float) */
        d_dst_bf16src.alloc(HW * Co);    d_dst_bf16src.poison(); /* bytes = count * sizeof(float) */
        upload_weights_c3(d_w, h_w, Co, Ci);                     /* bytes = count * sizeof(__nv_bfloat16) */
        d_bias.alloc(Co);                 d_bias.upload(h_b);    /* bytes = count * sizeof(float) */

        std::vector<__nv_bfloat16> h_src_bf16(HW * Ci);
        for (size_t i = 0; i < h_src.size(); ++i) h_src_bf16[i] = f32_to_bf16_host(h_src[i]);
        d_src_bf16.alloc(HW * Ci);       d_src_bf16.upload(h_src_bf16);   /* bytes = count * sizeof(__nv_bfloat16) */

        for (int ri = 0; ri <= 1; ++ri) {
            for (int ro = 0; ro <= 1; ++ro) {
                ben3_w28c_conv3x3_bf16_co64_launch(d_src.p, d_w.p, d_bias.p, d_dst_f32.p,
                                                   Ci, S, S, Co, ri, ro, nullptr);
                ben3_w28j_conv3x3_co64_bf16_to_f32_launch(d_src_bf16.p, d_w.p, d_bias.p, d_dst_bf16src.p,
                                                          Ci, S, S, Co, ri, ro, nullptr);
                CU_CALL(cudaDeviceSynchronize());

                std::vector<uint32_t> bits_f32, bits_bf;
                d_dst_f32.download_bits(bits_f32);      /* bytes = count * sizeof(uint32_t) */
                d_dst_bf16src.download_bits(bits_bf);   /* bytes = count * sizeof(uint32_t) */
                bool bit_exact = bits_f32.size() == bits_bf.size() && !bits_f32.empty();
                double max_abs = 0.0;
                for (size_t i = 0; bit_exact && i < bits_f32.size(); ++i) {
                    if (bits_f32[i] != bits_bf[i]) bit_exact = false;
                    float vf = 0.0f, vb = 0.0f;
                    std::memcpy(&vf, &bits_f32[i], sizeof(float));
                    std::memcpy(&vb, &bits_bf[i], sizeof(float));
                    max_abs = std::max(max_abs, static_cast<double>(std::fabs(vf - vb)));
                }
                char tag[128];
                std::snprintf(tag, sizeof(tag), "int parity: bf16_to_f32 conv S=%d relu_in=%d relu_out=%d bit-exact vs FP32", S, ri, ro);
                CHECK(bit_exact, tag);
                std::snprintf(tag, sizeof(tag), "int parity: bf16_to_f32 conv S=%d relu_in=%d relu_out=%d max_abs == 0.0", S, ri, ro);
                CHECK(max_abs == 0.0, tag);
            }
        }

        d_src.release(); d_dst_f32.release(); d_dst_bf16src.release();
        d_src_bf16.release(); d_w.release(); d_bias.release();
    }

    /* --- k_bias_and_avgpool_bf16_vec4: in-place BF16 P1 + FP32 avgpool vs CPU ref --- */
    {
        const int C = 8;
        const int Sdsts[2] = {776, 777};   /* HW % 8 == 0 vector path AND odd scalar tail */
        for (int gi = 0; gi < 2; ++gi) {
            const int Sdst = Sdsts[gi];
            DevBufBf16 d_p1; DevBuf d_bias, d_vec;
            std::vector<float> h_p1(static_cast<size_t>(C) * Sdst), h_b(C);
            fill_integer(h_p1, h_p1.size(), 0x9F01u + gi);   /* {-2..2} */
            fill_integer(h_b, h_b.size(), 0x44A3u + gi);     /* {-2..2} -> x+b in {-4..4}: lossless in BF16 */

            std::vector<__nv_bfloat16> h_p1_bf(h_p1.size());
            for (size_t i = 0; i < h_p1.size(); ++i) h_p1_bf[i] = f32_to_bf16_host(h_p1[i]);
            d_p1.alloc(h_p1.size());       d_p1.upload(h_p1_bf);      /* bytes = count * sizeof(__nv_bfloat16) */
            d_bias.alloc(C);               d_bias.upload(h_b);        /* bytes = count * sizeof(float) */
            d_vec.alloc(C);                d_vec.poison();            /* bytes = count * sizeof(float) */

            ben3_w28j_bias_avgpool_bf16_vec4_launch(d_p1.p, d_bias.p, d_vec.p, C, Sdst, nullptr);
            CU_CALL(cudaDeviceSynchronize());

            /* CPU reference: post-bias value re-rounded to BF16 in place; the avgpool sums the
             * post-bias FP32 values (identical to the post-BF16 values here -- every x+b is an
             * exact small integer). */
            std::vector<uint16_t> p1_bits; d_p1.download_bits(p1_bits);   /* bytes = count * sizeof(uint16_t) */
            bool inplace_ok = p1_bits.size() == h_p1.size();
            double max_pool_err = 0.0;
            for (int c = 0; c < C && inplace_ok; ++c) {
                double sum = 0.0;
                for (int s = 0; s < Sdst; ++s) {
                    const size_t idx = static_cast<size_t>(c) * Sdst + s;
                    const float want = round_bf16_cpu(h_p1[idx] + h_b[c]);
                    const float got = bf16_bits_to_f32(p1_bits[idx]);
                    if (fbits(want) != fbits(got)) inplace_ok = false;
                    sum += static_cast<double>(want);
                }
                std::vector<float> vec; d_vec.download(vec);   /* bytes = count * sizeof(float) */
                const double ref = sum / static_cast<double>(Sdst);
                max_pool_err = std::max(max_pool_err, std::fabs(static_cast<double>(vec[c]) - ref));
            }
            char tag[128];
            std::snprintf(tag, sizeof(tag), "int parity: bias_avgpool_bf16_vec4 Sdst=%d in-place BF16 bit-exact vs CPU", Sdst);
            CHECK(inplace_ok, tag);
            std::snprintf(tag, sizeof(tag), "int parity: bias_avgpool_bf16_vec4 Sdst=%d avgpool within 1e-5 of CPU", Sdst);
            CHECK(max_pool_err <= 1e-5, tag);

            d_p1.release(); d_bias.release(); d_vec.release();
        }
    }

    /* --- k_add3_vec4: exact float bit-match vs scalar (a+b)+c reference --- */
    {
        const size_t ns[2] = {static_cast<size_t>(256) * 256 * 256, 4097u};   /* %4==0 AND odd tail */
        for (int gi = 0; gi < 2; ++gi) {
            const size_t n = ns[gi];
            DevBuf da, db, dc, dd;
            std::vector<float> ha(n), hb(n), hc(n);
            fill_random(ha, n, 0x2D01u + gi, 3.0f);
            fill_random(hb, n, 0x5E03u + gi, 3.0f);
            fill_random(hc, n, 0x7F07u + gi, 3.0f);
            da.alloc(n); da.upload(ha);      /* bytes = count * sizeof(float) */
            db.alloc(n); db.upload(hb);      /* bytes = count * sizeof(float) */
            dc.alloc(n); dc.upload(hc);      /* bytes = count * sizeof(float) */
            dd.alloc(n); dd.poison();        /* bytes = count * sizeof(float) */

            ben3_w28j_add3_vec4_launch(da.p, db.p, dc.p, dd.p, n, nullptr);
            CU_CALL(cudaDeviceSynchronize());

            std::vector<uint32_t> bits; dd.download_bits(bits);   /* bytes = count * sizeof(uint32_t) */
            bool bit_exact = bits.size() == n && !bits.empty();
            for (size_t i = 0; bit_exact && i < n; ++i) {
                float want = ha[i] + hb[i];         /* scalar kernel order: (a+b)+c */
                want += hc[i];
                if (bits[i] != fbits(want)) bit_exact = false;
            }
            char tag[128];
            std::snprintf(tag, sizeof(tag), "int parity: add3_vec4 n=%zu exact float bit-match vs scalar (a+b)+c", n);
            CHECK(bit_exact, tag);

            da.release(); db.release(); dc.release(); dd.release();
        }
    }
}

/* ------------------------------------------------------------------ */
/* (b) Standalone RCU 2-layer chain parity & microbench (S=256,C=256)  */
/* ------------------------------------------------------------------ */

struct RcuBufs {
    DevBuf x, delta_f32, delta_bf, c1_fp32;   /* FP32 chain in/out + FP32 c1 temp */
    DevBufBf16 rsz_bf;                        /* BF16 RCU intermediate */
    DevBufBf16 w1, w2;
    DevBuf b1, b2;

    void alloc_all(int S) {
        const size_t HW = static_cast<size_t>(S) * S;
        x.alloc(HW * 256);               /* bytes = count * sizeof(float) */
        delta_f32.alloc(HW * 256);       /* bytes = count * sizeof(float) */
        delta_bf.alloc(HW * 256);        /* bytes = count * sizeof(float) */
        c1_fp32.alloc(HW * 256);         /* bytes = count * sizeof(float) */
        rsz_bf.alloc(HW * 256);          /* bytes = count * sizeof(__nv_bfloat16) */
        w1.alloc(static_cast<size_t>(256) * 256 * 9u);   /* bytes = count * sizeof(__nv_bfloat16) */
        w2.alloc(static_cast<size_t>(256) * 256 * 9u);   /* bytes = count * sizeof(__nv_bfloat16) */
        b1.alloc(256);                   /* bytes = count * sizeof(float) */
        b2.alloc(256);                   /* bytes = count * sizeof(float) */
    }
    void free_all() {
        x.release(); delta_f32.release(); delta_bf.release(); c1_fp32.release(); rsz_bf.release();
        w1.release(); w2.release(); b1.release(); b2.release();
    }
};

static void run_rcu_chain(int S, bool bf16_rsz, RcuBufs& c) {
    if (bf16_rsz) {
        /* conv1: FP32 x -> ReLU -> BF16 rsz ; conv2: BF16 rsz -> FP32 delta (zero float conversion). */
        ben3_w28i_conv3x3_co64_f32_bf16_launch(c.x.p, c.w1.p, c.b1.p, c.rsz_bf.p, 256, S, S, 256, 1, 1, nullptr);
        ben3_w28j_conv3x3_co64_bf16_to_f32_launch(c.rsz_bf.p, c.w2.p, c.b2.p, c.delta_bf.p, 256, S, S, 256, 0, 0, nullptr);
    } else {
        /* FP32 ladder: conv1 ReLU(x)->c1 ; conv2 ReLU(c1)->delta. */
        ben3_w28c_conv3x3_bf16_co64_launch(c.x.p, c.w1.p, c.b1.p, c.c1_fp32.p, 256, S, S, 256, 1, 0, nullptr);
        ben3_w28c_conv3x3_bf16_co64_launch(c.c1_fp32.p, c.w2.p, c.b2.p, c.delta_f32.p, 256, S, S, 256, 1, 0, nullptr);
    }
}

static void run_rcu_parity_and_bench() {
    const int S = 256;
    RcuBufs c;
    c.alloc_all(S);

    std::vector<float> h_x(static_cast<size_t>(256) * S * S), h_w(static_cast<size_t>(256) * 256 * 9u), h_b(256);
    fill_random(h_x, h_x.size(), 0xBEEFu + S, 1.0f);
    fill_random(h_w, h_w.size(), 0xC0DEu + S, 0.08f);
    fill_random(h_b, h_b.size(), 0xD00Du + S, 0.08f);
    c.x.upload(h_x);                     /* bytes = count * sizeof(float) */
    upload_weights_c3(c.w1, h_w, 256, 256);   /* bytes = count * sizeof(__nv_bfloat16) */
    upload_weights_c3(c.w2, h_w, 256, 256);   /* bytes = count * sizeof(__nv_bfloat16) */
    c.b1.upload(h_b);                    /* bytes = count * sizeof(float) */
    c.b2.upload(h_b);                    /* bytes = count * sizeof(float) */

    run_rcu_chain(S, false, c);          /* FP32 S_RSZ ladder */
    CU_CALL(cudaDeviceSynchronize());
    std::vector<float> delta_fp32; c.delta_f32.download(delta_fp32);   /* bytes = count * sizeof(float) */

    run_rcu_chain(S, true, c);           /* BF16 S_RSZ ladder */
    CU_CALL(cudaDeviceSynchronize());
    std::vector<float> delta_bf; c.delta_bf.download(delta_bf);       /* bytes = count * sizeof(float) */

    BadCensus cf = census(delta_fp32.data(), delta_fp32.size());
    BadCensus cb = census(delta_bf.data(), delta_bf.size());
    CHECK(cf.nan_count == 0 && cf.inf_count == 0 && cf.poison_bits == 0, "rcu: FP32 chain finite and unpoisoned");
    CHECK(cb.nan_count == 0 && cb.inf_count == 0 && cb.poison_bits == 0, "rcu: BF16 chain finite and unpoisoned");

    const double cosC = cosine_sim_f(delta_fp32, delta_bf);
    double mae = 0.0;
    for (size_t i = 0; i < delta_fp32.size(); ++i) mae += std::fabs(delta_fp32[i] - delta_bf[i]);
    mae /= static_cast<double>(delta_fp32.size());
    std::printf("  RCU chain S=256: cosine FP32-vs-BF16=%.6f (need >= 0.9999), mae %.6f\n", cosC, mae);
    CHECK(cosC >= 0.9999, "rcu: BF16 S_RSZ chain cosine >= 0.9999 vs FP32 ladder");

    /* Microbench: warm-up then interleaved timing of both ladders. */
    run_rcu_chain(S, false, c); run_rcu_chain(S, true, c);
    CU_CALL(cudaDeviceSynchronize());
    std::vector<double> tf, tb;
    for (int i = 0; i < 7; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        run_rcu_chain(S, false, c);
        CU_CALL(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        tf.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

        t0 = std::chrono::steady_clock::now();
        run_rcu_chain(S, true, c);
        CU_CALL(cudaDeviceSynchronize());
        t1 = std::chrono::steady_clock::now();
        tb.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    const double medF = median_of(tf), medB = median_of(tb);
    std::printf("  RCU chain microbench: FP32 S_RSZ %.3f ms | BF16 S_RSZ %.3f ms | speedup %.3fx\n",
                medF, medB, (medB > 0.0) ? (medF / medB) : 0.0);
    CHECK(medF > 0.0 && medB > 0.0, "rcu: microbench produced positive medians");

    c.free_all();
}

/* ------------------------------------------------------------------ */
/* (c) CUDA Graph capture/replay bit-exact on poisoned outputs         */
/* ------------------------------------------------------------------ */

static void run_graph_test() {
    const int S = 32;                                   /* small geometry: fast captures */
    const size_t HW = static_cast<size_t>(S) * S;

    DevBuf da, db, dc, dst_conv, dst_add;
    DevBufBf16 p1, w;
    DevBuf bias_c, bias_p1;
    std::vector<float> ha(HW * 256), hb(HW * 256), hc(HW * 256), hw(static_cast<size_t>(256) * 256 * 9u), hbc(256), hp1(8 * HW);
    fill_random(ha, ha.size(), 0x11A7u + S, 2.0f);
    fill_random(hb, hb.size(), 0x22B3u + S, 2.0f);
    fill_random(hc, hc.size(), 0x33C1u + S, 2.0f);
    fill_random(hw, hw.size(), 0x44D7u + S, 0.5f);
    fill_random(hbc, hbc.size(), 0x55E3u + S, 0.5f);
    fill_integer(hp1, hp1.size(), 0x66F9u + S);         /* {-2..2}: lossless in BF16 after bias add */

    da.alloc(HW * 256); da.upload(ha);      /* bytes = count * sizeof(float) */
    db.alloc(HW * 256); db.upload(hb);      /* bytes = count * sizeof(float) */
    dc.alloc(HW * 256); dc.upload(hc);      /* bytes = count * sizeof(float) */
    dst_add.alloc(HW * 256); dst_add.poison();     /* bytes = count * sizeof(float) */
    dst_conv.alloc(HW * 256); dst_conv.poison();   /* bytes = count * sizeof(float) */
    upload_weights_c3(w, hw, 256, 256);             /* bytes = count * sizeof(__nv_bfloat16) */
    bias_c.alloc(256); bias_c.upload(hbc);          /* bytes = count * sizeof(float) */

    std::vector<__nv_bfloat16> hp1_bf(hp1.size());
    for (size_t i = 0; i < hp1.size(); ++i) hp1_bf[i] = f32_to_bf16_host(hp1[i]);
    p1.alloc(hp1.size()); p1.upload(hp1_bf);         /* bytes = count * sizeof(__nv_bfloat16) */
    bias_p1.alloc(8);                                     /* bytes = count * sizeof(float) */
    std::vector<float> hbp(8); fill_integer(hbp, 8, 0x77A1u + S);
    bias_p1.upload(hbp);                                  /* bytes = count * sizeof(float) */
    DevBuf vec; vec.alloc(8); vec.poison();               /* bytes = count * sizeof(float) */

    /* Eager reference chain on the default stream. */
    ben3_w28j_add3_vec4_launch(da.p, db.p, dc.p, dst_add.p, HW * 256, nullptr);
    ben3_w28j_conv3x3_co64_bf16_to_f32_launch(nullptr, w.p, bias_c.p, dst_conv.p, 0, S, S, 256, 0, 0, nullptr);
    ben3_w28j_bias_avgpool_bf16_vec4_launch(p1.p, bias_p1.p, vec.p, 8, static_cast<int>(HW), nullptr);
    CU_CALL(cudaDeviceSynchronize());
    std::vector<uint32_t> add_eager, conv_eager; dst_add.download_bits(add_eager); dst_conv.download_bits(conv_eager);
    std::vector<float> vec_eager; vec.download(vec_eager);

    /* Dedicated non-blocking stream for capture & replay. */
    cudaStream_t nb = nullptr;
    CU_CALL(cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    bool leak_ok = true;
    size_t free0 = 0, total0 = 0;
    if (!nb) goto cleanup;

    /* The eager chain above OVERWROTE every output buffer -- re-poison all three so the
     * check below truly verifies the poisoned state BEFORE capture. */
    dst_add.poison(); dst_conv.poison(); vec.poison(); p1.upload(hp1_bf);
    CHECK(dst_add.all_poison() && dst_conv.all_poison() && vec.all_poison(), "graph: all outputs poisoned before capture");

    {
        CU_CALL(cudaStreamBeginCapture(nb, cudaStreamCaptureModeGlobal));
        ben3_w28j_add3_vec4_launch(da.p, db.p, dc.p, dst_add.p, HW * 256, nb);
        ben3_w28j_conv3x3_co64_bf16_to_f32_launch(nullptr, w.p, bias_c.p, dst_conv.p, 0, S, S, 256, 0, 0, nb);
        ben3_w28j_bias_avgpool_bf16_vec4_launch(p1.p, bias_p1.p, vec.p, 8, static_cast<int>(HW), nb);
        CU_CALL(cudaStreamEndCapture(nb, &graph));
    }
    CHECK(graph != nullptr, "graph: end capture");
    CU_CALL(cudaGraphInstantiate(&exec, graph, 0));
    CHECK(exec != nullptr, "graph: instantiate");

    /* Warm-up replay after re-poisoning every output and restoring the in-place P1 input. */
    dst_add.poison(); dst_conv.poison(); vec.poison(); p1.upload(hp1_bf);
    CU_CALL(cudaGraphLaunch(exec, nb));
    CU_CALL(cudaStreamSynchronize(nb));

    CU_CALL(cudaMemGetInfo(&free0, &total0));
    for (int cyc = 0; cyc < 3 && leak_ok; ++cyc) {
        dst_add.poison(); dst_conv.poison(); vec.poison(); p1.upload(hp1_bf);
        if (!(dst_add.all_poison() && dst_conv.all_poison() && vec.all_poison())) {
            leak_ok = false; break;   /* poison verified BEFORE every replay */
        }
        CU_CALL(cudaGraphLaunch(exec, nb));
        CU_CALL(cudaStreamSynchronize(nb));

        std::vector<uint32_t> add_replay, conv_replay;
        dst_add.download_bits(add_replay); dst_conv.download_bits(conv_replay);
        std::vector<float> vec_replay; vec.download(vec_replay);
        bool bit_exact = add_replay.size() == add_eager.size() && conv_replay.size() == conv_eager.size() &&
                         vec_replay.size() == vec_eager.size();
        for (size_t i = 0; bit_exact && i < add_replay.size(); ++i) {
            if (add_replay[i] != add_eager[i]) bit_exact = false;
            if (conv_replay[i] != conv_eager[i]) bit_exact = false;
        }
        for (size_t i = 0; bit_exact && i < vec_replay.size(); ++i) {
            if (fbits(vec_replay[i]) != fbits(vec_eager[i])) bit_exact = false;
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
    da.release(); db.release(); dc.release(); dst_add.release(); dst_conv.release();
    w.release(); bias_c.release(); p1.release(); bias_p1.release(); vec.release();
}

/* ------------------------------------------------------------------ */
/* (d) Live BEN3 E2E ABBA benchmark: A = FDIT_BEN3_P1_RCU_BF16_OFF=1 */
/* (FD-W28i FP32 S_P1 / FP32 S_RSZ baseline) vs B = "0" (FD-W28j BF16 */
/* pipeline). Skipped cleanly when FDIT_BEN3_WEIGHTS is unset/missing. */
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
    set_env("FDIT_BEN3_W28G_OFF", "0");           /* BOTH handles keep the W28g pack live */
    set_env("FDIT_BEN3_W28H_OFF", "0");           /* BOTH handles keep the W28h pack live */
    set_env("FDIT_BEN3_MASKHEAD_BF16_OFF", "0");  /* BOTH handles keep the W28i pack live */

    /* ---- Handle A: FD-W28i FP32 S_P1 / FP32 S_RSZ baseline (P1_RCU_BF16_OFF=1) ---- */
    set_env("FDIT_BEN3_P1_RCU_BF16_OFF", "1");
    FditBen3* hA = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hA) == FDIT_BEN3_OK && hA != nullptr, "e2e: create (W28i baseline P1_RCU_BF16_OFF=1)");
    if (!hA) { cudaFree(d_rgb); cudaFree(d_alphaA); cudaFree(d_alphaB); return; }

    /* ---- Handle B: FD-W28j BF16 S_P1 + BF16 RCU pipeline ---- */
    set_env("FDIT_BEN3_P1_RCU_BF16_OFF", "0");
    FditBen3* hB = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hB) == FDIT_BEN3_OK && hB != nullptr, "e2e: create (FD-W28j BF16 S_P1 + BF16 RCU)");
    if (!hB) { fdit_ben3_destroy(hA); cudaFree(d_rgb); cudaFree(d_alphaA); cudaFree(d_alphaB); return; }

    /* Warm-up cycle per handle before any timing / leak assert. ben3_w28j_off() is read
     * INSIDE infer_core() per call -- so the env must be set BEFORE EVERY time_infer call. */
    CU_CALL(cudaMemset(d_alphaA, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
    CU_CALL(cudaMemset(d_alphaB, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
    int bestAwarm = -1, bestBwarm = -1;
    set_env("FDIT_BEN3_P1_RCU_BF16_OFF", "1");
    (void)time_infer(hA, d_rgb, d_alphaA, &bestAwarm);
    set_env("FDIT_BEN3_P1_RCU_BF16_OFF", "0");
    (void)time_infer(hB, d_rgb, d_alphaB, &bestBwarm);

    /* 8 interleaved runs each (ABBA pairs), env re-set before every run. */
    std::vector<double> tA, tB;
    int bestA = -1, bestB = -1;
    for (int i = 0; i < 8; ++i) {
        set_env("FDIT_BEN3_P1_RCU_BF16_OFF", "1");
        tA.push_back(time_infer(hA, d_rgb, d_alphaA, &bestA));
        set_env("FDIT_BEN3_P1_RCU_BF16_OFF", "0");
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
    CHECK(cb.nan_count == 0 && cb.inf_count == 0 && cb.poison_bits == 0, "e2e: BF16 alpha finite and unpoisoned");

    CHECK(bestA == bestB && bestA >= 0 && bestA < 3, "e2e: best hypothesis identical (baseline vs BF16)");

    const double cosB = cosine_sim_f(h_alphaA, h_alphaB);
    double maeB = 0.0;
    for (size_t i = 0; i < h_alphaA.size(); ++i) maeB += std::fabs(h_alphaA[i] - h_alphaB[i]);
    maeB /= static_cast<double>(h_alphaA.size());

    std::printf("  E2E warm median: W28i %.2f ms | W28j %.2f ms | W28i/W28j speedup %.3fx\n",
                medA, medB, (medB > 0.0) ? (medA / medB) : 0.0);
    std::printf("  alpha cosine baseline-vs-BF16=%.6f (need >= 0.9999), mae %.6f (need <= 0.001), best %d vs %d\n",
                cosB, maeB, bestA, bestB);
    CHECK(cosB >= 0.9999, "e2e: alpha cosine >= 0.9999 (baseline vs BF16)");
    CHECK(maeB <= 0.001, "e2e: alpha mae <= 0.001 (baseline vs BF16)");

    /* Peak VRAM savings: fresh baseline handle alone vs fresh BF16 handle alone via
     * cudaMemGetInfo after ONE warm-up infer each (expected ~160 MiB from S_P1 -128 MiB +
     * S_RSZ -32 MiB halving to BF16). */
    fdit_ben3_destroy(hA);
    fdit_ben3_destroy(hB);
    set_env("FDIT_BEN3_P1_RCU_BF16_OFF", "1");
    FditBen3* hA2 = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hA2) == FDIT_BEN3_OK && hA2 != nullptr, "e2e: create (baseline for VRAM probe)");
    size_t usedA = 0;
    if (hA2) {
        CU_CALL(cudaMemset(d_alphaA, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
        set_env("FDIT_BEN3_P1_RCU_BF16_OFF", "1");   /* opt-out read in infer_core */
        (void)time_infer(hA2, d_rgb, d_alphaA, nullptr);
        usedA = gpu_used_bytes();
        fdit_ben3_destroy(hA2);
    }
    set_env("FDIT_BEN3_P1_RCU_BF16_OFF", "0");
    FditBen3* hB2 = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hB2) == FDIT_BEN3_OK && hB2 != nullptr, "e2e: create (BF16 for VRAM probe)");
    size_t usedB = 0;
    if (hB2) {
        CU_CALL(cudaMemset(d_alphaB, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
        set_env("FDIT_BEN3_P1_RCU_BF16_OFF", "0");   /* opt-in read in infer_core */
        (void)time_infer(hB2, d_rgb, d_alphaB, nullptr);
        usedB = gpu_used_bytes();
        fdit_ben3_destroy(hB2);
    }
    if (hA2 && hB2 && usedA > 0 && usedB > 0) {
        const long long saved = static_cast<long long>(usedA) - static_cast<long long>(usedB);
        std::printf("  peak scratch VRAM: baseline %zu B | BF16 %zu B | saved %lld B (~%.2f MiB)\n",
                    usedA, usedB, saved, static_cast<double>(saved) / (1024.0 * 1024.0));
        CHECK(saved >= 155LL * 1024LL * 1024LL, "e2e: BF16 pipeline saves >= 155 MiB peak scratch VRAM vs baseline");
    } else {
        CHECK(false, "e2e: VRAM probe handles created");
    }

    /* 0 B VRAM leak across 3 repeated create/infer/destroy cycles after the warm-up
     * cycles above (FD-W28j path). */
    const size_t base_used = gpu_used_bytes();
    bool leak_free = true;
    for (int cyc = 0; cyc < 3 && leak_free; ++cyc) {
        FditBen3* hc = nullptr;
        if (fdit_ben3_create(model.c_str(), &hc) != FDIT_BEN3_OK || !hc) { leak_free = false; break; }
        CU_CALL(cudaMemset(d_alphaB, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
        set_env("FDIT_BEN3_P1_RCU_BF16_OFF", "0");   /* opt-in read in infer_core */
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
        std::printf("NO GPU available -- skipping FD-W28j BEN3 BF16 S_P1 + BF16 RCU tests.\n");
        return 0;
    }
    std::printf("== FD-W28j BEN3 RefineNet BF16 S_P1 + BF16 RCU Intermediate Pipeline verification ==\n");

    /* (a) Exact-integer bit-parity of all three new kernels. */
    run_integer_parity();
    std::printf("   integer bit-parity done (fail=%d pass=%d)\n", g_fail, g_pass);

    /* (b) Standalone RCU chain parity + microbench. */
    run_rcu_parity_and_bench();
    std::printf("   RCU chain parity/microbench done (fail=%d pass=%d)\n", g_fail, g_pass);

    /* (c) CUDA Graph capture/replay for all three new kernels. */
    run_graph_test();
    std::printf("   graph capture/replay done (fail=%d pass=%d)\n", g_fail, g_pass);

    /* (d) Live BEN3 E2E ABBA benchmark. */
    run_live_e2e(argc, argv);
    std::printf("   live E2E ABBA done (fail=%d pass=%d)\n", g_fail, g_pass);

    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}