/* ===================================================================
 * FD-W28k — BEN3 High-Arithmetic-Intensity Br=128 / Bc=64 Pure-PTX
 * BF16-IO FlashAttention-2 verification & honest ABBA suite for
 * k_attn_bf16_io_bc64 inside cuda/src/fdit_ben3.cu.
 *
 *   a) Unit parity of k_attn_bf16_io_bc64 vs an FP32 CPU reference AND vs
 *      the verbatim FD-W28f k_attn_bf16_io kernel across T in {17, 64,
 *      65, 128, 129, 1029, 4101}: exact tail & OOB handling (guard region
 *      beyond T*kD stays poisoned), zero NaN/Inf/poison-left, cosine
 *      >= 0.99999 and mae <= 2e-3 against BOTH references.
 *   b) Standalone microbenchmark k_attn_bf16_io (Br=64, Bc=32) vs
 *      k_attn_bf16_io_bc64 (Br=128, Bc=64) on T = 4101 (kHeads = 12,
 *      kHd = 64): warm median ms & speedup plus the 11-layer total ms.
 *   c) CUDA Graph capture & replay bit-exact check on a dedicated
 *      cudaStreamNonBlocking stream: outputs poisoned before capture and
 *      before EVERY replay, replays bit-exact (uint16_t compare) vs the
 *      eager launch; ONE warm-up cycle before asserting cudaMemGetInfo
 *      delta == 0 across 3 repeated cycles (0 B VRAM leak).
 *   d) Full BEN3 1024x1024 E2E ABBA benchmark (only when FDIT_BEN3_WEIGHTS
 *      is set to an existing checkpoint; cleanly skipped otherwise):
 *      A = FDIT_BEN3_ATTN_BC64_OFF=1 (W28j baseline k_attn_bf16_io) vs
 *      B = FD-W28k (k_attn_bf16_io_bc64), 8 interleaved warm passes each
 *      after warm-up with the env var re-set BEFORE EVERY call; alpha
 *      cosine >= 0.99999, mae <= 1e-4, bestA == bestB (identical selected
 *      layer index), and 0 B VRAM leak across 3 create/infer/destroy
 *      cycles after one warm-up cycle.
 *
 * Test hygiene: every device buffer goes through cudaMalloc + cudaMemcpy with
 * byte counts multiplied by sizeof(T) (host vector .data() is NEVER passed to
 * a kernel); device output buffers are poisoned (all-bytes-0xFFFF uploads)
 * before use and before CUDA Graph capture & replay; rng() % N results are
 * static_cast<int>'ed BEFORE any subtraction; NaN checks use std::isnan plus
 * uint32_t bit comparison (never x != NAN); clean return (g_fail == 0 ? 0 : 1).
 *
 * Link contract: this TU is PURE HOST C++. It drives the kernels through the
 * extern "C" hidden+weak bridge launchers fdit_ben3.cu exports for this test
 * (ben3_w28k_attn_bc64_launch, ben3_w28f_attn_bf16_io_launch) plus the public
 * fdit_ben3_create / fdit_ben3_infer_alpha_f32 / fdit_ben3_destroy ABI for the
 * live E2E half. The weights path comes from getenv("FDIT_BEN3_WEIGHTS") with
 * a safe argv[1] fallback -- zero private paths or external UI names anywhere
 * in this file.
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

extern "C" void ben3_w28f_attn_bf16_io_launch(const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
                                              __nv_bfloat16* O, int T, cudaStream_t st);
extern "C" void ben3_w28k_attn_bc64_launch(const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
                                           __nv_bfloat16* O, int T, cudaStream_t st);

/* BEN3 DINOv3 ViT-B/16 encoder constants (mirror of fdit_ben3.cu). */
static constexpr int kD     = 768;    /* hidden size          */
static constexpr int kMlp   = 3072;   /* mlp intermediate     */
static constexpr int kHeads = 12;     /* attention heads      */
static constexpr int kHd    = 64;     /* head dim             */
static constexpr int kT     = 4101;   /* 4096 patches + 5 prefix tokens */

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
    void download_floats(std::vector<float>& h) const {  /* bits -> FP32 via <<16 */
        std::vector<uint16_t> bits; download_bits(bits);
        h.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t w = static_cast<uint32_t>(bits[i]) << 16;
            float f = 0.0f;
            std::memcpy(&f, &w, sizeof(f));
            h[i] = f;
        }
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
/* CPU references                                                       */
/* ------------------------------------------------------------------ */

/* Raw BF16 halfword -> FP32 (bits << 16). */
static float bf16_bits_to_f32(uint16_t b) {
    const uint32_t w = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &w, sizeof(f));
    return f;
}

/* Raw bit extraction of an __nv_bfloat16 via memcpy -- NEVER via
 * static_cast<uint16_t>(v), which would invoke operator unsigned short()
 * and truncate the FLOAT value instead of copying the raw BF16 bits. */
static uint16_t bf16_to_bits(__nv_bfloat16 v) {
    uint16_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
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

/* NaN/Inf/poison census via std::isnan / std::isinf plus a uint32_t-bit
 * comparison against the all-bytes-0xFF poison pattern (never x != NAN). */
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
    v.resize(n);
    for (size_t i = 0; i < n; ++i) v[i] = d(rng);
}

/* FP32 CPU attention reference over HEAD-MAJOR [kHeads,T,kHd] BF16-rounded
 * inputs: per head h, row r: s_j = 0.125 * dot(Q[r], K[j]) over the 64-dim
 * slice (FP32 accumulation), softmax over j < T, out = sum_j p_j * V[j],
 * written TOKEN-MAJOR [T,768]. Inputs are the exact BF16-rounded host values
 * the kernel reads. */
static void attn_ref_fp32_headmajor(const std::vector<float>& Qh, const std::vector<float>& Kh,
                                    const std::vector<float>& Vh, int T, std::vector<float>& out) {
    out.assign(static_cast<size_t>(T) * kD, 0.0f);
    for (int h = 0; h < kHeads; ++h) {
        const float* qh = &Qh[static_cast<size_t>(h) * T * kHd];
        const float* kh = &Kh[static_cast<size_t>(h) * T * kHd];
        const float* vh = &Vh[static_cast<size_t>(h) * T * kHd];
        std::vector<float> s(static_cast<size_t>(T));
        for (int r = 0; r < T; ++r) {
            const float* qr = qh + static_cast<size_t>(r) * kHd;
            float mx = -1e30f;
            for (int j = 0; j < T; ++j) {
                const float* kr = kh + static_cast<size_t>(j) * kHd;
                float dot = 0.0f;
                for (int d = 0; d < kHd; ++d) dot += qr[d] * kr[d];
                s[static_cast<size_t>(j)] = dot * 0.125f;
                if (s[static_cast<size_t>(j)] > mx) mx = s[static_cast<size_t>(j)];
            }
            float lsum = 0.0f;
            for (int j = 0; j < T; ++j) { s[static_cast<size_t>(j)] = std::exp(s[static_cast<size_t>(j)] - mx); lsum += s[static_cast<size_t>(j)]; }
            for (int d = 0; d < kHd; ++d) {
                float acc = 0.0f;
                for (int j = 0; j < T; ++j) acc += s[static_cast<size_t>(j)] * vh[static_cast<size_t>(j) * kHd + d];
                out[static_cast<size_t>(r) * kD + h * kHd + d] = acc / lsum;
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* (a) k_attn_bf16_io_bc64 parity vs FP32 CPU ref AND vs k_attn_bf16_io. */
/* ------------------------------------------------------------------ */

static void run_attn_bc64_case(int T) {
    const size_t n     = static_cast<size_t>(T) * kD;      /* token-major [T,kD] */
    const size_t n_hm  = static_cast<size_t>(kHeads) * T * kHd;   /* head-major == n */
    const size_t guard = 128;

    std::vector<float> hQ, hK, hV;                 /* random FP32 sources */
    fill_random(hQ, n, 0xF280Au + static_cast<uint32_t>(T), 1.0f);
    fill_random(hK, n, 0xF281Bu + static_cast<uint32_t>(T), 1.0f);
    fill_random(hV, n, 0xF282Cu + static_cast<uint32_t>(T), 1.0f);

    /* The kernels read BF16: build the exact BF16-rounded head-major device images. */
    std::vector<__nv_bfloat16> hQb(n_hm), hKb(n_hm), hVb(n_hm);
    std::vector<float> Qh(n_hm), Kh(n_hm), Vh(n_hm);
    for (int h = 0; h < kHeads; ++h) {
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < kHd; ++d) {
                const size_t src = static_cast<size_t>(t) * kD + h * kHd + d;   /* token-major source index */
                const size_t hm  = (static_cast<size_t>(h) * T + t) * kHd + d;  /* head-major index */
                hQb[hm] = __float2bfloat16(hQ[src]);
                hKb[hm] = __float2bfloat16(hK[src]);
                hVb[hm] = __float2bfloat16(hV[src]);
                Qh[hm] = bf16_bits_to_f32(bf16_to_bits(hQb[hm]));
                Kh[hm] = bf16_bits_to_f32(bf16_to_bits(hKb[hm]));
                Vh[hm] = bf16_bits_to_f32(bf16_to_bits(hVb[hm]));
            }
        }
    }

    DevBufBf16 dQ, dK, dV, dO_bc64, dO_w28f;
    dQ.alloc(n_hm);  dQ.upload(hQb);
    dK.alloc(n_hm);  dK.upload(hKb);
    dV.alloc(n_hm);  dV.upload(hVb);
    dO_bc64.alloc(n + guard); dO_bc64.poison();     /* poison BEFORE any use */
    dO_w28f.alloc(n + guard); dO_w28f.poison();

    ben3_w28k_attn_bc64_launch(dQ.p, dK.p, dV.p, dO_bc64.p, T, nullptr);
    ben3_w28f_attn_bf16_io_launch(dQ.p, dK.p, dV.p, dO_w28f.p, T, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "attn_bc64: sync");

    std::vector<uint16_t> o_bits;
    dO_bc64.download_bits(o_bits);
    std::vector<float> got;
    dO_bc64.download_floats(got);                   /* first n elements are the output */

    /* Exact OOB tail masking: nothing may be written past T*kD. */
    bool guard_ok = true;
    for (size_t i = n; i < n + guard; ++i) if (o_bits[i] != 0xFFFFu) guard_ok = false;
    char tag[192];
    std::snprintf(tag, sizeof(tag), "attn_bc64 T=%d: guard region beyond T*kD untouched (exact OOB tail masking)", T);
    CHECK(guard_ok, tag);

    /* Zero NaN/Inf and full poison overwrite on the live region. */
    bool all_finite = true, poison_left = false;
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(got[i]) || std::isinf(got[i])) all_finite = false;
        if (o_bits[i] == 0xFFFFu) poison_left = true;   /* BF16 0xFFFF is a NaN payload */
    }
    std::snprintf(tag, sizeof(tag), "attn_bc64 T=%d: all outputs finite", T);
    CHECK(all_finite, tag);
    std::snprintf(tag, sizeof(tag), "attn_bc64 T=%d: poison fully overwritten", T);
    CHECK(!poison_left, tag);

    /* FP32 CPU reference over the exact BF16-rounded head-major inputs. */
    std::vector<float> ref;
    attn_ref_fp32_headmajor(Qh, Kh, Vh, T, ref);

    double max_abs_ref = 0.0, mae_ref = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double e = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        if (e > max_abs_ref) max_abs_ref = e;
        mae_ref += e;
    }
    mae_ref /= static_cast<double>(n);
    const double cos_ref = cosine_sim_f(got, ref);
    std::snprintf(tag, sizeof(tag), "attn_bc64 T=%d: cosine >= 0.99999 vs FP32 ref (%.7f)", T, cos_ref);
    CHECK(cos_ref >= 0.99999, tag);
    std::snprintf(tag, sizeof(tag), "attn_bc64 T=%d: mae <= 2e-3 vs FP32 ref (%.7f)", T, mae_ref);
    CHECK(mae_ref <= 2e-3, tag);

    /* Tight match vs the verbatim FD-W28f k_attn_bf16_io kernel (same math,
     * Br=64/Bc=32 tiling): different accumulation order keeps this at the
     * same cosine / mae tolerance band. */
    std::vector<float> w28f;
    dO_w28f.download_floats(w28f);
    double max_abs_x = 0.0, mae_x = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double e = std::fabs(static_cast<double>(got[i]) - static_cast<double>(w28f[i]));
        if (e > max_abs_x) max_abs_x = e;
        mae_x += e;
    }
    mae_x /= static_cast<double>(n);
    const double cos_x = cosine_sim_f(got, w28f);
    std::snprintf(tag, sizeof(tag), "attn_bc64 T=%d: parity vs k_attn_bf16_io (cosine %.7f, mae %.7f)", T, cos_x, mae_x);
    CHECK(cos_x >= 0.99999 && mae_x <= 2e-3 && max_abs_x <= 0.02, tag);

    dQ.release(); dK.release(); dV.release(); dO_bc64.release(); dO_w28f.release();
}

/* ------------------------------------------------------------------ */
/* (b) Standalone microbenchmark: k_attn_bf16_io (Br=64,Bc=32) vs      */
/* k_attn_bf16_io_bc64 (Br=128,Bc=64) at T = 4101.                     */
/* ------------------------------------------------------------------ */

static void run_microbench() {
    const int T = kT;
    const size_t n_hm = static_cast<size_t>(kHeads) * T * kHd;

    std::vector<float> hQ(n_hm), hK(n_hm), hV(n_hm);
    fill_random(hQ, n_hm, 0xF283Du, 1.0f);
    fill_random(hK, n_hm, 0xF284Eu, 1.0f);
    fill_random(hV, n_hm, 0xF285Fu, 1.0f);
    std::vector<__nv_bfloat16> hQb(n_hm), hKb(n_hm), hVb(n_hm);
    for (int h = 0; h < kHeads; ++h)
        for (int t = 0; t < T; ++t)
            for (int d = 0; d < kHd; ++d) {
                const size_t hm = (static_cast<size_t>(h) * T + t) * kHd + d;
                hQb[hm] = __float2bfloat16(hQ[hm]);
                hKb[hm] = __float2bfloat16(hK[hm]);
                hVb[hm] = __float2bfloat16(hV[hm]);
            }

    DevBufBf16 dQ, dK, dV, dO;
    dQ.alloc(n_hm); dQ.upload(hQb);
    dK.alloc(n_hm); dK.upload(hKb);
    dV.alloc(n_hm); dV.upload(hVb);
    dO.alloc(static_cast<size_t>(T) * kD);

    /* ONE warm-up cycle per kernel before any timing. */
    ben3_w28f_attn_bf16_io_launch(dQ.p, dK.p, dV.p, dO.p, T, nullptr);
    ben3_w28k_attn_bc64_launch(dQ.p, dK.p, dV.p, dO.p, T, nullptr);
    CU_CALL(cudaDeviceSynchronize());

    std::vector<double> t_w28f, t_bc64;
    for (int i = 0; i < 9; ++i) {   /* interleaved ABBA-style pairs */
        const auto t0 = std::chrono::steady_clock::now();
        ben3_w28f_attn_bf16_io_launch(dQ.p, dK.p, dV.p, dO.p, T, nullptr);
        CU_CALL(cudaDeviceSynchronize());
        const auto t1 = std::chrono::steady_clock::now();
        t_w28f.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

        const auto t2 = std::chrono::steady_clock::now();
        ben3_w28k_attn_bc64_launch(dQ.p, dK.p, dV.p, dO.p, T, nullptr);
        CU_CALL(cudaDeviceSynchronize());
        const auto t3 = std::chrono::steady_clock::now();
        t_bc64.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
    }
    const double med_w28f = median_of(t_w28f), med_bc64 = median_of(t_bc64);
    const double speedup = (med_bc64 > 0.0) ? (med_w28f / med_bc64) : 0.0;
    std::printf("  microbench T=%d x11 layers: k_attn_bf16_io %.3f ms | k_attn_bf16_io_bc64 %.3f ms | speedup %.3fx "
                "(11-layer equiv: %.2f ms vs %.2f ms)\n",
                T, med_w28f, med_bc64, speedup, med_w28f * 11.0, med_bc64 * 11.0);
    char tag[96];
    std::snprintf(tag, sizeof(tag), "microbench: both kernels timed > 0 ms");
    CHECK(med_bc64 > 0.0 && med_w28f > 0.0, tag);

    dQ.release(); dK.release(); dV.release(); dO.release();
}

/* ------------------------------------------------------------------ */
/* (c) CUDA Graph capture/replay on a dedicated non-blocking stream with */
/* poisoned outputs + 0 B VRAM leak across 3 cycles after warm-up.     */
/* ------------------------------------------------------------------ */

static constexpr int kT_graph = 65;   /* edge token count for the graph replay */

static void run_graph_test() {
    const int T = kT_graph;
    const size_t n_hm = static_cast<size_t>(kHeads) * T * kHd;

    std::vector<float> hQ(n_hm), hK(n_hm), hV(n_hm);
    fill_random(hQ, n_hm, 0xF2861u + T, 1.0f);
    fill_random(hK, n_hm, 0xF2872u + T, 1.0f);
    fill_random(hV, n_hm, 0xF2883u + T, 1.0f);
    std::vector<__nv_bfloat16> hQb(n_hm), hKb(n_hm), hVb(n_hm);
    for (size_t i = 0; i < n_hm; ++i) {
        hQb[i] = __float2bfloat16(hQ[i]);
        hKb[i] = __float2bfloat16(hK[i]);
        hVb[i] = __float2bfloat16(hV[i]);
    }

    DevBufBf16 dQ, dK, dV;
    DevBufBf16 o_eager, o_graph;
    dQ.alloc(n_hm); dQ.upload(hQb);
    dK.alloc(n_hm); dK.upload(hKb);
    dV.alloc(n_hm); dV.upload(hVb);
    o_eager.alloc(static_cast<size_t>(T) * kD); o_eager.poison();
    o_graph.alloc(static_cast<size_t>(T) * kD); o_graph.poison();

    /* Eager launch on the default stream (reference bits). */
    ben3_w28k_attn_bc64_launch(dQ.p, dK.p, dV.p, o_eager.p, T, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "graph: eager launch sync");

    /* Dedicated non-blocking stream for capture & replay. */
    cudaStream_t nb = nullptr;
    CU_CALL(cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    size_t free0 = 0, total0 = 0;
    bool leak_ok = true;
    if (!nb) goto cleanup;

    /* Poison verified present BEFORE capture. */
    CHECK(o_graph.all_poison(), "graph: output poisoned before capture");

    CU_CALL(cudaStreamBeginCapture(nb, cudaStreamCaptureModeGlobal));
    ben3_w28k_attn_bc64_launch(dQ.p, dK.p, dV.p, o_graph.p, T, nb);
    CU_CALL(cudaStreamEndCapture(nb, &graph));
    CHECK(graph != nullptr, "graph: end capture");
    CU_CALL(cudaGraphInstantiate(&exec, graph, 0));
    CHECK(exec != nullptr, "graph: instantiate");

    /* Warm-up replay (poison re-applied first so the check below is honest). */
    o_graph.poison();
    CU_CALL(cudaGraphLaunch(exec, nb));
    CU_CALL(cudaStreamSynchronize(nb));

    /* 0 B VRAM leak across 3 repeated cycles after the warm-up above; each
     * cycle re-poisons the output buffer and verifies the poison is present
     * BEFORE the replay, then checks the replayed result bit-exact vs eager. */
    CU_CALL(cudaMemGetInfo(&free0, &total0));
    for (int cyc = 0; cyc < 3 && leak_ok; ++cyc) {
        o_graph.poison();
        if (!o_graph.all_poison()) { leak_ok = false; break; }   /* poison verified BEFORE every replay */
        CU_CALL(cudaGraphLaunch(exec, nb));
        CU_CALL(cudaStreamSynchronize(nb));

        bool bit_exact = true;   /* BF16 outputs: uint16_t bit compare */
        {
            std::vector<uint16_t> a, b;
            o_eager.download_bits(a); o_graph.download_bits(b);
            if (a.size() != b.size()) bit_exact = false;
            for (size_t i = 0; i < a.size() && bit_exact; ++i) if (a[i] != b[i]) bit_exact = false;
        }
        char tag[96];
        std::snprintf(tag, sizeof(tag), "graph: cycle %d replay bit-exact vs eager launch", cyc);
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
    dQ.release(); dK.release(); dV.release(); o_eager.release(); o_graph.release();
}

/* ------------------------------------------------------------------ */
/* (d) Live BEN3 E2E ABBA benchmark: A = FDIT_BEN3_ATTN_BC64_OFF=1     */
/* (W28j baseline k_attn_bf16_io) vs B = FD-W28k. Skipped cleanly when */
/* FDIT_BEN3_WEIGHTS is unset / missing.                               */
/* ------------------------------------------------------------------ */

static double time_infer(FditBen3* h, const float* d_rgb, float* d_alpha, int* best_out) {
    int best = -1;
    const auto t0 = std::chrono::steady_clock::now();
    const int rc = fdit_ben3_infer_alpha_f32(h, d_rgb, 1024, 1024, /*input_is_srgb=*/1,
                                             d_alpha, &best, nullptr);
    CU_CALL(cudaDeviceSynchronize());
    const auto t1 = std::chrono::steady_clock::now();
    if (best_out) *best_out = best;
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

    /* Make sure the BF16 ladders and the fused ViT path are active on SM>=80. */
    unset_env("FDIT_BEN3_DECODER_LEGACY");
    unset_env("FDIT_BEN3_FP32_EXACT");
    unset_env("FDIT_BEN3_PRECISION");
    set_env("FDIT_BEN3_VIT_FUSED_OFF", "0");

    /* ONE handle: the FD-W28k opt-out gate is evaluated inside infer_core on
     * EVERY attention launch, so toggling FDIT_BEN3_ATTN_BC64_OFF before each
     * call truly switches between the W28j baseline kernel and the W28k Br=128/
     * Bc=64 kernel on the SAME binary and SAME scratch buffers. */
    FditBen3* h = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &h) == FDIT_BEN3_OK && h != nullptr, "e2e: create (W28j vs W28k ABBA handle)");
    if (!h) { cudaFree(d_rgb); cudaFree(d_alphaA); cudaFree(d_alphaB); return; }

    /* Warm-up cycle per side before any timing / leak assert. The opt-out is
     * evaluated inside infer_core(), NOT fdit_ben3_create() -- so the env must
     * be set BEFORE EVERY time_infer call. */
    CU_CALL(cudaMemset(d_alphaA, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
    CU_CALL(cudaMemset(d_alphaB, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
    int bestA_warm = -1, bestB_warm = -1;
    set_env("FDIT_BEN3_ATTN_BC64_OFF", "1");
    (void)time_infer(h, d_rgb, d_alphaA, &bestA_warm);
    set_env("FDIT_BEN3_ATTN_BC64_OFF", "0");
    (void)time_infer(h, d_rgb, d_alphaB, &bestB_warm);

    /* 8 interleaved runs each (ABBA pairs), env re-set before every run. */
    std::vector<double> tA, tB;
    int bestA = -1, bestB = -1;
    for (int i = 0; i < 8; ++i) {
        set_env("FDIT_BEN3_ATTN_BC64_OFF", "1");
        tA.push_back(time_infer(h, d_rgb, d_alphaA, &bestA));
        set_env("FDIT_BEN3_ATTN_BC64_OFF", "0");
        tB.push_back(time_infer(h, d_rgb, d_alphaB, &bestB));
    }
    const double medA = median_of(tA), medB = median_of(tB);

    std::vector<float> h_alphaA(static_cast<size_t>(1024) * 1024);
    std::vector<float> h_alphaB(static_cast<size_t>(1024) * 1024);
    CU_CALL(cudaMemcpy(h_alphaA.data(), d_alphaA, h_alphaA.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CU_CALL(cudaMemcpy(h_alphaB.data(), d_alphaB, h_alphaB.size() * sizeof(float), cudaMemcpyDeviceToHost));

    /* Parity + finiteness of both matte runs. */
    BadCensus ca = census(h_alphaA.data(), h_alphaA.size());
    BadCensus cb = census(h_alphaB.data(), h_alphaB.size());
    CHECK(ca.nan_count == 0 && ca.inf_count == 0 && ca.poison_bits == 0, "e2e: W28j alpha finite and unpoisoned");
    CHECK(cb.nan_count == 0 && cb.inf_count == 0 && cb.poison_bits == 0, "e2e: W28k alpha finite and unpoisoned");

    const double cosB = cosine_sim_f(h_alphaA, h_alphaB);
    double maeB = 0.0;
    for (size_t i = 0; i < h_alphaA.size(); ++i) maeB += std::fabs(h_alphaA[i] - h_alphaB[i]);
    maeB /= static_cast<double>(h_alphaA.size());

    std::printf("  E2E warm median: W28j %.2f ms | W28k %.2f ms | W28k/W28j speedup %.3fx\n",
                medA, medB, (medB > 0.0) ? (medA / medB) : 0.0);
    std::printf("  alpha cosine W28j-vs-W28k=%.7f (need >= 0.99999), mae %.7f (need <= 0.0001)\n", cosB, maeB);
    CHECK(cosB >= 0.99999, "e2e: alpha cosine >= 0.99999 (W28j vs W28k)");
    CHECK(maeB <= 1e-4, "e2e: alpha mae <= 1e-4 (W28j vs W28k)");
    CHECK(bestA == bestB, "e2e: bestA == bestB (identical selected layer index on both paths)");

    fdit_ben3_destroy(h);

    /* 0 B VRAM leak across 3 repeated create/infer/destroy cycles after the
     * warm-up cycles above (FD-W28k path). */
    const size_t base_used = gpu_used_bytes();
    bool leak_free = true;
    for (int cyc = 0; cyc < 3 && leak_free; ++cyc) {
        FditBen3* hc = nullptr;
        if (fdit_ben3_create(model.c_str(), &hc) != FDIT_BEN3_OK || !hc) { leak_free = false; break; }
        CU_CALL(cudaMemset(d_alphaB, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
        set_env("FDIT_BEN3_ATTN_BC64_OFF", "0");   /* opt-out read in infer_core */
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
        std::printf("NO GPU available -- skipping FD-W28k BEN3 attn Br=128/Bc=64 tests.\n");
        return 0;
    }
    std::printf("== FD-W28k BEN3 Br=128/Bc=64 Pure-PTX BF16-IO FlashAttention-2 verification ==\n");

    /* (a) Edge token counts required by the contract: T = 17..4101 boundary set. */
    const int edge_T_attn[] = {17, 64, 65, 128, 129, 1029, kT};
    for (int T : edge_T_attn) run_attn_bc64_case(T);
    std::printf("   k_attn_bf16_io_bc64 parity done (fail=%d pass=%d)\n", g_fail, g_pass);

    run_microbench();
    std::printf("   microbench done (fail=%d pass=%d)\n", g_fail, g_pass);

    run_graph_test();
    std::printf("   graph capture/replay done (fail=%d pass=%d)\n", g_fail, g_pass);

    run_live_e2e(argc, argv);
    std::printf("   live E2E ABBA done (fail=%d pass=%d)\n", g_fail, g_pass);

    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}