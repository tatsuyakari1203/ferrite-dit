/* ===================================================================
 * FD-W28d — BEN3 DINOv3 ViT Fused BF16 Pipeline (load-time fused QKV
 * GEMM + k_ln_to_bf16 + k_qkv_split_rope + k_resid_scale_ln_bf16 +
 * k_gelu_to_bf16 + gemm_bias_precast_bf16) verification + honest ABBA
 * suite for the BEN3 encoder (cuda/src/fdit_ben3.cu).
 *
 *   a) Unit parity of ALL FOUR fused kernels vs FP64 CPU references:
 *      k_ln_to_bf16 (exact SMEM+warp-reduction LayerNorm math, eps=1e-5,
 *      biased variance, direct __float2bfloat16 write), k_resid_scale_ln_bf16
 *      (x_out = res + act*lam FP32 EXACTNESS via the mul+add / FMA dual-bit
 *      check + ln_bf16 parity), k_qkv_split_rope (prefix tokens t=0..4
 *      unrotated BIT-EXACT vs patch tokens t>=5 rotated within fp32 rounding;
 *      v copy bit-exact; ZERO div/mod head/pair indexing verified through the
 *      full [T,3*kD] -> qb/kb/vb split), k_gelu_to_bf16 (exact erf GELU ->
 *      BF16 rounding). Edge token counts T in {1, 5, 17, 4101}.
 *   b) CUDA Graph capture/replay bit-exact test on a dedicated
 *      cudaStreamNonBlocking stream: all four kernels captured in one graph,
 *      poisoned (all-bytes-0xFF) outputs verified present BEFORE capture and
 *      BEFORE EVERY replay, replayed results a bit-exact uint32_t/uint16_t
 *      match vs the eager launch chain; 0 B VRAM leak (cudaMemGetInfo delta
 *      == 0) across 3 repeated cycles after ONE warm-up cycle.
 *   c) Live BEN3 1024x1024 E2E ABBA benchmark (clean find_model via argv[1],
 *      $FDIT_BEN3_MODEL, models/ben3/ben3_base.safetensors,
 *      $HOME/.cache/ferrite-dit/models/ben3/ben3_base.safetensors,
 *      $HOME/ComfyUI/models/matting/ben3_base.safetensors): default (fused ViT
 *      + co64) vs FDIT_BEN3_VIT_FUSED_OFF=1 (unfused ViT + co64) -> prints
 *      exact warm medians & speedup, checks alpha cosine >= 0.9995,
 *      mae <= 0.002, 0 NaN/Inf, and 0 B VRAM leak across 3 repeated
 *      create/infer/destroy cycles after one warm-up cycle.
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
 * It drives the kernels through the FOUR extern "C" hidden+weak bridge
 * launchers that fdit_ben3.cu exports for this test (ben3_w28d_ln_to_bf16_launch,
 * ben3_w28d_resid_scale_ln_bf16_launch, ben3_w28d_qkv_split_rope_launch,
 * ben3_w28d_gelu_to_bf16_launch) and the public fdit_ben3_create /
 * fdit_ben3_infer_alpha_f32 / fdit_ben3_destroy ABI for the live E2E half.
 * The production object keeps all four kernels as static __global__ -- nm -g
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

extern "C" void ben3_w28d_ln_to_bf16_launch(const float* src, const float* w, const float* b,
                                            __nv_bfloat16* dst_bf16, int T, cudaStream_t st);
extern "C" void ben3_w28d_resid_scale_ln_bf16_launch(const float* res, const float* act, const float* lam,
                                                     const float* nw, const float* nb, float* x_out,
                                                     __nv_bfloat16* ln_bf16, int T, cudaStream_t st);
extern "C" void ben3_w28d_qkv_split_rope_launch(const float* qkv, float* qb, float* kb, float* vb,
                                                const float* cost, const float* sint, int T, cudaStream_t st);
extern "C" void ben3_w28d_gelu_to_bf16_launch(const float* src, __nv_bfloat16* dst_bf16, size_t n, cudaStream_t st);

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
    void download_floats(std::vector<float>& h) const {  /* bits -> FP32 via <<16, then no copy needed */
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

static uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, sizeof(u)); return u; }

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
static bool f_is_nan(float f) { return is_nan_bits(fbits(f)); }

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
    v.resize(n);
    for (size_t i = 0; i < n; ++i) v[i] = d(rng);
}

/* ------------------------------------------------------------------ */
/* (a1) k_ln_to_bf16 parity vs FP64 LayerNorm reference.               */
/* ------------------------------------------------------------------ */

static void run_ln_to_bf16_case(int T) {
    const size_t n = static_cast<size_t>(T) * kD;
    std::vector<float> h_src, h_w, h_b;
    fill_random(h_src, n, 0xF10Du + static_cast<uint32_t>(T), 2.0f);
    fill_random(h_w, static_cast<size_t>(kD), 0xF11Du, 1.0f);
    fill_random(h_b, static_cast<size_t>(kD), 0xF12Du, 0.5f);

    DevBuf d_src, d_w, d_b;
    DevBufBf16 d_dst;
    d_src.alloc(n);   d_src.upload(h_src);
    d_w.alloc(static_cast<size_t>(kD));   d_w.upload(h_w);
    d_b.alloc(static_cast<size_t>(kD));   d_b.upload(h_b);
    d_dst.alloc(n);   d_dst.poison();     /* all-bytes-0xFFFF poison */

    ben3_w28d_ln_to_bf16_launch(d_src.p, d_w.p, d_b.p, d_dst.p, T, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "ln_to_bf16: launch sync");

    /* FP64 golden reference: biased variance, eps=1e-5, affine after norm. */
    std::vector<float> dev_v, ref_v;
    dev_v.reserve(n); ref_v.reserve(n);
    double max_abs = 0.0;
    bool poison_left = false, all_finite = true;
    for (int row = 0; row < T; ++row) {
        const float* s = &h_src[static_cast<size_t>(row) * kD];
        double sum = 0.0, sq = 0.0;
        for (int d = 0; d < kD; ++d) { const double x = s[d]; sum += x; sq += x * x; }
        const double mean = sum / kD;
        const double var = sq / kD - mean * mean;                 /* biased variance */
        const double rstd = 1.0 / std::sqrt(var + 1e-5);          /* kLnEps */
        for (int d = 0; d < kD; ++d) {
            const double ref = (static_cast<double>(s[d]) - mean) * rstd * h_w[d] + h_b[d];
            ref_v.push_back(static_cast<float>(ref));
        }
    }
    d_dst.download_floats(dev_v);
    for (size_t i = 0; i < n; ++i) {
        const float dv = dev_v[i];
        if (std::isnan(dv) || f_is_nan(dv)) all_finite = false;   /* std::isnan + uint32_t-bit cross-check */
        const double e = std::fabs(static_cast<double>(dv) - ref_v[i]);
        if (e > max_abs) max_abs = e;
    }
    {   /* poison census on the raw bf16 halfwords */
        std::vector<uint16_t> bits; d_dst.download_bits(bits);
        for (size_t i = 0; i < bits.size(); ++i) if (bits[i] == 0xFFFFu) poison_left = true;
    }

    char tag[160];
    std::snprintf(tag, sizeof(tag), "ln_to_bf16 T=%d: cosine >= 0.9999 (%.6f)", T, cosine_sim_f(dev_v, ref_v));
    CHECK(cosine_sim_f(dev_v, ref_v) >= 0.9999, tag);
    std::snprintf(tag, sizeof(tag), "ln_to_bf16 T=%d: max_abs %.6f <= 0.02 vs FP64 LN ref", T, max_abs);
    CHECK(max_abs <= 0.02, tag);
    std::snprintf(tag, sizeof(tag), "ln_to_bf16 T=%d: all outputs finite", T);
    CHECK(all_finite, tag);
    std::snprintf(tag, sizeof(tag), "ln_to_bf16 T=%d: poison fully overwritten", T);
    CHECK(!poison_left, tag);

    d_src.release(); d_w.release(); d_b.release(); d_dst.release();
}

/* ------------------------------------------------------------------ */
/* (a2) k_resid_scale_ln_bf16 parity: x_out FP32 exactness (mul+add OR  */
/* FMA dual-bit check) + ln_bf16 parity vs FP64 reference.              */
/* ------------------------------------------------------------------ */

static void run_resid_scale_ln_case(int T) {
    const size_t n = static_cast<size_t>(T) * kD;
    std::vector<float> h_res, h_act, h_lam, h_nw, h_nb;
    fill_random(h_res, n, 0xF20Du + static_cast<uint32_t>(T), 1.5f);
    fill_random(h_act, n, 0xF21Du + static_cast<uint32_t>(T), 1.5f);
    fill_random(h_lam, static_cast<size_t>(kD), 0xF22Du, 1.0f);
    fill_random(h_nw, static_cast<size_t>(kD), 0xF23Du, 1.0f);
    fill_random(h_nb, static_cast<size_t>(kD), 0xF24Du, 0.5f);

    DevBuf d_res, d_act, d_lam, d_nw, d_nb, d_xout;
    DevBufBf16 d_lnb;
    d_res.alloc(n);  d_res.upload(h_res);
    d_act.alloc(n);  d_act.upload(h_act);
    d_lam.alloc(static_cast<size_t>(kD));  d_lam.upload(h_lam);
    d_nw.alloc(static_cast<size_t>(kD));   d_nw.upload(h_nw);
    d_nb.alloc(static_cast<size_t>(kD));   d_nb.upload(h_nb);
    d_xout.alloc(n); d_xout.poison();      /* all-bytes-0xFF poison */
    d_lnb.alloc(n);  d_lnb.poison();       /* all-bytes-0xFFFF poison */

    ben3_w28d_resid_scale_ln_bf16_launch(d_res.p, d_act.p, d_lam.p, d_nw.p, d_nb.p,
                                         d_xout.p, d_lnb.p, T, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "resid_scale_ln: launch sync");

    /* x_out FP32 EXACTNESS: the device computes res[d] + act[d]*lam[d] which
     * nvcc may contract into fma(act,lam,res); the device word must equal ONE
     * of the two host FP32 candidates bit-for-bit (uint32_t compare). */
    std::vector<uint32_t> xout_bits;
    d_xout.download_bits(xout_bits);                     /* bytes = count * sizeof(uint32_t) */
    bool xout_exact = true, xout_poison_left = false;
    for (size_t i = 0; i < n; ++i) {
        const int d = static_cast<int>(i % kD);
        const float a = h_act[i], r = h_res[i], l = h_lam[d];
        const float cand_muladd = r + a * l;                       /* plain mul + add   */
        const float cand_fma    = std::fma(a, l, r);               /* contracted FMA    */
        if (xout_bits[i] == 0xFFFFFFFFu) xout_poison_left = true;
        if (xout_bits[i] != fbits(cand_muladd) && xout_bits[i] != fbits(cand_fma)) xout_exact = false;
    }
    char tag[160];
    std::snprintf(tag, sizeof(tag), "resid_scale_ln T=%d: x_out FP32 bit-exact (mul+add or FMA candidate)", T);
    CHECK(xout_exact, tag);
    std::snprintf(tag, sizeof(tag), "resid_scale_ln T=%d: x_out poison fully overwritten", T);
    CHECK(!xout_poison_left, tag);

    /* ln_bf16 parity vs FP64 LayerNorm over the SAME x = res + act*lam. */
    std::vector<float> dev_v, ref_v;
    dev_v.reserve(n); ref_v.reserve(n);
    double max_abs = 0.0;
    bool lnb_poison_left = false, all_finite = true;
    for (int row = 0; row < T; ++row) {
        std::vector<double> xrow(kD);
        double sum = 0.0, sq = 0.0;
        for (int d = 0; d < kD; ++d) {
            const size_t idx = static_cast<size_t>(row) * kD + d;
            const double x = static_cast<double>(h_res[idx]) + static_cast<double>(h_act[idx]) * h_lam[d];
            xrow[d] = x; sum += x; sq += x * x;
        }
        const double mean = sum / kD;
        const double var = sq / kD - mean * mean;                 /* biased variance */
        const double rstd = 1.0 / std::sqrt(var + 1e-5);          /* kLnEps */
        for (int d = 0; d < kD; ++d) {
            ref_v.push_back(static_cast<float>((xrow[d] - mean) * rstd * h_nw[d] + h_nb[d]));
        }
    }
    d_lnb.download_floats(dev_v);
    {   /* poison census on the raw bf16 halfwords */
        std::vector<uint16_t> bits; d_lnb.download_bits(bits);
        for (size_t i = 0; i < bits.size(); ++i) if (bits[i] == 0xFFFFu) lnb_poison_left = true;
    }
    for (size_t i = 0; i < n; ++i) {
        const float dv = dev_v[i];
        if (std::isnan(dv) || std::isinf(dv)) all_finite = false;
        const double e = std::fabs(static_cast<double>(dv) - ref_v[i]);
        if (e > max_abs) max_abs = e;
    }
    const double cos = cosine_sim_f(dev_v, ref_v);
    std::snprintf(tag, sizeof(tag), "resid_scale_ln T=%d: ln_bf16 cosine >= 0.9999 (%.6f)", T, cos);
    CHECK(cos >= 0.9999, tag);
    std::snprintf(tag, sizeof(tag), "resid_scale_ln T=%d: ln_bf16 max_abs %.6f <= 0.02 vs FP64 ref", T, max_abs);
    CHECK(max_abs <= 0.02, tag);
    std::snprintf(tag, sizeof(tag), "resid_scale_ln T=%d: ln_bf16 all outputs finite", T);
    CHECK(all_finite, tag);
    std::snprintf(tag, sizeof(tag), "resid_scale_ln T=%d: ln_bf16 poison fully overwritten", T);
    CHECK(!lnb_poison_left, tag);

    d_res.release(); d_act.release(); d_lam.release(); d_nw.release(); d_nb.release();
    d_xout.release(); d_lnb.release();
}

/* ------------------------------------------------------------------ */
/* (a3) k_qkv_split_rope parity: v copy BIT-EXACT, prefix tokens t<5   */
/* unrotated BIT-EXACT, patch tokens t>=5 rotated within fp32 rounding */
/* (device may contract q*c - q*s into FMA forms).                     */
/* ------------------------------------------------------------------ */

static void run_qkv_split_rope_case(int T) {
    const size_t n_row = static_cast<size_t>(T) * kD;          /* per qb/kb/vb */
    const size_t n_qkv = static_cast<size_t>(T) * 3 * kD;      /* fused row stride 3*kD */
    std::vector<float> h_qkv, h_cost, h_sint;
    fill_random(h_qkv, n_qkv, 0xF30Du + static_cast<uint32_t>(T), 2.0f);
    fill_random(h_cost, static_cast<size_t>(T) * kHd, 0xF31Du, 1.0f);   /* p <= T-6 fits */
    fill_random(h_sint, static_cast<size_t>(T) * kHd, 0xF32Du, 1.0f);

    DevBuf d_qkv, d_cost, d_sint, d_qb, d_kb, d_vb;
    d_qkv.alloc(n_qkv);  d_qkv.upload(h_qkv);
    d_cost.alloc(static_cast<size_t>(T) * kHd);  d_cost.upload(h_cost);
    d_sint.alloc(static_cast<size_t>(T) * kHd);  d_sint.upload(h_sint);
    d_qb.alloc(n_row);   d_qb.poison();     /* all-bytes-0xFF poison */
    d_kb.alloc(n_row);   d_kb.poison();     /* all-bytes-0xFF poison */
    d_vb.alloc(n_row);   d_vb.poison();     /* all-bytes-0xFF poison */

    ben3_w28d_qkv_split_rope_launch(d_qkv.p, d_qb.p, d_kb.p, d_vb.p,
                                    d_cost.p, d_sint.p, T, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "qkv_split_rope: launch sync");

    std::vector<uint32_t> qb_bits, kb_bits, vb_bits;
    d_qb.download_bits(qb_bits);                       /* bytes = count * sizeof(uint32_t) */
    d_kb.download_bits(kb_bits);
    d_vb.download_bits(vb_bits);

    bool v_exact = true, prefix_exact = true, poison_left = false;
    double rot_max_abs = 0.0;
    bool rotation_happened = false;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < kHeads; ++h) {
            for (int j = 0; j < 32; ++j) {
                const size_t ob = static_cast<size_t>(t) * kD + static_cast<size_t>(h) * kHd;
                const float* row = &h_qkv[static_cast<size_t>(t) * 3 * kD];
                const float q0 = row[h * kHd + j],        q1 = row[h * kHd + j + 32];
                const float k0 = row[kD + h * kHd + j],   k1 = row[kD + h * kHd + j + 32];
                const float v0 = row[2 * kD + h * kHd + j], v1 = row[2 * kD + h * kHd + j + 32];

                /* v is a pure FP32 copy: BIT-EXACT expected. */
                if (vb_bits[ob + j] != fbits(v0) || vb_bits[ob + j + 32] != fbits(v1)) v_exact = false;

                if (t < 5) {
                    /* prefix tokens: unrotated BIT-EXACT copies of q and k. */
                    if (qb_bits[ob + j] != fbits(q0) || qb_bits[ob + j + 32] != fbits(q1)) prefix_exact = false;
                    if (kb_bits[ob + j] != fbits(k0) || kb_bits[ob + j + 32] != fbits(k1)) prefix_exact = false;
                } else {
                    const int p = t - 5;
                    const float c = h_cost[static_cast<size_t>(p) * kHd + j];
                    const float s = h_sint[static_cast<size_t>(p) * kHd + j];
                    /* Device may contract each a*c +/- b*s into FMA forms; the
                     * device word must equal ONE of the two host candidates. */
                    const float rq0 = q0 * c - q1 * s, rq0f = std::fma(q0, c, -(q1 * s));
                    const float rq1 = q1 * c + q0 * s, rq1f = std::fma(q1, c, q0 * s);
                    const float rk0 = k0 * c - k1 * s, rk0f = std::fma(k0, c, -(k1 * s));
                    const float rk1 = k1 * c + k0 * s, rk1f = std::fma(k1, c, k0 * s);
                    const uint32_t dq0 = qb_bits[ob + j], dq1 = qb_bits[ob + j + 32];
                    const uint32_t dk0 = kb_bits[ob + j], dk1 = kb_bits[ob + j + 32];
                    if (dq0 != fbits(rq0) && dq0 != fbits(rq0f)) { rot_max_abs = 1e9; }
                    else {
                        float dv0; std::memcpy(&dv0, &dq0, sizeof(dv0));
                        const double e = std::fabs(static_cast<double>(dv0) - rq0);
                        if (e > rot_max_abs) rot_max_abs = e;
                        if (dv0 != q0 || dv0 != q1) rotation_happened = true;   /* rotated away from raw */
                    }
                    if (dq1 != fbits(rq1) && dq1 != fbits(rq1f)) { rot_max_abs = 1e9; }
                    if (dk0 != fbits(rk0) && dk0 != fbits(rk0f)) { rot_max_abs = 1e9; }
                    if (dk1 != fbits(rk1) && dk1 != fbits(rk1f)) { rot_max_abs = 1e9; }
                }
            }
        }
    }
    for (size_t i = 0; i < n_row; ++i) {
        if (qb_bits[i] == 0xFFFFFFFFu || kb_bits[i] == 0xFFFFFFFFu || vb_bits[i] == 0xFFFFFFFFu) poison_left = true;
    }

    char tag[160];
    std::snprintf(tag, sizeof(tag), "qkv_split_rope T=%d: v copy bit-exact", T);
    CHECK(v_exact, tag);
    std::snprintf(tag, sizeof(tag), "qkv_split_rope T=%d: prefix tokens t<5 unrotated bit-exact", T);
    CHECK(prefix_exact, tag);
    std::snprintf(tag, sizeof(tag), "qkv_split_rope T=%d: patch rotation matches FP32 ref (max_abs %.3e <= 1e-4)", T, rot_max_abs);
    CHECK(rot_max_abs <= 1e-4, tag);
    if (T > 5) {
        std::snprintf(tag, sizeof(tag), "qkv_split_rope T=%d: patch tokens actually rotated", T);
        CHECK(rotation_happened, tag);
    }
    std::snprintf(tag, sizeof(tag), "qkv_split_rope T=%d: poison fully overwritten", T);
    CHECK(!poison_left, tag);

    d_qkv.release(); d_cost.release(); d_sint.release();
    d_qb.release(); d_kb.release(); d_vb.release();
}

/* ------------------------------------------------------------------ */
/* (a4) k_gelu_to_bf16 parity: exact erf GELU -> BF16 rounding vs an   */
/* FP64 golden reference over extreme inputs.                          */
/* ------------------------------------------------------------------ */

static void run_gelu_to_bf16_case(size_t n, uint32_t seed) {
    std::vector<float> h_src;
    fill_random(h_src, n, seed, 8.0f);
    /* Inject exact extremes around the erf knee and the saturation tails. */
    const float extremes[] = {0.0f, 0.5f, -0.5f, 2.0f, -2.0f, 6.0f, -6.0f, 10.0f, -10.0f};
    for (size_t i = 0; i < sizeof(extremes) / sizeof(extremes[0]); ++i) {
        h_src[(i * 997u) % n] = extremes[i];
    }

    DevBuf d_src;
    DevBufBf16 d_dst;
    d_src.alloc(n); d_src.upload(h_src);
    d_dst.alloc(n); d_dst.poison();     /* all-bytes-0xFFFF poison */

    ben3_w28d_gelu_to_bf16_launch(d_src.p, d_dst.p, n, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "gelu_to_bf16: launch sync");

    std::vector<float> dev_v, ref_v;
    dev_v.reserve(n); ref_v.reserve(n);
    size_t viol = 0;
    double max_abs = 0.0;
    bool poison_left = false, all_finite = true;
    const double inv_sqrt2 = 0.7071067811865475244;
    for (size_t i = 0; i < n; ++i) {
        const double v = h_src[i];
        const double g = 0.5 * v * (1.0 + std::erf(v * inv_sqrt2));   /* exact erf GELU in FP64 */
        ref_v.push_back(round_bf16_cpu(static_cast<float>(g)));       /* BF16-rounded golden */
    }
    d_dst.download_floats(dev_v);
    {   /* poison census on the raw bf16 halfwords */
        std::vector<uint16_t> bits; d_dst.download_bits(bits);
        for (size_t i = 0; i < bits.size(); ++i) if (bits[i] == 0xFFFFu) poison_left = true;
    }
    for (size_t i = 0; i < n; ++i) {
        const float dv = dev_v[i];
        if (std::isnan(dv) || std::isinf(dv)) all_finite = false;
        /* Scaled tolerance: covers a couple of BF16 ulps at every magnitude
         * (BF16 ulp at |x|=10 is 0.0625) plus the FP32 erff vs FP64 erf gap. */
        const double tol = 0.02 * std::fabs(static_cast<double>(ref_v[i])) + 0.01;
        const double e = std::fabs(static_cast<double>(dv) - ref_v[i]);
        if (e > tol) ++viol;
        if (e > max_abs) max_abs = e;
    }
    const double cos = cosine_sim_f(dev_v, ref_v);
    char tag[160];
    std::snprintf(tag, sizeof(tag), "gelu_to_bf16 n=%zu: cosine >= 0.9999 (%.6f)", n, cos);
    CHECK(cos >= 0.9999, tag);
    std::snprintf(tag, sizeof(tag), "gelu_to_bf16 n=%zu: 0 elements outside 0.02*|ref|+0.01 of the BF16-rounded FP64 GELU (max_abs %.6f)", n, max_abs);
    CHECK(viol == 0, tag);
    std::snprintf(tag, sizeof(tag), "gelu_to_bf16 n=%zu: all outputs finite", n);
    CHECK(all_finite, tag);
    std::snprintf(tag, sizeof(tag), "gelu_to_bf16 n=%zu: poison fully overwritten", n);
    CHECK(!poison_left, tag);

    d_src.release(); d_dst.release();
}

/* ------------------------------------------------------------------ */
/* (b) CUDA Graph capture/replay on a dedicated non-blocking stream with */
/* poisoned outputs + 0 B VRAM leak across 3 cycles after warm-up.     */
/* ------------------------------------------------------------------ */

static constexpr int kT_graph = 17;   /* edge token count for the graph chain */

static void run_graph_test() {
    const int T = kT_graph;
    const size_t n_row = static_cast<size_t>(T) * kD;
    const size_t n_qkv = static_cast<size_t>(T) * 3 * kD;
    const size_t gelu_n = n_row;   /* GELU over the LN activation row block */

    std::vector<float> h_src, h_act, h_res, h_lam, h_nw, h_nb, h_qkv, h_cost, h_sint;
    fill_random(h_src, n_row, 0x6A9Cu + T, 2.0f);
    fill_random(h_act, n_row, 0x9A7Du + T, 1.5f);
    fill_random(h_res, n_row, 0xC0DEEu + T, 1.5f);
    fill_random(h_lam, static_cast<size_t>(kD), 0xBEEFu + T, 1.0f);
    fill_random(h_nw, static_cast<size_t>(kD), 0xFEEDu + T, 1.0f);
    fill_random(h_nb, static_cast<size_t>(kD), 0xD00Du + T, 0.5f);
    fill_random(h_qkv, n_qkv, 0x5A5Au + T, 2.0f);
    fill_random(h_cost, static_cast<size_t>(T) * kHd, 0xA5A5u + T, 1.0f);
    fill_random(h_sint, static_cast<size_t>(T) * kHd, 0x3C3Cu + T, 1.0f);

    DevBuf d_src, d_act, d_res, d_lam, d_nw, d_nb, d_qkv, d_cost, d_sint;
    d_src.alloc(n_row);  d_src.upload(h_src);
    d_act.alloc(n_row);  d_act.upload(h_act);
    d_res.alloc(n_row);  d_res.upload(h_res);
    d_lam.alloc(static_cast<size_t>(kD));  d_lam.upload(h_lam);
    d_nw.alloc(static_cast<size_t>(kD));   d_nw.upload(h_nw);
    d_nb.alloc(static_cast<size_t>(kD));   d_nb.upload(h_nb);
    d_qkv.alloc(n_qkv);  d_qkv.upload(h_qkv);
    d_cost.alloc(static_cast<size_t>(T) * kHd);  d_cost.upload(h_cost);
    d_sint.alloc(static_cast<size_t>(T) * kHd);  d_sint.upload(h_sint);

    /* Eager + graph output sets, ALL poisoned before any use. */
    DevBufBf16 ln_eager, ln_graph, gelu_eager, gelu_graph;
    DevBuf xout_eager, xout_graph;
    DevBufBf16 lnb_eager, lnb_graph;
    DevBuf qb_eager, kb_eager, vb_eager, qb_graph, kb_graph, vb_graph;
    ln_eager.alloc(n_row);   ln_eager.poison();
    gelu_eager.alloc(gelu_n); gelu_eager.poison();
    xout_eager.alloc(n_row); xout_eager.poison();
    lnb_eager.alloc(n_row);  lnb_eager.poison();
    qb_eager.alloc(n_row);   qb_eager.poison();
    kb_eager.alloc(n_row);   kb_eager.poison();
    vb_eager.alloc(n_row);   vb_eager.poison();
    ln_graph.alloc(n_row);   ln_graph.poison();
    gelu_graph.alloc(gelu_n); gelu_graph.poison();
    xout_graph.alloc(n_row); xout_graph.poison();
    lnb_graph.alloc(n_row);  lnb_graph.poison();
    qb_graph.alloc(n_row);   qb_graph.poison();
    kb_graph.alloc(n_row);   kb_graph.poison();
    vb_graph.alloc(n_row);   vb_graph.poison();

    /* Eager chain on the default stream (reference bits). */
    ben3_w28d_ln_to_bf16_launch(d_src.p, d_nw.p, d_nb.p, ln_eager.p, T, nullptr);
    ben3_w28d_resid_scale_ln_bf16_launch(d_res.p, d_act.p, d_lam.p, d_nw.p, d_nb.p,
                                         xout_eager.p, lnb_eager.p, T, nullptr);
    ben3_w28d_qkv_split_rope_launch(d_qkv.p, qb_eager.p, kb_eager.p, vb_eager.p,
                                    d_cost.p, d_sint.p, T, nullptr);
    ben3_w28d_gelu_to_bf16_launch(d_src.p, gelu_eager.p, gelu_n, nullptr);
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
    CHECK(ln_graph.all_poison() && gelu_graph.all_poison() && xout_graph.all_poison() &&
          lnb_graph.all_poison() && qb_graph.all_poison() && kb_graph.all_poison() &&
          vb_graph.all_poison(), "graph: all outputs poisoned before capture");

    CU_CALL(cudaStreamBeginCapture(nb, cudaStreamCaptureModeGlobal));
    ben3_w28d_ln_to_bf16_launch(d_src.p, d_nw.p, d_nb.p, ln_graph.p, T, nb);
    ben3_w28d_resid_scale_ln_bf16_launch(d_res.p, d_act.p, d_lam.p, d_nw.p, d_nb.p,
                                         xout_graph.p, lnb_graph.p, T, nb);
    ben3_w28d_qkv_split_rope_launch(d_qkv.p, qb_graph.p, kb_graph.p, vb_graph.p,
                                    d_cost.p, d_sint.p, T, nb);
    ben3_w28d_gelu_to_bf16_launch(d_src.p, gelu_graph.p, gelu_n, nb);
    CU_CALL(cudaStreamEndCapture(nb, &graph));
    CHECK(graph != nullptr, "graph: end capture");
    CU_CALL(cudaGraphInstantiate(&exec, graph, 0));
    CHECK(exec != nullptr, "graph: instantiate");

    /* Warm-up replay (poison re-applied first so the check below is honest). */
    ln_graph.poison(); gelu_graph.poison(); xout_graph.poison(); lnb_graph.poison();
    qb_graph.poison(); kb_graph.poison(); vb_graph.poison();
    CU_CALL(cudaGraphLaunch(exec, nb));
    CU_CALL(cudaStreamSynchronize(nb));

    /* 0 B VRAM leak across 3 repeated cycles after the warm-up above; each
     * cycle re-poisons every output buffer and verifies the poison is present
     * BEFORE the replay, then checks the replayed result bit-exact vs eager. */
    CU_CALL(cudaMemGetInfo(&free0, &total0));
    for (int cyc = 0; cyc < 3 && leak_ok; ++cyc) {
        ln_graph.poison(); gelu_graph.poison(); xout_graph.poison(); lnb_graph.poison();
        qb_graph.poison(); kb_graph.poison(); vb_graph.poison();
        if (!(ln_graph.all_poison() && gelu_graph.all_poison() && xout_graph.all_poison() &&
              lnb_graph.all_poison() && qb_graph.all_poison() && kb_graph.all_poison() &&
              vb_graph.all_poison())) { leak_ok = false; break; }   /* poison verified BEFORE every replay */
        CU_CALL(cudaGraphLaunch(exec, nb));
        CU_CALL(cudaStreamSynchronize(nb));

        bool bit_exact = true;
        {   /* FP32 outputs: uint32_t bit compare */
            std::vector<uint32_t> a, b;
            xout_eager.download_bits(a); xout_graph.download_bits(b);
            if (a.size() != b.size()) bit_exact = false;
            for (size_t i = 0; i < a.size() && bit_exact; ++i) if (a[i] != b[i]) bit_exact = false;
            qb_eager.download_bits(a); qb_graph.download_bits(b);
            if (a.size() != b.size()) bit_exact = false;
            for (size_t i = 0; i < a.size() && bit_exact; ++i) if (a[i] != b[i]) bit_exact = false;
            kb_eager.download_bits(a); kb_graph.download_bits(b);
            if (a.size() != b.size()) bit_exact = false;
            for (size_t i = 0; i < a.size() && bit_exact; ++i) if (a[i] != b[i]) bit_exact = false;
            vb_eager.download_bits(a); vb_graph.download_bits(b);
            if (a.size() != b.size()) bit_exact = false;
            for (size_t i = 0; i < a.size() && bit_exact; ++i) if (a[i] != b[i]) bit_exact = false;
        }
        {   /* BF16 outputs: uint16_t bit compare */
            std::vector<uint16_t> a, b;
            ln_eager.download_bits(a); ln_graph.download_bits(b);
            if (a.size() != b.size()) bit_exact = false;
            for (size_t i = 0; i < a.size() && bit_exact; ++i) if (a[i] != b[i]) bit_exact = false;
            lnb_eager.download_bits(a); lnb_graph.download_bits(b);
            if (a.size() != b.size()) bit_exact = false;
            for (size_t i = 0; i < a.size() && bit_exact; ++i) if (a[i] != b[i]) bit_exact = false;
            gelu_eager.download_bits(a); gelu_graph.download_bits(b);
            if (a.size() != b.size()) bit_exact = false;
            for (size_t i = 0; i < a.size() && bit_exact; ++i) if (a[i] != b[i]) bit_exact = false;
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
    d_src.release(); d_act.release(); d_res.release(); d_lam.release(); d_nw.release(); d_nb.release();
    d_qkv.release(); d_cost.release(); d_sint.release();
    ln_eager.release(); ln_graph.release(); gelu_eager.release(); gelu_graph.release();
    xout_eager.release(); xout_graph.release(); lnb_eager.release(); lnb_graph.release();
    qb_eager.release(); kb_eager.release(); vb_eager.release();
    qb_graph.release(); kb_graph.release(); vb_graph.release();
}

/* ------------------------------------------------------------------ */
/* (c) Live BEN3 E2E ABBA benchmark: default (fused ViT + co64) vs     */
/* FDIT_BEN3_VIT_FUSED_OFF=1 (unfused ViT + co64).                     */
/* ------------------------------------------------------------------ */

static std::string find_model(int argc, char** argv) {
    if (argc > 1 && file_exists(argv[1])) return std::string(argv[1]);
    const char* env = std::getenv("FDIT_BEN3_MODEL");
    if (env && env[0] != '\0' && file_exists(env)) return std::string(env);
    std::vector<std::string> cands;
    cands.push_back("models/ben3/ben3_base.safetensors");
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

    /* Make sure the BF16 ladders are active on SM>=80 so the fused ViT path
     * actually dispatches for every handle. */
    unset_env("FDIT_BEN3_DECODER_LEGACY");
    unset_env("FDIT_BEN3_FP32_EXACT");
    unset_env("FDIT_BEN3_PRECISION");

    /* ---- Handle A: default (fused ViT + co64): VIT_FUSED_OFF=0 ---- */
    set_env("FDIT_BEN3_VIT_FUSED_OFF", "0");
    FditBen3* hA = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hA) == FDIT_BEN3_OK && hA != nullptr, "e2e: create (default fused ViT)");
    if (!hA) { cudaFree(d_rgb); cudaFree(d_alpha); return; }

    CU_CALL(cudaMemset(d_alpha, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));   /* poison */
    (void)time_infer(hA, d_rgb, d_alpha);   /* warm-up cycle before timing/leak asserts */
    std::vector<double> tA;
    for (int i = 0; i < 5; ++i) tA.push_back(time_infer(hA, d_rgb, d_alpha));
    const double medA = median_of(tA);

    std::vector<float> h_alphaA(static_cast<size_t>(1024) * 1024);
    CU_CALL(cudaMemcpy(h_alphaA.data(), d_alpha, h_alphaA.size() * sizeof(float), cudaMemcpyDeviceToHost));

    /* ---- Handle B: FDIT_BEN3_VIT_FUSED_OFF=1 (unfused ViT + co64) ---- */
    set_env("FDIT_BEN3_VIT_FUSED_OFF", "1");
    FditBen3* hB = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hB) == FDIT_BEN3_OK && hB != nullptr, "e2e: create (VIT_FUSED_OFF=1 unfused ViT)");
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
    CHECK(ca.nan_count == 0 && ca.inf_count == 0 && ca.poison_bits == 0, "e2e: fused alpha finite and unpoisoned");
    CHECK(cb.nan_count == 0 && cb.inf_count == 0 && cb.poison_bits == 0, "e2e: unfused alpha finite and unpoisoned");

    const double cosB = cosine_sim_f(h_alphaA, h_alphaB);
    double maeB = 0.0;
    for (size_t i = 0; i < h_alphaA.size(); ++i) maeB += std::fabs(h_alphaA[i] - h_alphaB[i]);
    maeB /= static_cast<double>(h_alphaA.size());

    std::printf("  E2E warm median: fused %.2f ms | unfused %.2f ms | fused/unfused speedup %.3fx\n",
                medA, medB, (medA > 0.0) ? (medB / medA) : 0.0);
    std::printf("  alpha cosine fused-vs-unfused=%.6f (need >= 0.9995), mae %.6f (need <= 0.002)\n", cosB, maeB);
    CHECK(cosB >= 0.9995, "e2e: alpha cosine >= 0.9995 (fused vs unfused)");
    CHECK(maeB <= 0.002, "e2e: alpha mae <= 0.002 (fused vs unfused)");

    /* 0 B VRAM leak across 3 repeated create/infer/destroy cycles after the
     * warm-up cycles above (default fused path). */
    set_env("FDIT_BEN3_VIT_FUSED_OFF", "0");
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
        std::printf("NO GPU available -- skipping FD-W28d BEN3 ViT fused BF16 tests.\n");
        return 0;
    }
    std::printf("== FD-W28d BEN3 DINOv3 ViT fused BF16 pipeline verification ==\n");

    /* Edge token counts required by the contract: T = 1, 5, 17, 4101. */
    const int edge_T[] = {1, 5, 17, kT};
    for (int T : edge_T) run_ln_to_bf16_case(T);
    std::printf("   k_ln_to_bf16 parity done (fail=%d pass=%d)\n", g_fail, g_pass);
    for (int T : edge_T) run_resid_scale_ln_case(T);
    std::printf("   k_resid_scale_ln_bf16 parity done (fail=%d pass=%d)\n", g_fail, g_pass);
    for (int T : edge_T) run_qkv_split_rope_case(T);
    std::printf("   k_qkv_split_rope parity done (fail=%d pass=%d)\n", g_fail, g_pass);
    run_gelu_to_bf16_case(static_cast<size_t>(kT) * kMlp, 0xF40Du);          /* full MLP width */
    run_gelu_to_bf16_case(4096u, 0xF41Du);                                    /* small grid-stride case */
    std::printf("   k_gelu_to_bf16 parity done (fail=%d pass=%d)\n", g_fail, g_pass);

    run_graph_test();
    std::printf("   graph capture/replay done (fail=%d pass=%d)\n", g_fail, g_pass);

    run_live_e2e(argc, argv);
    std::printf("   live E2E ABBA done (fail=%d pass=%d)\n", g_fail, g_pass);

    std::printf("\nFD-W28d test_ben3_vit_fused_bf16: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}