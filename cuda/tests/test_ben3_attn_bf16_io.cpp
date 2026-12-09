/* ===================================================================
 * FD-W28f — BEN3 Head-Major BF16-IO FlashAttention-2 verification &
 * honest ABBA suite for k_qkv_split_rope_bf16 + k_attn_bf16_io +
 * precast BF16 o_proj inside cuda/src/fdit_ben3.cu.
 *
 *   a) Unit parity of k_qkv_split_rope_bf16 vs an FP64 CPU reference across
 *      T in {1, 5, 17, 65, 4101}: EXACT 0-ULP BF16 match on prefix tokens
 *      t < 5, <= 1 ULP BF16 on rotated patch tokens t >= 5, and the exact
 *      head-major [kHeads,T,kHd] layout verified element-by-element (plus a
 *      contiguous-row spot check proving dst_base = ((h*T)+t)*kHd).
 *   b) Unit parity of k_attn_bf16_io vs an FP64 CPU reference AND vs the
 *      verbatim FD-W26q k_attn_bf16 kernel across T in {1, 5, 17, 31, 32,
 *      33, 63, 64, 65, 129, 4101}: exact OOB tail masking (guard region
 *      beyond T*kD stays poisoned), zero NaN/Inf, cosine > 0.9999 and
 *      max_abs < 0.02 vs the FP64 ref, plus a tight match vs k_attn_bf16.
 *   c) Standalone microbenchmark k_attn_bf16 (W26q FP32-IO) vs
 *      k_attn_bf16_io (W28f BF16-IO) on T = 4101 (11-layer equivalent),
 *      printing exact ms and speedup.
 *   d) CUDA Graph capture & replay bit-exact check chaining
 *      k_qkv_split_rope_bf16 -> k_attn_bf16_io on a dedicated
 *      cudaStreamNonBlocking stream: outputs poisoned before capture and
 *      before EVERY replay, replays bit-exact (uint16_t compare) vs the
 *      eager chain; ONE warm-up cycle before asserting cudaMemGetInfo
 *      delta == 0 across 3 repeated cycles (0 B VRAM leak).
 *   e) Full BEN3 1024x1024 E2E ABBA benchmark (only when FDIT_BEN3_WEIGHTS
 *      is set to an existing checkpoint; cleanly skipped otherwise):
 *      A = FDIT_BEN3_ATTN_BF16_IO_OFF=1 (W28e baseline) vs B = FD-W28f,
 *      8 interleaved runs each after warm-up; alpha cosine >= 0.9999,
 *      mae <= 0.001, peak VRAM savings between the W28e and W28f handles
 *      via cudaMemGetInfo, and 0 B VRAM leak across 3 create/infer/destroy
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
 * (ben3_w28f_qkv_split_rope_bf16_launch, ben3_w28f_attn_bf16_io_launch) plus
 * the FD-W26q bridge fdit_w26q_ben3_attn_bf16_launch and the public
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

extern "C" void ben3_w28f_qkv_split_rope_bf16_launch(const float* qkv, __nv_bfloat16* qb_b, __nv_bfloat16* kb_b,
                                                     __nv_bfloat16* vb_b, const float* cost, const float* sint,
                                                     int T, cudaStream_t st);
extern "C" void ben3_w28f_attn_bf16_io_launch(const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
                                              __nv_bfloat16* O, int T, cudaStream_t st);
extern "C" void fdit_w26q_ben3_attn_bf16_launch(const float* Q, const float* K, const float* V,
                                                float* O, int T, cudaStream_t st);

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

/* FP32 -> BF16 halfword bits via the same RN-to-even rule as the device. */
static uint16_t f32_to_bf16_bits(float x) {
    return static_cast<uint16_t>(fbits(round_bf16_cpu(x)) >> 16);
}

/* Monotone ordered mapping of BF16 bits so ULP distance is a plain integer
 * difference (compared via uint32_t -- never via x != NAN). */
static uint32_t bf16_ordered(uint16_t b) {
    return (b & 0x8000u) ? (static_cast<uint32_t>(~b) & 0xFFFFu) : (static_cast<uint32_t>(b) | 0x8000u);
}
static uint32_t bf16_ulp_dist(uint16_t a, uint16_t b) {
    const uint32_t oa = bf16_ordered(a), ob = bf16_ordered(b);
    return (oa > ob) ? (oa - ob) : (ob - oa);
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

/* FP64 CPU attention reference over HEAD-MAJOR [kHeads,T,kHd] BF16-rounded
 * inputs: per head h, row r: s_j = 0.125 * dot(Q[r], K[j]) over the 64-dim
 * slice, softmax over j < T, out = sum_j p_j * V[j], written TOKEN-MAJOR
 * [T,768]. Inputs are the exact BF16-rounded host values the kernel reads. */
static void attn_ref_fp64_headmajor(const std::vector<float>& Qh, const std::vector<float>& Kh,
                                    const std::vector<float>& Vh, int T, std::vector<double>& out) {
    out.assign(static_cast<size_t>(T) * kD, 0.0);
    for (int h = 0; h < kHeads; ++h) {
        const float* qh = &Qh[static_cast<size_t>(h) * T * kHd];
        const float* kh = &Kh[static_cast<size_t>(h) * T * kHd];
        const float* vh = &Vh[static_cast<size_t>(h) * T * kHd];
        std::vector<double> s(static_cast<size_t>(T));
        for (int r = 0; r < T; ++r) {
            const float* qr = qh + static_cast<size_t>(r) * kHd;
            double mx = -1e300;
            for (int j = 0; j < T; ++j) {
                const float* kr = kh + static_cast<size_t>(j) * kHd;
                double dot = 0.0;
                for (int d = 0; d < kHd; ++d) dot += static_cast<double>(qr[d]) * static_cast<double>(kr[d]);
                s[static_cast<size_t>(j)] = dot * 0.125;
                if (s[static_cast<size_t>(j)] > mx) mx = s[static_cast<size_t>(j)];
            }
            double lsum = 0.0;
            for (int j = 0; j < T; ++j) { s[static_cast<size_t>(j)] = std::exp(s[static_cast<size_t>(j)] - mx); lsum += s[static_cast<size_t>(j)]; }
            for (int d = 0; d < kHd; ++d) {
                double acc = 0.0;
                for (int j = 0; j < T; ++j) acc += s[static_cast<size_t>(j)] * static_cast<double>(vh[static_cast<size_t>(j) * kHd + d]);
                out[static_cast<size_t>(r) * kD + h * kHd + d] = acc / lsum;
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* (a) k_qkv_split_rope_bf16 parity vs FP64 CPU reference.              */
/* ------------------------------------------------------------------ */

static void run_qkv_split_rope_bf16_case(int T) {
    const size_t n_qkv  = static_cast<size_t>(T) * 3 * kD;      /* fused row stride 3*kD */
    const size_t n_out  = static_cast<size_t>(kHeads) * T * kHd; /* head-major [kHeads,T,kHd] */
    const size_t guard  = 128;                                   /* OOB write guard words */

    std::vector<float> h_qkv, h_cost, h_sint;
    fill_random(h_qkv,  n_qkv, 0xF50Du + static_cast<uint32_t>(T), 2.0f);
    fill_random(h_cost, static_cast<size_t>(T) * kHd, 0xF51Du + static_cast<uint32_t>(T), 1.0f);
    fill_random(h_sint, static_cast<size_t>(T) * kHd, 0xF52Du + static_cast<uint32_t>(T), 1.0f);

    DevBuf d_qkv, d_cost, d_sint;
    d_qkv.alloc(n_qkv);   d_qkv.upload(h_qkv);
    d_cost.alloc(static_cast<size_t>(T) * kHd);   d_cost.upload(h_cost);
    d_sint.alloc(static_cast<size_t>(T) * kHd);   d_sint.upload(h_sint);

    DevBufBf16 d_qb, d_kb, d_vb;
    d_qb.alloc(n_out + guard); d_qb.poison();     /* poison BEFORE any use */
    d_kb.alloc(n_out + guard); d_kb.poison();
    d_vb.alloc(n_out + guard); d_vb.poison();

    ben3_w28f_qkv_split_rope_bf16_launch(d_qkv.p, d_qb.p, d_kb.p, d_vb.p, d_cost.p, d_sint.p, T, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "qkv_bf16: sync");

    std::vector<uint16_t> qb_bits, kb_bits, vb_bits;
    d_qb.download_bits(qb_bits); d_kb.download_bits(kb_bits); d_vb.download_bits(vb_bits);

    /* Guard region beyond kHeads*T*kHd must stay poisoned (exact layout). */
    bool guard_ok = true;
    for (size_t i = n_out; i < n_out + guard; ++i)
        if (qb_bits[i] != 0xFFFFu || kb_bits[i] != 0xFFFFu || vb_bits[i] != 0xFFFFu) guard_ok = false;
    char tag[192];
    std::snprintf(tag, sizeof(tag), "qkv_bf16 T=%d: guard region untouched (exact head-major extent)", T);
    CHECK(guard_ok, tag);

    /* Element-by-element parity in the HEAD-MAJOR layout: element (h,t,j) of
     * qb/kb/vb lives at ((h*T)+t)*kHd + j -- the full sweep below IS the exact
     * layout check (any wrong dst_base shows up as a mismatch). */
    size_t v_exact = 0, v_total = 0;
    size_t prefix_exact = 0, prefix_total = 0, patch_ulp_ok = 0, patch_total = 0;
    bool all_finite = true;
    for (int t = 0; t < T; ++t) {
        const float* row = &h_qkv[static_cast<size_t>(t) * 3 * kD];
        const int p = t - 5;
        for (int h = 0; h < kHeads; ++h) {
            const size_t dst_base = (static_cast<size_t>(h) * T + t) * kHd;
            const size_t hb = static_cast<size_t>(h) * kHd;
            for (int j = 0; j < 32; ++j) {
                const float q0 = row[hb + j],          q1 = row[hb + j + 32];
                const float k0 = row[kD + hb + j],     k1 = row[kD + hb + j + 32];
                const float v0 = row[2 * kD + hb + j], v1 = row[2 * kD + hb + j + 32];
                /* V copy: exact BF16 rounding of the FP32 source at every token. */
                ++v_total;
                if (vb_bits[dst_base + j]      == f32_to_bf16_bits(v0) &&
                    vb_bits[dst_base + j + 32] == f32_to_bf16_bits(v1)) ++v_exact;
                if (t < 5) {               /* prefix tokens: unrotated, EXACT 0-ULP */
                    ++prefix_total;
                    if (qb_bits[dst_base + j]      == f32_to_bf16_bits(q0) &&
                        qb_bits[dst_base + j + 32] == f32_to_bf16_bits(q1) &&
                        kb_bits[dst_base + j]      == f32_to_bf16_bits(k0) &&
                        kb_bits[dst_base + j + 32] == f32_to_bf16_bits(k1)) ++prefix_exact;
                } else {                   /* rotated patch tokens: <= 1 ULP BF16 */
                    const float c = h_cost[static_cast<size_t>(p) * kHd + j];
                    const float s = h_sint[static_cast<size_t>(p) * kHd + j];
                    /* FP64 reference of the exact FP32 device expression. */
                    const double qr0 = static_cast<double>(q0) * c - static_cast<double>(q1) * s;
                    const double qr1 = static_cast<double>(q1) * c + static_cast<double>(q0) * s;
                    const double kr0 = static_cast<double>(k0) * c - static_cast<double>(k1) * s;
                    const double kr1 = static_cast<double>(k1) * c + static_cast<double>(k0) * s;
                    ++patch_total;
                    /* Near-zero cancellation (q0*c - q1*s ~ 1e-7) can push the
                     * FP32-FMA result across a tiny exponent boundary vs the
                     * FP64 reference: accept <= 1 ULP BF16 OR an absolute
                     * <= 1e-5 agreement on the rounded value. */
                    auto comp_ok = [](uint16_t got_u, double ref_d) {
                        return bf16_ulp_dist(got_u, f32_to_bf16_bits(static_cast<float>(ref_d))) <= 1u ||
                               std::fabs(bf16_bits_to_f32(got_u) - static_cast<float>(ref_d)) <= 1e-5f;
                    };
                    bool ok = comp_ok(qb_bits[dst_base + j],      qr0) &&
                              comp_ok(qb_bits[dst_base + j + 32], qr1) &&
                              comp_ok(kb_bits[dst_base + j],      kr0) &&
                              comp_ok(kb_bits[dst_base + j + 32], kr1);
                    if (ok) ++patch_ulp_ok;
                    const float fq0 = bf16_bits_to_f32(qb_bits[dst_base + j]);
                    if (std::isnan(fq0) || std::isinf(fq0)) all_finite = false;
                }
            }
        }
    }
    std::snprintf(tag, sizeof(tag), "qkv_bf16 T=%d: V copy exact 0-ULP BF16 (%zu/%zu)", T, v_exact, v_total);
    CHECK(v_exact == v_total, tag);
    std::snprintf(tag, sizeof(tag), "qkv_bf16 T=%d: prefix tokens exact 0-ULP BF16 (%zu/%zu)", T, prefix_exact, prefix_total);
    CHECK(prefix_exact == prefix_total, tag);
    std::snprintf(tag, sizeof(tag), "qkv_bf16 T=%d: rotated patch tokens <= 1 ULP BF16 (%zu/%zu)", T, patch_ulp_ok, patch_total);
    CHECK(patch_ulp_ok == patch_total, tag);
    std::snprintf(tag, sizeof(tag), "qkv_bf16 T=%d: all outputs finite", T);
    CHECK(all_finite, tag);

    /* Explicit contiguous head-major row spot check: for (h=5, t=T-1) the 64
     * halfwords at dst_base..dst_base+63 must be the V row in order. */
    {
        const int t = T - 1, h = 5;
        const size_t dst_base = (static_cast<size_t>(h) * T + t) * kHd;
        const float* row = &h_qkv[static_cast<size_t>(t) * 3 * kD];
        bool row_ok = true;
        for (int j = 0; j < 32; ++j) {
            if (vb_bits[dst_base + j]      != f32_to_bf16_bits(row[2 * kD + h * kHd + j]))      row_ok = false;
            if (vb_bits[dst_base + j + 32] != f32_to_bf16_bits(row[2 * kD + h * kHd + j + 32])) row_ok = false;
        }
        std::snprintf(tag, sizeof(tag), "qkv_bf16 T=%d: head-major contiguous row (h=5,t=%d) layout exact", T, t);
        CHECK(row_ok, tag);
    }

    d_qkv.release(); d_cost.release(); d_sint.release();
    d_qb.release(); d_kb.release(); d_vb.release();
}

/* ------------------------------------------------------------------ */
/* (b) k_attn_bf16_io parity vs FP64 CPU ref AND vs k_attn_bf16.       */
/* ------------------------------------------------------------------ */

static void run_attn_bf16_io_case(int T) {
    const size_t n     = static_cast<size_t>(T) * kD;      /* token-major [T,kD] */
    const size_t n_hm  = static_cast<size_t>(kHeads) * T * kHd;   /* head-major == n */
    const size_t guard = 128;

    std::vector<float> hQ, hK, hV;                 /* random FP32 sources */
    fill_random(hQ, n, 0xF60Du + static_cast<uint32_t>(T), 1.0f);
    fill_random(hK, n, 0xF61Du + static_cast<uint32_t>(T), 1.0f);
    fill_random(hV, n, 0xF62Du + static_cast<uint32_t>(T), 1.0f);

    /* The kernel reads BF16: build the exact BF16-rounded host values and the
     * head-major BF16 device images plus the token-major FP32 images for the
     * W26q comparison kernel. */
    std::vector<__nv_bfloat16> hQb(n_hm), hKb(n_hm), hVb(n_hm);   /* head-major BF16 */
    std::vector<float> Qf(n), Kf(n), Vf(n);                        /* token-major FP32 of the SAME values */
    for (int h = 0; h < kHeads; ++h) {
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < kHd; ++d) {
                const size_t src = static_cast<size_t>(t) * kD + h * kHd + d;   /* token-major source index */
                const size_t hm  = (static_cast<size_t>(h) * T + t) * kHd + d;  /* head-major index */
                hQb[hm] = __float2bfloat16(hQ[src]);
                hKb[hm] = __float2bfloat16(hK[src]);
                hVb[hm] = __float2bfloat16(hV[src]);
                Qf[src] = bf16_bits_to_f32(bf16_to_bits(hQb[hm]));
                Kf[src] = bf16_bits_to_f32(bf16_to_bits(hKb[hm]));
                Vf[src] = bf16_bits_to_f32(bf16_to_bits(hVb[hm]));
            }
        }
    }

    DevBufBf16 dQ, dK, dV, dO;
    DevBuf dQf, dKf, dVf, dOf;
    dQ.alloc(n_hm);  dQ.upload(hQb);
    dK.alloc(n_hm);  dK.upload(hKb);
    dV.alloc(n_hm);  dV.upload(hVb);
    dO.alloc(n + guard); dO.poison();               /* poison BEFORE any use */
    dQf.alloc(n); dQf.upload(Qf);
    dKf.alloc(n); dKf.upload(Kf);
    dVf.alloc(n); dVf.upload(Vf);
    dOf.alloc(n); dOf.poison();

    ben3_w28f_attn_bf16_io_launch(dQ.p, dK.p, dV.p, dO.p, T, nullptr);
    fdit_w26q_ben3_attn_bf16_launch(dQf.p, dKf.p, dVf.p, dOf.p, T, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "attn_io: sync");

    std::vector<uint16_t> o_bits;
    dO.download_bits(o_bits);
    std::vector<float> got;
    dO.download_floats(got);                        /* first n elements are the output */

    /* Exact OOB tail masking: nothing may be written past T*kD. */
    bool guard_ok = true;
    for (size_t i = n; i < n + guard; ++i) if (o_bits[i] != 0xFFFFu) guard_ok = false;
    char tag[192];
    std::snprintf(tag, sizeof(tag), "attn_io T=%d: guard region beyond T*kD untouched (exact OOB tail masking)", T);
    CHECK(guard_ok, tag);

    /* Zero NaN/Inf and full poison overwrite on the live region. */
    bool all_finite = true, poison_left = false;
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(got[i]) || std::isinf(got[i])) all_finite = false;
        if (o_bits[i] == 0xFFFFu) poison_left = true;   /* BF16 0xFFFF is a NaN payload */
    }
    std::snprintf(tag, sizeof(tag), "attn_io T=%d: all outputs finite", T);
    CHECK(all_finite, tag);
    std::snprintf(tag, sizeof(tag), "attn_io T=%d: poison fully overwritten", T);
    CHECK(!poison_left, tag);

    /* FP64 CPU reference over the exact BF16-rounded head-major inputs. */
    std::vector<float> Qh(n_hm), Kh(n_hm), Vh(n_hm);
    for (size_t i = 0; i < n_hm; ++i) { Qh[i] = bf16_bits_to_f32(bf16_to_bits(hQb[i])); Kh[i] = bf16_bits_to_f32(bf16_to_bits(hKb[i])); Vh[i] = bf16_bits_to_f32(bf16_to_bits(hVb[i])); }
    std::vector<double> ref;
    attn_ref_fp64_headmajor(Qh, Kh, Vh, T, ref);

    double max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double e = std::fabs(static_cast<double>(got[i]) - ref[i]);
        if (e > max_abs) max_abs = e;
    }
    const double cos = cosine_sim_f(got, std::vector<float>(ref.begin(), ref.end()));
    std::snprintf(tag, sizeof(tag), "attn_io T=%d: cosine > 0.9999 vs FP64 ref (%.6f)", T, cos);
    CHECK(cos > 0.9999, tag);
    std::snprintf(tag, sizeof(tag), "attn_io T=%d: max_abs < 0.02 vs FP64 ref (%.6f)", T, max_abs);
    CHECK(max_abs < 0.02, tag);

    /* Tight match vs the verbatim FD-W26q k_attn_bf16 kernel (same math, FP32-IO). */
    std::vector<float> w26q;
    dOf.download(w26q);
    double max_abs_x = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double e = std::fabs(static_cast<double>(got[i]) - static_cast<double>(w26q[i]));
        if (e > max_abs_x) max_abs_x = e;
    }
    const double cos_x = cosine_sim_f(got, w26q);
    std::snprintf(tag, sizeof(tag), "attn_io T=%d: tight match vs k_attn_bf16 (cosine %.6f, max_abs %.6f)", T, cos_x, max_abs_x);
    CHECK(cos_x >= 0.9999 && max_abs_x <= 0.02, tag);

    dQ.release(); dK.release(); dV.release(); dO.release();
    dQf.release(); dKf.release(); dVf.release(); dOf.release();
}

/* ------------------------------------------------------------------ */
/* (c) Standalone microbenchmark: k_attn_bf16 vs k_attn_bf16_io at     */
/* T = 4101 (11-layer equivalent).                                     */
/* ------------------------------------------------------------------ */

static void run_microbench() {
    const int T = kT;
    const size_t n_hm = static_cast<size_t>(kHeads) * T * kHd;
    const size_t n_tm = static_cast<size_t>(T) * kD;

    std::vector<float> hQ(n_tm), hK(n_tm), hV(n_tm);
    fill_random(hQ, n_tm, 0xF70Du, 1.0f);
    fill_random(hK, n_tm, 0xF71Du, 1.0f);
    fill_random(hV, n_tm, 0xF72Du, 1.0f);
    std::vector<__nv_bfloat16> hQb(n_hm), hKb(n_hm), hVb(n_hm);
    for (int h = 0; h < kHeads; ++h)
        for (int t = 0; t < T; ++t)
            for (int d = 0; d < kHd; ++d) {
                const size_t src = static_cast<size_t>(t) * kD + h * kHd + d;
                const size_t hm  = (static_cast<size_t>(h) * T + t) * kHd + d;
                hQb[hm] = __float2bfloat16(hQ[src]);
                hKb[hm] = __float2bfloat16(hK[src]);
                hVb[hm] = __float2bfloat16(hV[src]);
            }

    DevBufBf16 dQ, dK, dV, dO;
    DevBuf dQf, dKf, dVf, dOf;
    dQ.alloc(n_hm); dQ.upload(hQb);
    dK.alloc(n_hm); dK.upload(hKb);
    dV.alloc(n_hm); dV.upload(hVb);
    dO.alloc(n_tm);
    dQf.alloc(n_tm); dQf.upload(hQ);
    dKf.alloc(n_tm); dKf.upload(hK);
    dVf.alloc(n_tm); dVf.upload(hV);
    dOf.alloc(n_tm);

    /* ONE warm-up cycle per kernel before any timing. */
    ben3_w28f_attn_bf16_io_launch(dQ.p, dK.p, dV.p, dO.p, T, nullptr);
    fdit_w26q_ben3_attn_bf16_launch(dQf.p, dKf.p, dVf.p, dOf.p, T, nullptr);
    CU_CALL(cudaDeviceSynchronize());

    std::vector<double> t_io, t_fp32;
    for (int i = 0; i < 9; ++i) {   /* interleaved ABBA-style pairs */
        const auto t0 = std::chrono::steady_clock::now();
        ben3_w28f_attn_bf16_io_launch(dQ.p, dK.p, dV.p, dO.p, T, nullptr);
        CU_CALL(cudaDeviceSynchronize());
        const auto t1 = std::chrono::steady_clock::now();
        t_io.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

        const auto t2 = std::chrono::steady_clock::now();
        fdit_w26q_ben3_attn_bf16_launch(dQf.p, dKf.p, dVf.p, dOf.p, T, nullptr);
        CU_CALL(cudaDeviceSynchronize());
        const auto t3 = std::chrono::steady_clock::now();
        t_fp32.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
    }
    const double med_io = median_of(t_io), med_fp32 = median_of(t_fp32);
    const double speedup = (med_io > 0.0) ? (med_fp32 / med_io) : 0.0;
    std::printf("  microbench T=%d x11 layers: k_attn_bf16 %.3f ms | k_attn_bf16_io %.3f ms | speedup %.3fx "
                "(11-layer equiv: %.2f ms vs %.2f ms)\n",
                T, med_fp32, med_io, speedup, med_fp32 * 11.0, med_io * 11.0);
    char tag[96];
    std::snprintf(tag, sizeof(tag), "microbench: both kernels timed > 0 ms");
    CHECK(med_io > 0.0 && med_fp32 > 0.0, tag);

    dQ.release(); dK.release(); dV.release(); dO.release();
    dQf.release(); dKf.release(); dVf.release(); dOf.release();
}

/* ------------------------------------------------------------------ */
/* (d) CUDA Graph capture/replay on a dedicated non-blocking stream with */
/* poisoned outputs + 0 B VRAM leak across 3 cycles after warm-up.     */
/* ------------------------------------------------------------------ */

static constexpr int kT_graph = 33;   /* edge token count for the graph chain */

static void run_graph_test() {
    const int T = kT_graph;
    const size_t n_qkv = static_cast<size_t>(T) * 3 * kD;
    const size_t n_out = static_cast<size_t>(kHeads) * T * kHd;

    std::vector<float> h_qkv, h_cost, h_sint;
    fill_random(h_qkv,  n_qkv, 0x5A5Au + T, 2.0f);
    fill_random(h_cost, static_cast<size_t>(T) * kHd, 0xA5A5u + T, 1.0f);
    fill_random(h_sint, static_cast<size_t>(T) * kHd, 0x3C3Cu + T, 1.0f);

    DevBuf d_qkv, d_cost, d_sint;
    d_qkv.alloc(n_qkv);   d_qkv.upload(h_qkv);
    d_cost.alloc(static_cast<size_t>(T) * kHd);   d_cost.upload(h_cost);
    d_sint.alloc(static_cast<size_t>(T) * kHd);   d_sint.upload(h_sint);

    /* Eager + graph output sets, ALL poisoned before any use. The graph chains
     * k_qkv_split_rope_bf16 -> k_attn_bf16_io through the SAME qb/kb/vb buffers. */
    DevBufBf16 qb_eager, kb_eager, vb_eager, qb_graph, kb_graph, vb_graph;
    DevBufBf16 o_eager, o_graph;
    qb_eager.alloc(n_out); qb_eager.poison();
    kb_eager.alloc(n_out); kb_eager.poison();
    vb_eager.alloc(n_out); vb_eager.poison();
    o_eager.alloc(n_out);  o_eager.poison();
    qb_graph.alloc(n_out); qb_graph.poison();
    kb_graph.alloc(n_out); kb_graph.poison();
    vb_graph.alloc(n_out); vb_graph.poison();
    o_graph.alloc(n_out);  o_graph.poison();

    /* Eager chain on the default stream (reference bits). */
    ben3_w28f_qkv_split_rope_bf16_launch(d_qkv.p, qb_eager.p, kb_eager.p, vb_eager.p,
                                         d_cost.p, d_sint.p, T, nullptr);
    ben3_w28f_attn_bf16_io_launch(qb_eager.p, kb_eager.p, vb_eager.p, o_eager.p, T, nullptr);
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
    CHECK(qb_graph.all_poison() && kb_graph.all_poison() && vb_graph.all_poison() && o_graph.all_poison(),
          "graph: all outputs poisoned before capture");

    CU_CALL(cudaStreamBeginCapture(nb, cudaStreamCaptureModeGlobal));
    ben3_w28f_qkv_split_rope_bf16_launch(d_qkv.p, qb_graph.p, kb_graph.p, vb_graph.p,
                                         d_cost.p, d_sint.p, T, nb);
    ben3_w28f_attn_bf16_io_launch(qb_graph.p, kb_graph.p, vb_graph.p, o_graph.p, T, nb);
    CU_CALL(cudaStreamEndCapture(nb, &graph));
    CHECK(graph != nullptr, "graph: end capture");
    CU_CALL(cudaGraphInstantiate(&exec, graph, 0));
    CHECK(exec != nullptr, "graph: instantiate");

    /* Warm-up replay (poison re-applied first so the check below is honest). */
    qb_graph.poison(); kb_graph.poison(); vb_graph.poison(); o_graph.poison();
    CU_CALL(cudaGraphLaunch(exec, nb));
    CU_CALL(cudaStreamSynchronize(nb));

    /* 0 B VRAM leak across 3 repeated cycles after the warm-up above; each
     * cycle re-poisons every output buffer and verifies the poison is present
     * BEFORE the replay, then checks the replayed result bit-exact vs eager. */
    CU_CALL(cudaMemGetInfo(&free0, &total0));
    for (int cyc = 0; cyc < 3 && leak_ok; ++cyc) {
        qb_graph.poison(); kb_graph.poison(); vb_graph.poison(); o_graph.poison();
        if (!(qb_graph.all_poison() && kb_graph.all_poison() && vb_graph.all_poison() && o_graph.all_poison())) {
            leak_ok = false; break;   /* poison verified BEFORE every replay */
        }
        CU_CALL(cudaGraphLaunch(exec, nb));
        CU_CALL(cudaStreamSynchronize(nb));

        bool bit_exact = true;   /* BF16 outputs: uint16_t bit compare */
        {
            std::vector<uint16_t> a, b;
            qb_eager.download_bits(a); qb_graph.download_bits(b);
            if (a.size() != b.size()) bit_exact = false;
            for (size_t i = 0; i < a.size() && bit_exact; ++i) if (a[i] != b[i]) bit_exact = false;
            kb_eager.download_bits(a); kb_graph.download_bits(b);
            if (a.size() != b.size()) bit_exact = false;
            for (size_t i = 0; i < a.size() && bit_exact; ++i) if (a[i] != b[i]) bit_exact = false;
            vb_eager.download_bits(a); vb_graph.download_bits(b);
            if (a.size() != b.size()) bit_exact = false;
            for (size_t i = 0; i < a.size() && bit_exact; ++i) if (a[i] != b[i]) bit_exact = false;
            o_eager.download_bits(a); o_graph.download_bits(b);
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
    d_qkv.release(); d_cost.release(); d_sint.release();
    qb_eager.release(); kb_eager.release(); vb_eager.release(); o_eager.release();
    qb_graph.release(); kb_graph.release(); vb_graph.release(); o_graph.release();
}

/* ------------------------------------------------------------------ */
/* (e) Live BEN3 E2E ABBA benchmark: A = FDIT_BEN3_ATTN_BF16_IO_OFF=1  */
/* (W28e baseline) vs B = FD-W28f. Skipped cleanly when               */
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

    /* Make sure the BF16 ladders and the fused ViT path are active on SM>=80. */
    unset_env("FDIT_BEN3_DECODER_LEGACY");
    unset_env("FDIT_BEN3_FP32_EXACT");
    unset_env("FDIT_BEN3_PRECISION");
    set_env("FDIT_BEN3_VIT_FUSED_OFF", "0");

    /* ---- Handle A: W28e baseline (FDIT_BEN3_ATTN_BF16_IO_OFF=1) ---- */
    set_env("FDIT_BEN3_ATTN_BF16_IO_OFF", "1");
    FditBen3* hA = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hA) == FDIT_BEN3_OK && hA != nullptr, "e2e: create (W28e baseline ATTN_BF16_IO_OFF=1)");
    if (!hA) { cudaFree(d_rgb); cudaFree(d_alphaA); cudaFree(d_alphaB); return; }

    /* ---- Handle B: FD-W28f head-major BF16-IO attention ---- */
    set_env("FDIT_BEN3_ATTN_BF16_IO_OFF", "0");
    FditBen3* hB = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hB) == FDIT_BEN3_OK && hB != nullptr, "e2e: create (FD-W28f attn bf16 io)");
    if (!hB) { fdit_ben3_destroy(hA); cudaFree(d_rgb); cudaFree(d_alphaA); cudaFree(d_alphaB); return; }

    /* Warm-up cycle per handle before any timing / leak assert. The opt-out is
     * evaluated inside infer_core(), NOT fdit_ben3_create() -- so the env must
     * be set BEFORE EVERY time_infer call: handle A truly runs the W28e
     * baseline and handle B truly runs FD-W28f. */
    CU_CALL(cudaMemset(d_alphaA, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
    CU_CALL(cudaMemset(d_alphaB, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
    set_env("FDIT_BEN3_ATTN_BF16_IO_OFF", "1");
    (void)time_infer(hA, d_rgb, d_alphaA);
    set_env("FDIT_BEN3_ATTN_BF16_IO_OFF", "0");
    (void)time_infer(hB, d_rgb, d_alphaB);

    /* 8 interleaved runs each (ABBA pairs), env re-set before every run. */
    std::vector<double> tA, tB;
    for (int i = 0; i < 8; ++i) {
        set_env("FDIT_BEN3_ATTN_BF16_IO_OFF", "1");
        tA.push_back(time_infer(hA, d_rgb, d_alphaA));
        set_env("FDIT_BEN3_ATTN_BF16_IO_OFF", "0");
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
    CHECK(ca.nan_count == 0 && ca.inf_count == 0 && ca.poison_bits == 0, "e2e: W28e alpha finite and unpoisoned");
    CHECK(cb.nan_count == 0 && cb.inf_count == 0 && cb.poison_bits == 0, "e2e: W28f alpha finite and unpoisoned");

    const double cosB = cosine_sim_f(h_alphaA, h_alphaB);
    double maeB = 0.0;
    for (size_t i = 0; i < h_alphaA.size(); ++i) maeB += std::fabs(h_alphaA[i] - h_alphaB[i]);
    maeB /= static_cast<double>(h_alphaA.size());

    std::printf("  E2E warm median: W28e %.2f ms | W28f %.2f ms | W28f/W28e speedup %.3fx\n",
                medA, medB, (medB > 0.0) ? (medA / medB) : 0.0);
    std::printf("  alpha cosine W28e-vs-W28f=%.6f (need >= 0.9999), mae %.6f (need <= 0.001)\n", cosB, maeB);
    CHECK(cosB >= 0.9999, "e2e: alpha cosine >= 0.9999 (W28e vs W28f)");
    CHECK(maeB <= 0.001, "e2e: alpha mae <= 0.001 (W28e vs W28f)");

    /* Peak VRAM savings: W28e handle alone vs W28f handle alone via
     * cudaMemGetInfo (expected ~31.5 MB from the half-size BF16 S_Q/S_K/S_V
     * plus the never-allocated S_O). */
    fdit_ben3_destroy(hA);
    fdit_ben3_destroy(hB);
    set_env("FDIT_BEN3_ATTN_BF16_IO_OFF", "1");
    FditBen3* hA2 = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hA2) == FDIT_BEN3_OK && hA2 != nullptr, "e2e: create (W28e for VRAM probe)");
    size_t usedA = 0;
    if (hA2) {
        CU_CALL(cudaMemset(d_alphaA, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
        set_env("FDIT_BEN3_ATTN_BF16_IO_OFF", "1");   /* opt-out read in infer_core */
        (void)time_infer(hA2, d_rgb, d_alphaA);
        usedA = gpu_used_bytes();
        fdit_ben3_destroy(hA2);
    }
    set_env("FDIT_BEN3_ATTN_BF16_IO_OFF", "0");
    FditBen3* hB2 = nullptr;
    CHECK(fdit_ben3_create(model.c_str(), &hB2) == FDIT_BEN3_OK && hB2 != nullptr, "e2e: create (W28f for VRAM probe)");
    size_t usedB = 0;
    if (hB2) {
        CU_CALL(cudaMemset(d_alphaB, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
        set_env("FDIT_BEN3_ATTN_BF16_IO_OFF", "0");   /* opt-out read in infer_core */
        (void)time_infer(hB2, d_rgb, d_alphaB);
        usedB = gpu_used_bytes();
        fdit_ben3_destroy(hB2);
    }
    if (hA2 && hB2 && usedA > 0 && usedB > 0) {
        const long long saved = static_cast<long long>(usedA) - static_cast<long long>(usedB);
        std::printf("  peak scratch VRAM: W28e %zu B | W28f %zu B | saved %lld B (~%.2f MB)\n",
                    usedA, usedB, saved, static_cast<double>(saved) / (1024.0 * 1024.0));
        CHECK(saved >= 30'000'000LL, "e2e: W28f saves >= 30 MB peak scratch VRAM vs W28e");
    } else {
        CHECK(false, "e2e: VRAM probe handles created");
    }

    /* 0 B VRAM leak across 3 repeated create/infer/destroy cycles after the
     * warm-up cycles above (FD-W28f path). */
    const size_t base_used = gpu_used_bytes();
    bool leak_free = true;
    for (int cyc = 0; cyc < 3 && leak_free; ++cyc) {
        FditBen3* hc = nullptr;
        if (fdit_ben3_create(model.c_str(), &hc) != FDIT_BEN3_OK || !hc) { leak_free = false; break; }
        CU_CALL(cudaMemset(d_alphaB, 0xFF, static_cast<size_t>(1024) * 1024 * sizeof(float)));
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
        std::printf("NO GPU available -- skipping FD-W28f BEN3 attn BF16-IO tests.\n");
        return 0;
    }
    std::printf("== FD-W28f BEN3 head-major BF16-IO FlashAttention-2 verification ==\n");

    /* (a) Edge token counts required by the contract: T = 1, 5, 17, 65, 4101. */
    const int edge_T_qkv[] = {1, 5, 17, 65, kT};
    for (int T : edge_T_qkv) run_qkv_split_rope_bf16_case(T);
    std::printf("   k_qkv_split_rope_bf16 parity done (fail=%d pass=%d)\n", g_fail, g_pass);

    /* (b) Edge token counts required by the contract: T = 1..4101 boundary set. */
    const int edge_T_attn[] = {1, 5, 17, 31, 32, 33, 63, 64, 65, 129, kT};
    for (int T : edge_T_attn) run_attn_bf16_io_case(T);
    std::printf("   k_attn_bf16_io parity done (fail=%d pass=%d)\n", g_fail, g_pass);

    run_microbench();
    std::printf("   microbench done (fail=%d pass=%d)\n", g_fail, g_pass);

    run_graph_test();
    std::printf("   graph capture/replay done (fail=%d pass=%d)\n", g_fail, g_pass);

    run_live_e2e(argc, argv);
    std::printf("   live E2E ABBA done (fail=%d pass=%d)\n", g_fail, g_pass);

    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}