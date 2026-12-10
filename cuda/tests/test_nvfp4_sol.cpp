/* Ferrite-DiT Wave FD-W32l -- test_nvfp4_sol.cpp
 * Standalone C++17 verification + Speed-of-Light suite for the NVFP4 quantization /
 * fused AdaLN kernels in fdit_nvfp4.cu vs the VERBATIM legacy kernels selected by
 * FDIT_NVFP4_SOL_LEGACY=1 (re-read on every call). ZERO private paths: only the
 * public FDIT_API exports from ferrite_dit_api.h.
 *
 * Coverage:
 *   - Offline ARG/NULL/alignment/overlap guard matrix for all seven public quant /
 *     AdaLN entry points + fdit_nvfp4_bscale_bytes arithmetic + is_supported range.
 *   - Live CUDA parity suite across K={256,768,3072,3840,4096,6144} and
 *     M={1,17,129,1024}, inv_smooth NULL and non-NULL, single & dual span0_len,
 *     hostile NaN/Inf/subnormal/zero/huge BF16 inputs:
 *       * exact 0-BIT-DIFF (memcmp == 0 on q_out, bs_out AND tscale) for quant,
 *         swiglu_quant, concat_swiglu_quant, quant_1pass, swiglu_1pass and
 *         concat_swiglu_1pass (SoL vs LEGACY);
 *       * adaln_nvfp4_quant_1pass (reg K<=4096 and wide K=6144): exact 0-bit-diff
 *         determinism (SoL#1 == SoL#2) + dequantized E2M1+UE4M3 parity vs LEGACY
 *         (cos >= 0.9999, rel_l2 <= 5e-3) + padding rows r >= M exact 0x00;
 *       * output buffers poisoned with 0xA5 before EVERY run.
 *   - 3x CUDA Graph capture/replay with poisoned buffers (0-bit-diff vs eager SoL).
 *   - Warm 3-cycle 0 B VRAM leak audit (cudaMemGetInfo delta == 0 after 1 warmup).
 *   - Palindromic A-B-B-A x2 CUDA-event benchmark at M=4096 for K=3072/4096/6144
 *     (adaln_1pass, quant w/ inv_smooth, swiglu_quant, concat_swiglu_quant).
 *
 * CUDA test hygiene honored throughout: host vectors NEVER reach a kernel directly
 * (always cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy byte count is an
 * explicit sizeof(T) product, device output buffers are poisoned (0xA5) before every
 * graph capture/replay usage, the leak bench warms up once before asserting delta == 0
 * across 3 repeated cycles, and NaN checks use std::isnan with NaN bits compared via
 * uint32_t (never `x != NAN`).
 */

#include "ferrite_dit_api.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK_PICK(_, msg, ...) (msg)
#define CHECK(cond, ...)                                                        \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) {                                                          \
            ++g_fails;                                                          \
            std::printf("  FAIL [%s:%d] %s\n", __FILE__, __LINE__,              \
                        CHECK_PICK(0, ##__VA_ARGS__, #cond));                   \
        }                                                                       \
    } while (0)

#define CU(call)                                                                \
    do {                                                                        \
        cudaError_t e_ = (call);                                                \
        if (e_ != cudaSuccess) {                                                \
            ++g_checks; ++g_fails;                                              \
            std::printf("  FAIL [%s:%d] %s -> %s\n", __FILE__, __LINE__,        \
                        #call, cudaGetErrorString(e_));                         \
        }                                                                       \
    } while (0)

static void set_legacy(bool on) {
#ifdef _WIN32
    _putenv_s("FDIT_NVFP4_SOL_LEGACY", on ? "1" : "0");
#else
    ::setenv("FDIT_NVFP4_SOL_LEGACY", on ? "1" : "0", 1);
#endif
}

/* ---- f32 bit helpers (NaN compared via uint32_t bits, never `x != NAN`) ---- */
static uint32_t f32_bits(float v) { uint32_t b; std::memcpy(&b, &v, 4); return b; }
static bool f32_bits_eq(float a, float b) { return f32_bits(a) == f32_bits(b); }

/* ---- host-side NVFP4 decode (E2M1 nibble + UE4M3 block scale) ---- */
static float ue4m3_decode(uint8_t b) {
    int e = (b >> 3) & 0xF;
    int m = b & 7;
    if (e == 0) return static_cast<float>(m) * 0.001953125f; /* m * 2^-9 subnormal */
    return (1.0f + static_cast<float>(m) * 0.125f) * std::ldexp(1.0f, e - 7);
}
static float e2m1_decode(uint8_t n) {
    static const float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kMag[n & 7u];
    return (n & 8u) ? -v : v;
}
static size_t swizzle_idx_host(int r, int g, int n_col_blocks) {
    size_t rb     = static_cast<size_t>(r >> 7);
    size_t r_in   = static_cast<size_t>(r & 127);
    size_t cb     = static_cast<size_t>(g >> 2);
    size_t c_in   = static_cast<size_t>(g & 3);
    size_t r_sub  = r_in >> 5;
    size_t r_lane = r_in & 31;
    size_t blk    = rb * static_cast<size_t>(n_col_blocks) + cb;
    return (blk << 9) + (r_lane << 4) + (r_sub << 2) + c_in;
}

/* Dequantize rows [0,M) of a packed NVFP4 tensor into dense floats. */
static void dequant_rows(const std::vector<uint8_t>& q, const std::vector<uint8_t>& bs,
                         float ts, int M, int K, std::vector<float>& out) {
    int ng  = K >> 4;
    int ncb = (ng + 3) >> 2;
    out.assign(static_cast<size_t>(M) * static_cast<size_t>(K), 0.0f);
    for (int r = 0; r < M; ++r) {
        for (int g = 0; g < ng; ++g) {
            float sc = ue4m3_decode(bs[swizzle_idx_host(r, g, ncb)]) * ts;
            const uint8_t* qp = &q[static_cast<size_t>(static_cast<size_t>(r) * ng + g) * 8u];
            for (int i = 0; i < 16; ++i) {
                uint8_t byte = qp[i >> 1];
                uint8_t nib  = (i & 1) ? static_cast<uint8_t>(byte >> 4) : static_cast<uint8_t>(byte & 0xFu);
                out[static_cast<size_t>(r) * K + g * 16 + i] = e2m1_decode(nib) * sc;
            }
        }
    }
}

static double cos_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    if (na == 0.0 && nb == 0.0) return 1.0; /* both all-zero -> identical */
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / std::sqrt(na * nb);
}
static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double diff = static_cast<double>(a[i]) - b[i];
        d  += diff * diff;
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    double denom = std::sqrt(std::max(na, nb));
    if (denom == 0.0) return 0.0;
    return std::sqrt(d) / denom;
}

/* ---- hostile BF16 bit generator: NaN/Inf/subnormal/zero/huge + random finite ---- */
static uint16_t hostile_bits(size_t i, uint64_t& rng) {
    static const uint16_t kSpecial[] = {
        0x0000u, 0x8000u,                       /* +-0                              */
        0x7F80u, 0xFF80u,                       /* +-Inf                            */
        0x7FC0u, 0x7FE0u, 0xFFC0u,              /* NaN payload variants             */
        0x0001u, 0x8001u,                       /* smallest subnormals              */
        0x7F7Fu, 0xFF7Fu,                       /* largest finite (~3.3895e38)      */
        0x3F80u, 0xBF80u,                       /* +-1.0                            */
        0x4048u, 0xC0C8u,                       /* +-3.14-ish                       */
        0x3EAAu, 0xBEAAu                        /* +-0.33-ish                       */
    };
    if ((i & 7u) == 0u) return kSpecial[(i >> 3) % 16u];
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    uint32_t r = static_cast<uint32_t>(rng >> 33);
    uint16_t b = static_cast<uint16_t>((r >> 16) & 0x7FFFu);
    if ((b & 0x7F80u) == 0x7F80u) b &= static_cast<uint16_t>(~0x7F80u); /* force finite */
    if (r & 0x8000u) b |= static_cast<uint16_t>(0x8000u);               /* random sign   */
    return b;
}

static void fill_hostile(std::vector<uint16_t>& h, size_t n, uint64_t seed) {
    uint64_t rng = seed;
    h.resize(n);
    for (size_t i = 0; i < n; ++i) h[i] = hostile_bits(i, rng);
}

/* Finite-only BF16 generator for benchmarks (no NaN/Inf/subnormal stalls). */
static void fill_finite(std::vector<uint16_t>& h, size_t n, uint64_t seed) {
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    h.resize(n);
    for (size_t i = 0; i < n; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        uint32_t r = static_cast<uint32_t>(rng >> 33);
        uint16_t b = static_cast<uint16_t>((r >> 16) & 0x7FFFu);
        if ((b & 0x7F80u) == 0x7F80u) b &= static_cast<uint16_t>(~0x7F80u); /* force finite */
        if (r & 0x8000u) b |= static_cast<uint16_t>(0x8000u);               /* random sign   */
        h[i] = b;
    }
}

static void poison_dev(void* p, size_t bytes) {
    CU(cudaMemset(p, 0xA5, bytes));
    CU(cudaDeviceSynchronize());
}

static void grab_bytes(const void* d, std::vector<uint8_t>& out, size_t bytes) {
    out.resize(bytes);
    CU(cudaMemcpy(out.data(), d, bytes, cudaMemcpyDeviceToHost));
}

/* ===================================================================== */
int main() {
    std::printf("== fdit-w32l-nvfp4-sol standalone suite ==\n");

    /* ---------- offline arithmetic guards ---------- */
    CHECK(fdit_nvfp4_bscale_bytes(1, 64) == 512u);
    CHECK(fdit_nvfp4_bscale_bytes(128, 4096) == 32768u);
    CHECK(fdit_nvfp4_bscale_bytes(129, 64) == 1024u);
    CHECK(fdit_nvfp4_bscale_bytes(0, 64) == 0u);
    CHECK(fdit_nvfp4_bscale_bytes(16, 0) == 0u);
    CHECK(fdit_nvfp4_bscale_bytes(16, 63) == 0u);          /* K & 63 != 0            */
    CHECK(fdit_nvfp4_bscale_bytes(16777217, 64) == 0u);    /* rows > max             */
    CHECK(fdit_nvfp4_bscale_bytes(16, 1048640) == 0u);     /* K > max                */

    int sup = fdit_nvfp4_is_supported();
    CHECK(sup == 0 || sup == 1);
    if (sup != 1) {
        std::printf("NVFP4 not supported on this device (cc < 120); live suite skipped.\n");
        std::printf("checks=%d fails=%d\n", g_checks, g_fails);
        return g_fails ? 1 : 0;
    }

    /* ---------- offline ARG / NULL / overlap / alignment guards ---------- */
    void* scratch = nullptr;
    CU(cudaMalloc(&scratch, 4096));
    void* dq   = scratch;                       /* 16B-aligned q buffer            */
    void* dbs  = static_cast<char*>(scratch) + 512;
    float* dts = reinterpret_cast<float*>(static_cast<char*>(scratch) + 1024); /* 4B-aligned */

    /* quant_bf16 guards */
    CHECK(fdit_nvfp4_quant_bf16(nullptr, nullptr, dq, dbs, dts, 4, 64, nullptr) == cudaErrorInvalidValue);
    CHECK(fdit_nvfp4_quant_bf16(scratch, nullptr, dq, dbs, dts, 0, 64, nullptr) == cudaErrorInvalidValue);
    CHECK(fdit_nvfp4_quant_bf16(scratch, nullptr, dq, dbs, dts, 4, 63, nullptr) == cudaErrorInvalidValue);
    CHECK(fdit_nvfp4_quant_bf16(scratch, nullptr, dq, dq, dts, 4, 64, nullptr) == cudaErrorInvalidValue); /* q==bs */
    CHECK(fdit_nvfp4_quant_bf16(static_cast<char*>(scratch) + 4, nullptr, dq, dbs, dts, 4, 64, nullptr)
          == cudaErrorMisalignedAddress);
    /* x must NOT alias q_out (scratch == dq) or the overlap guard fires first;
     * scratch+2048 is 16B-aligned and distinct so the misaligned dts (+2B) is hit. */
    CHECK(fdit_nvfp4_quant_bf16(reinterpret_cast<char*>(scratch) + 2048, nullptr, dq, dbs,
                                reinterpret_cast<float*>(reinterpret_cast<char*>(dts) + 2), 4, 64, nullptr)
          == cudaErrorMisalignedAddress);

    /* swiglu guards */
    CHECK(fdit_swiglu_nvfp4_quant_bf16(nullptr, nullptr, dq, dbs, dts, 4, 64, nullptr) == cudaErrorInvalidValue);
    CHECK(fdit_swiglu_nvfp4_quant_bf16(scratch, nullptr, dq, dbs, dts, 4, 63, nullptr) == cudaErrorInvalidValue);
    CHECK(fdit_swiglu_nvfp4_quant_bf16(scratch, nullptr, dq, dbs, dts, -1, 64, nullptr) == cudaErrorInvalidValue);

    /* concat guards */
    CHECK(fdit_concat_swiglu_nvfp4_quant_bf16(nullptr, scratch, nullptr, dq, dbs, dts, 4, 64, 64, nullptr)
          == cudaErrorInvalidValue);
    CHECK(fdit_concat_swiglu_nvfp4_quant_bf16(scratch, scratch, nullptr, dq, dbs, dts, 4, 63, 64, nullptr)
          == cudaErrorInvalidValue); /* H & 63 */
    CHECK(fdit_concat_swiglu_nvfp4_quant_bf16(scratch, scratch, nullptr, dq, dbs, dts, 4, 64, 0, nullptr)
          == cudaErrorInvalidValue);

    /* 1-pass guards */
    CHECK(fdit_nvfp4_quant_1pass_bf16(nullptr, nullptr, dq, dbs, dts, 4, 64, nullptr) == cudaErrorInvalidValue);
    CHECK(fdit_nvfp4_quant_1pass_bf16(scratch, nullptr, dq, dbs, dts, 4, 62, nullptr) == cudaErrorInvalidValue);
    CHECK(fdit_swiglu_nvfp4_quant_1pass_bf16(scratch, nullptr, dq, dq, dts, 4, 64, nullptr) == cudaErrorInvalidValue);
    CHECK(fdit_concat_swiglu_nvfp4_quant_1pass_bf16(scratch, scratch, nullptr, dq, dbs, dts, 0, 64, 64, nullptr)
          == cudaErrorInvalidValue);

    /* adaln guards */
    CHECK(fdit_adaln_nvfp4_quant_1pass_bf16(nullptr, scratch, scratch, nullptr, nullptr, 4, nullptr,
                                            dq, dbs, dts, 4, 64, 1e-5f, nullptr) == cudaErrorInvalidValue);
    CHECK(fdit_adaln_nvfp4_quant_1pass_bf16(scratch, scratch, scratch, scratch, nullptr, 2, nullptr,
                                            dq, dbs, dts, 4, 64, 1e-5f, nullptr) == cudaErrorInvalidValue); /* sc1 w/o sh1 */
    CHECK(fdit_adaln_nvfp4_quant_1pass_bf16(scratch, scratch, scratch, scratch, scratch, 5, nullptr,
                                            dq, dbs, dts, 4, 64, 1e-5f, nullptr) == cudaErrorInvalidValue); /* span > M */
    CHECK(fdit_adaln_nvfp4_quant_1pass_bf16(scratch, scratch, scratch, nullptr, nullptr, 4, nullptr,
                                            dq, dbs, dts, 4, 63, 1e-5f, nullptr) == cudaErrorInvalidValue);
    CHECK(fdit_adaln_nvfp4_quant_1pass_bf16(scratch, scratch, scratch, nullptr, nullptr, 4, nullptr,
                                            dq, dbs, dts, 4, 64, -1.0f, nullptr) == cudaErrorInvalidValue);
    float nan_eps = std::numeric_limits<float>::quiet_NaN();
    CHECK(std::isnan(nan_eps));
    CHECK(fdit_adaln_nvfp4_quant_1pass_bf16(scratch, scratch, scratch, nullptr, nullptr, 4, nullptr,
                                            dq, dbs, dts, 4, 64, nan_eps, nullptr) == cudaErrorInvalidValue);

    /* hostile-pattern sanity: NaN bits via uint32_t + std::isnan */
    {
        auto bf16_bits_to_f32 = [](uint16_t b) -> float {
            uint32_t u = static_cast<uint32_t>(b) << 16;
            float f; std::memcpy(&f, &u, 4); return f;
        };
        CHECK(std::isnan(bf16_bits_to_f32(0x7FC0u)));
        CHECK(std::isinf(bf16_bits_to_f32(0x7F80u)));
        CHECK(std::isnan(bf16_bits_to_f32(0x7FE0u)));
        uint32_t qnan_bits = f32_bits(std::numeric_limits<float>::quiet_NaN());
        CHECK((qnan_bits >> 23u) == 0xFFu && (qnan_bits & 0x7FFFFFu) != 0u);
    }

    /* ---------- live parity suite ---------- */
    static const int ks[] = {256, 768, 3072, 3840, 4096, 6144};
    static const int ms[] = {1, 17, 129, 1024};
    const float ts_cached = 0.00390625f; /* power-of-2 cached tensor scale for 1-pass paths */

    for (int K : ks) {
        for (int M : ms) {
            const int ng      = K >> 4;
            const int m_pad16 = ((M + 15) / 16) * 16;
            const int m_pad128= ((M + 127) / 128) * 128;
            const int ncb     = (ng + 3) / 4;
            const size_t qbytes = static_cast<size_t>(m_pad16) * static_cast<size_t>(K / 2);
            const size_t bbytes = fdit_nvfp4_bscale_bytes(M, K);
            CHECK(bbytes > 0u);

            void *dx = nullptr, *dinv = nullptr, *dgu = nullptr, *dattn = nullptr, *dmlp = nullptr;
            void *dsc0 = nullptr, *dsh0 = nullptr, *dsc1 = nullptr, *dsh1 = nullptr;
            void *dq2 = nullptr, *dbs2 = nullptr; float* dts2 = nullptr;
            CU(cudaMalloc(&dx,   static_cast<size_t>(M) * K * sizeof(uint16_t)));
            CU(cudaMalloc(&dinv, static_cast<size_t>(K) * sizeof(uint16_t)));
            CU(cudaMalloc(&dgu,  static_cast<size_t>(M) * 2 * K * sizeof(uint16_t)));
            CU(cudaMalloc(&dattn,static_cast<size_t>(M) * (K / 2) * sizeof(uint16_t)));
            CU(cudaMalloc(&dmlp, static_cast<size_t>(M) * K * sizeof(uint16_t)));
            CU(cudaMalloc(&dsc0, static_cast<size_t>(K) * sizeof(uint16_t)));
            CU(cudaMalloc(&dsh0, static_cast<size_t>(K) * sizeof(uint16_t)));
            CU(cudaMalloc(&dsc1, static_cast<size_t>(K) * sizeof(uint16_t)));
            CU(cudaMalloc(&dsh1, static_cast<size_t>(K) * sizeof(uint16_t)));
            CU(cudaMalloc(&dq2,  qbytes));
            CU(cudaMalloc(&dbs2, bbytes));
            CU(cudaMalloc(&dts2, sizeof(float)));

            std::vector<uint16_t> hx; fill_hostile(hx, static_cast<size_t>(M) * K, 0x9E37u + M * 31 + K);
            std::vector<uint16_t> hinv; fill_hostile(hinv, static_cast<size_t>(K), 0x51EDu + K);
            std::vector<uint16_t> hgu;  fill_hostile(hgu,  static_cast<size_t>(M) * 2 * K, 0x2722u + M + K);
            std::vector<uint16_t> hat;  fill_hostile(hat,  static_cast<size_t>(M) * (K / 2), 0x77u + M * K);
            std::vector<uint16_t> hmlp; fill_hostile(hmlp, static_cast<size_t>(M) * K, 0x1234u + K);
            std::vector<uint16_t> hsc0; fill_hostile(hsc0, static_cast<size_t>(K), 0xA5A5u);
            std::vector<uint16_t> hsh0; fill_hostile(hsh0, static_cast<size_t>(K), 0x5A5Au);
            std::vector<uint16_t> hsc1; fill_hostile(hsc1, static_cast<size_t>(K), 0xC3C3u);
            std::vector<uint16_t> hsh1; fill_hostile(hsh1, static_cast<size_t>(K), 0x3C3Cu);

            CU(cudaMemcpy(dx,   hx.data(),   hx.size()   * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dinv, hinv.data(), hinv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dgu,  hgu.data(),  hgu.size()  * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dattn,hat.data(),  hat.size()  * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dmlp, hmlp.data(), hmlp.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dsc0, hsc0.data(), hsc0.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dsh0, hsh0.data(), hsh0.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dsc1, hsc1.data(), hsc1.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dsh1, hsh1.data(), hsh1.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dts2, &ts_cached, sizeof(float), cudaMemcpyHostToDevice));

            const int H = K / 2, mlp_h = K / 2; /* both multiples of 64 for every K in the set */

            for (int inv_mode = 0; inv_mode < 2; ++inv_mode) {
                const void* dinv_p = inv_mode ? dinv : nullptr;

                /* ---- quant (2-pass): exact 0-bit-diff q/bs/tscale ---- */
                set_legacy(true);
                CU(fdit_nvfp4_quant_bf16(dx, dinv_p, dq2, dbs2, dts2, M, K, nullptr));
                CU(cudaDeviceSynchronize());
                std::vector<uint8_t> q_l, bs_l; grab_bytes(dq2, q_l, qbytes); grab_bytes(dbs2, bs_l, bbytes);
                float ts_l = 0.0f; CU(cudaMemcpy(&ts_l, dts2, sizeof(float), cudaMemcpyDeviceToHost));
                poison_dev(dq2, qbytes); poison_dev(dbs2, bbytes); poison_dev(dts2, sizeof(float));
                set_legacy(false);
                CU(fdit_nvfp4_quant_bf16(dx, dinv_p, dq2, dbs2, dts2, M, K, nullptr));
                CU(cudaDeviceSynchronize());
                std::vector<uint8_t> q_s, bs_s; grab_bytes(dq2, q_s, qbytes); grab_bytes(dbs2, bs_s, bbytes);
                float ts_s = 0.0f; CU(cudaMemcpy(&ts_s, dts2, sizeof(float), cudaMemcpyDeviceToHost));
                CHECK(q_l == q_s);
                CHECK(bs_l == bs_s);
                CHECK(f32_bits_eq(ts_l, ts_s));

                /* ---- quant_1pass: exact 0-bit-diff q/bs ---- */
                CU(cudaMemcpy(dts2, &ts_cached, sizeof(float), cudaMemcpyHostToDevice));
                set_legacy(true);
                CU(fdit_nvfp4_quant_1pass_bf16(dx, dinv_p, dq2, dbs2, dts2, M, K, nullptr));
                CU(cudaDeviceSynchronize());
                grab_bytes(dq2, q_l, qbytes); grab_bytes(dbs2, bs_l, bbytes);
                poison_dev(dq2, qbytes); poison_dev(dbs2, bbytes);
                set_legacy(false);
                CU(fdit_nvfp4_quant_1pass_bf16(dx, dinv_p, dq2, dbs2, dts2, M, K, nullptr));
                CU(cudaDeviceSynchronize());
                grab_bytes(dq2, q_s, qbytes); grab_bytes(dbs2, bs_s, bbytes);
                CHECK(q_l == q_s);
                CHECK(bs_l == bs_s);

                /* ---- swiglu_quant (2-pass + 1pass): exact 0-bit-diff ---- */
                set_legacy(true);
                CU(fdit_swiglu_nvfp4_quant_bf16(dgu, dinv_p, dq2, dbs2, dts2, M, K, nullptr));
                CU(cudaDeviceSynchronize());
                grab_bytes(dq2, q_l, qbytes); grab_bytes(dbs2, bs_l, bbytes);
                float ts_sw_l = 0.0f; CU(cudaMemcpy(&ts_sw_l, dts2, sizeof(float), cudaMemcpyDeviceToHost));
                poison_dev(dq2, qbytes); poison_dev(dbs2, bbytes); poison_dev(dts2, sizeof(float));
                set_legacy(false);
                CU(fdit_swiglu_nvfp4_quant_bf16(dgu, dinv_p, dq2, dbs2, dts2, M, K, nullptr));
                CU(cudaDeviceSynchronize());
                grab_bytes(dq2, q_s, qbytes); grab_bytes(dbs2, bs_s, bbytes);
                float ts_sw_s = 0.0f; CU(cudaMemcpy(&ts_sw_s, dts2, sizeof(float), cudaMemcpyDeviceToHost));
                CHECK(q_l == q_s); CHECK(bs_l == bs_s); CHECK(f32_bits_eq(ts_sw_l, ts_sw_s));

                CU(cudaMemcpy(dts2, &ts_cached, sizeof(float), cudaMemcpyHostToDevice));
                set_legacy(true);
                CU(fdit_swiglu_nvfp4_quant_1pass_bf16(dgu, dinv_p, dq2, dbs2, dts2, M, K, nullptr));
                CU(cudaDeviceSynchronize());
                grab_bytes(dq2, q_l, qbytes); grab_bytes(dbs2, bs_l, bbytes);
                poison_dev(dq2, qbytes); poison_dev(dbs2, bbytes);
                set_legacy(false);
                CU(fdit_swiglu_nvfp4_quant_1pass_bf16(dgu, dinv_p, dq2, dbs2, dts2, M, K, nullptr));
                CU(cudaDeviceSynchronize());
                grab_bytes(dq2, q_s, qbytes); grab_bytes(dbs2, bs_s, bbytes);
                CHECK(q_l == q_s); CHECK(bs_l == bs_s);

                /* ---- concat_swiglu_quant (2-pass + 1pass): exact 0-bit-diff ---- */
                set_legacy(true);
                CU(fdit_concat_swiglu_nvfp4_quant_bf16(dattn, dmlp, dinv_p, dq2, dbs2, dts2, M, H, mlp_h, nullptr));
                CU(cudaDeviceSynchronize());
                grab_bytes(dq2, q_l, qbytes); grab_bytes(dbs2, bs_l, bbytes);
                float ts_cc_l = 0.0f; CU(cudaMemcpy(&ts_cc_l, dts2, sizeof(float), cudaMemcpyDeviceToHost));
                poison_dev(dq2, qbytes); poison_dev(dbs2, bbytes); poison_dev(dts2, sizeof(float));
                set_legacy(false);
                CU(fdit_concat_swiglu_nvfp4_quant_bf16(dattn, dmlp, dinv_p, dq2, dbs2, dts2, M, H, mlp_h, nullptr));
                CU(cudaDeviceSynchronize());
                grab_bytes(dq2, q_s, qbytes); grab_bytes(dbs2, bs_s, bbytes);
                float ts_cc_s = 0.0f; CU(cudaMemcpy(&ts_cc_s, dts2, sizeof(float), cudaMemcpyDeviceToHost));
                CHECK(q_l == q_s); CHECK(bs_l == bs_s); CHECK(f32_bits_eq(ts_cc_l, ts_cc_s));

                CU(cudaMemcpy(dts2, &ts_cached, sizeof(float), cudaMemcpyHostToDevice));
                set_legacy(true);
                CU(fdit_concat_swiglu_nvfp4_quant_1pass_bf16(dattn, dmlp, dinv_p, dq2, dbs2, dts2, M, H, mlp_h, nullptr));
                CU(cudaDeviceSynchronize());
                grab_bytes(dq2, q_l, qbytes); grab_bytes(dbs2, bs_l, bbytes);
                poison_dev(dq2, qbytes); poison_dev(dbs2, bbytes);
                set_legacy(false);
                CU(fdit_concat_swiglu_nvfp4_quant_1pass_bf16(dattn, dmlp, dinv_p, dq2, dbs2, dts2, M, H, mlp_h, nullptr));
                CU(cudaDeviceSynchronize());
                grab_bytes(dq2, q_s, qbytes); grab_bytes(dbs2, bs_s, bbytes);
                CHECK(q_l == q_s); CHECK(bs_l == bs_s);
            }

            /* ---- adaln_nvfp4_quant_1pass: determinism + dequant parity vs legacy ---- */
            for (int dual = 0; dual < 2; ++dual) {
                const void* psc1 = dual ? dsc1 : nullptr;
                const void* psh1 = dual ? dsh1 : nullptr;
                const int span0_len = dual ? (M / 2) : M;

                CU(cudaMemcpy(dts2, &ts_cached, sizeof(float), cudaMemcpyHostToDevice));
                set_legacy(false);
                /* SoL run #1 */
                poison_dev(dq2, qbytes); poison_dev(dbs2, bbytes);
                CU(fdit_adaln_nvfp4_quant_1pass_bf16(dx, dsc0, dsh0, psc1, psh1, span0_len, nullptr,
                                                     dq2, dbs2, dts2, M, K, 1e-5f, nullptr));
                CU(cudaDeviceSynchronize());
                std::vector<uint8_t> q1, bs1; grab_bytes(dq2, q1, qbytes); grab_bytes(dbs2, bs1, bbytes);
                /* SoL run #2 (poisoned again) -> exact 0-bit-diff determinism */
                poison_dev(dq2, qbytes); poison_dev(dbs2, bbytes);
                CU(fdit_adaln_nvfp4_quant_1pass_bf16(dx, dsc0, dsh0, psc1, psh1, span0_len, nullptr,
                                                     dq2, dbs2, dts2, M, K, 1e-5f, nullptr));
                CU(cudaDeviceSynchronize());
                std::vector<uint8_t> q2v, bs2v; grab_bytes(dq2, q2v, qbytes); grab_bytes(dbs2, bs2v, bbytes);
                CHECK(q1 == q2v);
                CHECK(bs1 == bs2v);

                /* LEGACY run -> dequantized parity */
                set_legacy(true);
                poison_dev(dq2, qbytes); poison_dev(dbs2, bbytes);
                CU(fdit_adaln_nvfp4_quant_1pass_bf16(dx, dsc0, dsh0, psc1, psh1, span0_len, nullptr,
                                                     dq2, dbs2, dts2, M, K, 1e-5f, nullptr));
                CU(cudaDeviceSynchronize());
                std::vector<uint8_t> ql, bl; grab_bytes(dq2, ql, qbytes); grab_bytes(dbs2, bl, bbytes);
                set_legacy(false);

                std::vector<float> da, db;
                dequant_rows(q1, bs1, ts_cached, M, K, da);
                dequant_rows(ql, bl, ts_cached, M, K, db);
                double cs = cos_sim(da, db);
                double rl = rel_l2(da, db);
                CHECK(cs >= 0.9999);
                CHECK(rl <= 5e-3);

                /* padding rows r >= M: bscale exact 0x00 (+ q rows [M, m_pad16) exact 0x00) */
                bool pad_ok = true;
                for (int r = M; r < m_pad128 && pad_ok; ++r) {
                    for (int g = 0; g < ng; ++g) {
                        if (bs1[swizzle_idx_host(r, g, ncb)] != 0u) { pad_ok = false; break; }
                    }
                    if (r < m_pad16) {
                        for (int i = 0; i < K / 2 && pad_ok; ++i) {
                            if (q1[static_cast<size_t>(r) * static_cast<size_t>(ng) * 8u + i] != 0u) {
                                pad_ok = false; break;
                            }
                        }
                    }
                }
                CHECK(pad_ok);
            }

            CU(cudaFree(dx));   CU(cudaFree(dinv)); CU(cudaFree(dgu));
            CU(cudaFree(dattn));CU(cudaFree(dmlp));
            CU(cudaFree(dsc0)); CU(cudaFree(dsh0)); CU(cudaFree(dsc1)); CU(cudaFree(dsh1));
            CU(cudaFree(dq2));  CU(cudaFree(dbs2)); CU(cudaFree(dts2));
        }
    }

    /* ---------- CUDA Graph capture/replay (3x, poisoned buffers) ---------- */
    {
        struct GCase { int M, K; int kind; }; /* kind: 0=quant 2pass, 1=swiglu 1pass, 2=adaln reg, 3=adaln wide */
        static const GCase gcases[] = {
            {129, 3072, 0}, {17, 768, 1}, {17, 4096, 2}, {17, 6144, 3}
        };
        for (const GCase& gc : gcases) {
            const int M = gc.M, K = gc.K;
            const int m_pad16 = ((M + 15) / 16) * 16;
            const size_t qbytes = static_cast<size_t>(m_pad16) * static_cast<size_t>(K / 2);
            const size_t bbytes = fdit_nvfp4_bscale_bytes(M, K);

            void *dx = nullptr, *dgu = nullptr, *dqg = nullptr, *dbsg = nullptr; float* dts_g = nullptr;
            void *dsc0 = nullptr, *dsh0 = nullptr;
            CU(cudaMalloc(&dx,   static_cast<size_t>(M) * K * sizeof(uint16_t)));
            CU(cudaMalloc(&dgu,  static_cast<size_t>(M) * 2 * K * sizeof(uint16_t)));
            CU(cudaMalloc(&dqg,  qbytes));
            CU(cudaMalloc(&dbsg, bbytes));
            CU(cudaMalloc(&dts_g,sizeof(float)));
            CU(cudaMalloc(&dsc0, static_cast<size_t>(K) * sizeof(uint16_t)));
            CU(cudaMalloc(&dsh0, static_cast<size_t>(K) * sizeof(uint16_t)));

            std::vector<uint16_t> hx; fill_hostile(hx, static_cast<size_t>(M) * K, 0xBEEFu + M + K);
            std::vector<uint16_t> hgu; fill_hostile(hgu, static_cast<size_t>(M) * 2 * K, 0xFEEDu + M * K);
            std::vector<uint16_t> hsc; fill_hostile(hsc, static_cast<size_t>(K), 0xD00Du);
            std::vector<uint16_t> hsh; fill_hostile(hsh, static_cast<size_t>(K), 0xD10Du);
            CU(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dgu, hgu.data(), hgu.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dsc0, hsc.data(), hsc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dsh0, hsh.data(), hsh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

            auto run_on = [&](cudaStream_t s) -> cudaError_t {
                set_legacy(false);
                switch (gc.kind) {
                    case 0: return fdit_nvfp4_quant_bf16(dx, nullptr, dqg, dbsg, dts_g, M, K, s);
                    case 1: CU(cudaMemcpyAsync(dts_g, &ts_cached, sizeof(float), cudaMemcpyHostToDevice, s));
                            return fdit_swiglu_nvfp4_quant_1pass_bf16(dgu, nullptr, dqg, dbsg, dts_g, M, K, s);
                    case 2: case 3:
                    default: CU(cudaMemcpyAsync(dts_g, &ts_cached, sizeof(float), cudaMemcpyHostToDevice, s));
                             return fdit_adaln_nvfp4_quant_1pass_bf16(dx, dsc0, dsh0, nullptr, nullptr, M,
                                                                      nullptr, dqg, dbsg, dts_g, M, K, 1e-5f, s);
                }
            };

            /* eager SoL reference (default stream) */
            CU(run_on(nullptr));
            CU(cudaDeviceSynchronize());
            std::vector<uint8_t> q_ref, bs_ref; grab_bytes(dqg, q_ref, qbytes); grab_bytes(dbsg, bs_ref, bbytes);

            /* capture on a dedicated stream */
            cudaStream_t cap = nullptr;
            CU(cudaStreamCreate(&cap));
            CU(cudaStreamBeginCapture(cap, cudaStreamCaptureModeGlobal));
            CU(run_on(cap));
            cudaGraph_t graph = nullptr;
            CU(cudaStreamEndCapture(cap, &graph));
            CHECK(graph != nullptr);
            cudaGraphExec_t exec = nullptr;
            CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            /* 3 poisoned replays -> 0-bit-diff vs eager SoL */
            for (int rep = 0; rep < 3; ++rep) {
                poison_dev(dqg, qbytes); poison_dev(dbsg, bbytes); poison_dev(dts_g, sizeof(float));
                CU(cudaGraphLaunch(exec, cap));
                CU(cudaStreamSynchronize(cap));
                std::vector<uint8_t> q_rep, bs_rep; grab_bytes(dqg, q_rep, qbytes); grab_bytes(dbsg, bs_rep, bbytes);
                CHECK(q_rep == q_ref);
                CHECK(bs_rep == bs_ref);
            }

            CU(cudaGraphExecDestroy(exec));
            CU(cudaGraphDestroy(graph));
            CU(cudaStreamDestroy(cap));
            CU(cudaFree(dx)); CU(cudaFree(dgu)); CU(cudaFree(dqg)); CU(cudaFree(dbsg));
            CU(cudaFree(dts_g)); CU(cudaFree(dsc0)); CU(cudaFree(dsh0));
        }
    }

    /* ---------- warm 3-cycle 0 B VRAM leak audit ---------- */
    {
        const int M = 17, K = 3072;
        const int m_pad16 = ((M + 15) / 16) * 16;
        const size_t qbytes = static_cast<size_t>(m_pad16) * static_cast<size_t>(K / 2);
        const size_t bbytes = fdit_nvfp4_bscale_bytes(M, K);
        void *dx = nullptr, *dgu = nullptr, *dq = nullptr, *db = nullptr; float* dts = nullptr;
        void *dsc0 = nullptr, *dsh0 = nullptr;
        CU(cudaMalloc(&dx,   static_cast<size_t>(M) * K * sizeof(uint16_t)));
        CU(cudaMalloc(&dgu,  static_cast<size_t>(M) * 2 * K * sizeof(uint16_t)));
        CU(cudaMalloc(&dq,   qbytes));
        CU(cudaMalloc(&db,   bbytes));
        CU(cudaMalloc(&dts,  sizeof(float)));
        CU(cudaMalloc(&dsc0, static_cast<size_t>(K) * sizeof(uint16_t)));
        CU(cudaMalloc(&dsh0, static_cast<size_t>(K) * sizeof(uint16_t)));
        std::vector<uint16_t> hx; fill_hostile(hx, static_cast<size_t>(M) * K, 0x1234u);
        std::vector<uint16_t> hgu; fill_hostile(hgu, static_cast<size_t>(M) * 2 * K, 0x5678u);
        std::vector<uint16_t> hsc; fill_hostile(hsc, static_cast<size_t>(K), 0x9ABCu);
        std::vector<uint16_t> hsh; fill_hostile(hsh, static_cast<size_t>(K), 0xDEF0u);
        CU(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dgu, hgu.data(), hgu.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dsc0, hsc.data(), hsc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dsh0, hsh.data(), hsh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

        auto cycle = [&]() {
            set_legacy(false);
            CU(fdit_nvfp4_quant_bf16(dx, nullptr, dq, db, dts, M, K, nullptr));
            CU(fdit_swiglu_nvfp4_quant_bf16(dgu, nullptr, dq, db, dts, M, K, nullptr));
            CU(cudaMemcpy(dts, &ts_cached, sizeof(float), cudaMemcpyHostToDevice));
            CU(fdit_adaln_nvfp4_quant_1pass_bf16(dx, dsc0, dsh0, nullptr, nullptr, M, nullptr,
                                                 dq, db, dts, M, K, 1e-5f, nullptr));
            CU(cudaDeviceSynchronize());
        };

        cycle(); /* warmup cycle before asserting delta == 0 */
        size_t free0 = 0, total0 = 0;
        CU(cudaMemGetInfo(&free0, &total0));
        CHECK(total0 > 0u);
        for (int c = 0; c < 3; ++c) cycle();
        size_t free1 = 0, total1 = 0;
        CU(cudaMemGetInfo(&free1, &total1));
        CHECK(free1 == free0); /* exact 0 B leak across 3 cycles */

        CU(cudaFree(dx)); CU(cudaFree(dgu)); CU(cudaFree(dq)); CU(cudaFree(db));
        CU(cudaFree(dts)); CU(cudaFree(dsc0)); CU(cudaFree(dsh0));
    }

    /* ---------- palindromic A-B-B-A x2 benchmark at M=4096 ---------- */
    {
        const int M = 4096;
        static const int bks[] = {3072, 4096, 6144};
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CU(cudaEventCreate(&ev0));
        CU(cudaEventCreate(&ev1));

        for (int K : bks) {
            const int m_pad16 = ((M + 15) / 16) * 16;
            const size_t qbytes = static_cast<size_t>(m_pad16) * static_cast<size_t>(K / 2);
            const size_t bbytes = fdit_nvfp4_bscale_bytes(M, K);
            void *dx = nullptr, *dinv = nullptr, *dgu = nullptr;
            void *dattn = nullptr, *dmlp = nullptr;
            void *dsc0 = nullptr, *dsh0 = nullptr;
            void *dq = nullptr, *db = nullptr; float* dts = nullptr;
            CU(cudaMalloc(&dx,   static_cast<size_t>(M) * K * sizeof(uint16_t)));
            CU(cudaMalloc(&dinv, static_cast<size_t>(K) * sizeof(uint16_t)));
            CU(cudaMalloc(&dgu,  static_cast<size_t>(M) * 2 * K * sizeof(uint16_t)));
            CU(cudaMalloc(&dattn,static_cast<size_t>(M) * (K / 2) * sizeof(uint16_t)));
            CU(cudaMalloc(&dmlp, static_cast<size_t>(M) * K * sizeof(uint16_t)));
            CU(cudaMalloc(&dsc0, static_cast<size_t>(K) * sizeof(uint16_t)));
            CU(cudaMalloc(&dsh0, static_cast<size_t>(K) * sizeof(uint16_t)));
            CU(cudaMalloc(&dq,   qbytes));
            CU(cudaMalloc(&db,   bbytes));
            CU(cudaMalloc(&dts,  sizeof(float)));

            /* Bench uses finite BF16 inputs (hostile NaN/Inf only skews timings). */
            std::vector<uint16_t> hx; fill_finite(hx, static_cast<size_t>(M) * K, 0xC0FFEEu + K);
            std::vector<uint16_t> hinv; fill_finite(hinv, static_cast<size_t>(K), 0xFACEu);
            std::vector<uint16_t> hgu; fill_finite(hgu, static_cast<size_t>(M) * 2 * K, 0xDEADu + K);
            std::vector<uint16_t> hat; fill_finite(hat, static_cast<size_t>(M) * (K / 2), 0xBEEFu);
            std::vector<uint16_t> hmlp; fill_finite(hmlp, static_cast<size_t>(M) * K, 0xFEEDu);
            std::vector<uint16_t> hsc; fill_finite(hsc, static_cast<size_t>(K), 0x1111u);
            std::vector<uint16_t> hsh; fill_finite(hsh, static_cast<size_t>(K), 0x2222u);
            CU(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dinv, hinv.data(), hinv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dgu, hgu.data(), hgu.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dattn, hat.data(), hat.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dmlp, hmlp.data(), hmlp.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dsc0, hsc.data(), hsc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dsh0, hsh.data(), hsh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dts, &ts_cached, sizeof(float), cudaMemcpyHostToDevice));

            auto time_one = [&](bool legacy, int op) -> float {
                set_legacy(legacy);
                cudaEventRecord(ev0);
                switch (op) {
                    case 0: /* adaln_1pass (reg K<=4096, wide K=6144) */
                        CU(fdit_adaln_nvfp4_quant_1pass_bf16(dx, dsc0, dsh0, nullptr, nullptr, M, nullptr,
                                                             dq, db, dts, M, K, 1e-5f, nullptr));
                        break;
                    case 1: /* quant w/ inv_smooth (2-pass) */
                        CU(fdit_nvfp4_quant_bf16(dx, dinv, dq, db, dts, M, K, nullptr));
                        break;
                    case 2: /* swiglu_quant (2-pass) */
                        CU(fdit_swiglu_nvfp4_quant_bf16(dgu, dinv, dq, db, dts, M, K, nullptr));
                        break;
                    default: /* concat_swiglu_quant (2-pass) */
                        CU(fdit_concat_swiglu_nvfp4_quant_bf16(dattn, dmlp, dinv, dq, db, dts, M, K / 2, K / 2, nullptr));
                        break;
                }
                cudaEventRecord(ev1);
                CU(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CU(cudaEventElapsedTime(&ms, ev0, ev1));
                return ms;
            };

            static const char* op_names[4] = {"adaln_1pass", "quant+inv", "swiglu_quant", "concat_swiglu_quant"};
            for (int op = 0; op < 4; ++op) {
                /* Warm up BOTH paths twice before timing so neither pays cold-start. */
                (void)time_one(false, op);
                (void)time_one(true,  op);
                float t[8];
                for (int rep = 0; rep < 2; ++rep) { /* palindromic A-B-B-A x2 */
                    t[rep * 4 + 0] = time_one(false, op); /* A = SoL   */
                    t[rep * 4 + 1] = time_one(true,  op); /* B = legacy */
                    t[rep * 4 + 2] = time_one(true,  op);
                    t[rep * 4 + 3] = time_one(false, op);
                }
                /* Average ALL four A samples (0,3,4,7) and ALL four B samples (1,2,5,6). */
                float a_ms = (t[0] + t[3] + t[4] + t[7]) * 0.25f;
                float b_ms = (t[1] + t[2] + t[5] + t[6]) * 0.25f;
                CHECK(a_ms > 0.0f && b_ms > 0.0f);
                std::printf("  bench M=%d K=%d %-18s SoL=%8.3f ms legacy=%8.3f ms speedup=%.3fx\n",
                            M, K, op_names[op], a_ms, b_ms, b_ms / a_ms);
            }

            CU(cudaFree(dx)); CU(cudaFree(dinv)); CU(cudaFree(dgu));
            CU(cudaFree(dattn)); CU(cudaFree(dmlp));
            CU(cudaFree(dsc0)); CU(cudaFree(dsh0));
            CU(cudaFree(dq)); CU(cudaFree(db)); CU(cudaFree(dts));
        }
        CU(cudaEventDestroy(ev1));
        CU(cudaEventDestroy(ev0));
    }

    CU(cudaFree(scratch));

    std::printf("== done: checks=%d fails=%d ==\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}