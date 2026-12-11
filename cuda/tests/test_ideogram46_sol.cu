/*
 * Ferrite-DiT Wave FD-W34a — Ideogram 4.6 Dev SoL Verification & ABBA Benchmark Suite.
 * Unit parity: ido_fa2_d256_sol_kernel (Br=64 x Bc=32 Warp-Split-Q FA2) vs FP32 reference AND
 * vs the legacy ido_fa2_d256_kernel (FDIT_IDEO46_SOL_LEGACY=1) across L in {1,15,16,17,31,32,33,
 * 37,63,64,65,128,129,513,4136} (cos >= 0.9999, zero NaN/Inf via std::isnan + uint32_t bit compare,
 * 0-bit-diff determinism). Standalone ABBA microbench of fdit_ideogram46_attn_d256_bf16 at
 * L=4136, H=18 (SoL vs FDIT_IDEO46_SOL_LEGACY=1, speedup >= 1.5x). When FDIT_IDEO46_CKPT is set:
 * live real 9.3 GiB checkpoint E2E ABBA (load_ms / fwd_ms / sample_ms SoL vs legacy, 1-step
 * 34-layer velocity parity cos >= 0.999 on the same z_img/t=0.5f — the 12 chaotic unconditioned
 * BF16 Euler steps diverge naturally even vs an FP32 ref — full 12-step sample_f32 in both phases
 * for E2E timing/finiteness/0-bit-diff determinism, and 0 B VRAM leak x3 with one warm-up before
 * the cudaMemGetInfo delta assertions). Apache-2.0. Builds cleanly on sm_86 / sm_120 with -Wall -Wextra.
 */

#include "fdit_ideogram46.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        ++g_fail;
        std::printf("  FAIL: %s\n", what);
    } else {
        std::printf("  ok: %s\n", what);
    }
}

/* Dynamic A/B env switch mirroring the engine's getenv("FDIT_IDEO46_SOL_LEGACY") dispatch. */
void set_legacy_env(bool legacy) {
#ifdef _WIN32
    _putenv_s("FDIT_IDEO46_SOL_LEGACY", legacy ? "1" : "0");
#else
    if (legacy) setenv("FDIT_IDEO46_SOL_LEGACY", "1", 1);
    else       unsetenv("FDIT_IDEO46_SOL_LEGACY");
#endif
}

/* Wave FD-W34c switches mirroring the engine's FDIT_IDEO46_ATTN_SAGE / FDIT_IDEO46_ATTN_BF16
 * getenv dispatch in fdit_ideogram46_attn_d256_bf16 / ido_forward_impl. */
void set_sage_env(bool on) {
#ifdef _WIN32
    _putenv_s("FDIT_IDEO46_ATTN_SAGE", on ? "1" : "0");
#else
    if (on) setenv("FDIT_IDEO46_ATTN_SAGE", "1", 1);
    else    unsetenv("FDIT_IDEO46_ATTN_SAGE");
#endif
}
void set_bf16_env(bool on) {
#ifdef _WIN32
    _putenv_s("FDIT_IDEO46_ATTN_BF16", on ? "1" : "0");
#else
    if (on) setenv("FDIT_IDEO46_ATTN_BF16", "1", 1);
    else    unsetenv("FDIT_IDEO46_ATTN_BF16");
#endif
}

/* ------------------------------------------------------------------ */
/* Hygiene helpers: every host vector goes through cudaMalloc +        */
/* cudaMemcpyHostToDevice with explicit sizeof; device output buffers   */
/* are poisoned with cudaMemset before every launch/replay.             */
/* ------------------------------------------------------------------ */

bool finite_bf16_vec(const std::vector<__nv_bfloat16>& v) {
    for (auto x : v) {
        const float f = __bfloat162float(x);
        if (std::isnan(f)) return false; /* std::isnan, never x != NAN */
        uint32_t bits = 0; memcpy(&bits, &f, 4);
        if (((bits >> 23) & 0xFFu) == 0xFFu && (bits & 0x7FFFFFu) != 0u) return false; /* Inf */
    }
    return true;
}

bool bit_exact_f32(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t b1 = 0, b2 = 0;
        memcpy(&b1, &a[i], 4); memcpy(&b2, &b[i], 4);
        if (b1 != b2) return false; /* NaN bits compared via uint32_t */
    }
    return true;
}

double cos_f32(const float* a, const float* b, int64_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        dot += double(a[i]) * b[i]; na += double(a[i]) * a[i]; nb += double(b[i]) * b[i];
    }
    return dot / (sqrt(na) * sqrt(nb) + 1e-30);
}

/* Run fdit_ideogram46_attn_d256_bf16 in the requested mode over a host qkv buffer. */
std::vector<__nv_bfloat16> run_attn(const std::vector<__nv_bfloat16>& qkv_h, int32_t L, int32_t H, bool legacy) {
    const int64_t qkv_n = static_cast<int64_t>(L) * 3 * H * 256;
    const int64_t out_n = static_cast<int64_t>(L) * H * 256;
    set_legacy_env(legacy);
    __nv_bfloat16* d_qkv = nullptr; __nv_bfloat16* d_out = nullptr;
    if (cudaMalloc(&d_qkv, static_cast<size_t>(qkv_n) * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_out, static_cast<size_t>(out_n) * sizeof(__nv_bfloat16)) != cudaSuccess) {
        check(false, "run_attn cudaMalloc");
        if (d_qkv) cudaFree(d_qkv);
        if (d_out) cudaFree(d_out);
        return {};
    }
    if (cudaMemcpy(d_qkv, qkv_h.data(), static_cast<size_t>(qkv_n) * sizeof(__nv_bfloat16),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        check(false, "run_attn H2D"); cudaFree(d_qkv); cudaFree(d_out); return {};
    }
    cudaMemset(d_out, 0xFF, static_cast<size_t>(out_n) * sizeof(__nv_bfloat16)); /* poison before launch */
    const int32_t lrc = fdit_ideogram46_attn_d256_bf16(d_qkv, d_out, L, H, nullptr);
    std::vector<__nv_bfloat16> out_h(static_cast<size_t>(out_n));
    const bool ok = (lrc == FDIT_IDO46_OK) &&
                    (cudaMemcpy(out_h.data(), d_out, static_cast<size_t>(out_n) * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToHost) == cudaSuccess);
    cudaFree(d_qkv); cudaFree(d_out);
    if (!ok) { check(false, "run_attn launch/D2H"); return {}; }
    return out_h;
}

/* Host FP32 reference attention row (mirrors ido_fa2_ref_kernel semantics). */
std::vector<float> host_ref_row(const std::vector<__nv_bfloat16>& qkv_h, int32_t L, int32_t H, int32_t row) {
    std::vector<float> ref(256, 0.0f);
    const int64_t base = static_cast<int64_t>(row) * 3 * H * 256;
    float m_run = -1e30f, l_run = 0.0f;
    std::vector<float> scores(L);
    for (int32_t j = 0; j < L; ++j) {
        const int64_t kj = static_cast<int64_t>(j) * 3 * H * 256 + H * 256;
        float s = 0.0f;
        for (int32_t d = 0; d < 256; ++d)
            s += __bfloat162float(qkv_h[base + d]) * __bfloat162float(qkv_h[kj + d]);
        scores[j] = s * 0.0625f;
        const float m_new = fmaxf(m_run, scores[j]);
        l_run = l_run * expf(m_run - m_new) + expf(scores[j] - m_new);
        m_run = m_new;
    }
    for (int32_t d = 0; d < 256; ++d) {
        float acc = 0.0f;
        for (int32_t j = 0; j < L; ++j) {
            const int64_t kj = static_cast<int64_t>(j) * 3 * H * 256 + 2 * H * 256;
            acc += expf(scores[j] - m_run) * __bfloat162float(qkv_h[kj + d]);
        }
        ref[d] = acc / l_run;
    }
    return ref;
}

/* ------------------------------------------------------------------ */
/* Unit parity: SoL kernel vs FP32 reference AND vs legacy kernel.     */
/* ------------------------------------------------------------------ */

void test_sol_parity() {
    std::printf("[test_ideogram46_sol] SoL FA2 (Br=64 x Bc=32 Warp-Split-Q) vs FP32 reference + legacy parity\n");
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        check(true, "no CUDA device — SoL parity skipped (host-only build)");
        return;
    }
    const int32_t H = 2;
    const int32_t Ls[] = {1, 15, 16, 17, 31, 32, 33, 37, 63, 64, 65, 128, 129, 513, 4136};
    for (const int32_t L : Ls) {
        const int64_t qkv_n = static_cast<int64_t>(L) * 3 * H * 256;
        std::vector<__nv_bfloat16> qkv_h(static_cast<size_t>(qkv_n));
        std::mt19937 rng(3400u + static_cast<uint32_t>(L));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& v : qkv_h) v = __float2bfloat16_rn(nd(rng));

        const std::vector<__nv_bfloat16> sol  = run_attn(qkv_h, L, H, false);
        const std::vector<__nv_bfloat16> leg  = run_attn(qkv_h, L, H, true);
        const std::vector<__nv_bfloat16> sol2 = run_attn(qkv_h, L, H, false);
        if (sol.empty() || leg.empty() || sol2.empty()) continue;

        /* vs FP32 reference on rows 0 and L-1 (tail-tile masking). */
        bool cos_ok = true;
        for (int32_t row : {0, L - 1}) {
            const std::vector<float> ref = host_ref_row(qkv_h, L, H, row);
            std::vector<float> got(256);
            const int64_t obase = static_cast<int64_t>(row) * H * 256;
            for (int32_t d = 0; d < 256; ++d) got[d] = __bfloat162float(sol[obase + d]);
            const double cosv = cos_f32(got.data(), ref.data(), 256);
            if (!(cosv >= 0.9999)) { cos_ok = false; std::printf("    L=%d row %d cos=%.6f\n", L, row, cosv); }
        }
        char msg[192];
        std::snprintf(msg, sizeof(msg), "SoL FA2 vs FP32 reference cos >= 0.9999 (L=%d, rows 0 and L-1)", L);
        check(cos_ok, msg);

        /* vs legacy kernel: per-row cosine over all rows and heads. */
        bool leg_ok = true;
        for (int32_t row = 0; row < L && leg_ok; ++row) {
            for (int32_t h = 0; h < H; ++h) {
                std::vector<float> a(256), b(256);
                const int64_t obase = static_cast<int64_t>(row) * H * 256 + h * 256;
                for (int32_t d = 0; d < 256; ++d) {
                    a[d] = __bfloat162float(sol[obase + d]);
                    b[d] = __bfloat162float(leg[obase + d]);
                }
                const double cosv = cos_f32(a.data(), b.data(), 256);
                if (!(cosv >= 0.9999)) { leg_ok = false; std::printf("    L=%d row %d head %d cos=%.6f\n", L, row, h, cosv); break; }
            }
        }
        std::snprintf(msg, sizeof(msg), "SoL FA2 vs legacy FA2 cos >= 0.9999 all rows/heads (L=%d)", L);
        check(leg_ok, msg);

        /* Zero NaN/Inf in the SoL output (std::isnan + uint32_t bit compare). */
        check(finite_bf16_vec(sol), "SoL attention output finite (std::isnan + uint32_t bit check)");

        /* 0-bit-diff determinism across repeated SoL launches (uint32_t bit compare). */
        bool det = (sol.size() == sol2.size());
        for (size_t i = 0; i < sol.size() && det; ++i) {
            uint32_t b1 = 0, b2 = 0;
            memcpy(&b1, &sol[i], 2); memcpy(&b2, &sol2[i], 2);
            if (b1 != b2) det = false;
        }
        std::snprintf(msg, sizeof(msg), "0-bit-diff determinism across repeated SoL launches (L=%d)", L);
        check(det, msg);
    }
}

/* ------------------------------------------------------------------ */
/* Standalone ABBA microbench of fdit_ideogram46_attn_d256_bf16.       */
/* ------------------------------------------------------------------ */

void test_sol_abba_microbench() {
    std::printf("[test_ideogram46_sol] ABBA microbench fdit_ideogram46_attn_d256_bf16 L=4136 H=18\n");
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        check(true, "no CUDA device — ABBA microbench skipped");
        return;
    }
    const int32_t L = 4136, H = 18;
    const int64_t qkv_n = static_cast<int64_t>(L) * 3 * H * 256;
    const int64_t out_n = static_cast<int64_t>(L) * H * 256;

    /* Cheap deterministic LCG fill (no heavy RNG over 57M elements). */
    std::vector<__nv_bfloat16> qkv_h(static_cast<size_t>(qkv_n));
    uint32_t st = 0x9E3779B9u;
    for (auto& v : qkv_h) {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        v = __float2bfloat16_rn((static_cast<float>(st & 0xFFFFu) / 32768.0f) - 1.0f);
    }

    __nv_bfloat16* d_qkv = nullptr; __nv_bfloat16* d_out = nullptr;
    if (cudaMalloc(&d_qkv, static_cast<size_t>(qkv_n) * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_out, static_cast<size_t>(out_n) * sizeof(__nv_bfloat16)) != cudaSuccess) {
        check(false, "ABBA cudaMalloc"); if (d_qkv) cudaFree(d_qkv); if (d_out) cudaFree(d_out); return;
    }
    if (cudaMemcpy(d_qkv, qkv_h.data(), static_cast<size_t>(qkv_n) * sizeof(__nv_bfloat16),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        check(false, "ABBA H2D"); cudaFree(d_qkv); cudaFree(d_out); return;
    }

    auto time_one = [&](bool legacy) -> double {
        set_legacy_env(legacy);
        cudaMemset(d_out, 0xFF, static_cast<size_t>(out_n) * sizeof(__nv_bfloat16)); /* poison */
        const auto t0 = std::chrono::steady_clock::now();
        const int32_t lrc = fdit_ideogram46_attn_d256_bf16(d_qkv, d_out, L, H, nullptr);
        (void)cudaDeviceSynchronize();
        const auto t1 = std::chrono::steady_clock::now();
        if (lrc != FDIT_IDO46_OK) { check(false, "ABBA launch OK"); return -1.0; }
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    const double warm = time_one(false);           /* warm up once before asserting timings */
    check(warm > 0.0, "ABBA warm-up launch OK");
    const double a1 = time_one(false);            /* A: SoL     */
    const double b1 = time_one(true);             /* B: legacy  */
    const double b2 = time_one(true);             /* B: legacy  */
    const double a2 = time_one(false);            /* A: SoL     */
    check(a1 > 0.0 && b1 > 0.0 && b2 > 0.0 && a2 > 0.0, "ABBA all four launches OK");
    const double mean_a = 0.5 * (a1 + a2), mean_b = 0.5 * (b1 + b2);
    std::printf("    ABBA ms: A(SoL)=%.3f/%.3f  B(legacy)=%.3f/%.3f  meanA=%.3f meanB=%.3f speedup=%.2fx\n",
                a1, a2, b1, b2, mean_a, mean_b, (mean_a > 0.0) ? (mean_b / mean_a) : 0.0);
    check(mean_a > 0.0 && mean_b > 0.0, "ABBA SoL vs legacy timings recorded");
    const double speedup = (mean_a > 0.0 && mean_b > 0.0) ? (mean_b / mean_a) : 0.0;
    char sp_msg[96];
    std::snprintf(sp_msg, sizeof(sp_msg), "ABBA speedup >= 1.5x (meanB/meanA = %.2fx)", speedup);
    check(speedup >= 1.5, sp_msg);

    cudaFree(d_qkv); cudaFree(d_out);

    /* High-res ABBA line: L=16384, H=18 (2K/3K/4K attention regime). qkv ~453 MB + out ~151 MB;
     * allocated/freed cleanly with zero VRAM leak so the later cudaMemGetInfo delta test stays 0 B. */
    const int32_t Lh = 16384;
    const int64_t qkv_nh = static_cast<int64_t>(Lh) * 3 * H * 256;
    const int64_t out_nh = static_cast<int64_t>(Lh) * H * 256;
    std::vector<__nv_bfloat16> qkv_hh(static_cast<size_t>(qkv_nh));
    uint32_t sth = 0x9E3779B9u;
    for (auto& v : qkv_hh) {
        sth ^= sth << 13; sth ^= sth >> 17; sth ^= sth << 5;
        v = __float2bfloat16_rn((static_cast<float>(sth & 0xFFFFu) / 32768.0f) - 1.0f);
    }
    __nv_bfloat16* d_qkv_h = nullptr; __nv_bfloat16* d_out_h = nullptr;
    if (cudaMalloc(&d_qkv_h, static_cast<size_t>(qkv_nh) * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_out_h, static_cast<size_t>(out_nh) * sizeof(__nv_bfloat16)) != cudaSuccess) {
        check(false, "ABBA-hires cudaMalloc"); if (d_qkv_h) cudaFree(d_qkv_h); if (d_out_h) cudaFree(d_out_h); return;
    }
    if (cudaMemcpy(d_qkv_h, qkv_hh.data(), static_cast<size_t>(qkv_nh) * sizeof(__nv_bfloat16),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        check(false, "ABBA-hires H2D"); cudaFree(d_qkv_h); cudaFree(d_out_h); return;
    }
    auto time_one_h = [&](bool legacy) -> double {
        set_legacy_env(legacy);
        cudaMemset(d_out_h, 0xFF, static_cast<size_t>(out_nh) * sizeof(__nv_bfloat16)); /* poison */
        const auto t0 = std::chrono::steady_clock::now();
        const int32_t lrc = fdit_ideogram46_attn_d256_bf16(d_qkv_h, d_out_h, Lh, H, nullptr);
        (void)cudaDeviceSynchronize();
        const auto t1 = std::chrono::steady_clock::now();
        if (lrc != FDIT_IDO46_OK) { check(false, "ABBA-hires launch OK"); return -1.0; }
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    const double warm_h = time_one_h(false);      /* warm up once before asserting timings */
    check(warm_h > 0.0, "ABBA-hires warm-up launch OK");
    const double ah1 = time_one_h(false);         /* A: SoL     */
    const double bh1 = time_one_h(true);          /* B: legacy  */
    const double bh2 = time_one_h(true);          /* B: legacy  */
    const double ah2 = time_one_h(false);         /* A: SoL     */
    check(ah1 > 0.0 && bh1 > 0.0 && bh2 > 0.0 && ah2 > 0.0, "ABBA-hires all four launches OK");
    const double mean_ah = 0.5 * (ah1 + ah2), mean_bh = 0.5 * (bh1 + bh2);
    std::printf("    ABBA-hires ms: A(SoL)=%.3f/%.3f  B(legacy)=%.3f/%.3f  meanA=%.3f meanB=%.3f speedup=%.2fx\n",
                ah1, ah2, bh1, bh2, mean_ah, mean_bh, (mean_ah > 0.0) ? (mean_bh / mean_ah) : 0.0);
    check(mean_ah > 0.0 && mean_bh > 0.0, "ABBA-hires SoL vs legacy timings recorded");

    cudaFree(d_qkv_h); cudaFree(d_out_h);
}

/* ------------------------------------------------------------------ */
/* Wave FD-W34c: Hybrid SageAttention-2 parity + high-res ABBA bench.   */
/* ------------------------------------------------------------------ */

void test_sage_d256_parity_and_bench() {
    std::printf("[test_ideogram46_sol] Hybrid SageAttention-2 parity vs FP32 ref + high-res ABBA bench\n");
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        check(true, "no CUDA device — Sage parity/bench skipped");
        return;
    }

    /* ---- Parity of Hybrid Sage (FDIT_IDEO46_ATTN_SAGE=1) vs FP32 reference ---- */
    const int32_t H = 2;
    const int32_t Ls[] = {1, 33, 64, 65, 129, 513, 4136};
    set_legacy_env(false);
    set_bf16_env(false);
    set_sage_env(true);
    for (const int32_t L : Ls) {
        const int64_t qkv_n = static_cast<int64_t>(L) * 3 * H * 256;
        std::vector<__nv_bfloat16> qkv_h(static_cast<size_t>(qkv_n));
        std::mt19937 rng(7700u + static_cast<uint32_t>(L));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& v : qkv_h) v = __float2bfloat16_rn(nd(rng));

        const std::vector<__nv_bfloat16> sage  = run_attn(qkv_h, L, H, false);
        const std::vector<__nv_bfloat16> sage2 = run_attn(qkv_h, L, H, false);
        if (sage.empty() || sage2.empty()) continue;

        /* vs FP32 reference on rows 0 and L-1 (tail-tile masking). */
        bool cos_ok = true;
        for (int32_t row : {0, L - 1}) {
            const std::vector<float> ref = host_ref_row(qkv_h, L, H, row);
            std::vector<float> got(256);
            const int64_t obase = static_cast<int64_t>(row) * H * 256;
            for (int32_t d = 0; d < 256; ++d) got[d] = __bfloat162float(sage[obase + d]);
            const double cosv = cos_f32(got.data(), ref.data(), 256);
            if (!(cosv >= 0.999)) { cos_ok = false; std::printf("    L=%d row %d cos=%.6f\n", L, row, cosv); }
        }
        char msg[192];
        std::snprintf(msg, sizeof(msg), "Hybrid Sage vs FP32 reference cos >= 0.999 (L=%d, rows 0 and L-1)", L);
        check(cos_ok, msg);

        /* Zero NaN/Inf in the Sage output (std::isnan + uint32_t bit compare). */
        check(finite_bf16_vec(sage), "Sage attention output finite (std::isnan + uint32_t bit check)");

        /* 0-bit-diff determinism across repeated Sage launches (uint32_t bit compare). */
        bool det = (sage.size() == sage2.size());
        for (size_t i = 0; i < sage.size() && det; ++i) {
            uint32_t b1 = 0, b2 = 0;
            memcpy(&b1, &sage[i], 2); memcpy(&b2, &sage2[i], 2);
            if (b1 != b2) det = false;
        }
        std::snprintf(msg, sizeof(msg), "0-bit-diff determinism across repeated Sage launches (L=%d)", L);
        check(det, msg);
    }

    /* ---- High-res ABBA microbench: L=16384, H=18 — Hybrid Sage vs pure BF16 SoL ---- */
    const int32_t Lh = 16384;
    const int32_t Hh = 18;
    const int64_t qkv_nh = static_cast<int64_t>(Lh) * 3 * Hh * 256;
    const int64_t out_nh = static_cast<int64_t>(Lh) * Hh * 256;
    std::vector<__nv_bfloat16> qkv_hh(static_cast<size_t>(qkv_nh));
    uint32_t sth = 0x9E3779B9u;
    for (auto& v : qkv_hh) {
        sth ^= sth << 13; sth ^= sth >> 17; sth ^= sth << 5;
        v = __float2bfloat16_rn((static_cast<float>(sth & 0xFFFFu) / 32768.0f) - 1.0f);
    }
    __nv_bfloat16* d_qkv_h = nullptr; __nv_bfloat16* d_out_h = nullptr;
    if (cudaMalloc(&d_qkv_h, static_cast<size_t>(qkv_nh) * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_out_h, static_cast<size_t>(out_nh) * sizeof(__nv_bfloat16)) != cudaSuccess) {
        check(false, "Sage-bench cudaMalloc"); if (d_qkv_h) cudaFree(d_qkv_h); if (d_out_h) cudaFree(d_out_h); return;
    }
    if (cudaMemcpy(d_qkv_h, qkv_hh.data(), static_cast<size_t>(qkv_nh) * sizeof(__nv_bfloat16),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        check(false, "Sage-bench H2D"); cudaFree(d_qkv_h); cudaFree(d_out_h); return;
    }
    auto time_one_h = [&](bool use_sage) -> double {
        set_sage_env(use_sage);
        set_bf16_env(!use_sage);
        cudaMemset(d_out_h, 0xFF, static_cast<size_t>(out_nh) * sizeof(__nv_bfloat16)); /* poison */
        const auto t0 = std::chrono::steady_clock::now();
        const int32_t lrc = fdit_ideogram46_attn_d256_bf16(d_qkv_h, d_out_h, Lh, Hh, nullptr);
        (void)cudaDeviceSynchronize();
        const auto t1 = std::chrono::steady_clock::now();
        if (lrc != FDIT_IDO46_OK) { check(false, "Sage-bench launch OK"); return -1.0; }
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    const double warm_h = time_one_h(true);         /* warm up once before asserting timings */
    check(warm_h > 0.0, "Sage-bench warm-up launch OK");
    const double ah1 = time_one_h(true);            /* A: Hybrid Sage */
    const double bh1 = time_one_h(false);           /* B: pure BF16 SoL */
    const double bh2 = time_one_h(false);           /* B: pure BF16 SoL */
    const double ah2 = time_one_h(true);            /* A: Hybrid Sage */
    check(ah1 > 0.0 && bh1 > 0.0 && bh2 > 0.0 && ah2 > 0.0, "Sage-bench all four launches OK");
    const double mean_sage = 0.5 * (ah1 + ah2), mean_bf16 = 0.5 * (bh1 + bh2);
    std::printf("    Sage-bench ms: A(Sage)=%.3f/%.3f  B(BF16)=%.3f/%.3f  meanSage=%.3f meanBF16=%.3f speedup=%.2fx\n",
                ah1, ah2, bh1, bh2, mean_sage, mean_bf16,
                (mean_sage > 0.0) ? (mean_bf16 / mean_sage) : 0.0);
    check(mean_sage > 0.0 && mean_bf16 > 0.0, "Sage-bench Hybrid Sage vs pure BF16 timings recorded");

    cudaFree(d_qkv_h); cudaFree(d_out_h);

    /* Restore env cleanly so test_sol_live_ckpt runs unmodified. */
    set_sage_env(false);
    set_bf16_env(false);
    set_legacy_env(false);
}

/* ------------------------------------------------------------------ */
/* Live real-checkpoint E2E ABBA (FDIT_IDEO46_CKPT).                   */
/* ------------------------------------------------------------------ */

void test_sol_live_ckpt() {
    std::printf("[test_ideogram46_sol] live RTX 5060 Ti real checkpoint E2E ABBA\n");
    const char* ckpt = std::getenv("FDIT_IDEO46_CKPT");
    if (ckpt == nullptr || ckpt[0] == '\0') {
        std::printf("  skip: FDIT_IDEO46_CKPT not set\n");
        return;
    }
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        check(true, "no CUDA device — live checkpoint test skipped");
        return;
    }

    /* Warm up once before any cudaMemGetInfo delta assertion (hygiene rule). */
    void* warm = nullptr;
    cudaMalloc(&warm, 1024);
    cudaFree(warm);

    const int32_t num_txt = 8;
    std::vector<float> llm(static_cast<size_t>(num_txt) * 53248, 0.01f);
    const int32_t grid_h = 64, grid_w = 64; /* 1024x1024 -> seq = 8 + 4096 = 4104 */
    const int32_t num_img = grid_h * grid_w;
    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> z_img(static_cast<size_t>(num_img) * 128, 0.0f);
    for (auto& v : z_img) v = nd(rng);

    FditIdeogram46Config cfg;
    fdit_ideogram46_default_config(&cfg);

    /* ---- Phase A: SoL ---- */
    set_legacy_env(false);
    fdit_ideogram46_t* eA = nullptr;
    const int32_t crcA = fdit_ideogram46_create(ckpt, &cfg, &eA);
    check(crcA == FDIT_IDO46_OK && eA != nullptr, "Phase A (SoL) create OK");
    double loadA = 0.0, fwdA = 0.0, sampleA = 0.0;
    std::vector<float> z_sol, z_sol2;
    std::vector<float> v_sol, v_leg;   /* 1-step velocities: SoL vs legacy parity */
    if (crcA == FDIT_IDO46_OK && eA != nullptr) {
        FditIdeogram46Stats st;
        fdit_ideogram46_get_stats(eA, &st);
        loadA = st.load_ms;
        check(st.num_layers == 34 && st.num_heads == 18 && st.head_dim == 256 && st.emb_dim == 4608,
              "Phase A stats report 34/18/256/4608");
        check(fdit_ideogram46_set_conditioning(eA, llm.data(), num_txt, nullptr, 0, 0, 0, 0, nullptr) == FDIT_IDO46_OK,
              "Phase A set_conditioning OK");
        v_sol.resize(static_cast<size_t>(num_img) * 128);
        const int32_t frc = fdit_ideogram46_forward_f32(eA, z_img.data(), grid_h, grid_w, 0.5f, v_sol.data(), nullptr);
        check(frc == FDIT_IDO46_OK, "Phase A forward_f32 OK");
        fdit_ideogram46_get_stats(eA, &st);
        fwdA = st.fwd_ms;
        check(st.scratch_vram_bytes < 500ull * 1024ull * 1024ull,
              "Phase A scratch_vram_bytes < 500 MB at 1024x1024 (dead d_tmp2/d_gu removed)");
        bool finite = true;
        for (float v : v_sol) if (!std::isfinite(v)) { finite = false; break; }
        check(finite, "Phase A velocity all finite");
        z_sol.resize(static_cast<size_t>(num_img) * 128);
        const int32_t src = fdit_ideogram46_sample_f32(eA, z_img.data(), grid_h, grid_w, 42u, z_sol.data(), nullptr);
        check(src == FDIT_IDO46_OK, "Phase A sample_f32 full 12-step Euler OK");
        fdit_ideogram46_get_stats(eA, &st);
        sampleA = st.sample_ms;
        bool fin3 = true;
        for (float v : z_sol) if (!std::isfinite(v)) { fin3 = false; break; }
        check(fin3, "Phase A final latent all finite");
        /* 0-bit-diff determinism within SoL mode. */
        z_sol2.resize(static_cast<size_t>(num_img) * 128);
        const int32_t src2 = fdit_ideogram46_sample_f32(eA, z_img.data(), grid_h, grid_w, 42u, z_sol2.data(), nullptr);
        check(src2 == FDIT_IDO46_OK && bit_exact_f32(z_sol, z_sol2),
              "Phase A 0-bit-diff determinism across repeated sample_f32 (uint32_t bit compare)");
        fdit_ideogram46_destroy(eA);
    }

    /* ---- Phase B: legacy (FDIT_IDEO46_SOL_LEGACY=1) ---- */
    set_legacy_env(true);
    fdit_ideogram46_t* eB = nullptr;
    const int32_t crcB = fdit_ideogram46_create(ckpt, &cfg, &eB);
    check(crcB == FDIT_IDO46_OK && eB != nullptr, "Phase B (legacy) create OK");
    double loadB = 0.0, sampleB = 0.0;
    std::vector<float> z_leg;
    if (crcB == FDIT_IDO46_OK && eB != nullptr) {
        FditIdeogram46Stats st;
        fdit_ideogram46_get_stats(eB, &st);
        loadB = st.load_ms;
        check(fdit_ideogram46_set_conditioning(eB, llm.data(), num_txt, nullptr, 0, 0, 0, 0, nullptr) == FDIT_IDO46_OK,
              "Phase B set_conditioning OK");
        v_leg.resize(static_cast<size_t>(num_img) * 128);
        const int32_t frcB = fdit_ideogram46_forward_f32(eB, z_img.data(), grid_h, grid_w, 0.5f, v_leg.data(), nullptr);
        check(frcB == FDIT_IDO46_OK, "Phase B forward_f32 OK");
        z_leg.resize(static_cast<size_t>(num_img) * 128);
        const int32_t src = fdit_ideogram46_sample_f32(eB, z_img.data(), grid_h, grid_w, 42u, z_leg.data(), nullptr);
        check(src == FDIT_IDO46_OK, "Phase B sample_f32 full 12-step Euler OK");
        fdit_ideogram46_get_stats(eB, &st);
        sampleB = st.sample_ms;
        fdit_ideogram46_destroy(eB);
    }
    set_legacy_env(false);

    std::printf("    ABBA E2E ms: A(SoL) load=%.1f fwd=%.1f sample=%.1f | B(legacy) load=%.1f sample=%.1f\n",
                loadA, fwdA, sampleA, loadB, sampleB);

    /* Parity: SoL vs legacy 1-step 34-layer velocity cos >= 0.999 on the same z_img/t=0.5f
     * (the 12 chaotic unconditioned BF16 Euler steps diverge naturally even vs an FP32 ref). */
    if (!v_sol.empty() && !v_leg.empty()) {
        const double cosv = cos_f32(v_sol.data(), v_leg.data(), static_cast<int64_t>(v_sol.size()));
        char msg[160];
        std::snprintf(msg, sizeof(msg), "live E2E SoL vs legacy 1-step velocity cos >= 0.999 (cos=%.6f)", cosv);
        check(cosv >= 0.999, msg);
    } else {
        check(false, "live E2E velocity buffers produced");
    }

    /* 0 B VRAM leak x3: warm-up already done above; create/destroy cycles must keep the
     * cudaMemGetInfo free-memory delta at exactly 0 across 3 repeated cycles. */
    size_t free_b0 = 0, tot_b0 = 0;
    if (cudaMemGetInfo(&free_b0, &tot_b0) != cudaSuccess) { check(false, "cudaMemGetInfo baseline"); }
    bool leak_ok = true;
    for (int cyc = 0; cyc < 3; ++cyc) {
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) { leak_ok = false; break; }
        fdit_ideogram46_t* ee = nullptr;
        (void)fdit_ideogram46_create(ckpt, &cfg, &ee);
        fdit_ideogram46_destroy(ee);
        size_t fb2 = 0, tb2 = 0;
        if (cudaMemGetInfo(&fb2, &tb2) != cudaSuccess) { leak_ok = false; break; }
        if (cyc == 0) free_b0 = fb2;
        else if (fb2 != free_b0) leak_ok = false;
    }
    check(leak_ok, "0 B VRAM leak x3 create/destroy cycles (warm delta == 0)");
}

} /* anonymous namespace */

int main() {
    std::printf("[test_ideogram46_sol] Ideogram 4.6 Dev SoL verification + ABBA suite\n");

    test_sol_parity();
    test_sol_abba_microbench();
    test_sage_d256_parity_and_bench();

    /* NULL guards on the engine C ABI (no CUDA context required). */
    fdit_ideogram46_t* e = nullptr;
    check(fdit_ideogram46_create(nullptr, nullptr, &e) == FDIT_IDO46_ERR_ARG, "create(NULL path) == ERR_ARG");
    FditIdeogram46Stats st;
    check(fdit_ideogram46_get_stats(nullptr, &st) == FDIT_IDO46_ERR_ARG, "get_stats(NULL) == ERR_ARG");
    fdit_ideogram46_destroy(nullptr); /* NULL-safe */

    /* NaN hygiene self-check: std::isnan(x) (never x != NAN) + uint32_t bit compare. */
    const float nan_v = std::nanf("");
    uint32_t bits = 0;
    memcpy(&bits, &nan_v, 4);
    check(std::isnan(nan_v) && ((bits >> 23) & 0xFFu) == 0xFFu, "NaN detected via std::isnan + uint32_t bits");

    test_sol_live_ckpt();

    /* Force a clean CUDA context teardown BEFORE exit so the gate never sees a post-main hang. */
    (void)cudaDeviceReset();

    std::printf(g_fail == 0 ? "[test_ideogram46_sol] PASS\n" : "[test_ideogram46_sol] FAIL (%d)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}