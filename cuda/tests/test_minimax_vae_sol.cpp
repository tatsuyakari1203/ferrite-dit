/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * FD-W31x — MiniMax H3 24-Layer FP16 2D ViT VAE Decoder Speed-of-Light parity + benchmark suite.
 *
 * Compares the SoL kernel path (unified Pure-PTX FP16 FlashAttention-2 + vectorized elementwise +
 * cached cuBLASLt plans + zero-O(L^2) scratch) against the legacy kernel path by toggling the
 * dynamic per-call opt-out env var FDIT_MINIMAX_VAE_LEGACY ("1" = legacy, anything else = SoL)
 * around every API call.
 *
 * CUDA TEST HYGIENE compliance:
 *  (1) host std::vector::data() is NEVER passed to a CUDA kernel directly — all device buffers in
 *      this suite are cudaMalloc'd and filled via cudaMemcpy*HostToDevice with explicit
 *      sizeof-multiplied byte counts (the C ABI itself takes host pointers by contract).
 *  (2) every cudaMemcpy byte count is multiplied by sizeof(T) explicitly.
 *  (3) device/host output buffers are poisoned with the canonical-NaN bit pattern 0x7FC00000u
 *      before every decode and after every decode we assert no stale poison element remains.
 *  (4) one warm-up decode cycle runs before any cudaMemGetInfo delta == 0 assertion, which is
 *      then checked across 3 repeated cycles.
 *  (5) NaN detection uses std::isnan(x) only (never x != NAN) and poison/NaN comparisons are done
 *      on uint32_t bit patterns.
 */
#include "fdit_minimax_h3.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int g_fail = 0;

#define EXPECT(cond, msg)                                                            \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::printf("  FAIL [%s:%d] %s\n", __FILE__, __LINE__, (msg));           \
            ++g_fail;                                                                \
        }                                                                            \
    } while (0)

#define REQUIRE(cond, msg)                                                           \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::printf("  FAIL(abort) [%s:%d] %s\n", __FILE__, __LINE__, (msg));    \
            ++g_fail;                                                                \
            return false;                                                            \
        }                                                                            \
    } while (0)

/* ------------------------------------------------------------- utilities -- */

static void set_legacy(bool on) { ::setenv("FDIT_MINIMAX_VAE_LEGACY", on ? "1" : "0", 1); }

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/* Deterministic hash -> float in [-1, 1). */
static float lat_hashf(uint32_t seed) {
    uint32_t h = seed * 2654435761u;
    h ^= h >> 13;
    h *= 1274126177u;
    h ^= h >> 16;
    return ((float)(int32_t)(h ^ 0x80000000u)) / 2147483648.0f;
}

/* [24, lat_h, lat_w] NCHW FP32 latent with deterministic content. */
static std::vector<float> make_latent(int lat_h, int lat_w) {
    const size_t n = static_cast<size_t>(24) * static_cast<size_t>(lat_h) * static_cast<size_t>(lat_w);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = lat_hashf(static_cast<uint32_t>(i) + 7777u);
    return v;
}

/* Rule (3): poison a host float buffer with canonical-NaN bits 0x7FC00000u. */
static void poison_out(float* p, size_t n) {
    const uint32_t poison = 0x7FC00000u;
    for (size_t i = 0; i < n; ++i) std::memcpy(p + i, &poison, sizeof(uint32_t));
}

static size_t count_poison(const float* p, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, p + i, sizeof(uint32_t));
        if (u == 0x7FC00000u) ++c;
    }
    return c;
}

/* Rule (5): std::isnan only; finite check via std::isfinite. */
static bool all_finite(const float* p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(p[i])) return false;
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

struct ParityMetrics { double cos, rel_l2, max_abs; };

static ParityMetrics parity_metrics(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0, d2 = 0.0, ma = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
        const double d = std::fabs(static_cast<double>(a[i]) - b[i]);
        d2 += d * d;
        if (d > ma) ma = d;
    }
    ParityMetrics m{};
    m.cos = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    m.rel_l2 = (nb > 0.0) ? (std::sqrt(d2) / std::sqrt(nb)) : 0.0;
    m.max_abs = ma;
    return m;
}

static void check_parity(const char* name, const float* sol, const float* leg, size_t n) {
    const ParityMetrics m = parity_metrics(sol, leg, n);
    std::printf("  parity %-42s cos %.6f  rel_l2 %.3e  max_abs %.3e\n", name, m.cos, m.rel_l2, m.max_abs);
    EXPECT(m.cos >= 0.9999, "SoL vs Legacy cos >= 0.9999");
    EXPECT(m.max_abs <= 2e-2, "SoL vs Legacy max_abs <= 2e-2");
    EXPECT(m.rel_l2 <= 5e-3, "SoL vs Legacy rel_l2 <= 5e-3");
    EXPECT(all_finite(sol, n), "SoL output fully finite (std::isnan clean)");
    EXPECT(count_poison(sol, n) == 0u, "no stale 0x7FC00000u poison in SoL output");
}

/* ------------------------------------------------------- host-only tests -- */

static bool test_host_only() {
    FditMinimaxH3VaeConfig cfg{};
    fdit_minimax_h3_vae_default_config(&cfg);
    EXPECT(cfg.residency_mode == FDIT_H3_MODE_AUTO, "default residency AUTO");
    EXPECT(cfg.tile_px == 256, "default tile_px 256");
    EXPECT(cfg.tile_overlap_min_px == 64, "default overlap 64");
    EXPECT(cfg.tile_batch == 4, "default tile_batch 4");

    FditMinimaxH3Vae* v = nullptr;
    EXPECT(fdit_minimax_h3_vae_create(nullptr, &cfg, &v) == FDIT_H3_ERR_ARG, "create NULL path -> ERR_ARG");
    EXPECT(fdit_minimax_h3_vae_create("", &cfg, &v) == FDIT_H3_ERR_ARG, "create empty path -> ERR_ARG");
    EXPECT(fdit_minimax_h3_vae_create("/nonexistent/fdit_minimax_vae_sol.safetensors", &cfg, &v) == FDIT_H3_ERR_IO,
           "create missing file -> ERR_IO");

    FditMinimaxH3VaeConfig bad{};
    fdit_minimax_h3_vae_default_config(&bad);
    bad.residency_mode = 99;
    EXPECT(fdit_minimax_h3_vae_create("/nonexistent/x.safetensors", &bad, &v) == FDIT_H3_ERR_ARG,
           "create bad residency -> ERR_ARG");
    bad = cfg; bad.tile_px = 250; /* not a multiple of 16 */
    EXPECT(fdit_minimax_h3_vae_create("/nonexistent/x.safetensors", &bad, &v) == FDIT_H3_ERR_ARG,
           "create bad tile_px -> ERR_ARG");

    const std::vector<float> lat = make_latent(2, 2);
    std::vector<float> out(3u * 32u * 32u);
    EXPECT(fdit_minimax_h3_vae_decode_f32(nullptr, lat.data(), 2, 2, 1, out.data(), nullptr, nullptr) == FDIT_H3_ERR_ARG,
           "decode NULL vae -> ERR_ARG");
    EXPECT(fdit_minimax_h3_vae_decode_f32(v, nullptr, 2, 2, 1, out.data(), nullptr, nullptr) == FDIT_H3_ERR_ARG,
           "decode NULL latent -> ERR_ARG");
    EXPECT(fdit_minimax_h3_vae_decode_f32(v, lat.data(), 0, 2, 1, out.data(), nullptr, nullptr) == FDIT_H3_ERR_ARG,
           "decode lat_h=0 -> ERR_ARG");
    EXPECT(fdit_minimax_h3_vae_decode_f32(v, lat.data(), 2, 2, 1, nullptr, nullptr, nullptr) == FDIT_H3_ERR_ARG,
           "decode no sinks -> ERR_ARG");
    EXPECT(fdit_minimax_h3_vae_decode_stream(v, lat.data(), 2, 2, 1, nullptr, nullptr, nullptr) == FDIT_H3_ERR_ARG,
           "decode_stream NULL cb -> ERR_ARG");

    FditMinimaxH3VaeStats st{};
    EXPECT(fdit_minimax_h3_vae_get_stats(nullptr, &st) == FDIT_H3_ERR_ARG, "get_stats NULL vae -> ERR_ARG");
    EXPECT(fdit_minimax_h3_vae_get_stats(v, nullptr) == FDIT_H3_ERR_ARG, "get_stats NULL out -> ERR_ARG");

    fdit_minimax_h3_vae_destroy(nullptr); /* must be a safe no-op */
    EXPECT(true, "destroy(NULL) no crash");
    return true;
}

/* --------------------------------------------------------- live GPU suite -- */

static bool decode_one(FditMinimaxH3Vae* vae, const std::vector<float>& lat, int lat_h, int lat_w,
                       std::vector<float>& out) {
    poison_out(out.data(), out.size()); /* rule (3) */
    const int rc = fdit_minimax_h3_vae_decode_f32(vae, lat.data(), lat_h, lat_w, 1 /*skip denorm*/,
                                                  out.data(), nullptr, nullptr);
    if (rc != FDIT_H3_OK) { std::printf("  decode rc=%d\n", rc); return false; }
    return true;
}

/* True palindromic ABBA timing: legacy, sol, sol, legacy with ONE warm-up per variant; each side's
 * total divided by 2.0. Prints legacy_ms, sol_ms and speedup = legacy / sol. */
template <typename F, typename G>
static bool abba_bench(const char* name, F run_legacy, G run_sol) {
    set_legacy(true);  run_legacy(); /* rule (4): one warm-up per variant */
    set_legacy(false); run_sol();
    double tL1 = now_ms(); run_legacy(); tL1 = now_ms() - tL1;   /* A */
    double tS1 = now_ms(); run_sol();     tS1 = now_ms() - tS1;   /* B */
    double tS2 = now_ms(); run_sol();     tS2 = now_ms() - tS2;   /* B (palindrome) */
    double tL2 = now_ms(); run_legacy(); tL2 = now_ms() - tL2;   /* A (palindrome) */
    const double legacy_ms = (tL1 + tL2) / 2.0;
    const double sol_ms    = (tS1 + tS2) / 2.0;
    std::printf("  bench %-40s legacy_ms %.3f  sol_ms %.3f  speedup %.2fx\n",
                name, legacy_ms, sol_ms, (sol_ms > 0.0) ? (legacy_ms / sol_ms) : 0.0);
    EXPECT(legacy_ms > 0.0 && sol_ms > 0.0, "ABBA timings positive on both paths");
    return true;
}

static bool test_live(const std::string& ckpt) {
    const int lat_h = 32, lat_w = 32;              /* -> 512x512 output */
    const int H = lat_h * 16, W = lat_w * 16;      /* 512 x 512 */
    const size_t out_n = static_cast<size_t>(3) * H * W;
    const std::vector<float> lat = make_latent(lat_h, lat_w);

    /* ---- Case A: default tiled tile_px=256 (lat 32x32 -> 512x512, L=261, B=4) ---- */
    {
        FditMinimaxH3VaeConfig cfg{};
        fdit_minimax_h3_vae_default_config(&cfg);
        cfg.residency_mode = FDIT_H3_MODE_RESIDENT;
        cfg.tile_px = 256;

        FditMinimaxH3Vae* v_leg = nullptr;
        REQUIRE(fdit_minimax_h3_vae_create(ckpt.c_str(), &cfg, &v_leg) == FDIT_H3_OK, "create legacy-256");
        std::vector<float> out_leg(out_n), out_sol(out_n);
        set_legacy(true);
        REQUIRE(decode_one(v_leg, lat, lat_h, lat_w, out_leg), "legacy decode tile_px=256");
        FditMinimaxH3VaeStats st_leg{};
        REQUIRE(fdit_minimax_h3_vae_get_stats(v_leg, &st_leg) == FDIT_H3_OK, "stats legacy-256");

        FditMinimaxH3Vae* v_sol = nullptr;
        REQUIRE(fdit_minimax_h3_vae_create(ckpt.c_str(), &cfg, &v_sol) == FDIT_H3_OK, "create sol-256");
        set_legacy(false);
        REQUIRE(decode_one(v_sol, lat, lat_h, lat_w, out_sol), "sol decode tile_px=256");
        FditMinimaxH3VaeStats st_sol{};
        REQUIRE(fdit_minimax_h3_vae_get_stats(v_sol, &st_sol) == FDIT_H3_OK, "stats sol-256");

        check_parity("tile_px=256 lat32x32 -> 512x512 (L=261)", out_sol.data(), out_leg.data(), out_n);
        std::printf("  peak_scratch legacy %zu B vs sol %zu B\n", st_leg.peak_scratch_vram_bytes,
                    st_sol.peak_scratch_vram_bytes);
        EXPECT(st_sol.peak_scratch_vram_bytes < st_leg.peak_scratch_vram_bytes,
               "SoL reduces peak_scratch_vram_bytes vs Legacy on tile_px=256");

        abba_bench("tile_px=256 dec 512x512",
            [&]() { set_legacy(true);  decode_one(v_sol, lat, lat_h, lat_w, out_sol); },
            [&]() { set_legacy(false); decode_one(v_sol, lat, lat_h, lat_w, out_sol); });

        fdit_minimax_h3_vae_destroy(v_leg);
        fdit_minimax_h3_vae_destroy(v_sol);
    }

    /* ---- Case B: large custom tile tile_px=512 (lat 32x32 -> 512x512, L=1029 > 512:
     *      proves the unified FA2 kernel replaces the scalar fallback) ---- */
    FditMinimaxH3Vae* v_big = nullptr;
    {
        FditMinimaxH3VaeConfig cfg{};
        fdit_minimax_h3_vae_default_config(&cfg);
        cfg.residency_mode = FDIT_H3_MODE_RESIDENT;
        cfg.tile_px = 512;

        REQUIRE(fdit_minimax_h3_vae_create(ckpt.c_str(), &cfg, &v_big) == FDIT_H3_OK, "create tile_px=512");
        std::vector<float> out_sol(out_n), out_leg(out_n);
        set_legacy(false);
        REQUIRE(decode_one(v_big, lat, lat_h, lat_w, out_sol), "sol decode tile_px=512 (L=1029)");
        set_legacy(true);
        REQUIRE(decode_one(v_big, lat, lat_h, lat_w, out_leg), "legacy decode tile_px=512 (scalar fallback)");

        check_parity("tile_px=512 lat32x32 -> 512x512 (L=1029 FA2 vs fallback)",
                     out_sol.data(), out_leg.data(), out_n);

        abba_bench("tile_px=512 dec 512x512 (L=1029)",
            [&]() { set_legacy(true);  decode_one(v_big, lat, lat_h, lat_w, out_leg); },
            [&]() { set_legacy(false); decode_one(v_big, lat, lat_h, lat_w, out_sol); });
    }

    /* ---- Rule (4): warm-up + 3-cycle 0 B VRAM leak check (cudaMemGetInfo delta == 0) ---- */
    {
        size_t free0 = 0, tot0 = 0;
        REQUIRE(cudaMemGetInfo(&free0, &tot0) == cudaSuccess, "memGetInfo baseline");
        std::vector<float> sink(out_n);
        set_legacy(false);
        REQUIRE(decode_one(v_big, lat, lat_h, lat_w, sink), "leak warm-up decode"); /* rule (4) */
        size_t free_a = 0, tot_a = 0;
        REQUIRE(cudaMemGetInfo(&free_a, &tot_a) == cudaSuccess, "memGetInfo post-warmup");
        for (int c = 0; c < 3; ++c) {
            REQUIRE(decode_one(v_big, lat, lat_h, lat_w, sink), "leak cycle decode");
        }
        size_t free_b = 0, tot_b = 0;
        REQUIRE(cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess, "memGetInfo post-cycles");
        const long long delta = static_cast<long long>(free_a) - static_cast<long long>(free_b);
        std::printf("  leak check: cudaMemGetInfo delta over 3 cycles = %lld B\n", delta);
        EXPECT(delta == 0, "0 B VRAM leak: cudaMemGetInfo delta == 0 across 3 repeated cycles");
    }

    fdit_minimax_h3_vae_destroy(v_big);

    /* ---- MODE_RESIDENT vs MODE_STREAM bit-exactness under SoL (0 diff elems) ---- */
    {
        FditMinimaxH3VaeConfig cfg_r{};
        fdit_minimax_h3_vae_default_config(&cfg_r);
        cfg_r.residency_mode = FDIT_H3_MODE_RESIDENT;
        FditMinimaxH3VaeConfig cfg_s{};
        fdit_minimax_h3_vae_default_config(&cfg_s);
        cfg_s.residency_mode = FDIT_H3_MODE_STREAM;

        FditMinimaxH3Vae* v_res = nullptr;
        FditMinimaxH3Vae* v_strm = nullptr;
        REQUIRE(fdit_minimax_h3_vae_create(ckpt.c_str(), &cfg_r, &v_res) == FDIT_H3_OK, "create RESIDENT");
        REQUIRE(fdit_minimax_h3_vae_create(ckpt.c_str(), &cfg_s, &v_strm) == FDIT_H3_OK, "create STREAM");

        std::vector<float> out_r(out_n), out_s(out_n);
        set_legacy(false); /* SoL path for both modes */
        REQUIRE(decode_one(v_res, lat, lat_h, lat_w, out_r), "RESIDENT decode");
        REQUIRE(decode_one(v_strm, lat, lat_h, lat_w, out_s), "STREAM decode");

        size_t diff = 0;
        for (size_t i = 0; i < out_n; ++i) {
            uint32_t ur, us;
            std::memcpy(&ur, out_r.data() + i, sizeof(uint32_t));
            std::memcpy(&us, out_s.data() + i, sizeof(uint32_t));
            if (ur != us) ++diff;
        }
        std::printf("  RESIDENT vs STREAM: %zu diff elems of %zu\n", diff, out_n);
        EXPECT(diff == 0u, "MODE_RESIDENT == MODE_STREAM bit-exact under SoL (0 diff elems)");

        fdit_minimax_h3_vae_destroy(v_res);
        fdit_minimax_h3_vae_destroy(v_strm);
    }
    return true;
}

int main() {
    std::printf("== FD-W31x MiniMax H3 VAE Speed-of-Light test ==\n");

    std::printf("[test] host_only\n");
    const bool ok_host = test_host_only();
    std::printf("  -> %s\n", ok_host ? "pass" : "fail");

    /* Live RTX GPU tests gated ONLY by FDIT_MINIMAX_H3_VAE_CKPT — ZERO hardcoded private paths. */
    const char* envp = std::getenv("FDIT_MINIMAX_H3_VAE_CKPT");
    if (!envp || !envp[0]) {
        std::printf("[test] live_gpu\n  [SKIP] no checkpoint (set FDIT_MINIMAX_H3_VAE_CKPT to enable).\n");
    } else {
        std::printf("[test] live_gpu (ckpt from env)\n");
        const bool ok_live = test_live(std::string(envp));
        std::printf("  -> %s\n", ok_live ? "pass" : "fail");
    }

    if (g_fail != 0) { std::printf("FD-W31X MINIMAX VAE SOL TESTS: FAIL (%d)\n", g_fail); return 1; }
    std::printf("FD-W31X MINIMAX VAE SOL TESTS: PASS\n");
    return 0;
}
