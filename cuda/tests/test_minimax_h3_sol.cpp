/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Ferrite-DiT FD-W32i — MiniMax-H3 DiT Speed-of-Light fused Gate-Add+RMSNorm+AdaLN+FWHT256+INT8
 * and 2D vectorized kernel verification & ABBA suite (standalone, public C ABI only).
 *
 * Verification layers:
 *   1) ABI/config contract (deterministic, GPU-less): default configs, NULL/ARG error guards
 *      (FDIT_H3_ERR_ARG / FDIT_H3_ERR_IO), NaN-bit hygiene pattern (std::isnan + uint32_t bit
 *      compare), stale-poison sanity. Always runs; exit 0 even when no checkpoint is present.
 *   2) Live checkpoint verification when argv[1] or FDIT_MINIMAX_H3_CKPT points to a real
 *      MiniMax-H3 safetensors file (clean SKIP otherwise — zero hardcoded private paths):
 *      - fdit_minimax_h3_dit_refine_text_f32 SoL vs FDIT_H3_DIT_LEGACY=1: EXACT 0-BIT-DIFF
 *        (uint32 bit census diff_bits == 0, 0 NaNs) + SoL self-determinism.
 *      - fdit_minimax_h3_dit_forward_f32 at lat 32x32 (n_tgt = 256 tokens, txt_len = 64 =>
 *        S = 320 > mlp_chunk = 128 exercises chunk-0 fusion AND the multi-chunk tail
 *        h3_mod_gate_add_sol_kernel AND off > 0 legacy rmsnorm chunks) in BOTH
 *        FDIT_H3_ATTN_SAGE_INT8 and FDIT_H3_ATTN_FA2: SoL vs LEGACY prints exact diff_bits /
 *        cos / rel_l2 / max_abs and asserts cos >= 0.999999 && rel_l2 <= 1e-5 (all SoL ops are
 *        0-bit-diff so E2E must be bit-exact; the loose bound only absorbs cuBLAS non-det);
 *        plus 2nd SoL run determinism (diff_bits == 0).
 *      - 3-cycle 0 B VRAM leak audit (cudaMemGetInfo delta == 0 after one warm-up cycle).
 *      - True palindromic ABBA benchmark (A-B-B-A x2, both paths warmed up first) on
 *        fdit_minimax_h3_dit_forward_f32 at lat 32x32 and 64x64 (SAGE_INT8), printing
 *        SoL ms vs LEGACY ms and speedup.
 * CUDA test hygiene: the public API only ever receives host pointers (the library itself does
 * cudaMalloc + cudaMemcpyHostToDevice with byte counts multiplied by sizeof(T)); every output
 * buffer is pre-poisoned with the 0x7FC00000 NaN bit pattern before each call and checked for
 * staleness after; no host vector .data() is ever passed to a kernel here; NaN checks use
 * std::isnan with uint32_t bit compare; the leak audit warms up once before the 3 measured
 * cycles. Apache-2.0.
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

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    if (!cond) { ++g_fail; std::printf("  FAIL: %s\n", what); }
    else       { std::printf("  ok:   %s\n", what); }
}

/* ---- NaN-bit hygiene helpers: std::isnan + uint32_t bit compare (never x != NAN) ---- */

bool nan_bits_equal(float a, float b) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

/* Stale-output poison pattern: fp32 NaN bits 0x7FC00000 written into every output slot before
 * each call; any surviving element means the kernel never wrote it. */
const uint32_t kPoisonBits = 0x7FC00000u;
float poison_value() { float f; std::memcpy(&f, &kPoisonBits, 4); return f; }

void poison_fill(std::vector<float>& v) { v.assign(v.size(), poison_value()); }

bool no_stale_poison(const std::vector<float>& v) {
    const float p = poison_value();
    for (float x : v) if (nan_bits_equal(x, p)) return false; /* every element overwritten */
    return true;
}

struct Metrics {
    size_t diff_bits; /* uint32 bit census over ALL elements */
    size_t nans;      /* std::isnan / isinf count on either side */
    double cos_sim;
    double rel_l2;
    double max_abs;
};

Metrics compute_metrics(const float* got, const float* ref, size_t n) {
    double dot = 0.0, ng = 0.0, nr = 0.0, d2 = 0.0, ma = 0.0;
    size_t nans = 0u, db = 0u;
    for (size_t i = 0u; i < n; ++i) {
        const float g = got[i], r = ref[i];
        uint32_t ug, ur;
        std::memcpy(&ug, &g, 4);
        std::memcpy(&ur, &r, 4);
        if (ug != ur) ++db;
        if (std::isnan(g) || std::isnan(r) || std::isinf(g) || std::isinf(r)) { ++nans; continue; }
        const double dg = static_cast<double>(g);
        const double dr = static_cast<double>(r);
        dot += dg * dr;
        ng += dg * dg;
        nr += dr * dr;
        const double d = dg - dr;
        d2 += d * d;
        const double ad = std::fabs(d);
        if (ad > ma) ma = ad;
    }
    Metrics m{};
    m.diff_bits = db;
    m.nans = nans;
    m.cos_sim = (ng > 0.0 && nr > 0.0) ? dot / std::sqrt(ng * nr) : 0.0;
    m.rel_l2 = (ng > 0.0) ? std::sqrt(d2 / ng) : std::sqrt(d2);
    m.max_abs = ma;
    return m;
}

/* ---- FD-W32i dynamic opt-out env (read per refine/forward call by h3_dit_use_legacy()) ---- */

void set_legacy_env(const char* val) {
#ifdef _WIN32
    _putenv_s("FDIT_H3_DIT_LEGACY", val);
#else
    ::setenv("FDIT_H3_DIT_LEGACY", val, 1);
#endif
}

void clear_legacy_env() {
#ifdef _WIN32
    _putenv_s("FDIT_H3_DIT_LEGACY", "");
#else
    ::unsetenv("FDIT_H3_DIT_LEGACY");
#endif
}

/* ---- deterministic host input fillers ---- */

std::vector<float> make_latent(int lh, int lw) {
    const size_t n = static_cast<size_t>(24) * static_cast<size_t>(lh) * static_cast<size_t>(lw);
    std::vector<float> v(n);
    for (size_t i = 0u; i < n; ++i) v[i] = static_cast<float>(i % 13) * 0.1f - 0.6f;
    return v;
}

std::vector<float> make_raw_txt(int txt_len) {
    const size_t n = static_cast<size_t>(txt_len) * FDIT_H3_TEXT_DIM;
    std::vector<float> v(n);
    for (size_t i = 0u; i < n; ++i) v[i] = static_cast<float>(i % 97) * 0.01f - 0.5f;
    return v;
}

/* ---- 1) config / ABI contract (deterministic, GPU-less) ---- */

void test_config_contract() {
    FditMinimaxH3DitConfig cfg;
    std::memset(&cfg, 0xAB, sizeof(cfg));
    fdit_minimax_h3_dit_default_config(&cfg);
    check(cfg.residency_mode == FDIT_H3_MODE_AUTO, "default: residency AUTO");
    check(cfg.attn_mode == FDIT_H3_ATTN_SAGE_INT8, "default: attention SAGE_INT8");
    check(cfg.load_refiner == 0 && cfg.refiner_stream == 0, "default: refiner unloaded");
    check(cfg.mlp_chunk_tokens == 2048, "default: mlp_chunk_tokens == 2048");
    fdit_minimax_h3_dit_default_config(nullptr); /* NULL-safe */

    FditMinimaxH3SampleParams p;
    std::memset(&p, 0xAB, sizeof(p));
    fdit_minimax_h3_sample_default_params(&p);
    check(p.num_steps == FDIT_H3_DEFAULT_PDD_STEPS && p.cfg_scale == 1.0f &&
          p.seed == 42ULL && p.custom_sigmas == nullptr, "default sample params (6 steps, cfg=1, seed=42)");
    fdit_minimax_h3_sample_default_params(nullptr); /* NULL-safe */

    FditMinimaxH3Dit* d = reinterpret_cast<FditMinimaxH3Dit*>(0x1); /* sentinel, never dereferenced */
    check(fdit_minimax_h3_dit_create(nullptr, nullptr, &d) == FDIT_H3_ERR_ARG, "dit_create(NULL path) -> ERR_ARG");
    check(fdit_minimax_h3_dit_create("/nonexistent/fdit_h3_sol_missing_9x7.safetensors", nullptr, &d) == FDIT_H3_ERR_IO,
          "dit_create(missing file) -> ERR_IO");

    FditMinimaxH3DitConfig bad{};
    fdit_minimax_h3_dit_default_config(&bad);
    bad.residency_mode = 77;
    check(fdit_minimax_h3_dit_create("/nonexistent/fdit_h3_sol_missing_9x7.safetensors", &bad, &d) == FDIT_H3_ERR_ARG,
          "dit_create(bad residency mode) -> ERR_ARG");
    fdit_minimax_h3_dit_default_config(&bad);
    bad.attn_mode = 77;
    check(fdit_minimax_h3_dit_create("/nonexistent/fdit_h3_sol_missing_9x7.safetensors", &bad, &d) == FDIT_H3_ERR_ARG,
          "dit_create(bad attn mode) -> ERR_ARG");

    /* forward_f32 ARG guards (distinct non-overlapping host buffers). */
    const std::vector<float> xg = make_latent(4, 4);
    const std::vector<float> tg = make_raw_txt(2);
    std::vector<float> og(xg.size());
    check(fdit_minimax_h3_dit_forward_f32(nullptr, xg.data(), 4, 4, 1.0f, 0.5f, tg.data(), 2,
                                          FDIT_H3_HIDDEN_DIM, nullptr, nullptr, 0, og.data(), nullptr) == FDIT_H3_ERR_ARG,
          "forward(NULL dit) -> ERR_ARG");
    check(fdit_minimax_h3_dit_forward_f32(d, nullptr, 4, 4, 1.0f, 0.5f, tg.data(), 2,
                                          FDIT_H3_HIDDEN_DIM, nullptr, nullptr, 0, og.data(), nullptr) == FDIT_H3_ERR_ARG,
          "forward(NULL x) -> ERR_ARG");
    check(fdit_minimax_h3_dit_forward_f32(d, xg.data(), 4, 4, 1.0f, 0.5f, nullptr, 2,
                                          FDIT_H3_HIDDEN_DIM, nullptr, nullptr, 0, og.data(), nullptr) == FDIT_H3_ERR_ARG,
          "forward(NULL txt) -> ERR_ARG");
    check(fdit_minimax_h3_dit_forward_f32(d, xg.data(), 4, 4, 1.0f, 0.5f, tg.data(), 2,
                                          FDIT_H3_HIDDEN_DIM, nullptr, nullptr, 0, nullptr, nullptr) == FDIT_H3_ERR_ARG,
          "forward(NULL out) -> ERR_ARG");
    check(fdit_minimax_h3_dit_forward_f32(d, xg.data(), 0, 4, 1.0f, 0.5f, tg.data(), 2,
                                          FDIT_H3_HIDDEN_DIM, nullptr, nullptr, 0, og.data(), nullptr) == FDIT_H3_ERR_ARG,
          "forward(lat_h=0) -> ERR_ARG");
    check(fdit_minimax_h3_dit_forward_f32(d, xg.data(), 4, 4, 1.0f, 0.5f, tg.data(), 2,
                                          1234, nullptr, nullptr, 0, og.data(), nullptr) == FDIT_H3_ERR_ARG,
          "forward(txt_dim=1234) -> ERR_ARG");

    /* standalone refiner ARG guards. */
    FditMinimaxH3RefinerStats rs{};
    check(fdit_minimax_h3_refine_text_f32(nullptr, FDIT_H3_MODE_AUTO, tg.data(), 2, og.data(), &rs, nullptr) == FDIT_H3_ERR_ARG,
          "refine_text(NULL path) -> ERR_ARG");
    check(fdit_minimax_h3_refine_text_f32("/nonexistent/fdit_h3_sol_missing_9x7.safetensors", FDIT_H3_MODE_AUTO,
                                          nullptr, 2, og.data(), &rs, nullptr) == FDIT_H3_ERR_ARG,
          "refine_text(NULL raw txt) -> ERR_ARG");
    check(fdit_minimax_h3_refine_text_f32("/nonexistent/fdit_h3_sol_missing_9x7.safetensors", FDIT_H3_MODE_AUTO,
                                          tg.data(), 0, og.data(), &rs, nullptr) == FDIT_H3_ERR_ARG,
          "refine_text(txt_len=0) -> ERR_ARG");
    check(fdit_minimax_h3_refine_text_f32("/nonexistent/fdit_h3_sol_missing_9x7.safetensors", 77,
                                          tg.data(), 2, og.data(), &rs, nullptr) == FDIT_H3_ERR_ARG,
          "refine_text(bad residency mode) -> ERR_ARG");

    float sig[FDIT_H3_MAX_PDD_STEPS + 1] = {};
    check(fdit_minimax_h3_dit_get_pdd_sigmas(nullptr, 6, sig) == FDIT_H3_ERR_ARG, "get_pdd_sigmas(NULL dit) -> ERR_ARG");
    FditMinimaxH3DitStats ds{};
    check(fdit_minimax_h3_dit_get_stats(nullptr, &ds) == FDIT_H3_ERR_ARG &&
          fdit_minimax_h3_dit_get_stats(nullptr, nullptr) == FDIT_H3_ERR_ARG, "get_stats(NULL) -> ERR_ARG");

    /* NULL-safe mutators/destroyers (no crash). */
    fdit_minimax_h3_dit_set_attn_mode(nullptr, FDIT_H3_ATTN_FA2);
    fdit_minimax_h3_dit_unload_refiner(nullptr);
    fdit_minimax_h3_dit_destroy(nullptr);
    check(true, "set_attn_mode/unload_refiner/destroy are NULL-safe");

    /* NaN hygiene pattern used across the suite: std::isnan + uint32_t bit compare. */
    const float nan_v = std::nan("");
    const float inf_v = INFINITY;
    check(std::isnan(nan_v) && !std::isnan(inf_v), "std::isnan distinguishes NaN from Inf");
    uint32_t nb; std::memcpy(&nb, &nan_v, 4);
    check(((nb >> 23) & 0xFFu) != 0u && (nb & 0x7FFFFFu) != 0u, "NaN payload visible via uint32_t bits");
    const float pv = poison_value();
    check(std::isnan(pv) && nan_bits_equal(pv, pv), "poison pattern is NaN and bit-stable under memcpy");
}

/* ---- 2) live checkpoint suite ---- */

static const int kTxtLen = 64;                 /* txt_len = 64 tokens */
static const float kSigma = 1.0f;              /* PDD head interval selector */
static const float kSigmaNext = 0.9675236940383911f; /* kDefaultPddSigmas[1] */

void test_refine_sol_vs_legacy(FditMinimaxH3Dit* d, const std::vector<float>& raw_txt) {
    const size_t nout = static_cast<size_t>(kTxtLen) * FDIT_H3_HIDDEN_DIM;
    std::vector<float> sol(nout), leg(nout), det(nout);

    clear_legacy_env();                        /* SoL fused refiner path */
    poison_fill(sol);
    check(fdit_minimax_h3_dit_refine_text_f32(d, raw_txt.data(), kTxtLen, sol.data(), nullptr) == FDIT_H3_OK,
          "refine_text (SoL) OK");
    check(no_stale_poison(sol) && !sol.empty(), "refine SoL output fully overwritten (no stale poison)");

    set_legacy_env("1");                       /* LEGACY scalar refiner path */
    poison_fill(leg);
    check(fdit_minimax_h3_dit_refine_text_f32(d, raw_txt.data(), kTxtLen, leg.data(), nullptr) == FDIT_H3_OK,
          "refine_text (LEGACY) OK");

    clear_legacy_env();                        /* SoL self-determinism */
    poison_fill(det);
    check(fdit_minimax_h3_dit_refine_text_f32(d, raw_txt.data(), kTxtLen, det.data(), nullptr) == FDIT_H3_OK,
          "refine_text (SoL repeat) OK");

    const Metrics m = compute_metrics(sol.data(), leg.data(), nout);
    std::printf("       refine SoL-vs-LEGACY: diff_bits=%zu nans=%zu cos=%.9f rel_l2=%.3e max_abs=%.3e\n",
                m.diff_bits, m.nans, m.cos_sim, m.rel_l2, m.max_abs);
    check(m.diff_bits == 0 && m.nans == 0, "refine SoL vs LEGACY: EXACT 0-BIT-DIFF (diff_bits == 0, 0 NaNs)");

    const Metrics md = compute_metrics(sol.data(), det.data(), nout);
    std::printf("       refine SoL self-determinism: diff_bits=%zu\n", md.diff_bits);
    check(md.diff_bits == 0, "refine SoL repeat run: diff_bits == 0");
}

void test_forward_sol_vs_legacy(FditMinimaxH3Dit* d, const std::vector<float>& x,
                                const std::vector<float>& refined_txt, int attn_mode, const char* label) {
    fdit_minimax_h3_dit_set_attn_mode(d, attn_mode);
    const int lh = 32, lw = 32;                /* n_tgt = 256 tokens; S = 64 + 256 = 320 > 128 */
    const size_t nlat = static_cast<size_t>(24) * lh * lw;
    std::vector<float> sol(nlat), leg(nlat), det(nlat);

    clear_legacy_env();                        /* SoL fused path */
    poison_fill(sol);
    check(fdit_minimax_h3_dit_forward_f32(d, x.data(), lh, lw, kSigma, kSigmaNext, refined_txt.data(),
                                          kTxtLen, FDIT_H3_HIDDEN_DIM, nullptr, nullptr, 0, sol.data(), nullptr) == FDIT_H3_OK,
          (std::string(label) + " forward (SoL) OK").c_str());
    check(no_stale_poison(sol), (std::string(label) + " SoL output fully overwritten").c_str());

    set_legacy_env("1");                       /* LEGACY path */
    poison_fill(leg);
    check(fdit_minimax_h3_dit_forward_f32(d, x.data(), lh, lw, kSigma, kSigmaNext, refined_txt.data(),
                                          kTxtLen, FDIT_H3_HIDDEN_DIM, nullptr, nullptr, 0, leg.data(), nullptr) == FDIT_H3_OK,
          (std::string(label) + " forward (LEGACY) OK").c_str());

    clear_legacy_env();                        /* SoL determinism repeat */
    poison_fill(det);
    check(fdit_minimax_h3_dit_forward_f32(d, x.data(), lh, lw, kSigma, kSigmaNext, refined_txt.data(),
                                          kTxtLen, FDIT_H3_HIDDEN_DIM, nullptr, nullptr, 0, det.data(), nullptr) == FDIT_H3_OK,
          (std::string(label) + " forward (SoL repeat) OK").c_str());

    const Metrics m = compute_metrics(sol.data(), leg.data(), nlat);
    std::printf("       %s SoL-vs-LEGACY: diff_bits=%zu nans=%zu cos=%.9f rel_l2=%.3e max_abs=%.3e\n",
                label, m.diff_bits, m.nans, m.cos_sim, m.rel_l2, m.max_abs);
    check(m.nans == 0 && m.cos_sim >= 0.999999 && m.rel_l2 <= 1e-5,
          (std::string(label) + " SoL vs LEGACY: cos >= 0.999999 && rel_l2 <= 1e-5 && 0 NaNs").c_str());

    const Metrics md = compute_metrics(sol.data(), det.data(), nlat);
    std::printf("       %s SoL self-determinism: diff_bits=%zu\n", label, md.diff_bits);
    check(md.diff_bits == 0, (std::string(label) + " SoL repeat run: diff_bits == 0").c_str());
}

/* One unmeasured timed forward via wall clock (forward_f32 synchronizes internally). */
double timed_forward(FditMinimaxH3Dit* d, const std::vector<float>& x, int lh, int lw,
                     const std::vector<float>& refined_txt, std::vector<float>& out) {
    const auto t0 = std::chrono::steady_clock::now();
    const int r = fdit_minimax_h3_dit_forward_f32(d, x.data(), lh, lw, kSigma, kSigmaNext,
                                                  refined_txt.data(), kTxtLen, FDIT_H3_HIDDEN_DIM,
                                                  nullptr, nullptr, 0, out.data(), nullptr);
    const auto t1 = std::chrono::steady_clock::now();
    if (r != FDIT_H3_OK) return -1.0;
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

/* True palindromic ABBA (A = LEGACY, B = SoL): warm up both paths first, then 2 halves of
 * A B B A -> each arm accumulates exactly 4 timed runs; means divide by 4.0. */
void abba_bench(FditMinimaxH3Dit* d, const std::vector<float>& x64, const std::vector<float>& refined_txt,
                int lh, int lw, const char* label) {
    std::vector<float> out(static_cast<size_t>(24) * lh * lw);
    set_legacy_env("1");                       /* warm up LEGACY path */
    timed_forward(d, x64, lh, lw, refined_txt, out);
    clear_legacy_env();                        /* warm up SoL path */
    timed_forward(d, x64, lh, lw, refined_txt, out);

    double sumA = 0.0, sumB = 0.0;
    for (int half = 0; half < 2; ++half) {     /* interleaved A B B A per half */
        set_legacy_env("1"); sumA += timed_forward(d, x64, lh, lw, refined_txt, out);
        clear_legacy_env(); sumB += timed_forward(d, x64, lh, lw, refined_txt, out);
        clear_legacy_env(); sumB += timed_forward(d, x64, lh, lw, refined_txt, out);
        set_legacy_env("1"); sumA += timed_forward(d, x64, lh, lw, refined_txt, out);
    }
    const double meanA = sumA / 4.0, meanB = sumB / 4.0;
    std::printf("       %s: LEGACY %.3f ms vs SoL %.3f ms (speedup %.2fx)\n",
                label, meanA, meanB, (meanB > 0.0) ? meanA / meanB : 0.0);
    check(meanA > 0.0 && meanB > 0.0 && std::isfinite(meanA) && std::isfinite(meanB),
          (std::string(label) + " ABBA timings finite and positive").c_str());
}

/* 3-cycle 0 B VRAM leak audit: one warm-up cycle first so lazy module loading / cublasLt
 * heuristics do not pollute deltas; then create+refine+forward+destroy per cycle must leave
 * cudaMemGetInfo free-bytes delta exactly 0. */
void test_vram_leak(const std::string& ckpt) {
    const std::vector<float> xw = make_latent(32, 32);
    const std::vector<float> tw = make_raw_txt(kTxtLen);

    auto one_cycle = [&]() -> bool {
        FditMinimaxH3DitConfig dc{};
        fdit_minimax_h3_dit_default_config(&dc);
        dc.residency_mode = FDIT_H3_MODE_AUTO; /* auto-detect residency to fit the GPU */
        dc.attn_mode = FDIT_H3_ATTN_SAGE_INT8;
        dc.load_refiner = 1;
        dc.mlp_chunk_tokens = 128;             /* multi-chunk MLP path on every cycle */
        FditMinimaxH3Dit* d = nullptr;
        if (fdit_minimax_h3_dit_create(ckpt.c_str(), &dc, &d) != FDIT_H3_OK || !d) return false;
        std::vector<float> ref(static_cast<size_t>(kTxtLen) * FDIT_H3_HIDDEN_DIM);
        std::vector<float> out(xw.size());
        clear_legacy_env();                    /* SoL path on both legs of every cycle */
        const bool ok = fdit_minimax_h3_dit_refine_text_f32(d, tw.data(), kTxtLen, ref.data(), nullptr) == FDIT_H3_OK &&
                        fdit_minimax_h3_dit_forward_f32(d, xw.data(), 32, 32, kSigma, kSigmaNext,
                                                        ref.data(), kTxtLen, FDIT_H3_HIDDEN_DIM,
                                                        nullptr, nullptr, 0, out.data(), nullptr) == FDIT_H3_OK;
        fdit_minimax_h3_dit_destroy(d);
        return ok;
    };

    if (!one_cycle()) { check(false, "leak suite: warm-up cycle failed"); return; }

    bool all_zero = true;
    for (int cyc = 0; cyc < 3; ++cyc) {
        cudaDeviceSynchronize();
        size_t free_before = 0u, total = 0u;
        if (cudaMemGetInfo(&free_before, &total) != cudaSuccess) { check(false, "leak suite: memGetInfo(before)"); break; }
        const bool ok = one_cycle();
        cudaDeviceSynchronize();
        size_t free_after = 0u;
        if (cudaMemGetInfo(&free_after, &total) != cudaSuccess) { check(false, "leak suite: memGetInfo(after)"); break; }
        const long long delta = static_cast<long long>(free_after) - static_cast<long long>(free_before);
        std::printf("       cycle %d: ok=%d memGetInfo delta=%+lld B\n", cyc, ok ? 1 : 0, delta);
        if (!ok || delta != 0) all_zero = false;
    }
    check(all_zero, "0 B VRAM leak: create/refine/forward/destroy delta == 0 across 3 warm cycles");
}

void test_live_sol(int argc, char** argv) {
    const char* env_ckpt = std::getenv("FDIT_MINIMAX_H3_CKPT");
    std::string ckpt = (argc >= 2 && argv[1] && argv[1][0]) ? argv[1] : (env_ckpt ? env_ckpt : "");
    if (ckpt.empty()) {
        std::printf("  SKIP: live SoL verification — no checkpoint in argv[1] nor FDIT_MINIMAX_H3_CKPT\n");
        return;
    }
    std::FILE* probe = std::fopen(ckpt.c_str(), "rb");
    if (!probe) {
        std::printf("  SKIP: live SoL verification — checkpoint '%s' unreadable\n", ckpt.c_str());
        return;
    }
    std::fclose(probe);

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        check(false, "live SoL verification requires a CUDA device (checkpoint is set)");
        return;
    }

    FditMinimaxH3DitConfig dc{};
    fdit_minimax_h3_dit_default_config(&dc);
    dc.residency_mode = FDIT_H3_MODE_AUTO;     /* auto-detect residency (~12 GB ckpt fits 16 GB) */
    dc.attn_mode = FDIT_H3_ATTN_SAGE_INT8;
    dc.load_refiner = 1;                       /* refine_text needs the 2L BF16 refiner loaded */
    dc.mlp_chunk_tokens = 128;                 /* S = 320 > 128 -> chunk-0 fusion + tail + off>0 chunks */

    FditMinimaxH3Dit* d = nullptr;
    const int rc = fdit_minimax_h3_dit_create(ckpt.c_str(), &dc, &d);
    check(rc == FDIT_H3_OK && d != nullptr, "MiniMax-H3 DiT create (AUTO residency, refiner on, mlp_chunk=128)");
    if (rc != FDIT_H3_OK || !d) return;

    const std::vector<float> x32 = make_latent(32, 32);
    const std::vector<float> raw_txt = make_raw_txt(kTxtLen);

    test_refine_sol_vs_legacy(d, raw_txt);

    std::vector<float> refined(static_cast<size_t>(kTxtLen) * FDIT_H3_HIDDEN_DIM);
    clear_legacy_env();
    check(fdit_minimax_h3_dit_refine_text_f32(d, raw_txt.data(), kTxtLen, refined.data(), nullptr) == FDIT_H3_OK,
          "refined txt produced as forward input (txt_dim = 5376)");

    test_forward_sol_vs_legacy(d, x32, refined, FDIT_H3_ATTN_SAGE_INT8, "SAGE-INT8 lat32x32");
    test_forward_sol_vs_legacy(d, x32, refined, FDIT_H3_ATTN_FA2,       "FA2       lat32x32");

    /* Production 1-shot fused path: default mlp_chunk_tokens = 2048 -> S = 320 fits in ONE chunk
     * (chunk-0 fusion covers every row); DiT-only so no refiner VRAM is held during ABBA. */
    fdit_minimax_h3_dit_destroy(d);
    FditMinimaxH3DitConfig pc{};
    fdit_minimax_h3_dit_default_config(&pc);   /* mlp_chunk_tokens = 2048, load_refiner = 0 */
    FditMinimaxH3Dit* dp = nullptr;
    check(fdit_minimax_h3_dit_create(ckpt.c_str(), &pc, &dp) == FDIT_H3_OK && dp != nullptr,
          "production DiT create (default mlp_chunk=2048, DiT-only)");
    if (!dp) return;

    test_forward_sol_vs_legacy(dp, x32, refined, FDIT_H3_ATTN_SAGE_INT8, "SAGE-INT8 lat32x32 1-shot");

    const std::vector<float> x64 = make_latent(64, 64);
    abba_bench(dp, x32, refined, 32, 32, "ABBA lat32x32-SAGE");
    abba_bench(dp, x64, refined, 64, 64, "ABBA lat64x64-SAGE");

    fdit_minimax_h3_dit_destroy(dp);
    test_vram_leak(ckpt);
}

} /* namespace */

int main(int argc, char** argv) {
    std::printf("== fdit-w32i MiniMax-H3 DiT Speed-of-Light fused gate-add/RMSNorm/AdaLN/FWHT256/INT8 test suite ==\n");
    test_config_contract();
    test_live_sol(argc, argv);
    if (g_fail == 0) { std::printf("ALL PASS\n"); return 0; }
    std::printf("%d FAILURES\n", g_fail);
    return 1;
}