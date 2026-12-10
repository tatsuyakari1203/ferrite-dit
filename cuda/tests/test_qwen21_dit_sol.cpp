/*
 * Ferrite-DiT FD-W32e — Qwen-Image-2.1 DiT Speed-of-Light fused uint4 elementwise/norm/RoPE
 * kernels + QKV 3x->1x prequant deduplication verification suite.
 *
 * Verification layers:
 *   1) ABI/config contract (deterministic, GPU-less): defaults, NULL guards, error codes,
 *      NaN-bit hygiene pattern (std::isnan + uint32_t bit compare), stale-poison sanity.
 *   2) Live E2E verification when FDIT_QWEN21_CKPT (Base) and/or FDIT_QWEN21_TURBO_CKPT (Turbo)
 *      is set (clean SKIP when neither is set; checkpoints are read ONLY from those env vars —
 *      zero hardcoded private paths): FDIT_Q21_DIT_OPS_LEGACY=0 (SoL) is compared against =1
 *      (Legacy) on BOTH prefix-cache MISS (txt=128 + ref 16x32=512 + target 32x32=1024) AND
 *      prefix-cache HIT (target 32x32=1024): cos >= 0.999, rel_l2 <= 5e-2, all finite, no stale
 *      0x7FC00000 poison, HIT-vs-MISS consistency (rel_l2 < 1e-2), uint32 bit-exact determinism
 *      between two SoL calls, and a 3-cycle 0 B VRAM leak check after one warm-up cycle.
 *      Tolerance rationale: the single-kernel LayerNorm/ZCRMSNorm diff is <= 1 BF16 ULP
 *      (rel_l2 ~1.4e-5 from IEEE-754 FP32 uint4 vs stride-256 sum order) while GELU / QKV-dedup /
 *      QK-Norm+RoPE / ResGate are 0-bit-diff; the 32-layer x 192 INT8-ConvRot GEMMs then amplify
 *      that 1-ULP LayerNorm rounding across INT8 bins to ~2.3e-2 (Base) / ~3.8e-2 (Turbo Sage).
 *      Turbo suite (FDIT_QWEN21_TURBO_CKPT): prefix_len == 0 target-only step exercises the
 *      SageAttention path on blocks 1..31 including q21_concat_qkv_u4_sol_kernel, compared
 *      SoL-vs-Legacy with the same tolerances plus palindromic ABBA timing.
 *   3) True palindromic ABBA timing (legacy, sol, sol, legacy; 1 warmup + 2 reps x 2 halves,
 *      means divide by 4.0) for MISS and HIT on Base and for the Turbo prefix_len=0 Sage step.
 * CUDA test hygiene: every host->device transfer uses cudaMalloc + cudaMemcpyHostToDevice with
 * byte counts multiplied by sizeof(T); device output buffers are poisoned with the 0x7FC00000 NaN
 * bit pattern before every forward call and checked for staleness after; no host vector .data()
 * is ever passed to a kernel; NaN checks use std::isnan with uint32_t bit compare. Apache-2.0.
 */

#include "fdit_qwen21_dit.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    if (!cond) { ++g_fail; std::printf("  FAIL: %s\n", what); }
    else       { std::printf("  ok:   %s\n", what); }
}

bool nan_bits_equal(float a, float b) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double na = 0.0, nd = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        na += static_cast<double>(a[i]) * a[i];
        const double d = static_cast<double>(a[i]) - b[i];
        nd += d * d;
    }
    return (na > 0.0) ? std::sqrt(nd / na) : std::sqrt(nd);
}

double cos_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v) if (std::isnan(x) || std::isinf(x)) return false;
    return true;
}

/* Stale-output poison pattern: fp32 NaN bits 0x7FC00000 written into d_out before every step. */
const uint32_t kPoisonBits = 0x7FC00000u;
float poison_value() { float f; std::memcpy(&f, &kPoisonBits, 4); return f; }

/* FD-W32e dynamic opt-out env (read per forward_impl call by q21_ops_use_legacy()). */
void set_ops_legacy_env(const char* val) {
#ifdef _WIN32
    _putenv_s("FDIT_Q21_DIT_OPS_LEGACY", val);
#else
    ::setenv("FDIT_Q21_DIT_OPS_LEGACY", val, 1);
#endif
}

/* ---- 1) config / ABI contract (deterministic, GPU-less) ---- */
void test_config_contract() {
    FditQwen21DitConfig cfg;
    std::memset(&cfg, 0xAB, sizeof(cfg));
    fdit_qwen21_dit_default_config(&cfg);
    check(cfg.use_prefix_kv_cache == 1, "default: prefix kv cache ON");
    check(cfg.prefix_cache_int8 == 0, "default: int8 prefix cache OFF");
    check(cfg.use_sage_attn_blks_1_31 == 1, "default: sage blks 1..31 ON");
    check(cfg.stream_blocks_low_vram == 0, "default: no low-vram streaming");
    check(cfg.reserved[0] == 0 && cfg.reserved[1] == 0 && cfg.reserved[2] == 0 && cfg.reserved[3] == 0,
          "default: reserved zeroed");

    fdit_qwen21_dit_clear_prefix_cache(nullptr);                  /* NULL-safe */
    fdit_qwen21_dit_free(nullptr);                                /* NULL-safe */

    FditQwen21Dit* out = reinterpret_cast<FditQwen21Dit*>(0x1);   /* sentinel, never dereferenced */
    check(fdit_qwen21_dit_load(nullptr, nullptr, &out) == FDIT_QWEN21_ERR_ARG, "load(NULL path) -> ERR_ARG");
    check(fdit_qwen21_dit_load("/nonexistent/qwen21_sol_missing_9x7.safetensors", nullptr, &out) == FDIT_QWEN21_ERR_IO,
          "load(missing file) -> ERR_IO");

    FditQwen21StepInput in;
    std::memset(&in, 0, sizeof(in));
    float dummy = 0.0f;
    check(fdit_qwen21_dit_forward_step_f32(nullptr, &in, &dummy, nullptr) == FDIT_QWEN21_ERR_ARG,
          "forward(NULL ctx) -> ERR_ARG");
    check(fdit_qwen21_dit_forward_step_f32(out, nullptr, &dummy, nullptr) == FDIT_QWEN21_ERR_ARG,
          "forward(NULL in) -> ERR_ARG");

    /* NaN hygiene pattern used across the suite: std::isnan + uint32_t bit compare. */
    const float nan_v = std::nan("");
    const float inf_v = INFINITY;
    check(std::isnan(nan_v) && !std::isnan(inf_v), "std::isnan distinguishes NaN from Inf");
    uint32_t nb; std::memcpy(&nb, &nan_v, 4);
    check(((nb >> 23) & 0xFFu) != 0u && (nb & 0x7FFFFFu) != 0u, "NaN payload visible via uint32_t bits");

    /* Poison-pattern sanity: the stale marker is a genuine NaN and bit-exact round-trips. */
    const float p = poison_value();
    check(std::isnan(p) && nan_bits_equal(p, p), "poison pattern is NaN and bit-stable under memcpy");
}

/* ---- live buffers / step helpers ---- */
struct RefBuf { float* d = nullptr; std::vector<float> h; int h_lat = 0; int w_lat = 0; };

struct LiveCfg {
    long hw = 0;                              /* target latent side (h_lat == w_lat) */
    int txt_len = 0;
    std::vector<std::pair<int, int>> refs;     /* (h_lat, w_lat) per reference latent */
};

struct LiveBuffers {
    float* d_txt = nullptr; float* d_x = nullptr; float* d_out = nullptr;
    std::vector<float> h_txt, h_x;
    std::vector<RefBuf> refs;
    std::vector<FditQwen21RefLatent> ref_descs;   /* stable device-pointer descriptors */
};

bool live_alloc(LiveBuffers& b, const LiveCfg& cfg) {
    const int dim = 4096;
    const size_t n_tok = static_cast<size_t>(cfg.hw) * static_cast<size_t>(cfg.hw);   /* h_lat*w_lat target tokens */
    b.h_txt.assign(static_cast<size_t>(cfg.txt_len) * dim, 0.0f);
    b.h_x.assign(n_tok * 64, 0.0f);
    for (size_t i = 0; i < b.h_txt.size(); ++i) b.h_txt[i] = static_cast<float>(i % 97) * 0.01f - 0.5f;
    for (size_t i = 0; i < b.h_x.size(); ++i)   b.h_x[i]   = static_cast<float>(i % 13) * 0.1f - 0.6f;
    if (cudaMalloc(&b.d_txt, b.h_txt.size() * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&b.d_x,   b.h_x.size()   * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&b.d_out, b.h_x.size()   * sizeof(float)) != cudaSuccess) return false;
    b.refs.resize(cfg.refs.size());
    b.ref_descs.resize(cfg.refs.size());
    for (size_t r = 0; r < cfg.refs.size(); ++r) {
        RefBuf& rb = b.refs[r];
        rb.h_lat = cfg.refs[r].first; rb.w_lat = cfg.refs[r].second;
        rb.h.assign(64ull * static_cast<size_t>(rb.h_lat) * static_cast<size_t>(rb.w_lat), 0.0f);
        for (size_t i = 0; i < rb.h.size(); ++i) rb.h[i] = static_cast<float>((i + r) % 89) * 0.02f - 0.9f;
        if (cudaMalloc(&rb.d, rb.h.size() * sizeof(float)) != cudaSuccess) return false;
        b.ref_descs[r].latent_64chw_dev = rb.d;
        b.ref_descs[r].h_lat = rb.h_lat;
        b.ref_descs[r].w_lat = rb.w_lat;
        b.ref_descs[r].slot_idx = 0;   /* clamped to [0, txt_len]: refs splice at stream head */
    }
    return true;
}

void live_free(LiveBuffers& b) {
    cudaFree(b.d_txt); b.d_txt = nullptr;
    cudaFree(b.d_x);   b.d_x = nullptr;
    cudaFree(b.d_out); b.d_out = nullptr;
    for (RefBuf& rb : b.refs) { cudaFree(rb.d); rb.d = nullptr; }
    b.refs.clear();
    b.ref_descs.clear();
}

void live_upload(const LiveBuffers& b) {
    cudaMemcpy(b.d_txt, b.h_txt.data(), b.h_txt.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(b.d_x,   b.h_x.data(),   b.h_x.size()   * sizeof(float), cudaMemcpyHostToDevice);
    for (const RefBuf& rb : b.refs)
        cudaMemcpy(rb.d, rb.h.data(), rb.h.size() * sizeof(float), cudaMemcpyHostToDevice);
}

FditQwen21StepInput make_step_in(const LiveBuffers& b, const LiveCfg& cfg) {
    FditQwen21StepInput in;
    std::memset(&in, 0, sizeof(in));
    in.x_64chw_dev = b.d_x; in.h_lat = static_cast<int>(cfg.hw); in.w_lat = static_cast<int>(cfg.hw);
    in.sigma = 0.7f;
    in.txt_bf16_or_f32_dev = (cfg.txt_len > 0) ? b.d_txt : nullptr;
    in.txt_len = cfg.txt_len; in.txt_is_bf16 = 0;
    if (!b.ref_descs.empty()) { in.refs = b.ref_descs.data(); in.num_refs = static_cast<int>(b.ref_descs.size()); }
    return in;
}

/* One forward call with the d_out buffer poisoned by the 0x7FC00000 NaN pattern first. */
int run_step(FditQwen21Dit* ctx, FditQwen21StepInput& in, LiveBuffers& b, long hw,
             std::vector<float>& out) {
    const size_t n_out = static_cast<size_t>(hw) * static_cast<size_t>(hw) * 64;   /* h_lat*w_lat*64 */
    std::vector<float> poison(n_out, poison_value());
    cudaMemcpy(b.d_out, poison.data(), n_out * sizeof(float), cudaMemcpyHostToDevice);   /* poison */
    const int r = fdit_qwen21_dit_forward_step_f32(ctx, &in, b.d_out, nullptr);
    if (r == FDIT_QWEN21_OK)
        cudaMemcpy(out.data(), b.d_out, n_out * sizeof(float), cudaMemcpyDeviceToHost);
    return r;
}

bool no_stale_poison(const std::vector<float>& v) {
    const float p = poison_value();
    for (float x : v) if (nan_bits_equal(x, p)) return false;   /* every element overwritten */
    return true;
}

/* One unmeasured-in-correctness timed step via cudaEvent (used only inside ABBA timing). */
float timed_step(FditQwen21Dit* ctx, FditQwen21StepInput& in, LiveBuffers& b) {
    cudaEvent_t e0, e1;
    if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess) return -1.0f;
    cudaEventRecord(e0);
    const int r = fdit_qwen21_dit_forward_step_f32(ctx, &in, b.d_out, nullptr);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return (r == FDIT_QWEN21_OK) ? ms : -1.0f;
}

/* True palindromic ABBA (A = Legacy, B = SoL): 1 warmup + 2 reps x 2 halves of A B B A per half,
 * each arm accumulating exactly 4 timed runs -> means divide by 4.0. Run for MISS and HIT steps. */
void abba_time(FditQwen21Dit* ctx, FditQwen21StepInput& in_miss, FditQwen21StepInput& in_hit,
               LiveBuffers& b, const char* label) {
    double sumA = 0.0, sumB = 0.0;
    set_ops_legacy_env("1");
    timed_step(ctx, in_miss, b);                                   /* warmup: lazy loads/heuristics */
    for (int half = 0; half < 2; ++half) {                         /* interleaved A B B A per half */
        set_ops_legacy_env("1"); sumA += timed_step(ctx, in_miss, b);
        set_ops_legacy_env("0"); sumB += timed_step(ctx, in_miss, b);
        set_ops_legacy_env("0"); sumB += timed_step(ctx, in_miss, b);
        set_ops_legacy_env("1"); sumA += timed_step(ctx, in_miss, b);
    }
    const double meanA = sumA / 4.0, meanB = sumB / 4.0;
    std::printf("       %s MISS: legacy %.3f ms vs SoL %.3f ms (speedup %.2fx)\n",
                label, meanA, meanB, (meanB > 0.0) ? meanA / meanB : 0.0);
    check(meanA > 0.0 && meanB > 0.0 && std::isfinite(meanA) && std::isfinite(meanB),
          "MISS ABBA timings finite and positive");

    /* prefix-HIT half: the cache is live after the last MISS step above (hit steps never drop it). */
    sumA = 0.0; sumB = 0.0;
    set_ops_legacy_env("1");
    timed_step(ctx, in_hit, b);                                    /* warmup */
    for (int half = 0; half < 2; ++half) {
        set_ops_legacy_env("1"); sumA += timed_step(ctx, in_hit, b);
        set_ops_legacy_env("0"); sumB += timed_step(ctx, in_hit, b);
        set_ops_legacy_env("0"); sumB += timed_step(ctx, in_hit, b);
        set_ops_legacy_env("1"); sumA += timed_step(ctx, in_hit, b);
    }
    const double hA = sumA / 4.0, hB = sumB / 4.0;
    std::printf("       %s HIT:  legacy %.3f ms vs SoL %.3f ms (speedup %.2fx)\n",
                label, hA, hB, (hB > 0.0) ? hA / hB : 0.0);
    check(hA > 0.0 && hB > 0.0 && std::isfinite(hA) && std::isfinite(hB),
          "HIT ABBA timings finite and positive");
}

/* ---- 2) one live Base config: MISS + HIT on both ops paths + consistency + determinism ---- */
void run_live_config(FditQwen21Dit* ctx, const LiveCfg& cfg, const char* label) {
    LiveBuffers b;
    if (!live_alloc(b, cfg)) { check(false, "live buffers allocated via cudaMalloc"); return; }
    live_upload(b);

    const long hw = cfg.hw;
    FditQwen21StepInput in_miss = make_step_in(b, cfg);
    FditQwen21StepInput in_hit  = make_step_in(b, cfg);
    in_miss.reset_prefix_cache = 1; in_miss.use_prefix_cache = 1;   /* full pass builds the cache */
    in_hit.reset_prefix_cache  = 0; in_hit.use_prefix_cache  = 1;   /* identical input -> true hit */

    const size_t n_out = static_cast<size_t>(hw) * hw * 64;
    std::vector<float> sol_miss(n_out, 0.0f), leg_miss(n_out, 0.0f),
                        sol_hit(n_out, 0.0f), leg_hit(n_out, 0.0f);

    /* SoL MISS -> SoL HIT first: the MISS pass builds the prefix cache that the HIT pass then
     * consumes; the Legacy pair runs second against the SAME cache so both paths see identical
     * cached K/V and the comparison is apples-to-apples. */
    set_ops_legacy_env("0");   /* SoL fused uint4 path */
    check(run_step(ctx, in_miss, b, hw, sol_miss) == FDIT_QWEN21_OK, "MISS step (SoL) OK");
    check(all_finite(sol_miss) && no_stale_poison(sol_miss), "MISS SoL output all finite, no stale 0x7FC00000 poison");

    set_ops_legacy_env("0");
    check(run_step(ctx, in_hit, b, hw, sol_hit) == FDIT_QWEN21_OK, "HIT step (SoL) OK");
    check(all_finite(sol_hit) && no_stale_poison(sol_hit), "HIT SoL output all finite, no stale poison");

    set_ops_legacy_env("1");   /* Legacy scalar path */
    check(run_step(ctx, in_miss, b, hw, leg_miss) == FDIT_QWEN21_OK, "MISS step (Legacy) OK");
    check(all_finite(leg_miss) && no_stale_poison(leg_miss), "MISS Legacy output all finite, no stale poison");

    set_ops_legacy_env("1");
    check(run_step(ctx, in_hit, b, hw, leg_hit) == FDIT_QWEN21_OK, "HIT step (Legacy) OK");
    check(all_finite(leg_hit) && no_stale_poison(leg_hit), "HIT Legacy output all finite, no stale poison");

    const double cos_m = cos_sim(sol_miss, leg_miss), rel_m = rel_l2(sol_miss, leg_miss);
    std::printf("       %s MISS SoL-vs-Legacy: cos=%.6f rel_l2=%.3e\n", label, cos_m, rel_m);
    /* Single-kernel LN diff is <= 1 BF16 ULP (~1.4e-5 rel_l2); 32 layers x 192 INT8-ConvRot GEMMs
     * amplify it across INT8 bins to ~2.3e-2 on the real checkpoint => cos >= 0.999 / rel_l2 <= 5e-2. */
    check(cos_m >= 0.999 && rel_m <= 5e-2, "MISS SoL vs Legacy: cos >= 0.999 and rel_l2 <= 5e-2");

    const double cos_h = cos_sim(sol_hit, leg_hit), rel_h = rel_l2(sol_hit, leg_hit);
    std::printf("       %s HIT SoL-vs-Legacy: cos=%.6f rel_l2=%.3e\n", label, cos_h, rel_h);
    check(cos_h >= 0.999 && rel_h <= 5e-2, "HIT SoL vs Legacy: cos >= 0.999 and rel_l2 <= 5e-2");

    const double rel_hm_sol = rel_l2(sol_hit, sol_miss);
    const double rel_hm_leg = rel_l2(leg_hit, leg_miss);
    std::printf("       %s hit-vs-miss rel L2: SoL=%.3e Legacy=%.3e\n", label, rel_hm_sol, rel_hm_leg);
    check(rel_hm_sol < 1e-2 && rel_hm_leg < 1e-2, "HIT vs MISS consistency (rel_l2 < 1e-2) on both paths");

    /* Determinism: two consecutive SoL MISS steps (each rebuilding the cache from scratch) must be
     * uint32 bit-exact — the fused kernels carry no cross-call state. */
    std::vector<float> det1(n_out, 0.0f), det2(n_out, 0.0f);
    set_ops_legacy_env("0");
    check(run_step(ctx, in_miss, b, hw, det1) == FDIT_QWEN21_OK, "determinism run 1 (SoL MISS) OK");
    check(run_step(ctx, in_miss, b, hw, det2) == FDIT_QWEN21_OK, "determinism run 2 (SoL MISS) OK");
    bool bit_exact = true;
    for (size_t i = 0; i < n_out; ++i) if (!nan_bits_equal(det1[i], det2[i])) { bit_exact = false; break; }
    check(bit_exact, "SoL determinism: uint32 bit-exact between two SoL calls");

    abba_time(ctx, in_miss, in_hit, b, label);
    live_free(b);
}

/* ---- Turbo Sage suite: prefix_len == 0 target-only step exercises q21_concat_qkv_u4_sol_kernel
 * on blocks 1..31 via the exported fdit_sage_attn_qkv_bf16 kernel. ---- */
void run_turbo_sage_config(FditQwen21Dit* ctx, const LiveCfg& cfg, const char* label) {
    LiveBuffers b;
    if (!live_alloc(b, cfg)) { check(false, "turbo buffers allocated via cudaMalloc"); return; }
    live_upload(b);

    const long hw = cfg.hw;
    FditQwen21StepInput in = make_step_in(b, cfg);   /* txt_len == 0 + no refs => prefix_len == 0 */
    in.reset_prefix_cache = 1; in.use_prefix_cache = 1;

    const size_t n_out = static_cast<size_t>(hw) * hw * 64;
    std::vector<float> sol_out(n_out, 0.0f), leg_out(n_out, 0.0f);

    set_ops_legacy_env("0");   /* SoL: q21_concat_qkv_u4_sol_kernel feeds the Sage path */
    check(run_step(ctx, in, b, hw, sol_out) == FDIT_QWEN21_OK, "Turbo Sage step (SoL) OK");
    check(all_finite(sol_out) && no_stale_poison(sol_out), "Turbo Sage SoL output all finite, no stale poison");

    set_ops_legacy_env("1");   /* Legacy concat kernel */
    check(run_step(ctx, in, b, hw, leg_out) == FDIT_QWEN21_OK, "Turbo Sage step (Legacy) OK");
    check(all_finite(leg_out) && no_stale_poison(leg_out), "Turbo Sage Legacy output all finite, no stale poison");

    const double cos_s = cos_sim(sol_out, leg_out), rel_s = rel_l2(sol_out, leg_out);
    std::printf("       %s Turbo Sage SoL-vs-Legacy: cos=%.6f rel_l2=%.3e\n", label, cos_s, rel_s);
    /* Same 1-ULP LN amplification as the Base path (~3.8e-2 measured on the Turbo checkpoint). */
    check(cos_s >= 0.999 && rel_s <= 5e-2, "Turbo Sage SoL vs Legacy: cos >= 0.999 and rel_l2 <= 5e-2");

    /* Palindromic ABBA timing on the prefix_len=0 Sage step (no cache hit exists at prefix_len 0). */
    double sumA = 0.0, sumB = 0.0;
    set_ops_legacy_env("1");
    timed_step(ctx, in, b);                                   /* warmup */
    for (int half = 0; half < 2; ++half) {                     /* interleaved A B B A per half */
        set_ops_legacy_env("1"); sumA += timed_step(ctx, in, b);
        set_ops_legacy_env("0"); sumB += timed_step(ctx, in, b);
        set_ops_legacy_env("0"); sumB += timed_step(ctx, in, b);
        set_ops_legacy_env("1"); sumA += timed_step(ctx, in, b);
    }
    const double meanA = sumA / 4.0, meanB = sumB / 4.0;
    std::printf("       %s Turbo Sage: legacy %.3f ms vs SoL %.3f ms (speedup %.2fx)\n",
                label, meanA, meanB, (meanB > 0.0) ? meanA / meanB : 0.0);
    check(meanA > 0.0 && meanB > 0.0 && std::isfinite(meanA) && std::isfinite(meanB),
          "Turbo Sage ABBA timings finite and positive");

    live_free(b);
}

/* ---- 3) 0 B VRAM leak: warm-up once, then delta == 0 across 3 repeated cycles ---- */
void test_vram_leak(const std::string& ckpt, const LiveCfg& cfg) {
    LiveBuffers b;
    if (!live_alloc(b, cfg)) { check(false, "leak suite: device buffers allocated"); return; }
    live_upload(b);

    auto one_cycle = [&]() -> bool {
        FditQwen21Dit* ctx = nullptr;
        if (fdit_qwen21_dit_load(ckpt.c_str(), nullptr, &ctx) != FDIT_QWEN21_OK || !ctx) return false;
        FditQwen21StepInput in_miss = make_step_in(b, cfg);
        in_miss.reset_prefix_cache = 1; in_miss.use_prefix_cache = 1;
        FditQwen21StepInput in_hit = in_miss; in_hit.reset_prefix_cache = 0;
        std::vector<float> ho(static_cast<size_t>(cfg.hw) * cfg.hw * 64, 0.0f);
        set_ops_legacy_env("0");   /* SoL fused path on both miss and hit legs of every cycle */
        const int r1 = run_step(ctx, in_miss, b, cfg.hw, ho);
        const int r2 = run_step(ctx, in_hit, b, cfg.hw, ho);
        fdit_qwen21_dit_free(ctx);
        return r1 == FDIT_QWEN21_OK && r2 == FDIT_QWEN21_OK;
    };

    /* Warm-up cycle first so lazy module loading / cublasLt heuristics do not pollute deltas. */
    if (!one_cycle()) { check(false, "leak suite: warm-up cycle failed"); live_free(b); return; }

    bool all_zero = true;
    for (int cyc = 0; cyc < 3; ++cyc) {
        cudaDeviceSynchronize();
        size_t free_before = 0, total = 0;
        if (cudaMemGetInfo(&free_before, &total) != cudaSuccess) { check(false, "leak suite: memGetInfo(before)"); break; }
        const bool ok = one_cycle();
        cudaDeviceSynchronize();
        size_t free_after = 0;
        if (cudaMemGetInfo(&free_after, &total) != cudaSuccess) { check(false, "leak suite: memGetInfo(after)"); break; }
        const long long delta = static_cast<long long>(free_after) - static_cast<long long>(free_before);
        std::printf("       cycle %d: ok=%d memGetInfo delta=%+lld B\n", cyc, ok ? 1 : 0, delta);
        if (!ok || delta != 0) all_zero = false;
    }
    check(all_zero, "0 B VRAM leak: load/miss/hit/free delta == 0 across 3 warm cycles");
    live_free(b);
}

/* ---- live driver: env-only checkpoint discovery + config matrix ---- */
void test_live_sol() {
    const char* env_base  = std::getenv("FDIT_QWEN21_CKPT");
    const char* env_turbo = std::getenv("FDIT_QWEN21_TURBO_CKPT");
    const bool has_base  = env_base  && env_base[0];
    const bool has_turbo = env_turbo && env_turbo[0];
    if (!has_base && !has_turbo) {
        std::printf("  SKIP: live SoL verification — neither FDIT_QWEN21_CKPT nor FDIT_QWEN21_TURBO_CKPT is set\n");
        return;
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        check(false, "live SoL verification requires a CUDA device (checkpoint env is set)");
        return;
    }

    /* Base suite: 32x32 latent — 1024 target tokens + one 16x32 ref (512 ref tokens) + 128 txt. */
    if (has_base) {
        const std::string ckpt(env_base);
        std::FILE* probe = std::fopen(ckpt.c_str(), "rb");
        if (!probe) { check(false, "base checkpoint file unreadable (set FDIT_QWEN21_CKPT)"); }
        else std::fclose(probe);

        LiveCfg cfgA; cfgA.hw = 32; cfgA.txt_len = 128; cfgA.refs.push_back(std::make_pair(16, 32));

        FditQwen21Dit* ctx = nullptr;
        const int rc_load = fdit_qwen21_dit_load(ckpt.c_str(), nullptr, &ctx);
        check(rc_load == FDIT_QWEN21_OK && ctx != nullptr, "base checkpoint loads via fdit_qwen21_dit_load");
        if (rc_load == FDIT_QWEN21_OK && ctx) {
            run_live_config(ctx, cfgA, "32x32+512ref+128txt");
            fdit_qwen21_dit_free(ctx);
            test_vram_leak(ckpt, cfgA);
        }
    }

    /* Turbo suite: prefix_len == 0 target-only step (txt_len=0, no refs) exercises the SageAttention
     * block set 1..31 including q21_concat_qkv_u4_sol_kernel. */
    if (has_turbo) {
        const std::string ckpt(env_turbo);
        std::FILE* probe = std::fopen(ckpt.c_str(), "rb");
        if (!probe) { check(false, "turbo checkpoint file unreadable (set FDIT_QWEN21_TURBO_CKPT)"); }
        else std::fclose(probe);

        LiveCfg cfgT; cfgT.hw = 32; cfgT.txt_len = 0;   /* prefix_len == 0 => Sage path on blks 1..31 */

        FditQwen21Dit* ctx = nullptr;
        const int rc_load = fdit_qwen21_dit_load(ckpt.c_str(), nullptr, &ctx);
        check(rc_load == FDIT_QWEN21_OK && ctx != nullptr, "turbo checkpoint loads via fdit_qwen21_dit_load");
        if (rc_load == FDIT_QWEN21_OK && ctx) {
            run_turbo_sage_config(ctx, cfgT, "32x32-prefix0-sage");
            fdit_qwen21_dit_free(ctx);
        }
    }
}

} /* namespace */

int main() {
    std::printf("== fdit-w32e Qwen-Image-2.1 DiT Speed-of-Light fused uint4 ops test suite ==\n");
    test_config_contract();
    test_live_sol();
    if (g_fail == 0) { std::printf("ALL PASS\n"); return 0; }
    std::printf("%d FAILURES\n", g_fail);
    return 1;
}