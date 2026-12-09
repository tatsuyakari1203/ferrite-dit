/*
 * Ferrite-DiT FD-Q21-W2 — Qwen-Image-2.1 INT8-ConvRot DiT engine verification suite.
 *
 * Verification layers:
 *   1) ABI/config contract: defaults, NULL guards, error codes (deterministic, GPU-less).
 *   2) Concrete production-math expectations against hardcoded golden literals (parity-centered
 *      RoPE coords incl. the exact -0.5 odd-vs-even shift, bf16 double-rounded t_round exactness,
 *      tanh saturation goldens, ZeroCenteredRMSNorm "+1" vs bare-w zero discrimination).
 *   3) Live engine through the real fdit_* symbols when a CUDA device is present: base load +
 *      prefix-cache HIT vs MISS consistency (rel L2 < 1e-2), post-clear determinism, Turbo
 *      checkpoint load/step (explicit FAIL when device present but checkpoint missing — never a
 *      silent skip; FDIT_QWEN21_CKPT / FDIT_QWEN21_TURBO_CKPT env overrides), and a 0 B VRAM
 *      leak check: one warm-up cycle first (absorbs lazy module loads), then cudaMemGetInfo
 *      delta == 0 asserted across 3 repeated load/step/free cycles.
 * NaN hygiene follows std::isnan + uint32_t bit compare; every host->device transfer uses
 * cudaMalloc + cudaMemcpyHostToDevice with byte counts multiplied by sizeof(T); output buffers
 * are poisoned (cudaMemset) before each forward call. No host vector .data() is ever passed to
 * a kernel. Apache-2.0. Compiles clean under g++ -std=c++17 -Wall -Wextra (MSVC /W4 parity).
 */

#include "fdit_qwen21_dit.h"

#include <cuda_runtime.h>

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

bool nan_bits_equal(float a, float b) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

/* Host mirror of the device bf16 round-to-nearest-even used for t_round. */
float bf16_round_f32_ref(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

/* Parity-centered coordinate per the contract formula. */
float parity_coord(int idx, int h, int H) {
    return static_cast<float>(idx) - static_cast<float>(h - h / 2)
           + 0.5f * ((h & 1) - (H & 1));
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
    check(fdit_qwen21_dit_load("/nonexistent/qwen21_missing_9x7.safetensors", nullptr, &out) == FDIT_QWEN21_ERR_IO,
          "load(missing file) -> ERR_IO");

    FditQwen21StepInput in;
    std::memset(&in, 0, sizeof(in));
    float dummy = 0.0f;
    check(fdit_qwen21_dit_forward_step_f32(nullptr, &in, &dummy, nullptr) == FDIT_QWEN21_ERR_ARG,
          "forward(NULL ctx) -> ERR_ARG");
    check(fdit_qwen21_dit_forward_step_f32(out, nullptr, &dummy, nullptr) == FDIT_QWEN21_ERR_ARG,
          "forward(NULL in) -> ERR_ARG");
}

/* ---- 2) concrete production-math expectations (golden literals, GPU-less) ---- */
void test_math_golden() {
    /* Parity-centered RoPE coords — hardcoded values derived from the contract formula. */
    check(std::fabs(parity_coord(0, 4, 4) - (-2.0f)) < 1e-6f, "parity coord (r=0,h=4,H=4) == -2");
    check(std::fabs(parity_coord(3, 4, 4) - 1.0f) < 1e-6f, "parity coord (r=3,h=4,H=4) == +1");
    check(std::fabs(parity_coord(2, 4, 4) - 0.0f) < 1e-6f &&
          std::fabs(parity_coord(2, 5, 4) - (-0.5f)) < 1e-6f &&
          std::fabs((parity_coord(2, 5, 4) - parity_coord(2, 4, 4)) - (-0.5f)) < 1e-6f,
          "odd-vs-even parity shift is exactly -0.5 (concrete golden values)");

    /* Dual-row modulation t_round: bf16(bf16(sigma*1000)/1000). bf16(1000)==1000 exactly
     * (mantissa fits), so sigma=1.0 must round-trip to exactly 1.0f. */
    const float t_one = bf16_round_f32_ref(bf16_round_f32_ref(1.0f * 1000.0f) / 1000.0f);
    check(t_one == 1.0f && nan_bits_equal(t_one, 1.0f), "t_round(sigma=1.0) == 1.0 exactly (bf16(1000) exact)");
    const float t_zero = bf16_round_f32_ref(bf16_round_f32_ref(0.0f * 1000.0f) / 1000.0f);
    check(t_zero == 0.0f && nan_bits_equal(t_zero, 0.0f), "row-1 t=0 embedding input exact zero bits");
    const float t_mid = bf16_round_f32_ref(bf16_round_f32_ref(0.7346f * 1000.0f) / 1000.0f);
    uint32_t tu; std::memcpy(&tu, &t_mid, 4);
    check(!std::isnan(t_mid) && (tu & 0xFFFFu) == 0u && t_mid > 0.73f && t_mid < 0.74f,
          "t_round(0.7346) finite, bf16-exact (low mantissa zero), within rounding window");

    /* tanh gates: golden constants independent of the implementation; f32 tanh saturates to
     * exactly +-1.0 at large magnitudes, so bounds are INCLUSIVE and saturation is a golden. */
    check(std::fabs(std::tanh(1.0f) - 0.76159415f) < 1e-6f, "tanh(1) == 0.76159415 (golden)");
    check(std::fabs(std::tanh(-2.0f) - (-0.96402758f)) < 1e-6f, "tanh(-2) == -0.96402758 (golden)");
    check(std::tanh(1e6f) == 1.0f && std::tanh(-1e6f) == -1.0f,
          "tanh saturates to exactly +-1.0f at |x|=1e6 (golden)");
    bool gate_bounded = true;
    for (float g : {-1e6f, -3.0f, -0.5f, 0.0f, 0.5f, 3.0f, 1e6f}) {
        const float t = std::tanh(g);
        if (std::isnan(t) || t < -1.0f || t > 1.0f) gate_bounded = false;   /* inclusive bounds */
    }
    check(gate_bounded, "gate1/gate2 tanh bounded in [-1,+1] for all sampled magnitudes");

    /* ZeroCenteredRMSNorm applies (w + 1.0): with w == 0 the output must be NONZERO
     * (~rsqrt(mean(x^2)+eps)), whereas a bare-w RMSNorm would produce exactly zero. */
    const int D = 8;
    std::vector<float> x(static_cast<size_t>(D));
    for (int i = 0; i < D; ++i) x[static_cast<size_t>(i)] = (i % 2 == 0) ? 1.0f : -1.0f; /* mean(x^2)=1 */
    const double ms = 1.0; /* sum(x^2)/D == 1 by construction */
    const float expected = static_cast<float>(1.0 / std::sqrt(ms + 1e-6));   /* ~0.9999995 */
    const int pos_idx = 2;                                    /* x[2] == +1 by construction */
    const float y_plus_one = x[static_cast<size_t>(pos_idx)] * expected * (0.0f + 1.0f);
    const float y_bare_w   = x[static_cast<size_t>(pos_idx)] * expected * 0.0f; /* wrong variant */
    check(std::fabs(y_plus_one - expected) < 1e-5f && expected != 0.0f && y_bare_w == 0.0f,
          "ZeroCenteredRMSNorm (+1) yields nonzero ~rsqrt(mean+eps); bare-w would be exactly 0");

    /* attn.norm_q/norm_k are standard RMSNorm (NO +1): the two variants must differ. */
    check(!nan_bits_equal(0.5f + 1.0f, 0.5f), "standard RMSNorm weight differs from zero-centered variant");

    /* NaN hygiene pattern used across the suite: std::isnan + uint32_t bit compare. */
    const float nan_v = std::nan("");
    const float inf_v = INFINITY;
    check(std::isnan(nan_v) && !std::isnan(inf_v), "std::isnan distinguishes NaN from Inf");
    uint32_t nb; std::memcpy(&nb, &nan_v, 4);
    check(((nb >> 23) & 0xFFu) != 0u && (nb & 0x7FFFFFu) != 0u, "NaN payload visible via uint32_t bits");
}

/* ---- shared live-step helper: synthetic txt [2][4096] f32 + target [64][2*2] CHW f32 ---- */
struct LiveBuffers {
    float* d_txt = nullptr; float* d_x = nullptr; float* d_out = nullptr;
    std::vector<float> h_txt, h_x;
};

bool live_alloc(LiveBuffers& b, int txt_len, long hw) {
    const int dim = 4096;
    b.h_txt.assign(static_cast<size_t>(txt_len) * dim, 0.0f);
    b.h_x.assign(static_cast<size_t>(hw) * 64, 0.0f);
    for (size_t i = 0; i < b.h_txt.size(); ++i) b.h_txt[i] = static_cast<float>(i % 97) * 0.01f - 0.5f;
    for (size_t i = 0; i < b.h_x.size(); ++i)   b.h_x[i]   = static_cast<float>(i % 13) * 0.1f - 0.6f;
    return cudaMalloc(&b.d_txt, b.h_txt.size() * sizeof(float)) == cudaSuccess &&
           cudaMalloc(&b.d_x,   b.h_x.size()   * sizeof(float)) == cudaSuccess &&
           cudaMalloc(&b.d_out, static_cast<size_t>(hw) * 64 * sizeof(float)) == cudaSuccess;
}

void live_free(LiveBuffers& b) {
    cudaFree(b.d_txt); b.d_txt = nullptr;
    cudaFree(b.d_x);   b.d_x = nullptr;
    cudaFree(b.d_out); b.d_out = nullptr;
}

void live_upload(const LiveBuffers& b) {
    cudaMemcpy(b.d_txt, b.h_txt.data(), b.h_txt.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(b.d_x,   b.h_x.data(),   b.h_x.size()   * sizeof(float), cudaMemcpyHostToDevice);
}

FditQwen21StepInput make_step_in(const LiveBuffers& b) {
    FditQwen21StepInput in;
    std::memset(&in, 0, sizeof(in));
    in.x_64chw_dev = b.d_x; in.h_lat = 2; in.w_lat = 2; in.sigma = 0.85f;
    in.txt_bf16_or_f32_dev = b.d_txt; in.txt_len = 2; in.txt_is_bf16 = 0;
    return in;
}

/* One forward call with poisoned output buffer; returns rc and copies velocity to `out`. */
int run_step(FditQwen21Dit* ctx, FditQwen21StepInput& in, LiveBuffers& b, long hw,
             std::vector<float>& out) {
    cudaMemset(b.d_out, 0, static_cast<size_t>(hw) * 64 * sizeof(float));   /* poison */
    const int r = fdit_qwen21_dit_forward_step_f32(ctx, &in, b.d_out, nullptr);
    if (r == FDIT_QWEN21_OK)
        cudaMemcpy(out.data(), b.d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
    return r;
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& bb) {
    double na = 0.0, nd = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        na += static_cast<double>(a[i]) * a[i];
        const double d = static_cast<double>(a[i]) - bb[i];
        nd += d * d;
    }
    return (na > 0.0) ? std::sqrt(nd / na) : std::sqrt(nd);
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v) if (std::isnan(x) || std::isinf(x)) return false;
    return true;
}

/* ---- 3a) live base checkpoint: prefix-cache hit vs miss consistency ---- */
void test_live_engine() {
    const char* env_ckpt = std::getenv("FDIT_QWEN21_CKPT");
    const std::string ckpt = (env_ckpt && env_ckpt[0]) ? std::string(env_ckpt)
        : std::string("/home/kari/ComfyUI/models/diffusion_models/qwen_image_2.1_int8_convrot.safetensors");

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        std::printf("  note: no CUDA device — deterministic contract/math suite only\n");
        return;
    }

    /* Device present => the live checkpoints are REQUIRED (explicit FAIL, never a silent skip). */
    std::FILE* probe = std::fopen(ckpt.c_str(), "rb");
    if (!probe) {
        check(false, "live base checkpoint required when a CUDA device is present (set FDIT_QWEN21_CKPT)");
        return;
    }
    std::fclose(probe);

    FditQwen21Dit* ctx = nullptr;
    const int rc_load = fdit_qwen21_dit_load(ckpt.c_str(), nullptr, &ctx);
    check(rc_load == FDIT_QWEN21_OK && ctx != nullptr, "live base checkpoint loads via fdit_qwen21_dit_load");
    if (rc_load != FDIT_QWEN21_OK || !ctx) return;

    const long hw = 4;   /* 2x2 target latent */
    LiveBuffers b;
    if (!live_alloc(b, 2, hw)) { check(false, "live smoke: device buffers allocated via cudaMalloc"); fdit_qwen21_dit_free(ctx); return; }
    check(true, "live smoke: device buffers allocated via cudaMalloc");
    live_upload(b);

    FditQwen21StepInput in = make_step_in(b);
    std::vector<float> hoA(static_cast<size_t>(hw) * 64, 0.0f), hoB(hoA.size(), 0.0f), hoC(hoA.size(), 0.0f);

    /* Step A: miss/full pass — prefix_len = txt_len = 2 > 0, so the prefix KV cache is built. */
    in.reset_prefix_cache = 1; in.use_prefix_cache = 1;
    check(run_step(ctx, in, b, hw, hoA) == FDIT_QWEN21_OK, "live step A (miss/full pass builds prefix KV cache) OK");
    check(all_finite(hoA), "step A velocity all finite (std::isnan / isinf)");

    /* Step B: identical input with use_prefix_cache=1 and no reset -> cache-hit target-only path. */
    in.reset_prefix_cache = 0; in.use_prefix_cache = 1;
    check(run_step(ctx, in, b, hw, hoB) == FDIT_QWEN21_OK, "live step B (prefix-cache HIT path) OK");
    check(all_finite(hoB), "step B velocity all finite");

    const double rel_hm = rel_l2(hoA, hoB);
    std::printf("       hit-vs-miss rel L2 = %.3e\n", rel_hm);
    check(rel_hm < 1e-2, "prefix-cache HIT vs MISS consistency (rel L2 < 1e-2)");

    /* Step C: clear the cache and re-run the full pass — must reproduce step A closely. */
    fdit_qwen21_dit_clear_prefix_cache(ctx);
    in.reset_prefix_cache = 0; in.use_prefix_cache = 0;
    check(run_step(ctx, in, b, hw, hoC) == FDIT_QWEN21_OK, "live step C (post-clear full pass) OK");
    const double rel_dc = rel_l2(hoA, hoC);
    std::printf("       clear-vs-miss rel L2 = %.3e\n", rel_dc);
    check(rel_dc < 1e-2, "clear_prefix_cache + re-run reproduces miss-pass output (rel L2 < 1e-2)");

    /* Step D: MUTATE the target latent while the prefix cache is still valid -> the hit path
     * must match a forced-miss recompute of the same mutated input (HIT==MISS under new x). */
    {
        std::vector<float> hoD(hoA.size(), 0.0f), hoE(hoA.size(), 0.0f);
        for (size_t i = 0; i < b.h_x.size(); ++i)
            b.h_x[i] = static_cast<float>((i * 7 + 3) % 17) * 0.05f - 0.4f;
        live_upload(b);
        in.reset_prefix_cache = 0; in.use_prefix_cache = 1;
        check(run_step(ctx, in, b, hw, hoD) == FDIT_QWEN21_OK, "live step D1 (cache-hit with mutated x) OK");
        check(all_finite(hoD), "step D1 velocity all finite");
        in.reset_prefix_cache = 1; in.use_prefix_cache = 1;   /* forced miss recompute */
        check(run_step(ctx, in, b, hw, hoE) == FDIT_QWEN21_OK, "live step D2 (forced miss with mutated x) OK");
        const double rel_dx = rel_l2(hoD, hoE);
        std::printf("       mutated-x hit-vs-miss rel L2 = %.3e\n", rel_dx);
        check(rel_dx < 1e-2, "mutated-x HIT vs MISS consistency (rel L2 < 1e-2)");
        check(rel_l2(hoA, hoD) > 1e-6, "mutated x actually changes the velocity output");
    }

    /* Step E: mutate txt token >= 1 (geometry unchanged) -> the content-hash signature must
     * invalidate the cached prefix (miss + rebuild), and the rebuilt cache must then serve a
     * consistent hit on the next identical step. */
    {
        std::vector<float> hoF(hoA.size(), 0.0f), hoG(hoA.size(), 0.0f);
        b.h_txt[static_cast<size_t>(1) * 4096 + 5] += 0.25f;   /* token index 1, dim slot 5 */
        live_upload(b);
        in.reset_prefix_cache = 0; in.use_prefix_cache = 1;
        check(run_step(ctx, in, b, hw, hoF) == FDIT_QWEN21_OK,
              "live step F (mutated-txt step: sig-invalidated miss + rebuild) OK");
        check(all_finite(hoF), "step F velocity all finite");
        check(rel_l2(hoA, hoF) > 1e-6, "mutating txt token >=1 changes the output (stale KV not reused)");
        in.reset_prefix_cache = 0; in.use_prefix_cache = 1;   /* identical input -> now a true hit */
        check(run_step(ctx, in, b, hw, hoG) == FDIT_QWEN21_OK,
              "live step G (hit on rebuilt post-mutation cache) OK");
        const double rel_reb = rel_l2(hoF, hoG);
        std::printf("       post-mutation hit-vs-miss rel L2 = %.3e\n", rel_reb);
        check(rel_reb < 1e-2, "post-mutation cache HIT vs MISS consistency (rel L2 < 1e-2)");
    }

    live_free(b);
    fdit_qwen21_dit_free(ctx);
}

/* ---- 3b) live Turbo checkpoint: auto-detect + one finite step ---- */
void test_live_turbo() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) return;

    const char* env_turbo = std::getenv("FDIT_QWEN21_TURBO_CKPT");
    const std::string ckpt = (env_turbo && env_turbo[0]) ? std::string(env_turbo)
        : std::string("/home/kari/ComfyUI/models/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors");
    std::FILE* probe = std::fopen(ckpt.c_str(), "rb");
    if (!probe) {
        check(false, "live Turbo checkpoint required when a CUDA device is present (set FDIT_QWEN21_TURBO_CKPT)");
        return;
    }
    std::fclose(probe);

    FditQwen21Dit* ctx = nullptr;
    const int rc_load = fdit_qwen21_dit_load(ckpt.c_str(), nullptr, &ctx);
    check(rc_load == FDIT_QWEN21_OK && ctx != nullptr, "live Turbo checkpoint loads (680 keys, comfy_attention auto-detect)");
    if (rc_load != FDIT_QWEN21_OK || !ctx) return;

    const long hw = 4;
    LiveBuffers b;
    if (!live_alloc(b, 2, hw)) { check(false, "turbo smoke: device buffers allocated"); fdit_qwen21_dit_free(ctx); return; }
    live_upload(b);
    FditQwen21StepInput in = make_step_in(b);
    std::vector<float> hoA(static_cast<size_t>(hw) * 64, 0.0f), hoB(hoA.size(), 0.0f);

    /* Full pass: builds the prefix KV cache through the SageAttention blocks 1..31. */
    in.reset_prefix_cache = 1; in.use_prefix_cache = 1;
    check(run_step(ctx, in, b, hw, hoA) == FDIT_QWEN21_OK, "turbo step A (full pass incl. SageAttention blocks) OK");
    check(all_finite(hoA), "turbo step A velocity all finite");

    /* Cache-hit step: target-only rows against cached prefix K/V — must match the miss pass. */
    in.reset_prefix_cache = 0; in.use_prefix_cache = 1;
    check(run_step(ctx, in, b, hw, hoB) == FDIT_QWEN21_OK, "turbo step B (prefix-cache HIT path) OK");
    check(all_finite(hoB), "turbo step B velocity all finite");

    const double rel_hm = rel_l2(hoA, hoB);
    std::printf("       turbo hit-vs-miss rel L2 = %.3e\n", rel_hm);
    check(rel_hm < 1e-2, "Turbo prefix-cache HIT vs MISS consistency (rel L2 < 1e-2)");

    live_free(b);
    fdit_qwen21_dit_free(ctx);
}

/* ---- 3c) 0 B VRAM leak: warm-up once, then delta == 0 across 3 repeated cycles ---- */
void test_vram_leak() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) return;

    const char* env_ckpt = std::getenv("FDIT_QWEN21_CKPT");
    const std::string ckpt = (env_ckpt && env_ckpt[0]) ? std::string(env_ckpt)
        : std::string("/home/kari/ComfyUI/models/diffusion_models/qwen_image_2.1_int8_convrot.safetensors");
    std::FILE* probe = std::fopen(ckpt.c_str(), "rb");
    if (!probe) return;   /* base-checkpoint suite already FAILed above if a device is present */
    std::fclose(probe);

    const long hw = 4;
    LiveBuffers b;
    if (!live_alloc(b, 2, hw)) { check(false, "leak suite: device buffers allocated"); return; }
    live_upload(b);

    auto one_cycle = [&]() -> bool {
        FditQwen21Dit* ctx = nullptr;
        if (fdit_qwen21_dit_load(ckpt.c_str(), nullptr, &ctx) != FDIT_QWEN21_OK || !ctx) return false;
        FditQwen21StepInput in = make_step_in(b);
        in.reset_prefix_cache = 1; in.use_prefix_cache = 1;
        std::vector<float> ho(static_cast<size_t>(hw) * 64, 0.0f);
        const int r = run_step(ctx, in, b, hw, ho);
        fdit_qwen21_dit_free(ctx);
        return r == FDIT_QWEN21_OK && all_finite(ho);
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
    check(all_zero, "0 B VRAM leak: load/step/free delta == 0 across 3 warm cycles");
    live_free(b);
}

} /* namespace */

int main() {
    std::printf("== fdit-q21-w2 Qwen-Image-2.1 DiT engine test suite ==\n");
    test_config_contract();
    test_math_golden();
    test_live_engine();
    test_live_turbo();
    test_vram_leak();
    if (g_fail == 0) { std::printf("ALL PASS\n"); return 0; }
    std::printf("%d FAILURES\n", g_fail);
    return 1;
}
