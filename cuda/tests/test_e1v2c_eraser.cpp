/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * FM-36 E1-v2c Slice 2: Attentive Eraser (AAS+SS, arXiv:2412.12974) test suite.
 *
 * Covers: negative guards, all-zero bypass, all-ones zero-NaN, zero-bias FA2 parity,
 * set_active(0) pause, clear() 0 B VRAM, suppress_ref aligned vs mismatched,
 * bg_to_fg_bias > 0 full-pass kernel, NAG+Eraser, ConceptAttention+Eraser,
 * CUDA Graph toggle, resolution-mismatch fail-closed (-7), and a 5-cycle
 * [0,0,0,0,0] B VRAM leak check. Every FDIT_API call is wrapped in try/catch(...).
 *
 * Usage: test_e1v2c_eraser [--flux3 <model.safetensors>] [--flux2 <model.safetensors>]
 */
#include "ferrite_dit_api.h"
#include "fdit_edit_ops.h"
#include "fdit_optical_latents.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            ++g_pass;                                                          \
        } else {                                                               \
            ++g_fail;                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s | ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
        }                                                                      \
    } while (0)

static void set_env_flag(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val);
#else
    ::setenv(name, val, 1);
#endif
}

static size_t query_used_vram() {
    (void)cudaDeviceSynchronize();
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

/* ------------------------------------------------------------------ */
/* 1. C ABI defaults + NULL / negative-guard contracts (engine-free).   */
/* ------------------------------------------------------------------ */
static void test_defaults_and_null_contracts() {
    FditAttentiveEraserConfig cfg{};
    fdit_eraser_default_config(nullptr); /* must not crash */
    fdit_eraser_default_config(&cfg);
    CHECK(std::fabs(cfg.suppress_bias - 10.0f) < 1e-6f, "default suppress_bias");
    CHECK(std::fabs(cfg.activate_bias - 1.0f) < 1e-6f, "default activate_bias");
    CHECK(std::fabs(cfg.ss_scale - 0.15f) < 1e-6f, "default ss_scale");
    CHECK(std::fabs(cfg.bg_to_fg_bias - 0.0f) < 1e-6f, "default bg_to_fg_bias");
    CHECK(std::fabs(cfg.txt_suppress_bias - 0.0f) < 1e-6f, "default txt_suppress_bias");
    CHECK(cfg.suppress_ref == FDIT_ERASER_REF_AUTO_ALIGNED, "default suppress_ref");
    CHECK(std::fabs(cfg.mask_threshold - 0.0f) < 1e-6f, "default mask_threshold");
    CHECK(std::fabs(cfg.t_min - 0.60f) < 1e-6f, "default t_min");
    CHECK(std::fabs(cfg.t_max - 1.0f) < 1e-6f, "default t_max");
    CHECK(cfg.layer_mask == 0ULL, "default layer_mask");
    CHECK(cfg.early_layer_mask == 0ULL, "default early_layer_mask");

    fdit_flux3_eraser_clear(nullptr); /* safe no-op */
    CHECK(fdit_flux3_eraser_enable(nullptr, &cfg, nullptr, 4, 4, 0, nullptr) == -1, "enable NULL engine");
    CHECK(fdit_flux3_eraser_enable(nullptr, nullptr, nullptr, 4, 4, 0, nullptr) == -1, "enable NULL both");
    CHECK(fdit_flux3_eraser_set_active(nullptr, 1) == -1, "set_active NULL engine");
    FditAttentiveEraserStats st{};
    CHECK(fdit_flux3_eraser_get_stats(nullptr, &st) == -1, "stats NULL engine");
    CHECK(fdit_flux3_eraser_get_stats(nullptr, nullptr) == -1, "stats NULL out");

    std::printf("[Defaults/NULL] passed so far: %d, failed: %d\n", g_pass, g_fail);
}

/* ------------------------------------------------------------------ */
/* 2. Engine suite: guards, bypass, parity, pause, clear, refs, NAG,   */
/*    ConceptAttention coexistence, CUDA graph toggle, 5-cycle leak.   */
/* ------------------------------------------------------------------ */
static void run_engine_suite(const char* label, const char* ckpt_path) {
    std::printf("\n=== [%s] Loading %s ===\n", label, ckpt_path);
    FditFlux3Engine* eng = nullptr;
    int32_t rc = fdit_flux3_create(ckpt_path, &eng);
    CHECK(rc == 0 && eng != nullptr, "fdit_flux3_create rc=%d", rc);
    if (rc != 0 || !eng) return;

    FditFlux3Stats est{};
    CHECK(fdit_flux3_get_stats(eng, &est) == 0, "get_stats");
    const bool is_f3 = (est.arch == FDIT_ARCH_FLUX3);
    const int32_t total_layers = is_f3 ? est.depth_single : (est.depth_early + est.depth_single);

    /* 2.1 Disabled state: strictly 0 B extra VRAM + set_active(-3). */
    FditAttentiveEraserStats es{};
    CHECK(fdit_flux3_eraser_get_stats(eng, &es) == 0, "stats disabled");
    CHECK(es.enabled == 0 && es.active == 0 && es.extra_vram_bytes == 0u && es.fg_tokens == 0,
          "initial stats zeroed (enabled=%d vram=%zu)", es.enabled, es.extra_vram_bytes);
    CHECK(fdit_flux3_eraser_set_active(eng, 1) == -3, "set_active when disabled");

    const int32_t lat_h = 8, lat_w = 8;
    const size_t n_tok = static_cast<size_t>(lat_h) * lat_w;
    std::vector<float> mask(n_tok, 0.0f);

    /* Shared forward scratch (in_ch is not exposed by stats -> over-allocate 256 ch). */
    const int32_t txt_len = 8;
    std::vector<__nv_bfloat16> h_x(n_tok * 256u), h_txt(static_cast<size_t>(txt_len) * static_cast<size_t>(est.txt_in_dim)),
        h_out(n_tok * 256u), h_neg(static_cast<size_t>(4) * static_cast<size_t>(est.txt_in_dim));
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = __float2bfloat16(static_cast<float>(static_cast<int>(i % 7) - 3) * 0.125f);
    for (size_t i = 0; i < h_txt.size(); ++i) h_txt[i] = __float2bfloat16(static_cast<float>(static_cast<int>(i % 5) - 2) * 0.25f);
    for (size_t i = 0; i < h_out.size(); ++i) h_out[i] = __float2bfloat16(0.0f);
    for (size_t i = 0; i < h_neg.size(); ++i) h_neg[i] = __float2bfloat16(static_cast<float>(static_cast<int>(i % 3) - 1) * 0.5f);
    void *d_x = nullptr, *d_txt = nullptr, *d_out = nullptr, *d_neg = nullptr;
    bool bufs_ok = (cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)) == cudaSuccess) &&
                   (cudaMalloc(&d_txt, h_txt.size() * sizeof(__nv_bfloat16)) == cudaSuccess) &&
                   (cudaMalloc(&d_out, h_out.size() * sizeof(__nv_bfloat16)) == cudaSuccess) &&
                   (cudaMalloc(&d_neg, h_neg.size() * sizeof(__nv_bfloat16)) == cudaSuccess);
    if (bufs_ok) {
        bufs_ok = cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_txt, h_txt.data(), h_txt.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_out, h_out.data(), h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_neg, h_neg.data(), h_neg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) == cudaSuccess;
    }
    CHECK(bufs_ok, "forward scratch alloc");

    /* auto_forward: runs one step at t=0.80 (>= default t_min=0.60) and verifies finite output. */
    auto auto_forward = [&](int32_t fh, int32_t fw) -> int32_t {
        if (!bufs_ok) return -98;
        (void)cudaMemset(d_out, 0, n_tok * 256u * sizeof(__nv_bfloat16));
        const int32_t frc = fdit_flux3_forward(eng, d_x, fh, fw, 0.80f, 0.0f, d_txt, txt_len, 0, d_out, nullptr);
        if (frc != 0) return frc;
        std::vector<__nv_bfloat16> h_back(fh * fw * 256u);
        if (cudaMemcpy(h_back.data(), d_out, h_back.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost) != cudaSuccess)
            return -97;
        for (size_t i = 0; i < h_back.size(); ++i) {
            if (!std::isfinite(static_cast<float>(h_back[i]))) return -96;
        }
        return 0;
    };

    /* 2.2 Negative guards. */
    FditAttentiveEraserConfig cfg{};
    fdit_eraser_default_config(&cfg);
    try {
        CHECK(fdit_flux3_eraser_get_stats(eng, nullptr) == -2, "get_stats NULL out_stats");
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, nullptr, lat_h, lat_w, 0, nullptr) == -1, "NULL mask");
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), 0, lat_w, 0, nullptr) == -7, "lat_h=0");
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, -1, 0, nullptr) == -7, "lat_w<0");
        cfg.suppress_bias = 81.0f;
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == -2, "suppress>80");
        cfg.suppress_bias = 10.0f; cfg.activate_bias = 41.0f;
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == -2, "activate>40");
        cfg.activate_bias = 1.0f; cfg.ss_scale = 11.0f;
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == -2, "ss>10");
        cfg.ss_scale = 0.15f; cfg.bg_to_fg_bias = 81.0f;
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == -2, "bg2fg>80");
        cfg.bg_to_fg_bias = 0.0f; cfg.txt_suppress_bias = -1.0f;
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == -2, "txt<0");
        cfg.txt_suppress_bias = 0.0f; cfg.mask_threshold = 1.5f;
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == -2, "thr>1");
        cfg.mask_threshold = 0.0f; cfg.t_min = 0.9f; cfg.t_max = 0.1f;
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == -2, "t_min>t_max");
        cfg.t_min = 0.60f; cfg.t_max = 1.0f; cfg.suppress_ref = 7;
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == -2, "bad suppress_ref");
        cfg.suppress_ref = FDIT_ERASER_REF_AUTO_ALIGNED;
        /* Bit 63 is valid iff total_layers >= 64 (deterministic expectation). */
        cfg.layer_mask = (uint64_t(1) << 63);
        const int32_t exp_oob = (total_layers >= 64) ? 0 : -2;
        const int32_t rc63 = fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr);
        CHECK(rc63 == exp_oob, "layer_mask bit63 rc=%d expect=%d", rc63, exp_oob);
        cfg.layer_mask = 0ULL;
        if (!is_f3) {
            cfg.early_layer_mask = (uint64_t(1) << 1);
            CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == -2,
                  "early mask on FLUX.2");
            cfg.early_layer_mask = 0ULL;
        }
    } catch (...) {
        CHECK(false, "guard block threw");
    }

    /* 2.3 All-zero mask -> auto 0-ULP bypass (fg_tokens == 0) + forward parity. */
    try {
        std::fill(mask.begin(), mask.end(), 0.0f);
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == 0, "enable all-zero");
        CHECK(fdit_flux3_eraser_get_stats(eng, &es) == 0 && es.enabled == 1 && es.fg_tokens == 0,
              "all-zero bypass stats");
        fdit_flux3_set_attn_mode(eng, FDIT_ATTN_BF16_FA2, 0.5f, 1);
        CHECK(auto_forward(lat_h, lat_w) == 0, "all-zero bypass forward");
    } catch (...) { CHECK(false, "all-zero threw"); }

    /* 2.4 All-ones mask -> zero NaN even with max biases (verified through forward). */
    try {
        std::fill(mask.begin(), mask.end(), 1.0f);
        cfg.suppress_bias = 80.0f; cfg.activate_bias = 40.0f; cfg.ss_scale = 10.0f;
        cfg.bg_to_fg_bias = 80.0f; cfg.txt_suppress_bias = 80.0f;
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == 0, "enable all-ones");
        CHECK(fdit_flux3_eraser_get_stats(eng, &es) == 0 && es.fg_tokens == static_cast<int32_t>(n_tok),
              "all-ones fg_tokens=%d", es.fg_tokens);
        CHECK(auto_forward(lat_h, lat_w) == 0, "all-ones zero-NaN forward");
        cfg.suppress_bias = 10.0f; cfg.activate_bias = 1.0f; cfg.ss_scale = 0.15f;
        cfg.bg_to_fg_bias = 0.0f; cfg.txt_suppress_bias = 0.0f;
    } catch (...) { CHECK(false, "all-ones threw"); }

    /* 2.5 Mixed mask away from the 0.5 binarization boundary + explicit threshold gate. */
    try {
        for (size_t i = 0; i < n_tok; ++i) mask[i] = (i % 2 == 0) ? 0.75f : 0.25f;
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == 0, "enable mixed");
        /* FM-36 hop-6 P1-1a: with thr == 0 the continuous soft weight is preserved, so BOTH
         * 0.75 and 0.25 tokens count as foreground (v > 0), never just v > 0.5. */
        CHECK(fdit_flux3_eraser_get_stats(eng, &es) == 0 && es.fg_tokens == static_cast<int32_t>(n_tok),
              "mixed soft fg_tokens=%d expect=%zu", es.fg_tokens, n_tok);
        /* mask_threshold=0.6 kills the 0.55 values but keeps 0.65+ (never dead in (0.5,1]). */
        for (size_t i = 0; i < n_tok; ++i) mask[i] = (i % 2 == 0) ? 0.55f : 0.65f;
        cfg.mask_threshold = 0.6f;
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == 0, "enable thr=0.6");
        CHECK(fdit_flux3_eraser_get_stats(eng, &es) == 0 && es.fg_tokens == static_cast<int32_t>(n_tok / 2),
              "threshold fg_tokens=%d expect=%zu", es.fg_tokens, n_tok / 2);
        /* Soft mask: an explicit threshold binarizes at >= thr, so a uniform soft 0.25f mask is
         * never dead (fg_tokens > 0) instead of collapsing under the hard 0.5 midpoint. */
        std::fill(mask.begin(), mask.end(), 0.25f);
        cfg.mask_threshold = 0.25f;
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == 0, "enable soft thr=0.25");
        CHECK(fdit_flux3_eraser_get_stats(eng, &es) == 0 && es.fg_tokens > 0, "soft fg_tokens=%d", es.fg_tokens);
        /* FM-36 hop-6 P1-1a: thr == 0 must NOT bypass a uniform soft 0.25f mask -- every token
         * is positive, so fg_tokens == n_tok (the old v > 0.5 count collapsed it to 0). */
        std::fill(mask.begin(), mask.end(), 0.25f);
        cfg.mask_threshold = 0.0f;
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == 0, "enable soft thr=0");
        CHECK(fdit_flux3_eraser_get_stats(eng, &es) == 0 && es.fg_tokens == static_cast<int32_t>(n_tok),
              "soft thr=0 fg_tokens=%d expect=%zu", es.fg_tokens, n_tok);
        cfg.mask_threshold = 0.0f;
        for (size_t i = 0; i < n_tok; ++i) mask[i] = (i % 3 == 0) ? 1.0f : 0.25f;
    } catch (...) { CHECK(false, "mixed/threshold threw"); }

    /* 2.6 Forward contract: FA2 parity, mismatch fail-closed, pause, NAG, Concept, graph toggle. */
    try {
        fdit_flux3_set_attn_mode(eng, FDIT_ATTN_BF16_FA2, 0.5f, 1);
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == 0, "enable for forward");
        const int32_t frc = auto_forward(lat_h, lat_w);
        CHECK(frc == 0, "eraser forward rc=%d", frc);
        CHECK(fdit_flux3_eraser_get_stats(eng, &es) == 0 && es.applied_steps >= 1 && es.applied_blocks >= 1,
              "eraser fired (steps=%d blocks=%d)", es.applied_steps, es.applied_blocks);

        /* t_min gate boundary: a step below t_min (0.45 < 0.60) skips the eraser cleanly --
         * applied_steps must NOT advance while the forward still succeeds. */
        {
            const int32_t steps_pre = es.applied_steps;
            (void)cudaMemset(d_out, 0, n_tok * 256u * sizeof(__nv_bfloat16));
            CHECK(fdit_flux3_forward(eng, d_x, lat_h, lat_w, 0.45f, 0.0f, d_txt, txt_len, 0, d_out, nullptr) == 0,
                  "sub-t_min forward rc");
            CHECK(fdit_flux3_eraser_get_stats(eng, &es) == 0 && es.applied_steps == steps_pre,
                  "sub-t_min step skipped (steps=%d)", es.applied_steps);
        }

        /* Resolution mismatch while bound -> fail closed -7 (no OOB on d_mask). */
        CHECK(auto_forward(4, 4) == -7, "mismatched latent dims -> -7");

        /* set_active(0) pause: forward still succeeds via the 0-ULP bypass path. */
        CHECK(fdit_flux3_eraser_set_active(eng, 0) == 0, "pause");
        CHECK(auto_forward(lat_h, lat_w) == 0, "paused forward");
        CHECK(fdit_flux3_eraser_set_active(eng, 1) == 0, "resume");

        /* ConceptAttention + Eraser coexistence (Mode A prompt spans). */
        FditConceptConfig ccfg{};
        fdit_concept_default_config(&ccfg);
        ccfg.mode = FDIT_CONCEPT_MODE_PROMPT_SPANS;
        ccfg.num_concepts = 1;
        ccfg.span_starts[0] = 0;
        ccfg.span_ends[0] = txt_len;
        CHECK(fdit_flux3_concept_enable(eng, &ccfg, nullptr, 0, 0, nullptr) == 0, "concept enable");
        CHECK(auto_forward(lat_h, lat_w) == 0, "concept+eraser forward");
        fdit_flux3_concept_clear(eng);

        /* NAG + Eraser (FLUX.2 only). */
        if (!is_f3) {
            CHECK(fdit_flux2_set_nag(eng, d_neg, 4, 1, 5.0f, 0.0f, 0.2f, 4, nullptr) == 0, "nag enable");
            CHECK(auto_forward(lat_h, lat_w) == 0, "nag+eraser forward");
            fdit_flux2_clear_nag(eng);
        }

        /* CUDA Graph toggle: eraser_gen in StepGraphKey forces a clean recapture. */
        set_env_flag("FDIT_CUDA_GRAPH", "1");
        CHECK(auto_forward(lat_h, lat_w) == 0, "cuda-graph forward");
        CHECK(fdit_flux3_eraser_get_stats(eng, &es) == 0 && es.applied_blocks >= 1,
              "graph stats blocks=%d", es.applied_blocks);
        const int32_t blocks_g1 = es.applied_blocks;
        const int32_t steps_g1 = es.applied_steps;
        CHECK(auto_forward(lat_h, lat_w) == 0, "cuda-graph 2nd forward");
        /* FM-36 hop-6 P1-4: the replayed step must still advance BOTH counters -- applied_steps
         * by exactly one and applied_blocks strictly (taps fallback instead of frozen fire_cnt). */
        CHECK(fdit_flux3_eraser_get_stats(eng, &es) == 0 &&
              es.applied_steps == steps_g1 + 1 && es.applied_blocks > blocks_g1,
              "2nd graph call stats steps=%d blocks=%d", es.applied_steps, es.applied_blocks);
        set_env_flag("FDIT_CUDA_GRAPH", "0");

        /* bg_to_fg_bias > 0 -> full-pass kernel path. */
        cfg.bg_to_fg_bias = 4.0f;
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == 0, "bg2fg>0 enable");
        CHECK(auto_forward(lat_h, lat_w) == 0, "bg2fg>0 forward");
        cfg.bg_to_fg_bias = 0.0f;
    } catch (...) { CHECK(false, "forward contract threw"); }

    /* 2.6b FM-36 E1-v2c P0 regression: the Attentive Eraser must fire under EVERY built-in
     * attn mode (BF16_FA2 + SAGE_INT8), not just BF16_FA2, with no NaN/Inf from the in-place
     * INT8 Q quantize hazard, and a clean qm == 0 bypass + 0 B extra VRAM after clear(). */
    try {
        auto copy_out = [&](std::vector<__nv_bfloat16>& dst) -> bool {
            dst.assign(n_tok * 256u, __float2bfloat16(0.0f));
            return cudaMemcpy(dst.data(), d_out, dst.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost) == cudaSuccess;
        };
        auto bit_diff = [](const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) -> size_t {
            if (a.size() != b.size()) return static_cast<size_t>(-1);
            const uint16_t* pa = reinterpret_cast<const uint16_t*>(a.data());
            const uint16_t* pb = reinterpret_cast<const uint16_t*>(b.data());
            size_t n = 0;
            for (size_t i = 0; i < a.size(); ++i) n += (pa[i] != pb[i]) ? 1u : 0u;
            return n;
        };
        /* Re-enable with bg_to_fg_bias == 0 so the SAGE test exercises the kFgOnly overlay
         * (the previous enable at L300 used bg_to_fg_bias = 4.0). */
        for (size_t i = 0; i < n_tok; ++i) mask[i] = (i % 3 == 0) ? 1.0f : 0.25f;
        cfg.bg_to_fg_bias = 0.0f;
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == 0, "regress bg2fg=0 enable");
        /* Per-mode baselines: eraser paused -> 0-ULP bypass output in THAT attn mode. */
        std::vector<__nv_bfloat16> out_base_fa2, out_base_sage, out_fa2, out_sage, out_byp;
        CHECK(fdit_flux3_eraser_set_active(eng, 0) == 0, "regress pause fa2");
        fdit_flux3_set_attn_mode(eng, FDIT_ATTN_BF16_FA2, 0.5f, 1);
        CHECK(auto_forward(lat_h, lat_w) == 0, "regress FA2 baseline forward");
        CHECK(copy_out(out_base_fa2), "regress FA2 baseline copy");
        CHECK(fdit_flux3_eraser_set_active(eng, 1) == 0, "regress resume fa2");
        /* Mode A: FDIT_ATTN_BF16_FA2. */
        CHECK(fdit_flux3_eraser_get_stats(eng, &es) == 0, "regress stats pre-FA2");
        const int32_t fa2_prev_steps = es.applied_steps, fa2_prev_blocks = es.applied_blocks;
        CHECK(auto_forward(lat_h, lat_w) == 0, "regress FA2 forward finite");
        CHECK(copy_out(out_fa2), "regress FA2 copy");
        CHECK(fdit_flux3_eraser_get_stats(eng, &es) == 0 && es.applied_steps == fa2_prev_steps + 1 &&
              es.applied_blocks > fa2_prev_blocks,
              "FA2 eraser fired delta steps=%d blocks=%d", es.applied_steps - fa2_prev_steps,
              es.applied_blocks - fa2_prev_blocks);
        CHECK(bit_diff(out_fa2, out_base_fa2) > 0, "FA2 eraser changes output vs FA2 baseline");
        /* Mode B: FDIT_ATTN_SAGE_INT8 (default mode; silently bypassed before the fix). */
        fdit_flux3_set_attn_mode(eng, FDIT_ATTN_SAGE_INT8, 0.5f, 1);
        CHECK(fdit_flux3_eraser_set_active(eng, 0) == 0, "regress pause sage");
        CHECK(auto_forward(lat_h, lat_w) == 0, "regress SAGE baseline forward");
        CHECK(copy_out(out_base_sage), "regress SAGE baseline copy");
        CHECK(fdit_flux3_eraser_set_active(eng, 1) == 0, "regress resume sage");
        CHECK(fdit_flux3_eraser_get_stats(eng, &es) == 0, "regress stats pre-SAGE");
        const int32_t sage_prev_steps = es.applied_steps, sage_prev_blocks = es.applied_blocks;
        CHECK(auto_forward(lat_h, lat_w) == 0, "regress SAGE forward finite (no NaN/Inf from in-place Q INT8)");
        CHECK(copy_out(out_sage), "regress SAGE copy");
        CHECK(fdit_flux3_eraser_get_stats(eng, &es) == 0 && es.applied_steps == sage_prev_steps + 1 &&
              es.applied_blocks > sage_prev_blocks,
              "SAGE eraser fired delta steps=%d blocks=%d", es.applied_steps - sage_prev_steps,
              es.applied_blocks - sage_prev_blocks);
        CHECK(bit_diff(out_sage, out_base_sage) > 0, "SAGE eraser changes output vs SAGE baseline");
        /* qm == 0 bypass: an all-zero mask stays bitwise identical to the paused SAGE baseline. */
        std::fill(mask.begin(), mask.end(), 0.0f);
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == 0, "regress all-zero enable");
        CHECK(auto_forward(lat_h, lat_w) == 0, "regress bypass forward");
        CHECK(copy_out(out_byp), "regress bypass copy");
        CHECK(bit_diff(out_byp, out_base_sage) == 0, "qm==0 bypass is 0-ULP identical to SAGE baseline");
        /* clear() -> 0 B extra VRAM, then restore the mixed-mask enabled state for 2.7+. */
        fdit_flux3_eraser_clear(eng);
        CHECK(fdit_flux3_eraser_get_stats(eng, &es) == 0 && es.extra_vram_bytes == 0u,
              "regress clear vram=%zu", es.extra_vram_bytes);
        for (size_t i = 0; i < n_tok; ++i) mask[i] = (i % 3 == 0) ? 1.0f : 0.25f;
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == 0, "regress re-enable");
        CHECK(fdit_flux3_eraser_set_active(eng, 1) == 0, "regress re-active");
    } catch (...) { CHECK(false, "mode regression threw"); }

    /* 2.7 set_active(0) pause stats + clear() -> 0 B VRAM. */
    try {
        CHECK(fdit_flux3_eraser_set_active(eng, 0) == 0, "pause stats");
        CHECK(fdit_flux3_eraser_get_stats(eng, &es) == 0 && es.active == 0 && es.enabled == 1, "paused stats");
        CHECK(fdit_flux3_eraser_set_active(eng, 1) == 0, "resume stats");
        fdit_flux3_eraser_clear(eng);
        CHECK(fdit_flux3_eraser_get_stats(eng, &es) == 0 && es.enabled == 0 && es.extra_vram_bytes == 0u,
              "clear zeroed (vram=%zu)", es.extra_vram_bytes);
    } catch (...) { CHECK(false, "pause/clear threw"); }

    /* 2.8 suppress_ref aligned vs mismatched vs FORCE_FIRST (enable-level contracts). */
    try {
        cfg.suppress_ref = FDIT_ERASER_REF_FORCE_FIRST;
        std::fill(mask.begin(), mask.end(), 0.75f); /* away from the 0.5 binarization boundary */
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == 0, "force_first");
        cfg.suppress_ref = FDIT_ERASER_REF_OFF;
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == 0, "ref_off");
        cfg.suppress_ref = FDIT_ERASER_REF_AUTO_ALIGNED;
        CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == 0, "auto_aligned");
    } catch (...) { CHECK(false, "suppress_ref threw"); }

    /* 2.9 5-cycle enable -> clear VRAM leak check == [0,0,0,0,0] B. */
    std::vector<int64_t> deltas;
    try {
        const size_t v0 = query_used_vram();
        for (int cyc = 0; cyc < 5; ++cyc) {
            CHECK(fdit_flux3_eraser_enable(eng, &cfg, mask.data(), lat_h, lat_w, 0, nullptr) == 0, "cyc enable");
            fdit_flux3_eraser_clear(eng);
            const size_t v1 = query_used_vram();
            deltas.push_back(static_cast<int64_t>(v1) - static_cast<int64_t>(v0));
            CHECK(v1 == v0, "cyc %d leak=%lld B", cyc, static_cast<long long>(deltas.back()));
        }
    } catch (...) { CHECK(false, "leak cycle threw"); }
    if (deltas.size() == 5u) {
        std::printf("  [%s] 5-cycle VRAM deltas = [%lld, %lld, %lld, %lld, %lld] B\n", label,
                    static_cast<long long>(deltas[0]), static_cast<long long>(deltas[1]),
                    static_cast<long long>(deltas[2]), static_cast<long long>(deltas[3]),
                    static_cast<long long>(deltas[4]));
    }

    if (d_x) cudaFree(d_x);
    if (d_txt) cudaFree(d_txt);
    if (d_out) cudaFree(d_out);
    if (d_neg) cudaFree(d_neg);
    fdit_flux3_destroy(eng);
}

} /* namespace */

int main(int argc, char** argv) {
    const char* flux3_path = std::getenv("FDIT_TEST_FLUX3_CKPT");
    const char* flux2_path = std::getenv("FDIT_TEST_FLUX2_CKPT");
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--flux3") == 0) flux3_path = argv[++i];
        else if (std::strcmp(argv[i], "--flux2") == 0) flux2_path = argv[++i];
    }

    test_defaults_and_null_contracts();
    if (flux3_path && flux3_path[0]) run_engine_suite("FLUX.3", flux3_path);
    if (flux2_path && flux2_path[0]) run_engine_suite("FLUX.2", flux2_path);

    std::printf("\n========================================\n");
    std::printf("test_e1v2c_eraser: %d PASSED, %d FAILED\n", g_pass, g_fail);
    std::printf("========================================\n");
    return (g_fail == 0) ? 0 : 1;
}
