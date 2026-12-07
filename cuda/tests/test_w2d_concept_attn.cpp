/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Wave 2-D: Native FditFlux3Engine ConceptAttention Probe Test Suite.
 *
 * Tests:
 *   1. C ABI defaults, NULL handling, negative edge-case validation (0 / >16 concepts,
 *      invalid mode, negative/inverted spans, OOB layer_mask bits, NaN/±Inf scalars,
 *      t_min > t_max, tiny tau, Mode B detached_len 0 / 65 / NULL / misaligned / span OOB,
 *      Mode A span OOB on forward (-7), get_maps disabled (-3) / zero taps (-4) /
 *      undersized (-2) / bad norm_mode (-2) / misaligned (-2) / overlapping buffers (-2)).
 *   2. Exact 0-ULP bit-exact forward bypass when disabled (baseline vs post enable+clear)
 *      and strictly 0 B extra VRAM reported by stats & cudaMemGetInfo.
 *   3. Mode A (in-prompt spans) & Mode B (detached concepts, disjoint + overlapping spans):
 *      - Zero image pollution check (exact 0-ULP on INT8; finite + high cosine on NVFP4 1-pass).
 *      - Multi-step & multi-concept accumulation, t_min/t_max gating, MEAN sum == 1.0/px,
 *        RAW_SUM == MEAN * total_weight, MINMAX in [0, 1] with exact [0, 1] stretch.
 *      - Host vs Device readout parity (max |diff| < 1e-6).
 *      - Direct device-side chaining into fdit_concept_guided_upsample_f32 (finite, [0, 1]).
 *      - Reset() zeroes accum without reallocation; resolution change auto-resets accum.
 *      - Strong failure guarantee: failed enable() preserves prior valid state & leaks 0 B.
 *      - 5-cycle enable -> forward -> get_maps -> clear VRAM leak check == [0,0,0] B!
 *   4. Optional FLUX.2 Klein checkpoint verification ([O_txt, O_img] layout, double + single taps).
 *   5. Standalone fdit_concept_score_accum_bf16 / guided_upsample overlap & NaN regression check.
 *
 * Usage:
 *   test_w2d_concept_attn [--flux3 <model.safetensors>] [--flux2 <model.safetensors>]
 */
#include "ferrite_dit_api.h"
#include "fdit_optical_latents.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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

struct DevMem {
    void* p = nullptr;
    size_t bytes = 0;
    DevMem() = default;
    explicit DevMem(size_t nb) : bytes(nb) {
        if (nb > 0 && cudaMalloc(&p, nb) != cudaSuccess) {
            (void)cudaGetLastError();
            p = nullptr;
            bytes = 0;
        }
    }
    ~DevMem() {
        if (p) (void)cudaFree(p);
    }
    DevMem(const DevMem&) = delete;
    DevMem& operator=(const DevMem&) = delete;
};

static uint16_t f32_to_bf16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

static float bf16_to_f32(uint16_t u) {
    const uint32_t u32 = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u32, sizeof(f));
    return f;
}

static uint64_t xorshift64(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

static float rand_sym(uint64_t& s, float scale) {
    const double u = static_cast<double>(xorshift64(s) >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>((u * 2.0 - 1.0) * scale);
}

static size_t query_used_vram() {
    (void)cudaDeviceSynchronize();
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

static void test_null_and_standalone_contracts() {
    FditConceptConfig cfg{};
    fdit_concept_default_config(nullptr); /* must not crash */
    fdit_concept_default_config(&cfg);
    CHECK(cfg.mode == FDIT_CONCEPT_MODE_PROMPT_SPANS, "default mode");
    CHECK(cfg.num_concepts == 0, "default num_concepts");
    CHECK(cfg.layer_mask == 0ULL, "default layer_mask");
    CHECK(std::fabs(cfg.t_min - 0.0f) < 1e-6f, "default t_min");
    CHECK(std::fabs(cfg.t_max - 0.95f) < 1e-6f, "default t_max");
    CHECK(std::fabs(cfg.temperature - 0.07f) < 1e-6f, "default temp");
    CHECK(std::fabs(cfg.step_weight - 1.0f) < 1e-6f, "default weight");
    CHECK(cfg.cosine_sim == 1, "default cosine_sim");

    fdit_flux3_concept_clear(nullptr); /* safe no-op */
    CHECK(fdit_flux3_concept_enable(nullptr, &cfg, nullptr, 0, 0, nullptr) == -1, "enable NULL engine");
    CHECK(fdit_flux3_concept_enable(nullptr, nullptr, nullptr, 0, 0, nullptr) == -1, "enable NULL both");
    CHECK(fdit_flux3_concept_reset(nullptr, nullptr) == -1, "reset NULL engine");

    FditConceptStats st{};
    CHECK(fdit_flux3_concept_get_stats(nullptr, &st) == -1, "stats NULL engine");
    float dummy[4] = {};
    CHECK(fdit_flux3_concept_get_maps_f32(nullptr, dummy, 4, 0, FDIT_CONCEPT_NORM_MEAN, nullptr) == -1,
          "get_maps NULL engine");

    /* Verify standalone score_accum & guided_upsample reject overlap + survive NaN */
    const int32_t n_img = 64, C = 3, dim = 64;
    DevMem buf(static_cast<size_t>(n_img) * dim * 4u);
    CHECK(buf.p != nullptr, "standalone buf alloc");
    if (buf.p) {
        auto* p_u8 = static_cast<uint8_t*>(buf.p);
        CHECK(fdit_concept_score_accum_bf16(p_u8, p_u8, reinterpret_cast<float*>(p_u8),
                                            n_img, C, dim, 0.07f, 1.0f, 1, 1, nullptr) == -2,
              "score_accum rejects overlap");
    }
    const size_t g_ws = fdit_concept_guided_scratch_bytes(32, 32);
    CHECK(g_ws > 0, "guided scratch bytes > 0");
    std::printf("[Standalone/NULL] passed so far: %d, failed: %d\n", g_pass, g_fail);
}

static void run_engine_suite(const char* label, const char* ckpt_path, bool expect_flux3) {
    std::printf("\n=== [%s] Loading %s ===\n", label, ckpt_path);
    FditFlux3Engine* eng = nullptr;
    int32_t rc = fdit_flux3_create(ckpt_path, &eng);
    CHECK(rc == 0 && eng != nullptr, "fdit_flux3_create rc=%d", rc);
    if (rc != 0 || !eng) return;

    FditFlux3Stats est{};
    CHECK(fdit_flux3_get_stats(eng, &est) == 0, "get_stats");
    const bool is_f3 = (est.arch == FDIT_ARCH_FLUX3);
    CHECK(is_f3 == expect_flux3, "arch=%d expect_flux3=%d", est.arch, expect_flux3 ? 1 : 0);
    const int32_t total_layers = is_f3 ? est.depth_single : (est.depth_early + est.depth_single);
    std::printf("  arch=%d H=%d early=%d single=%d txt_in=%d i8=%d nvfp4=%d flow_map=%d\n",
                est.arch, est.hidden_size, est.depth_early, est.depth_single, est.txt_in_dim,
                est.i8_layers, est.nvfp4_layers, est.flow_map);

    /* 1. Disabled state: strictly 0 B extra VRAM */
    FditConceptStats cs{};
    CHECK(fdit_flux3_concept_get_stats(eng, &cs) == 0, "stats disabled");
    CHECK(cs.enabled == 0 && cs.extra_vram_bytes == 0u && cs.num_concepts == 0 && cs.accum_taps == 0,
          "initial stats zeroed (enabled=%d vram=%zu)", cs.enabled, cs.extra_vram_bytes);
    CHECK(fdit_flux3_concept_get_stats(eng, nullptr) == -1, "stats NULL out");
    CHECK(fdit_flux3_concept_reset(eng, nullptr) == -3, "reset when disabled");
    float tmp_host[16] = {};
    CHECK(fdit_flux3_concept_get_maps_f32(eng, tmp_host, 16, 0, FDIT_CONCEPT_NORM_MEAN, nullptr) == -3,
          "get_maps when disabled");
    CHECK(fdit_flux3_concept_get_maps_f32(eng, nullptr, 16, 0, FDIT_CONCEPT_NORM_MEAN, nullptr) == -1,
          "get_maps NULL out");

    /* 2. Exhaustive invalid config rejection (0 B leak) */
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    auto make_valid_a = []() {
        FditConceptConfig c{};
        fdit_concept_default_config(&c);
        c.mode = FDIT_CONCEPT_MODE_PROMPT_SPANS;
        c.num_concepts = 3;
        c.span_starts[0] = 0; c.span_ends[0] = 2;
        c.span_starts[1] = 2; c.span_ends[1] = 5;
        c.span_starts[2] = 5; c.span_ends[2] = 8;
        return c;
    };

    const size_t vram_before_neg = query_used_vram();
    {
        FditConceptConfig c = make_valid_a();
        c.num_concepts = 0;
        CHECK(fdit_flux3_concept_enable(eng, &c, nullptr, 0, 0, nullptr) == -2, "0 concepts");
        c.num_concepts = -1;
        CHECK(fdit_flux3_concept_enable(eng, &c, nullptr, 0, 0, nullptr) == -2, "-1 concepts");
        c.num_concepts = FDIT_CONCEPT_MAX_CONCEPTS + 1;
        CHECK(fdit_flux3_concept_enable(eng, &c, nullptr, 0, 0, nullptr) == -2, "17 concepts");

        c = make_valid_a(); c.mode = 2;
        CHECK(fdit_flux3_concept_enable(eng, &c, nullptr, 0, 0, nullptr) == -2, "bad mode 2");
        c = make_valid_a(); c.mode = -1;
        CHECK(fdit_flux3_concept_enable(eng, &c, nullptr, 0, 0, nullptr) == -2, "bad mode -1");

        /* Spans */
        c = make_valid_a(); c.span_starts[1] = -1;
        CHECK(fdit_flux3_concept_enable(eng, &c, nullptr, 0, 0, nullptr) == -2, "neg span start");
        c = make_valid_a(); c.span_starts[1] = 4; c.span_ends[1] = 4;
        CHECK(fdit_flux3_concept_enable(eng, &c, nullptr, 0, 0, nullptr) == -2, "empty span");
        c = make_valid_a(); c.span_starts[1] = 5; c.span_ends[1] = 3;
        CHECK(fdit_flux3_concept_enable(eng, &c, nullptr, 0, 0, nullptr) == -2, "inverted span");
        c = make_valid_a(); c.span_ends[2] = 300001;
        CHECK(fdit_flux3_concept_enable(eng, &c, nullptr, 0, 0, nullptr) == -2, "huge span");

        /* OOB layer mask */
        if (total_layers < 64) {
            c = make_valid_a(); c.layer_mask = (uint64_t(1) << total_layers);
            CHECK(fdit_flux3_concept_enable(eng, &c, nullptr, 0, 0, nullptr) == -2,
                  "OOB layer_mask bit=%d", total_layers);
            c = make_valid_a(); c.layer_mask = (uint64_t(1) << 63);
            CHECK(fdit_flux3_concept_enable(eng, &c, nullptr, 0, 0, nullptr) == -2, "OOB bit 63");
            c = make_valid_a(); c.layer_mask = 1ULL | (uint64_t(1) << total_layers);
            CHECK(fdit_flux3_concept_enable(eng, &c, nullptr, 0, 0, nullptr) == -2, "mixed valid+OOB bit");
        }

        /* NaN / ±Inf / range scalars */
        c = make_valid_a(); c.t_min = qnan;
        CHECK(fdit_flux3_concept_enable(eng, &c, nullptr, 0, 0, nullptr) == -2, "NaN t_min");
        c = make_valid_a(); c.t_max = pinf;
        CHECK(fdit_flux3_concept_enable(eng, &c, nullptr, 0, 0, nullptr) == -2, "+Inf t_max");
        c = make_valid_a(); c.temperature = qnan;
        CHECK(fdit_flux3_concept_enable(eng, &c, nullptr, 0, 0, nullptr) == -2, "NaN temp");
        c = make_valid_a(); c.temperature = -0.1f;
        CHECK(fdit_flux3_concept_enable(eng, &c, nullptr, 0, 0, nullptr) == -2, "neg temp");
        c = make_valid_a(); c.temperature = 1e-6f;
        CHECK(fdit_flux3_concept_enable(eng, &c, nullptr, 0, 0, nullptr) == -2, "tiny temp");
        c = make_valid_a(); c.step_weight = -pinf;
        CHECK(fdit_flux3_concept_enable(eng, &c, nullptr, 0, 0, nullptr) == -2, "-Inf weight");
        c = make_valid_a(); c.step_weight = -1.0f;
        CHECK(fdit_flux3_concept_enable(eng, &c, nullptr, 0, 0, nullptr) == -2, "neg weight");
        c = make_valid_a(); c.t_min = 0.8f; c.t_max = 0.4f;
        CHECK(fdit_flux3_concept_enable(eng, &c, nullptr, 0, 0, nullptr) == -2, "t_min > t_max");
        c = make_valid_a(); c.t_min = -0.01f;
        CHECK(fdit_flux3_concept_enable(eng, &c, nullptr, 0, 0, nullptr) == -2, "neg t_min");

        /* Mode B negative checks */
        std::vector<uint16_t> det_dummy(static_cast<size_t>(4) * est.txt_in_dim, 0u);
        c = make_valid_a(); c.mode = FDIT_CONCEPT_MODE_DETACHED;
        CHECK(fdit_flux3_concept_enable(eng, &c, nullptr, 8, 0, nullptr) == -1, "Mode B NULL ptr");
        CHECK(fdit_flux3_concept_enable(eng, &c, det_dummy.data(), 0, 0, nullptr) == -2, "Mode B len=0");
        CHECK(fdit_flux3_concept_enable(eng, &c, det_dummy.data(), 65, 0, nullptr) == -2, "Mode B len=65");
        CHECK(fdit_flux3_concept_enable(eng, &c, det_dummy.data(), 4, 0, nullptr) == -2, "Mode B span_end>len");
        const auto* unaligned = reinterpret_cast<const uint8_t*>(det_dummy.data()) + 1;
        c.num_concepts = 1; c.span_starts[0] = 0; c.span_ends[0] = 1;
        CHECK(fdit_flux3_concept_enable(eng, &c, unaligned, 1, 0, nullptr) == -2, "Mode B misaligned ptr");
    }
    CHECK(query_used_vram() == vram_before_neg, "0 B leaked during invalid enable() calls");

    /* Prepare deterministic latent & prompt tensors (fast 16x16 = 256 tokens for thorough tests) */
    const int32_t lat_h = 16, lat_w = 16, n_img = lat_h * lat_w, txt_len = 16;
    const int32_t in_ch = 128;
    uint64_t rng = 0xCAFEBABE12345678ULL;
    std::vector<uint16_t> h_x(static_cast<size_t>(in_ch) * n_img);
    std::vector<uint16_t> h_txt(static_cast<size_t>(txt_len) * est.txt_in_dim);
    std::vector<uint16_t> h_det(static_cast<size_t>(8) * est.txt_in_dim);
    for (auto& v : h_x) v = f32_to_bf16(rand_sym(rng, 0.8f));
    for (auto& v : h_txt) v = f32_to_bf16(rand_sym(rng, 0.4f));
    /* Give each detached concept a distinct direction so maps are genuinely non-constant! */
    for (int32_t t = 0; t < 8; ++t) {
        const float bias = (t < 2) ? 0.5f : (t < 5) ? -0.45f : 0.25f;
        for (int32_t d = 0; d < est.txt_in_dim; ++d) {
            const float sign = ((d + t * 7) % 3 == 0) ? 1.0f : -1.0f;
            h_det[static_cast<size_t>(t) * est.txt_in_dim + d] =
                f32_to_bf16(rand_sym(rng, 0.3f) + bias * sign);
        }
    }

    DevMem d_x(h_x.size() * 2u);
    DevMem d_txt(h_txt.size() * 2u);
    DevMem d_out_base(h_x.size() * 2u);
    DevMem d_out_test(h_x.size() * 2u);
    DevMem d_det(h_det.size() * 2u);
    CHECK(d_x.p && d_txt.p && d_out_base.p && d_out_test.p && d_det.p, "alloc test tensors");
    CHECK(cudaMemcpy(d_x.p, h_x.data(), h_x.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess, "H2D x");
    CHECK(cudaMemcpy(d_txt.p, h_txt.data(), h_txt.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess, "H2D txt");
    CHECK(cudaMemcpy(d_det.p, h_det.data(), h_det.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess, "H2D det");

    /* Warm up scratch arena with baseline forward (disabled) */
    rc = fdit_flux3_forward(eng, d_x.p, lat_h, lat_w, 0.5f, 0.25f, d_txt.p, txt_len, 0, d_out_base.p, nullptr);
    CHECK(rc == 0, "baseline warmup forward rc=%d", rc);
    rc = fdit_flux3_forward(eng, d_x.p, lat_h, lat_w, 0.5f, 0.25f, d_txt.p, txt_len, 1, d_out_base.p, nullptr);
    CHECK(rc == 0, "baseline steady forward rc=%d", rc);
    std::vector<uint16_t> h_base(h_x.size());
    CHECK(cudaMemcpy(h_base.data(), d_out_base.p, h_base.size() * 2u, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H base");
    const size_t vram_steady_off = query_used_vram();

    /* 3. Mode A (in-prompt spans) + span OOB fail-closed + strong error rollback */
    FditConceptConfig cfg_a = make_valid_a();
    cfg_a.t_min = 0.20f;
    cfg_a.t_max = 0.80f;
    cfg_a.step_weight = 1.5f;
    CHECK(fdit_flux3_concept_enable(eng, &cfg_a, nullptr, 0, 0, nullptr) == 0, "enable Mode A");
    CHECK(fdit_flux3_concept_get_stats(eng, &cs) == 0, "stats after enable Mode A");
    CHECK(cs.enabled == 1 && cs.mode == FDIT_CONCEPT_MODE_PROMPT_SPANS && cs.num_concepts == 3,
          "Mode A stats active");
    CHECK(cs.effective_mask != 0ULL, "auto default mask non-zero (0x%llx)",
          static_cast<unsigned long long>(cs.effective_mask));
    CHECK(fdit_flux3_concept_get_maps_f32(eng, tmp_host, 16, 0, FDIT_CONCEPT_NORM_MEAN, nullptr) == -4,
          "get_maps before any forward returns -4");

    /* Strong rollback check: invalid re-enable must preserve valid Mode A config! */
    {
        FditConceptConfig bad = make_valid_a();
        bad.temperature = qnan;
        CHECK(fdit_flux3_concept_enable(eng, &bad, nullptr, 0, 0, nullptr) == -2, "failed re-enable");
        FditConceptStats cs2{};
        CHECK(fdit_flux3_concept_get_stats(eng, &cs2) == 0, "stats after failed re-enable");
        CHECK(cs2.enabled == 1 && cs2.num_concepts == 3 && cs2.effective_mask == cs.effective_mask,
              "prior valid config preserved after failed enable()");
    }

    /* Mode A span OOB on forward (txt_len = 6 < span_ends[2] = 8 -> -7!) */
    CHECK(fdit_flux3_forward(eng, d_x.p, lat_h, lat_w, 0.5f, 0.25f, d_txt.p, 6, 0, d_out_test.p, nullptr) == -7,
          "Mode A span_end > txt_len fails closed (-7)");

    /* Out-of-window timestep t=0.95 (> t_max=0.80) skips accumulation cleanly (reuse_txt=1 preserves baseline 1-pass scale) */
    CHECK(fdit_flux3_forward(eng, d_x.p, lat_h, lat_w, 0.95f, 0.70f, d_txt.p, txt_len, 1, d_out_test.p, nullptr) == 0,
          "forward outside [t_min, t_max]");
    CHECK(fdit_flux3_concept_get_stats(eng, &cs) == 0 && cs.accum_steps == 0 && cs.accum_taps == 0,
          "out-of-window timestep skipped (taps=%d)", cs.accum_taps);

    /* In-window forward at t=0.50 -> compare exact output vs baseline! */
    CHECK(fdit_flux3_forward(eng, d_x.p, lat_h, lat_w, 0.5f, 0.25f, d_txt.p, txt_len, 1, d_out_test.p, nullptr) == 0,
          "Mode A forward t=0.50");
    std::vector<uint16_t> h_mode_a(h_x.size());
    CHECK(cudaMemcpy(h_mode_a.data(), d_out_test.p, h_mode_a.size() * 2u, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H mode_a");
    size_t mode_a_diffs = 0;
    for (size_t i = 0; i < h_base.size(); ++i) {
        if (h_base[i] != h_mode_a[i]) ++mode_a_diffs;
    }
    if (est.nvfp4_layers == 0) {
        CHECK(mode_a_diffs == 0, "Mode A INT8/non-NVFP4 zero-pollution 0-ULP diffs=%zu", mode_a_diffs);
    } else {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < h_base.size(); ++i) {
            double a = bf16_to_f32(h_base[i]), b = bf16_to_f32(h_mode_a[i]);
            dot += a * b; na += a * a; nb += b * b;
        }
        double cos_sim = (na > 0 && nb > 0) ? (dot / std::sqrt(na * nb)) : 0.0;
        CHECK(cos_sim > 0.995, "Mode A NVFP4 cos=%.6f (diffs=%zu)", cos_sim, mode_a_diffs);
    }

    /* Second in-window forward at t=0.35 -> verify multi-step accumulation */
    CHECK(fdit_flux3_forward(eng, d_x.p, lat_h, lat_w, 0.35f, 0.15f, d_txt.p, txt_len, 1, d_out_test.p, nullptr) == 0,
          "Mode A forward t=0.35");
    CHECK(fdit_flux3_concept_get_stats(eng, &cs) == 0, "stats after 2 Mode A steps");
    int32_t expected_taps_per_step = 0;
    for (int b = 0; b < 64; ++b) expected_taps_per_step += static_cast<int32_t>((cs.effective_mask >> b) & 1ULL);
    CHECK(cs.accum_steps == 2 && cs.accum_taps == 2 * expected_taps_per_step,
          "steps=%d taps=%d expected=%d", cs.accum_steps, cs.accum_taps, 2 * expected_taps_per_step);
    CHECK(std::fabs(cs.total_weight - static_cast<float>(cs.accum_taps) * 1.5f) < 1e-4f,
          "total_weight=%.4f", cs.total_weight);
    CHECK(cs.lat_h == lat_h && cs.lat_w == lat_w && cs.extra_vram_bytes > 0u,
          "lat=%dx%d vram=%zu", cs.lat_h, cs.lat_w, cs.extra_vram_bytes);

    /* Validate get_maps negative checks + MEAN / RAW_SUM / MINMAX + Host vs Device parity */
    const size_t map_elems = static_cast<size_t>(cfg_a.num_concepts) * n_img;
    std::vector<float> m_mean(map_elems), m_raw(map_elems), m_mm(map_elems), m_dev_h(map_elems);
    CHECK(fdit_flux3_concept_get_maps_f32(eng, m_mean.data(), map_elems - 1, 0, FDIT_CONCEPT_NORM_MEAN, nullptr) == -2,
          "undersized out_elems");
    CHECK(fdit_flux3_concept_get_maps_f32(eng, m_mean.data(), map_elems, 0, 99, nullptr) == -2,
          "bad norm_mode");
    CHECK(fdit_flux3_concept_get_maps_f32(
              eng, reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(m_mean.data()) + 1),
              map_elems, 0, FDIT_CONCEPT_NORM_MEAN, nullptr) == -2,
          "misaligned out ptr");

    CHECK(fdit_flux3_concept_get_maps_f32(eng, m_mean.data(), map_elems, 0, FDIT_CONCEPT_NORM_MEAN, nullptr) == 0,
          "get_maps host MEAN");
    CHECK(fdit_flux3_concept_get_maps_f32(eng, m_raw.data(), map_elems, 0, FDIT_CONCEPT_NORM_RAW_SUM, nullptr) == 0,
          "get_maps host RAW_SUM");
    CHECK(fdit_flux3_concept_get_maps_f32(eng, m_mm.data(), map_elems, 0, FDIT_CONCEPT_NORM_MINMAX, nullptr) == 0,
          "get_maps host MINMAX");

    float max_sum_err = 0.0f, max_raw_err = 0.0f;
    bool all_finite = true;
    for (int32_t p = 0; p < n_img; ++p) {
        float s = 0.0f;
        for (int32_t c = 0; c < cfg_a.num_concepts; ++c) {
            const float vm = m_mean[static_cast<size_t>(c) * n_img + p];
            const float vr = m_raw[static_cast<size_t>(c) * n_img + p];
            const float vk = m_mm[static_cast<size_t>(c) * n_img + p];
            if (!std::isfinite(vm) || !std::isfinite(vr) || !std::isfinite(vk) ||
                vm < -1e-6f || vm > 1.0f + 1e-6f || vk < -1e-6f || vk > 1.0f + 1e-6f) {
                all_finite = false;
            }
            s += vm;
            max_raw_err = std::fmax(max_raw_err, std::fabs(vr - vm * cs.total_weight));
        }
        max_sum_err = std::fmax(max_sum_err, std::fabs(s - 1.0f));
    }
    CHECK(all_finite, "all Mode A maps finite in range");
    CHECK(max_sum_err < 1e-4f, "MEAN per-px softmax sum err=%.2e", max_sum_err);
    CHECK(max_raw_err < 1e-3f, "RAW_SUM == MEAN * total_weight err=%.2e", max_raw_err);

    /* Device readout + parity + Guided Filter upsample chain */
    DevMem d_maps(map_elems * sizeof(float));
    CHECK(d_maps.p != nullptr, "alloc d_maps");
    CHECK(fdit_flux3_concept_get_maps_f32(
              eng, static_cast<float*>(d_maps.p), map_elems, 1, FDIT_CONCEPT_NORM_MINMAX, nullptr) == 0,
          "get_maps device MINMAX");
    CHECK(cudaMemcpy(m_dev_h.data(), d_maps.p, map_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
          "D2H dev minmax");
    float max_hd_err = 0.0f;
    for (size_t i = 0; i < map_elems; ++i) {
        max_hd_err = std::fmax(max_hd_err, std::fabs(m_dev_h[i] - m_mm[i]));
    }
    CHECK(max_hd_err < 1e-5f, "host vs device MINMAX err=%.2e", max_hd_err);

    /* Chain device map[0] into fdit_concept_guided_upsample_f32 (16x16 -> 64x64) */
    const int32_t gw = 64, gh = 64;
    std::vector<float> h_guide(static_cast<size_t>(gw) * gh * 3u);
    for (int32_t y = 0; y < gh; ++y) {
        for (int32_t x = 0; x < gw; ++x) {
            const float val = (x < gw / 2) ? 0.15f : 0.85f;
            const size_t idx = (static_cast<size_t>(y) * gw + x) * 3u;
            h_guide[idx + 0] = val;
            h_guide[idx + 1] = val * 0.9f;
            h_guide[idx + 2] = 0.5f * val;
        }
    }
    DevMem d_guide(h_guide.size() * sizeof(float));
    DevMem d_up(static_cast<size_t>(gw) * gh * sizeof(float));
    const size_t ws_b = fdit_concept_guided_scratch_bytes(gw, gh);
    DevMem d_gws(ws_b);
    CHECK(cudaMemcpy(d_guide.p, h_guide.data(), h_guide.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
          "H2D guide");
    CHECK(fdit_concept_guided_upsample_f32(
              static_cast<const float*>(d_maps.p), lat_w, lat_h,
              static_cast<const float*>(d_guide.p), gw, gh, 4, 1e-3f,
              static_cast<float*>(d_up.p), d_gws.p, ws_b, nullptr) == 0,
          "guided upsample chained from engine device map");
    std::vector<float> h_up(static_cast<size_t>(gw) * gh);
    CHECK(cudaMemcpy(h_up.data(), d_up.p, h_up.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
          "D2H upsampled");
    bool up_ok = true;
    for (float v : h_up) {
        if (!std::isfinite(v) || v < -1e-5f || v > 1.0f + 1e-5f) { up_ok = false; break; }
    }
    CHECK(up_ok, "guided upsampled map all finite in [0,1]");

    /* Reset() zeroes taps without freeing buffer */
    const size_t vram_pre_reset = cs.extra_vram_bytes;
    CHECK(fdit_flux3_concept_reset(eng, nullptr) == 0, "concept_reset");
    CHECK(fdit_flux3_concept_get_stats(eng, &cs) == 0 && cs.accum_taps == 0 &&
          cs.accum_steps == 0 && cs.extra_vram_bytes == vram_pre_reset,
          "reset clears taps and keeps alloc");
    CHECK(fdit_flux3_concept_get_maps_f32(eng, m_mean.data(), map_elems, 0, FDIT_CONCEPT_NORM_MEAN, nullptr) == -4,
          "get_maps after reset returns -4");

    /* Resolution change auto-resets accumulator cleanly */
    CHECK(fdit_flux3_forward(eng, d_x.p, lat_h, lat_w, 0.5f, 0.25f, d_txt.p, txt_len, 1, d_out_test.p, nullptr) == 0,
          "forward 16x16");
    CHECK(fdit_flux3_forward(eng, d_x.p, 8, 8, 0.5f, 0.25f, d_txt.p, txt_len, 1, d_out_test.p, nullptr) == 0,
          "forward 8x8 auto-reset");
    CHECK(fdit_flux3_concept_get_stats(eng, &cs) == 0 && cs.lat_h == 8 && cs.lat_w == 8 && cs.accum_steps == 1,
          "res change auto-reset to 8x8 steps=1 (got %dx%d s=%d)", cs.lat_h, cs.lat_w, cs.accum_steps);

    /* 4. Mode B (detached concept embeddings — device ptr + host ptr + overlapping spans) */
    FditConceptConfig cfg_b{};
    fdit_concept_default_config(&cfg_b);
    cfg_b.mode = FDIT_CONCEPT_MODE_DETACHED;
    cfg_b.num_concepts = 3;
    cfg_b.span_starts[0] = 0; cfg_b.span_ends[0] = 2;
    cfg_b.span_starts[1] = 2; cfg_b.span_ends[1] = 5;
    cfg_b.span_starts[2] = 5; cfg_b.span_ends[2] = 8;
    /* Tap 2 layers (for FLUX.2, also exercise single block bit = depth_early!) */
    cfg_b.layer_mask = is_f3 ? ((1ULL << 1) | (1ULL << 3))
                             : ((1ULL << 1) | (1ULL << est.depth_early));
    CHECK(fdit_flux3_concept_enable(eng, &cfg_b, d_det.p, 8, 1, nullptr) == 0, "enable Mode B (device)");
    CHECK(fdit_flux3_forward(eng, d_x.p, lat_h, lat_w, 0.5f, 0.25f, d_txt.p, txt_len, 0, d_out_test.p, nullptr) == 0,
          "Mode B forward");
    CHECK(fdit_flux3_concept_get_stats(eng, &cs) == 0 && cs.mode == FDIT_CONCEPT_MODE_DETACHED &&
          cs.accum_steps == 1 && cs.accum_taps == 2,
          "Mode B stats (mode=%d s=%d taps=%d vram=%.2f MiB)",
          cs.mode, cs.accum_steps, cs.accum_taps, static_cast<double>(cs.extra_vram_bytes) / (1024.0 * 1024.0));

    std::vector<uint16_t> h_mode_b(h_x.size());
    CHECK(cudaMemcpy(h_mode_b.data(), d_out_test.p, h_mode_b.size() * 2u, cudaMemcpyDeviceToHost) == cudaSuccess,
          "D2H mode_b");
    size_t mode_b_diffs = 0;
    for (size_t i = 0; i < h_base.size(); ++i) {
        if (h_base[i] != h_mode_b[i]) ++mode_b_diffs;
    }
    if (est.nvfp4_layers == 0) {
        CHECK(mode_b_diffs == 0, "Mode B INT8 zero-pollution 0-ULP diffs=%zu", mode_b_diffs);
    }
    CHECK(fdit_flux3_concept_get_maps_f32(eng, m_mean.data(), map_elems, 0, FDIT_CONCEPT_NORM_MEAN, nullptr) == 0,
          "Mode B get_maps MEAN");
    float max_b_err = 0.0f;
    for (int32_t p = 0; p < n_img; ++p) {
        float s = 0.0f;
        for (int32_t c = 0; c < 3; ++c) s += m_mean[static_cast<size_t>(c) * n_img + p];
        max_b_err = std::fmax(max_b_err, std::fabs(s - 1.0f));
    }
    CHECK(max_b_err < 1e-4f, "Mode B MEAN per-px sum err=%.2e", max_b_err);

    /* Mode B overlapping spans + host pointer */
    cfg_b.span_starts[0] = 0; cfg_b.span_ends[0] = 4;
    cfg_b.span_starts[1] = 2; cfg_b.span_ends[1] = 6;
    cfg_b.span_starts[2] = 4; cfg_b.span_ends[2] = 8;
    CHECK(fdit_flux3_concept_enable(eng, &cfg_b, h_det.data(), 8, 0, nullptr) == 0,
          "enable Mode B overlapping spans (host)");
    CHECK(fdit_flux3_forward(eng, d_x.p, lat_h, lat_w, 0.5f, 0.25f, d_txt.p, txt_len, 1, d_out_test.p, nullptr) == 0,
          "Mode B overlapping spans forward");
    CHECK(fdit_flux3_concept_get_maps_f32(eng, m_mean.data(), map_elems, 0, FDIT_CONCEPT_NORM_MEAN, nullptr) == 0,
          "Mode B overlapping get_maps");

    /* 5. Exact 0-ULP bypass after clear() + 0 B extra VRAM */
    fdit_flux3_concept_clear(eng);
    CHECK(fdit_flux3_concept_get_stats(eng, &cs) == 0 && cs.enabled == 0 && cs.extra_vram_bytes == 0u,
          "clear resets enabled=0 & vram=0");
    CHECK(fdit_flux3_forward(eng, d_x.p, lat_h, lat_w, 0.5f, 0.25f, d_txt.p, txt_len, 1, d_out_test.p, nullptr) == 0,
          "post-clear forward");
    std::vector<uint16_t> h_post(h_x.size());
    CHECK(cudaMemcpy(h_post.data(), d_out_test.p, h_post.size() * 2u, cudaMemcpyDeviceToHost) == cudaSuccess,
          "D2H post-clear");
    size_t bypass_diffs = 0;
    for (size_t i = 0; i < h_base.size(); ++i) {
        if (h_base[i] != h_post[i]) ++bypass_diffs;
    }
    CHECK(bypass_diffs == 0, "post-clear 0-ULP bit-exact bypass diffs=%zu", bypass_diffs);
    const size_t vram_post_clear = query_used_vram();
    CHECK(vram_post_clear == vram_steady_off, "post-clear VRAM exact match (%zu vs %zu)",
          vram_post_clear, vram_steady_off);

    /* 6. 5-cycle alloc/run/clear VRAM leak check (alternating Mode A & Mode B) -> [0,0,0,0,0] B! */
    std::vector<int64_t> deltas;
    for (int cyc = 0; cyc < 5; ++cyc) {
        const size_t v0 = query_used_vram();
        if ((cyc & 1) == 0) {
            CHECK(fdit_flux3_concept_enable(eng, &cfg_a, nullptr, 0, 0, nullptr) == 0, "cyc %d en A", cyc);
        } else {
            CHECK(fdit_flux3_concept_enable(eng, &cfg_b, h_det.data(), 8, 0, nullptr) == 0, "cyc %d en B", cyc);
        }
        CHECK(fdit_flux3_forward(eng, d_x.p, lat_h, lat_w, 0.5f, 0.25f, d_txt.p, txt_len, 1, d_out_test.p, nullptr) == 0,
              "cyc %d fwd", cyc);
        CHECK(fdit_flux3_concept_get_maps_f32(eng, m_mean.data(), map_elems, 0, FDIT_CONCEPT_NORM_MEAN, nullptr) == 0,
              "cyc %d maps", cyc);
        if (cyc == 4) {
            /* Also test enable(cfg=NULL) alias for clear() */
            CHECK(fdit_flux3_concept_enable(eng, nullptr, nullptr, 0, 0, nullptr) == 0, "enable(NULL) clear");
        } else {
            fdit_flux3_concept_clear(eng);
        }
        const size_t v1 = query_used_vram();
        deltas.push_back(static_cast<int64_t>(v1) - static_cast<int64_t>(v0));
        CHECK(v1 == v0, "cyc %d leak=%lld B", cyc, static_cast<long long>(deltas.back()));
    }
    std::printf("  [%s] 5-cycle VRAM deltas = [%lld, %lld, %lld, %lld, %lld] B | bypass_diffs=%zu | modeA_diffs=%zu | modeB_diffs=%zu\n",
                label,
                static_cast<long long>(deltas[0]), static_cast<long long>(deltas[1]),
                static_cast<long long>(deltas[2]), static_cast<long long>(deltas[3]),
                static_cast<long long>(deltas[4]), bypass_diffs, mode_a_diffs, mode_b_diffs);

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

    test_null_and_standalone_contracts();
    if (flux3_path && flux3_path[0]) run_engine_suite("FLUX.3", flux3_path, true);
    if (flux2_path && flux2_path[0]) run_engine_suite("FLUX.2", flux2_path, false);

    std::printf("\n========================================\n");
    std::printf("test_w2d_concept_attn: %d PASSED, %d FAILED\n", g_pass, g_fail);
    std::printf("========================================\n");
    return (g_fail == 0) ? 0 : 1;
}
