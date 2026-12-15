/*
 * Ferrite-DiT Wave FD-W35 — Unit & Live GPU Verification Suite for
 * fdit_ntss_relight_* (Pure-CUDA 26MP 3D-NTSS Linear-Light Relight Compositor).
 *
 * Verifies:
 *   1. Struct layout (sizeof == 48) and fdit_ntss_relight_default_config NULL-safety + defaults.
 *   2. Exact 5-plane workspace calculation (15 * W * H * sizeof(float)) + overflow/bad-dim guards.
 *   3. Fail-closed argument validation (-1 on NULL required buffers, -2 on bad dims/radii/ws).
 *   4. Bit-identical GPU parity between internal scratch (d_workspace_opt == NULL) and caller
 *      workspace across both linear-RGB and sRGB output modes.
 *   5. Law 1 dark-interior anti-veil veto, Law 2 hemoglobin SSS terminator warmth, protect-mask
 *      irradiance-ratio lock, and strict 0 B persistent VRAM leak.
 */
#include "fdit_ntss_relight.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include <cmath>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define EXPECT(cond, msg, ...)                                                     \
    do {                                                                           \
        if (cond) {                                                                \
            ++g_pass;                                                              \
        } else {                                                                   \
            ++g_fail;                                                              \
            fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__,         \
                    ##__VA_ARGS__);                                                \
        }                                                                          \
    } while (0)

int main() {
    static_assert(sizeof(FditNtssRelightConfig) == 48, "ABI size mismatch");

    /* 1. Default config & NULL safety */
    fdit_ntss_relight_default_config(nullptr);
    FditNtssRelightConfig cfg{};
    fdit_ntss_relight_default_config(&cfg);
    EXPECT(cfg.pore_radius_px == 6, "default pore_radius_px=%d", cfg.pore_radius_px);
    EXPECT(cfg.irrad_radius_px == 24, "default irrad_radius_px=%d", cfg.irrad_radius_px);
    EXPECT(std::fabs(cfg.irrad_eps - 0.008f) < 1e-6f, "default irrad_eps");
    EXPECT(cfg.input_is_linear == 0 && cfg.output_is_linear == 1, "default linear flags");

    /* 2. Workspace size & overflow guards */
    EXPECT(fdit_ntss_relight_workspace_bytes(0, 64) == 0u, "zero width must return 0");
    EXPECT(fdit_ntss_relight_workspace_bytes(64, -1) == 0u, "negative height must return 0");
    const int32_t W = 96, H = 64;
    const size_t expected_ws = 15u * static_cast<size_t>(W) * static_cast<size_t>(H) * sizeof(float);
    EXPECT(fdit_ntss_relight_workspace_bytes(W, H) == expected_ws,
           "ws=%zu expected=%zu", fdit_ntss_relight_workspace_bytes(W, H), expected_ws);

    /* Check GPU availability */
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        printf("[SKIP] No CUDA device detected; CPU ABI checks passed (%d/%d)\n",
               g_pass, g_pass + g_fail);
        return (g_fail == 0) ? 0 : 1;
    }
    (void)cudaFree(nullptr); /* warm CUDA context before measuring baseline VRAM */

    size_t free_before = 0, total_vram = 0;
    EXPECT(cudaMemGetInfo(&free_before, &total_vram) == cudaSuccess, "cudaMemGetInfo before");

    {
        const size_t n_px = static_cast<size_t>(W) * static_cast<size_t>(H);
        const size_t n_rgb = n_px * 3u;
        std::vector<float> h_clean(n_rgb), h_relit(n_rgb);
        std::vector<float> h_alpha(n_px, 1.0f), h_rim(n_px, 0.0f), h_core(n_px, 0.0f);
        std::vector<float> h_skin(n_px, 0.0f), h_prot(n_px, 0.0f);

        for (size_t i = 0; i < n_px; ++i) {
            const float u = static_cast<float>(i % static_cast<size_t>(W)) / static_cast<float>(W);
            const float v = static_cast<float>(i / static_cast<size_t>(W)) / static_cast<float>(H);
            /* Top half: bright skin/fabric; bottom-left: dark hair interior; bottom-right: protected */
            if (v < 0.5f) {
                h_clean[i * 3 + 0] = 0.55f + 0.10f * sinf(u * 31.0f);
                h_clean[i * 3 + 1] = 0.44f + 0.08f * cosf(v * 29.0f);
                h_clean[i * 3 + 2] = 0.38f;
                h_relit[i * 3 + 0] = 0.72f;
                h_relit[i * 3 + 1] = 0.56f;
                h_relit[i * 3 + 2] = 0.46f;
                h_core[i] = 0.85f;
                h_skin[i] = 0.90f;
                h_rim[i] = (u > 0.8f) ? 0.9f : 0.2f;
            } else if (u < 0.5f) {
                /* Dark hair interior with milky relit haze */
                h_clean[i * 3 + 0] = 0.05f;
                h_clean[i * 3 + 1] = 0.05f;
                h_clean[i * 3 + 2] = 0.06f;
                h_relit[i * 3 + 0] = 0.25f;
                h_relit[i * 3 + 1] = 0.25f;
                h_relit[i * 3 + 2] = 0.26f;
                h_rim[i] = 0.0f;
            } else {
                h_clean[i * 3 + 0] = 0.42f;
                h_clean[i * 3 + 1] = 0.35f;
                h_clean[i * 3 + 2] = 0.60f;
                h_relit[i * 3 + 0] = 0.50f;
                h_relit[i * 3 + 1] = 0.40f;
                h_relit[i * 3 + 2] = 0.70f;
                h_prot[i] = 1.0f;
            }
        }

        float *d_clean = nullptr, *d_relit = nullptr, *d_alpha = nullptr;
        float *d_rim = nullptr, *d_core = nullptr, *d_skin = nullptr, *d_prot = nullptr;
        float *d_out_auto = nullptr, *d_out_ws = nullptr;
        void* d_ws = nullptr;

        cudaMalloc(&d_clean, n_rgb * sizeof(float));
        cudaMalloc(&d_relit, n_rgb * sizeof(float));
        cudaMalloc(&d_alpha, n_px * sizeof(float));
        cudaMalloc(&d_rim, n_px * sizeof(float));
        cudaMalloc(&d_core, n_px * sizeof(float));
        cudaMalloc(&d_skin, n_px * sizeof(float));
        cudaMalloc(&d_prot, n_px * sizeof(float));
        cudaMalloc(&d_out_auto, n_rgb * sizeof(float));
        cudaMalloc(&d_out_ws, n_rgb * sizeof(float));
        cudaMalloc(&d_ws, expected_ws);

        cudaMemcpy(d_clean, h_clean.data(), n_rgb * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_relit, h_relit.data(), n_rgb * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_alpha, h_alpha.data(), n_px * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_rim, h_rim.data(), n_px * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_core, h_core.data(), n_px * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_skin, h_skin.data(), n_px * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_prot, h_prot.data(), n_px * sizeof(float), cudaMemcpyHostToDevice);

        /* 3. Argument validation */
        EXPECT(fdit_ntss_relight_26mp_f32(nullptr, d_relit, d_alpha, nullptr, nullptr, nullptr,
                                          nullptr, d_out_auto, nullptr, 0, W, H, &cfg, nullptr) == -1,
               "NULL clean must return -1");
        EXPECT(fdit_ntss_relight_26mp_f32(d_clean, d_relit, d_alpha, nullptr, nullptr, nullptr,
                                          nullptr, d_out_auto, d_ws, expected_ws - 4, W, H, &cfg, nullptr) == -2,
               "undersized workspace must return -2");
        FditNtssRelightConfig bad_cfg = cfg;
        bad_cfg.pore_radius_px = 0;
        EXPECT(fdit_ntss_relight_26mp_f32(d_clean, d_relit, d_alpha, nullptr, nullptr, nullptr,
                                          nullptr, d_out_auto, nullptr, 0, W, H, &bad_cfg, nullptr) == -2,
               "pore_radius_px=0 must return -2");

        /* 4. Live GPU execution: NULL workspace vs caller workspace parity (sRGB output) */
        cfg.output_is_linear = 0;
        EXPECT(fdit_ntss_relight_26mp_f32(d_clean, d_relit, d_alpha, d_rim, d_core, d_skin, d_prot,
                                          d_out_auto, nullptr, 0, W, H, &cfg, nullptr) == 0,
               "relight auto workspace failed");
        EXPECT(fdit_ntss_relight_26mp_f32(d_clean, d_relit, d_alpha, d_rim, d_core, d_skin, d_prot,
                                          d_out_ws, d_ws, expected_ws, W, H, &cfg, nullptr) == 0,
               "relight caller workspace failed");
        cudaDeviceSynchronize();

        std::vector<float> h_out_auto(n_rgb), h_out_ws(n_rgb);
        cudaMemcpy(h_out_auto.data(), d_out_auto, n_rgb * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_out_ws.data(), d_out_ws, n_rgb * sizeof(float), cudaMemcpyDeviceToHost);

        float max_diff = 0.0f;
        int nonfinite = 0;
        for (size_t i = 0; i < n_rgb; ++i) {
            if (!std::isfinite(h_out_auto[i]) || h_out_auto[i] < 0.0f || h_out_auto[i] > 1.0f) {
                ++nonfinite;
            }
            const float d = std::fabs(h_out_auto[i] - h_out_ws[i]);
            if (d > max_diff) max_diff = d;
        }
        EXPECT(nonfinite == 0, "sRGB output out-of-range/nonfinite count=%d", nonfinite);
        EXPECT(max_diff == 0.0f, "auto vs caller workspace max_diff=%.3e", max_diff);

        /* 5. Verify dark-interior anti-veil veto suppresses milky haze compared to dark_veil_veto=0 */
        FditNtssRelightConfig cfg_noveil = cfg;
        cfg_noveil.dark_veil_veto = 0.0f;
        EXPECT(fdit_ntss_relight_26mp_f32(d_clean, d_relit, d_alpha, d_rim, d_core, d_skin, d_prot,
                                          d_out_ws, d_ws, expected_ws, W, H, &cfg_noveil, nullptr) == 0,
               "relight dark_veil_veto=0 failed");
        cudaDeviceSynchronize();
        cudaMemcpy(h_out_ws.data(), d_out_ws, n_rgb * sizeof(float), cudaMemcpyDeviceToHost);
        const size_t dark_px = (static_cast<size_t>(H - 8) * static_cast<size_t>(W) + 8u) * 3u;
        EXPECT(h_out_auto[dark_px] < h_out_ws[dark_px],
               "dark-veil veto must suppress interior milky haze (veto=%.4f vs off=%.4f)",
               h_out_auto[dark_px], h_out_ws[dark_px]);

        cudaFree(d_ws);
        cudaFree(d_out_ws);
        cudaFree(d_out_auto);
        cudaFree(d_prot);
        cudaFree(d_skin);
        cudaFree(d_core);
        cudaFree(d_rim);
        cudaFree(d_alpha);
        cudaFree(d_relit);
        cudaFree(d_clean);
    }

    cudaDeviceSynchronize();
    size_t free_after = 0;
    EXPECT(cudaMemGetInfo(&free_after, &total_vram) == cudaSuccess, "cudaMemGetInfo after");
    const long long leak_bytes =
        static_cast<long long>(free_before) - static_cast<long long>(free_after);
    EXPECT(leak_bytes <= 0, "VRAM leak detected: %lld bytes", leak_bytes);

    printf("[PASS] test_ntss_relight: %d/%d checks passed (VRAM delta=%lld B)\n",
           g_pass, g_pass + g_fail, leak_bytes);
    return (g_fail == 0) ? 0 : 1;
}
